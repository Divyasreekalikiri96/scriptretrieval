"""Stage 6: Unified retrieval engine supporting Method A (text) & Method B (image)."""

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Union

import numpy as np
from PIL import Image

from src.features import (
    FeatureReductionPipeline,
    SpatialPyramidBoVWExtractor,
    extract_spatial_pyramid_hog,
    _l2_normalize_vec,
)
from src.models import BaseVisualPHOCModel
from src.phoc import PHOCConfig, generate_phoc, normalize_word_for_phoc
from src.preprocessing import PreprocessedWord, preprocess_word_image


@dataclass
class RetrievalMatch:
    """Single retrieved IAM word result."""

    rank: int
    word_id: str
    transcription: str
    image_path: str
    similarity: float
    gallery_index: int


@dataclass
class ImageSearchResponse:
    """Output bundle for Method B handwritten image search (no ground-truth input used)."""

    matches: List[RetrievalMatch]
    predicted_phoc: np.ndarray
    preprocessed: PreprocessedWord
    top_predicted_chars: List[str]


class HandwrittenRetrievalSystem:
    """Unified IAM retrieval engine for typed-text (Method A) and handwritten photos (Method B)."""

    def __init__(
        self,
        gallery_phoc: np.ndarray,
        gallery_word_ids: Sequence[str],
        gallery_words: Sequence[str],
        gallery_image_paths: Sequence[str],
        phoc_config: PHOCConfig,
        visual_model: Optional[BaseVisualPHOCModel] = None,
        feature_pipeline: Optional[FeatureReductionPipeline] = None,
        feature_method: str = "sp_hog",
        bovw_extractor: Optional[SpatialPyramidBoVWExtractor] = None,
        target_height: int = 48,
        target_width: int = 160,
        prediction_mode: str = "clip_l2",
    ) -> None:
        if not (
            len(gallery_phoc)
            == len(gallery_word_ids)
            == len(gallery_words)
            == len(gallery_image_paths)
        ):
            raise ValueError("Gallery arrays and metadata must have identical lengths.")

        self.phoc_config = phoc_config
        self.gallery_word_ids = list(gallery_word_ids)
        self.gallery_words = list(gallery_words)
        self.gallery_words_lower = [normalize_word_for_phoc(w) for w in gallery_words]
        self.gallery_image_paths = list(gallery_image_paths)

        # Store L2-normalized float32 PHOC matrix so cosine similarity is a fast matrix dot product
        phoc_f32 = np.asarray(gallery_phoc, dtype=np.float32)
        norms = np.linalg.norm(phoc_f32, axis=1, keepdims=True)
        self.gallery_phoc_norm = phoc_f32 / np.maximum(norms, 1e-8)

        self.visual_model = visual_model
        self.feature_pipeline = feature_pipeline
        self.feature_method = feature_method
        self.bovw_extractor = bovw_extractor
        self.target_height = target_height
        self.target_width = target_width
        self.prediction_mode = prediction_mode

    def _rank_gallery(
        self,
        query_phoc: np.ndarray,
        top_k: int = 5,
        deduplicate_words: bool = True,
        alnum_only: bool = False,
        exclude_index: Optional[int] = None,
    ) -> List[RetrievalMatch]:
        q = np.asarray(query_phoc, dtype=np.float32).ravel()
        q_norm = q / max(float(np.linalg.norm(q)), 1e-8)
        sims = self.gallery_phoc_norm @ q_norm

        if exclude_index is not None and 0 <= exclude_index < len(sims):
            sims[exclude_index] = -np.inf

        order = np.argsort(sims)[::-1]
        matches: List[RetrievalMatch] = []
        seen_words = set()

        for idx in order:
            sim = float(sims[idx])
            if not np.isfinite(sim):
                continue
            word_raw = self.gallery_words[idx]
            word_key = self.gallery_words_lower[idx]
            if alnum_only and not any(c.isalnum() for c in word_raw):
                continue
            if deduplicate_words:
                if word_key in seen_words:
                    continue
                seen_words.add(word_key)

            matches.append(
                RetrievalMatch(
                    rank=len(matches) + 1,
                    word_id=self.gallery_word_ids[idx],
                    transcription=word_raw,
                    image_path=self.gallery_image_paths[idx],
                    similarity=sim,
                    gallery_index=int(idx),
                )
            )
            if len(matches) >= top_k:
                break

        return matches

    # ------------------------------------------------------------------
    # Method A: Typed Text Retrieval
    # ------------------------------------------------------------------
    def search_by_text(
        self,
        query_text: str,
        top_k: int = 5,
        deduplicate_words: bool = True,
    ) -> List[RetrievalMatch]:
        """Method A: Retrieve handwritten IAM images matching a typed word query via PHOC."""
        cleaned = normalize_word_for_phoc(query_text)
        if not cleaned:
            raise ValueError("Please enter a non-empty text query.")
        query_phoc = generate_phoc(cleaned, self.phoc_config).astype(np.float32)
        return self._rank_gallery(
            query_phoc=query_phoc,
            top_k=top_k,
            deduplicate_words=deduplicate_words,
        )

    # ------------------------------------------------------------------
    # Method B: Handwritten Photograph / Image Retrieval (Zero Label Input)
    # ------------------------------------------------------------------
    def extract_query_features(
        self,
        image_input: Union[str, np.ndarray, Image.Image],
        is_photo: bool = True,
    ) -> tuple[np.ndarray, PreprocessedWord]:
        """Preprocess query image and extract classical visual features."""
        prep = preprocess_word_image(
            image_input,
            target_height=self.target_height,
            target_width=self.target_width,
            is_photo=is_photo,
        )
        if self.feature_method == "sp_hog":
            raw_feat = extract_spatial_pyramid_hog(prep)
        elif self.feature_method == "sp_bovw":
            if self.bovw_extractor is None:
                raise ValueError("bovw_extractor is required for feature_method='sp_bovw'.")
            raw_feat = self.bovw_extractor.transform_one(prep)
        elif self.feature_method == "sp_hybrid":
            if self.bovw_extractor is None:
                raise ValueError("bovw_extractor is required for feature_method='sp_hybrid'.")
            f1 = extract_spatial_pyramid_hog(prep)
            f2 = self.bovw_extractor.transform_one(prep)
            raw_feat = _l2_normalize_vec(np.concatenate([f1, f2]).astype(np.float32))
        else:
            raise ValueError(f"Unsupported feature_method: {self.feature_method}")

        X = raw_feat.reshape(1, -1)
        if self.feature_pipeline is not None:
            X = self.feature_pipeline.transform(X)
        return X, prep

    def _summarize_predicted_chars(self, pred_phoc: np.ndarray, top_n: int = 8) -> List[str]:
        """Read level-1 unigram activations (first len(characters) entries) for interpretability."""
        n_chars = len(self.phoc_config.characters)
        level1 = pred_phoc.ravel()[:n_chars]
        top_idx = np.argsort(level1)[::-1][:top_n]
        return [
            f"{self.phoc_config.characters[i]} ({level1[i]:.2f})"
            for i in top_idx
            if level1[i] > 0
        ]

    def search_by_image(
        self,
        image_input: Union[str, np.ndarray, Image.Image],
        top_k: int = 5,
        is_photo: bool = True,
        deduplicate_words: bool = True,
        alnum_only: bool = True,
    ) -> ImageSearchResponse:
        """Method B: Retrieve IAM words purely from image features (never uses transcription)."""
        if self.visual_model is None:
            raise RuntimeError("No trained visual_model attached for Method B image search.")

        X, prep = self.extract_query_features(image_input, is_photo=is_photo)
        pred_phoc = self.visual_model.predict_phoc(X, mode=self.prediction_mode)[0]

        matches = self._rank_gallery(
            query_phoc=pred_phoc,
            top_k=top_k,
            deduplicate_words=deduplicate_words,
            alnum_only=alnum_only,
        )
        top_chars = self._summarize_predicted_chars(pred_phoc)
        return ImageSearchResponse(
            matches=matches,
            predicted_phoc=pred_phoc,
            preprocessed=prep,
            top_predicted_chars=top_chars,
        )
