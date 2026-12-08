"""Stage 4: Classical visual feature extractors (SP-HOG, BoVW-SIFT, PCA/SVD) - zero DL."""

import os
from typing import Dict, List, Optional, Sequence, Tuple, Union

import cv2
import joblib
import numpy as np
from skimage.feature import hog
from sklearn.cluster import MiniBatchKMeans
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import Normalizer, StandardScaler

from src.preprocessing import PreprocessedWord, prepare_legacy_hog_image, preprocess_word_image


def _l2_normalize_vec(v: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    norm = float(np.linalg.norm(v))
    if norm < eps:
        return v
    return v / norm


def _power_l2_normalize(v: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    signed_sqrt = np.sign(v) * np.sqrt(np.abs(v))
    return _l2_normalize_vec(signed_sqrt, eps=eps)


def extract_baseline_hog(gray_128x32: np.ndarray) -> np.ndarray:
    """Original notebook 128x32 HOG extractor (7,812 dims) for fair baseline comparison."""
    feats = hog(
        gray_128x32,
        orientations=9,
        pixels_per_cell=(4, 4),
        cells_per_block=(2, 2),
        block_norm="L2-Hys",
        feature_vector=True,
    )
    return feats.astype(np.float32)


def extract_phoc_pyramid_gradients(
    ink_norm: np.ndarray,
    levels: Tuple[int, ...] = (1, 2, 3, 4, 5),
    orientations: int = 9,
) -> np.ndarray:
    """Compute orientation histograms aligned to PHOC horizontal levels x vertical zones.

    Splits the canonical word into PHOC horizontal regions (1+2+3+4+5 = 15) and
    4 vertical bands (full height, upper ascender, core x-height, lower descender).
    Output dimension: 15 * 4 * 9 = 540 dims.
    """
    gx = cv2.Sobel(ink_norm, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(ink_norm, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.hypot(gx, gy)
    angle = np.rad2deg(np.arctan2(gy, gx)) % 180.0  # unsigned [0, 180)

    bin_width = 180.0 / orientations
    bin_float = angle / bin_width
    bin0 = np.floor(bin_float).astype(np.int32) % orientations
    bin1 = (bin0 + 1) % orientations
    frac = bin_float - np.floor(bin_float)
    w0 = mag * (1.0 - frac)
    w1 = mag * frac

    h, w = ink_norm.shape
    # Build per-pixel soft orientation maps: shape (orientations, H, W)
    ori_maps = np.zeros((orientations, h, w), dtype=np.float32)
    for b in range(orientations):
        ori_maps[b] = np.where(bin0 == b, w0, 0.0) + np.where(bin1 == b, w1, 0.0)

    y_bands = [
        (0, h),
        (0, max(1, h // 3)),
        (h // 3, max(h // 3 + 1, (2 * h) // 3)),
        ((2 * h) // 3, h),
    ]

    blocks: List[np.ndarray] = []
    for level in levels:
        for reg in range(level):
            x1 = int(round(reg * w / level))
            x2 = max(x1 + 1, int(round((reg + 1) * w / level)))
            for y1, y2 in y_bands:
                hist = ori_maps[:, y1:y2, x1:x2].sum(axis=(1, 2))
                blocks.append(_power_l2_normalize(hist))

    return np.concatenate(blocks).astype(np.float32)


def extract_structural_profiles(word: PreprocessedWord) -> np.ndarray:
    """Extract classical geometric, projection, contour, and transition features (138 dims)."""
    ink = word.ink_norm
    mask = (word.binary_mask > 0).astype(np.float32)
    h, w = ink.shape

    # 1. Vertical projection profile (32 horizontal bins)
    v_proj = ink.mean(axis=0)
    v_bins = np.array([seg.mean() for seg in np.array_split(v_proj, 32)], dtype=np.float32)

    # 2. Horizontal projection profile (16 vertical bins)
    h_proj = ink.mean(axis=1)
    h_bins = np.array([seg.mean() for seg in np.array_split(h_proj, 16)], dtype=np.float32)

    # 3. Upper and lower contour profiles (32 + 32 = 64 bins)
    has_ink = mask.sum(axis=0) > 0
    y_indices = np.arange(h, dtype=np.float32)[:, None]
    upper = np.where(has_ink, np.argmax(mask > 0, axis=0) / float(h), 1.0)
    lower = np.where(has_ink, (h - 1 - np.argmax(mask[::-1] > 0, axis=0)) / float(h), 0.0)
    upper_bins = np.array([seg.mean() for seg in np.array_split(upper, 32)], dtype=np.float32)
    lower_bins = np.array([seg.mean() for seg in np.array_split(lower, 32)], dtype=np.float32)

    # 4. Stroke crossing / transition counts (16 vertical slices + 8 horizontal slices = 24 dims)
    v_trans = np.abs(np.diff(mask, axis=0, prepend=0)).sum(axis=0) / float(h)
    h_trans = np.abs(np.diff(mask, axis=1, prepend=0)).sum(axis=1) / float(w)
    v_trans_bins = np.array([seg.mean() for seg in np.array_split(v_trans, 16)], dtype=np.float32)
    h_trans_bins = np.array([seg.mean() for seg in np.array_split(h_trans, 8)], dtype=np.float32)

    # 5. Global aspect ratio & ink density (2 dims)
    scalars = np.array(
        [np.log1p(word.orig_aspect_ratio) / 3.0, word.fg_density],
        dtype=np.float32,
    )

    vec = np.concatenate(
        [
            _l2_normalize_vec(v_bins),
            _l2_normalize_vec(h_bins),
            _l2_normalize_vec(upper_bins),
            _l2_normalize_vec(lower_bins),
            _l2_normalize_vec(v_trans_bins),
            _l2_normalize_vec(h_trans_bins),
            scalars,
        ]
    )
    return vec.astype(np.float32)


def extract_spatial_pyramid_hog(word: PreprocessedWord) -> np.ndarray:
    """Combine PHOC-aligned gradient pyramid, dense grid HOG, and structural profiles.

    On 48x160 canonical image:
    - PHOC gradient pyramid: 540 dims
    - Dense HOG (8x8 cells, 2x2 blocks): 3,420 dims
    - Structural & geometric profiles: 138 dims
    Total: 4,098 dims (L2-normalized).
    """
    pyramid_grad = extract_phoc_pyramid_gradients(word.ink_norm)
    dense_hog = hog(
        word.ink_norm,
        orientations=9,
        pixels_per_cell=(8, 8),
        cells_per_block=(2, 2),
        block_norm="L2-Hys",
        feature_vector=True,
    ).astype(np.float32)
    dense_hog = _l2_normalize_vec(dense_hog)
    struct = extract_structural_profiles(word)

    combined = np.concatenate([pyramid_grad, dense_hog, struct]).astype(np.float32)
    return _l2_normalize_vec(combined)


def _dense_sift_descriptors(
    ink_norm: np.ndarray,
    step: int = 8,
    kp_size: float = 10.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Extract dense SIFT descriptors on a regular grid over the canonical word image."""
    sift = cv2.SIFT_create()
    img_u8 = np.clip(ink_norm * 255.0, 0, 255).astype(np.uint8)
    h, w = img_u8.shape
    keypoints = [
        cv2.KeyPoint(float(x), float(y), kp_size)
        for y in range(step // 2, h, step)
        for x in range(step // 2, w, step)
    ]
    kps, desc = sift.compute(img_u8, keypoints)
    if desc is None or len(desc) == 0:
        return np.zeros((0, 2), dtype=np.float32), np.zeros((0, 128), dtype=np.float32)
    coords = np.array([kp.pt for kp in kps], dtype=np.float32)
    # RootSIFT normalization (L1 + sqrt + L2)
    desc = desc.astype(np.float32)
    desc /= np.maximum(desc.sum(axis=1, keepdims=True), 1e-8)
    desc = np.sqrt(desc)
    return coords, desc


class SpatialPyramidBoVWExtractor:
    """Classical Dense-SIFT + Spatial Pyramid Bag-of-Visual-Words over PHOC levels."""

    def __init__(
        self,
        n_clusters: int = 128,
        levels: Tuple[int, ...] = (1, 2, 3),
        step: int = 8,
        kp_size: float = 10.0,
        random_state: int = 42,
    ) -> None:
        self.n_clusters = n_clusters
        self.levels = levels
        self.step = step
        self.kp_size = kp_size
        self.random_state = random_state
        self.kmeans: Optional[MiniBatchKMeans] = None

    @property
    def output_dim(self) -> int:
        return sum(self.levels) * self.n_clusters

    def fit(self, words: Sequence[PreprocessedWord], max_descriptors: int = 120000) -> "SpatialPyramidBoVWExtractor":
        rng = np.random.default_rng(self.random_state)
        desc_pool: List[np.ndarray] = []
        total = 0
        indices = np.arange(len(words))
        rng.shuffle(indices)
        for idx in indices:
            _, desc = _dense_sift_descriptors(words[int(idx)].ink_norm, step=self.step, kp_size=self.kp_size)
            if len(desc) > 0:
                desc_pool.append(desc)
                total += len(desc)
            if total >= max_descriptors:
                break
        if not desc_pool:
            raise ValueError("No SIFT descriptors extracted to fit BoVW codebook.")
        all_desc = np.vstack(desc_pool)[:max_descriptors]
        self.kmeans = MiniBatchKMeans(
            n_clusters=self.n_clusters,
            batch_size=2048,
            random_state=self.random_state,
            n_init=3,
        )
        self.kmeans.fit(all_desc)
        return self

    def transform_one(self, word: PreprocessedWord) -> np.ndarray:
        if self.kmeans is None:
            raise RuntimeError("BoVW codebook is not fitted.")
        w = float(word.ink_norm.shape[1])
        coords, desc = _dense_sift_descriptors(word.ink_norm, step=self.step, kp_size=self.kp_size)
        if len(desc) == 0:
            return np.zeros(self.output_dim, dtype=np.float32)

        assignments = self.kmeans.predict(desc)
        xs = coords[:, 0] / max(1.0, w)
        blocks: List[np.ndarray] = []
        for level in self.levels:
            for reg in range(level):
                lo, hi = reg / level, (reg + 1) / level
                sel = (xs >= lo) & (xs < hi if reg < level - 1 else xs <= hi)
                hist = np.zeros(self.n_clusters, dtype=np.float32)
                if np.any(sel):
                    counts = np.bincount(assignments[sel], minlength=self.n_clusters)
                    hist[: self.n_clusters] = counts[: self.n_clusters]
                blocks.append(_power_l2_normalize(hist))
        return _l2_normalize_vec(np.concatenate(blocks).astype(np.float32))

    def transform(self, words: Sequence[PreprocessedWord]) -> np.ndarray:
        return np.vstack([self.transform_one(w) for w in words]).astype(np.float32)


class FeatureReductionPipeline:
    """Classical TruncatedSVD / StandardScaler / L2-Normalizer pipeline fitted strictly on train."""

    def __init__(
        self,
        n_components: Optional[int] = 512,
        standardize: bool = True,
        l2_normalize: bool = True,
        random_state: int = 42,
    ) -> None:
        self.n_components = n_components
        self.standardize = standardize
        self.l2_normalize = l2_normalize
        self.random_state = random_state
        self.svd: Optional[TruncatedSVD] = None
        self.scaler: Optional[StandardScaler] = None
        self.normalizer = Normalizer(norm="l2") if l2_normalize else None

    def fit(self, X_train: np.ndarray) -> "FeatureReductionPipeline":
        X = X_train.astype(np.float32, copy=False)
        if self.n_components is not None and self.n_components < min(X.shape[0], X.shape[1]):
            self.svd = TruncatedSVD(n_components=self.n_components, random_state=self.random_state)
            X = self.svd.fit_transform(X).astype(np.float32)
        if self.standardize:
            self.scaler = StandardScaler()
            X = self.scaler.fit_transform(X).astype(np.float32)
        if self.normalizer is not None:
            self.normalizer.fit(X)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        Z = X.astype(np.float32, copy=False)
        if self.svd is not None:
            Z = self.svd.transform(Z).astype(np.float32)
        if self.scaler is not None:
            Z = self.scaler.transform(Z).astype(np.float32)
        if self.normalizer is not None:
            Z = self.normalizer.transform(Z).astype(np.float32)
        return Z

    def fit_transform(self, X_train: np.ndarray) -> np.ndarray:
        return self.fit(X_train).transform(X_train)

    def save(self, path: str) -> str:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        joblib.dump(self, path)
        return path

    @classmethod
    def load(cls, path: str) -> "FeatureReductionPipeline":
        return joblib.load(path)


def extract_features_batch(
    image_paths: Sequence[str],
    method: str = "sp_hog",
    target_height: int = 48,
    target_width: int = 160,
    is_photo: bool = False,
    bovw_extractor: Optional[SpatialPyramidBoVWExtractor] = None,
    show_progress: bool = True,
) -> np.ndarray:
    """Extract classical visual features for a list of image paths."""
    iterator = image_paths
    if show_progress:
        try:
            from tqdm.auto import tqdm

            iterator = tqdm(image_paths, desc=f"Extracting {method}")
        except ImportError:
            pass

    feats: List[np.ndarray] = []
    for path in iterator:
        if method == "baseline_hog":
            img = prepare_legacy_hog_image(path)
            feats.append(extract_baseline_hog(img))
        elif method == "sp_hog":
            prep = preprocess_word_image(
                path, target_height=target_height, target_width=target_width, is_photo=is_photo
            )
            feats.append(extract_spatial_pyramid_hog(prep))
        elif method == "sp_bovw":
            if bovw_extractor is None:
                raise ValueError("bovw_extractor must be provided when method='sp_bovw'")
            prep = preprocess_word_image(
                path, target_height=target_height, target_width=target_width, is_photo=is_photo
            )
            feats.append(bovw_extractor.transform_one(prep))
        elif method == "sp_hybrid":
            if bovw_extractor is None:
                raise ValueError("bovw_extractor must be provided when method='sp_hybrid'")
            prep = preprocess_word_image(
                path, target_height=target_height, target_width=target_width, is_photo=is_photo
            )
            f1 = extract_spatial_pyramid_hog(prep)
            f2 = bovw_extractor.transform_one(prep)
            feats.append(_l2_normalize_vec(np.concatenate([f1, f2]).astype(np.float32)))
        else:
            raise ValueError(f"Unknown feature method: {method}")

    return np.vstack(feats).astype(np.float32)
