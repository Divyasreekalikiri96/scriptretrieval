"""Build compact demo gallery + pure-NumPy classical Ridge PHOC weights for Vercel deployment."""

import json
import os
import sys
from typing import Dict, List, Optional, Sequence

import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.features import FeatureReductionPipeline
from src.lite_engine import extract_sp_hog_lite, preprocess_word_image_lite
from src.models import RidgePHOCModel
from src.phoc import PHOCConfig, build_phoc_config, encode_words


DEMO_WORDS: List[str] = [
    "hello", "hell", "help", "held", "world", "word", "words", "hand", "handwriting",
    "writing", "write", "written", "read", "book", "paper", "note", "letter", "pen",
    "image", "photo", "search", "retrieve", "retrieval", "query", "result", "rank",
    "score", "match", "vector", "cosine", "ridge", "model", "feature", "python",
    "script", "english", "computer", "vision", "machine", "learning", "classical",
    "system", "london", "house", "home", "water", "light", "time", "people", "school",
    "work", "data", "test", "train", "class", "learn", "text", "macleod", "number",
    "first", "second", "third", "great", "small", "large", "clean", "white", "black",
    "green", "river", "stone", "apple", "table", "chair", "music", "smile", "friend",
    "family", "happy", "peace",
]


def _discover_fonts(sizes: Sequence[int] = (28, 34, 40)) -> List[ImageFont.ImageFont]:
    candidates = [
        r"C:\Windows\Fonts\segoepr.ttf",   # Segoe Print (handwritten print)
        r"C:\Windows\Fonts\segoesc.ttf",   # Segoe Script (cursive handwriting)
        r"C:\Windows\Fonts\comic.ttf",     # Comic Sans
        r"C:\Windows\Fonts\georgia.ttf",
        r"C:\Windows\Fonts\arial.ttf",
        r"C:\Windows\Fonts\calibri.ttf",
    ]
    loaded: List[ImageFont.ImageFont] = []
    for path in candidates:
        if os.path.isfile(path):
            for sz in sizes:
                try:
                    loaded.append(ImageFont.truetype(path, sz))
                except Exception:
                    pass
    if not loaded:
        loaded.append(ImageFont.load_default())
    return loaded


def _render_word_sample(
    text: str,
    font: ImageFont.ImageFont,
    rng: np.random.Generator,
    angle: float = 0.0,
    ink_val: int = 25,
    bg_val: int = 248,
) -> Image.Image:
    canvas = Image.new("L", (420, 120), int(bg_val))
    draw = ImageDraw.Draw(canvas)
    draw.text((24, 24), text, fill=int(ink_val), font=font)
    if abs(angle) > 0.2:
        canvas = canvas.rotate(angle, resample=Image.Resampling.BILINEAR, fillcolor=int(bg_val))

    arr = np.array(canvas, dtype=np.float32)
    noise = rng.normal(0.0, 2.5, size=arr.shape).astype(np.float32)
    arr = np.clip(arr + noise, 0, 255).astype(np.uint8)

    # Tight crop with small margin so gallery thumbnails look crisp
    ys, xs = np.where(arr < (bg_val - 25))
    if ys.size > 0:
        x1 = max(0, int(xs.min()) - 8)
        y1 = max(0, int(ys.min()) - 8)
        x2 = min(arr.shape[1], int(xs.max()) + 9)
        y2 = min(arr.shape[0], int(ys.max()) + 9)
        arr = arr[y1:y2, x1:x2]
    return Image.fromarray(arr)


def export_for_vercel(
    feat_pipeline: FeatureReductionPipeline,
    ridge_model: RidgePHOCModel,
    phoc_config: PHOCConfig,
    gallery_images: Sequence[Image.Image],
    gallery_words: Sequence[str],
    gallery_ids: Sequence[str],
    out_dir: str,
) -> None:
    """Save compact pure-NumPy weights, PHOC config, gallery PHOCs, and gallery PNGs."""
    img_dir = os.path.join(out_dir, "images")
    os.makedirs(img_dir, exist_ok=True)
    phoc_config.save(os.path.join(out_dir, "phoc_config.json"))

    gallery_phoc = encode_words(gallery_words, phoc_config)
    np.save(os.path.join(out_dir, "gallery_phoc.npy"), gallery_phoc)

    items = []
    for wid, word, pil_img in zip(gallery_ids, gallery_words, gallery_images):
        rel = f"images/{wid}.png"
        pil_img.save(os.path.join(out_dir, rel), optimize=True)
        items.append({"word_id": wid, "transcription": word, "image_rel_path": rel})

    with open(os.path.join(out_dir, "gallery_meta.json"), "w", encoding="utf-8") as f:
        json.dump({"mode": "demo", "count": len(items), "items": items}, f, indent=2)

    np.savez_compressed(
        os.path.join(out_dir, "model_weights.npz"),
        svd_components=feat_pipeline.svd.components_.astype(np.float32)
        if feat_pipeline.svd is not None
        else np.empty((0, 0), dtype=np.float32),
        scaler_mean=feat_pipeline.scaler.mean_.astype(np.float32)
        if feat_pipeline.scaler is not None
        else np.empty((0,), dtype=np.float32),
        scaler_scale=feat_pipeline.scaler.scale_.astype(np.float32)
        if feat_pipeline.scaler is not None
        else np.empty((0,), dtype=np.float32),
        # Ridge.coef_ is (n_targets, n_features); transpose to (n_features, n_targets)
        ridge_coef=ridge_model.model.coef_.T.astype(np.float32),
        ridge_intercept=ridge_model.model.intercept_.astype(np.float32),
    )


def build_demo_assets(out_dir: str = "demo_assets", iam_hello_path: Optional[str] = None) -> None:
    rng = np.random.default_rng(42)
    fonts = _discover_fonts()

    # Build gallery (1 clean handwritten-font sample per word + real IAM hello if provided)
    gallery_imgs: List[Image.Image] = []
    gallery_words: List[str] = []
    gallery_ids: List[str] = []

    if iam_hello_path and os.path.isfile(iam_hello_path):
        gallery_imgs.append(Image.open(iam_hello_path).convert("L"))
        gallery_words.append("hello")
        gallery_ids.append("iam_n03-082-01-07")

    for i, w in enumerate(DEMO_WORDS):
        # Mix title-case and lowercase naturally
        label = w.capitalize() if (i % 4 == 0) else w
        font = fonts[i % len(fonts)]
        img = _render_word_sample(label, font, rng, angle=float(rng.uniform(-2.5, 2.5)), bg_val=248)
        gallery_imgs.append(img)
        gallery_words.append(label)
        gallery_ids.append(f"demo_{i:03d}_{w}")

    # Build PHOC config & training set across multiple fonts/angles/cases for Ridge generalization
    phoc_cfg = build_phoc_config(DEMO_WORDS, num_bigrams=50)
    train_feats = []
    train_words = []

    for w in DEMO_WORDS:
        for f_idx, font in enumerate(fonts):
            for variant in range(2):
                text_var = w.capitalize() if (variant == 1) else w
                angle = float(rng.uniform(-4.5, 4.5))
                ink_v = int(rng.integers(15, 55))
                bg_v = int(rng.integers(230, 252))
                img = _render_word_sample(text_var, font, rng, angle=angle, ink_val=ink_v, bg_val=bg_v)
                prep = preprocess_word_image_lite(img, is_photo=False)
                feat = extract_sp_hog_lite(prep)
                train_feats.append(feat)
                train_words.append(w)

    X_train_raw = np.vstack(train_feats).astype(np.float32)
    Y_train = encode_words(train_words, phoc_cfg)

    n_comp = min(160, X_train_raw.shape[0] - 1, X_train_raw.shape[1])
    pipe = FeatureReductionPipeline(n_components=n_comp, standardize=True, l2_normalize=True, random_state=42)
    X_train = pipe.fit_transform(X_train_raw)

    ridge = RidgePHOCModel(alpha=5.0).fit(X_train, Y_train)
    export_for_vercel(pipe, ridge, phoc_cfg, gallery_imgs, gallery_words, gallery_ids, out_dir)
    print(f"Built demo assets in '{out_dir}': gallery={len(gallery_words)}, train={len(train_words)}, svd={n_comp}")


if __name__ == "__main__":
    build_demo_assets()
