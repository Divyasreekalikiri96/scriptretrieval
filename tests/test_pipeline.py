"""Unit and integration tests for Stages 2-7 (pure classical CV/ML, no DL)."""

import os
import sys
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.dataset import create_writer_independent_splits
from src.evaluation import evaluate_retrieval_predictions, evaluate_typed_text_retrieval
from src.features import (
    FeatureReductionPipeline,
    SpatialPyramidBoVWExtractor,
    extract_baseline_hog,
    extract_spatial_pyramid_hog,
)
from src.models import LinearSVMPHOCModel, LogisticSGDPHOCModel, PLSPHOCModel, RidgePHOCModel
from src.phoc import build_phoc_config, encode_words, generate_phoc
from src.preprocessing import prepare_legacy_hog_image, preprocess_word_image
from src.retrieval import HandwrittenRetrievalSystem


def _make_synthetic_word_image(
    text: str,
    width: int = 240,
    height: int = 90,
    bg_level: int = 245,
    ink_level: int = 30,
    add_speck: bool = False,
    gradient_shadow: bool = False,
) -> np.ndarray:
    """Render synthetic handwritten-like word image for deterministic offline tests."""
    pil = Image.new("L", (width, height), bg_level)
    draw = ImageDraw.Draw(pil)
    try:
        font = ImageFont.truetype("arial.ttf", 34)
    except Exception:
        font = ImageFont.load_default()
    draw.text((40, 22), text, fill=ink_level, font=font)
    arr = np.array(pil, dtype=np.float32)
    if gradient_shadow:
        x_grad = np.linspace(0.75, 1.0, width, dtype=np.float32)[None, :]
        arr = np.clip(arr * x_grad, 0, 255)
    if add_speck:
        arr[4:8, 6:10] = 20.0  # corner dust speck
    return arr.astype(np.uint8)


def test_phoc_unigrams_and_bigrams():
    cfg = build_phoc_config(["hello", "hell", "world", "from", "form"], num_bigrams=5)
    assert cfg.total_dim == sum(cfg.unigram_levels) * len(cfg.characters) + sum(cfg.bigram_levels) * len(cfg.bigrams)
    p_hello = generate_phoc("Hello", cfg)
    p_hello_lower = generate_phoc("hello", cfg)
    assert np.array_equal(p_hello, p_hello_lower)
    assert p_hello.sum() > 0

    # Empty string safety
    p_empty = generate_phoc("   ", cfg)
    assert p_empty.sum() == 0

    # Bigrams distinguish 'from' vs 'form'
    p_from = generate_phoc("from", cfg)
    p_form = generate_phoc("form", cfg)
    assert not np.array_equal(p_from, p_form)


def test_writer_independent_splits_zero_overlap(tmp_path):
    rows = []
    for w_idx in range(20):
        for k in range(5):
            rows.append(
                {
                    "word_id": f"f{w_idx:02d}-000-00-{k:02d}",
                    "form_id": f"f{w_idx:02d}-000",
                    "writer_id": f"writer_{w_idx:03d}",
                    "status": "ok",
                    "transcription": ["hello", "world", "test", "word", "hand"][k],
                    "rel_path": f"f{w_idx:02d}/f{w_idx:02d}-000/f{w_idx:02d}-000-00-{k:02d}.png",
                    "image_path": "dummy.png",
                }
            )
    df = pd.DataFrame(rows)
    tr, va, te, summary = create_writer_independent_splits(df, str(tmp_path))
    assert len(tr) + len(va) + len(te) == len(df)
    assert summary["overlap_train_val"] == 0
    assert summary["overlap_train_test"] == 0
    assert summary["overlap_val_test"] == 0
    assert set(tr["writer_id"]).isdisjoint(set(va["writer_id"]))
    assert set(tr["writer_id"]).isdisjoint(set(te["writer_id"]))
    assert set(va["writer_id"]).isdisjoint(set(te["writer_id"]))


def test_unified_preprocessing_removes_specks_and_shadows():
    photo = _make_synthetic_word_image(
        "Hello", width=360, height=140, bg_level=185, ink_level=35, add_speck=True, gradient_shadow=True
    )
    prep = preprocess_word_image(photo, target_height=48, target_width=160, is_photo=True)
    assert prep.gray_norm.shape == (48, 160)
    assert prep.binary_mask.shape == (48, 160)
    # Background must be pure white (1.0), foreground density realistic (< 35%, not 45% black box!)
    assert prep.gray_norm[0, 0] == 1.0
    assert 0.02 < prep.fg_density < 0.35
    # Corner speck at (x=6..10, y=4..8) must NOT drag crop_box top-left to (0, 0)
    x1, y1, _, _ = prep.crop_box
    assert x1 > 15 and y1 > 10


def test_classical_features_and_models_end_to_end(tmp_path):
    vocab = ["hello", "world", "apple", "river", "house", "stone"]
    imgs = []
    words = []
    ids = []
    paths = []

    for rep in range(4):
        for w in vocab:
            arr = _make_synthetic_word_image(w, bg_level=240 - rep * 5)
            p = tmp_path / f"{w}_{rep}.png"
            Image.fromarray(arr).save(p)
            paths.append(str(p))
            words.append(w)
            ids.append(f"id-{w}-{rep}")
            imgs.append(preprocess_word_image(str(p), target_height=48, target_width=160, is_photo=False))

    phoc_cfg = build_phoc_config(words, num_bigrams=10)
    Y = encode_words(words, phoc_cfg)

    X_hog = np.vstack([extract_spatial_pyramid_hog(im) for im in imgs])
    assert X_hog.shape == (len(imgs), 4098)

    bovw = SpatialPyramidBoVWExtractor(n_clusters=16, levels=(1, 2)).fit(imgs)
    X_bovw = bovw.transform(imgs)
    assert X_bovw.shape == (len(imgs), 48)

    pipe = FeatureReductionPipeline(n_components=12).fit(X_hog)
    X_red = pipe.transform(X_hog)
    assert X_red.shape == (len(imgs), 12)

    for model in (
        RidgePHOCModel(alpha=1.0),
        LinearSVMPHOCModel(C=1.0, n_jobs=1),
        LogisticSGDPHOCModel(alpha=1e-3, n_jobs=1),
        PLSPHOCModel(n_components=6),
    ):
        model.fit(X_red, Y)
        pred = model.predict_phoc(X_red)
        assert pred.shape == Y.shape
        assert np.all(np.isfinite(pred))

    # Retrieval system (Method A & Method B)
    ridge = RidgePHOCModel(alpha=1.0).fit(X_red, Y)
    system = HandwrittenRetrievalSystem(
        gallery_phoc=Y,
        gallery_word_ids=ids,
        gallery_words=words,
        gallery_image_paths=paths,
        phoc_config=phoc_cfg,
        visual_model=ridge,
        feature_pipeline=pipe,
        feature_method="sp_hog",
    )

    text_matches = system.search_by_text("hello", top_k=3, deduplicate_words=True)
    assert text_matches[0].transcription == "hello"
    assert abs(text_matches[0].similarity - 1.0) < 1e-5

    # Method B on synthetic photo (no transcription passed!)
    query_photo = _make_synthetic_word_image("hello", bg_level=190, add_speck=True, gradient_shadow=True)
    img_resp = system.search_by_image(query_photo, top_k=3, is_photo=True, deduplicate_words=True)
    assert len(img_resp.matches) == 3
    assert img_resp.predicted_phoc.shape == (phoc_cfg.total_dim,)

    # Evaluation metrics
    m_a = evaluate_typed_text_retrieval(Y, words, phoc_cfg, max_queries=6)
    assert m_a["precision_at_1"] == 1.0
    assert m_a["map"] == 1.0

    pred_all = ridge.predict_phoc(X_red)
    m_b = evaluate_retrieval_predictions(pred_all, Y, words, words, exclude_self=True)
    assert 0.0 <= m_b["map"] <= 1.0
    assert m_b["num_queries"] == len(words)


def test_vercel_flask_app_and_lite_engine(tmp_path):
    """Verify lightweight Vercel Flask app & pure-NumPy/Pillow engine without cv2/sklearn."""
    import io
    import app as vercel_app
    from src.lite_engine import generate_phoc_lite

    assert os.path.isdir(vercel_app.ASSETS_DIR), "demo_assets directory must exist"
    client = vercel_app.app.test_client()

    r_home = client.get("/")
    assert r_home.status_code == 200
    assert b"IAM Handwritten Word Retrieval System" in r_home.data

    r_health = client.get("/api/health")
    assert r_health.status_code == 200
    assert r_health.get_json()["status"] == "ok"

    # Method A: Typed Text Search
    r_text = client.post("/api/search-text", json={"query": "hello", "top_k": 5, "deduplicate": True})
    assert r_text.status_code == 200
    matches_a = r_text.get_json()["matches"]
    assert len(matches_a) == 5
    assert matches_a[0]["transcription"].lower() == "hello"
    assert abs(matches_a[0]["similarity"] - 1.0) < 1e-4

    # Check PHOC parity between full src/phoc.py and lite_engine
    engine = vercel_app.get_engine()
    from src.phoc import PHOCConfig, generate_phoc
    cfg = PHOCConfig(
        characters=engine.phoc_config["characters"],
        bigrams=engine.phoc_config["bigrams"],
        unigram_levels=tuple(engine.phoc_config["unigram_levels"]),
        bigram_levels=tuple(engine.phoc_config["bigram_levels"]),
        overlap_threshold=float(engine.phoc_config["overlap_threshold"]),
    )
    assert np.allclose(generate_phoc("hello", cfg), generate_phoc_lite("hello", engine.phoc_config))

    # Method B: Handwritten Image Search (no transcription passed)
    photo = _make_synthetic_word_image("hello", bg_level=190, add_speck=True, gradient_shadow=True)
    buf = io.BytesIO()
    Image.fromarray(photo).save(buf, format="PNG")
    buf.seek(0)
    r_img = client.post(
        "/api/search-image",
        data={"image": (buf, "query.png"), "top_k": "5", "is_photo": "true", "deduplicate": "true"},
        content_type="multipart/form-data",
    )
    assert r_img.status_code == 200
    payload = r_img.get_json()
    assert len(payload["matches"]) == 5
    assert payload["preprocessed_data_url"].startswith("data:image/png;base64,")
    assert 0.01 < payload["fg_density"] < 0.40

