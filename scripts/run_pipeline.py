"""End-to-end restart-safe CLI pipeline for Stages 2-7 (Colab or local)."""

import argparse
import json
import os

import numpy as np

from src.config import ProjectConfig
from src.dataset import (
    create_writer_independent_splits,
    extract_archives_if_needed,
    filter_dataset,
    load_splits,
    parse_words_metadata,
    parse_xml_writers,
)
from src.evaluation import evaluate_retrieval_predictions, evaluate_typed_text_retrieval
from src.features import (
    FeatureReductionPipeline,
    SpatialPyramidBoVWExtractor,
    extract_features_batch,
    _l2_normalize_vec,
)
from src.models import (
    LinearSVMPHOCModel,
    LogisticSGDPHOCModel,
    PLSPHOCModel,
    RidgePHOCModel,
    tune_ridge_on_validation,
)
from src.phoc import build_or_load_phoc_databases
from src.preprocessing import preprocess_word_image


def load_or_extract_features(
    cfg: ProjectConfig,
    train_df,
    val_df,
    test_df,
    method: str = "sp_hog",
    force: bool = False,
):
    """Extract and cache raw visual features on Drive to avoid repeated computation."""
    os.makedirs(cfg.features_dir, exist_ok=True)
    tr_path = os.path.join(cfg.features_dir, f"train_{method}.npy")
    va_path = os.path.join(cfg.features_dir, f"val_{method}.npy")
    te_path = os.path.join(cfg.features_dir, f"test_{method}.npy")
    bovw_path = os.path.join(cfg.models_dir, "bovw_codebook.joblib")

    bovw_extractor = None
    if method in ("sp_bovw", "sp_hybrid"):
        if not force and os.path.isfile(bovw_path):
            import joblib

            bovw_extractor = joblib.load(bovw_path)
        else:
            sample_paths = train_df["image_path"].sample(
                n=min(4000, len(train_df)), random_state=cfg.random_state
            )
            prep_samples = [
                preprocess_word_image(p, cfg.target_height, cfg.target_width, is_photo=False)
                for p in sample_paths
            ]
            bovw_extractor = SpatialPyramidBoVWExtractor(n_clusters=128).fit(prep_samples)
            import joblib

            joblib.dump(bovw_extractor, bovw_path)

    if (
        not force
        and os.path.isfile(tr_path)
        and os.path.isfile(va_path)
        and os.path.isfile(te_path)
    ):
        X_tr = np.load(tr_path)
        X_va = np.load(va_path)
        X_te = np.load(te_path)
        if len(X_tr) == len(train_df) and len(X_va) == len(val_df) and len(X_te) == len(test_df):
            return X_tr, X_va, X_te, bovw_extractor

    X_tr = extract_features_batch(
        train_df["image_path"].tolist(),
        method=method,
        target_height=cfg.target_height,
        target_width=cfg.target_width,
        bovw_extractor=bovw_extractor,
    )
    X_va = extract_features_batch(
        val_df["image_path"].tolist(),
        method=method,
        target_height=cfg.target_height,
        target_width=cfg.target_width,
        bovw_extractor=bovw_extractor,
    )
    X_te = extract_features_batch(
        test_df["image_path"].tolist(),
        method=method,
        target_height=cfg.target_height,
        target_width=cfg.target_width,
        bovw_extractor=bovw_extractor,
    )

    np.save(tr_path, X_tr)
    np.save(va_path, X_va)
    np.save(te_path, X_te)
    return X_tr, X_va, X_te, bovw_extractor


def main() -> None:
    parser = argparse.ArgumentParser(description="IAM PHOC Classical Retrieval Pipeline")
    parser.add_argument("--project-root", default="/content/drive/MyDrive/English_Script_Retrieval")
    parser.add_argument("--work-root", default="/content/iam_work")
    parser.add_argument("--feature-method", default="sp_hog", choices=["sp_hog", "sp_bovw", "sp_hybrid", "baseline_hog"])
    parser.add_argument("--pca-dim", type=int, default=512)
    parser.add_argument("--force-splits", action="store_true")
    parser.add_argument("--force-features", action="store_true")
    args = parser.parse_args()

    cfg = ProjectConfig(project_root=args.project_root, local_work_root=args.work_root)
    cfg.ensure_dirs()
    cfg.save()

    # Stage 2: Extract archives & build/load writer-independent splits
    extract_archives_if_needed(
        cfg.words_tgz_path, cfg.xml_tar_path, cfg.iam_images_dir, cfg.iam_xml_dir
    )
    splits_ready = all(
        os.path.isfile(os.path.join(cfg.splits_dir, f))
        for f in ("train.csv", "validation.csv", "test.csv")
    )
    if args.force_splits or not splits_ready:
        form_writer = parse_xml_writers(cfg.iam_xml_dir)
        raw_df = parse_words_metadata(cfg.words_txt_path, cfg.iam_images_dir, form_writer)
        clean_df = filter_dataset(raw_df, cfg.min_short_side, cfg.min_long_side)
        train_df, val_df, test_df, split_summary = create_writer_independent_splits(
            clean_df, cfg.splits_dir, cfg.val_size, cfg.test_fraction_of_temp, cfg.random_state
        )
        print("Created splits:", split_summary)
    else:
        train_df, val_df, test_df = load_splits(cfg.splits_dir, cfg.iam_images_dir)
        print(f"Loaded cached splits: train={len(train_df)}, val={len(val_df)}, test={len(test_df)}")

    # Stage 2b: PHOC databases
    phoc_cfg, train_phoc, val_phoc, test_phoc = build_or_load_phoc_databases(
        train_df["transcription"].tolist(),
        val_df["transcription"].tolist(),
        test_df["transcription"].tolist(),
        cfg.features_dir,
        num_bigrams=cfg.num_bigrams,
    )
    print(f"PHOC shape: train={train_phoc.shape}, val={val_phoc.shape}, test={test_phoc.shape}")

    # Stage 4: Visual features + PCA/SVD reduction
    X_tr_raw, X_va_raw, X_te_raw, _ = load_or_extract_features(
        cfg, train_df, val_df, test_df, method=args.feature_method, force=args.force_features
    )
    pipe_path = os.path.join(cfg.models_dir, f"feature_pipeline_{args.feature_method}.joblib")
    if os.path.isfile(pipe_path) and not args.force_features:
        pipe = FeatureReductionPipeline.load(pipe_path)
    else:
        pipe = FeatureReductionPipeline(n_components=args.pca_dim, random_state=cfg.random_state).fit(X_tr_raw)
        pipe.save(pipe_path)

    X_tr = pipe.transform(X_tr_raw)
    X_va = pipe.transform(X_va_raw)
    X_te = pipe.transform(X_te_raw)

    # Stage 5: Tune & compare classical visual-to-PHOC models on validation
    best_ridge, ridge_curve = tune_ridge_on_validation(
        X_tr, train_phoc, X_va, val_phoc, val_df["transcription"].tolist()
    )
    print("Ridge validation tuning:", ridge_curve)

    # Compare PLS and Linear SVM (optional fast comparison on validation)
    candidates = {"ridge": best_ridge}
    pls_model = PLSPHOCModel(n_components=128).fit(X_tr, train_phoc)
    candidates["pls_128"] = pls_model

    val_scores = {}
    best_name, best_model, best_map = None, None, -1.0
    for name, mdl in candidates.items():
        pred_val = mdl.predict_phoc(X_va, mode="clip_l2")
        res = evaluate_retrieval_predictions(
            pred_val, val_phoc, val_df["transcription"].tolist(), val_df["transcription"].tolist(),
            exclude_self=True, max_queries=2000,
        )
        val_scores[name] = res
        if res["map"] > best_map:
            best_map = res["map"]
            best_name = name
            best_model = mdl

    assert best_model is not None
    best_model.save(os.path.join(cfg.models_dir, "best_visual_phoc_model.joblib"))
    print(f"Selected best model '{best_name}' with val mAP={best_map:.4f}")

    # Stage 7: Held-out Test Evaluation (Method A & Method B)
    method_a_test = evaluate_typed_text_retrieval(
        test_phoc, test_df["transcription"].tolist(), phoc_cfg, max_queries=2000
    )
    pred_test = best_model.predict_phoc(X_te, mode="clip_l2")
    method_b_test = evaluate_retrieval_predictions(
        pred_test, test_phoc, test_df["transcription"].tolist(), test_df["transcription"].tolist(),
        exclude_self=True, max_queries=2000,
    )

    report = {
        "feature_method": args.feature_method,
        "selected_model": best_name,
        "ridge_validation_curve": ridge_curve,
        "validation_comparison": val_scores,
        "test_method_a_typed_text": method_a_test,
        "test_method_b_visual_image": method_b_test,
    }
    report_path = os.path.join(cfg.results_dir, "evaluation_report.json")
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print("Saved evaluation report:", report_path)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
