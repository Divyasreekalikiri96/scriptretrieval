"""Stage 5: Classical visual-to-PHOC prediction models and validation tuning (no DL)."""

import os
from typing import Dict, List, Optional, Sequence, Tuple

import joblib
import numpy as np
from sklearn.cross_decomposition import PLSRegression
from sklearn.linear_model import Ridge, SGDClassifier
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.svm import LinearSVC


def postprocess_phoc_predictions(
    raw_preds: np.ndarray,
    mode: str = "clip_l2",
) -> np.ndarray:
    """Convert raw model outputs into non-negative L2-normalized PHOC estimates."""
    preds = np.asarray(raw_preds, dtype=np.float32)
    if preds.ndim == 1:
        preds = preds.reshape(1, -1)

    if mode == "clip_l2":
        out = np.clip(preds, 0.0, None)
    elif mode == "sigmoid_l2":
        clipped = np.clip(preds, -20.0, 20.0)
        out = 1.0 / (1.0 + np.exp(-clipped))
    elif mode == "raw_l2":
        out = preds.copy()
    else:
        raise ValueError(f"Unknown postprocessing mode: {mode}")

    norms = np.linalg.norm(out, axis=1, keepdims=True)
    norms = np.maximum(norms, 1e-8)
    return (out / norms).astype(np.float32)


class BaseVisualPHOCModel:
    """Base interface for classical visual-to-PHOC predictors."""

    name: str = "base"

    def fit(self, X_train: np.ndarray, Y_train: np.ndarray) -> "BaseVisualPHOCModel":
        raise NotImplementedError

    def predict_raw(self, X: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def predict_phoc(self, X: np.ndarray, mode: str = "clip_l2") -> np.ndarray:
        return postprocess_phoc_predictions(self.predict_raw(X), mode=mode)

    def save(self, path: str) -> str:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        joblib.dump(self, path)
        return path

    @classmethod
    def load(cls, path: str) -> "BaseVisualPHOCModel":
        return joblib.load(path)


class RidgePHOCModel(BaseVisualPHOCModel):
    """Multi-output L2-regularized Ridge Regression mapping visual features to PHOC."""

    def __init__(self, alpha: float = 100.0, solver: str = "auto") -> None:
        self.alpha = float(alpha)
        self.solver = solver
        self.name = f"ridge_alpha_{alpha}"
        self.model = Ridge(alpha=self.alpha, solver=self.solver)

    def fit(self, X_train: np.ndarray, Y_train: np.ndarray) -> "RidgePHOCModel":
        self.model.fit(
            np.asarray(X_train, dtype=np.float32),
            np.asarray(Y_train, dtype=np.float32),
        )
        return self

    def predict_raw(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict(np.asarray(X, dtype=np.float32)).astype(np.float32)


class LinearSVMPHOCModel(BaseVisualPHOCModel):
    """Classical per-attribute Linear SVM (Almazan et al. style) over PHOC dimensions.

    Handles constant training PHOC columns internally so output shape always stays
    aligned with the full PHOC dimensionality.
    """

    def __init__(
        self,
        C: float = 1.0,
        loss: str = "squared_hinge",
        class_weight: Optional[str] = None,
        max_iter: int = 3000,
        n_jobs: int = -1,
        random_state: int = 42,
    ) -> None:
        self.C = float(C)
        self.loss = loss
        self.class_weight = class_weight
        self.max_iter = max_iter
        self.n_jobs = n_jobs
        self.random_state = random_state
        self.name = f"linear_svm_C_{C}"
        self.total_dims_: int = 0
        self.active_cols_: np.ndarray = np.array([], dtype=np.int64)
        self.constant_values_: np.ndarray = np.array([], dtype=np.float32)
        self.estimators_: List[Optional[LinearSVC]] = []

    def fit(self, X_train: np.ndarray, Y_train: np.ndarray) -> "LinearSVMPHOCModel":
        X = np.asarray(X_train, dtype=np.float32)
        Y = np.asarray(Y_train, dtype=np.uint8)
        self.total_dims_ = Y.shape[1]

        col_min = Y.min(axis=0)
        col_max = Y.max(axis=0)
        self.active_cols_ = np.where(col_min != col_max)[0]
        self.constant_values_ = col_min.astype(np.float32)

        def _fit_one(col_idx: int) -> LinearSVC:
            clf = LinearSVC(
                C=self.C,
                loss=self.loss,
                class_weight=self.class_weight,
                dual="auto",
                max_iter=self.max_iter,
                random_state=self.random_state,
            )
            clf.fit(X, Y[:, col_idx])
            return clf

        fitted = joblib.Parallel(n_jobs=self.n_jobs)(
            joblib.delayed(_fit_one)(int(c)) for c in self.active_cols_
        )
        self.estimators_ = fitted
        return self

    def predict_raw(self, X: np.ndarray) -> np.ndarray:
        X_arr = np.asarray(X, dtype=np.float32)
        n_samples = X_arr.shape[0]
        out = np.zeros((n_samples, self.total_dims_), dtype=np.float32)
        # Constant columns default to -5.0 for 0 and +5.0 for 1 (in margin space)
        const_mask = np.ones(self.total_dims_, dtype=bool)
        const_mask[self.active_cols_] = False
        out[:, const_mask] = np.where(self.constant_values_[const_mask] > 0.5, 5.0, -5.0)

        for col_idx, clf in zip(self.active_cols_, self.estimators_):
            out[:, col_idx] = clf.decision_function(X_arr).astype(np.float32)
        return out

    def predict_phoc(self, X: np.ndarray, mode: str = "sigmoid_l2") -> np.ndarray:
        return postprocess_phoc_predictions(self.predict_raw(X), mode=mode)


class LogisticSGDPHOCModel(BaseVisualPHOCModel):
    """Fast parallel L2-regularized Logistic Regression via SGDClassifier per active PHOC bit."""

    def __init__(
        self,
        alpha: float = 1e-4,
        max_iter: int = 1000,
        n_jobs: int = -1,
        random_state: int = 42,
    ) -> None:
        self.alpha = float(alpha)
        self.max_iter = max_iter
        self.n_jobs = n_jobs
        self.random_state = random_state
        self.name = f"sgd_logistic_alpha_{alpha}"
        self.total_dims_: int = 0
        self.active_cols_: np.ndarray = np.array([], dtype=np.int64)
        self.constant_values_: np.ndarray = np.array([], dtype=np.float32)
        self.estimators_: List[SGDClassifier] = []

    def fit(self, X_train: np.ndarray, Y_train: np.ndarray) -> "LogisticSGDPHOCModel":
        X = np.asarray(X_train, dtype=np.float32)
        Y = np.asarray(Y_train, dtype=np.uint8)
        self.total_dims_ = Y.shape[1]

        col_min = Y.min(axis=0)
        col_max = Y.max(axis=0)
        self.active_cols_ = np.where(col_min != col_max)[0]
        self.constant_values_ = col_min.astype(np.float32)

        def _fit_one(col_idx: int) -> SGDClassifier:
            clf = SGDClassifier(
                loss="log_loss",
                alpha=self.alpha,
                max_iter=self.max_iter,
                tol=1e-3,
                random_state=self.random_state,
            )
            clf.fit(X, Y[:, col_idx])
            return clf

        self.estimators_ = joblib.Parallel(n_jobs=self.n_jobs)(
            joblib.delayed(_fit_one)(int(c)) for c in self.active_cols_
        )
        return self

    def predict_raw(self, X: np.ndarray) -> np.ndarray:
        X_arr = np.asarray(X, dtype=np.float32)
        n_samples = X_arr.shape[0]
        out = np.zeros((n_samples, self.total_dims_), dtype=np.float32)
        const_mask = np.ones(self.total_dims_, dtype=bool)
        const_mask[self.active_cols_] = False
        out[:, const_mask] = self.constant_values_[const_mask]

        for col_idx, clf in zip(self.active_cols_, self.estimators_):
            out[:, col_idx] = clf.predict_proba(X_arr)[:, 1].astype(np.float32)
        return out

    def predict_phoc(self, X: np.ndarray, mode: str = "clip_l2") -> np.ndarray:
        return postprocess_phoc_predictions(self.predict_raw(X), mode=mode)


class PLSPHOCModel(BaseVisualPHOCModel):
    """Partial Least Squares regression projecting visual features into PHOC space."""

    def __init__(self, n_components: int = 128) -> None:
        self.n_components = int(n_components)
        self.name = f"pls_{n_components}"
        self.model = PLSRegression(n_components=self.n_components)

    def fit(self, X_train: np.ndarray, Y_train: np.ndarray) -> "PLSPHOCModel":
        n_comp = min(self.n_components, X_train.shape[0] - 1, X_train.shape[1], Y_train.shape[1])
        self.model = PLSRegression(n_components=max(1, n_comp))
        self.model.fit(
            np.asarray(X_train, dtype=np.float32),
            np.asarray(Y_train, dtype=np.float32),
        )
        return self

    def predict_raw(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict(np.asarray(X, dtype=np.float32)).astype(np.float32)


def _quick_val_retrieval_score(
    pred_phoc: np.ndarray,
    gallery_phoc: np.ndarray,
    query_words: Sequence[str],
    gallery_words: Sequence[str],
    exclude_self: bool = True,
    max_queries: int = 1000,
) -> Dict[str, float]:
    """Fast validation retrieval check (P@1, P@5, mAP) for hyperparameter selection."""
    q_norm = postprocess_phoc_predictions(pred_phoc, mode="raw_l2")
    g_norm = postprocess_phoc_predictions(gallery_phoc, mode="raw_l2")

    q_words_arr = np.array([str(w).strip().lower() for w in query_words])
    g_words_arr = np.array([str(w).strip().lower() for w in gallery_words])

    # Evaluate on alphanumeric words that have >= 1 other match in gallery
    valid_indices = []
    for i, w in enumerate(q_words_arr):
        if not w or not any(c.isalnum() for c in w):
            continue
        matches = int(np.sum(g_words_arr == w))
        if exclude_self:
            matches -= 1
        if matches >= 1:
            valid_indices.append(i)
        if len(valid_indices) >= max_queries:
            break

    if not valid_indices:
        return {"p1": 0.0, "p5": 0.0, "map": 0.0, "n_queries": 0}

    sel = np.array(valid_indices, dtype=np.int64)
    sims = cosine_similarity(q_norm[sel], g_norm)
    if exclude_self:
        for row_i, orig_i in enumerate(sel):
            sims[row_i, orig_i] = -np.inf

    p1_list, p5_list, ap_list = [], [], []
    for row_i, orig_i in enumerate(sel):
        order = np.argsort(sims[row_i])[::-1]
        rel = (g_words_arr[order] == q_words_arr[orig_i]).astype(np.float32)
        p1_list.append(float(rel[0]))
        p5_list.append(float(rel[:5].mean()))
        pos_ranks = np.where(rel > 0.5)[0]
        if pos_ranks.size > 0:
            prec_at_pos = (np.arange(1, pos_ranks.size + 1) / (pos_ranks + 1)).mean()
            ap_list.append(float(prec_at_pos))
        else:
            ap_list.append(0.0)

    return {
        "p1": float(np.mean(p1_list)),
        "p5": float(np.mean(p5_list)),
        "map": float(np.mean(ap_list)),
        "n_queries": int(len(sel)),
    }


def tune_ridge_on_validation(
    X_train: np.ndarray,
    Y_train: np.ndarray,
    X_val: np.ndarray,
    Y_val: np.ndarray,
    val_words: Sequence[str],
    alphas: Sequence[float] = (1.0, 10.0, 50.0, 100.0, 300.0, 1000.0),
    max_val_queries: int = 1000,
) -> Tuple[RidgePHOCModel, List[Dict[str, float]]]:
    """Train Ridge models across alphas and select the best using validation mAP."""
    results: List[Dict[str, float]] = []
    best_model: Optional[RidgePHOCModel] = None
    best_map = -1.0

    for alpha in alphas:
        model = RidgePHOCModel(alpha=alpha).fit(X_train, Y_train)
        pred_val = model.predict_phoc(X_val, mode="clip_l2")
        metrics = _quick_val_retrieval_score(
            pred_phoc=pred_val,
            gallery_phoc=Y_val,
            query_words=val_words,
            gallery_words=val_words,
            exclude_self=True,
            max_queries=max_val_queries,
        )
        metrics["alpha"] = float(alpha)
        results.append(metrics)
        if metrics["map"] > best_map:
            best_map = metrics["map"]
            best_model = model

    assert best_model is not None
    return best_model, results
