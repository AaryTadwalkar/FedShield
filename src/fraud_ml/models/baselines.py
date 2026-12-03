"""
baselines.py — Classical tabular fraud-detection baseline wrappers (Stage 3 Phase 3.1).

What this file does:
    Provides standardized builders, training helpers, probability scoring, and feature
    importance extraction for Logistic Regression, Random Forest, and XGBoost baselines
    used in centralized reference and bank-local evaluations.

Overall design:
    Centralizes model specifications in a uniform dispatch table so every baseline shares
    identical input validation, train-only imbalance handling, timing, and output shape.
    Zero test data, preprocessing state, or file I/O lives in this module.

Elements:
    BASELINE_MODELS, MODEL_DISPLAY_NAMES
    compute_scale_pos_weight(y_train) -> float
    _validate_xy(X, y=None) -> tuple[np.ndarray, Optional[np.ndarray]]
    build_baseline_estimator(model_name, y_train=None, seed=42) -> tuple[Any, dict]
    train_baseline_model(model_name, X_train, y_train, seed=42) -> tuple[Any, dict]
    score_baseline_model(model, X) -> np.ndarray
    extract_top_features(model, feature_names, top_k=8) -> list[dict]
    run_baseline_experiment(model_name, X_train, y_train, X_val, seed=42, feature_names=None) -> dict

Final output:
    Fitted baseline estimators, training metadata dictionaries, and 1-D float64
    validation fraud probability vectors.
"""

import time
from typing import Any, Optional

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier

BASELINE_MODELS: tuple[str, ...] = ("logistic_regression", "random_forest", "xgboost")

MODEL_DISPLAY_NAMES: dict[str, str] = {
    "logistic_regression": "Logistic Regression",
    "random_forest": "Random Forest",
    "xgboost": "XGBoost",
}


def compute_scale_pos_weight(y_train: np.ndarray) -> float:
    """
    Compute negative-to-positive class ratio strictly from training labels.

    Use: Supplies imbalance weighting for XGBoost without touching validation or test data.
    How it works: Validates 1-D non-empty real numeric strictly binary `{0, 1}` labels,
                  counts label == 0 and label == 1 in y_train, and returns n_neg / n_pos.
    Concepts: Train-only cost-sensitive weighting for rare-event fraud detection.
    Places used: build_baseline_estimator().
    Output: Before: 1-D binary training label array. After: positive float ratio n_neg / n_pos.
    """
    y_raw = np.asarray(y_train)
    if y_raw.dtype.kind not in {"i", "u", "f"}:
        raise ValueError(f"y_train must contain real numeric binary labels {{0, 1}}, got dtype {y_raw.dtype}.")
    if y_raw.ndim != 1 or len(y_raw) == 0:
        raise ValueError("y_train must be a non-empty 1-D label array.")
    y_num = np.asarray(y_raw, dtype=np.float64)
    if not np.all(np.isfinite(y_num)) or not np.all((y_num == 0.0) | (y_num == 1.0)):
        raise ValueError("y_train must contain strictly binary finite values {0, 1}.")
    y_arr = y_num.astype(np.int64)
    n_pos = int((y_arr == 1).sum())
    n_neg = int((y_arr == 0).sum())
    if n_pos == 0:
        raise ValueError("Cannot compute scale_pos_weight when training split has zero positives.")
    return float(n_neg / n_pos)


def _validate_xy(X: np.ndarray, y: Optional[np.ndarray] = None) -> tuple[np.ndarray, Optional[np.ndarray]]:
    """
    Validate a 2-D finite real feature matrix and optional aligned 1-D binary `{0, 1}` labels.

    Use: Enforces one shared array contract across `train_baseline_model` and `score_baseline_model`.
    How it works: Rejects non-real dtypes (`bool`, `complex`, strings, objects) on `X`, casts to
                  `float32`, verifies 2-D non-empty shape and float32 finiteness, and (when `y`
                  is provided) verifies 1-D aligned length, finiteness, and `{0, 1}` values.
    Concepts: Defensive train/eval matrix contract enforcement with float32 overflow checking.
    Places used: `train_baseline_model()`, `score_baseline_model()`.
    Output: Before: raw `X` and optional `y`. After: `(float32 2-D X, optional int64 1-D y)`.
    """
    x_raw = np.asarray(X)
    if x_raw.dtype.kind not in {"i", "u", "f"}:
        raise ValueError(f"Feature matrix X must be real numeric, got dtype {x_raw.dtype}.")
    with np.errstate(over="ignore"):
        x_arr = np.asarray(x_raw, dtype=np.float32)
    if x_arr.ndim != 2 or x_arr.shape[0] == 0 or x_arr.shape[1] == 0:
        raise ValueError("Feature matrix X must be a non-empty 2-D array.")
    if not np.all(np.isfinite(x_arr)):
        raise ValueError("Feature matrix X contains NaN, Inf, or float32-overflowing values.")
    if y is None:
        return x_arr, None
    y_raw = np.asarray(y)
    if y_raw.dtype.kind not in {"i", "u", "f"}:
        raise ValueError(f"Label array y must contain real numeric binary labels {{0, 1}}, got dtype {y_raw.dtype}.")
    if y_raw.ndim != 1 or len(y_raw) != x_arr.shape[0]:
        raise ValueError("Label array y must be 1-D and match X row count.")
    y_num = np.asarray(y_raw, dtype=np.float64)
    if not np.all(np.isfinite(y_num)) or not np.all((y_num == 0.0) | (y_num == 1.0)):
        raise ValueError("Label array y must contain strictly binary finite values {0, 1}.")
    return x_arr, y_num.astype(np.int64)


def build_baseline_estimator(
    model_name: str,
    y_train: Optional[np.ndarray] = None,
    seed: int = 42,
) -> tuple[Any, dict[str, Any]]:
    """
    Instantiate an unfitted Stage 3 baseline estimator and its exact hyperparameter dict.

    Use: Ensures uniform configuration across centralized and bank-local baseline runs.
    How it works: Looks up model_name in a specification mapping, computes XGBoost
                  scale_pos_weight solely from y_train when needed, and constructs the model.
    Concepts: Reproducible baseline benchmarking with train-only imbalance handling.
    Places used: train_baseline_model(), run_stage3_baselines.py.
    Output: Before: model_name, optional y_train, seed. After: (estimator, hyperparams_dict).
    """
    if model_name not in MODEL_DISPLAY_NAMES:
        raise ValueError(f"Unknown baseline '{model_name}'; expected one of {BASELINE_MODELS}.")

    if model_name == "logistic_regression":
        params: dict[str, Any] = {
            "class_weight": "balanced",
            "max_iter": 1000,
            "random_state": int(seed),
        }
        return LogisticRegression(**params), params

    if model_name == "random_forest":
        params = {
            "n_estimators": 200,
            "max_depth": 12,
            "class_weight": "balanced",
            "n_jobs": -1,
            "random_state": int(seed),
        }
        return RandomForestClassifier(**params), params

    if y_train is None:
        raise ValueError("y_train must be provided to compute scale_pos_weight for xgboost.")
    spw = compute_scale_pos_weight(y_train)
    params = {
        "n_estimators": 200,
        "max_depth": 5,
        "learning_rate": 0.05,
        "scale_pos_weight": spw,
        "eval_metric": "aucpr",
        "random_state": int(seed),
    }
    return XGBClassifier(**params), params


def train_baseline_model(
    model_name: str,
    X_train: np.ndarray,
    y_train: np.ndarray,
    seed: int = 42,
) -> tuple[Any, dict[str, Any]]:
    """
    Fit a named baseline model strictly on preprocessed training features and labels.

    Use: Trains LR, RF, or XGBoost for centralized reference or a single bank silo.
    How it works: Validates arrays, builds the configured estimator, times .fit(), and
                  records dataset size, fraud count, prevalence, and hyperparameters.
    Concepts: Leakage-free training with deterministic seeding and wall-clock profiling.
    Places used: run_baseline_experiment().
    Output: Before: model_name, X_train, y_train. After: (fitted_model, train_info_dict).
    """
    x_arr, y_arr = _validate_xy(X_train, y_train)
    assert y_arr is not None
    estimator, params = build_baseline_estimator(model_name, y_train=y_arr, seed=seed)

    t0 = time.perf_counter()
    estimator.fit(x_arr, y_arr)
    fit_time = time.perf_counter() - t0

    n_pos = int((y_arr == 1).sum())
    n_neg = int((y_arr == 0).sum())
    train_info = {
        "model_name": model_name,
        "display_name": MODEL_DISPLAY_NAMES[model_name],
        "hyperparameters": params,
        "n_train": int(len(y_arr)),
        "n_train_pos": n_pos,
        "n_train_neg": n_neg,
        "train_prevalence": float(n_pos / len(y_arr)),
        "fit_time_sec": float(round(fit_time, 4)),
    }
    return estimator, train_info


def score_baseline_model(model: Any, X: np.ndarray) -> np.ndarray:
    """
    Predict calibrated/uncalibrated positive-class fraud scores on a feature matrix.

    Use: Produces 1-D probability scores compatible with shared Stage 3-5 metrics.
    How it works: Validates X and extracts column 1 of model.predict_proba(X) as float64.
    Concepts: Uniform scoring interface across linear and tree-ensemble estimators.
    Places used: run_baseline_experiment().
    Output: Before: fitted estimator and X (N x 33). After: 1-D float64 array (N,).
    """
    x_arr, _ = _validate_xy(X)
    probs = model.predict_proba(x_arr)[:, 1]
    return np.asarray(probs, dtype=np.float64)


def extract_top_features(
    model: Any,
    feature_names: list[str],
    top_k: int = 8,
) -> list[dict[str, Any]]:
    """
    Extract top contributing features from a fitted linear or tree baseline model.

    Use: Surfaces interpretable signal drivers for baseline validation reports.
    How it works: Validates `top_k >= 0` (non-bool), reads `feature_importances_` for tree
                  models or `|coef_[0]|` for logistic regression, verifies `len(feature_names)
                  >= n_features`, sorts descending, and returns `top_k` records.
    Concepts: Post-hoc model interpretability on frozen 33-feature contract.
    Places used: run_baseline_experiment(), stage3_baseline_report.md generation.
    Output: Before: fitted model, feature_names. After: list of dicts {feature, importance, ...}.
    """
    if isinstance(top_k, (bool, np.bool_)) or int(top_k) < 0:
        raise ValueError(f"top_k must be a non-negative integer, got {top_k!r}.")
    k = int(top_k)

    if hasattr(model, "feature_importances_"):
        raw = np.asarray(model.feature_importances_, dtype=np.float64)
        n_features = int(raw.shape[0])
        if len(feature_names) < n_features:
            raise ValueError(
                f"feature_names length ({len(feature_names)}) is smaller than model features ({n_features})."
            )
        if k == 0:
            return []
        ranked = np.argsort(raw)[::-1][:k]
        return [
            {"feature": str(feature_names[i]), "importance": float(raw[i])}
            for i in ranked
        ]
    if hasattr(model, "coef_"):
        coefs = np.asarray(model.coef_[0], dtype=np.float64)
        n_features = int(coefs.shape[0])
        if len(feature_names) < n_features:
            raise ValueError(
                f"feature_names length ({len(feature_names)}) is smaller than model features ({n_features})."
            )
        if k == 0:
            return []
        abs_coefs = np.abs(coefs)
        ranked = np.argsort(abs_coefs)[::-1][:k]
        return [
            {
                "feature": str(feature_names[i]),
                "importance": float(abs_coefs[i]),
                "signed_coef": float(coefs[i]),
            }
            for i in ranked
        ]
    return []


def run_baseline_experiment(
    model_name: str,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    seed: int = 42,
    feature_names: Optional[list[str]] = None,
) -> dict[str, Any]:
    """
    Train one baseline model on train data and score validation features end-to-end.

    Use: Single entry point called per (scope, model) in Stage 3 baseline evaluation.
    How it works: Trains on (X_train, y_train), predicts probabilities on X_val, and
                  optionally extracts top feature importances.
    Concepts: Strict train-fit / val-score separation.
    Places used: src/fraud_ml/experiments/run_stage3_baselines.py.
    Output: Before: train/val arrays & config. After: dict {model, train_info, y_prob_val, top_features}.
    """
    model, train_info = train_baseline_model(model_name, X_train, y_train, seed=seed)
    y_prob_val = score_baseline_model(model, X_val)
    top_features = extract_top_features(model, feature_names) if feature_names else []
    return {
        "model": model,
        "train_info": train_info,
        "y_prob_val": y_prob_val,
        "top_features": top_features,
    }
