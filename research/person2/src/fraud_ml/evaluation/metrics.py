"""
metrics.py — Shared Stage 3-5 fraud evaluation metrics and validation threshold selector.

What this file does:
    Provides standardized imbalanced binary classification metrics (Average Precision /
    AUPRC, ROC-AUC, Recall at fixed FPR budgets, Precision/Recall/F1), validation-only
    threshold selection, and per-pattern recall breakdown across the 6 FedShield patterns.

Overall design:
    Pure scikit-learn + numpy functions operating on validated 1-D finite ground-truth
    binary arrays and predicted fraud probabilities. Never touches model weights or test
    splits directly, retains all intermediate ROC thresholds (`drop_intermediate=False`),
    and emits unreachable finite thresholds instead of clamping `inf -> 1.0`.

Elements:
    _unreachable_threshold(y_p) -> float
    _validate_binary_inputs(y_true, y_prob) -> tuple[np.ndarray, np.ndarray]
    recall_at_fpr(y_true, y_prob, target_fpr) -> dict[str, float]
    select_threshold_for_max_fpr(y_val, y_prob_val, max_fpr=0.02) -> dict[str, float]
    evaluate_binary_predictions(y_true, y_prob, threshold=0.5, fpr_targets=(0.01, 0.02, 0.05)) -> dict
    compute_per_pattern_recall(y_prob, meta_df, threshold=0.5) -> dict[str, dict]

Final output:
    JSON-serializable metrics dictionaries for baseline, MLP, and FL comparisons.
"""

import math
from typing import Any, Iterable

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)


def _unreachable_threshold(y_p: np.ndarray) -> float:
    """
    Compute a finite threshold strictly greater than every score in `y_p` and `1.0`.

    Use: Replaces non-finite `+inf` ROC thresholds or degenerate single-class fallbacks so
         negative rows with `y_prob == 1.0` are never falsely predicted as positive (`>= 1.0`).
    How it works: Takes `max(1.0, max(y_p)) + 1e-12`, falling back to `np.nextafter` if
                  large-magnitude scores swallow `+ 1e-12` in float64 precision.
    Concepts: Consistent unreachable upper threshold ensuring `FPR == 0.0` matches `precision == 0.0`.
    Places used: `recall_at_fpr()`.
    Output: Before: 1-D finite probability vector `y_p`. After: strictly unreachable finite `float`.
    """
    if y_p.size > 0 and np.all(np.isfinite(y_p)):
        max_p = float(np.max(y_p))
        base = max(1.0, max_p)
        thr = float(base + 1e-12)
        if thr <= max_p:
            thr = float(np.nextafter(max_p, np.inf))
        return thr
    return float(1.0 + 1e-12)


def _validate_binary_inputs(y_true: np.ndarray, y_prob: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Validate aligned, non-empty, 1-D binary `{0, 1}` labels and finite probability scores.

    Use: Enforces one consistent validation contract across `recall_at_fpr`,
         `select_threshold_for_max_fpr`, and `evaluate_binary_predictions`.
    How it works: Converts inputs to NumPy arrays, rejects non-real dtypes (`bool`, `complex`,
                  strings, objects), enforces `ndim == 1`, `len > 0`, equal lengths, finite
                  values, and strictly binary `{0, 1}` targets without silent float truncation.
    Concepts: Defensive array contract validation preventing silent metric corruption.
    Places used: `recall_at_fpr()`, `evaluate_binary_predictions()`.
    Output: Before: raw `y_true`, `y_prob`. After: `(int64 1-D labels, float64 1-D probs)`.
    """
    y_t_raw = np.asarray(y_true)
    y_p_raw = np.asarray(y_prob)

    if y_t_raw.dtype.kind not in {"i", "u", "f"}:
        raise ValueError(f"y_true must contain real numeric binary labels {{0, 1}}, got dtype {y_t_raw.dtype}.")
    if y_p_raw.dtype.kind not in {"i", "u", "f"}:
        raise ValueError(f"y_prob must contain real numeric probabilities, got dtype {y_p_raw.dtype}.")

    if y_t_raw.ndim != 1 or y_p_raw.ndim != 1:
        raise ValueError(
            f"y_true and y_prob must be 1-D arrays, got shapes {y_t_raw.shape} and {y_p_raw.shape}."
        )
    if y_t_raw.size == 0 or y_p_raw.size == 0:
        raise ValueError("y_true and y_prob must be non-empty.")
    if y_t_raw.size != y_p_raw.size:
        raise ValueError(f"Length mismatch: y_true has {y_t_raw.size}, y_prob has {y_p_raw.size}.")

    y_t_num = np.asarray(y_t_raw, dtype=np.float64)
    y_p = np.asarray(y_p_raw, dtype=np.float64)
    if not np.all(np.isfinite(y_t_num)):
        raise ValueError("y_true contains NaN or Inf values.")
    if not np.all(np.isfinite(y_p)):
        raise ValueError("y_prob contains NaN or Inf values.")
    if not np.all((y_t_num == 0.0) | (y_t_num == 1.0)):
        raise ValueError("y_true must contain strictly binary values {0, 1}.")

    return y_t_num.astype(np.int64), y_p


def recall_at_fpr(y_true: np.ndarray, y_prob: np.ndarray, target_fpr: float) -> dict[str, float]:
    """
    Compute maximum recall achievable without exceeding target_fpr.

    Use: Measures detection power under a strict false-alert budget.
    How it works: Validates 1-D finite inputs, runs `roc_curve(..., drop_intermediate=False)` so
                  collinear tie thresholds are never dropped, selects highest recall with
                  `fpr <= target_fpr`, and returns an unreachable finite threshold (`> max(y_prob)`)
                  instead of `1.0` when degenerate or `thr` is non-finite.
    Concepts: Fixed-FPR operating point evaluation for rare-event fraud detection.
    Places used: `evaluate_binary_predictions()`, `select_threshold_for_max_fpr()`, Stage 4 metrics.
    Output: Before: y_true, y_prob, target_fpr. After: dict {recall, actual_fpr, threshold}.
    """
    if isinstance(target_fpr, (bool, np.bool_)) or not math.isfinite(float(target_fpr)):
        raise ValueError(f"target_fpr must be a finite numeric float, got {target_fpr!r}.")
    t_fpr = float(target_fpr)

    y_t, y_p = _validate_binary_inputs(y_true, y_prob)
    if len(np.unique(y_t)) < 2:
        return {"recall": 0.0, "actual_fpr": 0.0, "threshold": _unreachable_threshold(y_p)}

    fpr, tpr, thresholds = roc_curve(y_t, y_p, drop_intermediate=False)
    valid = np.where(fpr <= t_fpr + 1e-12)[0]
    if len(valid) == 0:
        return {"recall": 0.0, "actual_fpr": 0.0, "threshold": _unreachable_threshold(y_p)}

    best_idx = int(valid[np.argmax(tpr[valid])])
    thr = float(thresholds[best_idx])
    if not np.isfinite(thr):
        thr = _unreachable_threshold(y_p)
    return {
        "recall": float(tpr[best_idx]),
        "actual_fpr": float(fpr[best_idx]),
        "threshold": thr,
    }


def select_threshold_for_max_fpr(
    y_val: np.ndarray,
    y_prob_val: np.ndarray,
    max_fpr: float = 0.02,
) -> dict[str, float]:
    """
    Select a binary decision threshold strictly from validation data for a fixed FPR budget.

    Use: Prevents unfair per-method threshold tuning on test data (Phase 3.4 & 5.3).
    How it works: Finds highest validation recall with validation FPR <= max_fpr via
                  `recall_at_fpr`, then evaluates precision at that exact threshold.
    Concepts: Validation-only operating point calibration.
    Places used: Stage 3 baselines, MLP scripts, Stage 4-6 evaluation.
    Output: Before: validation labels/probs, max_fpr. After: dict {threshold, val_recall, val_fpr, val_precision, target_max_fpr}.
    """
    res = recall_at_fpr(y_val, y_prob_val, max_fpr)
    y_t, y_p = _validate_binary_inputs(y_val, y_prob_val)
    thr = res["threshold"]
    y_pred = (y_p >= thr).astype(np.int64)
    prec = float(precision_score(y_t, y_pred, zero_division=0))
    return {
        "threshold": thr,
        "val_recall": res["recall"],
        "val_fpr": res["actual_fpr"],
        "val_precision": prec,
        "target_max_fpr": float(max_fpr),
    }


def evaluate_binary_predictions(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.5,
    fpr_targets: Iterable[float] = (0.01, 0.02, 0.05),
) -> dict[str, Any]:
    """
    Compute comprehensive fraud-ranking and thresholded metrics beyond accuracy.

    Use: Standard evaluation contract shared across LR, RF, XGBoost, MLP, and FedAvg.
    How it works: Validates 1-D finite inputs and threshold, then computes AP (AUPRC), ROC-AUC,
                  thresholded P/R/F1/FPR, confusion counts, and recall at each FPR budget.
    Concepts: Imbalanced classification evaluation (AUPRC-primary).
    Places used: run_stage3_baselines.py, run_stage3_mlp.py, Stage 4-5 evaluation.
    Output: Before: labels & probabilities. After: JSON-serializable metrics dict.
    """
    if isinstance(threshold, (bool, np.bool_)) or not math.isfinite(float(threshold)):
        raise ValueError(f"threshold must be a finite numeric float, got {threshold!r}.")
    thr = float(threshold)
    y_t, y_p = _validate_binary_inputs(y_true, y_prob)
    y_pred = (y_p >= thr).astype(np.int64)

    n_classes = len(np.unique(y_t))
    ap = float(average_precision_score(y_t, y_p)) if n_classes == 2 else 0.0
    roc = float(roc_auc_score(y_t, y_p)) if n_classes == 2 else 0.0
    tn, fp, fn, tp = confusion_matrix(y_t, y_pred, labels=[0, 1]).ravel()
    fpr_val = float(fp / max(fp + tn, 1))

    out = {
        "n_samples": int(len(y_t)),
        "n_positives": int((y_t == 1).sum()),
        "prevalence": float((y_t == 1).mean()) if len(y_t) else 0.0,
        "average_precision": ap,
        "roc_auc": roc,
        "threshold": thr,
        "precision": float(precision_score(y_t, y_pred, zero_division=0)),
        "recall": float(recall_score(y_t, y_pred, zero_division=0)),
        "f1": float(f1_score(y_t, y_pred, zero_division=0)),
        "fpr": fpr_val,
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
        "tn": int(tn),
        "recall_at_fpr": {
            f"{float(t):.2f}": recall_at_fpr(y_t, y_p, float(t)) for t in fpr_targets
        },
    }
    return out


def compute_per_pattern_recall(
    y_prob: np.ndarray,
    meta_df: pd.DataFrame,
    threshold: float = 0.5,
) -> dict[str, dict[str, Any]]:
    """
    Compute detection recall and mean score per FedShield fraud pattern from metadata.

    Use: Reveals which patterns are detected or missed without using fraud_type as input.
    How it works: Validates finite 1-D `y_prob`, aligned `meta_df` length, and `"label"` column
                  presence, then groups fraud rows (`label == 1`) by `meta_df["fraud_type"]`
                  to compute count, hit count, recall, and mean predicted probability.
    Concepts: Stratified per-pattern failure analysis.
    Places used: Stage 3 baselines/MLP reports, Stage 4-5 emerging transfer eval.
    Output: Before: y_prob & meta_df. After: dict {pattern: {count, detected, recall, mean_prob}}.
    """
    if isinstance(threshold, (bool, np.bool_)) or not math.isfinite(float(threshold)):
        raise ValueError(f"threshold must be a finite numeric float, got {threshold!r}.")
    if not isinstance(meta_df, pd.DataFrame):
        raise ValueError(f"meta_df must be a pandas DataFrame, got {type(meta_df).__name__}.")

    y_p_raw = np.asarray(y_prob)
    if y_p_raw.dtype.kind not in {"i", "u", "f"}:
        raise ValueError(f"y_prob must contain real numeric probabilities, got dtype {y_p_raw.dtype}.")
    if y_p_raw.ndim != 1:
        raise ValueError(f"y_prob must be 1-D, got shape {y_p_raw.shape}.")
    y_p = np.asarray(y_p_raw, dtype=np.float64)
    if y_p.size > 0 and not np.all(np.isfinite(y_p)):
        raise ValueError("y_prob contains NaN or Inf values.")
    if len(y_p) != len(meta_df):
        raise ValueError(f"Length mismatch: y_prob has {len(y_p)} rows, meta_df has {len(meta_df)} rows.")
    if "label" not in meta_df.columns:
        raise ValueError("meta_df must contain 'label' column.")

    out: dict[str, dict[str, Any]] = {}
    if "fraud_type" not in meta_df.columns or len(meta_df) == 0:
        return out
    thr = float(threshold)
    frd_mask = meta_df["label"].to_numpy() == 1
    frd_meta = meta_df.loc[frd_mask]
    frd_probs = y_p[frd_mask]
    for pat in sorted(frd_meta["fraud_type"].dropna().unique().tolist()):
        p_mask = (frd_meta["fraud_type"] == pat).to_numpy()
        probs = frd_probs[p_mask]
        hits = int((probs >= thr).sum())
        cnt = int(p_mask.sum())
        out[str(pat)] = {
            "count": cnt,
            "detected": hits,
            "recall": float(hits / max(cnt, 1)),
            "mean_prob": float(probs.mean()) if cnt else 0.0,
        }
    return out
