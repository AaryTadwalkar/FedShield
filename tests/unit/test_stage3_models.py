"""
test_stage3_models.py — Unit and integration test suite for FedShield Stage 3 modules.

What this file does:
    Verifies Stage 3 fraud-detection metrics, classical baselines (LR, RF, XGBoost),
    the shared FL-compatible FedShieldMLP architecture, PyTorch bank/centralized
    DataLoaders with held-out test guards and pattern exclusion, Stage 3 experiment
    runner helpers, and CPU inference serving via FedShieldInferenceService.

Overall design:
    - Uses fast deterministic synthetic arrays for unit tests of metrics, baselines,
      FedShieldMLP parameter vectorization/FedAvg, Dataset/pos_weight edge cases,
      and a self-contained tmp_path CPU inference package.
    - Covers regression tests for Track 2 hardening fixes (float32 overflow guards,
      boolean/complex/duplicate-column guards, collinear ROC points, unreachable
      finite thresholds, fractional label rejection, and dynamic FPR formatting).
    - Uses dataset_v2 parquet splits, sample_features_p3.json, and
      models_export/provisional_mlp_v1 (skipping only if artifacts are absent) for
      Stage 3 integration checks.

Elements:
    Constants: _ROOT, V2_DIR, PROVISIONAL_DIR, P3_SAMPLES_JSON
    Helper utilities: _synthetic_classification_data (nested _make_split),
                      _sample_tx_and_history, _build_synthetic_inference_package,
                      _assert_inference_service_contract
    Test classes: TestMetrics, TestBaselines, TestFedShieldMLP, TestTorchLoaders,
                  TestFedShieldInferenceService, TestStage3ExperimentGuards.

Final output:
    pytest verification report validating all Stage 3 completion gate contracts.
"""

import json
import math
import os
from typing import Any

import numpy as np
import pandas as pd
import pytest
import torch
from sklearn.metrics import average_precision_score, roc_auc_score

from src.fraud_ml.data.preprocessing import CausalPreprocessor
from src.fraud_ml.data.splits import load_bank_split, load_centralized_split
from src.fraud_ml.data.torch_loaders import (
    BankTransactionDataset,
    _build_dataloader_from_split,
    compute_pos_weight,
    create_bank_dataloader,
    create_centralized_dataloader,
)
from src.fraud_ml.evaluation.metrics import (
    compute_per_pattern_recall,
    evaluate_binary_predictions,
    recall_at_fpr,
    select_threshold_for_max_fpr,
)
from src.fraud_ml.experiments import run_stage3_baselines as stage3_baselines_mod
from src.fraud_ml.experiments import run_stage3_mlp as stage3_mlp_mod
from src.fraud_ml.features.feature_engineering import (
    FEATURE_COLUMNS,
    FEATURE_CONTRACT_VERSION,
    engineer_features,
)
from src.fraud_ml.models.baselines import (
    BASELINE_MODELS,
    build_baseline_estimator,
    compute_scale_pos_weight,
    extract_top_features,
    run_baseline_experiment,
    score_baseline_model,
    train_baseline_model,
)
from src.fraud_ml.models.inference import FedShieldInferenceService
from src.fraud_ml.models.mlp import FedShieldMLP

_ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
V2_DIR = os.path.join(_ROOT, "data", "versions", "dataset_v2")
PROVISIONAL_DIR = os.path.join(_ROOT, "models_export", "provisional_mlp_v1")
P3_SAMPLES_JSON = os.path.join(V2_DIR, "handoffs", "sample_features_p3.json")


def _synthetic_classification_data(
    n_train: int = 160,
    n_val: int = 60,
    n_features: int = 33,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Generate small deterministic imbalanced binary classification matrices for smoke tests.

    Use: Supplies separable float32 matrices matching the 33-feature contract without touching dataset_v2.
    How it works: Draws standard normal negatives and shifted positives on the first 4 features.
    Concepts: Deterministic seeded synthetic data generation for fast ML smoke tests.
    Places used: TestBaselines.
    Output: Before: sample sizes & seed. After: (X_train, y_train, X_val, y_val) tuple.
    """
    rng = np.random.default_rng(seed)

    def _make_split(n_rows: int) -> tuple[np.ndarray, np.ndarray]:
        """
        Generate one shuffled synthetic `(X, y)` binary split with positive class shift.

        Use: Produces matched train or validation arrays inside `_synthetic_classification_data`.
        How it works: Sets `max(4, round(0.12 * n_rows))` positive rows, shifts their first
                      4 features by `+2.6`, and applies a random row permutation.
        Concepts: Synthetic imbalanced tabular data synthesis.
        Places used: `_synthetic_classification_data()`.
        Output: Before: row count `n_rows`. After: `(float32 X [n_rows, n_features], int64 y)`.
        """
        n_pos = max(4, int(round(0.12 * n_rows)))
        y = np.zeros(n_rows, dtype=np.int64)
        y[:n_pos] = 1
        x = rng.normal(0.0, 1.0, size=(n_rows, n_features)).astype(np.float32)
        x[:n_pos, :4] += 2.6
        perm = rng.permutation(n_rows)
        return x[perm], y[perm]

    x_tr, y_tr = _make_split(n_train)
    x_va, y_va = _make_split(n_val)
    return x_tr, y_tr, x_va, y_va


def _sample_tx_and_history() -> tuple[dict[str, Any], pd.DataFrame]:
    """
    Build a deterministic incoming transaction dict and strictly prior history DataFrame.

    Use: Tests train-serving inference parity between raw transaction scoring and precomputed features.
    How it works: Creates 2 prior SBI transactions and 1 target transaction 10 minutes later.
    Concepts: Causal history replay for single-transaction CPU inference testing.
    Places used: _build_synthetic_inference_package, _assert_inference_service_contract.
    Output: Before: none. After: (tx_dict, prior_history_df) matching schema columns.
    """
    history_df = pd.DataFrame([
        {
            "transaction_id": "TXN_TEST_0001",
            "timestamp": "2026-02-10 09:00:00",
            "bank_id": "SBI",
            "sender_account_id": "SBI_000101",
            "receiver_account_id": "HDFC_000201",
            "amount": 500.0,
            "currency": "INR",
            "transaction_type": "UPI",
            "merchant_category": "p2p_transfer",
        },
        {
            "transaction_id": "TXN_TEST_0002",
            "timestamp": "2026-02-10 09:05:00",
            "bank_id": "SBI",
            "sender_account_id": "SBI_000101",
            "receiver_account_id": "ICICI_000301",
            "amount": 1200.0,
            "currency": "INR",
            "transaction_type": "IMPS",
            "merchant_category": "retail_merchant",
        },
    ])
    tx_dict: dict[str, Any] = {
        "transaction_id": "TXN_TEST_0003",
        "timestamp": "2026-02-10 09:15:00",
        "bank_id": "SBI",
        "sender_account_id": "SBI_000101",
        "receiver_account_id": "AXIS_000401",
        "amount": 2500.0,
        "currency": "INR",
        "transaction_type": "UPI",
        "merchant_category": "ecommerce",
    }
    return tx_dict, history_df


def _build_synthetic_inference_package(pkg_dir: str) -> None:
    """
    Create a self-contained provisional inference directory on disk for CPU unit testing.

    Use: Exercises FedShieldInferenceService end-to-end without requiring Stage 3 training outputs.
    How it works: Fits CausalPreprocessor on causal sample rows, instantiates FedShieldMLP, and
                  writes model.pt, preprocessor.json, model_config.json, and threshold_config.json.
    Concepts: Co-versioned inference package layout matching models_export/provisional_mlp_v1.
    Places used: TestFedShieldInferenceService.
    Output: Before: empty directory path. After: populated 4-file CPU inference package on disk.
    """
    os.makedirs(pkg_dir, exist_ok=True)
    tx_dict, history_df = _sample_tx_and_history()
    combined = pd.concat([history_df, pd.DataFrame([tx_dict])], ignore_index=True)
    feats_df = engineer_features(combined)

    prep = CausalPreprocessor().fit(feats_df)
    prep.save(os.path.join(pkg_dir, "preprocessor.json"))

    torch.manual_seed(7)
    model = FedShieldMLP(input_dim=len(FEATURE_COLUMNS), hidden_dims=(64, 32), dropout=0.15)
    model.save_checkpoint(
        os.path.join(pkg_dir, "model.pt"),
        extra_meta={"provisional": True, "model_version": "synthetic_provisional_v1"},
    )
    with open(os.path.join(pkg_dir, "model_config.json"), "w", encoding="utf-8") as fh:
        json.dump(
            {
                "architecture": "FedShieldMLP",
                "model_version": "synthetic_provisional_v1",
                "provisional": True,
                "feature_contract_version": FEATURE_CONTRACT_VERSION,
                "feature_columns": list(FEATURE_COLUMNS),
                "input_dim": len(FEATURE_COLUMNS),
                "hidden_dims": [64, 32],
                "dropout": 0.15,
            },
            fh,
        )
    with open(os.path.join(pkg_dir, "threshold_config.json"), "w", encoding="utf-8") as fh:
        json.dump(
            {
                "model_version": "synthetic_provisional_v1",
                "provisional": True,
                "threshold": 0.5,
                "decision_labels": {"positive": "FRAUD", "negative": "GENUINE"},
            },
            fh,
        )


def _assert_inference_service_contract(svc: FedShieldInferenceService) -> None:
    """
    Verify CPU inference outputs, feature/transaction parity, and invalid-input ValueErrors.

    Use: Shared assertion helper for both synthetic and provisional_mlp_v1 inference tests.
    How it works: Scores _sample_tx_and_history via predict_transaction and predict_from_features,
                  checks probability range, provisional flag, batch output, and error guards.
    Concepts: Uniform contract verification across provisional and production exports.
    Places used: TestFedShieldInferenceService.
    Output: Before: initialized FedShieldInferenceService. After: verified parity & guards.
    """
    tx_dict, history_df = _sample_tx_and_history()
    res_tx = svc.predict_transaction(tx_dict, prior_history_df=history_df)
    assert isinstance(res_tx, dict)
    assert res_tx.get("provisional") is True
    assert res_tx.get("decision") in {"FRAUD", "GENUINE"}
    prob_tx = float(res_tx["fraud_probability"])
    assert 0.0 <= prob_tx <= 1.0

    combined = pd.concat([history_df, pd.DataFrame([tx_dict])], ignore_index=True)
    feats_df = engineer_features(combined).iloc[[-1]].reset_index(drop=True)
    assert list(feats_df.columns) == FEATURE_COLUMNS

    res_feat = svc.predict_from_features(feats_df)
    assert isinstance(res_feat, dict)
    assert res_feat.get("provisional") is True
    assert float(res_feat["fraud_probability"]) == pytest.approx(prob_tx, abs=1e-6)

    vec_1d = feats_df.to_numpy(dtype=np.float32).reshape(-1)
    res_vec = svc.predict_from_features(vec_1d)
    assert isinstance(res_vec, dict)
    assert float(res_vec["fraud_probability"]) == pytest.approx(prob_tx, abs=1e-6)

    res_dict = svc.predict_from_features(feats_df.iloc[0].to_dict())
    assert isinstance(res_dict, dict)
    assert float(res_dict["fraud_probability"]) == pytest.approx(prob_tx, abs=1e-6)

    batch_2 = pd.concat([feats_df, feats_df], ignore_index=True)
    res_batch = svc.predict_from_features(batch_2)
    assert isinstance(res_batch, list) and len(res_batch) == 2
    assert len(svc.predict_batch(feats_df)) == 1

    bad_nan = feats_df.copy()
    bad_nan.iloc[0, 0] = np.nan
    with pytest.raises(ValueError):
        svc.predict_from_features(bad_nan)

    bad_inf = vec_1d.copy()
    bad_inf[1] = np.inf
    with pytest.raises(ValueError):
        svc.predict_from_features(bad_inf)

    with pytest.raises(ValueError):
        svc.predict_from_features(np.zeros((1, 10), dtype=np.float32))
    with pytest.raises(ValueError):
        svc.predict_from_features(feats_df.drop(columns=["amount"]))
    with pytest.raises(ValueError):
        bad_tx = dict(tx_dict)
        del bad_tx["amount"]
        svc.predict_transaction(bad_tx)


class TestMetrics:
    """
    Unit tests for Stage 3-5 imbalanced fraud evaluation and threshold selection utilities.

    Use:
        Validates shared Stage 3-5 metric correctness, ROC thresholds, and per-pattern recall.
    What this class contains:
        Tests covering evaluate_binary_predictions, recall@FPR monotonicity, collinear ties,
        select_threshold_for_max_fpr FPR budget enforcement, and compute_per_pattern_recall.
    Technologies used and why:
        NumPy, pandas, and scikit-learn reference scorers to verify exact metric math.
    Key design and overall design:
        Uses analytical micro-cases and seeded overlapping score arrays with zero disk I/O.
    """

    def test_evaluate_binary_predictions_perfect_and_overlapping(self) -> None:
        """
        Verify AP, ROC-AUC, confusion counts, and single-class handling in evaluate_binary_predictions.

        Use: Ensures primary AUPRC/ROC-AUC and thresholded counts match exact sklearn definitions.
        How it works: Evaluates a perfectly ranked vector, an overlapping 200-row vector, and a
                      degenerate all-negative vector, comparing every metric field.
        Concepts: Imbalanced binary classification metrics (AUPRC, ROC-AUC, precision/recall/F1/FPR).
        Places used: pytest Stage 3 metrics validation.
        Output: Before: synthetic y_true and y_prob arrays. After: verified metric dict assertions.
        """
        y_true_perf = np.array([0, 0, 0, 1, 1], dtype=np.int64)
        y_prob_perf = np.array([0.05, 0.10, 0.20, 0.85, 0.95], dtype=np.float64)
        res_perf = evaluate_binary_predictions(y_true_perf, y_prob_perf, threshold=0.5)
        assert res_perf["average_precision"] == pytest.approx(1.0)
        assert res_perf["roc_auc"] == pytest.approx(1.0)
        assert (res_perf["tp"], res_perf["fp"], res_perf["fn"], res_perf["tn"]) == (2, 0, 0, 3)
        assert res_perf["precision"] == pytest.approx(1.0)
        assert res_perf["recall"] == pytest.approx(1.0)
        assert res_perf["f1"] == pytest.approx(1.0)
        assert res_perf["fpr"] == pytest.approx(0.0)

        rng = np.random.default_rng(123)
        y_true = np.concatenate([np.zeros(180, dtype=np.int64), np.ones(20, dtype=np.int64)])
        neg_scores = rng.uniform(0.01, 0.55, size=180)
        pos_scores = rng.uniform(0.35, 0.98, size=20)
        y_prob = np.concatenate([neg_scores, pos_scores])
        res = evaluate_binary_predictions(y_true, y_prob, threshold=0.5)

        assert res["n_samples"] == 200
        assert res["n_positives"] == 20
        assert res["prevalence"] == pytest.approx(0.10)
        assert res["average_precision"] == pytest.approx(float(average_precision_score(y_true, y_prob)), abs=1e-12)
        assert res["roc_auc"] == pytest.approx(float(roc_auc_score(y_true, y_prob)), abs=1e-12)
        assert res["tp"] + res["fn"] == 20
        assert res["fp"] + res["tn"] == 180

        single_class = evaluate_binary_predictions(np.zeros(10, dtype=np.int64), np.linspace(0.0, 0.5, 10))
        assert single_class["average_precision"] == 0.0
        assert single_class["roc_auc"] == 0.0

    def test_recall_at_fpr_monotonicity(self) -> None:
        """
        Verify Recall@FPR is monotonically non-decreasing as the FPR budget widens.

        Use: Confirms operating-point sweeps never invert across stricter vs looser FPR budgets.
        How it works: Evaluates fpr_targets=(0.01, 0.02, 0.05, 0.10) on 400 overlapping scores
                      and asserts monotonic recall and bounded actual_fpr at every target.
        Concepts: ROC operating-curve monotonicity under fixed false-alert budgets.
        Places used: pytest Stage 3 metrics validation.
        Output: Before: overlapping score arrays. After: verified monotonic Recall@FPR mapping.
        """
        rng = np.random.default_rng(7)
        y_true = np.concatenate([np.zeros(380, dtype=np.int64), np.ones(20, dtype=np.int64)])
        y_prob = np.concatenate([
            rng.beta(1.5, 8.0, size=380),
            rng.beta(4.0, 3.0, size=20),
        ])
        targets = (0.01, 0.02, 0.05, 0.10)
        res = evaluate_binary_predictions(y_true, y_prob, fpr_targets=targets)
        r_map = res["recall_at_fpr"]

        recalls = [r_map[f"{t:.2f}"]["recall"] for t in targets]
        assert recalls == sorted(recalls)
        for t in targets:
            entry = r_map[f"{t:.2f}"]
            assert entry["actual_fpr"] <= t + 1e-12
            assert 0.0 <= entry["recall"] <= 1.0

    def test_select_threshold_for_max_fpr_respects_budget(self) -> None:
        """
        Verify validation threshold selection enforces val_fpr <= max_fpr across budgets.

        Use: Prevents unfair operating-point drift during Stage 3-5 validation calibration.
        How it works: Runs select_threshold_for_max_fpr across multiple max_fpr targets and checks
                      both returned val_fpr and direct negative-class threshold application.
        Concepts: Validation-only FPR-constrained threshold calibration.
        Places used: pytest Stage 3 metrics validation.
        Output: Before: validation labels/scores and budgets. After: verified threshold & FPR <= budget.
        """
        rng = np.random.default_rng(99)
        y_val = np.concatenate([np.zeros(485, dtype=np.int64), np.ones(15, dtype=np.int64)])
        y_prob_val = np.clip(
            np.concatenate([rng.normal(0.18, 0.12, size=485), rng.normal(0.62, 0.18, size=15)]),
            0.001,
            0.999,
        )
        for budget in (0.01, 0.02, 0.05, 0.10):
            sel = select_threshold_for_max_fpr(y_val, y_prob_val, max_fpr=budget)
            assert sel["target_max_fpr"] == pytest.approx(budget)
            assert sel["val_fpr"] <= budget + 1e-12
            assert 0.0 <= sel["val_recall"] <= 1.0
            assert 0.0 <= sel["val_precision"] <= 1.0

            neg_mask = y_val == 0
            empirical_fpr = float((y_prob_val[neg_mask] >= sel["threshold"]).mean())
            assert empirical_fpr <= budget + 1e-12

    def test_compute_per_pattern_recall_accuracy(self) -> None:
        """
        Verify compute_per_pattern_recall aggregates exact counts, hits, recall, and mean_prob.

        Use: Ensures Stage 3-5 per-pattern breakdown correctly isolates fraud_type rows.
        How it works: Builds a mixed genuine + multi-pattern fraud meta_df, compares exact metrics,
                      and verifies graceful empty return if fraud_type column is absent.
        Concepts: Stratified pattern-level recall evaluation from metadata.
        Places used: pytest Stage 3 metrics validation.
        Output: Before: y_prob and meta_df. After: verified per-pattern recall dict assertions.
        """
        meta_df = pd.DataFrame({
            "label": [0, 0, 1, 1, 1, 1, 1, 0],
            "fraud_type": [
                None,
                "genuine",
                "abnormal_spending",
                "abnormal_spending",
                "rapid_burst",
                "rapid_burst",
                "possible_account_takeover",
                np.nan,
            ],
        })
        y_prob = np.array([0.99, 0.95, 0.90, 0.40, 0.80, 0.70, 0.20, 0.85], dtype=np.float64)
        out = compute_per_pattern_recall(y_prob, meta_df, threshold=0.5)

        assert set(out.keys()) == {"abnormal_spending", "possible_account_takeover", "rapid_burst"}
        assert out["abnormal_spending"]["count"] == 2
        assert out["abnormal_spending"]["detected"] == 1
        assert out["abnormal_spending"]["recall"] == pytest.approx(0.5)
        assert out["abnormal_spending"]["mean_prob"] == pytest.approx(0.65)

        assert out["rapid_burst"]["count"] == 2
        assert out["rapid_burst"]["detected"] == 2
        assert out["rapid_burst"]["recall"] == pytest.approx(1.0)
        assert out["rapid_burst"]["mean_prob"] == pytest.approx(0.75)

        assert out["possible_account_takeover"]["count"] == 1
        assert out["possible_account_takeover"]["detected"] == 0
        assert out["possible_account_takeover"]["recall"] == pytest.approx(0.0)
        assert out["possible_account_takeover"]["mean_prob"] == pytest.approx(0.20)

        assert compute_per_pattern_recall(y_prob, meta_df.drop(columns=["fraud_type"])) == {}

    def test_recall_at_fpr_collinear_ties_and_unreachable_threshold(self) -> None:
        """
        Verify collinear ROC points are retained and unreachable thresholds avoid `1.0` clamping.

        Use: Prevents regression of `drop_intermediate=True` omissions and `inf -> 1.0` bugs.
        How it works: Tests tied diagonal ROC points where intermediate `0.7` gives `recall=0.5`
                      at `target_fpr=0.5`, and tests negative `y_prob=1.0` at `max_fpr=0.02` +
                      single-class splits so `threshold > 1.0` keeps `val_fpr == 0.0` & `precision == 0.0`.
        Concepts: Full-resolution ROC thresholding and strictly unreachable fallback bounds.
        Places used: pytest Stage 3 metrics regression validation.
        Output: Before: collinear and boundary probability vectors. After: exact curve & threshold checks.
        """
        y_col = np.array([0, 1, 0, 1, 0, 1, 0, 1], dtype=np.int64)
        p_col = np.array([0.9, 0.9, 0.7, 0.7, 0.5, 0.5, 0.3, 0.3], dtype=np.float64)
        r_col = recall_at_fpr(y_col, p_col, target_fpr=0.5)
        assert r_col["recall"] == pytest.approx(0.5)
        assert r_col["actual_fpr"] == pytest.approx(0.5)
        assert r_col["threshold"] == pytest.approx(0.7)

        y_edge = np.array([0, 0, 1], dtype=np.int64)
        p_edge = np.array([1.0, 0.2, 0.5], dtype=np.float64)
        sel = select_threshold_for_max_fpr(y_edge, p_edge, max_fpr=0.02)
        assert math.isfinite(sel["threshold"]) and sel["threshold"] > 1.0
        assert sel["val_fpr"] == pytest.approx(0.0)
        assert sel["val_precision"] == pytest.approx(0.0)
        assert sel["val_recall"] == pytest.approx(0.0)

        ev = evaluate_binary_predictions(y_edge, p_edge, threshold=sel["threshold"])
        assert ev["fpr"] == pytest.approx(0.0)
        assert ev["fp"] == 0
        assert ev["precision"] == pytest.approx(0.0)

        sel_single = select_threshold_for_max_fpr(
            np.zeros(3, dtype=np.int64),
            np.array([0.1, 0.5, 1.0], dtype=np.float64),
            max_fpr=0.02,
        )
        assert math.isfinite(sel_single["threshold"]) and sel_single["threshold"] > 1.0
        assert sel_single["val_fpr"] == pytest.approx(0.0)
        assert sel_single["val_precision"] == pytest.approx(0.0)

    def test_metrics_validation_guards(self) -> None:
        """
        Verify metrics reject non-1-D, empty, mismatched, NaN/Inf, fractional, or missing-label inputs.

        Use: Ensures invalid arrays or misaligned metadata fail loudly instead of silently skewing metrics.
        How it works: Invokes `evaluate_binary_predictions`, `recall_at_fpr`, and
                      `compute_per_pattern_recall` with invalid shapes, dtypes, NaNs, and schemas.
        Concepts: Defensive validation at evaluation boundaries.
        Places used: pytest Stage 3 metrics regression validation.
        Output: Before: malformed arrays/DataFrames. After: `ValueError` assertions passed.
        """
        y_ok = np.array([0, 1, 0, 1], dtype=np.int64)
        p_ok = np.array([0.1, 0.8, 0.2, 0.7], dtype=np.float64)

        with pytest.raises(ValueError):
            evaluate_binary_predictions(np.array([], dtype=np.int64), np.array([], dtype=np.float64))
        with pytest.raises(ValueError):
            evaluate_binary_predictions(y_ok.reshape(2, 2), p_ok.reshape(2, 2))
        with pytest.raises(ValueError):
            evaluate_binary_predictions(y_ok, p_ok[:-1])
        with pytest.raises(ValueError):
            evaluate_binary_predictions(y_ok, np.array([0.1, np.nan, 0.2, 0.7]))
        with pytest.raises(ValueError):
            recall_at_fpr(np.array([0.9, 0.1]), np.array([0.5, 0.5]), target_fpr=0.02)
        with pytest.raises(ValueError):
            recall_at_fpr(y_ok, p_ok, target_fpr=np.nan)

        meta_ok = pd.DataFrame({"label": y_ok, "fraud_type": [None, "rapid_burst", None, "fan_out"]})
        with pytest.raises(ValueError):
            compute_per_pattern_recall(p_ok[:-1], meta_ok)
        with pytest.raises(ValueError):
            compute_per_pattern_recall(p_ok, meta_ok.drop(columns=["label"]))
        with pytest.raises(ValueError):
            compute_per_pattern_recall(np.array([0.1, np.inf, 0.2, 0.7]), meta_ok)


class TestBaselines:
    """
    Unit tests for Stage 3 Phase 3.1 classical baseline wrappers (LR, RF, XGBoost).

    Use:
        Verifies baseline model training, scoring, feature attribution, and input validation guards.
    What this class contains:
        Smoke fit/score verification for every model in BASELINE_MODELS plus validation checks
        for compute_scale_pos_weight, extract_top_features, and invalid input handling.
    Technologies used and why:
        scikit-learn and xgboost estimators tested on compact synthetic matrices for speed.
    Key design and overall design:
        Exercises the exact public helper API in src.fraud_ml.models.baselines.
    """

    def test_baselines_smoke_fit_and_score_all_models(self) -> None:
        """
        Verify LogisticRegression, RandomForest, and XGBoost fit and score cleanly on 33 features.

        Use: Guarantees baseline wrapper contract consistency before full dataset_v2 runs.
        How it works: Runs run_baseline_experiment on separable synthetic data for all 3 models,
                      checking probability bounds, float64 dtype, AP > 0.5, and top features.
        Concepts: Uniform baseline dispatch across linear and tree-ensemble classifiers.
        Places used: pytest Stage 3 baselines validation.
        Output: Before: synthetic train/val arrays. After: verified fitted models & scores.
        """
        x_tr, y_tr, x_va, y_va = _synthetic_classification_data()
        for model_name in BASELINE_MODELS:
            res = run_baseline_experiment(
                model_name=model_name,
                X_train=x_tr,
                y_train=y_tr,
                X_val=x_va,
                seed=42,
                feature_names=list(FEATURE_COLUMNS),
            )
            probs = res["y_prob_val"]
            assert probs.shape == (len(x_va),)
            assert probs.dtype == np.float64
            assert np.all(np.isfinite(probs))
            assert np.all((probs >= 0.0) & (probs <= 1.0))
            assert average_precision_score(y_va, probs) > 0.5

            info = res["train_info"]
            assert info["model_name"] == model_name
            assert info["n_train"] == len(x_tr)
            assert info["n_train_pos"] == int(y_tr.sum())
            assert info["fit_time_sec"] >= 0.0

            top = res["top_features"]
            assert len(top) == 8
            for item in top:
                assert item["feature"] in FEATURE_COLUMNS
                assert item["importance"] >= 0.0

    def test_compute_scale_pos_weight_and_input_validation(self) -> None:
        """
        Verify train-only scale_pos_weight math and strict input/error guards in baselines.

        Use: Ensures invalid arrays, non-finite inputs, or missing positive labels fail loudly.
        How it works: Tests compute_scale_pos_weight edge cases, unknown model names, missing
                      XGBoost y_train, and NaN/Inf feature rejection during fit and score.
        Concepts: Defensive input validation and train-only imbalance weighting.
        Places used: pytest Stage 3 baselines validation.
        Output: Before: valid and invalid synthetic inputs. After: verified ratios and ValueErrors.
        """
        assert compute_scale_pos_weight(np.array([0, 0, 0, 1])) == pytest.approx(3.0)
        with pytest.raises(ValueError):
            compute_scale_pos_weight(np.zeros(10, dtype=np.int64))
        with pytest.raises(ValueError):
            compute_scale_pos_weight(np.array([], dtype=np.int64))
        with pytest.raises(ValueError):
            build_baseline_estimator("unknown_model")
        with pytest.raises(ValueError):
            build_baseline_estimator("xgboost", y_train=None)

        x_tr, y_tr, x_va, _ = _synthetic_classification_data(n_train=60, n_val=20)
        x_bad = x_tr.copy()
        x_bad[0, 0] = np.nan
        with pytest.raises(ValueError):
            train_baseline_model("logistic_regression", x_bad, y_tr)

        model, _ = train_baseline_model("logistic_regression", x_tr, y_tr, seed=42)
        x_va_inf = x_va.copy()
        x_va_inf[1, 2] = np.inf
        with pytest.raises(ValueError):
            score_baseline_model(model, x_va_inf)

    def test_extract_top_features_and_numeric_guards(self) -> None:
        """
        Verify `extract_top_features` bounds checks and baseline fractional/overflow validation.

        Use: Prevents negative-slice bugs on `top_k < 0`, `IndexError` on short `feature_names`,
             silent label truncation, and `float32` overflow in baseline wrappers.
        How it works: Fits LR & RF on synthetic data, checks `top_k=0`, `top_k=-1`, `top_k=True`,
                      too-short `feature_names`, `[0.9, 0.1]` fractional labels, and `1e40` inputs.
        Concepts: Bounds-checked feature attribution and strict binary/finite array validation.
        Places used: pytest Stage 3 baselines regression validation.
        Output: Before: fitted models & malformed edge inputs. After: clean returns & `ValueError`s.
        """
        x_tr, y_tr, _, _ = _synthetic_classification_data(n_train=80, n_val=20)
        lr_model, _ = train_baseline_model("logistic_regression", x_tr, y_tr, seed=42)
        rf_model, _ = train_baseline_model("random_forest", x_tr, y_tr, seed=42)

        assert extract_top_features(lr_model, list(FEATURE_COLUMNS), top_k=0) == []
        assert extract_top_features(rf_model, list(FEATURE_COLUMNS), top_k=0) == []

        for bad_k in (-1, True):
            with pytest.raises(ValueError):
                extract_top_features(lr_model, list(FEATURE_COLUMNS), top_k=bad_k)  # type: ignore[arg-type]

        for fitted in (lr_model, rf_model):
            with pytest.raises(ValueError):
                extract_top_features(fitted, list(FEATURE_COLUMNS[:5]), top_k=3)

        with pytest.raises(ValueError):
            compute_scale_pos_weight(np.array([0.9, 0.1], dtype=np.float64))
        with pytest.raises(ValueError):
            train_baseline_model("logistic_regression", x_tr[:2], np.array([0.9, 0.1]))
        x_over = x_tr.copy().astype(np.float64)
        x_over[0, 0] = 1e40
        with pytest.raises(ValueError):
            train_baseline_model("logistic_regression", x_over, y_tr)


class TestFedShieldMLP:
    """
    Unit tests for the shared FL-compatible PyTorch FedShieldMLP architecture.

    Use:
        Verifies FedShieldMLP state_dict parity, checkpoint I/O, vectorization, and overflow guards.
    What this class contains:
        Tests verifying client state_dict structural identity, CPU checkpoint save/load parity,
        parameter count accuracy, and flat vector round-trip / simulated FedAvg averaging.
    Technologies used and why:
        PyTorch nn.Module and NumPy vectors mirroring Flower FedAvg and TenSEAL CKKS workflows.
    Key design and overall design:
        Directly imports FedShieldMLP and verifies zero-buffer parameter alignment and tensor math.
    """

    def test_identical_state_dict_keys_and_shapes_across_clients(self) -> None:
        """
        Verify two independent FedShieldMLP client instances share identical state_dict schemas.

        Use: Guarantees Flower FedAvg and CKKS aggregation align parameter tensors 1-to-1 across banks.
        How it works: Instantiates two models under distinct seeds, compares state_dict keys/shapes,
                      confirms zero buffers, checks count_parameters(), and verifies forward shape.
        Concepts: Deterministic buffer-free neural architecture across federated silos.
        Places used: pytest Stage 3 MLP validation.
        Output: Before: two independent FedShieldMLP instances. After: verified state_dict & shape match.
        """
        torch.manual_seed(11)
        client_a = FedShieldMLP(input_dim=33, hidden_dims=(64, 32), dropout=0.15)
        torch.manual_seed(29)
        client_b = FedShieldMLP(input_dim=33, hidden_dims=(64, 32), dropout=0.15)

        sd_a = client_a.state_dict()
        sd_b = client_b.state_dict()
        assert list(sd_a.keys()) == list(sd_b.keys())
        for key in sd_a:
            assert sd_a[key].shape == sd_b[key].shape
            assert sd_a[key].dtype == sd_b[key].dtype

        assert list(client_a.buffers()) == []
        expected_params = sum(p.numel() for p in client_a.parameters())
        assert client_a.count_parameters() == expected_params
        assert client_a.count_parameters() == 4289

        client_a.eval()
        with torch.no_grad():
            logits = client_a(torch.randn(8, 33, dtype=torch.float32))
        assert logits.shape == (8, 1)
        assert logits.dtype == torch.float32
        assert torch.isfinite(logits).all()

    def test_checkpoint_save_load_cpu_parity(self, tmp_path) -> None:
        """
        Verify save_checkpoint and load_checkpoint(..., map_location='cpu') preserve exact predictions.

        Use: Ensures saved Stage 3 checkpoints reload identically in eval() mode for CPU serving.
        How it works: Saves model with extra_meta to tmp_path, reloads on CPU, runs identical batch
                      in eval() mode, and asserts logit parity plus preserved metadata.
        Concepts: Architecture-verified portable PyTorch checkpointing.
        Places used: pytest Stage 3 MLP validation.
        Output: Before: initialized FedShieldMLP & batch. After: exact prediction & metadata parity.
        """
        torch.manual_seed(42)
        model = FedShieldMLP(input_dim=33, hidden_dims=(64, 32), dropout=0.15)
        model.eval()
        x_batch = torch.randn(16, 33, dtype=torch.float32)
        with torch.no_grad():
            orig_logits = model(x_batch)

        ckpt_path = str(tmp_path / "mlp_ckpt.pt")
        extra_meta = {"bank_id": "Axis", "round": 3, "provisional": True}
        model.save_checkpoint(ckpt_path, extra_meta=extra_meta)

        reloaded = FedShieldMLP.load_checkpoint(ckpt_path, map_location="cpu")
        reloaded.eval()
        with torch.no_grad():
            loaded_logits = reloaded(x_batch)

        assert torch.allclose(orig_logits, loaded_logits, atol=1e-6)
        assert reloaded.checkpoint_meta == extra_meta

    def test_parameter_vector_roundtrip_and_fedavg_averaging(self) -> None:
        """
        Verify flat parameter vector round-trip and simulated FedAvg averaging across two models.

        Use: Validates the exact 1-D vectorization path used by Flower FedAvg and TenSEAL CKKS.
        How it works: Extracts v1 and v2 vectors, verifies mutation & exact restoration of m1, computes
                      0.5*(v1+v2), loads into m_avg, and checks exact state_dict tensor averages.
        Concepts: Flat parameter vector serialization and FedAvg linear parameter averaging.
        Places used: pytest Stage 3 MLP validation.
        Output: Before: two distinct FedShieldMLP models. After: verified round-trip & FedAvg parity.
        """
        torch.manual_seed(101)
        m1 = FedShieldMLP(input_dim=33, hidden_dims=(64, 32), dropout=0.15)
        torch.manual_seed(202)
        m2 = FedShieldMLP(input_dim=33, hidden_dims=(64, 32), dropout=0.15)
        m_avg = FedShieldMLP(input_dim=33, hidden_dims=(64, 32), dropout=0.15)

        m1.eval()
        x_probe = torch.randn(12, 33, dtype=torch.float32)
        with torch.no_grad():
            pre_out = m1(x_probe).clone()

        v1 = m1.get_parameters_vector()
        v2 = m2.get_parameters_vector()
        assert isinstance(v1, np.ndarray)
        assert v1.ndim == 1
        assert v1.size == m1.count_parameters()
        assert np.all(np.isfinite(v1))

        m1.set_parameters_vector(np.zeros_like(v1))
        with torch.no_grad():
            zero_out = m1(x_probe)
        assert not torch.allclose(pre_out, zero_out)

        m1.set_parameters_vector(v1)
        with torch.no_grad():
            restored_out = m1(x_probe)
        assert torch.allclose(pre_out, restored_out, atol=1e-6)

        v_avg = 0.5 * v1 + 0.5 * v2
        m_avg.set_parameters_vector(v_avg)
        np.testing.assert_allclose(m_avg.get_parameters_vector(), v_avg, atol=1e-6)

        sd1 = m1.state_dict()
        sd2 = m2.state_dict()
        sd_avg = m_avg.state_dict()
        for key in sd_avg:
            expected = 0.5 * sd1[key] + 0.5 * sd2[key]
            assert torch.allclose(sd_avg[key], expected, atol=1e-6)

        with pytest.raises(ValueError):
            m1.set_parameters_vector(v1[:-1])
        bad_vec = v1.copy()
        bad_vec[0] = np.nan
        with pytest.raises(ValueError):
            m1.set_parameters_vector(bad_vec)

    def test_mlp_overflow_and_checkpoint_contract_guards(self, tmp_path) -> None:
        """
        Verify `set_parameters_vector` float32 overflow guards and `load_checkpoint` validation.

        Use: Ensures `1e40` float64 parameters cannot silently turn into `inf` inside float32
             weights and malformed/foreign checkpoints fail cleanly on load.
        How it works: Feeds `1e40` and bool vectors to `set_parameters_vector`, verifies bool
                      hyperparameter rejection in `__init__`, and saves altered checkpoint dicts
                      with invalid `architecture` or `output_dim` to test `load_checkpoint`.
        Concepts: Float32 parameter safety and checkpoint schema verification.
        Places used: pytest Stage 3 MLP regression validation.
        Output: Before: extreme/malformed vectors & checkpoints. After: `ValueError` assertions.
        """
        model = FedShieldMLP(input_dim=33, hidden_dims=(64, 32), dropout=0.15)
        n_params = model.count_parameters()

        with pytest.raises(ValueError):
            model.set_parameters_vector(np.full(n_params, 1e40, dtype=np.float64))
        with pytest.raises(ValueError):
            model.set_parameters_vector([True] + [0.0] * (n_params - 1))  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            FedShieldMLP(input_dim=True, hidden_dims=(16,))  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            FedShieldMLP(input_dim=33, hidden_dims=(16,), dropout=True)  # type: ignore[arg-type]

        good_ckpt = str(tmp_path / "good.pt")
        model.save_checkpoint(good_ckpt)
        payload = torch.load(good_ckpt, map_location="cpu", weights_only=True)

        bad_arch_ckpt = str(tmp_path / "bad_arch.pt")
        p_arch = dict(payload)
        p_arch["model_config"] = {**payload["model_config"], "architecture": "OtherNet"}
        torch.save(p_arch, bad_arch_ckpt)
        with pytest.raises(ValueError):
            FedShieldMLP.load_checkpoint(bad_arch_ckpt, map_location="cpu")

        bad_out_ckpt = str(tmp_path / "bad_out.pt")
        p_out = dict(payload)
        p_out["model_config"] = {**payload["model_config"], "output_dim": 2}
        torch.save(p_out, bad_out_ckpt)
        with pytest.raises(ValueError):
            FedShieldMLP.load_checkpoint(bad_out_ckpt, map_location="cpu")


class TestTorchLoaders:
    """
    Unit and integration tests for Stage 3 PyTorch Datasets, DataLoaders, and class weighting.

    Use:
        Validates PyTorch Dataset tensor contracts, `compute_pos_weight`, and leak-safe DataLoaders.
    What this class contains:
        Tests for compute_pos_weight capping/edge cases, BankTransactionDataset tensor types,
        held-out test split PermissionError guards, pattern exclusion on Axis train, and
        centralized DataLoader shape/count parity.
    Technologies used and why:
        PyTorch Dataset/DataLoader + dataset_v2 parquet splits + CausalPreprocessor.
    Key design and overall design:
        Directly imports torch_loaders helpers and skips dataset_v2 tests only if dataset_v2 is absent.
    """

    def test_compute_pos_weight_and_edge_cases(self) -> None:
        """
        Verify compute_pos_weight computes n_neg/n_pos, clamps at max_weight, and handles edge cases.

        Use: Prevents extreme gradient explosions or ZeroDivisionError on single-class batches.
        How it works: Tests normal imbalance, extreme imbalance capped at 50.0, all-zero and all-one
                      vectors, DataFrame label input, and ValueError on empty/invalid max_weight.
        Concepts: Bounded cost-sensitive positive weighting for BCEWithLogitsLoss.
        Places used: pytest Stage 3 DataLoader validation.
        Output: Before: binary label arrays/DataFrames. After: verified positive weight floats.
        """
        y_norm = np.array([0] * 90 + [1] * 10, dtype=np.int64)
        assert compute_pos_weight(y_norm, max_weight=50.0) == pytest.approx(9.0)

        y_extreme = np.array([0] * 1000 + [1], dtype=np.int64)
        assert compute_pos_weight(y_extreme, max_weight=50.0) == pytest.approx(50.0)

        y_df = pd.DataFrame({"label": y_norm})
        assert compute_pos_weight(y_df, max_weight=50.0) == pytest.approx(9.0)

        w_zero_pos = compute_pos_weight(np.zeros(25, dtype=np.int64), max_weight=50.0)
        assert np.isfinite(w_zero_pos) and w_zero_pos == pytest.approx(1.0)

        w_all_pos = compute_pos_weight(np.ones(25, dtype=np.int64), max_weight=50.0)
        assert np.isfinite(w_all_pos) and 0.0 < w_all_pos <= 50.0

        assert compute_pos_weight(np.zeros(25, dtype=np.int64), max_weight=0.5) == pytest.approx(0.5)
        assert compute_pos_weight(np.ones(25, dtype=np.int64), max_weight=0.5) == pytest.approx(0.5)
        assert compute_pos_weight(pd.DataFrame({"target": [0, 0, 0, 1]}), max_weight=50.0) == pytest.approx(3.0)

        with pytest.raises(ValueError):
            compute_pos_weight(np.array([], dtype=np.int64))
        with pytest.raises(ValueError):
            compute_pos_weight(y_norm, max_weight=0.0)
        with pytest.raises(ValueError):
            compute_pos_weight(y_norm, max_weight=np.nan)
        with pytest.raises(ValueError):
            compute_pos_weight(y_norm, max_weight=np.inf)
        with pytest.raises(ValueError):
            compute_pos_weight(y_norm, max_weight=True)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            compute_pos_weight(np.array([0.9, 0.1], dtype=np.float64))
        with pytest.raises(ValueError):
            compute_pos_weight(np.array([True, False], dtype=bool))
        with pytest.raises(ValueError):
            compute_pos_weight(pd.DataFrame({"a": [0, 1], "b": [1, 0]}))

    def test_bank_transaction_dataset_shapes_and_validation(self) -> None:
        """
        Verify BankTransactionDataset produces float32 CPU tensors and rejects invalid inputs.

        Use: Enforces exact (N, 33) feature and (N, 1) BCE target tensor contracts.
        How it works: Instantiates BankTransactionDataset on synthetic arrays, checks item shapes
                      and float32 dtypes, and asserts ValueError on NaN, bool, overflow,
                      fractional labels, mismatched lengths, or misaligned DataLoader splits.
        Concepts: PyTorch Dataset tensor contract validation.
        Places used: pytest Stage 3 DataLoader validation.
        Output: Before: synthetic X, y arrays. After: verified Dataset tensor shapes & error checks.
        """
        x = np.random.default_rng(5).normal(size=(24, 33)).astype(np.float64)
        y = np.array([0, 1] * 12, dtype=np.int64)
        ds = BankTransactionDataset(x, y)

        assert len(ds) == 24
        x0, y0 = ds[0]
        assert x0.shape == (33,)
        assert x0.dtype == torch.float32
        assert y0.shape == (1,)
        assert y0.dtype == torch.float32

        x_nan = x.copy()
        x_nan[0, 0] = np.nan
        with pytest.raises(ValueError):
            BankTransactionDataset(x_nan, y)
        with pytest.raises(ValueError):
            BankTransactionDataset(x, y[:-1])
        with pytest.raises(ValueError):
            BankTransactionDataset(x[:2], np.array([0.9, 0.1]))
        with pytest.raises(ValueError):
            BankTransactionDataset(x[:2].astype(bool), np.array([0, 1]))
        x_over = x[:2].copy()
        x_over[0, 0] = 1e40
        with pytest.raises(ValueError):
            BankTransactionDataset(x_over, np.array([0, 1]))
        with pytest.raises(ValueError):
            BankTransactionDataset(x[:2], np.zeros((2, 2), dtype=np.int64))

        df_x = pd.DataFrame(x[:4], columns=FEATURE_COLUMNS)
        prep = CausalPreprocessor().fit(df_x)
        df_y = pd.DataFrame({"label": [0, 1, 0]})
        df_m = pd.DataFrame({"fraud_type": [None, "rapid_burst", None, None]})
        with pytest.raises(ValueError):
            _build_dataloader_from_split(df_x, df_y, df_m, prep)

    def test_heldout_test_split_guard(self) -> None:
        """
        Verify bank and centralized PyTorch DataLoaders raise PermissionError on test when locked.

        Use: Guarantees Stage 3 training/tuning loaders cannot accidentally access held-out June test data.
        How it works: Fits CausalPreprocessor on Axis train, then calls create_bank_dataloader and
                      create_centralized_dataloader with split='test' and include_test=False.
        Concepts: Programmatic held-out test split isolation.
        Places used: pytest Stage 3 DataLoader validation.
        Output: Before: fitted preprocessor & test split name. After: verified PermissionErrors.
        """
        if not os.path.exists(os.path.join(V2_DIR, "manifest.json")):
            pytest.skip("dataset_v2 not built yet.")

        x_tr, _, _ = load_bank_split(V2_DIR, "Axis", "train", include_test=False)
        prep = CausalPreprocessor().fit(x_tr)

        with pytest.raises(PermissionError):
            create_bank_dataloader(V2_DIR, "Axis", "test", prep, include_test=False)
        with pytest.raises(PermissionError):
            create_centralized_dataloader(V2_DIR, "test", prep, include_test=False)

    def test_bank_dataloader_shapes_and_exclude_patterns(self) -> None:
        """
        Verify create_bank_dataloader batch tensor shapes and exclude_patterns filtering on Axis train.

        Use: Confirms Stage 4 emerging-pattern holdout filtering removes every target-pattern row.
        How it works: Loads Axis train split, builds full and filtered DataLoaders (excluding
                      'possible_account_takeover'), checks exact batch shapes (B, 33)/(B, 1) float32,
                      and verifies removed row count equals Axis train ATO count (93 rows).
        Concepts: Bank-local batching and Stage 4 emerging-pattern masking.
        Places used: pytest Stage 3 DataLoader validation.
        Output: Before: Axis dataset_v2 train split. After: verified batch shapes & filtered row count.
        """
        if not os.path.exists(os.path.join(V2_DIR, "manifest.json")):
            pytest.skip("dataset_v2 not built yet.")

        x_tr, _, m_tr = load_bank_split(V2_DIR, "Axis", "train", include_test=False)
        prep = CausalPreprocessor().fit(x_tr)

        loader_all = create_bank_dataloader(
            V2_DIR,
            bank_id="Axis",
            split="train",
            preprocessor=prep,
            batch_size=256,
            shuffle=False,
            include_test=False,
        )
        assert len(loader_all.dataset) == len(x_tr)
        x_b, y_b = next(iter(loader_all))
        assert x_b.shape == (256, 33)
        assert x_b.dtype == torch.float32
        assert y_b.shape == (256, 1)  # aligned with FedShieldMLP (B, 1) logits for BCEWithLogitsLoss
        assert y_b.dtype == torch.float32
        assert torch.isfinite(x_b).all()

        n_ato = int((m_tr["fraud_type"] == "possible_account_takeover").sum())
        assert n_ato > 0
        loader_excl = create_bank_dataloader(
            V2_DIR,
            bank_id="Axis",
            split="train",
            preprocessor=prep,
            batch_size=256,
            shuffle=False,
            include_test=False,
            exclude_patterns=["possible_account_takeover"],
        )
        assert len(loader_excl.dataset) == len(x_tr) - n_ato

    def test_centralized_dataloader_shapes_and_count(self) -> None:
        """
        Verify create_centralized_dataloader loads pooled splits with exact batch shapes and counts.

        Use: Confirms centralized reference MLP training/eval shares identical tensor format with silos.
        How it works: Fits CausalPreprocessor on centralized train, builds centralized val DataLoader,
                      and verifies batch shapes (B, 33)/(B, 1) float32 and exact dataset length.
        Concepts: Non-private centralized benchmark DataLoader parity.
        Places used: pytest Stage 3 DataLoader validation.
        Output: Before: centralized train/val splits. After: verified batch shapes and val length.
        """
        if not os.path.exists(os.path.join(V2_DIR, "manifest.json")):
            pytest.skip("dataset_v2 not built yet.")

        x_tr, _, _ = load_centralized_split(V2_DIR, "train", include_test=False)
        x_va, _, _ = load_centralized_split(V2_DIR, "val", include_test=False)
        prep = CausalPreprocessor().fit(x_tr)

        loader_val = create_centralized_dataloader(
            V2_DIR,
            split="val",
            preprocessor=prep,
            batch_size=512,
            shuffle=False,
            include_test=False,
        )
        assert len(loader_val.dataset) == len(x_va)
        x_b, y_b = next(iter(loader_val))
        assert x_b.shape == (512, 33)
        assert x_b.dtype == torch.float32
        assert y_b.shape == (512, 1)
        assert y_b.dtype == torch.float32
        assert torch.isfinite(x_b).all()


class TestFedShieldInferenceService:
    """
    Unit and integration tests for CPU inference serving via FedShieldInferenceService.

    Use:
        Validates CPU serving parity, type/overflow guards, and contract checks for Person 3.
    What this class contains:
        A self-contained tmp_path CPU inference test, adversarial input/config guard tests, and an
        integration test against models_export/provisional_mlp_v1 (skipping if artifact is absent).
    Technologies used and why:
        CPU PyTorch FedShieldMLP + CausalPreprocessor + engineer_single_transaction.
    Key design and overall design:
        Reuses _assert_inference_service_contract across both synthetic and exported packages.
    """

    def test_synthetic_package_cpu_parity_and_validation(self, tmp_path) -> None:
        """
        Verify FedShieldInferenceService CPU inference, parity, and validation on a synthetic package.

        Use: Exercises the complete inference contract in isolation without waiting for Stage 3 exports.
        How it works: Builds a 4-file package in tmp_path and verifies parity & ValueError guards.
        Concepts: Train-serving feature parity and defensive CPU API validation.
        Places used: pytest Stage 3 inference unit validation.
        Output: Before: tmp_path package directory. After: verified CPU predictions & guards.
        """
        pkg_dir = str(tmp_path / "synthetic_mlp_v1")
        _build_synthetic_inference_package(pkg_dir)
        svc = FedShieldInferenceService(pkg_dir)
        _assert_inference_service_contract(svc)

    def test_provisional_inference_cpu_parity_and_validation(self) -> None:
        """
        Verify provisional CPU inference returns valid probabilities, parity, and safe ValueErrors.

        Use: Validates Person 3's CPU inference contract end-to-end against provisional_mlp_v1.
        How it works: Instantiates FedShieldInferenceService(PROVISIONAL_DIR), runs the shared
                      contract assertions, and scores a sample from sample_features_p3.json.
        Concepts: Co-versioned provisional CPU model artifact verification.
        Places used: pytest Stage 3 inference integration validation.
        Output: Before: provisional export package & sample tx. After: verified CPU predictions & guards.
        """
        if not os.path.isdir(PROVISIONAL_DIR):
            pytest.skip(f"Missing provisional export artifact at {PROVISIONAL_DIR}.")

        svc = FedShieldInferenceService(PROVISIONAL_DIR)
        _assert_inference_service_contract(svc)

        if os.path.exists(P3_SAMPLES_JSON):
            with open(P3_SAMPLES_JSON, "r", encoding="utf-8") as fh:
                p3_items = json.load(fh)
            sample_item = p3_items[0]
            p3_vec = np.asarray(sample_item["bank_local_features_ordered"], dtype=np.float32).reshape(1, 33)
            res_p3 = svc.predict_from_features(p3_vec)
            assert isinstance(res_p3, dict)
            assert 0.0 <= float(res_p3["fraud_probability"]) <= 1.0
            assert res_p3.get("provisional") is True

    def test_inference_adversarial_type_overflow_and_contract_guards(self, tmp_path) -> None:
        """
        Verify strict guards against float32 overflow, booleans, complex numbers, duplicate DF cols, and config mismatches.

        Use: Confirms Track 2 hardening fixes reject every adversarial input cleanly with `ValueError`.
        How it works: Builds a synthetic package in `tmp_path` and tests `1e308` overflow, Python
                      `bool`/`np.bool_`/`torch.bool`/mixed bool lists/`bool` & `object` DataFrame
                      columns, `complex`/`np.complex*`/`torch.complex*` inputs, duplicate DataFrame
                      columns, invalid `tx_dict['amount']`, and mismatched `model_config`/`threshold_config`.
        Concepts: Type-safe serving contract enforcement and backward-compatible config hardening.
        Places used: pytest Stage 3 inference regression validation.
        Output: Before: synthetic inference package & adversarial inputs. After: verified `ValueError`s.
        """
        pkg_dir = tmp_path / "adv_pkg"
        _build_synthetic_inference_package(str(pkg_dir))
        svc = FedShieldInferenceService(str(pkg_dir))

        tx_dict, history_df = _sample_tx_and_history()
        combined = pd.concat([history_df, pd.DataFrame([tx_dict])], ignore_index=True)
        feats_df = engineer_features(combined).iloc[[-1]].reset_index(drop=True)
        base_vec = feats_df.to_numpy(dtype=np.float64).reshape(-1)
        base_dict = feats_df.iloc[0].to_dict()

        # 1. Float32 overflow (`1e308` must raise ValueError, never silently become NaN / GENUINE)
        df_over = feats_df.copy()
        df_over.iloc[0, 0] = 1e308
        with pytest.raises(ValueError):
            svc.predict_from_features(df_over)
        vec_over = base_vec.copy()
        vec_over[0] = 1e308
        with pytest.raises(ValueError):
            svc.predict_from_features(vec_over)
        dict_over = dict(base_dict)
        dict_over["amount"] = 1e308
        with pytest.raises(ValueError):
            svc.predict_from_features(dict_over)

        # 2. Uniform boolean rejection across scalars, lists, arrays, tensors, and DataFrames
        dict_np_bool = dict(base_dict)
        dict_np_bool["amount"] = np.bool_(True)
        with pytest.raises(ValueError):
            svc.predict_from_features(dict_np_bool)
        with pytest.raises(ValueError):
            svc.predict_from_features(np.array(True))
        with pytest.raises(ValueError):
            svc.predict_from_features([True] + [0.0] * 32)
        with pytest.raises(ValueError):
            svc.predict_from_features([[True] + [0.0] * 32])
        with pytest.raises(ValueError):
            svc.predict_from_features([np.bool_(False)] + [0.0] * 32)
        with pytest.raises(ValueError):
            svc.predict_from_features(torch.zeros(33, dtype=torch.bool))

        df_bool_col = feats_df.copy()
        df_bool_col["is_new_beneficiary"] = True
        with pytest.raises(ValueError):
            svc.predict_from_features(df_bool_col)

        df_nullable_bool = feats_df.copy()
        df_nullable_bool["is_new_beneficiary"] = pd.Series([True], dtype="boolean")
        with pytest.raises(ValueError):
            svc.predict_from_features(df_nullable_bool)

        df_obj_bool = feats_df.copy()
        df_obj_bool["is_new_beneficiary"] = pd.Series([True], dtype="object")
        with pytest.raises(ValueError):
            svc.predict_from_features(df_obj_bool)

        # 3. Complex dtype rejection across arrays, tensors, lists, dicts, and DataFrames
        with pytest.raises(ValueError):
            svc.predict_from_features(np.zeros(33, dtype=np.complex128))
        with pytest.raises(ValueError):
            svc.predict_from_features(torch.zeros(33, dtype=torch.complex64))
        with pytest.raises(ValueError):
            svc.predict_from_features([1 + 2j] + [0.0] * 32)
        dict_cplx = dict(base_dict)
        dict_cplx["amount"] = 1 + 2j
        with pytest.raises(ValueError):
            svc.predict_from_features(dict_cplx)
        df_cplx = feats_df.copy()
        df_cplx["amount"] = np.complex128(1 + 2j)
        with pytest.raises(ValueError):
            svc.predict_from_features(df_cplx)

        # 4. Duplicate DataFrame column guard
        df_dup = pd.concat([feats_df, feats_df[["amount"]]], axis=1)
        with pytest.raises(ValueError):
            svc.predict_from_features(df_dup)

        # 5. tx_dict["amount"] uniform bool / np.bool_ / complex / non-positive / non-finite guard
        for bad_amt in (True, np.bool_(True), 1 + 2j, np.nan, np.inf, 0.0, -5.0, "100.0"):
            bad_tx = dict(tx_dict)
            bad_tx["amount"] = bad_amt
            with pytest.raises(ValueError):
                svc.predict_transaction(bad_tx)

        # 6. __init__ contract hardening (bool threshold, version/provisional/dropout mismatch, minimal backward compat)
        mcfg_path = pkg_dir / "model_config.json"
        tcfg_path = pkg_dir / "threshold_config.json"
        orig_mcfg = json.loads(mcfg_path.read_text(encoding="utf-8"))
        orig_tcfg = json.loads(tcfg_path.read_text(encoding="utf-8"))

        tcfg_path.write_text(json.dumps({**orig_tcfg, "threshold": True}), encoding="utf-8")
        with pytest.raises(ValueError):
            FedShieldInferenceService(str(pkg_dir))
        tcfg_path.write_text(json.dumps(orig_tcfg), encoding="utf-8")

        mcfg_path.write_text(json.dumps({**orig_mcfg, "feature_contract_version": "9.9.9"}), encoding="utf-8")
        with pytest.raises(ValueError):
            FedShieldInferenceService(str(pkg_dir))

        mcfg_path.write_text(json.dumps({**orig_mcfg, "provisional": False}), encoding="utf-8")
        with pytest.raises(ValueError):
            FedShieldInferenceService(str(pkg_dir))

        mcfg_path.write_text(json.dumps({**orig_mcfg, "dropout": 0.5}), encoding="utf-8")
        with pytest.raises(ValueError):
            FedShieldInferenceService(str(pkg_dir))

        minimal_mcfg = {
            "feature_columns": orig_mcfg["feature_columns"],
            "input_dim": orig_mcfg["input_dim"],
            "hidden_dims": orig_mcfg["hidden_dims"],
        }
        minimal_tcfg = {"threshold": orig_tcfg["threshold"]}
        mcfg_path.write_text(json.dumps(minimal_mcfg), encoding="utf-8")
        tcfg_path.write_text(json.dumps(minimal_tcfg), encoding="utf-8")
        svc_min = FedShieldInferenceService(str(pkg_dir))
        assert svc_min.provisional is True
        assert svc_min.feature_contract_version == FEATURE_CONTRACT_VERSION


class TestStage3ExperimentGuards:
    """
    Unit tests for Stage 3 experiment script guards, dynamic FPR formatting, and portable paths.

    Use:
        Verifies Stage 3 CLI/runner hyperparameter guards, dynamic labels, and portable path output.
    What this class contains:
        Tests validating `epochs >= 1` and `max_fpr` parameter guards, dynamic `Recall@{max_fpr:.1%}FPR`
        formatting in Markdown reports and stdout summaries, and repo-relative JSON path helpers.
    Technologies used and why:
        Direct unit calls against `run_stage3_baselines` and `run_stage3_mlp` using `tmp_path`
        and `capsys` with zero modifications to `models_export/` or `evaluation/results/`.
    Key design and overall design:
        Verifies CLI/experiment guards and formatting logic cleanly without launching full training.
    """

    def test_experiment_guards_dynamic_fpr_and_relative_paths(self, tmp_path, capsys) -> None:
        """
        Verify Stage 3 experiment input guards, dynamic FPR labels, and repo-relative path serialization.

        Use: Ensures Stage 3 scripts reject invalid hyperparameters and never emit hardcoded `2%`
             labels or machine-specific absolute paths in reports/JSON artifacts.
        How it works: Checks `epochs=0` and invalid `max_fpr` errors, renders a synthetic Markdown
                      report via `_write_markdown_report` at `max_fpr=0.03`, checks `_print_summary`
                      at `max_fpr=0.03`, and verifies `_rel_repo_path` on in-repo paths.
        Concepts: Dynamic reporting labels and portable JSON artifact paths.
        Places used: pytest Stage 3 experiment runner validation.
        Output: Before: synthetic payloads & bad args. After: verified guards, labels, & POSIX paths.
        """
        with pytest.raises(ValueError):
            stage3_mlp_mod.run_stage3_mlp(epochs=0)
        with pytest.raises(ValueError):
            stage3_mlp_mod.run_stage3_mlp(batch_size=0)
        with pytest.raises(ValueError):
            stage3_baselines_mod.run_stage3_baselines(max_fpr=-0.1)

        in_repo_target = os.path.join(_ROOT, "models_export", "handoff_p2", "initial_mlp_v1.pt")
        assert stage3_mlp_mod._rel_repo_path(in_repo_target) == "models_export/handoff_p2/initial_mlp_v1.pt"

        dummy_vm = {
            "average_precision": 0.5,
            "roc_auc": 0.8,
            "precision": 0.4,
            "recall": 0.6,
            "f1": 0.48,
            "fpr": 0.025,
            "threshold": 0.55,
            "recall_at_fpr": {
                "0.01": {"recall": 0.4},
                "0.02": {"recall": 0.5},
                "0.05": {"recall": 0.7},
            },
        }
        dummy_model_entry = {
            "display_name": "Dummy",
            "train_info": {"fit_time_sec": 0.1, "hyperparameters": {"scale_pos_weight": 10.0}},
            "threshold_selection": {"val_recall": 0.6},
            "val_metrics": dummy_vm,
            "per_pattern_recall": {"rapid_burst": {"count": 5, "recall": 0.8}},
        }
        dummy_models = {m: dummy_model_entry for m in BASELINE_MODELS}
        dummy_scope = {
            "n_train": 100,
            "n_train_pos": 5,
            "train_prevalence": 0.05,
            "n_val": 50,
            "n_val_pos": 3,
            "val_prevalence": 0.06,
            "models": dummy_models,
        }
        dummy_local = {b: dummy_scope for b in stage3_baselines_mod.BANKS}
        dummy_payload = {
            "feature_contract_version": FEATURE_CONTRACT_VERSION,
            "n_features": 33,
            "seed": 42,
            "test_split_touched": False,
            "max_fpr_budget": 0.03,
            "centralized": dummy_scope,
            "local_banks": dummy_local,
            "local_bank_summary": stage3_baselines_mod._summarize_local_banks(dummy_local, max_fpr=0.03),
        }
        md_out = tmp_path / "report_3pct.md"
        stage3_baselines_mod._write_markdown_report(dummy_payload, str(md_out))
        md_text = md_out.read_text(encoding="utf-8")
        assert "Recall@3.0%FPR" in md_text
        assert "3.0% FPR" in md_text

        mlp_res = {
            "training_hyperparameters": {"max_fpr_target": 0.03},
            "candidate_comparison": {
                "candidates": [
                    {
                        "hidden_dims": [64, 32],
                        "n_parameters": 4289,
                        "best_epoch": 1,
                        "best_val_ap": 0.5,
                        "val_roc_auc": 0.8,
                        "val_recall_at_target_fpr": 0.6,
                        "val_recall_at_2pct_fpr": 0.5,
                    }
                ],
                "selected_architecture": {"hidden_dims": [64, 32], "n_parameters": 4289, "selected_val_ap": 0.5},
            },
            "local_bank_models": {
                b: {
                    "val_metrics": {"average_precision": 0.4, "roc_auc": 0.75},
                    "threshold_selection": {"val_recall": 0.55},
                    "best_epoch": 2,
                }
                for b in stage3_mlp_mod.BANKS
            },
            "centralized_reference": {
                "training_scope": "NON-PRIVATE POOLED REFERENCE",
                "val_metrics": {"average_precision": 0.5, "roc_auc": 0.8},
                "threshold_selection": {"val_recall": 0.6},
                "best_epoch": 3,
            },
            "cpu_inference_verification": {
                "n_samples_scored": 20,
                "model_version": "provisional_mlp_v1",
                "provisional": True,
                "threshold": 0.55,
                "n_flagged_fraud_from_features": 2,
            },
        }
        stage3_mlp_mod._print_summary(mlp_res)
        stdout = capsys.readouterr().out
        assert "Recall@3.0%FPR=" in stdout
