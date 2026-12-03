"""
run_stage5_evaluation.py — Stage 5 Phases 5.2, 5.3, and 5.4 held-out Test_Jun evaluation runner.

What this file does:
    Executes the frozen Stage 5 evaluation suite on held-out `Test_Jun` (`Jun 2026`) strictly
    using configurations frozen on `Val_May` (`configs/stage5_final_config.json`):
      1. Classical Baselines (`seed=42`): Logistic Regression, Random Forest, and XGBoost under
         both Centralized (`NON-PRIVATE POOLED REFERENCE`) and 5 Bank-Local silos.
      2. Multi-Seed Neural & Federated Arms (`seeds = [42, 43, 44]`):
         `recipient_local_only_before`, `source_local_only_after`, `fedavg_baseline` (Stage 4
         sample-weighted `R1..R8`), `fedavg_tuned` (Stage 5 winner `fedavg_tuned` `R1..R8`),
         `centralized_source_confirmed_ref` (`R8`), and `centralized_pooled_ref` (full `train`).
      3. Strict Threshold Freezing Law: Every model/bank/round/seed calibrates its `max_fpr=0.02`
         threshold strictly on `Val_May` (`include_test=False`) and applies it unchanged to `Test_Jun`.
      4. Feature-Group Ablations (`7` groups clean-retrained on `R8` + `fedavg_tuned` zero-masking
         cross-check) and Error Analysis (`fn_by_pattern`, `fp_by_hard_negative_flag`, `by_bank`,
         `dominant_bank_check` with/without `Kotak`, `known_vs_emerging_tradeoff` `R4->R8`).
      5. Optional `--ckks-json` hook (emitting `PENDING_PERSON2_CKKS` when omitted) and 5 SVG plots.

Overall design:
    Imports shared PyTorch/FL kernels from `fl_helpers` (`train_dataset_epochs_prox`,
    `prepare_scaled_scopes`, `fit_federated_r1_preprocessor`, `load_round_datasets`,
    `run_fedprox_fl_rounds`, `resolve_repo_path`, `rel_repo_path`), Stage 4 summary helpers
    (`_summarize_round_entry`, `_aggregate_mean_std`), metrics (`evaluate_scope_with_patterns`,
    `select_threshold_for_max_fpr`, `compute_adaptation_delay`,
    `compute_cross_bank_transfer_summary`), and SVG renderers (`generate_stage5_plots`) without
    duplication or touching `configs/stage5_final_config.json` / `run_stage5_tuning.py`.

Elements:
    FEATURE_GROUPS, run_stage5_evaluation, main.

Final output:
    `evaluation/results/stage5_test_results.json`,
    `evaluation/results/stage5_ablations_error_analysis.json`, and 5 SVG files in `docs/plots/`.
"""

import argparse
import copy
import math
import os
import time
from typing import Any, Optional, Sequence
import xml.etree.ElementTree as ET

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_recall_curve
import torch
from xgboost import XGBClassifier

from src.fraud_ml.data.preprocessing import CausalPreprocessor
from src.fraud_ml.data.splits import load_bank_split, load_centralized_split
from src.fraud_ml.data.torch_loaders import BankTransactionDataset, compute_pos_weight
from src.fraud_ml.evaluation.emerging_metrics import (
    EMERGING_PATTERN,
    KNOWN_PATTERNS,
    RECIPIENT_BANKS,
    SOURCE_BANK,
    compute_adaptation_delay,
    compute_cross_bank_transfer_summary,
    evaluate_scope_with_patterns,
)
from src.fraud_ml.evaluation.metrics import select_threshold_for_max_fpr
from src.fraud_ml.evaluation.stage5_plots import (
    CANONICAL_PATTERNS,
    _downsample_pr_points,
    generate_stage5_plots,
)
from src.fraud_ml.experiments.fl_helpers import (
    fit_federated_r1_preprocessor,
    load_round_datasets,
    prepare_scaled_scopes,
    rel_repo_path,
    resolve_repo_path,
    run_fedprox_fl_rounds,
    train_dataset_epochs_prox,
)
from src.fraud_ml.experiments.run_stage4_protocol import (
    ALL_BANKS,
    _aggregate_mean_std,
    _load_pooled_val_caches,
    _read_json,
    _resolve_manifest_path,
    _summarize_round_entry,
    _write_json,
)
from src.fraud_ml.features.feature_engineering import (
    FEATURE_COLUMNS,
    MERCHANT_CATEGORY_VOCAB,
    TRANSACTION_TYPE_VOCAB,
)
from src.fraud_ml.models.baselines import BASELINE_MODELS, MODEL_DISPLAY_NAMES, compute_scale_pos_weight, score_baseline_model
from src.fraud_ml.models.mlp import FedShieldMLP
from src.fraud_ml.scenarios.emerging import load_round_bank_split

_ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
DEFAULT_CONFIG_JSON = os.path.join(_ROOT, "configs", "stage5_final_config.json")
DEFAULT_TEST_RESULTS_JSON = os.path.join(_ROOT, "evaluation", "results", "stage5_test_results.json")
DEFAULT_ABLATIONS_JSON = os.path.join(_ROOT, "evaluation", "results", "stage5_ablations_error_analysis.json")
DEFAULT_PLOTS_DIR = os.path.join(_ROOT, "docs", "plots")

FEATURE_GROUPS: dict[str, list[str]] = {
    "amount_scale": ["amount", "log_amount"],
    "cyclical_time": ["hour_sin", "hour_cos", "dow_sin", "dow_cos"],
    "sender_history_deviation": [
        "sender_prior_tx_count",
        "amount_zscore_vs_sender_history",
        "amount_ratio_vs_sender_mean",
        "seconds_since_prev_sender_txn",
        "log_seconds_since_prev_sender_txn",
    ],
    "velocity_burst_windows": [
        "sender_txn_count_1h",
        "sender_txn_count_24h",
        "sender_amount_sum_1h",
        "sender_amount_sum_24h",
        "sender_distinct_receivers_1h",
        "sender_distinct_receivers_24h",
    ],
    "receiver_fan_in": [
        "receiver_fan_in_count_1h",
        "receiver_fan_in_count_24h",
        "receiver_amount_sum_1h",
    ],
    "beneficiary_novelty": ["is_new_beneficiary"],
    "rail_and_category": (
        [f"tx_type_{t}" for t in TRANSACTION_TYPE_VOCAB]
        + [f"mcat_{c}" for c in MERCHANT_CATEGORY_VOCAB]
    ),
}


def _load_split_caches(v2_dir: str) -> dict[str, Any]:
    """
    Preload separated `Val_May` (`include_test=False`) and `Test_Jun` (`include_test=True`) caches.

    Use: Loads both bank-silo and centralized splits once so multi-seed runs never re-read parquet.
    How it works: Delegates `Val_May` to `_load_pooled_val_caches` (`include_test=False`) and loads
                  `Test_Jun` identically via `load_bank_split` / `load_centralized_split` (`include_test=True`).
    Concepts: Strict `Val_May`/`Test_Jun` separation with single-pass I/O caching.
    Places used: `run_stage5_evaluation()`.
    Output: Before: `v2_dir` path. After: dict holding val & test bank/pooled caches.
    """
    bank_val_cache, cent_val_by_bank, bank_val_pooled, cent_val_pooled = _load_pooled_val_caches(v2_dir)
    bank_test_cache = {
        bank: load_bank_split(v2_dir, bank, "test", include_test=True)
        for bank in ALL_BANKS
    }
    bank_test_pooled = (
        pd.concat([bank_test_cache[b][0] for b in ALL_BANKS], ignore_index=True),
        pd.concat([bank_test_cache[b][1] for b in ALL_BANKS], ignore_index=True),
        pd.concat([bank_test_cache[b][2] for b in ALL_BANKS], ignore_index=True),
    )
    xc_te, yc_te, mc_te = load_centralized_split(v2_dir, "test", include_test=True)
    cent_test_by_bank: dict[str, tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]] = {}
    for bank in ALL_BANKS:
        mask = (mc_te["bank_id"] == bank).to_numpy()
        cent_test_by_bank[bank] = (
            xc_te.loc[mask].reset_index(drop=True),
            yc_te.loc[mask].reset_index(drop=True),
            mc_te.loc[mask].reset_index(drop=True),
        )
    return {
        "bank_val_cache": bank_val_cache,
        "cent_val_by_bank": cent_val_by_bank,
        "bank_val_pooled": bank_val_pooled,
        "cent_val_pooled": cent_val_pooled,
        "bank_test_cache": bank_test_cache,
        "cent_test_by_bank": cent_test_by_bank,
        "bank_test_pooled": bank_test_pooled,
        "cent_test_pooled": (xc_te, yc_te, mc_te),
    }


def _calibrate_and_eval_arrays(
    y_val: np.ndarray,
    p_val: np.ndarray,
    y_test: np.ndarray,
    p_test: np.ndarray,
    meta_test: pd.DataFrame,
    max_fpr: float = 0.02,
) -> dict[str, Any]:
    """
    Calibrate decision threshold strictly on `Val_May` and score `Test_Jun` unchanged.

    Use: Enforces the Stage 5 Threshold Freezing Law uniformly across all classical, local, FL,
         centralized, and ablation models without ever optimizing thresholds on `Test_Jun`.
    How it works: Selects threshold via `select_threshold_for_max_fpr(y_val, p_val, max_fpr)`,
                  evaluates `(y_test, p_test, meta_test)` via `evaluate_scope_with_patterns`,
                  and records both `val_threshold` and full `val_threshold_selection`.
    Concepts: Out-of-sample frozen-threshold evaluation under strict false-positive budgeting.
    Places used: `_eval_mlp_val_then_test()`, `_eval_classical_scope()`, `_eval_masked_arrays()`.
    Output: Before: val/test predictions & metadata. After: `evaluate_scope_with_patterns` dict.
    """
    thr_info = select_threshold_for_max_fpr(y_val, p_val, max_fpr=float(max_fpr))
    thr = float(thr_info["threshold"])
    res = evaluate_scope_with_patterns(
        y_true=y_test,
        y_prob=p_test,
        meta_df=meta_test,
        threshold=thr,
        target_pattern=EMERGING_PATTERN,
        known_patterns=KNOWN_PATTERNS,
    )
    res["val_threshold"] = thr
    res["val_threshold_selection"] = {k: float(v) for k, v in thr_info.items()}
    return res


@torch.no_grad()
def _score_mlp_tensor(model: FedShieldMLP, x_tensor: torch.Tensor) -> np.ndarray:
    """
    Score a pre-scaled float32 feature tensor with `FedShieldMLP` in eval mode.

    Use: Shared deterministic probability scoring kernel avoiding duplicated inference blocks.
    How it works: Calls `model.eval()`, passes `x_tensor` under `torch.no_grad()`, applies sigmoid.
    Concepts: Inference-mode logit-to-probability conversion.
    Places used: `_eval_mlp_val_then_test()`, `_run_feature_ablations()`.
    Output: Before: model & `(N, 33)` tensor. After: 1-D `float64` probability array `(N,)`.
    """
    model.eval()
    return torch.sigmoid(model(x_tensor)).squeeze(-1).cpu().numpy().astype(np.float64)


def _eval_mlp_val_then_test(
    model: FedShieldMLP,
    val_tuple: tuple[torch.Tensor, np.ndarray, pd.DataFrame],
    test_tuple: tuple[torch.Tensor, np.ndarray, pd.DataFrame],
    max_fpr: float = 0.02,
    mask_indices: Optional[Sequence[int]] = None,
) -> tuple[dict[str, Any], np.ndarray, np.ndarray]:
    """
    Score pre-scaled `Val_May` and `Test_Jun` tensors with optional zero-masking and frozen threshold.

    Use: Evaluates any `FedShieldMLP` scope (bank, pooled, or masked ablation) uniformly.
    How it works: Optionally clones and zeroes `mask_indices` on both val/test tensors, computes
                  `p_val` and `p_test`, and delegates frozen-threshold scoring to `_calibrate_and_eval_arrays`.
    Concepts: Leakage-free threshold freezing and tensor feature ablation masking.
    Places used: `_eval_mlp_banks_and_pooled()`, `_run_local_neural_arms()`, `_run_feature_ablations()`.
    Output: Before: model & val/test tuples. After: `(metrics_dict, p_val, p_test)`.
    """
    xv, yv, _ = val_tuple
    xt, yt, mt = test_tuple
    if mask_indices:
        idx = list(mask_indices)
        xv = xv.clone()
        xt = xt.clone()
        xv[:, idx] = 0.0
        xt[:, idx] = 0.0
    p_val = _score_mlp_tensor(model, xv)
    p_test = _score_mlp_tensor(model, xt)
    metrics = _calibrate_and_eval_arrays(yv, p_val, yt, p_test, mt, max_fpr=max_fpr)
    return metrics, p_val, p_test


def _eval_mlp_banks_and_pooled(
    model: FedShieldMLP,
    val_by_bank: dict[str, tuple[torch.Tensor, np.ndarray, pd.DataFrame]],
    test_by_bank: dict[str, tuple[torch.Tensor, np.ndarray, pd.DataFrame]],
    val_pooled: tuple[torch.Tensor, np.ndarray, pd.DataFrame],
    test_pooled: tuple[torch.Tensor, np.ndarray, pd.DataFrame],
    max_fpr: float = 0.02,
) -> dict[str, Any]:
    """
    Evaluate one `FedShieldMLP` across all 5 bank silos and pooled `Test_Jun` with `Val_May` thresholds.

    Use: Shared evaluator for FL rounds (`R1..R8`) and centralized neural reference arms.
    How it works: Calls `_eval_mlp_val_then_test` for every bank in `ALL_BANKS` and on the pooled
                  splits, collecting per-bank metrics, pooled metrics, and transient raw probabilities.
    Concepts: Consistent bank-calibrated and pooled evaluation across federated/centralized models.
    Places used: `_run_fl_strategy()`, `_run_centralized_neural_ref()`.
    Output: Before: model & pre-scaled val/test caches. After: dict with `by_bank`, `pooled`, `probs`.
    """
    by_bank: dict[str, dict[str, Any]] = {}
    p_val_bank: dict[str, np.ndarray] = {}
    p_test_bank: dict[str, np.ndarray] = {}
    for bank in ALL_BANKS:
        res_b, pv_b, pt_b = _eval_mlp_val_then_test(model, val_by_bank[bank], test_by_bank[bank], max_fpr=max_fpr)
        by_bank[bank] = res_b
        p_val_bank[bank] = pv_b
        p_test_bank[bank] = pt_b

    pooled_res, pv_pool, pt_pool = _eval_mlp_val_then_test(model, val_pooled, test_pooled, max_fpr=max_fpr)
    return {
        "by_bank": by_bank,
        "pooled": pooled_res,
        "p_val_pooled": pv_pool,
        "p_test_pooled": pt_pool,
        "p_val_by_bank": p_val_bank,
        "p_test_by_bank": p_test_bank,
    }


def _build_pr_curve_entry(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    privacy_tag: str,
    max_points: int = 400,
) -> dict[str, Any]:
    """
    Compute compact Precision-Recall curve points and exact Average Precision on `Test_Jun`.

    Use: Populates `test_results["pr_curves"]` cleanly for `stage5_pr_curves.svg`.
    How it works: Runs `sklearn.metrics.precision_recall_curve`, computes exact `average_precision_score`,
                  thins polyline vertices cleanly via `_downsample_pr_points`, and rounds to 6 decimals.
    Concepts: Exact AUPRC preservation with lightweight JSON polyline serialization.
    Places used: `run_stage5_evaluation()`.
    Output: Before: `(y_true, y_prob, privacy_tag)`. After: `{precision, recall, ap, privacy_tag}`.
    """
    prec, rec, _ = precision_recall_curve(y_true, y_prob)
    ap = float(average_precision_score(y_true, y_prob))
    pts = _downsample_pr_points(rec.tolist(), prec.tolist(), max_points=max_points)
    return {
        "recall": [round(float(r), 6) for r, _ in pts],
        "precision": [round(float(p), 6) for _, p in pts],
        "ap": round(ap, 6),
        "privacy_tag": privacy_tag,
    }


def _build_frozen_baseline_estimator(
    family: str,
    cfg_entry: dict[str, Any],
    y_train: np.ndarray,
    seed: int,
) -> tuple[Any, dict[str, Any]]:
    """
    Instantiate a classical baseline estimator using frozen `Val_May` hyperparameters.

    Use: Guarantees `Test_Jun` evaluation runs exact hyperparameters locked in `stage5_final_config.json`.
    How it works: Dispatches on `family` (`logistic_regression`, `random_forest`, `xgboost`),
                  computing `scale_pos_weight = n_neg / n_pos` strictly from `y_train` for XGBoost.
    Concepts: Frozen validation-selected classical model configuration.
    Places used: `_eval_classical_scope()`.
    Output: Before: family name, frozen config, `y_train`, `seed`. After: `(estimator, params_dict)`.
    """
    if family == "logistic_regression":
        params = {
            "C": float(cfg_entry["C"]),
            "class_weight": str(cfg_entry["class_weight"]),
            "max_iter": int(cfg_entry["max_iter"]),
            "random_state": int(seed),
        }
        return LogisticRegression(**params), params
    if family == "random_forest":
        params = {
            "n_estimators": int(cfg_entry["n_estimators"]),
            "max_depth": int(cfg_entry["max_depth"]),
            "class_weight": str(cfg_entry["class_weight"]),
            "n_jobs": int(cfg_entry["n_jobs"]),
            "random_state": int(seed),
        }
        return RandomForestClassifier(**params), params
    if family == "xgboost":
        spw = compute_scale_pos_weight(y_train)
        params = {
            "n_estimators": int(cfg_entry["n_estimators"]),
            "max_depth": int(cfg_entry["max_depth"]),
            "learning_rate": float(cfg_entry["learning_rate"]),
            "scale_pos_weight": float(spw),
            "eval_metric": str(cfg_entry.get("eval_metric", "aucpr")),
            "random_state": int(seed),
        }
        return XGBClassifier(**params), params
    raise ValueError(f"Unknown classical baseline family '{family}'.")


def _eval_classical_scope(
    family: str,
    cfg_entry: dict[str, Any],
    train_tuple: tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame],
    val_tuple: tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame],
    test_tuple: tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame],
    seed: int,
    max_fpr: float,
    val_by_bank: Optional[dict[str, tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]]] = None,
    test_by_bank: Optional[dict[str, tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]]] = None,
) -> dict[str, Any]:
    """
    Fit one classical baseline on `train`, freeze `Val_May` threshold, and score `Test_Jun`.

    Use: Shared executor for both Centralized (`NON-PRIVATE POOLED REFERENCE`) and Bank-Local silos.
    How it works: Fits `CausalPreprocessor` strictly on `train`, trains the frozen estimator,
                  calibrates threshold on `Val_May`, evaluates `Test_Jun` (plus optional per-bank
                  slices for centralized references), and records `Val_May` AP sanity check.
    Concepts: Uniform tabular baseline benchmarking with strict `Val_May` calibration.
    Places used: `_run_classical_baselines()`.
    Output: Before: model config and data tuples. After: test metrics, optional `by_bank`, and probs.
    """
    x_tr_df, y_tr_df, _ = train_tuple
    x_va_df, y_va_df, _ = val_tuple
    x_te_df, y_te_df, m_te_df = test_tuple

    prep = CausalPreprocessor()
    x_tr = prep.fit_transform(x_tr_df, dtype=np.float32)
    x_va = prep.transform(x_va_df, dtype=np.float32)
    x_te = prep.transform(x_te_df, dtype=np.float32)

    y_tr = y_tr_df["label"].to_numpy(dtype=np.int64)
    y_va = y_va_df["label"].to_numpy(dtype=np.int64)
    y_te = y_te_df["label"].to_numpy(dtype=np.int64)

    est, params = _build_frozen_baseline_estimator(family, cfg_entry, y_tr, seed=seed)
    t0 = time.perf_counter()
    est.fit(x_tr, y_tr)
    fit_sec = round(float(time.perf_counter() - t0), 4)

    p_val = score_baseline_model(est, x_va)
    p_test = score_baseline_model(est, x_te)
    test_metrics = _calibrate_and_eval_arrays(y_va, p_val, y_te, p_test, m_te_df, max_fpr=max_fpr)
    val_ap_check = float(average_precision_score(y_va, p_val))

    by_bank_eval: dict[str, dict[str, Any]] = {}
    p_val_banks: dict[str, np.ndarray] = {}
    p_test_banks: dict[str, np.ndarray] = {}
    if val_by_bank is not None and test_by_bank is not None:
        for bank in ALL_BANKS:
            x_vb, y_vb_df, _ = val_by_bank[bank]
            x_tb, y_tb_df, m_tb_df = test_by_bank[bank]
            pv_b = score_baseline_model(est, prep.transform(x_vb, dtype=np.float32))
            pt_b = score_baseline_model(est, prep.transform(x_tb, dtype=np.float32))
            by_bank_eval[bank] = _calibrate_and_eval_arrays(
                y_vb_df["label"].to_numpy(dtype=np.int64),
                pv_b,
                y_tb_df["label"].to_numpy(dtype=np.int64),
                pt_b,
                m_tb_df,
                max_fpr=max_fpr,
            )
            p_val_banks[bank] = pv_b
            p_test_banks[bank] = pt_b

    return {
        "family": family,
        "display_name": MODEL_DISPLAY_NAMES[family],
        "trial_name": str(cfg_entry["trial_name"]),
        "hyperparameters": params,
        "fit_time_sec": fit_sec,
        "n_train": int(len(y_tr)),
        "n_train_pos": int((y_tr == 1).sum()),
        "val_ap_check": round(val_ap_check, 6),
        "test_metrics": test_metrics,
        "by_bank": by_bank_eval,
        "_p_val": p_val,
        "_p_test": p_test,
        "_p_val_banks": p_val_banks,
        "_p_test_banks": p_test_banks,
    }


def _run_classical_baselines(
    v2_dir: str,
    cfg: dict[str, Any],
    caches: dict[str, Any],
    seed: int,
    max_fpr: float,
) -> dict[str, Any]:
    """
    Evaluate all frozen classical baselines (Centralized reference & 5 Bank-Local silos) on `Test_Jun`.

    Use: Produces Stage 5 classical comparison benchmarks (`LR`, `RF`, `XGBoost`) under strict
         `Val_May` frozen thresholds (`seed=42`).
    How it works: Runs centralized pooled fit/eval (plus per-bank breakdown) and 5 private bank-local
                  fits for each family in `BASELINE_MODELS`, summarizing cross-bank recipient metrics.
    Concepts: Non-private centralized upper reference vs isolated bank-local tabular silos.
    Places used: `run_stage5_evaluation()`.
    Output: Before: `v2_dir`, frozen config, data caches. After: centralized & local baseline dict.
    """
    cent_train = load_centralized_split(v2_dir, "train", include_test=False)
    bank_trains = {b: load_bank_split(v2_dir, b, "train", include_test=False) for b in ALL_BANKS}

    cent_out: dict[str, Any] = {}
    local_out: dict[str, dict[str, Any]] = {b: {} for b in ALL_BANKS}
    local_summary: dict[str, Any] = {}
    artifacts_for_downstream: dict[str, Any] = {}

    for family in BASELINE_MODELS:
        f_cfg = cfg["baselines"][family]
        c_res = _eval_classical_scope(
            family=family,
            cfg_entry=f_cfg,
            train_tuple=cent_train,
            val_tuple=caches["cent_val_pooled"],
            test_tuple=caches["cent_test_pooled"],
            seed=seed,
            max_fpr=max_fpr,
            val_by_bank=caches["cent_val_by_bank"],
            test_by_bank=caches["cent_test_by_bank"],
        )
        artifacts_for_downstream[family] = {
            "p_val": c_res.pop("_p_val"),
            "p_test": c_res.pop("_p_test"),
            "p_val_banks": c_res.pop("_p_val_banks"),
            "p_test_banks": c_res.pop("_p_test_banks"),
        }
        c_res["privacy_scope"] = "NON-PRIVATE POOLED REFERENCE"
        cent_out[family] = c_res

        for bank in ALL_BANKS:
            b_res = _eval_classical_scope(
                family=family,
                cfg_entry=f_cfg,
                train_tuple=bank_trains[bank],
                val_tuple=caches["bank_val_cache"][bank],
                test_tuple=caches["bank_test_cache"][bank],
                seed=seed,
                max_fpr=max_fpr,
            )
            b_res.pop("_p_val")
            b_res.pop("_p_test")
            b_res.pop("_p_val_banks")
            b_res.pop("_p_test_banks")
            b_res["privacy_scope"] = "BANK-LOCAL SILO (PRIVATE)"
            local_out[bank][family] = b_res

        rec_aps = [local_out[b][family]["test_metrics"]["overall"]["average_precision"] for b in RECIPIENT_BANKS]
        rec_emg = [local_out[b][family]["test_metrics"]["emerging"]["recall_at_op"] for b in RECIPIENT_BANKS]
        rec_kn = [local_out[b][family]["test_metrics"]["known"]["known_macro_recall"] for b in RECIPIENT_BANKS]
        rec_fpr = [local_out[b][family]["test_metrics"]["overall"]["fpr"] for b in RECIPIENT_BANKS]
        all_aps = [local_out[b][family]["test_metrics"]["overall"]["average_precision"] for b in ALL_BANKS]
        worst_rec_bank = min(RECIPIENT_BANKS, key=lambda b: local_out[b][family]["test_metrics"]["emerging"]["recall_at_op"])
        local_summary[family] = {
            "privacy_scope": "BANK-LOCAL SILO (PRIVATE)",
            "source_emerging_recall": round(float(local_out[SOURCE_BANK][family]["test_metrics"]["emerging"]["recall_at_op"]), 6),
            "mean_all_banks_ap": round(float(np.mean(all_aps)), 6),
            "mean_recipient_ap": round(float(np.mean(rec_aps)), 6),
            "mean_recipient_emerging_recall": round(float(np.mean(rec_emg)), 6),
            "worst_recipient_emerging_recall": round(float(min(rec_emg)), 6),
            "worst_recipient_bank": worst_rec_bank,
            "mean_recipient_known_macro_recall": round(float(np.mean(rec_kn)), 6),
            "mean_recipient_fpr": round(float(np.mean(rec_fpr)), 6),
        }

    return {
        "seed": int(seed),
        "centralized": cent_out,
        "local_banks": local_out,
        "local_bank_summary": local_summary,
        "_artifacts": artifacts_for_downstream,
    }


def _run_local_neural_arms(
    v2_dir: str,
    manifest_dict: dict[str, Any],
    init_ckpt: str,
    caches: dict[str, Any],
    seed: int,
    mlp_cfg: dict[str, Any],
    max_fpr: float,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """
    Train bank-local silo MLPs (`recipient_local_only_before` and `source_local_only_after`) for one seed.

    Use: Measures strictly private non-collaborative `Test_Jun` detection before (`Axis R4` + 4
         recipient `R8` 0-ATO silos) and after local source confirmation (`Axis R8`).
    How it works: Fits private `CausalPreprocessor` per bank, builds `BankTransactionDataset` directly,
                  trains `FedShieldMLP` via `train_dataset_epochs_prox` using frozen `mlp_reference`
                  hyperparameters, calibrates each bank's threshold on `Val_May`, and evaluates `Test_Jun`.
    Concepts: Non-collaborative silo isolation & pooled concatenation across disjoint bank silos.
    Places used: `_run_single_seed_neural_suite()`.
    Output: Before: manifest, config, caches, seed. After: `(local_before, source_after, pooled_probs)`.
    """
    epochs = int(mlp_cfg["epochs"])
    lr = float(mlp_cfg["lr"])
    max_pw = float(mlp_cfg["max_pos_weight"])
    batch_size = int(mlp_cfg["batch_size"])
    weight_decay = float(mlp_cfg["weight_decay"])

    local_before_by_bank: dict[str, dict[str, Any]] = {}
    pv_parts: list[np.ndarray] = []
    pt_parts: list[np.ndarray] = []
    yv_parts: list[np.ndarray] = []
    yt_parts: list[np.ndarray] = []
    mt_parts: list[pd.DataFrame] = []
    p_val_by_bank: dict[str, np.ndarray] = {}
    p_test_by_bank: dict[str, np.ndarray] = {}

    for c_idx, bank in enumerate(ALL_BANKS):
        rid = "R4" if bank == SOURCE_BANK else "R8"
        x_df, y_df, _ = load_round_bank_split(manifest_dict, v2_dir, bank, rid)
        local_prep = CausalPreprocessor().fit(x_df)
        run_seed = int(seed) * 100 + c_idx
        ds = BankTransactionDataset(
            local_prep.transform(x_df, dtype=np.float32),
            y_df["label"].to_numpy(dtype=np.float32),
        )
        pos_w = compute_pos_weight(y_df, max_weight=max_pw)
        model = FedShieldMLP.load_checkpoint(init_ckpt, map_location="cpu")
        train_dataset_epochs_prox(
            model=model, dataset=ds, pos_weight=pos_w, epochs=epochs,
            lr=lr, weight_decay=weight_decay, batch_size=batch_size, seed=run_seed, fedprox_mu=0.0,
        )
        val_t = prepare_scaled_scopes(local_prep, {bank: caches["bank_val_cache"][bank]})[bank]
        test_t = prepare_scaled_scopes(local_prep, {bank: caches["bank_test_cache"][bank]})[bank]
        res_b, pv_b, pt_b = _eval_mlp_val_then_test(model, val_t, test_t, max_fpr=max_fpr)
        local_before_by_bank[bank] = res_b
        p_val_by_bank[bank] = pv_b
        p_test_by_bank[bank] = pt_b
        pv_parts.append(pv_b)
        pt_parts.append(pt_b)
        yv_parts.append(val_t[1])
        yt_parts.append(test_t[1])
        mt_parts.append(test_t[2])

    pooled_before = _calibrate_and_eval_arrays(
        np.concatenate(yv_parts), np.concatenate(pv_parts),
        np.concatenate(yt_parts), np.concatenate(pt_parts),
        pd.concat(mt_parts, ignore_index=True), max_fpr=max_fpr,
    )

    # Source bank (Axis) local-only after R8 confirmed ATO release
    ax_x8, ax_y8, _ = load_round_bank_split(manifest_dict, v2_dir, SOURCE_BANK, "R8")
    ax_prep8 = CausalPreprocessor().fit(ax_x8)
    ax_seed = int(seed) * 100 + 99
    ax_ds8 = BankTransactionDataset(
        ax_prep8.transform(ax_x8, dtype=np.float32),
        ax_y8["label"].to_numpy(dtype=np.float32),
    )
    ax_pos_w8 = compute_pos_weight(ax_y8, max_weight=max_pw)
    ax_model8 = FedShieldMLP.load_checkpoint(init_ckpt, map_location="cpu")
    train_dataset_epochs_prox(
        model=ax_model8, dataset=ax_ds8, pos_weight=ax_pos_w8, epochs=epochs,
        lr=lr, weight_decay=weight_decay, batch_size=batch_size, seed=ax_seed, fedprox_mu=0.0,
    )
    ax_val_t = prepare_scaled_scopes(ax_prep8, {SOURCE_BANK: caches["bank_val_cache"][SOURCE_BANK]})[SOURCE_BANK]
    ax_test_t = prepare_scaled_scopes(ax_prep8, {SOURCE_BANK: caches["bank_test_cache"][SOURCE_BANK]})[SOURCE_BANK]
    ax_eval8, _, _ = _eval_mlp_val_then_test(ax_model8, ax_val_t, ax_test_t, max_fpr=max_fpr)

    local_before_arm = {
        "arm_name": "local_only_before",
        "legacy_arm_name": "recipient_local_only_before",
        "privacy_scope": "BANK-LOCAL SILO (NO COLLABORATION)",
        "source_round_id": "R4",
        "recipient_round_id": "R8",
        "epochs": epochs,
        "by_bank": local_before_by_bank,
        "pooled_test": pooled_before,
    }
    source_after_arm = {
        "arm_name": "source_local_only_after",
        "privacy_scope": "BANK-LOCAL SILO (SOURCE POST-RELEASE)",
        "bank_id": SOURCE_BANK,
        "round_id": "R8",
        "epochs": epochs,
        "n_train": int(len(ax_x8)),
        "n_train_confirmed_ato": int(manifest_dict["rounds"]["R8"]["banks"][SOURCE_BANK]["emerging_ato_rows"]),
        "metrics": ax_eval8,
    }
    artifacts = {
        "y_test_pooled": np.concatenate(yt_parts),
        "p_test_pooled": np.concatenate(pt_parts),
        "p_val_by_bank": p_val_by_bank,
        "p_test_by_bank": p_test_by_bank,
    }
    return local_before_arm, source_after_arm, artifacts


def _run_fl_strategy(
    arm_name: str,
    privacy_scope: str,
    fl_cfg: dict[str, Any],
    v2_dir: str,
    manifest_dict: dict[str, Any],
    init_ckpt: str,
    caches: dict[str, Any],
    seed: int,
    max_fpr: float,
    fed_prep: Optional[CausalPreprocessor] = None,
    round_datasets: Optional[dict[tuple[str, str], BankTransactionDataset]] = None,
    prescaled_val_banks: Optional[dict[str, tuple[torch.Tensor, np.ndarray, pd.DataFrame]]] = None,
    prescaled_test_banks: Optional[dict[str, tuple[torch.Tensor, np.ndarray, pd.DataFrame]]] = None,
    prescaled_val_pooled: Optional[tuple[torch.Tensor, np.ndarray, pd.DataFrame]] = None,
    prescaled_test_pooled: Optional[tuple[torch.Tensor, np.ndarray, pd.DataFrame]] = None,
) -> dict[str, Any]:
    """
    Run one 8-round FL protocol (`fedavg_baseline` or `fedavg_tuned`) and evaluate `R1..R8` on `Test_Jun`.

    Use: Shared federated simulation kernel avoiding duplication between Stage 4 baseline FedAvg
         and Stage 5 winning FL configuration across seeds `[42, 43, 44]`.
    How it works: Uses federated `R1` scaler (`fit_federated_r1_preprocessor`, zero raw pooling),
                  loads `round_datasets` via `load_round_datasets`, delegates `R1..R8` training/aggregation
                  to `run_fedprox_fl_rounds`, calibrates `Val_May` thresholds per bank and pooled at every
                  round, evaluates `Test_Jun`, and records `R8 vs R4`, `R8 vs R3`, and adaptation delay.
    Concepts: Delayed-label federated learning, scalar-linear aggregation, frozen-threshold eval.
    Places used: `_run_single_seed_neural_suite()`.
    Output: Before: FL strategy config, manifest, seed, caches. After: round trace, R4/R8, artifacts.
    """
    weighting_mode = str(fl_cfg["weighting_mode"])
    source_boost = float(fl_cfg["source_boost_factor"])
    fedprox_mu = float(fl_cfg["fedprox_mu"])
    lr = float(fl_cfg["lr"])
    local_epochs = int(fl_cfg["local_epochs"])
    max_pos_weight = float(fl_cfg["max_pos_weight"])
    batch_size = int(fl_cfg["batch_size"])
    weight_decay = float(fl_cfg["weight_decay"])

    if fed_prep is None:
        fed_prep = fit_federated_r1_preprocessor(v2_dir, manifest_dict)
    if round_datasets is None:
        round_datasets = load_round_datasets(manifest_dict, v2_dir, fed_prep)
    if prescaled_val_banks is None:
        prescaled_val_banks = prepare_scaled_scopes(fed_prep, caches["bank_val_cache"])
    if prescaled_test_banks is None:
        prescaled_test_banks = prepare_scaled_scopes(fed_prep, caches["bank_test_cache"])
    if prescaled_val_pooled is None:
        prescaled_val_pooled = prepare_scaled_scopes(fed_prep, {"p": caches["bank_val_pooled"]})["p"]
    if prescaled_test_pooled is None:
        prescaled_test_pooled = prepare_scaled_scopes(fed_prep, {"p": caches["bank_test_pooled"]})["p"]

    round_trace: list[dict[str, Any]] = []
    state: dict[str, Any] = {"r4_eval": None, "r8_eval": None}

    def _on_round(
        rid: str,
        round_meta: dict[str, Any],
        global_model: FedShieldMLP,
        client_meta: dict[str, dict[str, Any]],
    ) -> None:
        """
        Evaluate aggregated round weights on `Val_May` -> `Test_Jun` and capture `R4`/`R8` snapshots.

        Use: Callback passed to `run_fedprox_fl_rounds` to score each FL round uniformly.
        How it works: Evaluates `global_model` across all 5 banks and pooled splits under `Val_May`
                      frozen thresholds, appends `_summarize_round_entry` to `round_trace`, and saves
                      `R4`/`R8` probability maps for downstream error and ablation analyses.
        Concepts: Per-round frozen-threshold held-out evaluation and artifact capture.
        Places used: `_run_fl_strategy()`.
        Output: Before: round ID, metadata, model, client stats. After: `round_trace` and `state` updated.
        """
        r_eval = _eval_mlp_banks_and_pooled(
            global_model, prescaled_val_banks, prescaled_test_banks,
            prescaled_val_pooled, prescaled_test_pooled, max_fpr=max_fpr,
        )
        entry = _summarize_round_entry(rid, round_meta, r_eval["by_bank"], client_meta)
        entry["pooled_test"] = r_eval["pooled"]
        round_trace.append(entry)
        if rid == "R4":
            state["r4_eval"] = r_eval
        elif rid == "R8":
            state["r8_eval"] = r_eval

    final_model = run_fedprox_fl_rounds(
        manifest_dict=manifest_dict,
        round_datasets=round_datasets,
        init_ckpt=init_ckpt,
        fl_cfg=fl_cfg,
        seed=seed,
        batch_size=batch_size,
        weight_decay=weight_decay,
        round_callback=_on_round,
    )
    r8_eval = state["r8_eval"]
    r8_artifacts: dict[str, Any] = {
        "model": final_model,
        "fed_prep": fed_prep,
        "p_val_pooled": r8_eval["p_val_pooled"],
        "p_test_pooled": r8_eval["p_test_pooled"],
        "p_val_by_bank": r8_eval["p_val_by_bank"],
        "p_test_by_bank": r8_eval["p_test_by_bank"],
        "prescaled_val_banks": prescaled_val_banks,
        "prescaled_test_banks": prescaled_test_banks,
        "prescaled_val_pooled": prescaled_val_pooled,
        "prescaled_test_pooled": prescaled_test_pooled,
    }
    r4_eval = state["r4_eval"]

    trace_by_id = {item["round_id"]: item for item in round_trace}
    transfer_vs_r3 = compute_cross_bank_transfer_summary(
        before_by_bank=trace_by_id["R3"]["by_bank"],
        after_by_bank=trace_by_id["R8"]["by_bank"],
        source_bank=SOURCE_BANK, recipient_banks=RECIPIENT_BANKS,
    )
    transfer_vs_r4 = compute_cross_bank_transfer_summary(
        before_by_bank=trace_by_id["R4"]["by_bank"],
        after_by_bank=trace_by_id["R8"]["by_bank"],
        source_bank=SOURCE_BANK, recipient_banks=RECIPIENT_BANKS,
    )
    adaptation_delay = compute_adaptation_delay(
        round_trace=round_trace, occurrence_round="R4", release_round="R5",
        threshold_gain=0.05, recipient_banks=RECIPIENT_BANKS,
    )

    return {
        "arm_name": arm_name,
        "privacy_scope": privacy_scope,
        "preprocessor_basis": "federated_R1_T0_known_only_no_raw_pooling",
        "hyperparameters": {
            "weighting_mode": weighting_mode,
            "source_boost_factor": source_boost,
            "fedprox_mu": fedprox_mu,
            "lr": lr,
            "local_epochs": local_epochs,
            "max_pos_weight": max_pos_weight,
            "batch_size": batch_size,
            "weight_decay": weight_decay,
        },
        "round_trace": round_trace,
        "r4_summary": {
            "round_id": "R4",
            "by_bank": trace_by_id["R4"]["by_bank"],
            "pooled_test": trace_by_id["R4"]["pooled_test"],
        },
        "r8_summary": {
            "round_id": "R8",
            "by_bank": trace_by_id["R8"]["by_bank"],
            "pooled_test": trace_by_id["R8"]["pooled_test"],
        },
        "transfer_summary_r8_vs_r3": transfer_vs_r3,
        "transfer_summary_r8_vs_r4": transfer_vs_r4,
        "adaptation_delay": adaptation_delay,
        "_r4_eval": r4_eval,
        "_r8_artifacts": r8_artifacts,
    }


def _run_centralized_neural_ref(
    arm_name: str,
    privacy_scope: str,
    x_train_df: pd.DataFrame,
    y_train_df: pd.DataFrame,
    val_by_bank_raw: dict[str, tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]],
    test_by_bank_raw: dict[str, tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]],
    val_pooled_raw: tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame],
    test_pooled_raw: tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame],
    init_ckpt: str,
    seed: int,
    mlp_cfg: dict[str, Any],
    max_fpr: float,
    n_train_emerging_ato: int,
) -> dict[str, Any]:
    """
    Train one centralized non-private `FedShieldMLP` reference and score `Test_Jun` via `Val_May` thresholds.

    Use: Shared runner for `centralized_source_confirmed_ref` (`R8`) and `centralized_pooled_ref` (full `train`).
    How it works: Fits centralized `CausalPreprocessor`, trains `FedShieldMLP` from `init_ckpt` using
                  frozen `mlp_reference` hyperparameters, calibrates thresholds on `Val_May`, and scores
                  both per-bank and pooled `Test_Jun`.
    Concepts: Non-private upper-bound neural reference under frozen Stage 5 hyperparameters.
    Places used: `_run_single_seed_neural_suite()`.
    Output: Before: pooled train DataFrames & val/test splits. After: flagged reference arm dict.
    """
    epochs = int(mlp_cfg["epochs"])
    lr = float(mlp_cfg["lr"])
    max_pw = float(mlp_cfg["max_pos_weight"])
    batch_size = int(mlp_cfg["batch_size"])
    weight_decay = float(mlp_cfg["weight_decay"])

    prep = CausalPreprocessor().fit(x_train_df)
    x_scaled = prep.transform(x_train_df, dtype=np.float32)
    y_arr = y_train_df["label"].to_numpy(dtype=np.float32)
    ds = BankTransactionDataset(x_scaled, y_arr)
    pos_w = compute_pos_weight(y_arr, max_weight=max_pw)

    model = FedShieldMLP.load_checkpoint(init_ckpt, map_location="cpu")
    train_dataset_epochs_prox(
        model=model, dataset=ds, pos_weight=pos_w, epochs=epochs,
        lr=lr, weight_decay=weight_decay, batch_size=batch_size, seed=seed, fedprox_mu=0.0,
    )

    val_b_t = prepare_scaled_scopes(prep, val_by_bank_raw)
    test_b_t = prepare_scaled_scopes(prep, test_by_bank_raw)
    val_p_t = prepare_scaled_scopes(prep, {"p": val_pooled_raw})["p"]
    test_p_t = prepare_scaled_scopes(prep, {"p": test_pooled_raw})["p"]

    eval_res = _eval_mlp_banks_and_pooled(model, val_b_t, test_b_t, val_p_t, test_p_t, max_fpr=max_fpr)
    return {
        "arm_name": arm_name,
        "privacy_scope": privacy_scope,
        "privacy_warning": (
            "NON-PRIVATE POOLED REFERENCE: raw bank transaction records pooled centrally; "
            "diagnostic upper-bound reference only, never privacy-preserving."
        ),
        "n_train": int(len(x_train_df)),
        "n_train_pos": int((y_arr == 1.0).sum()),
        "n_train_emerging_ato": int(n_train_emerging_ato),
        "pos_weight": round(float(pos_w), 4),
        "epochs": epochs,
        "by_bank": eval_res["by_bank"],
        "pooled_test": eval_res["pooled"],
        "_artifacts": {
            "prep": prep,
            "x_train_scaled": x_scaled,
            "y_train_arr": y_arr,
            "val_by_bank_t": val_b_t,
            "test_by_bank_t": test_b_t,
            "val_pooled_t": val_p_t,
            "test_pooled_t": test_p_t,
            "p_val_pooled": eval_res["p_val_pooled"],
            "p_test_pooled": eval_res["p_test_pooled"],
            "p_val_by_bank": eval_res["p_val_by_bank"],
            "p_test_by_bank": eval_res["p_test_by_bank"],
        },
    }


def _extract_arm_scalar_row(
    arm_name: str,
    privacy_scope: str,
    pooled_test: dict[str, Any],
    by_bank: dict[str, dict[str, Any]],
    transfer_gain_vs_r4: Optional[float] = None,
    transfer_gain_vs_r3: Optional[float] = None,
    transfer_gain_vs_local_before: Optional[float] = None,
) -> dict[str, Any]:
    """
    Flatten pooled and cross-bank `Test_Jun` metrics into one uniform comparison row dict.

    Use: Normalizes classical baselines, local-only, FL, and centralized arms into one schema
         consumed by multi-seed aggregation and `stage5_plots.py`.
    How it works: Extracts pooled AP/ROC/P/R/F1/FPR/emerging/known and recipient-bank macro means
                  plus `Axis` source emerging recall and transfer gains.
    Concepts: Uniform tabular metric projection combining pooled and cross-silo views.
    Places used: `_run_single_seed_neural_suite()`, `_build_classical_comparison_rows()`.
    Output: Before: pooled + `by_bank` eval dicts. After: flat scalar comparison row dict.
    """
    ov = pooled_test["overall"]
    em = pooled_test["emerging"]
    kn = pooled_test["known"]

    thr_raw = pooled_test["val_threshold"] if "val_threshold" in pooled_test else pooled_test.get("threshold")
    if thr_raw is None or isinstance(thr_raw, bool) or not math.isfinite(float(thr_raw)):
        raise ValueError(f"Missing or non-finite threshold in pooled_test for arm '{arm_name}'.")

    rec_emg = [by_bank[b]["emerging"]["recall_at_op"] for b in RECIPIENT_BANKS]
    rec_emg_ap = [by_bank[b]["emerging"]["emerging_ap"] for b in RECIPIENT_BANKS]
    rec_kn = [by_bank[b]["known"]["known_macro_recall"] for b in RECIPIENT_BANKS]
    rec_ap = [by_bank[b]["overall"]["average_precision"] for b in RECIPIENT_BANKS]
    rec_fpr = [by_bank[b]["overall"]["fpr"] for b in RECIPIENT_BANKS]
    src_emg = float(by_bank[SOURCE_BANK]["emerging"]["recall_at_op"]) if SOURCE_BANK in by_bank else None

    return {
        "arm_name": arm_name,
        "privacy_scope": privacy_scope,
        "overall_ap": round(float(ov["average_precision"]), 6),
        "roc_auc": round(float(ov["roc_auc"]), 6),
        "precision": round(float(ov["precision"]), 6),
        "recall": round(float(ov["recall"]), 6),
        "f1": round(float(ov["f1"]), 6),
        "test_fpr": round(float(ov["fpr"]), 6),
        "val_threshold_pooled": round(float(thr_raw), 6),
        "pooled_emerging_recall": round(float(em["recall_at_op"]), 6),
        "pooled_emerging_ap": round(float(em["emerging_ap"]), 6),
        "pooled_known_macro_recall": round(float(kn["known_macro_recall"]), 6),
        "source_emerging_recall": round(src_emg, 6) if src_emg is not None else None,
        "mean_recipient_emerging_recall": round(float(np.mean(rec_emg)), 6),
        "worst_recipient_emerging_recall": round(float(min(rec_emg)), 6),
        "mean_recipient_emerging_ap": round(float(np.mean(rec_emg_ap)), 6),
        "mean_recipient_known_macro_recall": round(float(np.mean(rec_kn)), 6),
        "mean_recipient_ap": round(float(np.mean(rec_ap)), 6),
        "mean_recipient_fpr": round(float(np.mean(rec_fpr)), 6),
        "mean_recipient_transfer_gain_vs_r4": round(float(transfer_gain_vs_r4), 6) if transfer_gain_vs_r4 is not None else None,
        "mean_recipient_transfer_gain_vs_r3": round(float(transfer_gain_vs_r3), 6) if transfer_gain_vs_r3 is not None else None,
        "mean_recipient_transfer_gain_vs_local_before": (
            round(float(transfer_gain_vs_local_before), 6) if transfer_gain_vs_local_before is not None else None
        ),
    }


def _run_single_seed_neural_suite(
    v2_dir: str,
    scenario_dir: str,
    init_ckpt: str,
    cfg: dict[str, Any],
    caches: dict[str, Any],
    cent_full_train: tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame],
    seed: int,
    max_fpr: float,
) -> dict[str, Any]:
    """
    Execute all 5 neural/FL Stage 5 comparison arms for one seed (`42`, `43`, or `44`).

    Use: Runs `local_only_before`, `source_local_only_after`, `fedavg_baseline`, `fedavg_tuned`,
         `centralized_source_confirmed_ref`, and `centralized_pooled_ref` on seed `seed`'s manifest.
    How it works: Resolves `round_manifests_seed_{seed}.json`, caches the `R1` federated scaler and
                  40 round datasets once per seed so `fedavg_baseline` and `fedavg_tuned` share them,
                  runs all arms with frozen `Val_May` -> `Test_Jun` evaluation, and tracks transfer gains.
    Concepts: Seed-matched manifest replay with zero redundant parquet loading.
    Places used: `run_stage5_evaluation()`.
    Output: Before: config, caches, seed. After: complete per-seed neural result dict.
    """
    t0 = time.perf_counter()
    manifest_path = _resolve_manifest_path(scenario_dir, seed)
    manifest_dict = _read_json(manifest_path)
    mlp_cfg = cfg["mlp_reference"]

    local_before_arm, source_after_arm, local_artifacts = _run_local_neural_arms(
        v2_dir=v2_dir, manifest_dict=manifest_dict,
        init_ckpt=init_ckpt, caches=caches, seed=seed, mlp_cfg=mlp_cfg, max_fpr=max_fpr,
    )

    # Share R1 federated scaler and round datasets between fedavg_baseline and fedavg_tuned
    fed_prep = fit_federated_r1_preprocessor(v2_dir, manifest_dict)
    round_datasets = load_round_datasets(manifest_dict, v2_dir, fed_prep)
    pre_val_banks = prepare_scaled_scopes(fed_prep, caches["bank_val_cache"])
    pre_test_banks = prepare_scaled_scopes(fed_prep, caches["bank_test_cache"])
    pre_val_pooled = prepare_scaled_scopes(fed_prep, {"p": caches["bank_val_pooled"]})["p"]
    pre_test_pooled = prepare_scaled_scopes(fed_prep, {"p": caches["bank_test_pooled"]})["p"]

    fedavg_base = _run_fl_strategy(
        arm_name="fedavg_baseline",
        privacy_scope="FEDERATED PLAINTEXT (STAGE 4 R8)",
        fl_cfg=cfg["fedavg_baseline"],
        v2_dir=v2_dir, manifest_dict=manifest_dict,
        init_ckpt=init_ckpt, caches=caches, seed=seed, max_fpr=max_fpr,
        fed_prep=fed_prep, round_datasets=round_datasets,
        prescaled_val_banks=pre_val_banks, prescaled_test_banks=pre_test_banks,
        prescaled_val_pooled=pre_val_pooled, prescaled_test_pooled=pre_test_pooled,
    )
    fedavg_tuned = _run_fl_strategy(
        arm_name="fedavg_tuned",
        privacy_scope="FEDERATED PLAINTEXT (STAGE 5 WINNER R8)",
        fl_cfg=cfg["fedavg_tuned"],
        v2_dir=v2_dir, manifest_dict=manifest_dict,
        init_ckpt=init_ckpt, caches=caches, seed=seed, max_fpr=max_fpr,
        fed_prep=fed_prep, round_datasets=round_datasets,
        prescaled_val_banks=pre_val_banks, prescaled_test_banks=pre_test_banks,
        prescaled_val_pooled=pre_val_pooled, prescaled_test_pooled=pre_test_pooled,
    )

    # Centralized source-confirmed R8 reference (NON-PRIVATE POOLED REFERENCE)
    r8_x_parts, r8_y_parts = [], []
    r8_ato_total = 0
    for bank in ALL_BANKS:
        bx, by, bm = load_round_bank_split(manifest_dict, v2_dir, bank, "R8")
        r8_x_parts.append(bx)
        r8_y_parts.append(by)
        r8_ato_total += int((bm["fraud_type"] == EMERGING_PATTERN).sum())
    cent_r8 = _run_centralized_neural_ref(
        arm_name="centralized_source_confirmed_ref",
        privacy_scope="NON-PRIVATE POOLED REFERENCE (R8 CONFIRMED)",
        x_train_df=pd.concat(r8_x_parts, ignore_index=True),
        y_train_df=pd.concat(r8_y_parts, ignore_index=True),
        val_by_bank_raw=caches["bank_val_cache"],
        test_by_bank_raw=caches["bank_test_cache"],
        val_pooled_raw=caches["bank_val_pooled"],
        test_pooled_raw=caches["bank_test_pooled"],
        init_ckpt=init_ckpt, seed=int(seed) * 100 + 501, mlp_cfg=mlp_cfg,
        max_fpr=max_fpr, n_train_emerging_ato=r8_ato_total,
    )

    # Centralized full-train reference (NON-PRIVATE POOLED REFERENCE)
    xc_tr, yc_tr, mc_tr = cent_full_train
    cent_full = _run_centralized_neural_ref(
        arm_name="centralized_pooled_ref",
        privacy_scope="NON-PRIVATE POOLED REFERENCE (FULL TRAIN)",
        x_train_df=xc_tr, y_train_df=yc_tr,
        val_by_bank_raw=caches["cent_val_by_bank"],
        test_by_bank_raw=caches["cent_test_by_bank"],
        val_pooled_raw=caches["cent_val_pooled"],
        test_pooled_raw=caches["cent_test_pooled"],
        init_ckpt=init_ckpt, seed=int(seed) * 100 + 502, mlp_cfg=mlp_cfg,
        max_fpr=max_fpr, n_train_emerging_ato=int((mc_tr["fraud_type"] == EMERGING_PATTERN).sum()),
    )

    base_vs_local = compute_cross_bank_transfer_summary(
        local_before_arm["by_bank"], fedavg_base["r8_summary"]["by_bank"],
        source_bank=SOURCE_BANK, recipient_banks=RECIPIENT_BANKS,
    )
    tuned_vs_local = compute_cross_bank_transfer_summary(
        local_before_arm["by_bank"], fedavg_tuned["r8_summary"]["by_bank"],
        source_bank=SOURCE_BANK, recipient_banks=RECIPIENT_BANKS,
    )
    cent_r8_vs_local = compute_cross_bank_transfer_summary(
        local_before_arm["by_bank"], cent_r8["by_bank"],
        source_bank=SOURCE_BANK, recipient_banks=RECIPIENT_BANKS,
    )

    fedavg_base["transfer_summary_r8_vs_local_before"] = base_vs_local
    fedavg_tuned["transfer_summary_r8_vs_local_before"] = tuned_vs_local

    neural_rows = {
        "local_only_before": _extract_arm_scalar_row(
            "local_only_before", local_before_arm["privacy_scope"],
            local_before_arm["pooled_test"], local_before_arm["by_bank"],
            transfer_gain_vs_local_before=0.0,
        ),
        "fedavg_baseline": _extract_arm_scalar_row(
            "fedavg_baseline", fedavg_base["privacy_scope"],
            fedavg_base["r8_summary"]["pooled_test"], fedavg_base["r8_summary"]["by_bank"],
            transfer_gain_vs_r4=fedavg_base["transfer_summary_r8_vs_r4"]["mean_recipient_transfer_gain"],
            transfer_gain_vs_r3=fedavg_base["transfer_summary_r8_vs_r3"]["mean_recipient_transfer_gain"],
            transfer_gain_vs_local_before=base_vs_local["mean_recipient_transfer_gain"],
        ),
        "fedavg_tuned": _extract_arm_scalar_row(
            "fedavg_tuned", fedavg_tuned["privacy_scope"],
            fedavg_tuned["r8_summary"]["pooled_test"], fedavg_tuned["r8_summary"]["by_bank"],
            transfer_gain_vs_r4=fedavg_tuned["transfer_summary_r8_vs_r4"]["mean_recipient_transfer_gain"],
            transfer_gain_vs_r3=fedavg_tuned["transfer_summary_r8_vs_r3"]["mean_recipient_transfer_gain"],
            transfer_gain_vs_local_before=tuned_vs_local["mean_recipient_transfer_gain"],
        ),
        "centralized_source_confirmed_ref": _extract_arm_scalar_row(
            "centralized_source_confirmed_ref", cent_r8["privacy_scope"],
            cent_r8["pooled_test"], cent_r8["by_bank"],
            transfer_gain_vs_local_before=cent_r8_vs_local["mean_recipient_transfer_gain"],
        ),
        "centralized_pooled_ref": _extract_arm_scalar_row(
            "centralized_pooled_ref", cent_full["privacy_scope"],
            cent_full["pooled_test"], cent_full["by_bank"],
        ),
    }

    src_b = local_before_arm["by_bank"][SOURCE_BANK]
    src_a = source_after_arm["metrics"]
    source_prog = {
        "axis_local_r4_before": {
            "emerging_recall": round(float(src_b["emerging"]["recall_at_op"]), 6),
            "emerging_ap": round(float(src_b["emerging"]["emerging_ap"]), 6),
            "known_macro_recall": round(float(src_b["known"]["known_macro_recall"]), 6),
            "overall_ap": round(float(src_b["overall"]["average_precision"]), 6),
            "fpr": round(float(src_b["overall"]["fpr"]), 6),
        },
        "axis_local_r8_after": {
            "emerging_recall": round(float(src_a["emerging"]["recall_at_op"]), 6),
            "emerging_ap": round(float(src_a["emerging"]["emerging_ap"]), 6),
            "known_macro_recall": round(float(src_a["known"]["known_macro_recall"]), 6),
            "overall_ap": round(float(src_a["overall"]["average_precision"]), 6),
            "fpr": round(float(src_a["overall"]["fpr"]), 6),
        },
        "local_emerging_recall_gain": round(float(src_a["emerging"]["recall_at_op"] - src_b["emerging"]["recall_at_op"]), 6),
        "local_emerging_ap_gain": round(float(src_a["emerging"]["emerging_ap"] - src_b["emerging"]["emerging_ap"]), 6),
    }

    r8_base_artifacts = fedavg_base.pop("_r8_artifacts")
    r4_base_eval = fedavg_base.pop("_r4_eval")
    r8_tuned_artifacts = fedavg_tuned.pop("_r8_artifacts")
    r4_tuned_eval = fedavg_tuned.pop("_r4_eval")
    cent_r8_artifacts = cent_r8.pop("_artifacts")
    cent_full_artifacts = cent_full.pop("_artifacts")

    return {
        "seed": int(seed),
        "manifest_path": rel_repo_path(manifest_path),
        "runtime_sec": round(float(time.perf_counter() - t0), 3),
        "neural_comparison_rows": neural_rows,
        "source_local_progression": source_prog,
        "arms": {
            "local_only_before": local_before_arm,
            "source_local_only_after": source_after_arm,
            "fedavg_baseline": fedavg_base,
            "fedavg_tuned": fedavg_tuned,
            "centralized_source_confirmed_ref": cent_r8,
            "centralized_pooled_ref": cent_full,
        },
        "_canonical_artifacts": {
            "local_only_before": local_artifacts,
            "fedavg_baseline": r8_base_artifacts,
            "fedavg_baseline_r4": r4_base_eval,
            "fedavg_tuned": r8_tuned_artifacts,
            "fedavg_tuned_r4": r4_tuned_eval,
            "centralized_source_confirmed_ref": cent_r8_artifacts,
            "centralized_pooled_ref": cent_full_artifacts,
        } if int(seed) == 42 else None,
    }


def _aggregate_round_traces_multi_seed(
    per_seed_neural: dict[str, dict[str, Any]],
    seeds: Sequence[int],
) -> dict[str, list[dict[str, Any]]]:
    """
    Aggregate `R1..R8` `Test_Jun` trajectories for `fedavg_baseline` and `fedavg_tuned` across seeds.

    Use: Produces `test_results["round_traces"]` with `{mean, std, min, max}` consumed directly
         by `stage5_plots._plot_round_adaptation()`.
    How it works: Loops over `fedavg_baseline` and `fedavg_tuned`, aligns round entries `R1..R8`
                  across seeds, and aggregates scalar metrics via `_aggregate_mean_std`.
    Concepts: Multi-seed temporal adaptation trajectory summarization.
    Places used: `run_stage5_evaluation()`.
    Output: Before: per-seed neural dicts & seeds. After: `{"fedavg_baseline": [...], "fedavg_tuned": [...]}`.
    """
    seed_keys = [str(int(s)) for s in seeds]
    metric_cols = (
        "source_emerging_recall",
        "source_emerging_ap",
        "mean_recipient_emerging_recall",
        "worst_recipient_emerging_recall",
        "mean_recipient_emerging_ap",
        "mean_recipient_known_macro_recall",
        "mean_recipient_ap",
        "mean_recipient_fpr",
    )
    traces_out: dict[str, list[dict[str, Any]]] = {}
    for arm in ("fedavg_baseline", "fedavg_tuned"):
        first_trace = per_seed_neural[seed_keys[0]]["arms"][arm]["round_trace"]
        agg_list: list[dict[str, Any]] = []
        for r_idx, base_r in enumerate(first_trace):
            entry: dict[str, Any] = {
                "round_id": base_r["round_id"],
                "round_index": base_r["round_index"],
                "stage": base_r["stage"],
                "phase": base_r["phase"],
                "cutoff": base_r["cutoff"],
            }
            for col in metric_cols:
                entry[col] = _aggregate_mean_std(
                    [per_seed_neural[sk]["arms"][arm]["round_trace"][r_idx][col] for sk in seed_keys]
                )
            entry["axis_aggregation_weight"] = _aggregate_mean_std(
                [
                    per_seed_neural[sk]["arms"][arm]["round_trace"][r_idx]["client_stats"][SOURCE_BANK]["aggregation_weight"]
                    for sk in seed_keys
                ]
            )
            entry["pooled_ap"] = _aggregate_mean_std(
                [
                    per_seed_neural[sk]["arms"][arm]["round_trace"][r_idx]["pooled_test"]["overall"]["average_precision"]
                    for sk in seed_keys
                ]
            )
            entry["pooled_emerging_recall"] = _aggregate_mean_std(
                [
                    per_seed_neural[sk]["arms"][arm]["round_trace"][r_idx]["pooled_test"]["emerging"]["recall_at_op"]
                    for sk in seed_keys
                ]
            )
            agg_list.append(entry)
        traces_out[arm] = agg_list
    return traces_out


def _build_bank_pattern_breakdown(
    per_seed_neural: dict[str, dict[str, Any]],
    seeds: Sequence[int],
) -> dict[str, dict[str, Any]]:
    """
    Aggregate 3-seed mean per-bank x 6-pattern recall and Overall AP for `stage5_per_bank_heatmap.svg`.

    Use: Builds `test_results["bank_pattern_breakdown"]` across `fedavg_tuned`, `fedavg_baseline`,
         `local_only_before`, and `centralized_source_confirmed_ref` on all 5 banks.
    How it works: Extracts per-bank `evaluate_scope_with_patterns` across seeds, averages present
                  pattern recalls and `overall.average_precision`, and preserves `None` where `count == 0`
                  (e.g., `Kotak fan_out`/`possible_mule_network` and `SBI fan_out` in `Test_Jun`).
    Concepts: Honest zero-count `N/A` preservation for cross-silo pattern heatmaps.
    Places used: `run_stage5_evaluation()`.
    Output: Before: per-seed neural dicts. After: `{arm: {bank: {per_pattern, overall}}}`.
    """
    seed_keys = [str(int(s)) for s in seeds]
    arm_specs = (
        ("fedavg_tuned", lambda d: d["arms"]["fedavg_tuned"]["r8_summary"]["by_bank"]),
        ("fedavg_baseline", lambda d: d["arms"]["fedavg_baseline"]["r8_summary"]["by_bank"]),
        ("local_only_before", lambda d: d["arms"]["local_only_before"]["by_bank"]),
        ("centralized_source_confirmed_ref", lambda d: d["arms"]["centralized_source_confirmed_ref"]["by_bank"]),
    )
    out: dict[str, dict[str, Any]] = {}
    for arm_key, getter in arm_specs:
        bank_map: dict[str, Any] = {}
        for bank in ALL_BANKS:
            per_pat: dict[str, dict[str, Any]] = {}
            for pat in CANONICAL_PATTERNS:
                counts = []
                recalls = []
                for sk in seed_keys:
                    b_eval = getter(per_seed_neural[sk])[bank]
                    if pat in b_eval["per_pattern"]:
                        entry = b_eval["per_pattern"][pat]
                    elif pat == EMERGING_PATTERN:
                        entry = {"count": b_eval["emerging"]["count"], "recall": b_eval["emerging"]["recall_at_op"]}
                    else:
                        entry = b_eval["known"]["per_pattern"].get(pat, {"count": 0, "recall": 0.0})
                    cnt = int(entry["count"])
                    counts.append(cnt)
                    if cnt > 0:
                        recalls.append(float(entry["recall"]))
                cnt_val = int(counts[0]) if counts else 0
                per_pat[pat] = {
                    "count": cnt_val,
                    "recall": round(float(np.mean(recalls)), 6) if cnt_val > 0 and recalls else None,
                    "std": round(float(np.std(recalls, ddof=0)), 6) if cnt_val > 0 and recalls else None,
                }
            aps = [float(getter(per_seed_neural[sk])[bank]["overall"]["average_precision"]) for sk in seed_keys]
            fprs = [float(getter(per_seed_neural[sk])[bank]["overall"]["fpr"]) for sk in seed_keys]
            bank_map[bank] = {
                "overall": {
                    "average_precision": round(float(np.mean(aps)), 6),
                    "ap_std": round(float(np.std(aps, ddof=0)), 6),
                    "fpr": round(float(np.mean(fprs)), 6),
                },
                "per_pattern": per_pat,
            }
        out[arm_key] = bank_map
    return out


def _is_finite_number(val: Any) -> bool:
    """
    Return whether `val` is a real finite int/float (excluding booleans, strings, NaN, and Inf).

    Use: Guards CKKS JSON validation against booleans, `None`, strings, or non-finite floats.
    How it works: Checks `isinstance(val, (int, float))` and `not isinstance(val, bool)` and `math.isfinite`.
    Concepts: Strict numeric type checking at external JSON ingestion boundaries.
    Places used: `_validate_ckks_eval_block()`, `_validate_pr_curve_payload()`, `_validate_ckks_payload()`.
    Output: Before: arbitrary JSON value. After: boolean indicating valid finite number.
    """
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val))


def _validate_ckks_eval_block(block: Any, scope_label: str) -> None:
    """
    Validate one CKKS evaluation block containing `pooled_test` and per-bank `by_bank` metrics.

    Use: Enforces upfront schema integrity before `--ckks-json` reports `INTEGRATED_PERSON2_CKKS`.
    How it works: Verifies `block` is a dict with `pooled_test` (`overall`, `emerging`, `known`, and
                  either `val_threshold` or `threshold`) and `by_bank` covering all 5 `ALL_BANKS` with
                  finite metrics in `overall`, `emerging`, and `known`.
    Concepts: Fail-fast external artifact schema validation preventing silent no-op integration.
    Places used: `_validate_ckks_payload()`.
    Output: Before: candidate CKKS evaluation block & scope path. After: None (raises `ValueError` on error).
    """
    if not isinstance(block, dict):
        raise ValueError(f"{scope_label} must be a JSON object.")

    pooled = block.get("pooled_test")
    by_bank = block.get("by_bank")
    if not isinstance(pooled, dict):
        raise ValueError(f"{scope_label} must contain a dict 'pooled_test'.")
    if not isinstance(by_bank, dict):
        raise ValueError(f"{scope_label} must contain a dict 'by_bank'.")

    def _req_finite(mapping: Any, keys: Sequence[str], ctx: str) -> None:
        """
        Verify `mapping` is a dict containing finite numeric values for every required key.

        Use: Eliminates duplicated dict-and-key checks across `pooled_test` and `by_bank`.
        How it works: Checks `isinstance(mapping, dict)` and asserts `_is_finite_number(mapping.get(k))`.
        Concepts: Uniform structural schema assertion.
        Places used: `_validate_ckks_eval_block()`.
        Output: Before: mapping, key sequence, context label. After: None (raises `ValueError`).
        """
        if not isinstance(mapping, dict):
            raise ValueError(f"{ctx} must be a JSON object.")
        for key in keys:
            if not _is_finite_number(mapping.get(key)):
                raise ValueError(f"{ctx}.{key} must be a finite numeric value.")

    _req_finite(
        pooled.get("overall"),
        ("average_precision", "roc_auc", "precision", "recall", "f1", "fpr"),
        f"{scope_label}.pooled_test.overall",
    )
    _req_finite(pooled.get("emerging"), ("recall_at_op", "emerging_ap"), f"{scope_label}.pooled_test.emerging")
    _req_finite(pooled.get("known"), ("known_macro_recall",), f"{scope_label}.pooled_test.known")

    thr_key = "val_threshold" if "val_threshold" in pooled else ("threshold" if "threshold" in pooled else None)
    if thr_key is None or not _is_finite_number(pooled.get(thr_key)):
        raise ValueError(f"{scope_label}.pooled_test must provide finite 'val_threshold' or 'threshold'.")

    for bank in ALL_BANKS:
        b_entry = by_bank.get(bank)
        if not isinstance(b_entry, dict):
            raise ValueError(f"{scope_label}.by_bank missing required bank '{bank}'.")
        _req_finite(b_entry.get("overall"), ("average_precision", "fpr"), f"{scope_label}.by_bank.{bank}.overall")
        _req_finite(b_entry.get("emerging"), ("recall_at_op", "emerging_ap"), f"{scope_label}.by_bank.{bank}.emerging")
        _req_finite(b_entry.get("known"), ("known_macro_recall",), f"{scope_label}.by_bank.{bank}.known")


def _validate_pr_curve_payload(pr_curve: Any) -> dict[str, Any]:
    """
    Validate and normalize an optional CKKS `pr_curve` dictionary before copying into `pr_curves`.

    Use: Prevents malformed, mismatched-length, out-of-range, or NaN/Inf curves from breaking SVG plots.
    How it works: Verifies `precision` and `recall` are equal-length lists (`>= 2`) of finite floats in
                  `[0, 1]`, checks optional `ap` is finite in `[0, 1]`, and returns a clean float copy.
    Concepts: Numeric curve validation prior to visualization ingestion.
    Places used: `_validate_ckks_payload()`, `run_stage5_evaluation()`.
    Output: Before: raw `pr_curve` payload. After: sanitized `{recall, precision, ...}` dict.
    """
    if not isinstance(pr_curve, dict):
        raise ValueError("ckks_payload.pr_curve must be a JSON object.")
    prec = pr_curve.get("precision")
    rec = pr_curve.get("recall")
    if not isinstance(prec, (list, tuple)) or not isinstance(rec, (list, tuple)):
        raise ValueError("ckks_payload.pr_curve must include list/array 'precision' and 'recall'.")
    if len(prec) < 2 or len(prec) != len(rec):
        raise ValueError(
            f"ckks_payload.pr_curve length mismatch or too short: precision={len(prec)}, recall={len(rec)}."
        )
    clean_p: list[float] = []
    clean_r: list[float] = []
    for idx, (p_raw, r_raw) in enumerate(zip(prec, rec)):
        if not _is_finite_number(p_raw) or not _is_finite_number(r_raw):
            raise ValueError(f"ckks_payload.pr_curve contains non-finite value at index {idx}.")
        p_val, r_val = float(p_raw), float(r_raw)
        if not (0.0 <= p_val <= 1.0 and 0.0 <= r_val <= 1.0):
            raise ValueError(f"ckks_payload.pr_curve values out of [0, 1] at index {idx}: ({p_val}, {r_val}).")
        clean_p.append(p_val)
        clean_r.append(r_val)

    out: dict[str, Any] = {"recall": clean_r, "precision": clean_p}
    if pr_curve.get("ap") is not None:
        if not _is_finite_number(pr_curve["ap"]) or not (0.0 <= float(pr_curve["ap"]) <= 1.0):
            raise ValueError("ckks_payload.pr_curve.ap must be a finite number in [0, 1].")
        out["ap"] = float(pr_curve["ap"])
    if pr_curve.get("privacy_tag") is not None:
        out["privacy_tag"] = str(pr_curve["privacy_tag"])
    return out


def _extract_ckks_seed_entries(payload: dict[str, Any]) -> list[dict[str, Any]]:
    """
    Extract ordered per-seed evaluation entries from `ckks_payload['per_seed']` if present.

    Use: Supports multi-seed CKKS JSONs given either as `{seed: entry}` dict or `[entry, ...]` list.
    How it works: Returns `[]` when `per_seed` is absent/`None`, raises `ValueError` if empty or wrong
                  type, and returns deterministically ordered list of seed evaluation dicts otherwise.
    Concepts: Multi-seed schema adapter for external Person 2 CKKS outputs.
    Places used: `_validate_ckks_payload()`, `_build_ckks_hook()`, `_build_multi_seed_comparison()`.
    Output: Before: parsed CKKS payload dict. After: list of per-seed dicts (empty when unseeded).
    """
    if "per_seed" not in payload or payload["per_seed"] is None:
        return []
    raw_ps = payload["per_seed"]
    if isinstance(raw_ps, dict):
        if not raw_ps:
            raise ValueError("ckks_payload.per_seed dict cannot be empty.")
        return [raw_ps[k] for k in sorted(raw_ps.keys(), key=str)]
    if isinstance(raw_ps, list):
        if not raw_ps:
            raise ValueError("ckks_payload.per_seed list cannot be empty.")
        return list(raw_ps)
    raise ValueError("ckks_payload.per_seed must be a non-empty dict or list.")


def _validate_ckks_payload(payload: Any) -> dict[str, Any]:
    """
    Validate an external Person 2 `--ckks-json` payload completely upfront.

    Use: Guarantees malformed/empty CKKS files fail loudly with `ValueError` instead of being
         claimed as `INTEGRATED_PERSON2_CKKS` and skipped silently downstream.
    How it works: Requires a non-empty dict, validates either every `per_seed` entry (plus optional
                  top-level summary) or top-level `pooled_test` + `by_bank`, checks `n_seeds >= 1`,
                  and validates `pr_curve` whenever present.
    Concepts: Strict upfront external contract validation.
    Places used: `_build_ckks_hook()`, `_build_multi_seed_comparison()`.
    Output: Before: raw parsed JSON value. After: validated CKKS payload dict.
    """
    if not isinstance(payload, dict) or not payload:
        raise ValueError("CKKS JSON must be a non-empty JSON object.")

    seed_entries = _extract_ckks_seed_entries(payload)
    if seed_entries:
        for idx, se in enumerate(seed_entries):
            _validate_ckks_eval_block(se, f"ckks_payload.per_seed[{idx}]")
        if payload.get("n_seeds") is not None:
            raw_n = payload["n_seeds"]
            if isinstance(raw_n, bool) or not isinstance(raw_n, int) or raw_n != len(seed_entries):
                raise ValueError(
                    f"ckks_payload.n_seeds ({raw_n}) must equal len(per_seed) ({len(seed_entries)})."
                )
        if "pooled_test" in payload or "by_bank" in payload:
            _validate_ckks_eval_block(payload, "ckks_payload")
    else:
        _validate_ckks_eval_block(payload, "ckks_payload")
        raw_n = payload.get("n_seeds", 1)
        if isinstance(raw_n, bool) or not isinstance(raw_n, int) or raw_n <= 0:
            raise ValueError(f"ckks_payload.n_seeds must be a positive integer, got {raw_n!r}.")

    if payload.get("pr_curve") is not None:
        _validate_pr_curve_payload(payload["pr_curve"])
    return payload


def _build_multi_seed_comparison(
    classical_res: dict[str, Any],
    per_seed_neural: dict[str, dict[str, Any]],
    seeds: Sequence[int],
    ckks_payload: Optional[dict[str, Any]] = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """
    Build the unified Stage 5 `multi_seed_comparison` (`{mean, std}`) and canonical `comparison_table`.

    Use: Consolidates deterministic classical baselines (`seed=42`) and 3-seed neural/FL arms
         into standardized lists compatible with `stage5_plots._plot_model_comparison()` and tables.
    How it works: Projects centralized classical baselines through `_extract_arm_scalar_row`,
                  aggregates neural arms over `seeds` via `_aggregate_mean_std`, optionally aggregates
                  validated Person 2 CKKS `per_seed` entries (or single-seed / annotated summary-only)
                  when `--ckks-json` is provided, and returns both lists.
    Concepts: Multi-seed + deterministic baseline comparison matrix normalization.
    Places used: `run_stage5_evaluation()`.
    Output: Before: classical & per-seed neural dicts. After: `(multi_seed_rows, canonical_rows)`.
    """
    seed_keys = [str(int(s)) for s in seeds]
    metric_keys = [k for k in per_seed_neural[seed_keys[0]]["neural_comparison_rows"]["fedavg_tuned"].keys()
                   if k not in ("arm_name", "privacy_scope")]

    multi_rows: list[dict[str, Any]] = []
    canon_rows: list[dict[str, Any]] = []

    for family in BASELINE_MODELS:
        c_entry = classical_res["centralized"][family]
        scalar_row = _extract_arm_scalar_row(
            arm_name=family,
            privacy_scope=c_entry["privacy_scope"],
            pooled_test=c_entry["test_metrics"],
            by_bank=c_entry["by_bank"],
        )
        canon_rows.append(scalar_row)
        m_row: dict[str, Any] = {
            "arm_name": family,
            "privacy_scope": c_entry["privacy_scope"],
            "n_seeds": 1,
            "deterministic_seed": int(classical_res["seed"]),
        }
        for k in metric_keys:
            m_row[k] = _aggregate_mean_std([scalar_row[k]])
        multi_rows.append(m_row)

    neural_order = (
        "local_only_before",
        "fedavg_baseline",
        "fedavg_tuned",
        "centralized_source_confirmed_ref",
        "centralized_pooled_ref",
    )
    for arm in neural_order:
        canon_rows.append(per_seed_neural[seed_keys[0]]["neural_comparison_rows"][arm])
        base_r = per_seed_neural[seed_keys[0]]["neural_comparison_rows"][arm]
        m_row = {
            "arm_name": arm,
            "privacy_scope": base_r["privacy_scope"],
            "n_seeds": len(seed_keys),
            "seeds": [int(s) for s in seeds],
        }
        for k in metric_keys:
            m_row[k] = _aggregate_mean_std(
                [per_seed_neural[sk]["neural_comparison_rows"][arm][k] for sk in seed_keys]
            )
        multi_rows.append(m_row)

    if ckks_payload is not None:
        _validate_ckks_payload(ckks_payload)
        arm_name = str(ckks_payload.get("arm_name", "ckks_fedavg_after"))
        priv_scope = str(ckks_payload.get("privacy_scope", "FEDERATED CKKS ENCRYPTED (POST-RELEASE)"))
        seed_entries = _extract_ckks_seed_entries(ckks_payload)
        if seed_entries:
            seed_rows = [
                _extract_arm_scalar_row(
                    arm_name=str(se.get("arm_name", arm_name)),
                    privacy_scope=str(se.get("privacy_scope", priv_scope)),
                    pooled_test=se["pooled_test"],
                    by_bank=se["by_bank"],
                    transfer_gain_vs_r4=se.get("mean_recipient_transfer_gain_vs_r4", ckks_payload.get("mean_recipient_transfer_gain_vs_r4")),
                    transfer_gain_vs_r3=se.get("mean_recipient_transfer_gain_vs_r3", ckks_payload.get("mean_recipient_transfer_gain_vs_r3")),
                    transfer_gain_vs_local_before=se.get("mean_recipient_transfer_gain_vs_local_before", ckks_payload.get("mean_recipient_transfer_gain_vs_local_before")),
                )
                for se in seed_entries
            ]
            if "pooled_test" in ckks_payload and "by_bank" in ckks_payload:
                canon_row = _extract_arm_scalar_row(
                    arm_name=arm_name,
                    privacy_scope=priv_scope,
                    pooled_test=ckks_payload["pooled_test"],
                    by_bank=ckks_payload["by_bank"],
                    transfer_gain_vs_r4=ckks_payload.get("mean_recipient_transfer_gain_vs_r4"),
                    transfer_gain_vs_r3=ckks_payload.get("mean_recipient_transfer_gain_vs_r3"),
                    transfer_gain_vs_local_before=ckks_payload.get("mean_recipient_transfer_gain_vs_local_before"),
                )
            else:
                canon_row = seed_rows[0]
            canon_rows.append(canon_row)
            m_ckks: dict[str, Any] = {
                "arm_name": arm_name,
                "privacy_scope": priv_scope,
                "n_seeds": len(seed_rows),
                "std_status": "computed_from_per_seed",
            }
            for k in metric_keys:
                m_ckks[k] = _aggregate_mean_std([r[k] for r in seed_rows])
            multi_rows.append(m_ckks)
        else:
            n_seeds_val = int(ckks_payload.get("n_seeds", 1))
            c_row = _extract_arm_scalar_row(
                arm_name=arm_name,
                privacy_scope=priv_scope,
                pooled_test=ckks_payload["pooled_test"],
                by_bank=ckks_payload["by_bank"],
                transfer_gain_vs_r4=ckks_payload.get("mean_recipient_transfer_gain_vs_r4"),
                transfer_gain_vs_r3=ckks_payload.get("mean_recipient_transfer_gain_vs_r3"),
                transfer_gain_vs_local_before=ckks_payload.get("mean_recipient_transfer_gain_vs_local_before"),
            )
            canon_rows.append(c_row)
            m_ckks = {
                "arm_name": c_row["arm_name"],
                "privacy_scope": c_row["privacy_scope"],
                "n_seeds": n_seeds_val,
                "std_status": "single_seed" if n_seeds_val == 1 else "std_unavailable_from_summary",
            }
            for k in metric_keys:
                if n_seeds_val == 1:
                    m_ckks[k] = _aggregate_mean_std([c_row[k]])
                else:
                    val = c_row[k]
                    m_ckks[k] = (
                        None
                        if val is None
                        else {
                            "mean": round(float(val), 6),
                            "std": None,
                            "min": None,
                            "max": None,
                            "note": "std_unavailable_from_summary",
                        }
                    )
            multi_rows.append(m_ckks)

    return multi_rows, canon_rows


def _run_feature_ablations(
    init_ckpt: str,
    cfg: dict[str, Any],
    cent_r8_artifacts: dict[str, Any],
    fedavg_tuned_artifacts: dict[str, Any],
    seed: int,
    max_fpr: float,
) -> dict[str, Any]:
    """
    Run 7-group clean retraining ablations on `R8` reference plus `fedavg_tuned` masking cross-check.

    Use: Quantifies causal contribution of each behavioural feature group to `Test_Jun` Overall AP,
         Emerging ATO Recall, Known Macro Recall, and Test FPR while preserving exact input shape `33`.
    How it works: Zeroes each group's column indices in scaled `R8` train/val/test tensors, retrains
                  `FedShieldMLP(input_dim=33)` from `initial_mlp_v1.pt` (`epochs=12, lr=1e-3, pw=50`),
                  calibrates threshold strictly on masked `Val_May`, and measures deltas vs unmasked
                  `full_model`. Also runs zero-masking sensitivity on the trained `fedavg_tuned` model.
    Concepts: Controlled feature-group ablation with masked validation threshold calibration.
    Places used: `run_stage5_evaluation()`.
    Output: Before: `R8` and `fedavg_tuned` `seed=42` artifacts. After: structured ablation dict.
    """
    mlp_cfg = cfg["mlp_reference"]
    epochs = int(mlp_cfg["epochs"])
    lr = float(mlp_cfg["lr"])
    max_pw = float(mlp_cfg["max_pos_weight"])
    batch_size = int(mlp_cfg["batch_size"])
    weight_decay = float(mlp_cfg["weight_decay"])
    train_seed = int(seed) * 100 + 501

    x_tr_base = cent_r8_artifacts["x_train_scaled"]
    y_tr_arr = cent_r8_artifacts["y_train_arr"]
    pos_w = compute_pos_weight(y_tr_arr, max_weight=max_pw)
    val_p_t = cent_r8_artifacts["val_pooled_t"]
    test_p_t = cent_r8_artifacts["test_pooled_t"]
    val_b_t = cent_r8_artifacts["val_by_bank_t"]
    test_b_t = cent_r8_artifacts["test_by_bank_t"]

    def _eval_r8_retrain(mask_idx: Optional[list[int]]) -> dict[str, Any]:
        """
        Retrain `R8` reference MLP with optional masked columns and evaluate on `Test_Jun`.

        Use: Shared helper executing unmasked baseline and each 7-group retraining ablation identically.
        How it works: Zeroes `mask_idx` on `x_tr_base`, trains `FedShieldMLP` from `init_ckpt`,
                      calibrates thresholds strictly on masked `Val_May`, and scores masked `Test_Jun`.
        Concepts: Clean retraining ablation with `input_dim=33` preserved and `Val_May` calibration.
        Places used: `_run_feature_ablations()`.
        Output: Before: column indices or `None`. After: pooled & recipient-mean `Test_Jun` metrics.
        """
        x_tr = x_tr_base.copy()
        if mask_idx:
            x_tr[:, mask_idx] = 0.0
        ds = BankTransactionDataset(x_tr, y_tr_arr)
        m = FedShieldMLP.load_checkpoint(init_ckpt, map_location="cpu")
        train_dataset_epochs_prox(
            model=m, dataset=ds, pos_weight=pos_w, epochs=epochs, lr=lr,
            weight_decay=weight_decay, batch_size=batch_size, seed=train_seed, fedprox_mu=0.0,
        )
        pooled_m, _, _ = _eval_mlp_val_then_test(m, val_p_t, test_p_t, max_fpr=max_fpr, mask_indices=mask_idx)
        rec_emgs = [
            _eval_mlp_val_then_test(m, val_b_t[b], test_b_t[b], max_fpr=max_fpr, mask_indices=mask_idx)[0]["emerging"]["recall_at_op"]
            for b in RECIPIENT_BANKS
        ]
        return {"pooled": pooled_m, "mean_recipient_emerging_recall": float(np.mean(rec_emgs))}

    full_res = _eval_r8_retrain(None)
    full_ov = full_res["pooled"]["overall"]
    full_emg = float(full_res["pooled"]["emerging"]["recall_at_op"])
    full_kn = float(full_res["pooled"]["known"]["known_macro_recall"])
    full_ap = float(full_ov["average_precision"])
    full_rec_emg = full_res["mean_recipient_emerging_recall"]

    full_summary = {
        "overall_ap": round(full_ap, 6),
        "roc_auc": round(float(full_ov["roc_auc"]), 6),
        "emerging_ato_recall": round(full_emg, 6),
        "mean_recipient_emerging_recall": round(full_rec_emg, 6),
        "known_macro_recall": round(full_kn, 6),
        "test_fpr": round(float(full_ov["fpr"]), 6),
        "val_threshold": round(float(full_res["pooled"]["val_threshold"]), 6),
    }

    retrain_rows: list[dict[str, Any]] = []
    fed_model = fedavg_tuned_artifacts["model"]
    fed_vp = fedavg_tuned_artifacts["prescaled_val_pooled"]
    fed_tp = fedavg_tuned_artifacts["prescaled_test_pooled"]
    fed_vb = fedavg_tuned_artifacts["prescaled_val_banks"]
    fed_tb = fedavg_tuned_artifacts["prescaled_test_banks"]

    fed_full_p, _, _ = _eval_mlp_val_then_test(fed_model, fed_vp, fed_tp, max_fpr=max_fpr)
    fed_full_rec = float(np.mean([
        _eval_mlp_val_then_test(fed_model, fed_vb[b], fed_tb[b], max_fpr=max_fpr)[0]["emerging"]["recall_at_op"]
        for b in RECIPIENT_BANKS
    ]))
    fed_full_ap = float(fed_full_p["overall"]["average_precision"])
    fed_full_emg = float(fed_full_p["emerging"]["recall_at_op"])
    fed_full_kn = float(fed_full_p["known"]["known_macro_recall"])
    masking_rows: list[dict[str, Any]] = []

    for g_name, cols in FEATURE_GROUPS.items():
        idx = [FEATURE_COLUMNS.index(c) for c in cols]
        abl = _eval_r8_retrain(idx)
        ap_v = float(abl["pooled"]["overall"]["average_precision"])
        emg_v = float(abl["pooled"]["emerging"]["recall_at_op"])
        kn_v = float(abl["pooled"]["known"]["known_macro_recall"])
        fpr_v = float(abl["pooled"]["overall"]["fpr"])
        retrain_rows.append({
            "group": g_name,
            "n_features": len(cols),
            "columns": list(cols),
            "overall_ap": round(ap_v, 6),
            "delta_overall_ap": round(ap_v - full_ap, 6),
            "emerging_ato_recall": round(emg_v, 6),
            "delta_emerging_ato_recall": round(emg_v - full_emg, 6),
            "mean_recipient_emerging_recall": round(abl["mean_recipient_emerging_recall"], 6),
            "delta_mean_recipient_emerging_recall": round(abl["mean_recipient_emerging_recall"] - full_rec_emg, 6),
            "known_macro_recall": round(kn_v, 6),
            "delta_known_macro_recall": round(kn_v - full_kn, 6),
            "test_fpr": round(fpr_v, 6),
            "val_threshold": round(float(abl["pooled"]["val_threshold"]), 6),
        })

        fm, _, _ = _eval_mlp_val_then_test(fed_model, fed_vp, fed_tp, max_fpr=max_fpr, mask_indices=idx)
        f_rec = float(np.mean([
            _eval_mlp_val_then_test(fed_model, fed_vb[b], fed_tb[b], max_fpr=max_fpr, mask_indices=idx)[0]["emerging"]["recall_at_op"]
            for b in RECIPIENT_BANKS
        ]))
        f_ap = float(fm["overall"]["average_precision"])
        f_emg = float(fm["emerging"]["recall_at_op"])
        f_kn = float(fm["known"]["known_macro_recall"])
        masking_rows.append({
            "group": g_name,
            "n_features": len(cols),
            "overall_ap": round(f_ap, 6),
            "delta_overall_ap": round(f_ap - fed_full_ap, 6),
            "emerging_ato_recall": round(f_emg, 6),
            "delta_emerging_ato_recall": round(f_emg - fed_full_emg, 6),
            "mean_recipient_emerging_recall": round(f_rec, 6),
            "delta_mean_recipient_emerging_recall": round(f_rec - fed_full_rec, 6),
            "known_macro_recall": round(f_kn, 6),
            "delta_known_macro_recall": round(f_kn - fed_full_kn, 6),
            "test_fpr": round(float(fm["overall"]["fpr"]), 6),
            "val_threshold": round(float(fm["val_threshold"]), 6),
        })

    retrain_rows.sort(key=lambda r: r["delta_overall_ap"])
    masking_rows.sort(key=lambda r: r["delta_overall_ap"])
    return {
        "protocol": "Zero out feature group in input space (dim=33 preserved), retrain R8 reference MLP from initial_mlp_v1.pt, calibrate threshold on masked Val_May, evaluate on masked Test_Jun.",
        "seed": int(seed),
        "full_model": full_summary,
        "feature_ablation": retrain_rows,
        "fedavg_tuned_masking_sensitivity": {
            "protocol": "Inference-time zero-masking sensitivity on trained fedavg_tuned (R8, seed=42) with threshold calibrated on masked Val_May.",
            "full_model": {
                "overall_ap": round(fed_full_ap, 6),
                "emerging_ato_recall": round(fed_full_emg, 6),
                "mean_recipient_emerging_recall": round(fed_full_rec, 6),
                "known_macro_recall": round(fed_full_kn, 6),
                "test_fpr": round(float(fed_full_p["overall"]["fpr"]), 6),
            },
            "groups": masking_rows,
        },
    }


def _compute_fn_fp_partitions(
    x_df: pd.DataFrame,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    meta_df: pd.DataFrame,
) -> tuple[dict[str, dict[str, Any]], dict[str, int], int, int]:
    """
    Partition False Negatives by pattern and False Positives by raw hard-negative flags.

    Use: Shared error-decomposition helper ensuring exact confusion-matrix sum consistency.
    How it works: Counts missed positives (`y_true==1 & ~y_pred`) per canonical pattern and
                  partitions false alerts (`y_true==0 & y_pred`) into 4 mutually exclusive bins
                  over raw `(amount_zscore_vs_sender_history >= 2.0, is_new_beneficiary == 1.0)`.
    Concepts: Exact error accounting (`sum(fn_by_pattern) == total_fn`, `sum(fp_by_flag) == total_fp`).
    Places used: `_analyze_model_errors()`.
    Output: Before: raw features, labels, predictions, metadata. After: `(fn_pat, fp_flag, fn, fp)`.
    """
    y_t = np.asarray(y_true, dtype=np.int64)
    y_hat = np.asarray(y_pred, dtype=bool)
    ft = meta_df["fraud_type"].fillna("").astype(str).to_numpy()

    fn_mask = (y_t == 1) & (~y_hat)
    fn_by_pat: dict[str, dict[str, Any]] = {}
    for pat in CANONICAL_PATTERNS:
        pos_p = (y_t == 1) & (ft == pat)
        tot_p = int(pos_p.sum())
        fn_p = int((fn_mask & (ft == pat)).sum())
        fn_by_pat[pat] = {
            "total": tot_p,
            "fn": fn_p,
            "detected": tot_p - fn_p,
            "miss_rate": round(float(fn_p / tot_p), 6) if tot_p > 0 else 0.0,
        }

    fp_mask = (y_t == 0) & y_hat
    high_z = x_df["amount_zscore_vs_sender_history"].to_numpy(dtype=np.float64) >= 2.0
    new_ben = x_df["is_new_beneficiary"].to_numpy(dtype=np.float64) == 1.0
    fp_by_flag = {
        "both_zscore_ge2_and_new_benef": int((fp_mask & high_z & new_ben).sum()),
        "high_zscore_only": int((fp_mask & high_z & (~new_ben)).sum()),
        "new_beneficiary_only": int((fp_mask & (~high_z) & new_ben).sum()),
        "other_genuine": int((fp_mask & (~high_z) & (~new_ben)).sum()),
    }
    return fn_by_pat, fp_by_flag, int(fn_mask.sum()), int(fp_mask.sum())


def _analyze_model_errors(
    model_key: str,
    by_bank_eval: dict[str, dict[str, Any]],
    pooled_eval: dict[str, Any],
    bank_test_map: dict[str, tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]],
    pooled_test_tuple: tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame],
    p_test_by_bank: dict[str, np.ndarray],
    p_test_pooled: np.ndarray,
) -> dict[str, Any]:
    """
    Produce complete `Test_Jun` FN/FP breakdown, `by_bank` confusion, and `dominant_bank_check`.

    Use: Standardized Phase 5.4 diagnostic runner for `fedavg_tuned`, `fedavg_baseline`,
         `xgboost_centralized`, and `centralized_source_confirmed_ref`.
    How it works: Computes per-bank confusion metrics under frozen `Val_May` bank thresholds,
                  partitions concatenated FN/FP counts via `_compute_fn_fp_partitions`, records
                  single-pooled-threshold breakdown, and compares 5-bank macro vs 4-bank (no Kotak)
                  macro vs micro pooled scores to check for small high-prevalence bank skew.
    Concepts: Exact FN/FP attribution and small-silo prevalence dominance auditing.
    Places used: `_run_error_analysis()`.
    Output: Before: bank & pooled evaluations + predictions. After: complete error-analysis dict.
    """
    x_cat = pd.concat([bank_test_map[b][0] for b in ALL_BANKS], ignore_index=True)
    y_cat = np.concatenate([bank_test_map[b][1]["label"].to_numpy(dtype=np.int64) for b in ALL_BANKS])
    m_cat = pd.concat([bank_test_map[b][2] for b in ALL_BANKS], ignore_index=True)
    pred_cat = np.concatenate([
        p_test_by_bank[b] >= float(by_bank_eval[b]["val_threshold"]) for b in ALL_BANKS
    ])

    fn_pat, fp_flag, tot_fn, tot_fp = _compute_fn_fp_partitions(x_cat, y_cat, pred_cat, m_cat)
    assert sum(v["fn"] for v in fn_pat.values()) == tot_fn
    assert sum(fp_flag.values()) == tot_fp

    by_bank_out: dict[str, dict[str, Any]] = {}
    for bank in ALL_BANKS:
        be = by_bank_eval[bank]
        ov = be["overall"]
        by_bank_out[bank] = {
            "n_samples": int(ov["n_samples"]),
            "n_positives": int(ov["n_positives"]),
            "prevalence": round(float(ov["prevalence"]), 6),
            "val_threshold": round(float(be["val_threshold"]), 6),
            "tp": int(ov["tp"]),
            "fp": int(ov["fp"]),
            "fn": int(ov["fn"]),
            "tn": int(ov["tn"]),
            "fpr": round(float(ov["fpr"]), 6),
            "precision": round(float(ov["precision"]), 6),
            "recall": round(float(ov["recall"]), 6),
            "ap": round(float(ov["average_precision"]), 6),
            "emerging_recall": round(float(be["emerging"]["recall_at_op"]), 6),
            "known_macro_recall": round(float(be["known"]["known_macro_recall"]), 6),
        }

    # Single pooled-threshold breakdown
    xp, yp_df, mp = pooled_test_tuple
    yp = yp_df["label"].to_numpy(dtype=np.int64)
    p_thr = float(pooled_eval["val_threshold"])
    fn_p_pool, fp_f_pool, fn_pool_cnt, fp_pool_cnt = _compute_fn_fp_partitions(xp, yp, p_test_pooled >= p_thr, mp)

    def _macro_subset(banks: Sequence[str]) -> dict[str, float]:
        """
        Compute macro averages of per-bank `Test_Jun` metrics across a given bank subset.

        Use: Compares all-5-bank macro averages against 4-bank averages excluding `Kotak`.
        How it works: Averages AP, emerging recall, known macro recall, overall recall, and FPR
                      across `banks` in `by_bank_out`.
        Concepts: Small high-prevalence bank skew diagnostics (`Kotak` sensitivity check).
        Places used: `_analyze_model_errors()`.
        Output: Before: subset of bank IDs. After: rounded macro-average metric dict.
        """
        return {
            "n_banks": len(banks),
            "macro_ap": round(float(np.mean([by_bank_out[b]["ap"] for b in banks])), 6),
            "macro_emerging_recall": round(float(np.mean([by_bank_out[b]["emerging_recall"] for b in banks])), 6),
            "macro_known_macro_recall": round(float(np.mean([by_bank_out[b]["known_macro_recall"] for b in banks])), 6),
            "macro_recall": round(float(np.mean([by_bank_out[b]["recall"] for b in banks])), 6),
            "macro_fpr": round(float(np.mean([by_bank_out[b]["fpr"] for b in banks])), 6),
        }

    no_kotak_all = [b for b in ALL_BANKS if b != "Kotak"]
    no_kotak_rec = [b for b in RECIPIENT_BANKS if b != "Kotak"]
    kotak_b = by_bank_out["Kotak"]
    tot_rows = int(pooled_eval["overall"]["n_samples"])
    tot_pos = int(pooled_eval["overall"]["n_positives"])
    tot_tp_bank = sum(by_bank_out[b]["tp"] for b in ALL_BANKS)
    tot_tn_bank = sum(by_bank_out[b]["tn"] for b in ALL_BANKS)

    dom_check = {
        "all_5_banks_macro": _macro_subset(ALL_BANKS),
        "excluding_kotak_4_banks_macro": _macro_subset(no_kotak_all),
        "recipient_4_banks_macro": _macro_subset(RECIPIENT_BANKS),
        "recipient_excluding_kotak_3_banks_macro": _macro_subset(no_kotak_rec),
        "transaction_weighted_micro_pooled": {
            "pooled_ap": round(float(pooled_eval["overall"]["average_precision"]), 6),
            "pooled_emerging_recall": round(float(pooled_eval["emerging"]["recall_at_op"]), 6),
            "pooled_known_macro_recall": round(float(pooled_eval["known"]["known_macro_recall"]), 6),
            "pooled_recall_at_pooled_thr": round(float(pooled_eval["overall"]["recall"]), 6),
            "pooled_fpr_at_pooled_thr": round(float(pooled_eval["overall"]["fpr"]), 6),
            "micro_recall_across_bank_thrs": round(float(tot_tp_bank / max(tot_tp_bank + tot_fn, 1)), 6),
            "micro_fpr_across_bank_thrs": round(float(tot_fp / max(tot_fp + tot_tn_bank, 1)), 6),
        },
        "kotak_profile": {
            **kotak_b,
            "share_of_test_rows": round(float(kotak_b["n_samples"] / max(tot_rows, 1)), 6),
            "share_of_test_fraud": round(float(kotak_b["n_positives"] / max(tot_pos, 1)), 6),
        },
    }

    return {
        "model_key": model_key,
        "operating_point": "Per-bank frozen Val_May max_fpr=0.02 thresholds",
        "total_tp": int(tot_tp_bank),
        "total_fp": tot_fp,
        "total_fn": tot_fn,
        "total_tn": int(tot_tn_bank),
        "fn_by_pattern": fn_pat,
        "fp_by_hard_negative_flag": fp_flag,
        "by_bank": by_bank_out,
        "dominant_bank_check": dom_check,
        "pooled_threshold_breakdown": {
            "val_threshold": round(p_thr, 6),
            "total_tp": int(pooled_eval["overall"]["tp"]),
            "total_fp": fp_pool_cnt,
            "total_fn": fn_pool_cnt,
            "total_tn": int(pooled_eval["overall"]["tn"]),
            "fpr": round(float(pooled_eval["overall"]["fpr"]), 6),
            "fn_by_pattern": fn_p_pool,
            "fp_by_hard_negative_flag": fp_f_pool,
        },
    }


def _run_error_analysis(
    caches: dict[str, Any],
    classical_res: dict[str, Any],
    seed42_neural: dict[str, Any],
) -> dict[str, Any]:
    """
    Execute Phase 5.4 `Test_Jun` error analysis and `R4->R8` known-vs-emerging tradeoff checks.

    Use: Audits FN/FP modes across `fedavg_tuned`, `fedavg_baseline`, `xgboost_centralized`, and
         `centralized_source_confirmed_ref`, checks `Kotak` skew, and measures known-fraud retention.
    How it works: Delegates each of the 4 models to `_analyze_model_errors`, compares `R4` vs `R8`
                  known-pattern recall across every bank for both FL models, and exposes `fedavg_tuned`
                  top-level fields so `stage5_plots._plot_ablation_and_errors()` reads them seamlessly.
    Concepts: Multi-model failure decomposition & catastrophic-forgetting safety verification.
    Places used: `run_stage5_evaluation()`.
    Output: Before: `seed=42` models, predictions, caches. After: structured `error_analysis` dict.
    """
    arms = seed42_neural["arms"]
    canon = seed42_neural["_canonical_artifacts"]

    models_err = {
        "fedavg_tuned": _analyze_model_errors(
            "fedavg_tuned",
            arms["fedavg_tuned"]["r8_summary"]["by_bank"],
            arms["fedavg_tuned"]["r8_summary"]["pooled_test"],
            caches["bank_test_cache"],
            caches["bank_test_pooled"],
            canon["fedavg_tuned"]["p_test_by_bank"],
            canon["fedavg_tuned"]["p_test_pooled"],
        ),
        "fedavg_baseline": _analyze_model_errors(
            "fedavg_baseline",
            arms["fedavg_baseline"]["r8_summary"]["by_bank"],
            arms["fedavg_baseline"]["r8_summary"]["pooled_test"],
            caches["bank_test_cache"],
            caches["bank_test_pooled"],
            canon["fedavg_baseline"]["p_test_by_bank"],
            canon["fedavg_baseline"]["p_test_pooled"],
        ),
        "xgboost_centralized": _analyze_model_errors(
            "xgboost_centralized",
            classical_res["centralized"]["xgboost"]["by_bank"],
            classical_res["centralized"]["xgboost"]["test_metrics"],
            caches["cent_test_by_bank"],
            caches["cent_test_pooled"],
            classical_res["_artifacts"]["xgboost"]["p_test_banks"],
            classical_res["_artifacts"]["xgboost"]["p_test"],
        ),
        "centralized_source_confirmed_ref": _analyze_model_errors(
            "centralized_source_confirmed_ref",
            arms["centralized_source_confirmed_ref"]["by_bank"],
            arms["centralized_source_confirmed_ref"]["pooled_test"],
            caches["bank_test_cache"],
            caches["bank_test_pooled"],
            canon["centralized_source_confirmed_ref"]["p_test_by_bank"],
            canon["centralized_source_confirmed_ref"]["p_test_pooled"],
        ),
    }

    tradeoff: dict[str, dict[str, Any]] = {}
    for fl_arm in ("fedavg_tuned", "fedavg_baseline"):
        r4_b = arms[fl_arm]["r4_summary"]["by_bank"]
        r8_b = arms[fl_arm]["r8_summary"]["by_bank"]
        per_bank_t: dict[str, Any] = {}
        for bank in ALL_BANKS:
            k_r4 = float(r4_b[bank]["known"]["known_macro_recall"])
            k_r8 = float(r8_b[bank]["known"]["known_macro_recall"])
            e_r4 = float(r4_b[bank]["emerging"]["recall_at_op"])
            e_r8 = float(r8_b[bank]["emerging"]["recall_at_op"])
            delta_k = k_r8 - k_r4
            per_pat_delta = {}
            for pat in KNOWN_PATTERNS:
                c4 = int(r4_b[bank]["known"]["per_pattern"][pat]["count"])
                if c4 > 0:
                    pr4 = float(r4_b[bank]["known"]["per_pattern"][pat]["recall"])
                    pr8 = float(r8_b[bank]["known"]["per_pattern"][pat]["recall"])
                    per_pat_delta[pat] = {
                        "count": c4,
                        "r4_recall": round(pr4, 6),
                        "r8_recall": round(pr8, 6),
                        "delta": round(pr8 - pr4, 6),
                    }
            per_bank_t[bank] = {
                "known_macro_recall_r4": round(k_r4, 6),
                "known_macro_recall_r8": round(k_r8, 6),
                "delta_known_macro_recall": round(delta_k, 6),
                "forgetting_detected": bool(round(delta_k, 12) < -0.05),
                "emerging_recall_r4": round(e_r4, 6),
                "emerging_recall_r8": round(e_r8, 6),
                "delta_emerging_recall": round(e_r8 - e_r4, 6),
                "overall_ap_r4": round(float(r4_b[bank]["overall"]["average_precision"]), 6),
                "overall_ap_r8": round(float(r8_b[bank]["overall"]["average_precision"]), 6),
                "fpr_r4": round(float(r4_b[bank]["overall"]["fpr"]), 6),
                "fpr_r8": round(float(r8_b[bank]["overall"]["fpr"]), 6),
                "per_known_pattern": per_pat_delta,
            }
        tradeoff[fl_arm] = per_bank_t

    primary = models_err["fedavg_tuned"]
    return {
        "seed": 42,
        "primary_model": "fedavg_tuned",
        "fn_by_pattern": primary["fn_by_pattern"],
        "fp_by_hard_negative_flag": primary["fp_by_hard_negative_flag"],
        "by_bank": primary["by_bank"],
        "dominant_bank_check": primary["dominant_bank_check"],
        "known_vs_emerging_tradeoff": tradeoff,
        "models": models_err,
    }


def _infer_he_scheme(
    ckks_json: Optional[str] = None,
    bfv_json: Optional[str] = None,
    he_json: Optional[str] = None,
    he_scheme: Optional[str] = None,
    payload: Optional[dict[str, Any]] = None,
) -> tuple[Optional[str], str]:
    """
    Resolve active HE evaluation JSON path and scheme (`BFV` vs legacy `CKKS`).

    Use: Supports Person 2's transition from CKKS to BFV (`--bfv-json` / `--he-json` / `--he-scheme`)
         without breaking legacy `--ckks-json` callers or historical CKKS reports.
    How it works: Rejects ambiguous simultaneous `--bfv-json` and `--ckks-json` paths, normalizes
                  explicit `he_scheme` (`auto`/`bfv`/`ckks`), inspects optional payload tags (`he_scheme`,
                  `privacy_scope`, `arm_name`), and defaults `he_integration` to `BFV` when unspecified.
    Concepts: Backward-compatible protocol adapter preserving historical CKKS provenance alongside BFV.
    Places used: `_build_he_hook()`, `run_stage5_evaluation()`.
    Output: Before: optional HE JSON paths, scheme flag, and payload. After: `(resolved_path, scheme)`.
    """
    c_p = ckks_json.strip() if isinstance(ckks_json, str) and ckks_json.strip() else None
    b_p = bfv_json.strip() if isinstance(bfv_json, str) and bfv_json.strip() else None
    h_p = he_json.strip() if isinstance(he_json, str) and he_json.strip() else None
    non_empty = [p for p in (c_p, b_p, h_p) if p is not None]
    if len(set(non_empty)) > 1:
        raise ValueError("Pass only one of --bfv-json, --he-json, or --ckks-json per evaluation run.")

    resolved_path = b_p or h_p or c_p
    scheme_norm = str(he_scheme).strip().lower() if he_scheme is not None else "auto"
    if scheme_norm not in {"auto", "bfv", "ckks"}:
        raise ValueError(f"Unsupported he_scheme '{he_scheme}'; expected 'auto', 'bfv', or 'ckks'.")

    if scheme_norm in {"bfv", "ckks"}:
        return resolved_path, scheme_norm.upper()
    if b_p is not None:
        return resolved_path, "BFV"
    if isinstance(payload, dict):
        hint = " ".join(
            str(payload.get(k, "")) for k in ("he_scheme", "privacy_scope", "arm_name")
        ).lower()
        if "bfv" in hint:
            return resolved_path, "BFV"
        if "ckks" in hint:
            return resolved_path, "CKKS"
    if c_p is not None:
        return resolved_path, "CKKS"
    return resolved_path, "BFV"


def _build_ckks_hook(cfg: dict[str, Any], ckks_json_path: Optional[str]) -> tuple[dict[str, Any], Optional[dict[str, Any]]]:
    """
    Load and validate optional Person 2 CKKS `Test_Jun` results or emit `PENDING_PERSON2_CKKS`.

    Use: Never fabricates `flwr`/`tenseal` numbers while rejecting malformed `--ckks-json` upfront.
    How it works: Normalizes `ckks_json_path`, validates schema (`by_bank`, `pooled_test`, thresholds,
                  `per_seed`, `pr_curve`) via `_validate_ckks_payload`, and returns `(hook, payload)`;
                  otherwise emits a structured `PENDING_PERSON2_CKKS` hook.
    Concepts: Honest ownership separation (`Person 1` data/eval vs `Person 2` encrypted FL).
    Places used: `run_stage5_evaluation()`, `_build_he_hook()`, unit tests.
    Output: Before: frozen config & optional CLI path. After: `(ckks_integration_dict, validated_payload)`.
    """
    ckks_path = ckks_json_path.strip() if isinstance(ckks_json_path, str) and ckks_json_path.strip() else None
    if ckks_path:
        payload = _validate_ckks_payload(_read_json(ckks_path))
        seed_entries = _extract_ckks_seed_entries(payload)
        n_seeds_val = len(seed_entries) if seed_entries else int(payload.get("n_seeds", 1))
        std_status = (
            "computed_from_per_seed"
            if seed_entries
            else ("single_seed" if n_seeds_val == 1 else "std_unavailable_from_summary")
        )
        return {
            "status": "INTEGRATED_PERSON2_CKKS",
            "source_json": ckks_path,
            "n_seeds": n_seeds_val,
            "std_status": std_status,
            "privacy_scope": str(payload.get("privacy_scope", "FEDERATED CKKS ENCRYPTED (POST-RELEASE)")),
        }, payload

    return {
        "status": "PENDING_PERSON2_CKKS",
        "canonical_arm_key": "ckks_fedavg_after",
        "person2_alias": "recipient_ckks_after",
        "privacy_scope": "FEDERATED CKKS ENCRYPTED (POST-RELEASE)",
        "evaluation_split": "test",
        "threshold_calibration_rule": (
            "Calibrate threshold strictly on Val_May (include_test=False) via "
            "select_threshold_for_max_fpr(..., max_fpr=0.02); apply frozen threshold unchanged to Test_Jun."
        ),
        "frozen_winner_hyperparameters": cfg["fedavg_tuned"],
        "ckks_compatibility_note": cfg["fedavg_tuned"]["ckks_compatibility_note"],
        "note": "No flwr/tenseal numbers fabricated; pass --ckks-json <path> once Person 2 supplies CKKS Test_Jun outputs.",
    }, None


def _build_he_hook(
    cfg: dict[str, Any],
    ckks_json: Optional[str] = None,
    bfv_json: Optional[str] = None,
    he_json: Optional[str] = None,
    he_scheme: Optional[str] = None,
) -> tuple[dict[str, Any], dict[str, Any], Optional[dict[str, Any]]]:
    """
    Resolve and validate optional Person 2 HE (`BFV` or legacy `CKKS`) evaluation JSONs cleanly.

    Use: Supports final `BFV` reporting (`INTEGRATED_PERSON2_BFV` / `PENDING_PERSON2_BFV`) alongside
         preserving legacy `ckks_integration` hooks so historical CKKS tests/reports stay intact.
    How it works: Resolves the path and active scheme via `_infer_he_scheme`, validates external payload
                  via `_validate_ckks_payload`, annotates default `BFV` `arm_name`/`privacy_scope` on a
                  payload copy without mutating historical fields, and returns `(he_hook, legacy_ckks_hook, payload)`.
    Concepts: Additive multi-scheme homomorphic encryption evaluation interface (`BFV` + legacy `CKKS`).
    Places used: `run_stage5_evaluation()`.
    Output: Before: config & optional HE paths/scheme. After: `(he_hook, legacy_ckks_hook, normalized_payload)`.
    """
    path_only, pre_scheme = _infer_he_scheme(
        ckks_json=ckks_json, bfv_json=bfv_json, he_json=he_json, he_scheme=he_scheme
    )
    if path_only is None:
        legacy_ckks, _ = _build_ckks_hook(cfg, None)
        arm_k = f"{pre_scheme.lower()}_fedavg_after"
        he_hook = {
            "active_scheme": pre_scheme,
            "status": f"PENDING_PERSON2_{pre_scheme}",
            "canonical_arm_key": arm_k,
            "person2_alias": f"recipient_{pre_scheme.lower()}_after",
            "privacy_scope": f"FEDERATED {pre_scheme} ENCRYPTED (POST-RELEASE)",
            "evaluation_split": "test",
            "threshold_calibration_rule": legacy_ckks["threshold_calibration_rule"],
            "frozen_winner_hyperparameters": cfg["fedavg_tuned"],
            "historical_ckks_findings_preserved": True,
            "note": (
                f"No flwr/tenseal numbers fabricated; pass --bfv-json <path> (or legacy --ckks-json) "
                f"once Person 2 supplies {pre_scheme} evaluation outputs."
            ),
        }
        return he_hook, legacy_ckks, None

    raw_payload = _validate_ckks_payload(_read_json(path_only))
    _, scheme = _infer_he_scheme(
        ckks_json=ckks_json, bfv_json=bfv_json, he_json=he_json, he_scheme=he_scheme, payload=raw_payload
    )
    norm_payload = copy.deepcopy(raw_payload)
    if scheme == "BFV":
        norm_payload.setdefault("arm_name", "bfv_fedavg_after")
        norm_payload.setdefault("privacy_scope", "FEDERATED BFV ENCRYPTED (POST-RELEASE)")
        norm_payload["he_scheme"] = "BFV"
    else:
        norm_payload.setdefault("arm_name", "ckks_fedavg_after")
        norm_payload.setdefault("privacy_scope", "FEDERATED CKKS ENCRYPTED (POST-RELEASE)")

    seed_entries = _extract_ckks_seed_entries(norm_payload)
    n_seeds_val = len(seed_entries) if seed_entries else int(norm_payload.get("n_seeds", 1))
    std_status = (
        "computed_from_per_seed"
        if seed_entries
        else ("single_seed" if n_seeds_val == 1 else "std_unavailable_from_summary")
    )
    he_hook = {
        "active_scheme": scheme,
        "status": f"INTEGRATED_PERSON2_{scheme}",
        "source_json": path_only,
        "canonical_arm_key": str(norm_payload["arm_name"]),
        "n_seeds": n_seeds_val,
        "std_status": std_status,
        "privacy_scope": str(norm_payload["privacy_scope"]),
        "historical_ckks_findings_preserved": True,
    }
    if scheme == "CKKS":
        legacy_ckks = {
            "status": "INTEGRATED_PERSON2_CKKS",
            "source_json": path_only,
            "n_seeds": n_seeds_val,
            "std_status": std_status,
            "privacy_scope": str(norm_payload["privacy_scope"]),
        }
    else:
        legacy_ckks, _ = _build_ckks_hook(cfg, None)
        legacy_ckks["note"] = "Active run integrated Person 2 BFV results under 'he_integration'; historical CKKS hooks preserved."
    return he_hook, legacy_ckks, norm_payload


def run_stage5_evaluation(
    config_json: str = DEFAULT_CONFIG_JSON,
    test_results_json: str = DEFAULT_TEST_RESULTS_JSON,
    ablations_json: str = DEFAULT_ABLATIONS_JSON,
    plots_dir: str = DEFAULT_PLOTS_DIR,
    ckks_json: Optional[str] = None,
    torch_threads: int = 2,
    bfv_json: Optional[str] = None,
    he_json: Optional[str] = None,
    he_scheme: Optional[str] = None,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, str]]:
    """
    Execute the complete Stage 5 Phases 5.2, 5.3, and 5.4 evaluation on held-out `Test_Jun`.

    Use: Primary programmatic & CLI entrypoint producing frozen `Test_Jun` comparison metrics,
         multi-seed statistics, PR curves, 7-group ablations, error analysis, and 5 SVG charts.
    How it works: Reads frozen hyperparameters from `configs/stage5_final_config.json`, loads
                  `Val_May` (`include_test=False`) and `Test_Jun` (`include_test=True`) once, runs
                  classical baselines (`seed=42`) and neural/FL arms (`seeds=[42, 43, 44]`), integrates
                  optional Person 2 `--bfv-json` / `--he-json` / `--ckks-json` outputs cleanly, builds PR
                  curves/round traces/heatmaps, runs 7-group ablations & error analysis, generates
                  all 5 SVGs via `generate_stage5_plots()`, and validates SVG XML integrity.
    Concepts: Leakage-free held-out test benchmarking under frozen `Val_May` calibration.
    Places used: `main()`.
    Output: Before: config/output paths. After: `(test_results, ablation_results, plot_paths)`.
    """
    t_start = time.perf_counter()
    if int(torch_threads) > 0:
        torch.set_num_threads(int(torch_threads))

    cfg = _read_json(config_json)
    v2_dir = resolve_repo_path(str(cfg["v2_dir"]))
    scenario_dir = resolve_repo_path(str(cfg["scenario_dir"]))
    init_ckpt = resolve_repo_path(str(cfg["initial_checkpoint"]))
    seeds = [int(s) for s in cfg["seeds"]]
    canon_seed = int(cfg["tuning_seed"])
    max_fpr = float(cfg["max_fpr"])

    caches = _load_split_caches(v2_dir)
    cent_full_train = load_centralized_split(v2_dir, "train", include_test=False)
    he_hook, ckks_hook, ckks_payload = _build_he_hook(
        cfg,
        ckks_json=ckks_json,
        bfv_json=bfv_json,
        he_json=he_json,
        he_scheme=he_scheme,
    )

    classical_res = _run_classical_baselines(v2_dir, cfg, caches, seed=canon_seed, max_fpr=max_fpr)

    per_seed_neural: dict[str, dict[str, Any]] = {}
    seed42_neural: dict[str, Any] = {}
    for s in seeds:
        s_res = _run_single_seed_neural_suite(
            v2_dir=v2_dir, scenario_dir=scenario_dir, init_ckpt=init_ckpt,
            cfg=cfg, caches=caches, cent_full_train=cent_full_train,
            seed=s, max_fpr=max_fpr,
        )
        if s == canon_seed:
            seed42_neural = s_res
        else:
            s_res.pop("_canonical_artifacts", None)
        per_seed_neural[str(s)] = s_res

    canon_art = seed42_neural["_canonical_artifacts"]
    y_test_bank_pool = caches["bank_test_pooled"][1]["label"].to_numpy(dtype=np.int64)
    y_test_cent_pool = caches["cent_test_pooled"][1]["label"].to_numpy(dtype=np.int64)

    pr_curves = {
        "logistic_regression": _build_pr_curve_entry(
            y_test_cent_pool, classical_res["_artifacts"]["logistic_regression"]["p_test"],
            "NON-PRIVATE POOLED REFERENCE",
        ),
        "random_forest": _build_pr_curve_entry(
            y_test_cent_pool, classical_res["_artifacts"]["random_forest"]["p_test"],
            "NON-PRIVATE POOLED REFERENCE",
        ),
        "xgboost": _build_pr_curve_entry(
            y_test_cent_pool, classical_res["_artifacts"]["xgboost"]["p_test"],
            "NON-PRIVATE POOLED REFERENCE",
        ),
        "local_only_before": _build_pr_curve_entry(
            canon_art["local_only_before"]["y_test_pooled"],
            canon_art["local_only_before"]["p_test_pooled"],
            "BANK-LOCAL SILO (NO COLLABORATION)",
        ),
        "fedavg_baseline": _build_pr_curve_entry(
            y_test_bank_pool, canon_art["fedavg_baseline"]["p_test_pooled"],
            "FEDERATED PLAINTEXT (STAGE 4 R8)",
        ),
        "fedavg_tuned": _build_pr_curve_entry(
            y_test_bank_pool, canon_art["fedavg_tuned"]["p_test_pooled"],
            "FEDERATED PLAINTEXT (STAGE 5 WINNER R8)",
        ),
        "centralized_source_confirmed_ref": _build_pr_curve_entry(
            y_test_bank_pool, canon_art["centralized_source_confirmed_ref"]["p_test_pooled"],
            "NON-PRIVATE POOLED REFERENCE (R8 CONFIRMED)",
        ),
        "centralized_pooled_ref": _build_pr_curve_entry(
            y_test_cent_pool, canon_art["centralized_pooled_ref"]["p_test_pooled"],
            "NON-PRIVATE POOLED REFERENCE (FULL TRAIN)",
        ),
    }
    if isinstance(ckks_payload, dict) and ckks_payload.get("pr_curve") is not None:
        pr_c = _validate_pr_curve_payload(ckks_payload["pr_curve"])
        pr_c.setdefault(
            "privacy_tag",
            str(ckks_payload.get("privacy_scope", "FEDERATED CKKS ENCRYPTED (POST-RELEASE)")),
        )
        pr_curves[str(ckks_payload.get("arm_name", "ckks_fedavg_after"))] = pr_c

    round_traces = _aggregate_round_traces_multi_seed(per_seed_neural, seeds)
    bank_pattern_breakdown = _build_bank_pattern_breakdown(per_seed_neural, seeds)
    multi_rows, canon_rows = _build_multi_seed_comparison(classical_res, per_seed_neural, seeds, ckks_payload)

    seed_keys = [str(s) for s in seeds]
    multi_seed_transfer = {
        arm: {
            "vs_r4_gain": _aggregate_mean_std([
                per_seed_neural[sk]["arms"][arm]["transfer_summary_r8_vs_r4"]["mean_recipient_transfer_gain"]
                for sk in seed_keys
            ]),
            "vs_r3_gain": _aggregate_mean_std([
                per_seed_neural[sk]["arms"][arm]["transfer_summary_r8_vs_r3"]["mean_recipient_transfer_gain"]
                for sk in seed_keys
            ]),
            "vs_local_before_gain": _aggregate_mean_std([
                per_seed_neural[sk]["arms"][arm]["transfer_summary_r8_vs_local_before"]["mean_recipient_transfer_gain"]
                for sk in seed_keys
            ]),
            "known_retention_delta_vs_r4": _aggregate_mean_std([
                per_seed_neural[sk]["arms"][arm]["transfer_summary_r8_vs_r4"]["mean_recipient_known_retention_delta"]
                for sk in seed_keys
            ]),
            "adaptation_delay_total_rounds": _aggregate_mean_std([
                per_seed_neural[sk]["arms"][arm]["adaptation_delay"]["total_adaptation_delay_rounds"]
                for sk in seed_keys
            ]),
            "adaptation_achieved_count": int(sum(
                1 for sk in seed_keys if per_seed_neural[sk]["arms"][arm]["adaptation_delay"]["achieved"]
            )),
        }
        for arm in ("fedavg_baseline", "fedavg_tuned")
    }

    source_local_summary = {
        "axis_local_r4_before_emerging_recall": _aggregate_mean_std([
            per_seed_neural[sk]["source_local_progression"]["axis_local_r4_before"]["emerging_recall"]
            for sk in seed_keys
        ]),
        "axis_local_r8_after_emerging_recall": _aggregate_mean_std([
            per_seed_neural[sk]["source_local_progression"]["axis_local_r8_after"]["emerging_recall"]
            for sk in seed_keys
        ]),
        "local_emerging_recall_gain": _aggregate_mean_std([
            per_seed_neural[sk]["source_local_progression"]["local_emerging_recall_gain"]
            for sk in seed_keys
        ]),
    }

    # Phase 5.4 Ablations & Error Analysis (strictly seed=42 on Test_Jun)
    abl_part = _run_feature_ablations(
        init_ckpt=init_ckpt, cfg=cfg,
        cent_r8_artifacts=canon_art["centralized_source_confirmed_ref"],
        fedavg_tuned_artifacts=canon_art["fedavg_tuned"],
        seed=canon_seed, max_fpr=max_fpr,
    )
    err_part = _run_error_analysis(caches, classical_res, seed42_neural)

    # Strip transient artifacts before JSON serialization
    classical_clean = {k: v for k, v in classical_res.items() if k != "_artifacts"}
    per_seed_clean = {
        sk: {k: v for k, v in sv.items() if k != "_canonical_artifacts"}
        for sk, sv in per_seed_neural.items()
    }

    total_runtime = round(float(time.perf_counter() - t_start), 3)
    test_prevalence = round(float(y_test_cent_pool.mean()), 6)
    test_results: dict[str, Any] = {
        "stage": "Stage 5 Phase 5.2 & 5.3",
        "scenario_id": str(cfg["scenario_id"]),
        "dataset_version": str(cfg["dataset_version"]),
        "evaluation_split": "test",
        "test_split_name": "Test_Jun",
        "threshold_calibration_split": "val",
        "threshold_policy": "select_threshold_for_max_fpr(Val_May, max_fpr=0.02) frozen and applied unchanged to Test_Jun",
        "config_source": rel_repo_path(config_json),
        "seeds": seeds,
        "canonical_seed": canon_seed,
        "max_fpr": max_fpr,
        "n_test_samples": int(len(y_test_cent_pool)),
        "n_test_positives": int((y_test_cent_pool == 1).sum()),
        "test_prevalence": test_prevalence,
        "baseline_prevalence": test_prevalence,
        "total_runtime_sec": total_runtime,
        "he_integration": he_hook,
        "ckks_integration": ckks_hook,
        "multi_seed_comparison": multi_rows,
        "comparison_table": canon_rows,
        "classical_baselines": classical_clean,
        "multi_seed_transfer_summary": multi_seed_transfer,
        "source_local_progression_summary": source_local_summary,
        "round_traces": round_traces,
        "bank_pattern_breakdown": bank_pattern_breakdown,
        "pr_curves": pr_curves,
        "per_seed": per_seed_clean,
    }

    ablation_results: dict[str, Any] = {
        "stage": "Stage 5 Phase 5.4",
        "scenario_id": str(cfg["scenario_id"]),
        "evaluation_split": "test",
        "test_split_name": "Test_Jun",
        "threshold_calibration_split": "val",
        "seed": canon_seed,
        "max_fpr": max_fpr,
        **abl_part,
        "error_analysis": err_part,
    }

    if test_results_json:
        _write_json(test_results_json, test_results)
    if ablations_json:
        _write_json(ablations_json, ablation_results)

    plot_paths = generate_stage5_plots(test_results, ablation_results, plots_dir=plots_dir)
    for key, svg_path in plot_paths.items():
        if not os.path.isfile(svg_path) or os.path.getsize(svg_path) == 0:
            raise RuntimeError(f"Generated SVG '{key}' missing or empty at '{svg_path}'.")
        ET.parse(svg_path)

    return test_results, ablation_results, plot_paths


def _print_eval_summary(
    test_results: dict[str, Any],
    ablation_results: dict[str, Any],
    plot_paths: dict[str, str],
) -> None:
    """
    Print a concise ASCII-safe summary of `Test_Jun` comparison metrics, ablations, errors, and plots.

    Use: Immediate CLI visibility into multi-seed `Test_Jun` performance and Phase 5.4 findings.
    How it works: Formats multi-seed `mean +/- std` rows (showing `N/A` if summary-only std is unavailable),
                  ablation deltas, `fedavg_tuned` FN/FP counts, and verified SVG plot paths.
    Concepts: Transparent empirical summary strictly matching serialized JSON outputs.
    Places used: `main()`.
    Output: Before: results & plot path dicts. After: formatted summary printed to stdout.
    """
    def _fmt_stat(stat: Optional[dict[str, Any]]) -> str:
        """
        Format a `{mean, std}` metric summary dict into `mean+/-std` (or `mean+/-N/A`).

        Use: Prevents formatting errors when summary-only multi-seed CKKS payloads mark `std: None`.
        How it works: Checks `stat` and `stat.get("std")`; formats float or `"N/A"`.
        Concepts: Defensive console presentation for partially summarized multi-seed inputs.
        Places used: `_print_eval_summary()`.
        Output: Before: optional stat dict. After: formatted ASCII metric string.
        """
        if not isinstance(stat, dict) or stat.get("mean") is None:
            return "N/A"
        std_v = stat.get("std")
        std_txt = f"{float(std_v):.4f}" if std_v is not None else "N/A"
        return f"{float(stat['mean']):.4f}+/-{std_txt}"

    print(
        f"=== Stage 5 Test_Jun Evaluation Complete | seeds={test_results['seeds']} "
        f"| threshold_split={test_results['threshold_calibration_split']} "
        f"| time={test_results['total_runtime_sec']:.2f}s ==="
    )
    print("\n--- Multi-Seed Comparison (Test_Jun, Val_May Frozen Thresholds) ---")
    for row in test_results["multi_seed_comparison"]:
        fpr = row["test_fpr"]
        print(
            f"  {row['arm_name']:32s} [{row['privacy_scope']:41s}] "
            f"AP={_fmt_stat(row['overall_ap'])} | "
            f"RecEmg={_fmt_stat(row['mean_recipient_emerging_recall'])} | "
            f"RecKnown={_fmt_stat(row['mean_recipient_known_macro_recall'])} | "
            f"PoolFPR={float(fpr['mean']):.4f}"
        )

    print("\n--- 7-Group Clean Retraining Ablations (R8 Ref, seed=42, Test_Jun) ---")
    for row in ablation_results["feature_ablation"]:
        print(
            f"  {row['group']:26s} dAP={row['delta_overall_ap']:+.4f} "
            f"dATO={row['delta_emerging_ato_recall']:+.4f} "
            f"dKnown={row['delta_known_macro_recall']:+.4f} FPR={row['test_fpr']:.4f}"
        )

    ea = ablation_results["error_analysis"]
    print(
        f"\n--- Error Analysis (fedavg_tuned, seed=42) ---\n"
        f"  Total TP={ea['models']['fedavg_tuned']['total_tp']} "
        f"FP={ea['models']['fedavg_tuned']['total_fp']} "
        f"FN={ea['models']['fedavg_tuned']['total_fn']} "
        f"TN={ea['models']['fedavg_tuned']['total_tn']}"
    )
    he_inf = test_results.get("he_integration", {})
    print(
        f"  HE Hook Status:  {he_inf.get('active_scheme', 'BFV')}={he_inf.get('status', 'N/A')} "
        f"(Legacy CKKS={test_results['ckks_integration']['status']})"
    )
    print(f"  SVG Plots Verified: {len(plot_paths)} files in {os.path.dirname(next(iter(plot_paths.values())))}")


def main(argv: Optional[Sequence[str]] = None) -> None:
    """
    Parse CLI arguments and run Stage 5 Phases 5.2, 5.3, and 5.4 evaluation end-to-end.

    Use: CLI entrypoint for `.venv\\Scripts\\python.exe -m src.fraud_ml.experiments.run_stage5_evaluation`.
    How it works: Parses frozen config path, output JSON/plot paths, optional `--bfv-json` / `--he-json`
                  / `--he-scheme` / legacy `--ckks-json`, and CPU thread count, executes
                  `run_stage5_evaluation()`, and prints summary tables.
    Concepts: Reproducible frozen-config Stage 5 held-out evaluation CLI supporting BFV and legacy CKKS.
    Places used: `__main__` block.
    Output: Before: optional CLI flags. After: JSON & SVG deliverables on disk + stdout summary.
    """
    parser = argparse.ArgumentParser(description="FedShield Stage 5 Phase 5.2-5.4 Test_Jun Evaluation")
    parser.add_argument("--config-json", default=DEFAULT_CONFIG_JSON)
    parser.add_argument("--test-results-json", default=DEFAULT_TEST_RESULTS_JSON)
    parser.add_argument("--ablations-json", default=DEFAULT_ABLATIONS_JSON)
    parser.add_argument("--plots-dir", default=DEFAULT_PLOTS_DIR)
    parser.add_argument("--bfv-json", default=None, help="Optional Person 2 BFV Test_Jun evaluation JSON")
    parser.add_argument("--he-json", default=None, help="Optional scheme-agnostic Person 2 HE evaluation JSON")
    parser.add_argument("--he-scheme", default="auto", choices=("auto", "bfv", "ckks"), help="HE scheme label (default auto)")
    parser.add_argument("--ckks-json", default=None, help="Legacy alias for Person 2 CKKS Test_Jun evaluation JSON")
    parser.add_argument("--torch-threads", type=int, default=2)
    args = parser.parse_args(argv)

    test_res, abl_res, plots = run_stage5_evaluation(
        config_json=args.config_json,
        test_results_json=args.test_results_json,
        ablations_json=args.ablations_json,
        plots_dir=args.plots_dir,
        ckks_json=args.ckks_json,
        torch_threads=args.torch_threads,
        bfv_json=args.bfv_json,
        he_json=args.he_json,
        he_scheme=args.he_scheme,
    )
    _print_eval_summary(test_res, abl_res, plots)


if __name__ == "__main__":
    main()
