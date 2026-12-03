"""
run_stage5_tuning.py — Stage 5 Phase 5.1 validation-only tuning for FedShield.

What this file does:
    Executes strictly validation-only (`Val_May`, `include_test=False`) tuning across:
      1. Part A — 9-candidate Federated Learning sweep (`R1..R8` from `initial_mlp_v1.pt`
         on `emerging_ato_v1` `seed=42`) evaluating sample-weighted FedAvg, equal-client
         weighting, post-confirmation source-boosted weighting (CKKS-compatible linear scalars),
         FedProx proximal regularization (`Li et al., MLSys 2020`), learning rate, local epochs,
         and positive-class weight cap under a pre-registered `Val_May` forgetting & FPR gate.
      2. Part B — 5-config `Centralized R8 source-confirmed` MLP tuning (plus `Axis R8` local
         diagnostic) and validation confirmation checks for XGBoost, LogisticRegression, and
         RandomForest on centralized `Val_May`.

Overall design:
    Reuses frozen Stage 2-4 loaders, `fl_helpers` (`fit_federated_r1_preprocessor`,
    `load_round_datasets`, `run_fedprox_fl_rounds`, `prepare_scaled_scopes`,
    `train_dataset_epochs_prox`, `compute_round_weights`), `FedShieldMLP`,
    `select_threshold_for_max_fpr(max_fpr=0.02)`, `evaluate_scope_with_patterns`,
    `compute_cross_bank_transfer_summary`, and `compute_adaptation_delay`. Caches `seed=42`
    round datasets and pre-scaled `Val_May` tensors once in RAM so the full sweep runs fast on
    CPU while matching Stage 4 training semantics bit-for-bit.

Elements:
    FL_CANDIDATES, MLP_REFERENCE_CANDIDATES, XGBOOST_CANDIDATES, LOGREG_CANDIDATES,
    run_stage5_tuning, main.

Final output:
    `evaluation/results/stage5_tuning_log.json` and `configs/stage5_final_config.json`.
"""

import argparse
import os
import time
from typing import Any, Optional, Sequence

import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier

from src.fraud_ml.data.preprocessing import CausalPreprocessor
from src.fraud_ml.data.splits import load_centralized_split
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
from src.fraud_ml.experiments.fl_helpers import (
    compute_round_weights as _compute_round_weights,
    fit_federated_r1_preprocessor,
    load_round_datasets,
    prepare_scaled_scopes as _prepare_scaled_val_scopes,
    rel_repo_path,
    run_fedprox_fl_rounds,
    train_dataset_epochs_prox as _train_dataset_epochs_prox,
)
from src.fraud_ml.experiments.run_stage4_protocol import (
    ALL_BANKS,
    DEFAULT_INIT_CKPT,
    DEFAULT_SCENARIO_DIR,
    DEFAULT_V2_DIR,
    _load_pooled_val_caches,
    _read_json,
    _resolve_manifest_path,
    _summarize_round_entry,
    _write_json,
)
from src.fraud_ml.models.baselines import compute_scale_pos_weight
from src.fraud_ml.models.mlp import FedShieldMLP
from src.fraud_ml.scenarios.emerging import load_round_bank_split

_ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
DEFAULT_TUNING_LOG_JSON = os.path.join(_ROOT, "evaluation", "results", "stage5_tuning_log.json")
DEFAULT_FINAL_CONFIG_JSON = os.path.join(_ROOT, "configs", "stage5_final_config.json")

CANONICAL_TUNING_SEED: int = 42
STAGE5_EVAL_SEEDS: tuple[int, ...] = (42, 43, 44)
MAX_FPR_BUDGET: float = 0.02
KNOWN_RETENTION_LIMIT: float = -0.05
BATCH_SIZE: int = 256
WEIGHT_DECAY: float = 1e-4

FL_CANDIDATES: tuple[dict[str, Any], ...] = (
    {
        "trial_name": "baseline_fedavg",
        "weighting_mode": "sample",
        "source_boost_factor": 1.0,
        "fedprox_mu": 0.0,
        "lr": 1e-3,
        "local_epochs": 2,
        "max_pos_weight": 50.0,
    },
    {
        "trial_name": "sample_fedavg_lr2e3_ep4",
        "weighting_mode": "sample",
        "source_boost_factor": 1.0,
        "fedprox_mu": 0.0,
        "lr": 2e-3,
        "local_epochs": 4,
        "max_pos_weight": 50.0,
    },
    {
        "trial_name": "sample_fedprox_mu05",
        "weighting_mode": "sample",
        "source_boost_factor": 1.0,
        "fedprox_mu": 0.05,
        "lr": 1e-3,
        "local_epochs": 4,
        "max_pos_weight": 50.0,
    },
    {
        "trial_name": "equal_client_fedavg",
        "weighting_mode": "equal",
        "source_boost_factor": 1.0,
        "fedprox_mu": 0.0,
        "lr": 1e-3,
        "local_epochs": 3,
        "max_pos_weight": 50.0,
    },
    {
        "trial_name": "equal_client_fedprox",
        "weighting_mode": "equal",
        "source_boost_factor": 1.0,
        "fedprox_mu": 0.05,
        "lr": 1e-3,
        "local_epochs": 4,
        "max_pos_weight": 50.0,
    },
    {
        "trial_name": "equal_client_pw75_ep4",
        "weighting_mode": "equal",
        "source_boost_factor": 1.0,
        "fedprox_mu": 0.01,
        "lr": 2e-3,
        "local_epochs": 4,
        "max_pos_weight": 75.0,
    },
    {
        "trial_name": "source_boost2x_fedprox",
        "weighting_mode": "source_boost",
        "source_boost_factor": 2.0,
        "fedprox_mu": 0.01,
        "lr": 1e-3,
        "local_epochs": 3,
        "max_pos_weight": 50.0,
    },
    {
        "trial_name": "source_boost4x_fedprox",
        "weighting_mode": "source_boost",
        "source_boost_factor": 4.0,
        "fedprox_mu": 0.01,
        "lr": 1e-3,
        "local_epochs": 3,
        "max_pos_weight": 50.0,
    },
    {
        "trial_name": "source_boost8x_fedprox",
        "weighting_mode": "source_boost",
        "source_boost_factor": 8.0,
        "fedprox_mu": 0.01,
        "lr": 1e-3,
        "local_epochs": 3,
        "max_pos_weight": 50.0,
    },
)

MLP_REFERENCE_CANDIDATES: tuple[dict[str, Any], ...] = (
    {"trial_name": "mlp_ep12_lr1e3_pw50", "epochs": 12, "lr": 1e-3, "max_pos_weight": 50.0},
    {"trial_name": "mlp_ep10_lr1e3_pw25", "epochs": 10, "lr": 1e-3, "max_pos_weight": 25.0},
    {"trial_name": "mlp_ep15_lr1e3_pw50", "epochs": 15, "lr": 1e-3, "max_pos_weight": 50.0},
    {"trial_name": "mlp_ep15_lr2e3_pw50", "epochs": 15, "lr": 2e-3, "max_pos_weight": 50.0},
    {"trial_name": "mlp_ep20_lr2e3_pw25", "epochs": 20, "lr": 2e-3, "max_pos_weight": 25.0},
)

XGBOOST_CANDIDATES: tuple[dict[str, Any], ...] = (
    {"trial_name": "xgb_d5_lr005", "n_estimators": 200, "max_depth": 5, "learning_rate": 0.05},
    {"trial_name": "xgb_d4_lr005", "n_estimators": 200, "max_depth": 4, "learning_rate": 0.05},
    {"trial_name": "xgb_d4_lr010", "n_estimators": 200, "max_depth": 4, "learning_rate": 0.10},
    {"trial_name": "xgb_d5_lr010", "n_estimators": 200, "max_depth": 5, "learning_rate": 0.10},
)

LOGREG_CANDIDATES: tuple[dict[str, Any], ...] = (
    {"trial_name": "lr_c1_0", "C": 1.0, "class_weight": "balanced", "max_iter": 1000},
    {"trial_name": "lr_c0_1", "C": 0.1, "class_weight": "balanced", "max_iter": 1000},
)

RF_CONFIRMED_CANDIDATE: dict[str, Any] = {
    "trial_name": "rf_d12_n200",
    "n_estimators": 200,
    "max_depth": 12,
    "class_weight": "balanced",
    "n_jobs": -1,
}


@torch.no_grad()
def _evaluate_prescaled_scope(
    model: FedShieldMLP,
    x_tensor: torch.Tensor,
    y_true: np.ndarray,
    meta_df: pd.DataFrame,
    max_fpr: float = MAX_FPR_BUDGET,
) -> dict[str, Any]:
    """
    Score a pre-scaled `Val_May` tensor, calibrate threshold at `max_fpr`, and compute metrics.

    Use: Fast shared `Val_May` evaluator preserving exact `select_threshold_for_max_fpr` and
         `evaluate_scope_with_patterns` behavior from Stage 4.
    How it works: Runs `model.eval()` forward pass on `x_tensor`, applies sigmoid, calibrates
                  threshold strictly on `(y_true, probs)` at `max_fpr`, and evaluates patterns.
    Concepts: Validation-only fixed-FPR calibration and emerging-vs-known stratification.
    Places used: `_evaluate_prescaled_banks()`, `_tune_reference_mlps()`.
    Output: Before: model & pre-scaled `Val_May` tuple. After: `evaluate_scope_with_patterns` dict.
    """
    model.eval()
    probs = torch.sigmoid(model(x_tensor)).squeeze(-1).cpu().numpy().astype(np.float64)
    thr_info = select_threshold_for_max_fpr(y_true, probs, max_fpr=float(max_fpr))
    res = evaluate_scope_with_patterns(
        y_true=y_true,
        y_prob=probs,
        meta_df=meta_df,
        threshold=float(thr_info["threshold"]),
        target_pattern=EMERGING_PATTERN,
        known_patterns=KNOWN_PATTERNS,
    )
    res["threshold_selection"] = {k: float(v) for k, v in thr_info.items()}
    return res


def _evaluate_prescaled_banks(
    model: FedShieldMLP,
    prescaled_val: dict[str, tuple[torch.Tensor, np.ndarray, pd.DataFrame]],
    banks: Sequence[str] = ALL_BANKS,
    max_fpr: float = MAX_FPR_BUDGET,
) -> dict[str, dict[str, Any]]:
    """
    Evaluate `FedShieldMLP` across all banks using pre-scaled `Val_May` tensors.

    Use: Produces per-round `by_bank` dictionaries cleanly across `R1..R8`.
    How it works: Calls `_evaluate_prescaled_scope` for each bank in `banks`.
    Concepts: Multi-silo `Val_May` validation without touching held-out June data.
    Places used: `_run_fl_candidate()`, `_tune_reference_mlps()`.
    Output: Before: model & pre-scaled cache. After: `{bank_id: evaluate_scope_with_patterns dict}`.
    """
    return {
        bank: _evaluate_prescaled_scope(
            model=model,
            x_tensor=prescaled_val[bank][0],
            y_true=prescaled_val[bank][1],
            meta_df=prescaled_val[bank][2],
            max_fpr=max_fpr,
        )
        for bank in banks
    }


def _build_fl_cache(
    v2_dir: str,
    scenario_dir: str,
    bank_val_cache: dict[str, tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]],
    seed: int = CANONICAL_TUNING_SEED,
) -> dict[str, Any]:
    """
    Preload `seed=42` manifest, federated `R1` scaler, `40` round datasets, and scaled `Val_May`.

    Use: Loads `load_round_bank_split` into `BankTransactionDataset` once across all 9 FL candidates
         so tuning runs rapidly on CPU with zero repeated parquet reads or DataLoader wrappers.
    How it works: Resolves `round_manifests_seed_{seed}.json`, computes `R1` stats via
                  `fit_federated_r1_preprocessor`, loads `(R1..R8, ALL_BANKS)` datasets via
                  `load_round_datasets` (`include_test=False` inside), and pre-scales `Val_May`.
    Concepts: Single-pass dataset caching with strict `Val_May`-only evaluation.
    Places used: `run_stage5_tuning()`.
    Output: Before: dataset/scenario paths & `Val_May` cache. After: dict with manifest, scaler, datasets.
    """
    manifest_path = _resolve_manifest_path(scenario_dir, seed)
    manifest_dict = _read_json(manifest_path)

    fed_prep = fit_federated_r1_preprocessor(v2_dir, manifest_dict)
    round_datasets = load_round_datasets(manifest_dict, v2_dir, fed_prep)
    prescaled_val = _prepare_scaled_val_scopes(fed_prep, bank_val_cache)
    return {
        "seed": int(seed),
        "manifest_path": rel_repo_path(manifest_path),
        "manifest_dict": manifest_dict,
        "fed_prep": fed_prep,
        "round_datasets": round_datasets,
        "prescaled_val": prescaled_val,
    }


def _compute_fl_composite_score(r8_entry: dict[str, Any]) -> float:
    """
    Compute the pre-registered Stage 5 `Val_May` composite selection score at round `R8`.

    Use: Ranks FL mitigation candidates uniformly on recipient emerging recall, worst-bank floor,
         known-pattern retention, and overall AP without touching held-out June data.
    How it works: Applies `0.45*mean_emg + 0.25*worst_emg + 0.15*known_macro + 0.15*mean_ap`.
    Concepts: Multi-objective validation gating balancing transfer, equity, and stability.
    Places used: `_run_fl_candidate()`.
    Output: Before: R8 summary entry dict. After: scalar composite score float.
    """
    return float(
        0.45 * float(r8_entry["mean_recipient_emerging_recall"])
        + 0.25 * float(r8_entry["worst_recipient_emerging_recall"])
        + 0.15 * float(r8_entry["mean_recipient_known_macro_recall"])
        + 0.15 * float(r8_entry["mean_recipient_ap"])
    )


def _compact_round_entry(entry: dict[str, Any]) -> dict[str, Any]:
    """
    Strip heavy per-bank nested payloads from a round trace entry for compact tuning logs.

    Use: Keeps `evaluation/results/stage5_tuning_log.json` concise and easy to inspect while
         preserving full round trajectories and per-round `Axis` aggregation weights.
    How it works: Extracts scalar round metrics and `Axis` weight/ATO count from `entry`.
    Concepts: Structured experiment logging without JSON bloat.
    Places used: `_run_fl_candidate()`.
    Output: Before: full `_summarize_round_entry` dict. After: compact round summary dict.
    """
    ax_stats = entry["client_stats"][SOURCE_BANK]
    return {
        "round_id": entry["round_id"],
        "cutoff": entry["cutoff"],
        "axis_weight": float(ax_stats["aggregation_weight"]),
        "axis_ato_rows": int(ax_stats["emerging_ato_rows"]),
        "source_emerging_recall": round(float(entry["source_emerging_recall"]), 6),
        "source_emerging_ap": round(float(entry["source_emerging_ap"]), 6),
        "mean_recipient_emerging_recall": round(float(entry["mean_recipient_emerging_recall"]), 6),
        "worst_recipient_emerging_recall": round(float(entry["worst_recipient_emerging_recall"]), 6),
        "mean_recipient_emerging_ap": round(float(entry["mean_recipient_emerging_ap"]), 6),
        "mean_recipient_known_macro_recall": round(float(entry["mean_recipient_known_macro_recall"]), 6),
        "mean_recipient_ap": round(float(entry["mean_recipient_ap"]), 6),
        "mean_recipient_fpr": round(float(entry["mean_recipient_fpr"]), 6),
    }


def _run_fl_candidate(
    candidate: dict[str, Any],
    fl_cache: dict[str, Any],
    init_ckpt: str,
    batch_size: int = BATCH_SIZE,
    weight_decay: float = WEIGHT_DECAY,
    max_fpr: float = MAX_FPR_BUDGET,
) -> dict[str, Any]:
    """
    Execute one 8-round FL candidate trial on cached `seed=42` manifests and evaluate on `Val_May`.

    Use: Shared runner for all 9 FL candidates covering sample/equal/source-boosted aggregation
         and FedProx regularization under identical initialization and validation calibration.
    How it works: Loads `initial_mlp_v1.pt`, runs `R1..R8` client updates via
                  `_train_dataset_epochs_prox`, aggregates parameters using `_compute_round_weights`,
                  evaluates `Val_May` across all 8 rounds, computes `R8 vs R4` and `R8 vs R3` transfer
                  summaries + `compute_adaptation_delay`, checks guardrails, and scores composite.
    Concepts: Uniform FL mitigation benchmarking from frozen Stage 3 initialization.
    Places used: `run_stage5_tuning()`.
    Output: Before: candidate config & FL cache. After: full trial result dict.
    """
    t0 = time.perf_counter()
    seed = int(fl_cache["seed"])
    manifest_dict = fl_cache["manifest_dict"]
    round_datasets = fl_cache["round_datasets"]
    prescaled_val = fl_cache["prescaled_val"]

    weighting_mode = str(candidate["weighting_mode"])
    source_boost = float(candidate["source_boost_factor"])
    fedprox_mu = float(candidate["fedprox_mu"])
    lr = float(candidate["lr"])
    local_epochs = int(candidate["local_epochs"])
    max_pos_weight = float(candidate["max_pos_weight"])

    round_trace: list[dict[str, Any]] = []

    def _on_round(
        rid: str,
        round_meta: dict[str, Any],
        global_model: FedShieldMLP,
        client_meta: dict[str, dict[str, Any]],
    ) -> None:
        """
        Evaluate aggregated round weights on `Val_May` and append a summarized trace entry.

        Use: Per-round evaluation callback passed into `run_fedprox_fl_rounds` during tuning.
        How it works: Scores `global_model` against pre-scaled `Val_May` bank tensors and appends
                      `_summarize_round_entry(rid, round_meta, round_eval, client_meta)`.
        Concepts: Leakage-free round-by-round validation monitoring.
        Places used: `_run_fl_candidate()`.
        Output: Before: round ID, metadata, model, client stats. After: `round_trace` updated in place.
        """
        round_eval = _evaluate_prescaled_banks(global_model, prescaled_val, banks=ALL_BANKS, max_fpr=max_fpr)
        round_trace.append(_summarize_round_entry(rid, round_meta, round_eval, client_meta))

    run_fedprox_fl_rounds(
        manifest_dict=manifest_dict,
        round_datasets=round_datasets,
        init_ckpt=init_ckpt,
        fl_cfg=candidate,
        seed=seed,
        batch_size=batch_size,
        weight_decay=weight_decay,
        round_callback=_on_round,
        weight_fn=_compute_round_weights,
    )

    trace_by_id = {item["round_id"]: item for item in round_trace}
    r4_entry = trace_by_id["R4"]
    r8_entry = trace_by_id["R8"]

    transfer_vs_r4 = compute_cross_bank_transfer_summary(
        before_by_bank=r4_entry["by_bank"],
        after_by_bank=r8_entry["by_bank"],
        source_bank=SOURCE_BANK,
        recipient_banks=RECIPIENT_BANKS,
    )
    transfer_vs_r3 = compute_cross_bank_transfer_summary(
        before_by_bank=trace_by_id["R3"]["by_bank"],
        after_by_bank=r8_entry["by_bank"],
        source_bank=SOURCE_BANK,
        recipient_banks=RECIPIENT_BANKS,
    )
    adaptation_delay = compute_adaptation_delay(
        round_trace=round_trace,
        occurrence_round="R4",
        release_round="R5",
        threshold_gain=0.05,
        recipient_banks=RECIPIENT_BANKS,
    )

    forgetting_banks = [
        bank for bank, info in transfer_vs_r4["per_recipient_bank"].items() if info["forgetting_detected"]
    ]
    mean_known_delta = float(transfer_vs_r4["mean_recipient_known_retention_delta"])
    mean_fpr_r8 = float(r8_entry["mean_recipient_fpr"])
    mean_known_pass = bool(round(mean_known_delta, 12) >= KNOWN_RETENTION_LIMIT)
    mean_fpr_pass = bool(round(mean_fpr_r8, 12) <= float(max_fpr))
    strict_pass = bool((not transfer_vs_r4["any_forgetting_detected"]) and mean_fpr_pass)
    mean_guardrail_pass = bool(mean_known_pass and mean_fpr_pass)
    composite_score = _compute_fl_composite_score(r8_entry)

    return {
        "trial_name": str(candidate["trial_name"]),
        "category": "source_boosted_fl" if weighting_mode == "source_boost" else "unboosted_fl",
        "hyperparameters": {
            "weighting_mode": weighting_mode,
            "source_boost_factor": source_boost,
            "fedprox_mu": fedprox_mu,
            "lr": lr,
            "local_epochs": local_epochs,
            "max_pos_weight": max_pos_weight,
            "batch_size": int(batch_size),
            "weight_decay": float(weight_decay),
        },
        "runtime_sec": round(float(time.perf_counter() - t0), 3),
        "r4_metrics": {
            "source_emerging_recall": round(float(r4_entry["source_emerging_recall"]), 6),
            "mean_recipient_emerging_recall": round(float(r4_entry["mean_recipient_emerging_recall"]), 6),
            "worst_recipient_emerging_recall": round(float(r4_entry["worst_recipient_emerging_recall"]), 6),
            "mean_recipient_emerging_ap": round(float(r4_entry["mean_recipient_emerging_ap"]), 6),
            "mean_recipient_known_macro_recall": round(float(r4_entry["mean_recipient_known_macro_recall"]), 6),
            "mean_recipient_ap": round(float(r4_entry["mean_recipient_ap"]), 6),
            "mean_recipient_fpr": round(float(r4_entry["mean_recipient_fpr"]), 6),
            "axis_aggregation_weight": float(r4_entry["client_stats"][SOURCE_BANK]["aggregation_weight"]),
        },
        "r8_metrics": {
            "source_emerging_recall": round(float(r8_entry["source_emerging_recall"]), 6),
            "source_emerging_ap": round(float(r8_entry["source_emerging_ap"]), 6),
            "mean_recipient_emerging_recall": round(float(r8_entry["mean_recipient_emerging_recall"]), 6),
            "worst_recipient_emerging_recall": round(float(r8_entry["worst_recipient_emerging_recall"]), 6),
            "worst_recipient_bank": transfer_vs_r4["worst_recipient_bank_after"],
            "mean_recipient_emerging_ap": round(float(r8_entry["mean_recipient_emerging_ap"]), 6),
            "mean_recipient_emerging_recall_at_2pct_fpr": round(
                float(r8_entry["mean_recipient_emerging_recall_at_2pct_fpr"]), 6
            ),
            "mean_recipient_transfer_gain": round(float(transfer_vs_r4["mean_recipient_transfer_gain"]), 6),
            "mean_recipient_transfer_gain_vs_r4": round(float(transfer_vs_r4["mean_recipient_transfer_gain"]), 6),
            "mean_recipient_transfer_gain_vs_r3": round(float(transfer_vs_r3["mean_recipient_transfer_gain"]), 6),
            "mean_recipient_known_macro_recall": round(float(r8_entry["mean_recipient_known_macro_recall"]), 6),
            "mean_recipient_known_retention_delta_vs_r4": round(mean_known_delta, 6),
            "worst_recipient_known_retention_delta_vs_r4": round(
                float(transfer_vs_r4["worst_recipient_known_retention_delta"]), 6
            ),
            "mean_recipient_ap": round(float(r8_entry["mean_recipient_ap"]), 6),
            "mean_recipient_fpr": round(mean_fpr_r8, 6),
            "axis_aggregation_weight": float(r8_entry["client_stats"][SOURCE_BANK]["aggregation_weight"]),
            "per_recipient_bank": transfer_vs_r4["per_recipient_bank"],
        },
        "adaptation_delay": {k: v for k, v in adaptation_delay.items() if k != "per_round_trajectory"},
        "guardrail": {
            "any_forgetting_detected_vs_r4": bool(transfer_vs_r4["any_forgetting_detected"]),
            "forgetting_banks_vs_r4": forgetting_banks,
            "mean_known_retention_delta_vs_r4": round(mean_known_delta, 6),
            "mean_known_retention_pass": mean_known_pass,
            "mean_fpr_pass": mean_fpr_pass,
            "strict_per_bank_pass": strict_pass,
            "mean_guardrail_pass": mean_guardrail_pass,
        },
        "val_composite_score": round(composite_score, 6),
        "round_trace_compact": [_compact_round_entry(item) for item in round_trace],
    }


def _select_fl_winner(trials: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """
    Select the best FL trial strictly under the pre-registered `Val_May` guardrail and composite score.

    Use: Applies identical deterministic selection logic to both the full 9-trial pool
         (`fedavg_tuned`) and the unboosted subset (`best_unboosted_fl`).
    How it works: Prefers trials passing `strict_per_bank_pass` (no bank forgets > 0.05 vs R4
                  and mean FPR <= 0.02); falls back to `mean_guardrail_pass` (mean known retention
                  >= -0.05 and mean FPR <= 0.02) if none pass strictly per-bank, flagging any
                  per-bank forgetting explicitly, and picks max `val_composite_score`.
    Concepts: Pre-registered validation gating preventing post-hoc metric shopping.
    Places used: `run_stage5_tuning()`.
    Output: Before: list of FL trial dicts. After: selection summary dict with chosen trial.
    """
    strict_pool = [t for t in trials if t["guardrail"]["strict_per_bank_pass"]]
    mean_pool = [t for t in trials if t["guardrail"]["mean_guardrail_pass"]]

    if strict_pool:
        pool = strict_pool
        gate_mode = "strict_per_bank_and_fpr_pass"
    elif mean_pool:
        pool = mean_pool
        gate_mode = "mean_safe_fallback_with_per_bank_forgetting_flagged"
    else:
        pool = list(trials)
        gate_mode = "unconstrained_fallback_guardrail_failed"

    winner = max(
        pool,
        key=lambda t: (
            float(t["val_composite_score"]),
            float(t["r8_metrics"]["mean_recipient_emerging_recall"]),
            float(t["r8_metrics"]["mean_recipient_ap"]),
        ),
    )
    return {
        "trial_name": winner["trial_name"],
        "selection_gate_mode": gate_mode,
        "val_composite_score": winner["val_composite_score"],
        "strict_per_bank_pass": winner["guardrail"]["strict_per_bank_pass"],
        "mean_guardrail_pass": winner["guardrail"]["mean_guardrail_pass"],
        "forgetting_banks_vs_r4": winner["guardrail"]["forgetting_banks_vs_r4"],
        "hyperparameters": winner["hyperparameters"],
        "r8_metrics_summary": {k: v for k, v in winner["r8_metrics"].items() if k != "per_recipient_bank"},
        "adaptation_delay": winner["adaptation_delay"],
    }


def _tune_reference_mlps(
    v2_dir: str,
    fl_cache: dict[str, Any],
    bank_val_cache: dict[str, tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]],
    bank_val_pooled: tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame],
    init_ckpt: str,
    batch_size: int = BATCH_SIZE,
    weight_decay: float = WEIGHT_DECAY,
    max_fpr: float = MAX_FPR_BUDGET,
) -> dict[str, Any]:
    """
    Tune `(epochs, lr, max_pos_weight)` for reference MLPs strictly on `Val_May`.

    Use: Ensures `centralized_source_confirmed_ref`, `centralized_pooled_ref`, and local-only
         reference MLPs are fairly tuned on `Val_May` under the same contract as FL models.
    How it works: Builds the pooled `R8` confirmed training split and `Axis R8` local split from
                  `fl_cache["manifest_dict"]`, pre-scales `Val_May`, runs all 5 configs in
                  `MLP_REFERENCE_CANDIDATES`, and picks the winner maximizing
                  `0.50 * pooled_val_ap + 0.50 * pooled_val_emerging_recall` under `fpr <= 0.02`.
    Concepts: Fair hyperparameter parity between non-private reference MLPs and FL models.
    Places used: `run_stage5_tuning()`.
    Output: Before: dataset & manifest caches. After: dict of MLP trials and selected `mlp_reference`.
    """
    manifest_dict = fl_cache["manifest_dict"]
    seed = int(fl_cache["seed"])

    r8_x_parts: list[pd.DataFrame] = []
    r8_y_parts: list[pd.DataFrame] = []
    for bank in ALL_BANKS:
        bx, by, _ = load_round_bank_split(manifest_dict, v2_dir, bank, "R8")
        r8_x_parts.append(bx)
        r8_y_parts.append(by)
    x_r8_pooled = pd.concat(r8_x_parts, ignore_index=True)
    y_r8_pooled = pd.concat(r8_y_parts, ignore_index=True)

    cent_prep = CausalPreprocessor().fit(x_r8_pooled)
    cent_ds = BankTransactionDataset(
        cent_prep.transform(x_r8_pooled, dtype=np.float32),
        y_r8_pooled["label"].to_numpy(dtype=np.float32),
    )
    cent_val_by_bank = _prepare_scaled_val_scopes(cent_prep, bank_val_cache)
    cent_val_pooled = _prepare_scaled_val_scopes(cent_prep, {"pooled": bank_val_pooled})["pooled"]

    ax_x8, ax_y8, _ = load_round_bank_split(manifest_dict, v2_dir, SOURCE_BANK, "R8")
    ax_prep = CausalPreprocessor().fit(ax_x8)
    ax_ds = BankTransactionDataset(
        ax_prep.transform(ax_x8, dtype=np.float32),
        ax_y8["label"].to_numpy(dtype=np.float32),
    )
    ax_val = _prepare_scaled_val_scopes(ax_prep, {SOURCE_BANK: bank_val_cache[SOURCE_BANK]})[SOURCE_BANK]

    trials: list[dict[str, Any]] = []
    for cfg in MLP_REFERENCE_CANDIDATES:
        t0 = time.perf_counter()
        epochs = int(cfg["epochs"])
        lr = float(cfg["lr"])
        max_pw = float(cfg["max_pos_weight"])

        cent_pw = compute_pos_weight(cent_ds.y, max_weight=max_pw)
        cent_model = FedShieldMLP.load_checkpoint(init_ckpt, map_location="cpu")
        _train_dataset_epochs_prox(
            model=cent_model,
            dataset=cent_ds,
            pos_weight=cent_pw,
            epochs=epochs,
            lr=lr,
            weight_decay=weight_decay,
            batch_size=batch_size,
            seed=seed * 100 + 501,
            fedprox_mu=0.0,
        )
        pooled_eval = _evaluate_prescaled_scope(cent_model, *cent_val_pooled, max_fpr=max_fpr)
        by_bank_eval = _evaluate_prescaled_banks(cent_model, cent_val_by_bank, banks=ALL_BANKS, max_fpr=max_fpr)

        rec_emg = [by_bank_eval[b]["emerging"]["recall_at_op"] for b in RECIPIENT_BANKS]
        rec_ap = [by_bank_eval[b]["overall"]["average_precision"] for b in RECIPIENT_BANKS]
        rec_known = [by_bank_eval[b]["known"]["known_macro_recall"] for b in RECIPIENT_BANKS]

        ax_pw = compute_pos_weight(ax_ds.y, max_weight=max_pw)
        ax_model = FedShieldMLP.load_checkpoint(init_ckpt, map_location="cpu")
        _train_dataset_epochs_prox(
            model=ax_model,
            dataset=ax_ds,
            pos_weight=ax_pw,
            epochs=epochs,
            lr=lr,
            weight_decay=weight_decay,
            batch_size=batch_size,
            seed=seed * 100 + 99,
            fedprox_mu=0.0,
        )
        ax_eval = _evaluate_prescaled_scope(ax_model, *ax_val, max_fpr=max_fpr)

        pooled_ap = float(pooled_eval["overall"]["average_precision"])
        pooled_emg_rec = float(pooled_eval["emerging"]["recall_at_op"])
        pooled_fpr = float(pooled_eval["overall"]["fpr"])
        sel_score = 0.50 * pooled_ap + 0.50 * pooled_emg_rec

        trials.append(
            {
                "trial_name": str(cfg["trial_name"]),
                "hyperparameters": {
                    "epochs": epochs,
                    "lr": lr,
                    "max_pos_weight": max_pw,
                    "batch_size": int(batch_size),
                    "weight_decay": float(weight_decay),
                },
                "runtime_sec": round(float(time.perf_counter() - t0), 3),
                "centralized_r8_confirmed_val": {
                    "pooled_ap": round(pooled_ap, 6),
                    "pooled_roc_auc": round(float(pooled_eval["overall"]["roc_auc"]), 6),
                    "pooled_recall": round(float(pooled_eval["overall"]["recall"]), 6),
                    "pooled_fpr": round(pooled_fpr, 6),
                    "pooled_emerging_recall": round(pooled_emg_rec, 6),
                    "pooled_emerging_ap": round(float(pooled_eval["emerging"]["emerging_ap"]), 6),
                    "pooled_known_macro_recall": round(float(pooled_eval["known"]["known_macro_recall"]), 6),
                    "mean_recipient_emerging_recall": round(float(np.mean(rec_emg)), 6),
                    "worst_recipient_emerging_recall": round(float(min(rec_emg)), 6),
                    "mean_recipient_ap": round(float(np.mean(rec_ap)), 6),
                    "mean_recipient_known_macro_recall": round(float(np.mean(rec_known)), 6),
                },
                "axis_r8_local_val": {
                    "overall_ap": round(float(ax_eval["overall"]["average_precision"]), 6),
                    "emerging_recall": round(float(ax_eval["emerging"]["recall_at_op"]), 6),
                    "emerging_ap": round(float(ax_eval["emerging"]["emerging_ap"]), 6),
                    "known_macro_recall": round(float(ax_eval["known"]["known_macro_recall"]), 6),
                    "fpr": round(float(ax_eval["overall"]["fpr"]), 6),
                },
                "fpr_guardrail_pass": bool(round(pooled_fpr, 12) <= float(max_fpr)),
                "val_selection_score": round(float(sel_score), 6),
            }
        )

    valid = [t for t in trials if t["fpr_guardrail_pass"]] or trials
    winner = max(
        valid,
        key=lambda t: (
            float(t["val_selection_score"]),
            float(t["centralized_r8_confirmed_val"]["mean_recipient_emerging_recall"]),
        ),
    )
    return {
        "selection_formula": "0.50 * pooled_val_ap + 0.50 * pooled_val_emerging_recall (fpr <= 0.02)",
        "trials": trials,
        "selected": {
            "trial_name": winner["trial_name"],
            "hyperparameters": winner["hyperparameters"],
            "val_selection_score": winner["val_selection_score"],
            "centralized_r8_confirmed_val": winner["centralized_r8_confirmed_val"],
            "axis_r8_local_val": winner["axis_r8_local_val"],
        },
    }


def _tune_classical_baselines(
    v2_dir: str,
    seed: int = CANONICAL_TUNING_SEED,
    max_fpr: float = MAX_FPR_BUDGET,
) -> dict[str, Any]:
    """
    Confirm XGBoost, LogisticRegression, and RandomForest hyperparameters on centralized `Val_May`.

    Use: Validates classical baseline hyperparameters strictly on `Val_May` (`include_test=False`)
         prior to running the frozen Stage 5 comparison matrix.
    How it works: Fits `CausalPreprocessor` on centralized `train`, fits each candidate estimator
                  on centralized `train`, evaluates on centralized `Val_May` via
                  `select_threshold_for_max_fpr` and `evaluate_scope_with_patterns`, and selects
                  best `Val_May` Average Precision per model family.
    Concepts: Leakage-free tabular baseline validation confirmation.
    Places used: `run_stage5_tuning()`.
    Output: Before: `v2_dir`, seed, max_fpr. After: trials and confirmed winners per baseline family.
    """
    x_tr_df, y_tr_df, _ = load_centralized_split(v2_dir, "train", include_test=False)
    x_va_df, y_va_df, m_va_df = load_centralized_split(v2_dir, "val", include_test=False)

    prep = CausalPreprocessor()
    x_tr = prep.fit_transform(x_tr_df, dtype=np.float32)
    x_va = prep.transform(x_va_df, dtype=np.float32)
    y_tr = y_tr_df["label"].to_numpy(dtype=np.int64)
    y_va = y_va_df["label"].to_numpy(dtype=np.int64)
    spw = compute_scale_pos_weight(y_tr)

    def _eval_est(family: str, trial_name: str, est: Any, params: dict[str, Any]) -> dict[str, Any]:
        """
        Fit one classical baseline estimator on centralized `train` and score centralized `Val_May`.

        Use: Uniformly trains, thresholds, and evaluates XGBoost, LogisticRegression, and RandomForest
             candidates strictly on `Val_May` (`include_test=False`).
        How it works: Fits `est` on `(x_tr, y_tr)`, scores `x_va`, selects threshold via
                      `select_threshold_for_max_fpr(..., max_fpr)`, runs `evaluate_scope_with_patterns`,
                      and records `fpr_guardrail_pass` (`val_fpr <= max_fpr`).
        Concepts: Validation-only tabular hyperparameter evaluation under fixed FPR budgeting.
        Places used: `_tune_classical_baselines()`.
        Output: Before: estimator family, trial name, unfitted estimator, params. After: trial metrics dict.
        """
        t0 = time.perf_counter()
        est.fit(x_tr, y_tr)
        fit_sec = round(float(time.perf_counter() - t0), 4)
        probs = np.asarray(est.predict_proba(x_va)[:, 1], dtype=np.float64)
        thr_info = select_threshold_for_max_fpr(y_va, probs, max_fpr=max_fpr)
        res = evaluate_scope_with_patterns(
            y_true=y_va,
            y_prob=probs,
            meta_df=m_va_df,
            threshold=float(thr_info["threshold"]),
            target_pattern=EMERGING_PATTERN,
            known_patterns=KNOWN_PATTERNS,
        )
        val_fpr = float(res["overall"]["fpr"])
        return {
            "family": family,
            "trial_name": trial_name,
            "hyperparameters": params,
            "fit_time_sec": fit_sec,
            "fpr_guardrail_pass": bool(round(val_fpr, 12) <= float(max_fpr)),
            "val_metrics": {
                "average_precision": round(float(res["overall"]["average_precision"]), 6),
                "roc_auc": round(float(res["overall"]["roc_auc"]), 6),
                "recall_at_op": round(float(res["overall"]["recall"]), 6),
                "precision_at_op": round(float(res["overall"]["precision"]), 6),
                "f1_at_op": round(float(res["overall"]["f1"]), 6),
                "fpr": round(val_fpr, 6),
                "threshold": round(float(res["threshold"]), 6),
                "emerging_recall": round(float(res["emerging"]["recall_at_op"]), 6),
                "emerging_ap": round(float(res["emerging"]["emerging_ap"]), 6),
                "known_macro_recall": round(float(res["known"]["known_macro_recall"]), 6),
            },
        }

    def _select_best_classical(trials: Sequence[dict[str, Any]]) -> dict[str, Any]:
        """
        Select the highest-AP classical trial satisfying `val_fpr <= max_fpr` (with fallback).

        Use: Enforces the `Val_May` FPR guardrail when picking winners for XGBoost and LogReg.
        How it works: Filters trials where `val_metrics["fpr"] <= max_fpr` (falling back to all trials
                      if none pass) and picks the maximum `average_precision`.
        Concepts: FPR-constrained model selection on validation split.
        Places used: `_tune_classical_baselines()`.
        Output: Before: list of family trial dicts. After: winning classical trial dict.
        """
        valid = [t for t in trials if round(float(t["val_metrics"]["fpr"]), 12) <= float(max_fpr)] or list(trials)
        return max(valid, key=lambda t: float(t["val_metrics"]["average_precision"]))

    xgb_trials: list[dict[str, Any]] = []
    for cfg in XGBOOST_CANDIDATES:
        params = {
            "n_estimators": int(cfg["n_estimators"]),
            "max_depth": int(cfg["max_depth"]),
            "learning_rate": float(cfg["learning_rate"]),
            "scale_pos_weight": float(spw),
            "eval_metric": "aucpr",
            "random_state": int(seed),
        }
        xgb_trials.append(_eval_est("xgboost", str(cfg["trial_name"]), XGBClassifier(**params), params))

    lr_trials: list[dict[str, Any]] = []
    for cfg in LOGREG_CANDIDATES:
        params = {
            "C": float(cfg["C"]),
            "class_weight": str(cfg["class_weight"]),
            "max_iter": int(cfg["max_iter"]),
            "random_state": int(seed),
        }
        lr_trials.append(_eval_est("logistic_regression", str(cfg["trial_name"]), LogisticRegression(**params), params))

    rf_params = {
        "n_estimators": int(RF_CONFIRMED_CANDIDATE["n_estimators"]),
        "max_depth": int(RF_CONFIRMED_CANDIDATE["max_depth"]),
        "class_weight": str(RF_CONFIRMED_CANDIDATE["class_weight"]),
        "n_jobs": int(RF_CONFIRMED_CANDIDATE["n_jobs"]),
        "random_state": int(seed),
    }
    rf_trial = _eval_est("random_forest", str(RF_CONFIRMED_CANDIDATE["trial_name"]), RandomForestClassifier(**rf_params), rf_params)

    best_xgb = _select_best_classical(xgb_trials)
    best_lr = _select_best_classical(lr_trials)
    best_rf = _select_best_classical([rf_trial])
    return {
        "selection_metric": "centralized_val_average_precision (fpr <= 0.02)",
        "trials": [*xgb_trials, *lr_trials, rf_trial],
        "selected": {
            "xgboost": best_xgb,
            "logistic_regression": best_lr,
            "random_forest": best_rf,
        },
    }


def _build_final_config(
    v2_dir: str,
    scenario_dir: str,
    init_ckpt: str,
    fl_overall: dict[str, Any],
    fl_unboosted: dict[str, Any],
    fl_baseline_trial: dict[str, Any],
    mlp_tuning: dict[str, Any],
    baseline_tuning: dict[str, Any],
) -> dict[str, Any]:
    """
    Assemble the frozen `configs/stage5_final_config.json` consumed by Stage 5 evaluation.

    Use: Locks all winning `Val_May` hyperparameters, seed list `[42, 43, 44]`, `max_fpr=0.02`,
         and privacy/CKKS annotations prior to Stage 5 Phase 5.2 execution.
    How it works: Extracts frozen hyperparameters and validation summaries for `fedavg_baseline`,
                  `best_unboosted_fl`, `fedavg_tuned`, `mlp_reference`, and `baselines`.
    Concepts: Configuration freeze separating validation tuning from held-out evaluation.
    Places used: `run_stage5_tuning()`.
    Output: Before: tuning selections. After: frozen JSON-ready config dict.
    """
    xgb_sel = baseline_tuning["selected"]["xgboost"]
    lr_sel = baseline_tuning["selected"]["logistic_regression"]
    rf_sel = baseline_tuning["selected"]["random_forest"]
    mlp_sel = mlp_tuning["selected"]

    tuned_mode = fl_overall["hyperparameters"]["weighting_mode"]
    ckks_note = (
        "100% scalar-linear CKKS-compatible weighted sum sum_i w_i * Enc(theta_i); "
        "post-confirmation source boost requires protected scalar weighting / privacy "
        "consideration per Proposal Section 05 because boost timing reflects source-bank confirmation."
        if tuned_mode == "source_boost"
        else "100% scalar-linear CKKS-compatible weighted sum sum_i w_i * Enc(theta_i) with static weights."
    )

    return {
        "config_version": "1.0.0",
        "stage": "Stage 5 Phase 5.1",
        "scenario_id": "emerging_ato_v1",
        "dataset_version": "dataset_v2",
        "feature_contract_version": "1.0.0",
        "model_contract_version": "1.0.0",
        "target_pattern": EMERGING_PATTERN,
        "source_bank": SOURCE_BANK,
        "recipient_banks": list(RECIPIENT_BANKS),
        "all_banks": list(ALL_BANKS),
        "known_patterns": list(KNOWN_PATTERNS),
        "selection_split": "val",
        "tuning_seed": CANONICAL_TUNING_SEED,
        "test_split_touched": False,
        "seeds": list(STAGE5_EVAL_SEEDS),
        "max_fpr": MAX_FPR_BUDGET,
        "v2_dir": rel_repo_path(v2_dir),
        "scenario_dir": rel_repo_path(scenario_dir),
        "initial_checkpoint": rel_repo_path(init_ckpt),
        "architecture": {
            "class_name": "FedShieldMLP",
            "input_dim": 33,
            "hidden_dims": [64, 32],
            "dropout": 0.15,
            "n_parameters": 4289,
            "n_buffers": 0,
        },
        "fl_selection_criterion": {
            "selection_split": "val",
            "forgetting_baseline_round": "R4",
            "known_macro_retention_min_delta": KNOWN_RETENTION_LIMIT,
            "max_mean_recipient_fpr": MAX_FPR_BUDGET,
            "composite_score_formula": (
                "0.45 * mean_recipient_emerging_recall_r8 + "
                "0.25 * worst_recipient_emerging_recall_r8 + "
                "0.15 * mean_recipient_known_macro_recall_r8 + "
                "0.15 * mean_recipient_ap_r8"
            ),
        },
        "fedavg_baseline": {
            "trial_name": fl_baseline_trial["trial_name"],
            **fl_baseline_trial["hyperparameters"],
            "val_composite_score": fl_baseline_trial["val_composite_score"],
            "val_r8_summary": {
                k: v for k, v in fl_baseline_trial["r8_metrics"].items() if k != "per_recipient_bank"
            },
        },
        "best_unboosted_fl": {
            "trial_name": fl_unboosted["trial_name"],
            **fl_unboosted["hyperparameters"],
            "selection_gate_mode": fl_unboosted["selection_gate_mode"],
            "val_composite_score": fl_unboosted["val_composite_score"],
            "forgetting_banks_vs_r4": fl_unboosted["forgetting_banks_vs_r4"],
            "val_r8_summary": fl_unboosted["r8_metrics_summary"],
        },
        "fedavg_tuned": {
            "trial_name": fl_overall["trial_name"],
            **fl_overall["hyperparameters"],
            "selection_gate_mode": fl_overall["selection_gate_mode"],
            "val_composite_score": fl_overall["val_composite_score"],
            "forgetting_banks_vs_r4": fl_overall["forgetting_banks_vs_r4"],
            "ckks_compatibility_note": ckks_note,
            "val_r8_summary": fl_overall["r8_metrics_summary"],
        },
        "mlp_reference": {
            "trial_name": mlp_sel["trial_name"],
            **mlp_sel["hyperparameters"],
            "selection_criterion": mlp_tuning["selection_formula"],
            "val_selection_score": mlp_sel["val_selection_score"],
            "centralized_r8_confirmed_val": mlp_sel["centralized_r8_confirmed_val"],
            "axis_r8_local_val": mlp_sel["axis_r8_local_val"],
        },
        "baselines": {
            "logistic_regression": {
                "trial_name": lr_sel["trial_name"],
                "C": float(lr_sel["hyperparameters"]["C"]),
                "class_weight": lr_sel["hyperparameters"]["class_weight"],
                "max_iter": int(lr_sel["hyperparameters"]["max_iter"]),
                "val_metrics": lr_sel["val_metrics"],
            },
            "random_forest": {
                "trial_name": rf_sel["trial_name"],
                "n_estimators": int(rf_sel["hyperparameters"]["n_estimators"]),
                "max_depth": int(rf_sel["hyperparameters"]["max_depth"]),
                "class_weight": rf_sel["hyperparameters"]["class_weight"],
                "n_jobs": int(rf_sel["hyperparameters"]["n_jobs"]),
                "val_metrics": rf_sel["val_metrics"],
            },
            "xgboost": {
                "trial_name": xgb_sel["trial_name"],
                "n_estimators": int(xgb_sel["hyperparameters"]["n_estimators"]),
                "max_depth": int(xgb_sel["hyperparameters"]["max_depth"]),
                "learning_rate": float(xgb_sel["hyperparameters"]["learning_rate"]),
                "eval_metric": xgb_sel["hyperparameters"]["eval_metric"],
                "scale_pos_weight_policy": "n_neg_train / n_pos_train (train-only per scope)",
                "val_metrics": xgb_sel["val_metrics"],
            },
        },
    }


def run_stage5_tuning(
    v2_dir: str = DEFAULT_V2_DIR,
    scenario_dir: str = DEFAULT_SCENARIO_DIR,
    init_ckpt: str = DEFAULT_INIT_CKPT,
    tuning_log_json: str = DEFAULT_TUNING_LOG_JSON,
    final_config_json: str = DEFAULT_FINAL_CONFIG_JSON,
    seed: int = CANONICAL_TUNING_SEED,
    max_fpr: float = MAX_FPR_BUDGET,
    torch_threads: int = 2,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """
    Execute Stage 5 Phase 5.1 validation-only hyperparameter & FL mitigation tuning.

    Use: Primary programmatic & CLI entrypoint generating `stage5_tuning_log.json` and
         `stage5_final_config.json` strictly on `Val_May` (`include_test=False`).
    How it works: Sets CPU threads, loads `Val_May` caches (`include_test=False`), caches `seed=42`
                  round DataLoaders and federated `R1` scaler once, runs all 9 FL trials, selects
                  both `fedavg_tuned` and `best_unboosted_fl`, runs Part B MLP & classical baseline
                  validation sweeps, builds rationale strings, and writes both JSON artifacts.
    Concepts: Strict validation-only hyperparameter selection and rare-client FL mitigation search.
    Places used: `main()`.
    Output: Before: paths & seed. After: `(tuning_log_dict, final_config_dict)` written to disk.
    """
    t_start = time.perf_counter()
    if int(torch_threads) > 0:
        torch.set_num_threads(int(torch_threads))

    bank_val_cache, _, bank_val_pooled, _ = _load_pooled_val_caches(v2_dir)
    fl_cache = _build_fl_cache(
        v2_dir=v2_dir,
        scenario_dir=scenario_dir,
        bank_val_cache=bank_val_cache,
        seed=seed,
    )

    fl_trials = [
        _run_fl_candidate(
            candidate=cand,
            fl_cache=fl_cache,
            init_ckpt=init_ckpt,
            batch_size=BATCH_SIZE,
            weight_decay=WEIGHT_DECAY,
            max_fpr=max_fpr,
        )
        for cand in FL_CANDIDATES
    ]

    fl_baseline_trial = next(t for t in fl_trials if t["trial_name"] == "baseline_fedavg")
    unboosted_trials = [t for t in fl_trials if t["category"] == "unboosted_fl"]
    fl_overall_winner = _select_fl_winner(fl_trials)
    fl_unboosted_winner = _select_fl_winner(unboosted_trials)

    mlp_tuning = _tune_reference_mlps(
        v2_dir=v2_dir,
        fl_cache=fl_cache,
        bank_val_cache=bank_val_cache,
        bank_val_pooled=bank_val_pooled,
        init_ckpt=init_ckpt,
        batch_size=BATCH_SIZE,
        weight_decay=WEIGHT_DECAY,
        max_fpr=max_fpr,
    )

    baseline_tuning = _tune_classical_baselines(v2_dir=v2_dir, seed=seed, max_fpr=max_fpr)

    total_runtime = round(float(time.perf_counter() - t_start), 3)
    base_rec = fl_baseline_trial["r8_metrics"]["mean_recipient_emerging_recall"]
    win_rec = fl_overall_winner["r8_metrics_summary"]["mean_recipient_emerging_recall"]
    unb_rec = fl_unboosted_winner["r8_metrics_summary"]["mean_recipient_emerging_recall"]

    winner_rationale = (
        f"Selected '{fl_overall_winner['trial_name']}' under Val_May gate "
        f"({fl_overall_winner['selection_gate_mode']}) with composite={fl_overall_winner['val_composite_score']:.4f}, "
        f"mean_recipient_emerging_recall={win_rec:.4f} vs baseline_fedavg={base_rec:.4f}. "
        f"Best pure unboosted FL without source boost is '{fl_unboosted_winner['trial_name']}' "
        f"({fl_unboosted_winner['selection_gate_mode']}, composite={fl_unboosted_winner['val_composite_score']:.4f}, "
        f"mean_recipient_emerging_recall={unb_rec:.4f}). Reference MLP selected "
        f"'{mlp_tuning['selected']['trial_name']}' (score={mlp_tuning['selected']['val_selection_score']:.4f}), "
        f"and classical baselines confirmed '{baseline_tuning['selected']['xgboost']['trial_name']}' "
        f"and '{baseline_tuning['selected']['logistic_regression']['trial_name']}'."
    )

    tuning_log: dict[str, Any] = {
        "stage": "Stage 5 Phase 5.1",
        "scenario_id": "emerging_ato_v1",
        "selection_split": "val",
        "val_split_touched": True,
        "test_split_touched": False,
        "tuning_seed": int(seed),
        "max_fpr": float(max_fpr),
        "total_runtime_sec": total_runtime,
        "selection_rule": {
            "fl_guardrail_strict": (
                "not any_forgetting_detected_vs_r4 (each recipient known_retention_macro_delta >= -0.05) "
                "AND mean_recipient_fpr_r8 <= 0.02"
            ),
            "fl_guardrail_fallback": (
                "mean_recipient_known_retention_delta_vs_r4 >= -0.05 AND mean_recipient_fpr_r8 <= 0.02 "
                "(per-bank forgetting flagged explicitly if triggered)"
            ),
            "fl_composite_formula": (
                "0.45 * mean_recipient_emerging_recall_r8 + "
                "0.25 * worst_recipient_emerging_recall_r8 + "
                "0.15 * mean_recipient_known_macro_recall_r8 + "
                "0.15 * mean_recipient_ap_r8"
            ),
            "mlp_reference_formula": mlp_tuning["selection_formula"],
            "classical_baseline_metric": baseline_tuning["selection_metric"],
        },
        "winner_rationale": winner_rationale,
        "part_a_fl_tuning": {
            "n_trials": len(fl_trials),
            "manifest_path": fl_cache["manifest_path"],
            "trials": fl_trials,
            "fedavg_baseline": fl_baseline_trial["trial_name"],
            "best_unboosted_fl": fl_unboosted_winner,
            "fedavg_tuned": fl_overall_winner,
        },
        "part_b_mlp_reference_tuning": mlp_tuning,
        "part_b_classical_baselines_check": baseline_tuning,
    }

    final_config = _build_final_config(
        v2_dir=v2_dir,
        scenario_dir=scenario_dir,
        init_ckpt=init_ckpt,
        fl_overall=fl_overall_winner,
        fl_unboosted=fl_unboosted_winner,
        fl_baseline_trial=fl_baseline_trial,
        mlp_tuning=mlp_tuning,
        baseline_tuning=baseline_tuning,
    )

    if tuning_log_json:
        _write_json(tuning_log_json, tuning_log)
    if final_config_json:
        _write_json(final_config_json, final_config)
    return tuning_log, final_config


def _print_tuning_summary(tuning_log: dict[str, Any]) -> None:
    """
    Print an ASCII-safe summary table of Part A FL trials and Part B reference checks.

    Use: Provides immediate CLI visibility into measured `Val_May` scores, guardrails, and winners.
    How it works: Formats Part A FL metrics, Part B centralized MLP trials, and classical baselines.
    Concepts: Transparent validation tuning audit printout.
    Places used: `main()`.
    Output: Before: tuning log dict. After: formatted stdout summary.
    """
    print(
        f"=== Stage 5 Phase 5.1 Tuning (selection_split={tuning_log['selection_split']} "
        f"| test_split_touched={tuning_log['test_split_touched']} "
        f"| seed={tuning_log['tuning_seed']} | time={tuning_log['total_runtime_sec']:.2f}s) ==="
    )
    print("\n--- Part A: FL Sweep (R8 on Val_May) ---")
    for t in tuning_log["part_a_fl_tuning"]["trials"]:
        m = t["r8_metrics"]
        g = t["guardrail"]
        d = t["adaptation_delay"]
        gate = "PASS" if g["strict_per_bank_pass"] else ("MEAN_OK" if g["mean_guardrail_pass"] else "FAIL")
        print(
            f"  {t['trial_name']:24s} [{gate:7s}] Comp={t['val_composite_score']:.4f} "
            f"RecMean={m['mean_recipient_emerging_recall']:.4f} Worst={m['worst_recipient_emerging_recall']:.4f} "
            f"EmgAP={m['mean_recipient_emerging_ap']:.4f} GainR4={m['mean_recipient_transfer_gain']:+.4f} "
            f"Known={m['mean_recipient_known_macro_recall']:.4f} AP={m['mean_recipient_ap']:.4f} "
            f"FPR={m['mean_recipient_fpr']:.4f} Axis={m['source_emerging_recall']:.4f} "
            f"Delay={d['total_adaptation_delay_rounds']} ({t['runtime_sec']:.1f}s)"
        )
    print(f"  -> Overall Winner (fedavg_tuned): {tuning_log['part_a_fl_tuning']['fedavg_tuned']['trial_name']}")
    print(f"  -> Best Unboosted FL:             {tuning_log['part_a_fl_tuning']['best_unboosted_fl']['trial_name']}")

    print("\n--- Part B: Centralized R8 Reference MLP (Val_May) ---")
    for t in tuning_log["part_b_mlp_reference_tuning"]["trials"]:
        c = t["centralized_r8_confirmed_val"]
        print(
            f"  {t['trial_name']:22s} Score={t['val_selection_score']:.4f} "
            f"PoolAP={c['pooled_ap']:.4f} PoolEmgRec={c['pooled_emerging_recall']:.4f} "
            f"RecMean={c['mean_recipient_emerging_recall']:.4f} PoolFPR={c['pooled_fpr']:.4f}"
        )
    print(f"  -> Selected MLP Ref: {tuning_log['part_b_mlp_reference_tuning']['selected']['trial_name']}")

    print("\n--- Part B: Classical Baselines (Centralized Val_May) ---")
    for t in tuning_log["part_b_classical_baselines_check"]["trials"]:
        v = t["val_metrics"]
        print(
            f"  {t['trial_name']:14s} [{t['family']:19s}] AP={v['average_precision']:.4f} "
            f"ROC={v['roc_auc']:.4f} Rec={v['recall_at_op']:.4f} FPR={v['fpr']:.4f} "
            f"EmgRec={v['emerging_recall']:.4f}"
        )


def main(argv: Optional[Sequence[str]] = None) -> None:
    """
    Parse CLI arguments and run Stage 5 Phase 5.1 validation-only tuning.

    Use: CLI entrypoint for `.venv\\Scripts\\python.exe -m src.fraud_ml.experiments.run_stage5_tuning`.
    How it works: Parses optional paths, seed, FPR budget, and thread count, invokes
                  `run_stage5_tuning()`, and prints `_print_tuning_summary()`.
    Concepts: Reproducible validation-only tuning CLI.
    Places used: `__main__` block.
    Output: Before: optional CLI args. After: JSON artifacts on disk + stdout summary.
    """
    parser = argparse.ArgumentParser(description="FedShield Stage 5 Phase 5.1 validation-only tuning (Val_May only)")
    parser.add_argument("--v2-dir", default=DEFAULT_V2_DIR)
    parser.add_argument("--scenario-dir", default=DEFAULT_SCENARIO_DIR)
    parser.add_argument("--init-ckpt", default=DEFAULT_INIT_CKPT)
    parser.add_argument("--tuning-log-json", default=DEFAULT_TUNING_LOG_JSON)
    parser.add_argument("--final-config-json", default=DEFAULT_FINAL_CONFIG_JSON)
    parser.add_argument("--seed", type=int, default=CANONICAL_TUNING_SEED)
    parser.add_argument("--max-fpr", type=float, default=MAX_FPR_BUDGET)
    parser.add_argument("--torch-threads", type=int, default=2)
    args = parser.parse_args(argv)

    tuning_log, _ = run_stage5_tuning(
        v2_dir=args.v2_dir,
        scenario_dir=args.scenario_dir,
        init_ckpt=args.init_ckpt,
        tuning_log_json=args.tuning_log_json,
        final_config_json=args.final_config_json,
        seed=args.seed,
        max_fpr=args.max_fpr,
        torch_threads=args.torch_threads,
    )
    _print_tuning_summary(tuning_log)


if __name__ == "__main__":
    main()
