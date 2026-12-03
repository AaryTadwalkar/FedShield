"""
run_stage4_protocol.py — Stage 4 Phase 4.1 & 4.4 shared experiment protocol runner.

What this file does:
    Executes Person 1's pure-PyTorch Stage 4 verification protocol for the emerging-fraud
    scenario (`emerging_ato_v1`: `possible_account_takeover` emerging at `Axis`, transferred
    to zero-exposure recipients `HDFC`, `ICICI`, `Kotak`, `SBI`), strictly keeping held-out
    `Test_Jun` quarantined (`include_test=False` everywhere) and evaluating exclusively on `Val_May`:
      1. `recipient_local_only_before` (recipient `R8` manifests with 0 ATO + `Axis R4` 0-ATO
         baseline) and `source_local_only_after` (`Axis R8` confirmed ATO).
      2. Round-by-round `fedavg` (`R1..R8` from `models_export/handoff_p2/initial_mlp_v1.pt`
         using per-seed `round_manifests_seed_{s}.json` and federated `R1` scaler stats via
         `CausalPreprocessor.from_federated_stats` — zero raw data pooling), recording
         `fedavg_before_r3`, `fedavg_before` (`R4`), `fedavg_after` (`R8`), the `R1..R8`
         `Val_May` trace, client weight/dilution diagnostics, cross-bank transfer summaries,
         and `compute_adaptation_delay`.
      3. `centralized_source_confirmed_ref` (pooled `R8` rows) and `centralized_pooled_ref`
         (pooled full `train` rows), both explicitly flagged `NON-PRIVATE POOLED REFERENCE`.
      4. Builds `build_stage4_comparison_table` and exports a structured `"ckks_fedavg_after"`
         specification hook for Person 2's Flower + TenSEAL CKKS pipeline.

Overall design:
    Shares unified CPU training (`AdamW`, `BCEWithLogitsLoss`, capped `pos_weight <= 50.0`),
    validation-only `max_fpr=0.02` threshold calibration, and `evaluate_scope_with_patterns`
    helpers across all arms, supporting single-seed and multi-seed (`mean`/`std`) execution.

Elements:
    ALL_BANKS, DEFAULT_SEEDS, FEDAVG_LOCAL_EPOCHS, REFERENCE_EPOCHS
    _resolve_protocol_spec, set_global_seed, run_stage4_protocol, main.

Final output:
    `evaluation/results/stage4_protocol_val_results.json` and stdout verification summary.
"""

import argparse
import json
import os
import random
import time
from typing import Any, Optional, Sequence

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from src.fraud_ml.data.preprocessing import CausalPreprocessor
from src.fraud_ml.data.splits import load_bank_split, load_centralized_split
from src.fraud_ml.data.torch_loaders import BankTransactionDataset, compute_pos_weight
from src.fraud_ml.evaluation.emerging_metrics import (
    EMERGING_PATTERN,
    KNOWN_PATTERNS,
    RECIPIENT_BANKS,
    SOURCE_BANK,
    build_stage4_comparison_table,
    compute_adaptation_delay,
    compute_cross_bank_transfer_summary,
    evaluate_scope_with_patterns,
)
from src.fraud_ml.evaluation.metrics import select_threshold_for_max_fpr
from src.fraud_ml.models.mlp import FedShieldMLP
from src.fraud_ml.scenarios.emerging import load_round_bank_split

_ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
DEFAULT_V2_DIR = os.path.join(_ROOT, "data", "versions", "dataset_v2")
DEFAULT_SCENARIO_DIR = os.path.join(DEFAULT_V2_DIR, "scenarios", "emerging_ato_v1")
DEFAULT_INIT_CKPT = os.path.join(_ROOT, "models_export", "handoff_p2", "initial_mlp_v1.pt")
DEFAULT_OUTPUT_JSON = os.path.join(_ROOT, "evaluation", "results", "stage4_protocol_val_results.json")

ALL_BANKS: tuple[str, ...] = (SOURCE_BANK, *RECIPIENT_BANKS)
ROUND_IDS: tuple[str, ...] = tuple(f"R{i}" for i in range(1, 9))
DEFAULT_SEEDS: tuple[int, ...] = (42, 43, 44)
FEDAVG_LOCAL_EPOCHS: int = 2
REFERENCE_EPOCHS: int = 12


def set_global_seed(seed: int) -> None:
    """
    Seed Python, NumPy, and PyTorch CPU RNGs deterministically for reproducible runs.

    Use: Ensures identical batch permutation, dropout masks, and parameter updates per seed.
    How it works: Applies `int(seed)` to `random`, `np.random`, and `torch.manual_seed`.
    Concepts: Deterministic multi-seed experiment execution.
    Places used: `_train_dataset_epochs()`, `_run_local_only_arms()`, `_run_fedavg_protocol()`,
                 `_run_centralized_reference_arm()`.
    Output: Before: unseeded/prior RNG state. After: deterministic RNG state locked to `seed`.
    """
    random.seed(int(seed))
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))


def _read_json(path: str) -> dict[str, Any]:
    """
    Read and parse a UTF-8 JSON file into a Python dictionary.

    Use: Loads round schedule metadata and per-seed round manifests cleanly.
    How it works: Opens `path` in UTF-8 mode and parses contents via `json.load`.
    Concepts: Config- and manifest-driven protocol execution.
    Places used: `_resolve_manifest_path()`, `run_stage4_protocol()`.
    Output: Before: filesystem path string. After: parsed JSON dict.
    """
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def _write_json(path: str, payload: dict[str, Any]) -> None:
    """
    Persist a JSON-serializable result dictionary cleanly to disk.

    Use: Exports `evaluation/results/stage4_protocol_val_results.json`.
    How it works: Creates missing parent directories and writes UTF-8 JSON with 2-space indent.
    Concepts: Structured experiment artifact persistence.
    Places used: `run_stage4_protocol()`.
    Output: Before: path and dict payload. After: formatted JSON artifact written on disk.
    """
    parent = os.path.dirname(os.path.abspath(path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)


def _resolve_manifest_path(scenario_dir: str, seed: int) -> str:
    """
    Locate the per-seed Stage 4 round manifest JSON (falling back to canonical manifest).

    Use: Ensures each seed replays its exact delayed review timeline (`round_manifests_seed_{s}.json`).
    How it works: Checks `round_manifests_seed_{seed}.json` inside `scenario_dir`; falls back to
                  `round_manifests.json` if a custom seed manifest file is absent.
    Concepts: Seed-specific causal label-release manifest resolution.
    Places used: `_run_single_seed_protocol()`.
    Output: Before: scenario dir & seed. After: verified path to round manifest JSON.
    """
    seed_path = os.path.join(scenario_dir, f"round_manifests_seed_{int(seed)}.json")
    if os.path.isfile(seed_path):
        return seed_path
    canonical_path = os.path.join(scenario_dir, "round_manifests.json")
    if os.path.isfile(canonical_path):
        return canonical_path
    raise FileNotFoundError(f"No round manifest JSON found inside '{scenario_dir}'.")


def _build_scaled_dataset(
    x_df: pd.DataFrame,
    y_df: pd.DataFrame,
    preprocessor: CausalPreprocessor,
) -> BankTransactionDataset:
    """
    Transform causal features and wrap `(X, y)` directly into a `BankTransactionDataset`.

    Use: Shared dataset builder eliminating redundant `DataLoader` / `torch.Generator` wrapping
         across local-only, FedAvg, and centralized training arms.
    How it works: Applies `preprocessor.transform(..., dtype=np.float32)`, casts `y_df["label"]`
                  to `float32`, and instantiates `BankTransactionDataset(x_scaled, y_arr)`.
    Concepts: Contract-compliant `(N, 33)`/`(N, 1)` tensor dataset construction.
    Places used: `_run_local_only_arms()`, `_run_fedavg_protocol()`, `_run_centralized_reference_arm()`.
    Output: Before: raw `(x_df, y_df)` and fitted scaler. After: `BankTransactionDataset`.
    """
    x_scaled = preprocessor.transform(x_df, dtype=np.float32)
    y_arr = y_df["label"].to_numpy(dtype=np.float32)
    return BankTransactionDataset(x_scaled, y_arr)


def _train_dataset_epochs(
    model: FedShieldMLP,
    dataset: BankTransactionDataset,
    pos_weight: float,
    epochs: int,
    lr: float,
    weight_decay: float,
    batch_size: int,
    seed: int,
) -> FedShieldMLP:
    """
    Train `FedShieldMLP` in-place for `epochs` epochs on a `BankTransactionDataset`.

    Use: Single shared PyTorch training kernel used identically by bank-local, FedAvg client,
         and centralized reference arms so optimizer and loss weighting never diverge.
    How it works: Pre-shuffles contiguous `(dataset.X, dataset.y)` tensors per epoch via a
                  seeded `torch.Generator` (`randperm`) and slices `batch_size` mini-batches
                  under `AdamW` + `BCEWithLogitsLoss(pos_weight)`.
    Concepts: Cost-sensitive binary classification, deterministic tensor mini-batching.
    Places used: `_run_local_only_arms()`, `_run_fedavg_protocol()`, `_run_centralized_reference_arm()`.
    Output: Before: model weights & dataset. After: updated `FedShieldMLP` after `epochs`.
    """
    n_samples = len(dataset)
    if n_samples == 0:
        raise ValueError("Cannot train FedShieldMLP on an empty dataset.")
    set_global_seed(seed)
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([float(pos_weight)], dtype=torch.float32))
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(lr), weight_decay=float(weight_decay))
    gen = torch.Generator().manual_seed(int(seed))
    bs = int(batch_size)

    for _ in range(int(epochs)):
        model.train()
        perm = torch.randperm(n_samples, generator=gen)
        x_shuf = dataset.X[perm]
        y_shuf = dataset.y[perm]
        for start in range(0, n_samples, bs):
            xb = x_shuf[start : start + bs]
            yb = y_shuf[start : start + bs]
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()
    return model


@torch.no_grad()
def _resolve_protocol_spec(
    scenario_dir: str,
    manifest_dict: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """
    Resolve active scenario banks, patterns, and IDs dynamically from `scenario_config.json`.

    Use: Decouples `run_stage4_protocol` from hardcoded `Axis` / `possible_account_takeover` defaults
         while remaining backward-compatible with minimal manifests in tests.
    How it works: Reads `scenario_config.json` inside `scenario_dir` if present (else manifest fields),
                  normalizes `all_banks`, `source_banks`, `recipient_banks`, `target_pattern`, and
                  `known_patterns`, falling back cleanly to canonical Stage 4 constants.
    Concepts: Configurable scenario-driven Stage 4 execution.
    Places used: `run_stage4_protocol()`, `_run_single_seed_protocol()`.
    Output: Before: scenario_dir and optional manifest. After: normalized protocol spec dict.
    """
    cfg_path = os.path.join(scenario_dir, "scenario_config.json")
    cfg = _read_json(cfg_path) if os.path.isfile(cfg_path) else (manifest_dict or {})
    all_banks = tuple(str(b) for b in cfg.get("all_banks", ALL_BANKS))
    raw_src = cfg.get("source_banks")
    if isinstance(raw_src, list) and raw_src:
        source_banks = tuple(str(b) for b in raw_src)
    elif cfg.get("source_bank"):
        source_banks = tuple(part.strip() for part in str(cfg["source_bank"]).split(",") if part.strip())
    else:
        source_banks = (SOURCE_BANK,)
    src_set = set(source_banks)
    recipient_banks = tuple(b for b in all_banks if b not in src_set) or tuple(RECIPIENT_BANKS)
    target_pattern = str(cfg.get("target_pattern", EMERGING_PATTERN))
    all_pats = (*KNOWN_PATTERNS, EMERGING_PATTERN)
    default_known = tuple(p for p in all_pats if p != target_pattern)
    known_patterns = tuple(str(p) for p in cfg.get("known_patterns", default_known))
    return {
        "scenario_id": str(cfg.get("scenario_id", "emerging_ato_v1")),
        "confirmations_mode": str(cfg.get("confirmations_mode", "source_only")),
        "all_banks": all_banks,
        "source_banks": source_banks,
        "recipient_banks": recipient_banks,
        "target_pattern": target_pattern,
        "known_patterns": known_patterns,
    }


def _evaluate_split_scope(
    model: FedShieldMLP,
    preprocessor: CausalPreprocessor,
    x_df: pd.DataFrame,
    y_df: pd.DataFrame,
    m_df: pd.DataFrame,
    max_fpr: float = 0.02,
    target_pattern: str = EMERGING_PATTERN,
    known_patterns: Sequence[str] = KNOWN_PATTERNS,
) -> dict[str, Any]:
    """
    Score one `Val_May` DataFrame scope, calibrate threshold at `max_fpr`, and compute metrics.

    Use: Shared validation evaluator guaranteeing identical 2% FPR operating calibration and
         threshold-free `emerging_ap` / `emerging_recall_at_2pct_fpr` reporting across arms.
    How it works: Sets `model.eval()`, scales `x_df` via `preprocessor.transform`, computes
                  sigmoid probabilities, picks `threshold` via `select_threshold_for_max_fpr`
                  strictly on this `Val_May` scope, and delegates to `evaluate_scope_with_patterns`.
    Concepts: Validation-only fixed-FPR calibration and stratified emerging/known evaluation.
    Places used: `_evaluate_banks_val()`, `_run_local_only_arms()`, `_run_centralized_reference_arm()`.
    Output: Before: model, scaler, and `Val_May` DataFrames. After: `evaluate_scope_with_patterns` dict.
    """
    model.eval()
    x_scaled = preprocessor.transform(x_df, dtype=np.float32)
    with torch.no_grad():
        probs = torch.sigmoid(model(torch.from_numpy(x_scaled))).squeeze(-1).cpu().numpy().astype(np.float64)
    y_true = y_df["label"].to_numpy(dtype=np.int64)
    thr_info = select_threshold_for_max_fpr(y_true, probs, max_fpr=float(max_fpr))
    res = evaluate_scope_with_patterns(
        y_true=y_true,
        y_prob=probs,
        meta_df=m_df,
        threshold=float(thr_info["threshold"]),
        target_pattern=target_pattern,
        known_patterns=known_patterns,
    )
    res["threshold_selection"] = {k: float(v) for k, v in thr_info.items()}
    return res


def _evaluate_banks_val(
    model: FedShieldMLP,
    preprocessor: CausalPreprocessor,
    bank_val_cache: dict[str, tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]],
    banks: Sequence[str] = ALL_BANKS,
    max_fpr: float = 0.02,
    target_pattern: str = EMERGING_PATTERN,
    known_patterns: Sequence[str] = KNOWN_PATTERNS,
) -> dict[str, dict[str, Any]]:
    """
    Evaluate a model across multiple banks using preloaded `Val_May` splits (`include_test=False`).

    Use: Produces aligned `by_bank` dictionaries for FedAvg rounds and centralized references.
    How it works: Iterates over `banks`, reads cached `(X_val, y_val, meta_val)` DataFrames, and
                  calls `_evaluate_split_scope` per bank.
    Concepts: Consistent multi-silo `Val_May` evaluation without touching `Test_Jun`.
    Places used: `_run_fedavg_protocol()`, `_run_centralized_reference_arm()`.
    Output: Before: model, scaler, bank cache. After: `{bank_id: evaluate_scope_with_patterns dict}`.
    """
    return {
        bank: _evaluate_split_scope(
            model=model,
            preprocessor=preprocessor,
            x_df=bank_val_cache[bank][0],
            y_df=bank_val_cache[bank][1],
            m_df=bank_val_cache[bank][2],
            max_fpr=max_fpr,
            target_pattern=target_pattern,
            known_patterns=known_patterns,
        )
        for bank in banks
    }


def _summarize_round_entry(
    round_id: str,
    round_meta: dict[str, Any],
    by_bank_eval: dict[str, dict[str, Any]],
    client_stats: dict[str, dict[str, Any]],
    source_banks: Sequence[str] = (SOURCE_BANK,),
    recipient_banks: Sequence[str] = RECIPIENT_BANKS,
) -> dict[str, Any]:
    """
    Build one per-round trace dictionary combining `Val_May` metrics and FedAvg client weights.

    Use: Captures round-by-round `R1..R8` learning progression and sample-weighted dilution stats.
    How it works: Aggregates recipient mean/worst emerging recall, emerging AP, known macro recall,
                  overall AP, and FPR alongside source-bank metrics and per-client sample proportions.
    Concepts: Federated round trajectory tracking and aggregation weight auditing.
    Places used: `_run_fedavg_protocol()`.
    Output: Before: round metadata, per-bank evals, client stats. After: structured trace entry.
    """
    rec_emg_rec = [by_bank_eval[b]["emerging"]["recall_at_op"] for b in recipient_banks]
    rec_emg_ap = [by_bank_eval[b]["emerging"]["emerging_ap"] for b in recipient_banks]
    rec_emg_r2 = [by_bank_eval[b]["emerging"]["emerging_recall_at_2pct_fpr"] for b in recipient_banks]
    rec_known = [by_bank_eval[b]["known"]["known_macro_recall"] for b in recipient_banks]
    rec_ap = [by_bank_eval[b]["overall"]["average_precision"] for b in recipient_banks]
    rec_fpr = [by_bank_eval[b]["overall"]["fpr"] for b in recipient_banks]
    src_emgs = [by_bank_eval[b]["emerging"] for b in source_banks]
    return {
        "round_id": str(round_id),
        "round_index": int(round_meta["round_index"]),
        "stage": str(round_meta["stage"]),
        "phase": str(round_meta["phase"]),
        "cutoff": str(round_meta["cutoff"]),
        "client_stats": client_stats,
        "source_emerging_recall": float(np.mean([s["recall_at_op"] for s in src_emgs])),
        "source_emerging_ap": float(np.mean([s["emerging_ap"] for s in src_emgs])),
        "source_emerging_recall_at_2pct_fpr": float(np.mean([s["emerging_recall_at_2pct_fpr"] for s in src_emgs])),
        "mean_recipient_emerging_recall": float(np.mean(rec_emg_rec)),
        "worst_recipient_emerging_recall": float(min(rec_emg_rec)),
        "mean_recipient_emerging_ap": float(np.mean(rec_emg_ap)),
        "mean_recipient_emerging_recall_at_2pct_fpr": float(np.mean(rec_emg_r2)),
        "mean_recipient_known_macro_recall": float(np.mean(rec_known)),
        "mean_recipient_ap": float(np.mean(rec_ap)),
        "mean_recipient_fpr": float(np.mean(rec_fpr)),
        "by_bank": by_bank_eval,
    }


def _run_local_only_arms(
    v2_dir: str,
    manifest_dict: dict[str, Any],
    init_ckpt: str,
    bank_val_cache: dict[str, tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]],
    seed: int,
    ref_epochs: int,
    batch_size: int,
    lr: float,
    weight_decay: float,
    max_pos_weight: float,
    max_fpr: float,
    all_banks: Sequence[str] = ALL_BANKS,
    source_banks: Sequence[str] = (SOURCE_BANK,),
    target_pattern: str = EMERGING_PATTERN,
    known_patterns: Sequence[str] = KNOWN_PATTERNS,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """
    Train bank-local silo MLPs (`recipient_local_only_before` and `source_local_only_after`).

    Use: Establishes strictly private non-collaborative baselines (`source_banks R4` 0-target +
         recipients `R8` 0-target) and measures how well source bank(s) learn after `R8` confirmation.
    How it works: Loads each bank's eligible round split via `load_round_bank_split`, fits a
                  private `CausalPreprocessor` on its round rows, builds a `BankTransactionDataset`
                  directly via `_build_scaled_dataset`, trains `ref_epochs` from `init_ckpt`, and
                  evaluates strictly on each bank's `Val_May`.
    Concepts: Silo isolation, pre-emergence vs source post-confirmation local baselines.
    Places used: `_run_single_seed_protocol()`.
    Output: Before: manifest & init checkpoint. After: `(local_before_arm, source_after_arm)`.
    """
    src_set = set(source_banks)
    local_before_by_bank: dict[str, dict[str, Any]] = {}
    for c_idx, bank in enumerate(all_banks):
        rid = "R4" if bank in src_set else "R8"
        x_df, y_df, _ = load_round_bank_split(manifest_dict, v2_dir, bank, rid)
        local_prep = CausalPreprocessor().fit(x_df)
        dataset = _build_scaled_dataset(x_df, y_df, local_prep)
        run_seed = int(seed) * 100 + c_idx
        pos_w = compute_pos_weight(dataset.y, max_weight=max_pos_weight)
        model = FedShieldMLP.load_checkpoint(init_ckpt, map_location="cpu")
        _train_dataset_epochs(
            model=model,
            dataset=dataset,
            pos_weight=pos_w,
            epochs=ref_epochs,
            lr=lr,
            weight_decay=weight_decay,
            batch_size=batch_size,
            seed=run_seed,
        )
        local_before_by_bank[bank] = _evaluate_split_scope(
            model=model,
            preprocessor=local_prep,
            x_df=bank_val_cache[bank][0],
            y_df=bank_val_cache[bank][1],
            m_df=bank_val_cache[bank][2],
            max_fpr=max_fpr,
            target_pattern=target_pattern,
            known_patterns=known_patterns,
        )

    src_after_metrics: dict[str, dict[str, Any]] = {}
    src_train_rows = 0
    src_train_target = 0
    for s_idx, sb in enumerate(source_banks):
        sb_x8, sb_y8, _ = load_round_bank_split(manifest_dict, v2_dir, sb, "R8")
        sb_prep8 = CausalPreprocessor().fit(sb_x8)
        sb_ds8 = _build_scaled_dataset(sb_x8, sb_y8, sb_prep8)
        sb_seed = int(seed) * 100 + 99 + s_idx
        sb_pos_w8 = compute_pos_weight(sb_ds8.y, max_weight=max_pos_weight)
        sb_model8 = FedShieldMLP.load_checkpoint(init_ckpt, map_location="cpu")
        _train_dataset_epochs(
            model=sb_model8,
            dataset=sb_ds8,
            pos_weight=sb_pos_w8,
            epochs=ref_epochs,
            lr=lr,
            weight_decay=weight_decay,
            batch_size=batch_size,
            seed=sb_seed,
        )
        src_after_metrics[sb] = _evaluate_split_scope(
            model=sb_model8,
            preprocessor=sb_prep8,
            x_df=bank_val_cache[sb][0],
            y_df=bank_val_cache[sb][1],
            m_df=bank_val_cache[sb][2],
            max_fpr=max_fpr,
            target_pattern=target_pattern,
            known_patterns=known_patterns,
        )
        src_train_rows += int(len(sb_x8))
        sb_r8_info = manifest_dict["rounds"]["R8"]["banks"][sb]
        src_train_target += int(sb_r8_info.get("emerging_target_rows", sb_r8_info.get("emerging_ato_rows", 0)))

    primary_src = source_banks[0]
    local_before_arm = {
        "arm_name": "recipient_local_only_before",
        "privacy_scope": "BANK-LOCAL SILO (NO COLLABORATION)",
        "source_round_id": "R4",
        "recipient_round_id": "R8",
        "epochs": int(ref_epochs),
        "by_bank": local_before_by_bank,
    }
    source_after_arm = {
        "arm_name": "source_local_only_after",
        "privacy_scope": "BANK-LOCAL SILO (SOURCE POST-RELEASE)",
        "bank_id": primary_src if len(source_banks) == 1 else ",".join(source_banks),
        "source_banks": list(source_banks),
        "round_id": "R8",
        "epochs": int(ref_epochs),
        "n_train": src_train_rows,
        "n_train_confirmed_ato": src_train_target,
        "metrics": src_after_metrics[primary_src],
        "metrics_by_source_bank": src_after_metrics,
    }
    return local_before_arm, source_after_arm


def _run_fedavg_protocol(
    v2_dir: str,
    manifest_dict: dict[str, Any],
    init_ckpt: str,
    bank_val_cache: dict[str, tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]],
    seed: int,
    local_epochs: int,
    batch_size: int,
    lr: float,
    weight_decay: float,
    max_pos_weight: float,
    max_fpr: float,
    all_banks: Sequence[str] = ALL_BANKS,
    source_banks: Sequence[str] = (SOURCE_BANK,),
    recipient_banks: Sequence[str] = RECIPIENT_BANKS,
    target_pattern: str = EMERGING_PATTERN,
    known_patterns: Sequence[str] = KNOWN_PATTERNS,
) -> dict[str, Any]:
    """
    Execute 8-round plaintext FedAvg across the bank silos and record `Val_May` progression.

    Use: Person 1's pure-PyTorch reference FL baseline verifying Stage 4 round manifests,
         federated preprocessing, sample-weighted parameter aggregation, and delayed adaptation.
    How it works: Computes `CausalPreprocessor.from_federated_stats` strictly on `R1` local stats
                  (zero raw pooling), loads `initial_mlp_v1.pt`, and across `R1..R8` loads each
                  bank via `load_round_bank_split`, constructs `BankTransactionDataset` directly,
                  runs `local_epochs`, aggregates `sum((n_i / total_n) * theta_i)`, and evaluates
                  the global model on every bank's `Val_May`.
    Concepts: Sample-weighted FedAvg, delayed supervision, rare-client update dilution tracking.
    Places used: `_run_single_seed_protocol()`.
    Output: Before: round manifest & init checkpoint. After: round trace, arms, transfer & delay dicts.
    """
    r1_stats = [
        CausalPreprocessor.compute_local_stats(load_round_bank_split(manifest_dict, v2_dir, bank, "R1")[0])
        for bank in all_banks
    ]
    fed_prep = CausalPreprocessor.from_federated_stats(r1_stats)

    global_model = FedShieldMLP.load_checkpoint(init_ckpt, map_location="cpu")
    cfg = global_model.get_config()
    round_trace: list[dict[str, Any]] = []

    for r_idx, rid in enumerate(ROUND_IDS, start=1):
        global_vec = global_model.get_parameters_vector()
        client_vecs: list[np.ndarray] = []
        client_ns: list[int] = []
        client_meta: dict[str, dict[str, Any]] = {}

        for c_idx, bank in enumerate(all_banks):
            c_seed = int(seed) * 1000 + r_idx * 10 + c_idx
            bx, by, _ = load_round_bank_split(manifest_dict, v2_dir, bank, rid)
            ds = _build_scaled_dataset(bx, by, fed_prep)
            pos_w = compute_pos_weight(ds.y, max_weight=max_pos_weight)

            client_model = FedShieldMLP(
                input_dim=int(cfg["input_dim"]),
                hidden_dims=tuple(int(h) for h in cfg["hidden_dims"]),
                dropout=float(cfg["dropout"]),
            )
            client_model.set_parameters_vector(global_vec)
            _train_dataset_epochs(
                model=client_model,
                dataset=ds,
                pos_weight=pos_w,
                epochs=local_epochs,
                lr=lr,
                weight_decay=weight_decay,
                batch_size=batch_size,
                seed=c_seed,
            )

            n_i = int(len(ds))
            client_vecs.append(client_model.get_parameters_vector().astype(np.float64))
            client_ns.append(n_i)
            bank_m_info = manifest_dict["rounds"][rid]["banks"][bank]
            emg_cnt = int(bank_m_info.get("emerging_target_rows", bank_m_info.get("emerging_ato_rows", 0)))
            client_meta[bank] = {
                "n_samples": n_i,
                "pos_weight": round(float(pos_w), 4),
                "emerging_ato_rows": emg_cnt,
                "emerging_target_rows": emg_cnt,
                "known_fraud_rows": int(bank_m_info["known_fraud_rows"]),
                "genuine_rows": int(bank_m_info["genuine_rows"]),
            }

        total_n = float(sum(client_ns))
        for bank, n_i in zip(all_banks, client_ns):
            client_meta[bank]["aggregation_weight"] = round(float(n_i / total_n), 6)

        agg_vec = np.sum(
            [(float(n_i) / total_n) * vec for n_i, vec in zip(client_ns, client_vecs)],
            axis=0,
        ).astype(np.float32)
        global_model.set_parameters_vector(agg_vec)

        round_eval = _evaluate_banks_val(
            model=global_model,
            preprocessor=fed_prep,
            bank_val_cache=bank_val_cache,
            banks=all_banks,
            max_fpr=max_fpr,
            target_pattern=target_pattern,
            known_patterns=known_patterns,
        )
        round_trace.append(
            _summarize_round_entry(
                round_id=rid,
                round_meta=manifest_dict["rounds"][rid],
                by_bank_eval=round_eval,
                client_stats=client_meta,
                source_banks=source_banks,
                recipient_banks=recipient_banks,
            )
        )

    trace_by_id = {item["round_id"]: item for item in round_trace}
    adaptation_delay = compute_adaptation_delay(
        round_trace=round_trace,
        occurrence_round="R4",
        release_round="R5",
        threshold_gain=0.05,
        recipient_banks=recipient_banks,
    )
    transfer_vs_r3 = compute_cross_bank_transfer_summary(
        before_by_bank=trace_by_id["R3"]["by_bank"],
        after_by_bank=trace_by_id["R8"]["by_bank"],
        source_bank=source_banks,
        recipient_banks=recipient_banks,
    )
    transfer_vs_r4 = compute_cross_bank_transfer_summary(
        before_by_bank=trace_by_id["R4"]["by_bank"],
        after_by_bank=trace_by_id["R8"]["by_bank"],
        source_bank=source_banks,
        recipient_banks=recipient_banks,
    )

    return {
        "preprocessor_basis": "federated_R1_T0_known_only_no_raw_pooling",
        "local_epochs_per_round": int(local_epochs),
        "round_trace": round_trace,
        "fedavg_before_r3": {
            "arm_name": "fedavg_before_r3",
            "privacy_scope": "FEDERATED PLAINTEXT (PRE-EMERGENCE R3)",
            "round_id": "R3",
            "by_bank": trace_by_id["R3"]["by_bank"],
        },
        "fedavg_before": {
            "arm_name": "fedavg_before",
            "privacy_scope": "FEDERATED PLAINTEXT (PRE-EMERGENCE)",
            "round_id": "R4",
            "by_bank": trace_by_id["R4"]["by_bank"],
        },
        "fedavg_after": {
            "arm_name": "fedavg_after",
            "privacy_scope": "FEDERATED PLAINTEXT (POST-RELEASE)",
            "round_id": "R8",
            "by_bank": trace_by_id["R8"]["by_bank"],
        },
        "transfer_summary_r8_vs_r3": transfer_vs_r3,
        "transfer_summary_r8_vs_r4": transfer_vs_r4,
        "adaptation_delay": adaptation_delay,
    }


def _run_centralized_reference_arm(
    arm_name: str,
    privacy_scope: str,
    x_train_df: pd.DataFrame,
    y_train_df: pd.DataFrame,
    val_by_bank_map: dict[str, tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]],
    pooled_val_triplet: tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame],
    init_ckpt: str,
    seed: int,
    ref_epochs: int,
    batch_size: int,
    lr: float,
    weight_decay: float,
    max_pos_weight: float,
    max_fpr: float,
    n_train_emerging_ato: int,
    all_banks: Sequence[str] = ALL_BANKS,
    target_pattern: str = EMERGING_PATTERN,
    known_patterns: Sequence[str] = KNOWN_PATTERNS,
) -> dict[str, Any]:
    """
    Train and evaluate one centralized non-private pooled reference arm on `Val_May`.

    Use: Provides shared execution for `centralized_source_confirmed_ref` (pooled `R8` rows)
         and `centralized_pooled_ref` (full pooled `train` rows), isolating data centralization
         from federated aggregation effects.
    How it works: Fits centralized `CausalPreprocessor`, trains `FedShieldMLP` from `init_ckpt`
                  for `ref_epochs`, evaluates `by_bank` (`Val_May` per bank) and `pooled_val`
                  (`Val_May` combined), and attaches explicit `NON-PRIVATE POOLED REFERENCE` labels.
    Concepts: Non-private upper-bound / label-equivalence diagnostic reference.
    Places used: `_run_single_seed_protocol()`.
    Output: Before: pooled train DataFrames & `Val_May` splits. After: flagged reference arm dict.
    """
    prep = CausalPreprocessor().fit(x_train_df)
    dataset = _build_scaled_dataset(x_train_df, y_train_df, prep)
    pos_w = compute_pos_weight(dataset.y, max_weight=max_pos_weight)

    model = FedShieldMLP.load_checkpoint(init_ckpt, map_location="cpu")
    _train_dataset_epochs(
        model=model,
        dataset=dataset,
        pos_weight=pos_w,
        epochs=ref_epochs,
        lr=lr,
        weight_decay=weight_decay,
        batch_size=batch_size,
        seed=seed,
    )

    by_bank = _evaluate_banks_val(
        model=model,
        preprocessor=prep,
        bank_val_cache=val_by_bank_map,
        banks=all_banks,
        max_fpr=max_fpr,
        target_pattern=target_pattern,
        known_patterns=known_patterns,
    )
    pooled_val = _evaluate_split_scope(
        model=model,
        preprocessor=prep,
        x_df=pooled_val_triplet[0],
        y_df=pooled_val_triplet[1],
        m_df=pooled_val_triplet[2],
        max_fpr=max_fpr,
        target_pattern=target_pattern,
        known_patterns=known_patterns,
    )
    return {
        "arm_name": arm_name,
        "privacy_scope": privacy_scope,
        "privacy_warning": (
            "NON-PRIVATE POOLED REFERENCE: raw bank transaction records pooled centrally; "
            "comparison/diagnostic reference only, never privacy-preserving."
        ),
        "n_train": int(len(x_train_df)),
        "n_train_pos": int((dataset.y == 1.0).sum()),
        "n_train_emerging_ato": int(n_train_emerging_ato),
        "pos_weight": round(float(pos_w), 4),
        "epochs": int(ref_epochs),
        "by_bank": by_bank,
        "pooled_val": pooled_val,
    }


def _load_pooled_val_caches(
    v2_dir: str,
    banks: Sequence[str] = ALL_BANKS,
) -> tuple[
    dict[str, tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]],
    dict[str, tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]],
    tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame],
    tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame],
]:
    """
    Preload bank-local `Val_May` splits and centralized `Val_May` splits (`include_test=False`).

    Use: Eliminates redundant parquet disk reads across seeds and rounds while enforcing
         programmatic quarantine of held-out `Test_Jun`.
    How it works: Loads `split="val"` for all active banks via `load_bank_split(..., include_test=False)`
                  and `load_centralized_split(..., "val", include_test=False)`, slicing centralized
                  `Val_May` by `bank_id` and concatenating bank-local `Val_May` for `R8` pooled eval.
    Concepts: Zero-test-leakage validation caching.
    Places used: `run_stage4_protocol()`.
    Output: Before: `v2_dir` path. After: `(bank_val_cache, cent_val_by_bank, bank_val_pooled, cent_val_pooled)`.
    """
    bank_val_cache = {
        bank: load_bank_split(v2_dir, bank, "val", include_test=False)
        for bank in banks
    }
    bank_val_pooled = (
        pd.concat([bank_val_cache[b][0] for b in banks], ignore_index=True),
        pd.concat([bank_val_cache[b][1] for b in banks], ignore_index=True),
        pd.concat([bank_val_cache[b][2] for b in banks], ignore_index=True),
    )

    xc_va, yc_va, mc_va = load_centralized_split(v2_dir, "val", include_test=False)
    cent_val_by_bank: dict[str, tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]] = {}
    for bank in banks:
        mask = (mc_va["bank_id"] == bank).to_numpy()
        cent_val_by_bank[bank] = (
            xc_va.loc[mask].reset_index(drop=True),
            yc_va.loc[mask].reset_index(drop=True),
            mc_va.loc[mask].reset_index(drop=True),
        )
    return bank_val_cache, cent_val_by_bank, bank_val_pooled, (xc_va, yc_va, mc_va)


def _run_single_seed_protocol(
    v2_dir: str,
    scenario_dir: str,
    init_ckpt: str,
    bank_val_cache: dict[str, tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]],
    cent_val_by_bank: dict[str, tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]],
    bank_val_pooled: tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame],
    cent_val_pooled: tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame],
    cent_full_train: tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame],
    seed: int,
    fedavg_local_epochs: int,
    ref_epochs: int,
    batch_size: int,
    lr: float,
    weight_decay: float,
    max_pos_weight: float,
    max_fpr: float,
    spec: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """
    Execute the complete Stage 4 comparison protocol for a single random seed on `Val_May`.

    Use: Runs local-only baselines, 8-round FedAvg, and both non-private centralized references
         using seed `seed` and that seed's delayed-review manifest (`round_manifests_seed_{s}.json`).
    How it works: Resolves the seed manifest and active banks/pattern, runs `_run_local_only_arms`,
                  `_run_fedavg_protocol`, `centralized_source_confirmed_ref`, and `centralized_pooled_ref`,
                  then builds `build_stage4_comparison_table` and cross-bank transfer summaries.
    Concepts: End-to-end reproducible Stage 4 validation benchmark per seed.
    Places used: `run_stage4_protocol()`.
    Output: Before: dataset caches, paths, seed. After: complete seed result dict.
    """
    t0 = time.perf_counter()
    manifest_path = _resolve_manifest_path(scenario_dir, seed)
    manifest_dict = _read_json(manifest_path)
    eff_spec = spec or _resolve_protocol_spec(scenario_dir, manifest_dict=manifest_dict)
    all_banks = eff_spec["all_banks"]
    source_banks = eff_spec["source_banks"]
    recipient_banks = eff_spec["recipient_banks"]
    target_pattern = eff_spec["target_pattern"]
    known_patterns = eff_spec["known_patterns"]

    local_before_arm, source_after_arm = _run_local_only_arms(
        v2_dir=v2_dir,
        manifest_dict=manifest_dict,
        init_ckpt=init_ckpt,
        bank_val_cache=bank_val_cache,
        seed=seed,
        ref_epochs=ref_epochs,
        batch_size=batch_size,
        lr=lr,
        weight_decay=weight_decay,
        max_pos_weight=max_pos_weight,
        max_fpr=max_fpr,
        all_banks=all_banks,
        source_banks=source_banks,
        target_pattern=target_pattern,
        known_patterns=known_patterns,
    )

    fedavg_res = _run_fedavg_protocol(
        v2_dir=v2_dir,
        manifest_dict=manifest_dict,
        init_ckpt=init_ckpt,
        bank_val_cache=bank_val_cache,
        seed=seed,
        local_epochs=fedavg_local_epochs,
        batch_size=batch_size,
        lr=lr,
        weight_decay=weight_decay,
        max_pos_weight=max_pos_weight,
        max_fpr=max_fpr,
        all_banks=all_banks,
        source_banks=source_banks,
        recipient_banks=recipient_banks,
        target_pattern=target_pattern,
        known_patterns=known_patterns,
    )

    # Centralized source-confirmed R8 reference (NON-PRIVATE POOLED REFERENCE)
    r8_x_parts: list[pd.DataFrame] = []
    r8_y_parts: list[pd.DataFrame] = []
    r8_ato_total = 0
    for bank in all_banks:
        bx, by, bm = load_round_bank_split(manifest_dict, v2_dir, bank, "R8")
        r8_x_parts.append(bx)
        r8_y_parts.append(by)
        r8_ato_total += int((bm["fraud_type"].fillna("") == target_pattern).sum())
    x_r8_pooled = pd.concat(r8_x_parts, ignore_index=True)
    y_r8_pooled = pd.concat(r8_y_parts, ignore_index=True)

    cent_source_confirmed_arm = _run_centralized_reference_arm(
        arm_name="centralized_source_confirmed_ref",
        privacy_scope="NON-PRIVATE POOLED REFERENCE (R8 CONFIRMED)",
        x_train_df=x_r8_pooled,
        y_train_df=y_r8_pooled,
        val_by_bank_map=bank_val_cache,
        pooled_val_triplet=bank_val_pooled,
        init_ckpt=init_ckpt,
        seed=int(seed) * 100 + 501,
        ref_epochs=ref_epochs,
        batch_size=batch_size,
        lr=lr,
        weight_decay=weight_decay,
        max_pos_weight=max_pos_weight,
        max_fpr=max_fpr,
        n_train_emerging_ato=r8_ato_total,
        all_banks=all_banks,
        target_pattern=target_pattern,
        known_patterns=known_patterns,
    )

    # Centralized full-train reference (NON-PRIVATE POOLED REFERENCE)
    xc_tr, yc_tr, mc_tr = cent_full_train
    full_ato_total = int((mc_tr["fraud_type"].fillna("") == target_pattern).sum())
    cent_pooled_arm = _run_centralized_reference_arm(
        arm_name="centralized_pooled_ref",
        privacy_scope="NON-PRIVATE POOLED REFERENCE (FULL TRAIN)",
        x_train_df=xc_tr,
        y_train_df=yc_tr,
        val_by_bank_map=cent_val_by_bank,
        pooled_val_triplet=cent_val_pooled,
        init_ckpt=init_ckpt,
        seed=int(seed) * 100 + 502,
        ref_epochs=ref_epochs,
        batch_size=batch_size,
        lr=lr,
        weight_decay=weight_decay,
        max_pos_weight=max_pos_weight,
        max_fpr=max_fpr,
        n_train_emerging_ato=full_ato_total,
        all_banks=all_banks,
        target_pattern=target_pattern,
        known_patterns=known_patterns,
    )

    transfer_vs_local = compute_cross_bank_transfer_summary(
        before_by_bank=local_before_arm["by_bank"],
        after_by_bank=fedavg_res["fedavg_after"]["by_bank"],
        source_bank=source_banks,
        recipient_banks=recipient_banks,
    )

    arms_for_table = {
        "recipient_local_only_before": local_before_arm,
        "fedavg_before": fedavg_res["fedavg_before"],
        "fedavg_after": fedavg_res["fedavg_after"],
        "fedavg_before_r3": fedavg_res["fedavg_before_r3"],
        "centralized_source_confirmed_ref": cent_source_confirmed_arm,
        "centralized_pooled_ref": cent_pooled_arm,
    }
    comparison_table = build_stage4_comparison_table(
        arms_summary=arms_for_table,
        source_bank=source_banks,
        recipient_banks=recipient_banks,
    )

    src_before_emg = [local_before_arm["by_bank"][sb] for sb in source_banks]
    src_after_emg = [source_after_arm["metrics_by_source_bank"][sb] for sb in source_banks]
    src_b_rec = float(np.mean([m["emerging"]["recall_at_op"] for m in src_before_emg]))
    src_a_rec = float(np.mean([m["emerging"]["recall_at_op"] for m in src_after_emg]))
    src_b_ap = float(np.mean([m["emerging"]["emerging_ap"] for m in src_before_emg]))
    src_a_ap = float(np.mean([m["emerging"]["emerging_ap"] for m in src_after_emg]))
    source_progression = {
        "axis_local_r4_before": {
            "emerging_recall": src_b_rec,
            "emerging_ap": src_b_ap,
            "emerging_recall_at_2pct_fpr": float(np.mean([m["emerging"]["emerging_recall_at_2pct_fpr"] for m in src_before_emg])),
            "known_macro_recall": float(np.mean([m["known"]["known_macro_recall"] for m in src_before_emg])),
            "overall_ap": float(np.mean([m["overall"]["average_precision"] for m in src_before_emg])),
            "fpr": float(np.mean([m["overall"]["fpr"] for m in src_before_emg])),
        },
        "axis_local_r8_after": {
            "emerging_recall": src_a_rec,
            "emerging_ap": src_a_ap,
            "emerging_recall_at_2pct_fpr": float(np.mean([m["emerging"]["emerging_recall_at_2pct_fpr"] for m in src_after_emg])),
            "known_macro_recall": float(np.mean([m["known"]["known_macro_recall"] for m in src_after_emg])),
            "overall_ap": float(np.mean([m["overall"]["average_precision"] for m in src_after_emg])),
            "fpr": float(np.mean([m["overall"]["fpr"] for m in src_after_emg])),
        },
        "local_emerging_recall_gain": float(src_a_rec - src_b_rec),
        "local_emerging_ap_gain": float(src_a_ap - src_b_ap),
    }

    return {
        "seed": int(seed),
        "manifest_path": os.path.relpath(manifest_path, _ROOT).replace("\\", "/"),
        "runtime_sec": round(float(time.perf_counter() - t0), 3),
        "comparison_table": comparison_table,
        "source_local_progression": source_progression,
        "transfer_summaries": {
            "fedavg_r8_vs_r3": fedavg_res["transfer_summary_r8_vs_r3"],
            "fedavg_r8_vs_r4": fedavg_res["transfer_summary_r8_vs_r4"],
            "fedavg_r8_vs_local_before": transfer_vs_local,
        },
        "adaptation_delay": fedavg_res["adaptation_delay"],
        "round_trace": fedavg_res["round_trace"],
        "arms": {
            "recipient_local_only_before": local_before_arm,
            "source_local_only_after": source_after_arm,
            "fedavg_before_r3": fedavg_res["fedavg_before_r3"],
            "fedavg_before": fedavg_res["fedavg_before"],
            "fedavg_after": fedavg_res["fedavg_after"],
            "centralized_source_confirmed_ref": cent_source_confirmed_arm,
            "centralized_pooled_ref": cent_pooled_arm,
        },
    }


def _aggregate_mean_std(values: Sequence[Optional[float]]) -> Optional[dict[str, float]]:
    """
    Compute mean, sample/population std, min, and max across a sequence of optional floats.

    Use: Summarizes multi-seed metric stability cleanly without failing on `None` entries.
    How it works: Filters out `None` values, returns `None` if empty, otherwise computes
                  `mean`, `std` (ddof=0), `min`, and `max` rounded to 6 decimal places.
    Concepts: Multi-seed dispersion reporting.
    Places used: `_aggregate_multi_seed_results()`.
    Output: Before: sequence of optional floats. After: `{mean, std, min, max}` dict or `None`.
    """
    clean = [float(v) for v in values if v is not None]
    if not clean:
        return None
    arr = np.asarray(clean, dtype=np.float64)
    return {
        "mean": round(float(arr.mean()), 6),
        "std": round(float(arr.std(ddof=0)), 6),
        "min": round(float(arr.min()), 6),
        "max": round(float(arr.max()), 6),
    }


def _aggregate_multi_seed_results(
    per_seed_results: dict[str, dict[str, Any]],
    seeds: Sequence[int],
) -> dict[str, Any]:
    """
    Aggregate multi-seed comparison rows, round traces, and source progression into mean +/- std.

    Use: Produces cross-seed summary statistics for `stage4_protocol_val_results.json`.
    How it works: Groups comparison table rows by `arm_name`, round trace entries by `round_id`,
                  and `source_local_progression` scalars across seeds, calling `_aggregate_mean_std`.
    Concepts: Reproducible multi-seed aggregation across experimental arms and rounds.
    Places used: `run_stage4_protocol()`.
    Output: Before: per-seed result dicts. After: cross-seed summary dictionary.
    """
    seed_keys = [str(int(s)) for s in seeds]
    first_res = per_seed_results[seed_keys[0]]

    metric_cols = (
        "source_emerging_recall",
        "mean_recipient_emerging_recall",
        "worst_recipient_emerging_recall",
        "mean_recipient_transfer_gain",
        "mean_recipient_known_macro_recall",
        "mean_recipient_ap",
        "mean_recipient_fpr",
    )
    table_summary: list[dict[str, Any]] = []
    for row_idx, base_row in enumerate(first_res["comparison_table"]):
        arm_name = base_row["arm_name"]
        agg_row: dict[str, Any] = {
            "arm_name": arm_name,
            "privacy_scope": base_row["privacy_scope"],
        }
        for col in metric_cols:
            agg_row[col] = _aggregate_mean_std(
                [per_seed_results[sk]["comparison_table"][row_idx][col] for sk in seed_keys]
            )
        table_summary.append(agg_row)

    round_cols = (
        "source_emerging_recall",
        "source_emerging_ap",
        "mean_recipient_emerging_recall",
        "worst_recipient_emerging_recall",
        "mean_recipient_emerging_ap",
        "mean_recipient_known_macro_recall",
        "mean_recipient_ap",
        "mean_recipient_fpr",
    )
    round_summary: list[dict[str, Any]] = []
    for r_idx, base_r in enumerate(first_res["round_trace"]):
        entry: dict[str, Any] = {
            "round_id": base_r["round_id"],
            "round_index": base_r["round_index"],
            "stage": base_r["stage"],
            "phase": base_r["phase"],
            "cutoff": base_r["cutoff"],
        }
        for col in round_cols:
            entry[col] = _aggregate_mean_std(
                [per_seed_results[sk]["round_trace"][r_idx][col] for sk in seed_keys]
            )
        round_summary.append(entry)

    src_summary = {
        "axis_local_r4_before_emerging_recall": _aggregate_mean_std(
            [per_seed_results[sk]["source_local_progression"]["axis_local_r4_before"]["emerging_recall"] for sk in seed_keys]
        ),
        "axis_local_r8_after_emerging_recall": _aggregate_mean_std(
            [per_seed_results[sk]["source_local_progression"]["axis_local_r8_after"]["emerging_recall"] for sk in seed_keys]
        ),
        "axis_local_r4_before_emerging_ap": _aggregate_mean_std(
            [per_seed_results[sk]["source_local_progression"]["axis_local_r4_before"]["emerging_ap"] for sk in seed_keys]
        ),
        "axis_local_r8_after_emerging_ap": _aggregate_mean_std(
            [per_seed_results[sk]["source_local_progression"]["axis_local_r8_after"]["emerging_ap"] for sk in seed_keys]
        ),
        "local_emerging_recall_gain": _aggregate_mean_std(
            [per_seed_results[sk]["source_local_progression"]["local_emerging_recall_gain"] for sk in seed_keys]
        ),
    }

    return {
        "n_seeds": len(seed_keys),
        "seeds": [int(s) for s in seeds],
        "comparison_table_summary": table_summary,
        "round_trace_summary": round_summary,
        "source_local_progression_summary": src_summary,
    }


def _build_ckks_hook_spec(spec: Optional[dict[str, Any]] = None) -> dict[str, Any]:
    """
    Build the structured Person 2 CKKS integration specification for `stage4_protocol_val_results.json`.

    Use: Documents the exact JSON drop-in contract so Person 2 can insert `ckks_fedavg_after`
         (aka `recipient_ckks_after` silo outputs) into `build_stage4_comparison_table` seamlessly.
    How it works: Emits canonical arm keys, privacy scope tag, required `evaluate_scope_with_patterns`
                  per-bank dictionary structure, locked `Val_May` evaluation constraint, and a copy-paste
                  Python snippet parameterized by active scenario ID and banks.
    Concepts: Clean Person 1 <-> Person 2 FL/CKKS evaluation handoff interface.
    Places used: `run_stage4_protocol()`.
    Output: Before: optional spec dict. After: structured CKKS hook specification dict.
    """
    eff_banks = (spec or {}).get("all_banks", ALL_BANKS)
    sid = (spec or {}).get("scenario_id", "emerging_ato_v1")
    return {
        "canonical_arm_key": "ckks_fedavg_after",
        "person2_alias": "recipient_ckks_after",
        "privacy_scope": "FEDERATED CKKS ENCRYPTED (POST-RELEASE)",
        "required_eval_split": "val",
        "include_test": False,
        "required_inputs": {
            "round_manifest": f"data/versions/dataset_v2/scenarios/{sid}/round_manifests_seed_{{seed}}.json",
            "initial_checkpoint": "models_export/handoff_p2/initial_mlp_v1.pt",
            "federated_scaler_basis": "CausalPreprocessor.from_federated_stats on R1 local stats (no raw pooling)",
            "threshold_policy": "select_threshold_for_max_fpr(y_val_bank, y_prob_val_bank, max_fpr=0.02)",
        },
        "expected_arm_payload_schema": {
            "arm_name": "ckks_fedavg_after",
            "privacy_scope": "FEDERATED CKKS ENCRYPTED (POST-RELEASE)",
            "round_id": "R8",
            "by_bank": {
                bank: "<output of evaluate_scope_with_patterns(y_val, y_prob_val, meta_val, threshold=thr_val)>"
                for bank in eff_banks
            },
        },
        "integration_snippet": (
            "from src.fraud_ml.evaluation import build_stage4_comparison_table, compute_cross_bank_transfer_summary\n"
            "arms = {k: v for k, v in protocol_results['per_seed']['42']['arms'].items() if k != 'source_local_only_after'}\n"
            "arms['ckks_fedavg_after'] = {'privacy_scope': 'FEDERATED CKKS ENCRYPTED (POST-RELEASE)', 'by_bank': ckks_r8_by_bank}\n"
            "table_rows = build_stage4_comparison_table(arms)\n"
            "ckks_transfer = compute_cross_bank_transfer_summary(arms['fedavg_before']['by_bank'], ckks_r8_by_bank)"
        ),
    }


def run_stage4_protocol(
    v2_dir: str = DEFAULT_V2_DIR,
    scenario_dir: str = DEFAULT_SCENARIO_DIR,
    init_ckpt: str = DEFAULT_INIT_CKPT,
    output_json: str = DEFAULT_OUTPUT_JSON,
    seeds: Sequence[int] = DEFAULT_SEEDS,
    fedavg_local_epochs: int = FEDAVG_LOCAL_EPOCHS,
    ref_epochs: int = REFERENCE_EPOCHS,
    batch_size: int = 256,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    max_pos_weight: float = 50.0,
    max_fpr: float = 0.02,
    torch_threads: int = 2,
) -> dict[str, Any]:
    """
    Execute the complete Stage 4 reference verification protocol across `seeds` on `Val_May`.

    Use: Primary programmatic & CLI entrypoint verifying local-only, round-by-round FedAvg, and
         non-private centralized arms on any configured scenario without ever touching `Test_Jun`.
    How it works: Sets CPU thread count, resolves `scenario_config.json` (banks, pattern, mode),
                  caches `Val_May` (`include_test=False`) and centralized full `train` (`include_test=False`),
                  runs `_run_single_seed_protocol` per seed, aggregates multi-seed statistics, attaches the
                  `ckks_fedavg_after` hook, and persists results JSON.
    Concepts: Privacy-bounded FL scenario verification, test-split quarantine, honest empirical reporting.
    Places used: `main()`, Stage 4 verification checks.
    Output: Before: dataset/scenario paths & hyperparameters. After: complete results dict & JSON file.
    """
    t_total_start = time.perf_counter()
    if int(torch_threads) > 0:
        torch.set_num_threads(int(torch_threads))

    seed_list = [int(s) for s in seeds]
    if not seed_list:
        raise ValueError("seeds must contain at least one integer seed.")

    first_manifest = _read_json(_resolve_manifest_path(scenario_dir, seed_list[0]))
    spec = _resolve_protocol_spec(scenario_dir, manifest_dict=first_manifest)
    bank_val_cache, cent_val_by_bank, bank_val_pooled, cent_val_pooled = _load_pooled_val_caches(
        v2_dir, banks=spec["all_banks"]
    )
    cent_full_train = load_centralized_split(v2_dir, "train", include_test=False)

    per_seed: dict[str, dict[str, Any]] = {}
    for seed in seed_list:
        per_seed[str(seed)] = _run_single_seed_protocol(
            v2_dir=v2_dir,
            scenario_dir=scenario_dir,
            init_ckpt=init_ckpt,
            bank_val_cache=bank_val_cache,
            cent_val_by_bank=cent_val_by_bank,
            bank_val_pooled=bank_val_pooled,
            cent_val_pooled=cent_val_pooled,
            cent_full_train=cent_full_train,
            seed=seed,
            fedavg_local_epochs=fedavg_local_epochs,
            ref_epochs=ref_epochs,
            batch_size=batch_size,
            lr=lr,
            weight_decay=weight_decay,
            max_pos_weight=max_pos_weight,
            max_fpr=max_fpr,
            spec=spec,
        )

    multi_seed_agg = _aggregate_multi_seed_results(per_seed, seed_list)
    canonical_seed = 42 if 42 in seed_list else int(seed_list[0])
    canonical_key = str(canonical_seed)
    total_runtime = round(float(time.perf_counter() - t_total_start), 3)

    src_banks = list(spec["source_banks"])
    payload: dict[str, Any] = {
        "protocol_version": "1.0.0",
        "scenario_id": spec["scenario_id"],
        "confirmations_mode": spec["confirmations_mode"],
        "target_pattern": spec["target_pattern"],
        "source_bank": src_banks[0] if len(src_banks) == 1 else ",".join(src_banks),
        "source_banks": src_banks,
        "recipient_banks": list(spec["recipient_banks"]),
        "evaluation_split": "val",
        "val_split_touched": True,
        "test_split_touched": False,
        "seeds": seed_list,
        "canonical_seed": canonical_seed,
        "total_runtime_sec": total_runtime,
        "hyperparameters": {
            "architecture": "FedShieldMLP(33 -> 64 -> 32 -> 1, dropout=0.15)",
            "initial_checkpoint": os.path.relpath(init_ckpt, _ROOT).replace("\\", "/"),
            "optimizer": "AdamW",
            "lr": float(lr),
            "weight_decay": float(weight_decay),
            "loss": "BCEWithLogitsLoss",
            "max_pos_weight": float(max_pos_weight),
            "batch_size": int(batch_size),
            "fedavg_local_epochs": int(fedavg_local_epochs),
            "local_and_centralized_epochs": int(ref_epochs),
            "threshold_policy": "select_threshold_for_max_fpr(..., max_fpr=0.02) per scope Val_May",
            "max_fpr": float(max_fpr),
            "fedavg_aggregation": "sample_count_weighted_mean: sum((n_i / total_n) * theta_i)",
        },
        "multi_seed_aggregate": multi_seed_agg,
        "canonical_comparison_table": per_seed[canonical_key]["comparison_table"],
        "ckks_fedavg_after_hook": _build_ckks_hook_spec(spec),
        "per_seed": per_seed,
    }

    if output_json:
        _write_json(output_json, payload)
    return payload


def _print_summary(res: dict[str, Any]) -> None:
    """
    Print a concise ASCII-safe summary of Stage 4 comparison arms and FedAvg round progression.

    Use: Displays verified `Val_May` comparison rows, source local gain, and round trace on stdout.
    How it works: Formats multi-seed mean +/- std comparison rows and canonical seed round trace.
    Concepts: Readable CLI verification output.
    Places used: `main()`.
    Output: Before: complete protocol result dict. After: formatted stdout summary.
    """
    print(
        f"=== Stage 4 Protocol Verification (Val_May ONLY | test_split_touched={res['test_split_touched']} "
        f"| seeds={res['seeds']} | time={res['total_runtime_sec']:.2f}s) ==="
    )
    print("\n--- Multi-Seed Comparison Table (mean +/- std) ---")
    for row in res["multi_seed_aggregate"]["comparison_table_summary"]:
        src_r = row["source_emerging_recall"]
        rec_m = row["mean_recipient_emerging_recall"]
        rec_w = row["worst_recipient_emerging_recall"]
        gain = row["mean_recipient_transfer_gain"]
        k_m = row["mean_recipient_known_macro_recall"]
        ap_m = row["mean_recipient_ap"]
        fpr_m = row["mean_recipient_fpr"]
        gain_str = f"{gain['mean']:+.4f}" if gain is not None else "   N/A "
        src_str = f"{src_r['mean']:.4f}" if src_r is not None else "  N/A "
        print(
            f"  {row['arm_name']:32s} [{row['privacy_scope']:42s}] "
            f"Axis={src_str} RecMean={rec_m['mean']:.4f}+/-{rec_m['std']:.4f} "
            f"Worst={rec_w['mean']:.4f} Gain={gain_str} "
            f"Known={k_m['mean']:.4f} AP={ap_m['mean']:.4f} FPR={fpr_m['mean']:.4f}"
        )

    c_seed = str(res["canonical_seed"])
    sp = res["per_seed"][c_seed]["source_local_progression"]
    print(
        f"\n--- Source Bank Local Progression (seed={c_seed}, Axis R4 -> R8) ---\n"
        f"  Axis R4 (0 ATO): emg_rec={sp['axis_local_r4_before']['emerging_recall']:.4f}, "
        f"emg_ap={sp['axis_local_r4_before']['emerging_ap']:.4f}\n"
        f"  Axis R8 (ATO)  : emg_rec={sp['axis_local_r8_after']['emerging_recall']:.4f}, "
        f"emg_ap={sp['axis_local_r8_after']['emerging_ap']:.4f} "
        f"(gain={sp['local_emerging_recall_gain']:+.4f})"
    )

    src_label = res.get("source_bank", SOURCE_BANK)
    src_first = (res.get("source_banks") or [SOURCE_BANK])[0]
    print(f"\n--- FedAvg Round Trace (seed={c_seed}, Val_May) ---")
    for r in res["per_seed"][c_seed]["round_trace"]:
        ax_w = sum(r["client_stats"][b]["aggregation_weight"] for b in (res.get("source_banks") or [src_first]))
        ax_ato = sum(r["client_stats"][b].get("emerging_target_rows", r["client_stats"][b]["emerging_ato_rows"]) for b in (res.get("source_banks") or [src_first]))
        print(
            f"  {r['round_id']} ({r['cutoff']}): {src_label}_w={ax_w:.3f} Target={ax_ato:2d} | "
            f"Src_rec={r['source_emerging_recall']:.4f} RecMean={r['mean_recipient_emerging_recall']:.4f} "
            f"Worst={r['worst_recipient_emerging_recall']:.4f} EmgAP={r['mean_recipient_emerging_ap']:.4f} "
            f"Known={r['mean_recipient_known_macro_recall']:.4f}"
        )


def main(argv: Optional[Sequence[str]] = None) -> None:
    """
    Parse CLI arguments, run the Stage 4 protocol verification, and print summary metrics.

    Use: CLI entrypoint for `python -m src.fraud_ml.experiments.run_stage4_protocol`.
    How it works: Parses optional paths, seeds, and hyperparameters via `argparse`, runs
                  `run_stage4_protocol()`, and prints `_print_summary()`.
    Concepts: Reproducible Stage 4 protocol CLI runner.
    Places used: `__main__` block.
    Output: Before: optional CLI args. After: JSON results written to disk and stdout summary.
    """
    parser = argparse.ArgumentParser(description="FedShield Stage 4 emerging-fraud protocol runner (Val_May only)")
    parser.add_argument("--v2-dir", default=DEFAULT_V2_DIR)
    parser.add_argument("--scenario-dir", default=DEFAULT_SCENARIO_DIR)
    parser.add_argument("--init-ckpt", default=DEFAULT_INIT_CKPT)
    parser.add_argument("--output-json", default=DEFAULT_OUTPUT_JSON)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(DEFAULT_SEEDS))
    parser.add_argument("--fedavg-local-epochs", type=int, default=FEDAVG_LOCAL_EPOCHS)
    parser.add_argument("--ref-epochs", type=int, default=REFERENCE_EPOCHS)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--max-pos-weight", type=float, default=50.0)
    parser.add_argument("--max-fpr", type=float, default=0.02)
    parser.add_argument("--torch-threads", type=int, default=2)
    args = parser.parse_args(argv)

    res = run_stage4_protocol(
        v2_dir=args.v2_dir,
        scenario_dir=args.scenario_dir,
        init_ckpt=args.init_ckpt,
        output_json=args.output_json,
        seeds=args.seeds,
        fedavg_local_epochs=args.fedavg_local_epochs,
        ref_epochs=args.ref_epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        weight_decay=args.weight_decay,
        max_pos_weight=args.max_pos_weight,
        max_fpr=args.max_fpr,
        torch_threads=args.torch_threads,
    )
    _print_summary(res)


if __name__ == "__main__":
    main()
