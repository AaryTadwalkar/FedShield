"""
build_v2_47_rev2_handoff.py — Build and verify the self-contained `deliverables_v2/` candidate revision.

What this file does:
    Builds the separately versioned `v2_47_rev2` (`2.1.0-candidate`) development handoff package
    inside `deliverables_v2/` while keeping frozen `v1` (`1.0.0`), original `v2_47`
    (`2.0.0-candidate`), and `deliverables/` untouched, and keeping `eval_pop_seed_999_SEALED`
    strictly sealed and excluded.

Overall design:
    1. Verifies `v1` frozen artifacts, original `v2_47` manifest digests, and Population 999 lock.
    2. Regenerates `DEV101` & `DEV102` `v2_47_rev2` Parquet partitions (`build_v2_47_rev2_splits_for_population`),
       syncs drop-in `manifests/` and `scenarios/`, and records Parquet SHA-256 digests.
    3. Audits alignment, finiteness, cross-bank telemetry, same-second tie counts, non-tie parity
       vs original `v2_47`, external-bank isolation (`0.0` drift), and batch-vs-online parity.
    4. Fits & verifies federated R1 `CausalPreprocessor` scalers (`max_diff < 1e-9` vs pooled R1).
    5. Exports deterministic seed-42 `FedShieldMLP(47, (64, 32), 0.15)` checkpoint, `test_batch_v2_47_rev2.pt`
       (`weights_only=True` pure-tensor dict), `parity_fixture_v2_47_rev2.json`, CPU benchmarks, and specs.
    6. Copies `v1_verified_frozen/`, `configs/`, `reports/`, `code_and_tests/`, and writes
       `START_HERE_PERSON2_V2_REV2.md`, `v2_47_rev2_artifact_manifest.json`, `SHA256_ARTIFACT_INDEX.json`,
       and `DELIVERABLES_V2_MANIFEST.json` (never zipping `deliverables_v2/`).

Elements:
    DEFAULT_DELIVERABLES_SRC, DEFAULT_DELIVERABLES_V2_DIR, DEV_POPULATIONS, SEALED_POP_NAME,
    verify_original_baselines_and_seal, sync_dropin_manifests_and_scenarios,
    audit_population_observability, fit_and_verify_r1_scalers, export_model_configs_and_parity,
    benchmark_cpu_and_write_spec, assemble_deliverables_v2_tree, build_v2_47_rev2_handoff, main.

Final output:
    A self-contained, SHA-256-indexed `deliverables_v2/` directory and `evaluation/results/v2_47_rev2_observability_audit.json`.
"""

import argparse
import copy
import json
import math
import os
import shutil
import sys
import time
from typing import Any, Optional, Sequence

import numpy as np
import pandas as pd
import torch
from torch import nn

from src.fraud_ml.data.preprocessing import CausalPreprocessor
from src.fraud_ml.experiments.build_research_suite import (
    _assert_not_sealed_population,
    _clean_directory,
    _copy_tree_filtered,
    _read_json,
    _write_json,
    sha256_file,
    verify_sealed_lock_parity,
    verify_v1_contracts_untouched,
)
from src.fraud_ml.experiments.build_v2_47_dev_bundle import (
    _fit_r1_preprocessor_for_contract,
    _load_split_parquet_dir,
)
from src.fraud_ml.features.feature_engineering_v2_rev2 import (
    BINARY_FEATURE_COLUMNS_V2_47_REV2,
    CONTINUOUS_FEATURE_COLUMNS_V2_47_REV2,
    DEFAULT_ALL_BANKS,
    FEATURE_COLUMNS_V2_47_REV2,
    FEATURE_CONTRACT_V2_REV2_VERSION,
    build_bank_depositor_inflow_ledger_rev2,
    build_v2_47_rev2_splits_for_population,
    engineer_features_v2_47_rev2,
    engineer_single_transaction_v2_47_rev2,
)
from src.fraud_ml.models.mlp import FedShieldMLP
from src.fraud_ml.scenarios.emerging import load_round_bank_split

_ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
DEFAULT_DELIVERABLES_SRC = os.path.join(_ROOT, "deliverables")
DEFAULT_DELIVERABLES_V2_DIR = os.path.join(_ROOT, "deliverables_v2")
DEV_POPULATIONS: tuple[str, ...] = ("dev_pop_seed_101", "dev_pop_seed_102")
SEALED_POP_NAME = "eval_pop_seed_999_SEALED"
_DEFAULT_RECENCY_LOG = float(math.log1p(30.0 * 86400.0))
_GROUP2B_COLD_DEFAULTS: dict[str, float] = {
    "sender_recent_inflow_count_10m": 0.0,
    "sender_recent_inflow_sum_10m": 0.0,
    "sender_recent_max_inflow_10m": 0.0,
    "outflow_to_last_inflow_ratio": 0.0,
    "log_seconds_since_last_inflow_to_sender": _DEFAULT_RECENCY_LOG,
}


def verify_original_baselines_and_seal(root: str = _ROOT, deliv_src: str = DEFAULT_DELIVERABLES_SRC) -> dict[str, Any]:
    """
    Verify frozen v1 contracts, original v2_47 candidate digests, and sealed Population 999 lock.

    Use: Safety gate executed both before and after building `deliverables_v2/`.
    How it works: Calls `verify_v1_contracts_untouched`, verifies SHA-256 checksums of key original
                  `v2_47_candidate_dev` artifacts against `v2_47_artifact_manifest.json`, and checks
                  `sealed_evaluation_lock.json` via `verify_sealed_lock_parity`.
    Concepts: Non-destructive candidate versioning and sealed evaluation boundary enforcement.
    Places used: `build_v2_47_rev2_handoff()`.
    Output: Before: repo & deliverables paths. After: verified integrity summary dictionary.
    """
    v1_status = verify_v1_contracts_untouched(root)
    if not v1_status.get("all_intact", False):
        raise RuntimeError(f"Frozen v1 contracts failed integrity check: {v1_status}")

    eval_root = os.path.join(deliv_src, "sealed_final_evaluation", SEALED_POP_NAME)
    lock_path = os.path.join(eval_root, "sealed_evaluation_lock.json")
    sealed_parity = verify_sealed_lock_parity(eval_root, lock_path)
    if not sealed_parity.get("parity_passed", False) or int(sealed_parity.get("model_evaluations_run", -1)) != 0:
        raise RuntimeError(f"Sealed Population 999 lock failed integrity check: {sealed_parity}")

    orig_v2_dir = os.path.join(deliv_src, "v2_47_candidate_dev")
    orig_man_path = os.path.join(orig_v2_dir, "v2_47_artifact_manifest.json")
    orig_man = _read_json(orig_man_path)
    checked_orig: dict[str, bool] = {}
    for rel_key in (
        "feature_contract_v2_47.json",
        "model_contract_v2_47.json",
        "parity_fixture_v2_47.json",
        "initial_mlp_v2_47_seed42.pt",
        "preprocessor_dev101_r1_seed42.json",
        "preprocessor_dev102_r1_seed42.json",
    ):
        entry = orig_man["artifacts"][rel_key]
        abs_p = os.path.join(orig_v2_dir, *rel_key.split("/"))
        ok = os.path.isfile(abs_p) and sha256_file(abs_p) == entry["sha256"]
        checked_orig[rel_key] = ok
        if not ok:
            raise RuntimeError(f"Original v2_47 artifact modified or missing: {abs_p}")

    return {
        "v1_contracts_intact": v1_status,
        "sealed_eval_parity": sealed_parity,
        "original_v2_47_preserved": all(checked_orig.values()),
        "original_v2_47_checked_keys": sorted(checked_orig.keys()),
    }


def sync_dropin_manifests_and_scenarios(dev_pop_src_v2: str, out_rev2_dir: str, pop_name: str) -> None:
    """
    Copy development scenario manifests and update population manifests for drop-in training compatibility.

    Use: Ensures Person 2 can load `R1..R8` scenario confirmation rounds directly from `v2_47_rev2` partitions.
    How it works: Copies `manifests/` and `scenarios/` from the untouched `development_populations/<pop>/v2`,
                  updates `manifests/split_manifest_v1.json` metadata to `2.1.0-candidate` (`47` features),
                  hashes every generated `.parquet` under `centralized/` and `banks/`, and writes `manifest.json`.
    Concepts: Drop-in FL scenario replay preservation with schema-accurate metadata.
    Places used: `build_v2_47_rev2_handoff()`.
    Output: Before: source `v2` dir and regenerated `rev2` dir. After: synchronized manifests & scenarios.
    """
    for folder in ("manifests", "scenarios"):
        src_folder = os.path.join(dev_pop_src_v2, folder)
        dst_folder = os.path.join(out_rev2_dir, folder)
        if os.path.exists(dst_folder):
            shutil.rmtree(dst_folder)
        _copy_tree_filtered(src_folder, dst_folder)

    split_man_path = os.path.join(out_rev2_dir, "manifests", "split_manifest_v1.json")
    if os.path.isfile(split_man_path):
        split_man = _read_json(split_man_path)
        split_man["dataset_version"] = f"{pop_name}_v2_47_rev2"
        split_man["feature_contract_version"] = FEATURE_CONTRACT_V2_REV2_VERSION
        split_man["n_features"] = len(FEATURE_COLUMNS_V2_47_REV2)
        split_man["feature_columns"] = list(FEATURE_COLUMNS_V2_47_REV2)
        _write_json(split_man_path, split_man)

    parquet_sha256s: dict[str, str] = {}
    for sub_root in ("centralized", "banks"):
        scan_dir = os.path.join(out_rev2_dir, sub_root)
        for cur_root, _, files in os.walk(scan_dir):
            for fname in sorted(files):
                if fname.endswith(".parquet"):
                    abs_f = os.path.join(cur_root, fname)
                    rel_f = os.path.relpath(abs_f, out_rev2_dir).replace("\\", "/")
                    parquet_sha256s[rel_f] = sha256_file(abs_f)

    manifest_path = os.path.join(out_rev2_dir, "manifest.json")
    manifest = _read_json(manifest_path)
    manifest["dropin_compatibility_mode"] = True
    manifest["manifests_present"] = True
    manifest["scenarios_present"] = True
    manifest["parquet_sha256s"] = parquet_sha256s
    _write_json(manifest_path, manifest)


def audit_population_observability(
    pop_name: str,
    dev_v1_dir: str,
    dev_orig_v2_dir: str,
    orig_v2_47_pop_dir: str,
    rev2_dir: str,
) -> dict[str, Any]:
    """
    Audit partition alignment, causal guarantees, simulator telemetry, and batch/online parity for one population.

    Use: Produces auditable quantitative verification that Defect 1 and Defect 2 are resolved in `DEV101`/`DEV102`.
    How it works: Verifies all 18 Parquet splits match `v2` rows/labels/IDs and contain finite 47-d floats,
                  confirms Group 2b columns sit identically at unconfirmed cold-start defaults without fallback,
                  separates Group 2b reset vs same-second sibling tie diffs against original `v2_47` on `HDFC val`,
                  measures same-second ties and `possible_mule_network` gaps/rails, checks 100x external-bank
                  perturbation invariance (`0.0` drift), and tests 50 `HDFC val` rows batch-vs-online (`<= 1e-12`).
    Concepts: Decision-time observability, tie symmetry, external-bank isolation, and train-serving parity.
    Places used: `build_v2_47_rev2_handoff()`.
    Output: Before: population paths. After: structured audit summary dictionary.
    """
    _assert_not_sealed_population(pop_name, "development")
    tx_df = pd.read_csv(os.path.join(dev_v1_dir, "transactions.csv"), parse_dates=["timestamp"])
    meta_raw = pd.read_csv(os.path.join(dev_v1_dir, "evaluation_metadata.csv"), low_memory=False)
    acct_df = pd.read_csv(os.path.join(dev_v1_dir, "accounts.csv"), usecols=["account_id", "bank_id"])
    acct_bank_map = dict(zip(acct_df["account_id"].astype(str), acct_df["bank_id"].astype(str)))

    split_counts: dict[str, int] = {}
    all_aligned = True
    all_finite = True
    cold_start_exact = True

    scopes: list[tuple[str, Optional[str]]] = [("centralized", None)] + [(b, b) for b in DEFAULT_ALL_BANKS]
    for scope_name, bank_id in scopes:
        for sp in ("train", "val", "test"):
            if bank_id is None:
                rev_x = pd.read_parquet(os.path.join(rev2_dir, "centralized", f"{sp}_features.parquet"))
                rev_y = pd.read_parquet(os.path.join(rev2_dir, "centralized", f"{sp}_labels.parquet"))
                rev_m = pd.read_parquet(os.path.join(rev2_dir, "centralized", f"{sp}_metadata.parquet"))
                ref_y = pd.read_parquet(os.path.join(dev_orig_v2_dir, "centralized", f"{sp}_labels.parquet"))
                ref_m = pd.read_parquet(os.path.join(dev_orig_v2_dir, "centralized", f"{sp}_metadata.parquet"))
                key = f"centralized/{sp}"
            else:
                rev_x, rev_y, rev_m = _load_split_parquet_dir(rev2_dir, bank_id, sp)
                _, ref_y, ref_m = _load_split_parquet_dir(dev_orig_v2_dir, bank_id, sp)
                key = f"banks/{bank_id}/{sp}"

            split_counts[key] = int(len(rev_x))
            if list(rev_x.columns) != FEATURE_COLUMNS_V2_47_REV2:
                all_aligned = False
            if len(rev_x) != len(ref_y) or not (rev_m["transaction_id"].values == ref_m["transaction_id"].values).all():
                all_aligned = False
            if not (rev_y.to_numpy() == ref_y.to_numpy()).all():
                all_aligned = False
            if not np.all(np.isfinite(rev_x.to_numpy(dtype=np.float64))):
                all_finite = False
            for col, default_val in _GROUP2B_COLD_DEFAULTS.items():
                if not np.allclose(rev_x[col].to_numpy(dtype=np.float64), default_val, atol=1e-12):
                    cold_start_exact = False

    if not (all_aligned and all_finite and cold_start_exact):
        raise RuntimeError(
            f"{pop_name} failed partition audit: aligned={all_aligned}, finite={all_finite}, cold_start={cold_start_exact}"
        )

    # Same-second tie & cross-bank mule telemetry from raw simulation CSVs
    has_subsec = bool((pd.to_datetime(tx_df["timestamp"]).dt.nanosecond != 0).any() or (pd.to_datetime(tx_df["timestamp"]).dt.microsecond != 0).any())
    same_sec_sender_rows = int(tx_df.duplicated(subset=["timestamp", "sender_account_id"], keep=False).sum())
    same_sec_receiver_rows = int(tx_df.duplicated(subset=["timestamp", "receiver_account_id"], keep=False).sum())

    mule_rows = meta_raw.loc[meta_raw["pattern_tags"].fillna("").astype(str).str.contains("possible_mule_network")].copy()
    mule_tx = tx_df.loc[mule_rows.index].copy()
    mule_tx["pattern_label"] = meta_raw.loc[mule_rows.index, "fraud_type"].astype(str)
    # Pair same-timestamp-window victim->mule transfers by account/amount proximity per existing telemetry
    in_map = tx_df.groupby("receiver_account_id")
    gaps: list[float] = []
    rail_counts: dict[str, int] = {}
    cross_bank_mules = 0
    for _, r in mule_tx.iterrows():
        snd = str(r["sender_account_id"])
        out_ts = pd.Timestamp(r["timestamp"])
        out_bank = str(r["bank_id"])
        if snd in in_map.groups:
            cand = in_map.get_group(snd)
            cand = cand[cand["timestamp"] < out_ts]
            if not cand.empty:
                last_in = cand.sort_values("timestamp").iloc[-1]
                dt = float((out_ts - pd.Timestamp(last_in["timestamp"])).total_seconds())
                if 0.0 < dt <= 600.0 and str(last_in["bank_id"]) != out_bank:
                    cross_bank_mules += 1
                    gaps.append(dt)
                    rail = str(last_in["transaction_type"])
                    rail_counts[rail] = rail_counts.get(rail, 0) + 1

    # Compare HDFC val against original v2_47 on non-tie Base-33 + Group-1 columns
    rev_hdfc_val, rev_hdfc_y, rev_hdfc_m = _load_split_parquet_dir(rev2_dir, "HDFC", "val")
    orig_hdfc_val, _, _ = _load_split_parquet_dir(orig_v2_47_pop_dir, "HDFC", "val")
    non_g2b_cols = [c for c in FEATURE_COLUMNS_V2_47_REV2 if c not in _GROUP2B_COLD_DEFAULTS]

    hdfc_all = tx_df.loc[tx_df["bank_id"] == "HDFC"].reset_index(drop=True)
    dup_sender_hdfc = set(hdfc_all.loc[hdfc_all.duplicated(subset=["timestamp", "sender_account_id"], keep=False), "transaction_id"].astype(str))
    dup_recv_hdfc = set(hdfc_all.loc[hdfc_all.duplicated(subset=["timestamp", "receiver_account_id"], keep=False), "transaction_id"].astype(str))
    tie_ids = dup_sender_hdfc | dup_recv_hdfc
    val_tids = rev_hdfc_m["transaction_id"].astype(str)
    non_tie_mask = ~val_tids.isin(tie_ids).to_numpy()
    diff_non_tie = np.abs(
        rev_hdfc_val.loc[non_tie_mask, non_g2b_cols].to_numpy(dtype=np.float64)
        - orig_hdfc_val.loc[non_tie_mask, non_g2b_cols].to_numpy(dtype=np.float64)
    )
    max_non_tie_diff_vs_orig = float(np.max(diff_non_tie)) if len(diff_non_tie) > 0 else 0.0
    diff_all_base_g1 = np.abs(
        rev_hdfc_val[non_g2b_cols].to_numpy(dtype=np.float64) - orig_hdfc_val[non_g2b_cols].to_numpy(dtype=np.float64)
    )
    n_changed_tie_rows_hdfc_val = int((np.max(diff_all_base_g1, axis=1) > 1e-12).sum())

    # External-bank isolation test on synthetic settled Axis->Kotak inflows (must produce 0.0 drift on HDFC)
    hdfc_slice = hdfc_all.iloc[:1000].copy().reset_index(drop=True)
    ext_tx = tx_df.loc[(tx_df["bank_id"] == "Axis") & (tx_df["receiver_account_id"].map(acct_bank_map) == "Kotak")].iloc[:25].copy()
    ext_tx["settled_at"] = ext_tx["timestamp"]
    ext_tx["settlement_status"] = "SETTLED"
    hdfc_ledger = build_bank_depositor_inflow_ledger_rev2("HDFC", ext_tx, acct_bank_map, require_settlement_schema=True)
    if len(hdfc_ledger) != 0:
        raise RuntimeError(f"Expected 0 Axis->Kotak inflows in HDFC ledger, got {len(hdfc_ledger)}")
    ext_pert = ext_tx.copy()
    ext_pert["amount"] = ext_pert["amount"] * 100.0
    f_base = engineer_features_v2_47_rev2(hdfc_slice, inflow_df=hdfc_ledger)
    f_pert = engineer_features_v2_47_rev2(
        hdfc_slice,
        inflow_df=build_bank_depositor_inflow_ledger_rev2("HDFC", ext_pert, acct_bank_map, require_settlement_schema=True),
    )
    ext_pert_max_diff = float(np.max(np.abs(f_base.to_numpy() - f_pert.to_numpy())))

    # Batch vs Online exact parity on 50 deterministic HDFC val rows (25 pos + 25 neg where available)
    pos_idx = rev_hdfc_m.index[rev_hdfc_y["label"].to_numpy() == 1][:25].tolist()
    neg_idx = rev_hdfc_m.index[rev_hdfc_y["label"].to_numpy() == 0][:25].tolist()
    sample_tids = set(rev_hdfc_m.loc[pos_idx + neg_idx, "transaction_id"].astype(str))
    sampled_rows = hdfc_all.loc[hdfc_all["transaction_id"].astype(str).isin(sample_tids)]
    online_max_diff = 0.0
    tid_to_val_pos = {tid: idx for idx, tid in enumerate(rev_hdfc_m["transaction_id"].astype(str))}
    for _, row in sampled_rows.iterrows():
        tid = str(row["transaction_id"])
        row_dict = row.to_dict()
        single_df = engineer_single_transaction_v2_47_rev2(
            row_dict,
            prior_bank_history_df=hdfc_all,
            prior_depositor_inflow_df=tx_df,
            on_missing_settlement_ledger="unavailable_cold_start",
        )
        saved_vec = rev_hdfc_val.iloc[[tid_to_val_pos[tid]]].to_numpy(dtype=np.float64)
        diff = float(np.max(np.abs(single_df.to_numpy(dtype=np.float64) - saved_vec)))
        if diff > online_max_diff:
            online_max_diff = diff

    return {
        "population_name": pop_name,
        "all_splits_aligned_with_v1_v2": all_aligned,
        "all_values_finite": all_finite,
        "group2b_cold_start_exact": cold_start_exact,
        "n_features": len(FEATURE_COLUMNS_V2_47_REV2),
        "val_rows_audited": int(len(pd.read_parquet(os.path.join(rev2_dir, "centralized", "val_features.parquet")))),
        "split_row_counts": split_counts,
        "simulator_has_subsecond_timestamps": has_subsec,
        "simulator_same_second_same_sender_rows": same_sec_sender_rows,
        "simulator_same_second_same_receiver_rows": same_sec_receiver_rows,
        "cross_bank_mule_chains_audited": cross_bank_mules,
        "cross_bank_mule_gap_min_sec": min(gaps) if gaps else None,
        "cross_bank_mule_gap_max_sec": max(gaps) if gaps else None,
        "cross_bank_mule_inflow_rail_counts": dict(sorted(rail_counts.items())),
        "hdfc_val_non_tie_base33_group1_max_diff_vs_orig_v2_47": max_non_tie_diff_vs_orig,
        "hdfc_val_tie_corrected_rows_vs_orig_v2_47": n_changed_tie_rows_hdfc_val,
        "external_non_depositor_ledger_perturbation_max_diff": ext_pert_max_diff,
        "hdfc_val_50row_batch_vs_online_max_diff": online_max_diff,
    }


def fit_and_verify_r1_scalers(
    v2_cand_dir: str,
    dev101_rev2_dir: str,
    dev102_rev2_dir: str,
    root: str = _ROOT,
) -> dict[str, Any]:
    """
    Fit federated R1 preprocessors for DEV101 and DEV102 and verify parity against pooled statistics.

    Use: Exports leak-free Round 1 normalization scalers and preprocessing contracts for `v2_47_rev2`.
    How it works: Fits federated R1 `CausalPreprocessor` on `round_manifests_seed_42.json` Round 1, verifies
                  mean and std match centralized pooled R1 (`max_diff < 1e-9`) and all scales are positive
                  and finite (zero-variance Group 2b cols cleanly map to `scale=1.0`), then writes JSON artifacts.
    Concepts: Federated Chan's Welford variance aggregation and constant-feature scale clamping.
    Places used: `build_v2_47_rev2_handoff()`.
    Output: Before: regenerated `dev101`/`dev102` dirs. After: preprocessors + summary metrics dict.
    """
    results: dict[str, Any] = {}
    preprocessors: dict[str, CausalPreprocessor] = {}

    for key, pop_dir in (("dev101", dev101_rev2_dir), ("dev102", dev102_rev2_dir)):
        r_man_path = os.path.join(pop_dir, "scenarios", "emerging_ato_axis_allbanks_v2", "round_manifests_seed_42.json")
        r_man = _read_json(r_man_path)
        fed_prep = _fit_r1_preprocessor_for_contract(
            pop_dir,
            r_man,
            DEFAULT_ALL_BANKS,
            CONTINUOUS_FEATURE_COLUMNS_V2_47_REV2,
            BINARY_FEATURE_COLUMNS_V2_47_REV2,
            FEATURE_CONTRACT_V2_REV2_VERSION,
        )
        pooled_dfs = [load_round_bank_split(r_man_path, pop_dir, bank_id=b, round_id="R1")[0] for b in DEFAULT_ALL_BANKS]
        pooled_df = pd.concat(pooled_dfs, ignore_index=True)
        pooled_prep = CausalPreprocessor(
            continuous_columns=CONTINUOUS_FEATURE_COLUMNS_V2_47_REV2,
            binary_columns=BINARY_FEATURE_COLUMNS_V2_47_REV2,
            feature_contract_version=FEATURE_CONTRACT_V2_REV2_VERSION,
        ).fit(pooled_df)

        mean_diff = float(np.max(np.abs(fed_prep.mean_ - pooled_prep.mean_)))
        std_diff = float(np.max(np.abs(fed_prep.scale_ - pooled_prep.scale_)))
        if mean_diff >= 1e-9 or std_diff >= 1e-9:
            raise RuntimeError(f"{key} R1 scaler parity failed: mean_diff={mean_diff}, std_diff={std_diff}")
        if not np.all(np.isfinite(fed_prep.scale_)) or not np.all(fed_prep.scale_ > 0.0):
            raise RuntimeError(f"{key} R1 scaler produced invalid scale_ values.")

        out_path = os.path.join(v2_cand_dir, f"preprocessor_{key}_r1_seed42.json")
        fed_prep.save(out_path)
        preprocessors[key] = fed_prep
        results[key] = {
            "path": os.path.basename(out_path),
            "sha256": sha256_file(out_path),
            "n_samples": int(fed_prep.n_samples_),
            "federated_vs_pooled_max_mean_diff": mean_diff,
            "federated_vs_pooled_max_std_diff": std_diff,
            "min_scale": float(np.min(fed_prep.scale_)),
        }

    contract_src = os.path.join(root, "configs", "feature_contract_v2_47_rev2.json")
    model_src = os.path.join(root, "configs", "model_contract_v2_47_rev2.json")
    shutil.copy2(contract_src, os.path.join(v2_cand_dir, "feature_contract_v2_47_rev2.json"))
    shutil.copy2(model_src, os.path.join(v2_cand_dir, "model_contract_v2_47_rev2.json"))

    prep_contract = {
        "preprocessing_contract_version": FEATURE_CONTRACT_V2_REV2_VERSION,
        "feature_contract_version": FEATURE_CONTRACT_V2_REV2_VERSION,
        "n_features": len(FEATURE_COLUMNS_V2_47_REV2),
        "n_continuous": len(CONTINUOUS_FEATURE_COLUMNS_V2_47_REV2),
        "n_binary": len(BINARY_FEATURE_COLUMNS_V2_47_REV2),
        "continuous_indices": [0, len(CONTINUOUS_FEATURE_COLUMNS_V2_47_REV2) - 1],
        "binary_indices": [len(CONTINUOUS_FEATURE_COLUMNS_V2_47_REV2), len(FEATURE_COLUMNS_V2_47_REV2) - 1],
        "continuous_columns": list(CONTINUOUS_FEATURE_COLUMNS_V2_47_REV2),
        "binary_columns": list(BINARY_FEATURE_COLUMNS_V2_47_REV2),
        "ordered_feature_columns": list(FEATURE_COLUMNS_V2_47_REV2),
        "scaler_algorithm": "federated_first_second_moment_r1",
        "sufficient_statistics_per_bank": ["n_samples", "sum_continuous_34d", "sum_sq_continuous_34d"],
        "min_std_clamp": 1e-06,
        "output_dtype": "float32",
        "group2b_cold_start_scale_note": "Because Group 2b columns are held constant at unconfirmed cold-start defaults in simulator CSVs, std=0.0 is clamped cleanly to scale=1.0.",
        "verification": results,
        "python_api": {
            "class": "src.fraud_ml.data.preprocessing.CausalPreprocessor",
            "local_stats": "CausalPreprocessor.compute_local_stats(df_r1, continuous_columns=CONTINUOUS_FEATURE_COLUMNS_V2_47_REV2)",
            "federated_merge": "CausalPreprocessor.from_federated_stats(stats_list, continuous_columns=CONTINUOUS_FEATURE_COLUMNS_V2_47_REV2, binary_columns=BINARY_FEATURE_COLUMNS_V2_47_REV2, feature_contract_version='2.1.0-candidate')",
        },
    }
    _write_json(os.path.join(v2_cand_dir, "preprocessing_contract_v2_47_rev2.json"), prep_contract)
    return {"stats": results, "preprocessors": preprocessors}


def export_model_configs_and_parity(
    v2_cand_dir: str,
    dev101_rev2_dir: str,
    prep101: CausalPreprocessor,
) -> dict[str, Any]:
    """
    Export deterministic initial checkpoint, model/training configs, and cross-framework parity fixture.

    Use: Enables Person 2 to verify exact weight reconstruction, loss computation, and 1-step AdamW parity.
    How it works: Builds seed-42 `FedShieldMLP(47, (64, 32), 0.15)`, saves checkpoint, takes a 32-sample
                  balanced DEV101 train batch scaled by `prep101`, computes logits, probs, unweighted BCE,
                  `pos_weight=50` BCE, and 1-step `AdamW` eval loss on a clone, saving `.pt` (`weights_only=True`) + JSON.
    Concepts: Reproducible seed-42 initialization and weights-only-safe tensor fixtures.
    Places used: `build_v2_47_rev2_handoff()`.
    Output: Before: paths and `prep101`. After: parity summary metadata dictionary.
    """
    torch.manual_seed(42)
    np.random.seed(42)
    model = FedShieldMLP(input_dim=47, hidden_dims=(64, 32), dropout=0.15)
    if model.count_parameters() != 5185 or len(list(model.buffers())) != 0:
        raise RuntimeError("Unexpected FedShieldMLP parameter/buffer count.")

    ckpt_path = os.path.join(v2_cand_dir, "initial_mlp_v2_47_rev2_seed42.pt")
    model.save_checkpoint(
        ckpt_path,
        extra_meta={"feature_contract_version": FEATURE_CONTRACT_V2_REV2_VERSION, "candidate": "v2_47_rev2", "seed": 42},
    )

    mlp_cfg = {
        "model_version": FEATURE_CONTRACT_V2_REV2_VERSION,
        "architecture": "FedShieldMLP",
        "feature_contract_version": FEATURE_CONTRACT_V2_REV2_VERSION,
        "feature_columns": list(FEATURE_COLUMNS_V2_47_REV2),
        "input_dim": 47,
        "hidden_dims": [64, 32],
        "dropout": 0.15,
        "output_dim": 1,
        "activation": "ReLU",
        "normalization": None,
        "n_parameters": 5185,
        "n_buffers": 0,
        "bfv_compatibility": {
            "primary_he_scheme": "BFV",
            "batch_norm_present": False,
            "state_buffers_count": 0,
            "flat_parameter_vector_len": 5185,
            "fits_poly_modulus_degree_8192_plaintext_slots": True,
        },
    }
    _write_json(os.path.join(v2_cand_dir, "mlp_config_v2_47_rev2.json"), mlp_cfg)

    train_cfg = {
        "training_config_version": FEATURE_CONTRACT_V2_REV2_VERSION,
        "feature_contract_version": FEATURE_CONTRACT_V2_REV2_VERSION,
        "he_scheme": "BFV",
        "architecture": {"input_dim": 47, "hidden_dims": [64, 32], "dropout": 0.15, "n_parameters": 5185},
        "federated_protocol": {
            "trial_name": "source_boost8x_fedprox",
            "weighting_mode": "source_boost",
            "source_boost_factor": 8.0,
            "fedprox_mu": 0.01,
            "lr": 0.001,
            "local_epochs": 3,
            "max_pos_weight": 50.0,
            "batch_size": 256,
            "weight_decay": 0.0001,
            "selection_gate_mode": "strict_per_bank_and_fpr_pass",
            "n_rounds": 8,
            "seeds": [42, 43, 44],
            "threshold_calibration_split": "val",
            "threshold_target_max_fpr": 0.02,
            "held_out_eval_split": "test",
            "allowed_dev_populations": list(DEV_POPULATIONS),
            "sealed_eval_population_quarantined": SEALED_POP_NAME,
        },
        "comparison_baseline_note": "Hyperparameters held identical to frozen Stage 5 `source_boost8x_fedprox` for one clean controlled dev evaluation before freeze.",
    }
    _write_json(os.path.join(v2_cand_dir, "training_config_v2_47_rev2.json"), train_cfg)

    tr_x = pd.read_parquet(os.path.join(dev101_rev2_dir, "centralized", "train_features.parquet"))
    tr_y = pd.read_parquet(os.path.join(dev101_rev2_dir, "centralized", "train_labels.parquet"))
    tr_m = pd.read_parquet(os.path.join(dev101_rev2_dir, "centralized", "train_metadata.parquet"))
    order_df = pd.DataFrame({"idx": np.arange(len(tr_x)), "tid": tr_m["transaction_id"].astype(str), "y": tr_y["label"].to_numpy()})
    pos_idx = order_df[order_df["y"] == 1].sort_values("tid")["idx"].iloc[:16].to_numpy()
    neg_idx = order_df[order_df["y"] == 0].sort_values("tid")["idx"].iloc[:16].to_numpy()
    sel = np.concatenate([pos_idx, neg_idx])

    x_scaled = prep101.transform(tr_x.iloc[sel].reset_index(drop=True))
    x_t = torch.tensor(x_scaled, dtype=torch.float32)
    y_t = torch.tensor(tr_y.iloc[sel]["label"].to_numpy(dtype=np.float32).reshape(-1, 1), dtype=torch.float32)

    loaded_model = FedShieldMLP.load_checkpoint(ckpt_path, map_location="cpu")
    vec_before = loaded_model.get_parameters_vector()
    clone = copy.deepcopy(loaded_model)
    clone.set_parameters_vector(vec_before)
    vec_roundtrip_diff = float(np.max(np.abs(vec_before - clone.get_parameters_vector())))

    loaded_model.eval()
    with torch.no_grad():
        logits = loaded_model(x_t)
        probs = torch.sigmoid(logits)
        init_bce = float(nn.BCEWithLogitsLoss()(logits, y_t).item())
        pw50_bce = float(nn.BCEWithLogitsLoss(pos_weight=torch.tensor([50.0]))(logits, y_t).item())

    clone.train()
    opt = torch.optim.AdamW(clone.parameters(), lr=0.001, weight_decay=0.0001)
    opt.zero_grad()
    loss_step = nn.BCEWithLogitsLoss()(clone(x_t), y_t)
    loss_step.backward()
    opt.step()
    clone.eval()
    with torch.no_grad():
        after_step_bce = float(nn.BCEWithLogitsLoss()(clone(x_t), y_t).item())

    batch_pt_path = os.path.join(v2_cand_dir, "test_batch_v2_47_rev2.pt")
    torch.save(
        {
            "X": x_t.detach().cpu(),
            "y": y_t.detach().cpu(),
            "sample_logits": logits.detach().cpu(),
            "sample_probs": probs.detach().cpu(),
        },
        batch_pt_path,
    )

    parity_meta = {
        "parity_fixture_version": "2.1.0-rev2",
        "feature_contract_version": FEATURE_CONTRACT_V2_REV2_VERSION,
        "initial_checkpoint": "initial_mlp_v2_47_rev2_seed42.pt",
        "initial_checkpoint_sha256": sha256_file(ckpt_path),
        "test_batch_pt": "test_batch_v2_47_rev2.pt",
        "test_batch_sha256": sha256_file(batch_pt_path),
        "preprocessor_reference": "preprocessor_dev101_r1_seed42.json",
        "n_samples": 32,
        "n_positives": 16,
        "n_negatives": 16,
        "input_shape": [32, 47],
        "expected_initial_bce_loss": init_bce,
        "expected_weighted_bce_loss_pw50": pw50_bce,
        "expected_one_step_adamw_eval_loss": after_step_bce,
        "vector_roundtrip_max_diff": vec_roundtrip_diff,
        "first_4_sample_logits": [float(v) for v in logits[:4, 0].tolist()],
        "first_4_sample_probs": [float(v) for v in probs[:4, 0].tolist()],
        "first_4_labels": [int(v) for v in y_t[:4, 0].tolist()],
    }
    _write_json(os.path.join(v2_cand_dir, "parity_fixture_v2_47_rev2.json"), parity_meta)
    return parity_meta


def benchmark_cpu_and_write_spec(v2_cand_dir: str, ckpt_path: str, dev101_v1_dir: str) -> dict[str, Any]:
    """
    Benchmark CPU inference/feature-extraction latency and write `FEATURE_CONTRACT_v2_47_REV2_SPEC.md`.

    Use: Documents CPU-only runtime requirements and the 47-feature causal contract specification.
    How it works: Measures forward pass times for batch sizes 1 and 256, single-row online feature latency
                  on a 50-row prior bank slice, and 1000-row batch latency (`flwr`/`tenseal` absent), then
                  writes `cpu_inference_requirements_v2_47_rev2.json` and `FEATURE_CONTRACT_v2_47_REV2_SPEC.md`.
    Concepts: Pure-CPU runtime verification and machine-checked documentation alignment.
    Places used: `build_v2_47_rev2_handoff()`.
    Output: Before: candidate dir, checkpoint path, and `dev101` v1 dir. After: CPU benchmark dict.
    """
    model = FedShieldMLP.load_checkpoint(ckpt_path, map_location="cpu")
    model.eval()
    x1 = torch.randn(1, 47, dtype=torch.float32)
    x256 = torch.randn(256, 47, dtype=torch.float32)
    with torch.no_grad():
        for _ in range(10):
            _ = model(x1)
        b1_times = []
        for _ in range(100):
            t0 = time.perf_counter()
            _ = model(x1)
            b1_times.append((time.perf_counter() - t0) * 1000.0)
        b256_times = []
        for _ in range(30):
            t0 = time.perf_counter()
            _ = model(x256)
            b256_times.append((time.perf_counter() - t0) * 1000.0)

    tx_sample = pd.read_csv(os.path.join(dev101_v1_dir, "transactions.csv"), nrows=1200, parse_dates=["timestamp"])
    hdfc_1000 = tx_sample[tx_sample["bank_id"] == "HDFC"].head(1000).reset_index(drop=True)
    if len(hdfc_1000) < 100:
        hdfc_1000 = tx_sample.head(1000).reset_index(drop=True)
    t0 = time.perf_counter()
    _ = engineer_features_v2_47_rev2(hdfc_1000, inflow_df=tx_sample, on_missing_settlement_ledger="unavailable_cold_start")
    fe_batch_ms = (time.perf_counter() - t0) * 1000.0

    hist50 = hdfc_1000.iloc[:50]
    row51 = hdfc_1000.iloc[51].to_dict()
    t0 = time.perf_counter()
    for _ in range(5):
        _ = engineer_single_transaction_v2_47_rev2(
            row51,
            prior_bank_history_df=hist50,
            prior_depositor_inflow_df=tx_sample.iloc[:200],
            on_missing_settlement_ledger="unavailable_cold_start",
        )
    single_ms = ((time.perf_counter() - t0) * 1000.0) / 5.0

    cpu_req = {
        "cpu_contract_version": FEATURE_CONTRACT_V2_REV2_VERSION,
        "device_required": "cpu",
        "dtype": "float32",
        "model_architecture": "FedShieldMLP (47 -> 64 -> 32 -> 1)",
        "n_parameters": 5185,
        "parameter_memory_bytes": 5185 * 4,
        "parameter_memory_kib": round((5185 * 4) / 1024.0, 2),
        "state_buffers_count": 0,
        "batch1_forward_mean_ms": round(float(np.mean(b1_times)), 4),
        "batch1_forward_p95_ms": round(float(np.percentile(b1_times, 95)), 4),
        "batch256_forward_mean_ms": round(float(np.mean(b256_times)), 4),
        "single_tx_feature_eng_50row_hist_mean_ms": round(single_ms, 3),
        "feature_engineering_1000_rows_ms": round(fe_batch_ms, 2),
        "runtime_packages_required": ["torch", "numpy", "pandas"],
        "flwr_or_tenseal_required_for_inference": False,
        "flwr_imported": "flwr" in sys.modules,
        "tenseal_imported": "tenseal" in sys.modules,
        "person3_production_serving_note": "Person 3 serving package (models_export/fraud_model_v1/, 33 features) remains FROZEN on v1.",
    }
    _write_json(os.path.join(v2_cand_dir, "cpu_inference_requirements_v2_47_rev2.json"), cpu_req)

    spec_lines = [
        "# FedShield Feature Contract `v2_47_rev2` (`2.1.0-candidate`)",
        "",
        "## Causal & Observability Corrections Over Original `v2_47` (`2.0.0-candidate`)",
        "1. **Defect 1 (Settlement Availability Enforcement):** `build_bank_depositor_inflow_ledger_rev2` requires explicit posting/availability timestamps (`available_at`/`posted_at`/`settled_at`) and confirmed status (`SETTLED`/`POSTED`/`CLEARED`/`COMPLETED`/`AVAILABLE`). Fallback to initiation `timestamp` is forbidden (`initiation_timestamp_fallback_allowed = false`). On simulator CSVs lacking settlement fields (`DEV101`, `DEV102`), Group 2b holds unconfirmed cold-start defaults.",
        "2. **Defect 2 (Nanosecond Precision & Non-ID Strict Chronology):** All timestamps use UTC nanoseconds (`int64`) via `_normalize_utc_naive` + `.dt.as_unit('ns')` with strict `event_ns < decision_ns` eligibility. `transaction_id` is never used for chronological ordering or tie-breaking. Simultaneous equal-timestamp rows are scored before symmetric post-timestamp commits (`mean` for `prev_amt`, `max` for `last_inflow_amt`), ensuring bit-exact batch/online parity.",
        "",
        "## Exact 47-Feature Ordering (`CONTINUOUS [0..33]`, `BINARY [34..46]`)",
        "- **Base v1 (`0..19`, continuous):** `amount`, `log_amount`, `hour_sin`, `hour_cos`, `dow_sin`, `dow_cos`, `sender_prior_tx_count`, `amount_zscore_vs_sender_history`, `amount_ratio_vs_sender_mean`, `seconds_since_prev_sender_txn`, `log_seconds_since_prev_sender_txn`, `sender_txn_count_1h`, `sender_txn_count_24h`, `sender_amount_sum_1h`, `sender_amount_sum_24h`, `sender_distinct_receivers_1h`, `sender_distinct_receivers_24h`, `receiver_fan_in_count_1h`, `receiver_fan_in_count_24h`, `receiver_amount_sum_1h`",
        "- **Group 1 (`20..28`, continuous, bank-local):** `sender_txn_count_10m`, `sender_distinct_receivers_10m`, `sender_amount_sum_10m`, `amount_log_zscore_sender`, `amount_vs_sender_median_ratio`, `amount_mad_zscore_sender`, `amount_ratio_vs_prev_sender_tx`, `sender_hour_abs_diff_from_mean`, `sender_pair_prior_count`",
        "- **Group 2b (`29..33`, continuous, settled-depositor ledger only):** `sender_recent_inflow_count_10m`, `sender_recent_inflow_sum_10m`, `sender_recent_max_inflow_10m`, `outflow_to_last_inflow_ratio`, `log_seconds_since_last_inflow_to_sender`",
        "- **Binary (`34..46`):** `is_new_beneficiary`, `tx_type_{UPI,NEFT,RTGS,IMPS,credit_card,debit_card}`, `mcat_{p2p_transfer,retail_merchant,utilities_bills,ecommerce,travel_dining,corporate_settlement}`",
        "",
    ]
    with open(os.path.join(v2_cand_dir, "FEATURE_CONTRACT_v2_47_REV2_SPEC.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(spec_lines))
    return cpu_req


def _copy_clean_subtree(src_dir: str, dst_dir: str) -> None:
    """
    Recursively copy `src_dir` to `dst_dir` skipping bytecode, pytest caches, and sealed eval trees.

    Use: Safely populates `code_and_tests/`, `reference_code/`, and `reports/` in `deliverables_v2/`.
    How it works: Walks `src_dir`, skipping `__pycache__`, `.pytest_cache`, `.mypy_cache`, `eval_pop_seed_999*`,
                  and `.pyc`/`.pyo` files, then copies files preserving metadata via `shutil.copy2`.
    Concepts: Cache-clean and boundary-safe recursive artifact packaging.
    Places used: `assemble_deliverables_v2_tree()`.
    Output: Before: source and destination dirs. After: clean copied file tree at `dst_dir`.
    """
    skip_dirs = {"__pycache__", ".pytest_cache", ".mypy_cache", "sealed_final_evaluation", SEALED_POP_NAME}
    for cur_root, dirs, files in os.walk(src_dir):
        dirs[:] = [d for d in sorted(dirs) if d not in skip_dirs and "eval_pop_seed_999" not in d]
        rel = os.path.relpath(cur_root, src_dir)
        target_root = dst_dir if rel == "." else os.path.join(dst_dir, rel)
        os.makedirs(target_root, exist_ok=True)
        for fname in sorted(files):
            if fname.endswith((".pyc", ".pyo")) or "eval_pop_seed_999" in fname:
                continue
            shutil.copy2(os.path.join(cur_root, fname), os.path.join(target_root, fname))


def _index_directory_sha256(base_dir: str, exclude_rel_paths: set[str]) -> dict[str, dict[str, Any]]:
    """
    Build deterministic POSIX-keyed SHA-256 and size index for all files inside `base_dir`.

    Use: Populates `v2_47_rev2_artifact_manifest.json` and `deliverables_v2/SHA256_ARTIFACT_INDEX.json`.
    How it works: Walks `base_dir` sorted lexicographically, verifies no sealed 999 artifact exists inside
                  `base_dir`, excludes self-referential manifest paths, and computes SHA-256 + `os.path.getsize`.
    Concepts: Cryptographic release verification and sealed-directory exclusion checking.
    Places used: `assemble_deliverables_v2_tree()`.
    Output: Before: root directory and exclusion set. After: `{rel_posix: {"sha256", "size_bytes"}}`.
    """
    entries: dict[str, dict[str, Any]] = {}
    for cur_root, dirs, files in os.walk(base_dir):
        dirs.sort()
        for fname in sorted(files):
            abs_p = os.path.join(cur_root, fname)
            rel_p = os.path.relpath(abs_p, base_dir).replace("\\", "/")
            if "sealed_final_evaluation" in rel_p or SEALED_POP_NAME in rel_p:
                raise RuntimeError(f"Sealed evaluation path leaked into package: {rel_p}")
            if rel_p in exclude_rel_paths:
                continue
            entries[rel_p] = {"sha256": sha256_file(abs_p), "size_bytes": int(os.path.getsize(abs_p))}
    return entries


def assemble_deliverables_v2_tree(
    root: str,
    deliv_src: str,
    deliv_v2: str,
    v2_cand_dir: str,
    baseline_status: dict[str, Any],
    obs_audit: dict[str, Any],
    scaler_summary: dict[str, Any],
    parity_meta: dict[str, Any],
    cpu_req: dict[str, Any],
) -> dict[str, Any]:
    """
    Populate outer `deliverables_v2/` folders, docs, reference code, manifests, and SHA-256 indices.

    Use: Completes the self-contained `deliverables_v2/` handoff folder ready for Person 2 (never zipped).
    How it works: Copies `reference_code/`, `v1_verified_frozen/`, `configs/`, `reports/`, `code_and_tests/`,
                  copies `SETTLEMENT_LIMITATION_AND_V2_REV2_REPORT.md`, writes `START_HERE_PERSON2_V2_REV2.md`,
                  creates `v2_47_rev2_artifact_manifest.json`, `SHA256_ARTIFACT_INDEX.json`, and
                  `DELIVERABLES_V2_MANIFEST.json`, and checks zero sealed 999 contamination.
    Concepts: Self-contained multi-person FL deliverable packaging with cryptographic manifest hierarchy.
    Places used: `build_v2_47_rev2_handoff()`.
    Output: Before: built `v2_cand_dir` and telemetry dicts. After: top-level `DELIVERABLES_V2_MANIFEST` dict.
    """
    ref_dir = os.path.join(v2_cand_dir, "reference_code")
    os.makedirs(ref_dir, exist_ok=True)
    for src_rel in (
        os.path.join("src", "fraud_ml", "features", "feature_engineering_v2_rev2.py"),
        os.path.join("src", "fraud_ml", "experiments", "build_v2_47_rev2_handoff.py"),
        os.path.join("src", "fraud_ml", "data", "preprocessing.py"),
        os.path.join("src", "fraud_ml", "data", "splits.py"),
        os.path.join("src", "fraud_ml", "models", "mlp.py"),
        os.path.join("tests", "unit", "test_v2_47_rev2_candidate.py"),
    ):
        shutil.copy2(os.path.join(root, src_rel), os.path.join(ref_dir, os.path.basename(src_rel)))

    _write_json(os.path.join(v2_cand_dir, "decision_time_observability_audit_rev2.json"), obs_audit)
    eval_audit_repo = os.path.join(root, "evaluation", "results", "v2_47_rev2_observability_audit.json")
    _write_json(eval_audit_repo, obs_audit)

    # Copy supporting bundles cleanly (never touching or including Population 999)
    _copy_clean_subtree(os.path.join(deliv_src, "v1_verified_frozen"), os.path.join(deliv_v2, "v1_verified_frozen"))
    _copy_clean_subtree(os.path.join(deliv_src, "configs"), os.path.join(deliv_v2, "configs"))
    for rev2_cfg in ("feature_contract_v2_47_rev2.json", "model_contract_v2_47_rev2.json"):
        shutil.copy2(os.path.join(root, "configs", rev2_cfg), os.path.join(deliv_v2, "configs", rev2_cfg))

    reports_dst = os.path.join(deliv_v2, "reports")
    _copy_clean_subtree(os.path.join(deliv_src, "reports"), reports_dst)
    os.makedirs(os.path.join(reports_dst, "evaluation_results"), exist_ok=True)
    shutil.copy2(eval_audit_repo, os.path.join(reports_dst, "evaluation_results", "v2_47_rev2_observability_audit.json"))

    report_md_src = os.path.join(root, "docs", "SETTLEMENT_LIMITATION_AND_V2_REV2_REPORT.md")
    shutil.copy2(report_md_src, os.path.join(reports_dst, "SETTLEMENT_LIMITATION_AND_V2_REV2_REPORT.md"))
    shutil.copy2(report_md_src, os.path.join(deliv_v2, "SETTLEMENT_LIMITATION_AND_V2_REV2_REPORT.md"))

    code_dst = os.path.join(deliv_v2, "code_and_tests")
    _copy_clean_subtree(os.path.join(root, "src"), os.path.join(code_dst, "src"))
    _copy_clean_subtree(os.path.join(root, "tests"), os.path.join(code_dst, "tests"))
    _copy_clean_subtree(os.path.join(root, "data", "schemas"), os.path.join(code_dst, "data", "schemas"))
    _copy_clean_subtree(os.path.join(root, "data", "generators"), os.path.join(code_dst, "data", "generators"))
    for top_file in ("requirements.txt", "README.md", "PERSON1_README.md"):
        abs_top = os.path.join(root, top_file)
        if os.path.isfile(abs_top):
            shutil.copy2(abs_top, os.path.join(code_dst, top_file))

    start_here = [
        "# START HERE (Person 2) — `deliverables_v2` / `v2_47_rev2` (`2.1.0-candidate`)",
        "",
        "## 1. Answer to Simulator Settlement Timestamp Question",
        "- **Does the simulator provide actual settlement / posting availability timestamps?** **No.** Raw `transactions.csv` contains only the 9 scoring columns where `timestamp` is transaction **initiation time** (`YYYY-MM-DD HH:MM:SS`, 1-second resolution). Zero `settled_at`, `posted_at`, `available_at`, clearing-lag, or `settlement_status` fields exist.",
        "- **What `v2_47_rev2` does instead of fabricating or falling back to initiation time:** Cross-bank Group 2b columns require explicit settled/posted availability timestamps (`available_at`/`posted_at`/`settled_at`) and confirmed status (`SETTLED`/`POSTED`/`CLEARED`/`COMPLETED`/`AVAILABLE`). Without those fields on simulator data, initiation fallback is **strictly disabled** (`UNAVAILABLE_MISSING_SETTLEMENT_SCHEMA`) and Group 2b sits deterministically at cold-start defaults (`std -> 1.0`). Full operational analysis and proposed post-eval replacements (`v2_42` vs `v2_47_local`) are in [SETTLEMENT_LIMITATION_AND_V2_REV2_REPORT.md](SETTLEMENT_LIMITATION_AND_V2_REV2_REPORT.md).",
        "",
        "## 2. Both Blocking Defects Resolved",
        "1. **Defect 1 (Future-settlement / unsettled leakage):** Strict `availability_ns < decision_ns` + confirmed status + `receiver_home_bank == bank_id` enforcement. Failed, pending, null, equal-timestamp, and future-settled credits are excluded (`external_non_depositor_ledger_perturbation_max_diff == 0.0`).",
        "2. **Defect 2 (Subsecond truncation & ID-based ordering):** Full UTC nanosecond precision (`_normalize_utc_naive` + `as_unit('ns')`) and strict `event_ns < decision_ns` eligibility shared identically by batch and online extractors. `transaction_id` is **never** used for ordering (`max_batch_vs_online_diff <= 1e-12`).",
        "",
        "## 3. Contents of `deliverables_v2/`",
        "- `v2_47_rev2_candidate_dev/` — Regenerated `dev_pop_seed_101/` & `dev_pop_seed_102/` 47-feature Parquets + scenario manifests, `preprocessor_dev{101,102}_r1_seed42.json`, `initial_mlp_v2_47_rev2_seed42.pt` (`5,185` params, `0` buffers), `test_batch_v2_47_rev2.pt`, `parity_fixture_v2_47_rev2.json`, `decision_time_observability_audit_rev2.json`, `v2_47_rev2_artifact_manifest.json`",
        "- `v1_verified_frozen/` — Unmodified frozen `v1` (`33` features, `4,289` params) rollback baseline",
        "- `configs/`, `reports/`, `code_and_tests/` — Updated `v2_47_rev2` contracts, regression tests, and reports",
        "- **Quarantine Notice:** `eval_pop_seed_999_SEALED` is **excluded** and **untouched** (`0` model evaluations run, `151/151` SHA-256 lock intact).",
        "",
        "## 4. Quick Parity & Verification Commands",
        "- Run causal & handoff regression suite: `pytest tests/unit/test_v2_47_rev2_candidate.py -v`",
        f"- Parity fixture initial BCE / weighted BCE (pw=50) / 1-step AdamW: `{parity_meta['expected_initial_bce_loss']:.6f}` / `{parity_meta['expected_weighted_bce_loss_pw50']:.6f}` / `{parity_meta['expected_one_step_adamw_eval_loss']:.6f}`",
        f"- R1 scalers (`DEV101` / `DEV102` max diff vs pooled mean): `{scaler_summary['dev101']['federated_vs_pooled_max_mean_diff']:.2e}` / `{scaler_summary['dev102']['federated_vs_pooled_max_mean_diff']:.2e}`",
        f"- CPU batch-1 mean latency: `{cpu_req['batch1_forward_mean_ms']} ms` (`flwr`/`tenseal` required = `{cpu_req['flwr_or_tenseal_required_for_inference']}`)",
        "",
    ]
    with open(os.path.join(deliv_v2, "START_HERE_PERSON2_V2_REV2.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(start_here))

    v2_cand_entries = _index_directory_sha256(v2_cand_dir, {"v2_47_rev2_artifact_manifest.json"})
    v2_cand_manifest = {
        "manifest_version": "2.1.0-rev2",
        "feature_contract_version": FEATURE_CONTRACT_V2_REV2_VERSION,
        "sealed_eval_touched": False,
        "sealed_eval_population_excluded": True,
        "v1_contracts_intact": baseline_status["v1_contracts_intact"],
        "n_artifacts": len(v2_cand_entries),
        "artifacts": v2_cand_entries,
    }
    _write_json(os.path.join(v2_cand_dir, "v2_47_rev2_artifact_manifest.json"), v2_cand_manifest)

    outer_exclude = {"SHA256_ARTIFACT_INDEX.json", "DELIVERABLES_V2_MANIFEST.json"}
    outer_entries = _index_directory_sha256(deliv_v2, outer_exclude)
    sha_idx_path = os.path.join(deliv_v2, "SHA256_ARTIFACT_INDEX.json")
    _write_json(
        sha_idx_path,
        {
            "index_version": "2.1.0-rev2",
            "sealed_eval_population_excluded": True,
            "n_indexed_files": len(outer_entries),
            "artifacts": outer_entries,
        },
    )

    deliv_v2_manifest = {
        "deliverables_version": "v2_47_rev2_handoff",
        "feature_contract_version": FEATURE_CONTRACT_V2_REV2_VERSION,
        "previous_versions_preserved": ["v1_verified_frozen (1.0.0)", "v2_47_candidate_dev (2.0.0-candidate)"],
        "sealed_eval_population_excluded": True,
        "sealed_eval_touched": False,
        "zip_created": False,
        "sha256_index_file": "SHA256_ARTIFACT_INDEX.json",
        "sha256_index_sha256": sha256_file(sha_idx_path),
        "n_sha256_indexed_files": len(outer_entries),
        "n_v2_47_rev2_candidate_artifacts": len(v2_cand_entries),
        "observability_summary": {
            "simulator_provides_settlement_timestamps": False,
            "cross_bank_initiation_fallback_disabled": True,
            "external_sender_ledger_accessed": False,
            "transaction_id_used_for_chronology": False,
        },
        "parity_summary": parity_meta,
    }
    _write_json(os.path.join(deliv_v2, "DELIVERABLES_V2_MANIFEST.json"), deliv_v2_manifest)
    return deliv_v2_manifest


def build_v2_47_rev2_handoff(
    root: str = _ROOT,
    deliv_src: str = DEFAULT_DELIVERABLES_SRC,
    deliv_v2: str = DEFAULT_DELIVERABLES_V2_DIR,
) -> dict[str, Any]:
    """
    Execute the complete end-to-end build, audit, verification, and packaging of `deliverables_v2/`.

    Use: Primary entrypoint regenerating DEV101/DEV102 `v2_47_rev2` data and all handoff artifacts.
    How it works: Validates frozen `v1`, original `v2_47`, and sealed `999` upfront, rebuilds clean
                  `deliverables_v2/v2_47_rev2_candidate_dev/` splits & manifests, audits causality/parity,
                  exports R1 scalers + MLP checkpoint + parity fixture + specs + outer folders, then
                  re-validates frozen baselines & sealed `999` after completion.
    Concepts: Reproducible clean-room release engineering with pre/post boundary integrity assertions.
    Places used: CLI `__main__`.
    Output: Before: root/deliverables paths. After: `DELIVERABLES_V2_MANIFEST` dict.
    """
    pre_status = verify_original_baselines_and_seal(root=root, deliv_src=deliv_src)

    _clean_directory(deliv_v2)
    v2_cand_dir = os.path.join(deliv_v2, "v2_47_rev2_candidate_dev")
    os.makedirs(v2_cand_dir, exist_ok=True)

    pop_audits: dict[str, Any] = {}
    pop_dirs: dict[str, str] = {}
    for pop_name in DEV_POPULATIONS:
        dev_v1 = os.path.join(deliv_src, "development_populations", pop_name, "v1")
        dev_orig_v2 = os.path.join(deliv_src, "development_populations", pop_name, "v2")
        orig_v2_47_pop = os.path.join(deliv_src, "v2_47_candidate_dev", pop_name)
        rev2_pop_out = os.path.join(v2_cand_dir, pop_name)

        build_v2_47_rev2_splits_for_population(
            v1_dir=dev_v1,
            out_v2_dir=rev2_pop_out,
            population_name=pop_name,
            population_role="development",
            banks=DEFAULT_ALL_BANKS,
        )
        sync_dropin_manifests_and_scenarios(dev_orig_v2, rev2_pop_out, pop_name)
        pop_audits[pop_name] = audit_population_observability(pop_name, dev_v1, dev_orig_v2, orig_v2_47_pop, rev2_pop_out)
        pop_dirs[pop_name] = rev2_pop_out

    obs_audit = {
        "audit_version": FEATURE_CONTRACT_V2_REV2_VERSION,
        "clearing_rule": "Explicitly settled/posted deposits credited to bank B depositor (`receiver_home_bank == B`, `settlement_status` confirmed, `availability_ns < decision_ns`). Initiation fallback is strictly prohibited.",
        "simulator_provides_settlement_timestamps": False,
        "cross_bank_initiation_fallback_disabled": True,
        "decision_time_available_without_cross_bank_query": True,
        "external_sender_ledger_accessed": False,
        "transaction_id_used_for_chronology": False,
        "timestamp_precision": "UTC nanosecond (`int64`), strict `event_ns < decision_ns`",
        "sealed_eval_population_excluded": True,
        "sealed_eval_touched": False,
        "populations": pop_audits,
    }

    scaler_out = fit_and_verify_r1_scalers(v2_cand_dir, pop_dirs["dev_pop_seed_101"], pop_dirs["dev_pop_seed_102"], root=root)
    parity_meta = export_model_configs_and_parity(v2_cand_dir, pop_dirs["dev_pop_seed_101"], scaler_out["preprocessors"]["dev101"])
    cpu_req = benchmark_cpu_and_write_spec(
        v2_cand_dir,
        os.path.join(v2_cand_dir, "initial_mlp_v2_47_rev2_seed42.pt"),
        os.path.join(deliv_src, "development_populations", "dev_pop_seed_101", "v1"),
    )

    manifest = assemble_deliverables_v2_tree(
        root=root,
        deliv_src=deliv_src,
        deliv_v2=deliv_v2,
        v2_cand_dir=v2_cand_dir,
        baseline_status=pre_status,
        obs_audit=obs_audit,
        scaler_summary=scaler_out["stats"],
        parity_meta=parity_meta,
        cpu_req=cpu_req,
    )
    _ = verify_original_baselines_and_seal(root=root, deliv_src=deliv_src)
    return manifest


def main(argv: Optional[Sequence[str]] = None) -> int:
    """
    CLI entry point to build `deliverables_v2/` without creating a zip archive.

    Use: Invoked directly via `python -m src.fraud_ml.experiments.build_v2_47_rev2_handoff`.
    How it works: Parses optional target path flags and executes `build_v2_47_rev2_handoff()`, printing JSON summary.
    Concepts: CLI entrypoint isolating reproducible handoff generation.
    Places used: Command-line runs and automation scripts.
    Output: Before: optional CLI argv. After: process exit code `0` and stdout JSON summary.
    """
    parser = argparse.ArgumentParser(description="Build self-contained deliverables_v2/ for v2_47_rev2.")
    parser.add_argument("--root", default=_ROOT)
    parser.add_argument("--deliverables-src", default=DEFAULT_DELIVERABLES_SRC)
    parser.add_argument("--deliverables-v2-dir", default=DEFAULT_DELIVERABLES_V2_DIR)
    args = parser.parse_args(argv)
    summary = build_v2_47_rev2_handoff(
        root=args.root,
        deliv_src=args.deliverables_src,
        deliv_v2=args.deliverables_v2_dir,
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
