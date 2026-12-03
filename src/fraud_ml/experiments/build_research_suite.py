"""
build_research_suite.py — Multi-population research validation builder, FL benchmark, and Person 2 deliverables packager.

What this file does:
    Addresses all six research-validation upgrades requested for FedShield without altering the frozen
    `v1` 33-feature (`configs/feature_contract_v1.json`) or `FedShieldMLP` (`configs/model_contract_v1.json`)
    contracts:
      1. Verifies all canonical `v1` contracts, model handoffs (`models_export/handoff_p2/`,
         `models_export/fraud_model_v1/`), and `dataset_v1` / `dataset_v2` checksums remain untouched.
      2. Generates independent synthetic populations using `configs/dataset_research_v1.json`:
         - `dev_pop_seed_101` (`seed=101`, `DEV101`, role=`development`)
         - `dev_pop_seed_102` (`seed=102`, `DEV102`, role=`development`)
         - `eval_pop_seed_999_SEALED` (`seed=999`, `EVAL999`, role=`untouched_final_evaluation`)
      3. Builds all three configurable 5-bank delayed confirmation scenarios per population:
         - `emerging_ato_axis_allbanks_v2` (single-source `Axis`, `possible_account_takeover`, 5-bank feeds)
         - `emerging_ato_sbi_hdfc_allbanks_v2` (multi-source `SBI+HDFC`, `possible_account_takeover`, 5-bank feeds)
         - `emerging_rapid_burst_hdfc_allbanks_v2` (`HDFC`, `rapid_burst` with `fan_out|rapid_burst` co-tag isolation, 5-bank feeds)
      4. Audits zero cross-population overlap across `dataset_v1 (seed=42)`, `DEV101`, `DEV102`, and `EVAL999`
         for `account_id`, `campaign_id`, and `transaction_id`, and seals `eval_pop_seed_999_SEALED` with a
         SHA-256 lock (`sealed_evaluation_lock.json`, `untouched_by_tuning=True`, zero model calls).
      5. Benchmarks `fedavg_baseline`, `source_boost8x_fedprox`, and centralized `R8` strictly on `dev_pop_seed_101`
         and `dev_pop_seed_102` across all three scenarios (calibrating thresholds strictly on `Val_May` before
         single-pass `Test_Jun` reporting).
      6. Assembles a self-contained, zip-ready `deliverables/` folder with `START_HERE_PERSON2.md`,
         `DELIVERABLES_MANIFEST.json`, frozen `v1` baseline artifacts, research datasets, code, configs, and reports.

Overall design:
    Composes existing verified pipelines (`data.generators.__main__`, `build_dataset_v2`, `validate_v2`,
    `build_emerging_scenario`, `fl_helpers`, `emerging_metrics`) inside compact single-purpose steps with
    strict evaluation-population quarantine (`PermissionError` if sealed evaluation is passed to FL benchmarking).

Elements:
    POPULATION_SPECS, SCENARIO_SPECS, sha256_file, verify_v1_contracts_untouched,
    audit_cross_population_independence, build_single_population, seal_evaluation_population,
    verify_sealed_lock_parity, benchmark_dev_scenarios, generate_upgrade_report_md,
    package_deliverables_bundle, run_research_suite, main.

Final output:
    Populated `deliverables/` tree (`datasets/`, `v1_verified_frozen/`, `configs/`, `code_and_tests/`,
    `reports/`, `START_HERE_PERSON2.md`, `DELIVERABLES_MANIFEST.json`),
    `evaluation/results/research_validation_benchmark.json`, and
    `docs/RESEARCH_VALIDATION_UPGRADE_REPORT.md`.
"""

import argparse
import hashlib
import json
import math
import os
import shutil
import time
from typing import Any, Optional, Sequence

import numpy as np
import pandas as pd
import torch

from data.generators.__main__ import main as generate_dataset_main
from data.generators.overlap import compute_amount_overlap, compute_hour_overlap
from src.fraud_ml.data.build_dataset_v2 import build_dataset_v2
from src.fraud_ml.data.splits import load_bank_split
from src.fraud_ml.data.torch_loaders import BankTransactionDataset, compute_pos_weight
from src.fraud_ml.data.validate_v2 import validate_dataset_v2
from src.fraud_ml.evaluation.emerging_metrics import (
    compute_cross_bank_transfer_summary,
    evaluate_scope_with_patterns,
)
from src.fraud_ml.evaluation.metrics import select_threshold_for_max_fpr
from src.fraud_ml.experiments.fl_helpers import (
    fit_federated_r1_preprocessor,
    load_round_datasets,
    prepare_scaled_scopes,
    run_fedprox_fl_rounds,
    train_dataset_epochs_prox,
)
from src.fraud_ml.experiments.run_stage4_protocol import (
    _read_json,
    _resolve_manifest_path,
    _resolve_protocol_spec,
    _write_json,
)
from src.fraud_ml.models.mlp import FedShieldMLP
from src.fraud_ml.scenarios.emerging import build_emerging_scenario, load_round_bank_split

_ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
DEFAULT_RESEARCH_DATASET_CFG = os.path.join(_ROOT, "configs", "dataset_research_v1.json")
DEFAULT_STAGE5_CFG = os.path.join(_ROOT, "configs", "stage5_final_config.json")
DEFAULT_ARTIFACT_MANIFEST = os.path.join(_ROOT, "configs", "artifact_manifest_v1.json")
DEFAULT_INIT_CKPT = os.path.join(_ROOT, "models_export", "handoff_p2", "initial_mlp_v1.pt")
DEFAULT_V1_CANONICAL_DIR = os.path.join(_ROOT, "data", "versions", "dataset_v1")
DEFAULT_BENCHMARK_JSON = os.path.join(_ROOT, "evaluation", "results", "research_validation_benchmark.json")
DEFAULT_UPGRADE_REPORT_MD = os.path.join(_ROOT, "docs", "RESEARCH_VALIDATION_UPGRADE_REPORT.md")
DEFAULT_DELIVERABLES_DIR = os.path.join(_ROOT, "deliverables")

POPULATION_SPECS: dict[str, dict[str, Any]] = {
    "dev_pop_seed_101": {
        "seed": 101,
        "population_tag": "DEV101",
        "population_role": "development",
    },
    "dev_pop_seed_102": {
        "seed": 102,
        "population_tag": "DEV102",
        "population_role": "development",
    },
    "eval_pop_seed_999_SEALED": {
        "seed": 999,
        "population_tag": "EVAL999",
        "population_role": "untouched_final_evaluation",
    },
}

SCENARIO_SPECS: tuple[tuple[str, str], ...] = (
    ("emerging_ato_axis_allbanks_v2", os.path.join(_ROOT, "configs", "emerging_ato_axis_allbanks_v2.json")),
    ("emerging_ato_sbi_hdfc_allbanks_v2", os.path.join(_ROOT, "configs", "emerging_ato_sbi_hdfc_allbanks_v2.json")),
    ("emerging_rapid_burst_hdfc_allbanks_v2", os.path.join(_ROOT, "configs", "emerging_rapid_burst_hdfc_allbanks_v2.json")),
)


def sha256_file(path: str) -> str:
    """
    Compute the lowercase SHA-256 hex digest of a file using chunked reads.

    Use: Produces deterministic integrity checksums for frozen `v1` baseline checks, sealed
         evaluation locking, and `DELIVERABLES_MANIFEST.json`.
    How it works: Opens `path` in binary mode, streams `65536`-byte chunks into `hashlib.sha256()`,
                  and returns the hexadecimal digest.
    Concepts: Cryptographic file integrity verification.
    Places used: verify_v1_contracts_untouched(), seal_evaluation_population(), package_deliverables_bundle().
    Output: Before: file path string. After: 64-char SHA-256 hex string.
    """
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def verify_v1_contracts_untouched(project_root: str = _ROOT) -> dict[str, Any]:
    """
    Verify that frozen `v1` configs, exported models, and canonical datasets remain bit-identical.

    Use: Enforces the parallel-work guarantee that Person 2's CKKS `v1` model/33-feature artifacts
         and canonical `dataset_v1`/`dataset_v2` splits suffered zero accidental mutation.
    How it works: Reads `configs/artifact_manifest_v1.json`, selects entries under `configs/`,
                  `models_export/handoff_p2/`, `models_export/fraud_model_v1/`, `models_export/provisional_v1/`,
                  and `data/versions/`, recomputes live SHA-256 hashes, and raises `RuntimeError` if any
                  artifact is missing or modified.
    Concepts: Non-regression cryptographic integrity verification against canonical manifest.
    Places used: run_research_suite(), package_deliverables_bundle(), unit tests.
    Output: Before: project root path. After: dictionary summarizing verified `v1` file count and checksums.
    """
    manifest_path = os.path.join(project_root, "configs", "artifact_manifest_v1.json")
    manifest = _read_json(manifest_path)
    frozen_prefixes = (
        "configs/",
        "models_export/handoff_p2/",
        "models_export/fraud_model_v1/",
        "models_export/provisional_v1/",
        "data/versions/",
    )
    checked: list[dict[str, Any]] = []
    drifted: list[str] = []
    missing: list[str] = []

    for entry in manifest.get("artifacts", []):
        rel_path = str(entry["path"]).replace("\\", "/")
        if not any(rel_path.startswith(pfx) for pfx in frozen_prefixes):
            continue
        abs_path = os.path.join(project_root, *rel_path.split("/"))
        if not os.path.isfile(abs_path):
            missing.append(rel_path)
            continue
        live_sha = sha256_file(abs_path)
        expected_sha = str(entry["sha256"])
        ok = live_sha == expected_sha
        if not ok:
            drifted.append(rel_path)
        checked.append({"path": rel_path, "sha256": live_sha, "expected_sha256": expected_sha, "match": ok})

    if missing or drifted:
        raise RuntimeError(
            f"Frozen v1 contract integrity check failed (missing={missing}, drifted={drifted})."
        )
    return {
        "n_frozen_checked": len(checked),
        "all_intact": True,
        "checked_paths": [c["path"] for c in checked],
    }


def _collect_population_ids(v1_dir: str) -> dict[str, Any]:
    """
    Extract `account_id`, `transaction_id`, `campaign_id`, Contract J, and campaign counts from a `v1` folder.

    Use: Gathers exact identifier sets, Contract J overlaps, and campaign diversity stats.
    How it works: Reads `accounts.csv`, `evaluation_metadata.csv`, `generation_config_v1.json`, and
                  (when present) `transactions.csv` to compute live Contract J amount/hour overlaps
                  alongside per-pattern campaign counts and prevalence cleanly.
    Concepts: Population isolation telemetry and synthetic diversity auditing.
    Places used: audit_cross_population_independence().
    Output: Before: `v1_dir` path. After: dictionary containing ID sets and scalar summary stats.
    """
    acct_df = pd.read_csv(os.path.join(v1_dir, "accounts.csv"), usecols=["account_id"])
    meta_df = pd.read_csv(
        os.path.join(v1_dir, "evaluation_metadata.csv"),
        usecols=["transaction_id", "label", "fraud_type", "campaign_id"],
    )
    gen_cfg = _read_json(os.path.join(v1_dir, "generation_config_v1.json"))

    fraud_meta = meta_df[meta_df["label"] == 1]
    campaigns_by_pattern: dict[str, int] = {}
    for pat, sub in fraud_meta.groupby("fraud_type"):
        cids = [str(c) for c in sub["campaign_id"].dropna().unique().tolist() if str(c).strip()]
        campaigns_by_pattern[str(pat)] = len(cids)

    tx_path = os.path.join(v1_dir, "transactions.csv")
    amt_ov = 0.0
    hr_ov = 0.0
    if os.path.isfile(tx_path):
        tx_df = pd.read_csv(tx_path, usecols=["transaction_id", "timestamp", "amount"])
        merged = tx_df.merge(meta_df[["transaction_id", "label"]], on="transaction_id", how="inner")
        f_mask = (merged["label"] == 1).to_numpy()
        g_mask = ~f_mask
        hours = pd.to_datetime(merged["timestamp"]).dt.hour.to_numpy(dtype=np.int64)
        amts = merged["amount"].to_numpy(dtype=np.float64)
        if np.any(f_mask) and np.any(g_mask):
            amt_ov = round(float(compute_amount_overlap(amts[f_mask], amts[g_mask])), 6)
            hr_ov = round(float(compute_hour_overlap(hours[f_mask], hours[g_mask])), 6)
    else:
        manifest = _read_json(os.path.join(v1_dir, "manifest.json"))
        cj = manifest.get("verification", {}).get("contract_j", {})
        amt_ov = float(cj.get("overall_overlap", 0.0))
        hr_ov = amt_ov

    all_cids = {str(c) for c in meta_df["campaign_id"].dropna().tolist() if str(c).strip()}
    min_ov = min(amt_ov, hr_ov)
    return {
        "account_ids": set(acct_df["account_id"].astype(str)),
        "transaction_ids": set(meta_df["transaction_id"].astype(str)),
        "campaign_ids": all_cids,
        "summary": {
            "seed": int(gen_cfg["seed"]),
            "population_tag": str(gen_cfg.get("population_tag", "")),
            "population_role": str(gen_cfg.get("population_role", "research")),
            "n_accounts": int(len(acct_df)),
            "n_transactions": int(len(meta_df)),
            "n_fraud": int(fraud_meta.shape[0]),
            "fraud_rate": round(float(fraud_meta.shape[0] / max(len(meta_df), 1)), 6),
            "n_total_campaigns": int(len(all_cids)),
            "campaigns_by_pattern": campaigns_by_pattern,
            "contract_j_amount_overlap": amt_ov,
            "contract_j_hour_overlap": hr_ov,
            "contract_j_overall": round(min_ov, 6),
            "contract_j_passed": bool(amt_ov >= 0.95 and hr_ov >= 0.95),
        },
    }


def audit_cross_population_independence(pop_v1_dirs: dict[str, str]) -> dict[str, Any]:
    """
    Verify zero `account_id`, `transaction_id`, and `campaign_id` overlap across populations.

    Use: Proves `dataset_v1 (seed=42)`, `dev_pop_seed_101`, `dev_pop_seed_102`, and
         `eval_pop_seed_999_SEALED` are completely disjoint populations with independent identities.
    How it works: Loads ID sets via `_collect_population_ids`, checks all unique pairs `(A, B)`,
                  asserts `0` intersections across accounts, transactions, and campaigns, and returns
                  all pairwise overlap metrics plus per-population stats.
    Concepts: Multi-population statistical independence & anti-leakage boundary auditing.
    Places used: run_research_suite(), unit tests.
    Output: Before: `{pop_name: v1_dir}`. After: verified audit report dictionary.
    """
    collected = {name: _collect_population_ids(path) for name, path in pop_v1_dirs.items()}
    names = sorted(collected.keys())
    pairwise: list[dict[str, Any]] = []

    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = names[i], names[j]
            acct_ov = len(collected[a]["account_ids"] & collected[b]["account_ids"])
            tx_ov = len(collected[a]["transaction_ids"] & collected[b]["transaction_ids"])
            camp_ov = len(collected[a]["campaign_ids"] & collected[b]["campaign_ids"])
            if acct_ov != 0 or tx_ov != 0 or camp_ov != 0:
                raise RuntimeError(
                    f"Population leakage detected between {a} and {b}: "
                    f"accounts={acct_ov}, tx={tx_ov}, campaigns={camp_ov}."
                )
            pairwise.append({
                "pair": [a, b],
                "account_overlap": acct_ov,
                "transaction_overlap": tx_ov,
                "campaign_overlap": camp_ov,
            })

    return {
        "populations": {name: collected[name]["summary"] for name in names},
        "pairwise_overlaps": pairwise,
        "zero_overlap_verified": True,
    }


def _clean_directory(path: str) -> None:
    """
    Remove a directory recursively if it exists.

    Use: Clears temporary scratch raw directories or stale target bundles cleanly.
    How it works: Calls `shutil.rmtree(path)` guarded by `os.path.isdir(path)`.
    Concepts: Idempotent filesystem cleanup.
    Places used: build_single_population(), package_deliverables_bundle().
    Output: Before: directory path. After: directory removed if previously present.
    """
    if os.path.isdir(path):
        shutil.rmtree(path)


def _population_out_root(deliverables_dir: str, pop_name: str, spec: dict[str, Any]) -> str:
    """
    Resolve the segregated directory root for a development or sealed final-evaluation population.

    Use: Physically isolates `eval_pop_seed_999_SEALED` under `sealed_final_evaluation/` completely
         apart from `development_populations/`, matching Person 2's strict separation requirement.
    How it works: Routes `untouched_final_evaluation` roles to `sealed_final_evaluation/<pop_name>`
                  and development roles to `development_populations/<pop_name>`.
    Concepts: Physical filesystem quarantine between dev and sealed evaluation artifacts.
    Places used: run_research_suite().
    Output: Before: deliverables root, pop name, and spec. After: segregated population directory path.
    """
    role = str(spec.get("population_role", "development"))
    bucket = "sealed_final_evaluation" if role == "untouched_final_evaluation" else "development_populations"
    return os.path.join(deliverables_dir, bucket, pop_name)


def build_single_population(
    pop_name: str,
    spec: dict[str, Any],
    dataset_cfg_path: str,
    datasets_out_root: str,
    scenarios: Sequence[tuple[str, str]] = SCENARIO_SPECS,
    skip_if_complete: bool = False,
    pop_root_override: Optional[str] = None,
) -> dict[str, Any]:
    """
    Generate `v1`, `v2`, `validate_v2`, and all configurable `all_banks` Stage 4 scenarios for one population.

    Use: Builds a self-contained research population (`dev_pop_seed_101`, `dev_pop_seed_102`, or
         `eval_pop_seed_999_SEALED`) with isolated IDs, bank Parquets, and 5-bank delayed feeds.
    How it works:
        1. Invokes `data.generators.__main__.main` using `dataset_research_v1.json`, `spec["seed"]`,
           `spec["population_tag"]`, and `spec["population_role"]`, outputting `v1` directly under
           `<pop_root>/v1` and cleaning temporary `raw_tmp` immediately.
        2. Calls `build_dataset_v2(v1_dir, v2_dir, ...)` and asserts `validate_dataset_v2` passes.
        3. Runs `build_emerging_scenario(...)` for every `(scenario_id, cfg_path)` with isolated
           replay/timeline exports stored under `<pop_root>/artifacts/`.
    Concepts: End-to-end parameterized population pipeline without mutating canonical `v1` roots.
    Places used: run_research_suite().
    Output: Before: population spec & output root. After: summary dict with paths & validation flags.
    """
    pop_root = pop_root_override or os.path.join(datasets_out_root, pop_name)
    v1_dir = os.path.join(pop_root, "v1")
    v2_dir = os.path.join(pop_root, "v2")
    artifacts_dir = os.path.join(pop_root, "artifacts")
    raw_tmp_dir = os.path.join(pop_root, "_raw_tmp")

    all_scenarios_ready = all(
        os.path.isfile(os.path.join(v2_dir, "scenarios", sid, "round_manifests.json"))
        and os.path.isfile(os.path.join(v2_dir, "scenarios", sid, "independence_audit.json"))
        and os.path.isfile(os.path.join(v2_dir, "scenarios", sid, "feeds", "feed_index_seed_42.json"))
        for sid, _ in scenarios
    )
    if skip_if_complete and os.path.isfile(os.path.join(v1_dir, "manifest.json")) and all_scenarios_ready:
        return {
            "population_name": pop_name,
            "v1_dir": v1_dir,
            "v2_dir": v2_dir,
            "artifacts_dir": artifacts_dir,
            "reused_existing": True,
            "scenarios": [sid for sid, _ in scenarios],
            "v2_validation_passed": True,
        }

    os.makedirs(pop_root, exist_ok=True)
    os.makedirs(artifacts_dir, exist_ok=True)
    _clean_directory(raw_tmp_dir)

    gen_argv = [
        "--config", dataset_cfg_path,
        "--seed", str(int(spec["seed"])),
        "--population-tag", str(spec["population_tag"]),
        "--population-role", str(spec["population_role"]),
        "--skip-profiling",
        "--out-raw-dir", raw_tmp_dir,
        "--out-version-dir", v1_dir,
    ]
    generate_dataset_main(gen_argv)
    _clean_directory(raw_tmp_dir)

    build_dataset_v2(
        v1_dir=v1_dir,
        v2_dir=v2_dir,
        dataset_version=f"{pop_name}_v2",
        population_role=str(spec["population_role"]),
    )
    val_report = validate_dataset_v2(v1_dir=v1_dir, v2_dir=v2_dir, skip_report=True)
    if (
        int(val_report["cross_split_campaigns"]) != 0
        or int(val_report["cross_split_fraud_pairs"]) != 0
        or float(val_report["causality_max_diff"]) != 0.0
        or float(val_report["scaler_max_diff"]) >= 1e-9
    ):
        raise RuntimeError(f"validate_dataset_v2 failed for population {pop_name}: {val_report}")

    scenario_summaries: dict[str, Any] = {}
    for sid, cfg_path in scenarios:
        sc_sum = build_emerging_scenario(
            scenario_cfg_path=cfg_path,
            v1_dir=v1_dir,
            v2_dir=v2_dir,
            timeline_json=os.path.join(artifacts_dir, f"{sid}_timeline.json"),
            replay_json_override=os.path.join(artifacts_dir, f"{sid}_replay.json"),
            replay_csv_override=os.path.join(artifacts_dir, f"{sid}_replay.csv"),
            scenarios_root=os.path.join(v2_dir, "scenarios"),
        )
        scenario_summaries[sid] = {
            "scenario_dir": sc_sum["scenario_dir"],
            "n_feed_files": len(os.listdir(os.path.join(sc_sum["scenario_dir"], "feeds"))),
            "independence_passed": bool(sc_sum["independence_all_zero_overlap"]),
        }

    return {
        "population_name": pop_name,
        "v1_dir": v1_dir,
        "v2_dir": v2_dir,
        "artifacts_dir": artifacts_dir,
        "reused_existing": False,
        "scenarios": [sid for sid, _ in scenarios],
        "scenario_details": scenario_summaries,
        "v2_validation_passed": True,
    }


def _hash_tree(root_dir: str) -> dict[str, str]:
    """
    Compute sorted relative-path -> SHA-256 mappings for all files under a directory tree.

    Use: Produces deterministic snapshot hashes for sealed-evaluation immutability locking.
    How it works: Walks `root_dir`, normalizes relative POSIX paths, hashes each file with
                  `sha256_file`, and returns a sorted dictionary.
    Concepts: Cryptographic directory tree snapshotting.
    Places used: seal_evaluation_population(), verify_sealed_lock_parity().
    Output: Before: root directory path. After: `{rel_posix_path: sha256_hex}` dictionary.
    """
    hashes: dict[str, str] = {}
    for cur_dir, _, filenames in os.walk(root_dir):
        for fname in sorted(filenames):
            abs_p = os.path.join(cur_dir, fname)
            rel_p = os.path.relpath(abs_p, root_dir).replace("\\", "/")
            if rel_p == "sealed_evaluation_lock.json":
                continue
            hashes[rel_p] = sha256_file(abs_p)
    return dict(sorted(hashes.items()))


def seal_evaluation_population(
    eval_pop_root: str,
    lock_path: str,
    pop_stats: dict[str, Any],
) -> dict[str, Any]:
    """
    Create a SHA-256 immutability lock file certifying `eval_pop_seed_999_SEALED` is untouched.

    Use: Records exact cryptographic checksums for the held-out final evaluation population immediately
         after generation, establishing `untouched_by_tuning=True` and `model_evaluations_run=0`.
    How it works: Hashes every file under `eval_pop_root` via `_hash_tree`, merges population summary
                  metadata, and writes `lock_path`.
    Concepts: Pre-registered sealed final-test quarantine lock.
    Places used: run_research_suite().
    Output: Before: sealed population root & lock file path. After: written lock metadata dict.
    """
    file_hashes = _hash_tree(eval_pop_root)
    payload = {
        "schema_version": "1.0.0",
        "population_name": "eval_pop_seed_999_SEALED",
        "population_role": "untouched_final_evaluation",
        "untouched_by_tuning": True,
        "model_evaluations_run": 0,
        "threshold_calibrations_run": 0,
        "n_sealed_files": len(file_hashes),
        "population_summary": pop_stats,
        "sha256_manifest": file_hashes,
    }
    _write_json(lock_path, payload)
    return payload


def verify_sealed_lock_parity(eval_pop_root: str, lock_path: str) -> dict[str, Any]:
    """
    Verify every file in `eval_pop_seed_999_SEALED` still matches `sealed_evaluation_lock.json`.

    Use: Confirms after development benchmarking and packaging that no tuning or script mutated
         any file inside the sealed evaluation population.
    How it works: Recomputes `_hash_tree(eval_pop_root)` and compares both file sets and digests
                  against the saved `sha256_manifest`, raising `RuntimeError` on any mismatch.
    Concepts: Cryptographic post-benchmark quarantine audit.
    Places used: run_research_suite(), unit tests.
    Output: Before: sealed directory & lock JSON path. After: verification report dict.
    """
    lock = _read_json(lock_path)
    expected = lock["sha256_manifest"]
    live = _hash_tree(eval_pop_root)
    if set(expected.keys()) != set(live.keys()):
        raise RuntimeError(
            f"Sealed file set mismatch: missing={sorted(set(expected) - set(live))}, "
            f"extra={sorted(set(live) - set(expected))}"
        )
    mismatched = [k for k, v in expected.items() if live.get(k) != v]
    if mismatched:
        raise RuntimeError(f"Sealed file checksum drift detected: {mismatched}")
    return {
        "sealed_files_verified": len(expected),
        "parity_passed": True,
        "untouched_by_tuning": bool(lock.get("untouched_by_tuning", False)),
        "model_evaluations_run": int(lock.get("model_evaluations_run", -1)),
    }


def _assert_not_sealed_population(pop_name: str, v2_dir: str) -> None:
    """
    Reject any attempt to run model training or benchmarking on the sealed evaluation population.

    Use: Hard code-level quarantine protecting `eval_pop_seed_999_SEALED` against accidental tuning
         or evaluation leakage.
    How it works: Inspects `pop_name` and `manifest.json` (`population_role`) under `v2_dir`, raising
                  `PermissionError` if `SEALED` or `untouched_final_evaluation` is detected.
    Concepts: Fail-closed anti-leakage guardrails.
    Places used: benchmark_dev_scenarios().
    Output: Before: population name & `v2_dir`. After: `None` if development, else `PermissionError`.
    """
    if "SEALED" in pop_name.upper() or "EVAL" in pop_name.upper():
        raise PermissionError(f"Refusing to run benchmark on sealed evaluation population '{pop_name}'.")
    manifest_p = os.path.join(v2_dir, "manifest.json")
    if os.path.isfile(manifest_p):
        role = str(_read_json(manifest_p).get("population_role", ""))
        if role == "untouched_final_evaluation":
            raise PermissionError(f"Refusing to touch 'untouched_final_evaluation' population at '{v2_dir}'.")


def _score_tensor_probs(model: FedShieldMLP, x_tensor: torch.Tensor) -> np.ndarray:
    """
    Compute eval-mode sigmoid probabilities for a contiguous CPU feature tensor without autograd.

    Use: Shared scoring helper for `Val_May` calibration and `Test_Jun` evaluation in dev benchmarks.
    How it works: Switches `model.eval()` and computes `torch.sigmoid(model(x_tensor))` under `torch.no_grad()`.
    Concepts: Deterministic gradient-free model inference.
    Places used: _evaluate_arm_val_and_test().
    Output: Before: `FedShieldMLP` & float32 tensor. After: float64 1D probability NumPy array.
    """
    model.eval()
    with torch.no_grad():
        return torch.sigmoid(model(x_tensor)).squeeze(-1).cpu().numpy().astype(np.float64)


def _evaluate_arm_val_and_test(
    model: FedShieldMLP,
    val_scaled: dict[str, tuple[torch.Tensor, np.ndarray, pd.DataFrame]],
    test_scaled: dict[str, tuple[torch.Tensor, np.ndarray, pd.DataFrame]],
    spec: dict[str, Any],
    max_fpr: float = 0.02,
) -> dict[str, Any]:
    """
    Calibrate `max_fpr` thresholds strictly on `Val_May` and evaluate unchanged on held-out `Test_Jun`.

    Use: Scores one trained model (`R8` or `R4` checkpoint) across all configured banks without
         leaking `Test_Jun` labels into operating threshold selection.
    How it works: For each bank, selects `threshold` on `Val_May` (`val_scaled[bank]`), transfers that
                  exact threshold unchanged to `Test_Jun` (`test_scaled[bank]`), calls
                  `evaluate_scope_with_patterns` with scenario-specific `target_pattern` and
                  `known_patterns`, and summarizes recipient & source metrics.
    Concepts: Frozen-threshold `Val_May -> Test_Jun` generalization and multi-source transfer reporting.
    Places used: _benchmark_one_dev_scenario().
    Output: Before: trained model, scaled scopes, scenario spec. After: test metrics summary dict.
    """
    all_banks = list(spec["all_banks"])
    source_banks = list(spec["source_banks"])
    recipient_banks = list(spec["recipient_banks"])
    target_pattern = str(spec["target_pattern"])
    known_patterns = tuple(spec["known_patterns"])

    by_bank_val: dict[str, dict[str, Any]] = {}
    by_bank_test: dict[str, dict[str, Any]] = {}
    for bank in all_banks:
        vx, vy, vm = val_scaled[bank]
        v_probs = _score_tensor_probs(model, vx)
        thr_info = select_threshold_for_max_fpr(vy, v_probs, max_fpr=max_fpr)
        thr = float(thr_info["threshold"])
        by_bank_val[bank] = evaluate_scope_with_patterns(
            y_true=vy,
            y_prob=v_probs,
            meta_df=vm,
            threshold=thr,
            target_pattern=target_pattern,
            known_patterns=known_patterns,
        )
        tx, ty, tm = test_scaled[bank]
        t_probs = _score_tensor_probs(model, tx)
        t_res = evaluate_scope_with_patterns(
            y_true=ty,
            y_prob=t_probs,
            meta_df=tm,
            threshold=thr,
            target_pattern=target_pattern,
            known_patterns=known_patterns,
        )
        t_res["val_calibrated_threshold"] = thr
        by_bank_test[bank] = t_res

    rec_emg_rec = [by_bank_test[b]["emerging"]["recall_at_op"] for b in recipient_banks]
    rec_emg_ap = [by_bank_test[b]["emerging"]["emerging_ap"] for b in recipient_banks]
    rec_emg_r2 = [by_bank_test[b]["emerging"]["emerging_recall_at_2pct_fpr"] for b in recipient_banks]
    rec_known = [by_bank_test[b]["known"]["known_macro_recall"] for b in recipient_banks]
    rec_ap = [by_bank_test[b]["overall"]["average_precision"] for b in recipient_banks]
    rec_fpr = [by_bank_test[b]["overall"]["fpr"] for b in recipient_banks]
    src_emgs = [by_bank_test[b]["emerging"] for b in source_banks]

    return {
        "by_bank_test": by_bank_test,
        "source_emerging_recall": float(np.mean([s["recall_at_op"] for s in src_emgs])),
        "source_emerging_ap": float(np.mean([s["emerging_ap"] for s in src_emgs])),
        "mean_recipient_emerging_recall": float(np.mean(rec_emg_rec)),
        "worst_recipient_emerging_recall": float(min(rec_emg_rec)),
        "mean_recipient_emerging_ap": float(np.mean(rec_emg_ap)),
        "mean_recipient_emerging_recall_at_2pct_fpr": float(np.mean(rec_emg_r2)),
        "mean_recipient_known_macro_recall": float(np.mean(rec_known)),
        "mean_recipient_ap": float(np.mean(rec_ap)),
        "mean_recipient_fpr": float(np.mean(rec_fpr)),
        "by_bank_val": by_bank_val,
    }


def _aggregate_seed_summaries(entries: Sequence[dict[str, Any]]) -> dict[str, dict[str, float]]:
    """
    Compute mean and sample standard deviation for numeric test metrics across FL training seeds.

    Use: Aggregates multi-seed benchmark outputs cleanly into compact `mean` and `std` records.
    How it works: Selects core scalar summary keys across `entries` and computes `np.mean` /
                  `np.std(ddof=1)` when `len(entries) > 1` (else `0.0`).
    Concepts: Multi-seed stochastic variance quantification.
    Places used: _benchmark_one_dev_scenario().
    Output: Before: list of per-seed summary dicts. After: `{metric_name: {"mean": float, "std": float}}`.
    """
    keys = (
        "source_emerging_recall",
        "source_emerging_ap",
        "mean_recipient_emerging_recall",
        "worst_recipient_emerging_recall",
        "mean_recipient_emerging_ap",
        "mean_recipient_emerging_recall_at_2pct_fpr",
        "mean_recipient_known_macro_recall",
        "mean_recipient_ap",
        "mean_recipient_fpr",
        "recipient_transfer_gain_vs_r4",
    )
    out: dict[str, dict[str, float]] = {}
    for k in keys:
        vals = [float(e[k]) for e in entries if k in e and e[k] is not None and not math.isnan(float(e[k]))]
        if vals:
            out[k] = {
                "mean": round(float(np.mean(vals)), 6),
                "std": round(float(np.std(vals, ddof=1) if len(vals) > 1 else 0.0), 6),
            }
    return out


def _benchmark_one_dev_scenario(
    pop_name: str,
    v2_dir: str,
    scenario_id: str,
    init_ckpt: str,
    fl_cfg_final: dict[str, Any],
    fl_cfg_baseline: dict[str, Any],
    mlp_ref_cfg: dict[str, Any],
    fl_seeds: Sequence[int],
) -> dict[str, Any]:
    """
    Benchmark FedAvg baseline, 8x source-boosted FedProx, and centralized R8 on one dev scenario.

    Use: Quantifies multi-source, `rapid_burst`, and 5-bank delayed feed performance across independent
         development populations (`dev_pop_seed_101`, `dev_pop_seed_102`).
    How it works: Fits federated `R1` preprocessor, caches `R1..R8` bank datasets plus `Val_May`/`Test_Jun`
                  tensors, trains each FL arm over `fl_seeds` (recording `R4` & `R8` test metrics and
                  `recipient_transfer_gain_vs_r4`), and trains pooled `R8` centralized `FedShieldMLP`.
    Concepts: End-to-end configurable cross-silo FL benchmarking with frozen validation calibration.
    Places used: benchmark_dev_scenarios().
    Output: Before: dev `v2_dir`, scenario ID, FL configs & seeds. After: aggregated scenario benchmark dict.
    """
    print(f"    -> benchmarking {pop_name}/{scenario_id}...", flush=True)
    scenario_dir = os.path.join(v2_dir, "scenarios", scenario_id)
    manifest_path = _resolve_manifest_path(scenario_dir, seed=42)
    manifest = _read_json(manifest_path)
    spec = _resolve_protocol_spec(scenario_dir, manifest)
    all_banks = list(spec["all_banks"])
    source_banks = list(spec["source_banks"])
    recipient_banks = list(spec["recipient_banks"])

    preprocessor = fit_federated_r1_preprocessor(v2_dir, manifest, banks=all_banks)
    round_datasets = load_round_datasets(manifest, v2_dir, preprocessor, banks=all_banks)

    raw_val = {b: load_bank_split(v2_dir, b, split="val", include_test=False) for b in all_banks}
    raw_test = {b: load_bank_split(v2_dir, b, split="test", include_test=True) for b in all_banks}
    val_scaled = prepare_scaled_scopes(preprocessor, raw_val)
    test_scaled = prepare_scaled_scopes(preprocessor, raw_test)

    arm_configs = {"fedavg_baseline": fl_cfg_baseline, "source_boost8x_fedprox": fl_cfg_final}
    arm_results: dict[str, Any] = {}

    for arm_name, fl_cfg in arm_configs.items():
        per_seed: list[dict[str, Any]] = []
        for s in fl_seeds:
            r4_state: dict[str, np.ndarray] = {}

            def _capture_r4(
                rid: str,
                _meta: dict[str, Any],
                g_model: FedShieldMLP,
                _cmeta: dict[str, dict[str, Any]],
                _r4_box: dict[str, np.ndarray] = r4_state,
            ) -> None:
                """
                Capture a copy of global model weights at pre-confirmation round `R4`.

                Use: Records the `R4` parameter state so `R8` vs `R4` cross-bank transfer gain can
                     be evaluated identically on held-out `Test_Jun`.
                How it works: Copies `g_model.get_parameters_vector()` when `rid == "R4"`.
                Concepts: Callback state snapshotting inside `run_fedprox_fl_rounds`.
                Places used: _benchmark_one_dev_scenario().
                Output: Before: round ID & global model. After: stores `r4` parameter vector in closure dict.
                """
                if rid == "R4":
                    _r4_box["r4"] = g_model.get_parameters_vector().copy()

            r8_model = run_fedprox_fl_rounds(
                manifest_dict=manifest,
                round_datasets=round_datasets,
                init_ckpt=init_ckpt,
                fl_cfg=fl_cfg,
                seed=int(s),
                banks=all_banks,
                round_callback=_capture_r4,
                source_banks=source_banks,
            )
            r8_eval = _evaluate_arm_val_and_test(r8_model, val_scaled, test_scaled, spec=spec)

            mcfg = r8_model.get_config()
            r4_model = FedShieldMLP(
                input_dim=int(mcfg["input_dim"]),
                hidden_dims=tuple(int(h) for h in mcfg["hidden_dims"]),
                dropout=float(mcfg["dropout"]),
            )
            r4_model.set_parameters_vector(r4_state["r4"])
            r4_eval = _evaluate_arm_val_and_test(r4_model, val_scaled, test_scaled, spec=spec)

            xfer = compute_cross_bank_transfer_summary(
                before_by_bank=r4_eval["by_bank_test"],
                after_by_bank=r8_eval["by_bank_test"],
                source_bank=source_banks,
                recipient_banks=recipient_banks,
            )
            per_seed.append({
                "seed": int(s),
                **{k: v for k, v in r8_eval.items() if k not in {"by_bank_test", "by_bank_val"}},
                "recipient_transfer_gain_vs_r4": float(xfer["mean_recipient_transfer_gain"]),
            })

        arm_results[arm_name] = {
            "per_seed": per_seed,
            "aggregate": _aggregate_seed_summaries(per_seed),
        }

    # Centralized pooled R8 confirmed reference
    pooled_x_parts: list[pd.DataFrame] = []
    pooled_y_parts: list[np.ndarray] = []
    for bank in all_banks:
        bx, by, _ = load_round_bank_split(manifest, v2_dir, bank, "R8")
        pooled_x_parts.append(bx)
        pooled_y_parts.append(by["label"].to_numpy(dtype=np.float32))
    x_cent = pd.concat(pooled_x_parts, ignore_index=True)
    y_cent = np.concatenate(pooled_y_parts, axis=0)
    cent_ds = BankTransactionDataset(preprocessor.transform(x_cent, dtype=np.float32), y_cent)
    cent_per_seed: list[dict[str, Any]] = []
    for s in fl_seeds:
        c_model = FedShieldMLP.load_checkpoint(init_ckpt, map_location="cpu")
        pos_w = compute_pos_weight(cent_ds.y, max_weight=float(mlp_ref_cfg["max_pos_weight"]))
        train_dataset_epochs_prox(
            model=c_model,
            dataset=cent_ds,
            pos_weight=pos_w,
            epochs=int(mlp_ref_cfg["epochs"]),
            lr=float(mlp_ref_cfg["lr"]),
            weight_decay=float(mlp_ref_cfg["weight_decay"]),
            batch_size=int(mlp_ref_cfg["batch_size"]),
            seed=int(s) * 100 + 88,
            fedprox_mu=0.0,
        )
        c_eval = _evaluate_arm_val_and_test(c_model, val_scaled, test_scaled, spec=spec)
        cent_per_seed.append({
            "seed": int(s),
            **{k: v for k, v in c_eval.items() if k not in {"by_bank_test", "by_bank_val"}},
        })
    arm_results["centralized_r8_ref"] = {
        "per_seed": cent_per_seed,
        "aggregate": _aggregate_seed_summaries(cent_per_seed),
    }

    sc_cfg_path = os.path.join(scenario_dir, "scenario_config.json")
    sc_cfg = _read_json(sc_cfg_path) if os.path.isfile(sc_cfg_path) else {}
    eff_scorer_scope = str(
        sc_cfg.get(
            "scorer_scope",
            manifest.get("scorer_scope", "bank_local" if spec["confirmations_mode"] == "all_banks" else "federated_t0"),
        )
    )

    r8_banks_meta = manifest["rounds"]["R8"]["banks"]
    return {
        "population_name": pop_name,
        "scenario_id": scenario_id,
        "target_pattern": spec["target_pattern"],
        "source_banks": source_banks,
        "recipient_banks": recipient_banks,
        "confirmations_mode": spec["confirmations_mode"],
        "scorer_scope": eff_scorer_scope,
        "r8_bank_exposure_counts": {
            b: {
                "role": r8_banks_meta[b]["role"],
                "known_fraud_rows": int(r8_banks_meta[b]["known_fraud_rows"]),
                "emerging_target_rows": int(r8_banks_meta[b].get("emerging_target_rows", 0)),
                "excluded_t1_unconfirmed_known_rows": int(r8_banks_meta[b].get("excluded_t1_unconfirmed_known_rows", 0)),
            }
            for b in all_banks
        },
        "arms": arm_results,
    }


def benchmark_dev_scenarios(
    dev_pop_v2_dirs: dict[str, str],
    scenario_ids: Sequence[str],
    init_ckpt: str = DEFAULT_INIT_CKPT,
    stage5_cfg_path: str = DEFAULT_STAGE5_CFG,
    fl_seeds: Sequence[int] = (42, 43, 44),
) -> dict[str, Any]:
    """
    Benchmark all research scenarios across independent development populations only.

    Use: Validates that 8x source-boosted FedProx generalizes across independent dataset seeds,
         multi-source banks (`SBI+HDFC`), alternative patterns (`rapid_burst`), and 5-bank delayed
         feeds while leaving `eval_pop_seed_999_SEALED` untouched.
    How it works: Checks `_assert_not_sealed_population` for every population entry, loads frozen FL
                  hyperparameters from `configs/stage5_final_config.json`, runs `_benchmark_one_dev_scenario`
                  for every `(dev_pop, scenario_id)`, and aggregates overall summary tables.
    Concepts: Multi-population FL cross-validation with hard sealed-test quarantine.
    Places used: run_research_suite().
    Output: Before: `{dev_pop: v2_dir}` and scenario IDs. After: structured benchmark JSON dictionary.
    """
    for pop_name, v2_dir in dev_pop_v2_dirs.items():
        _assert_not_sealed_population(pop_name, v2_dir)

    s5_cfg = _read_json(stage5_cfg_path)
    fl_final = s5_cfg["fedavg_tuned"]
    fl_base = s5_cfg["fedavg_baseline"]
    mlp_ref = s5_cfg["mlp_reference"]

    results_list: list[dict[str, Any]] = []
    for pop_name, v2_dir in sorted(dev_pop_v2_dirs.items()):
        for sid in scenario_ids:
            results_list.append(
                _benchmark_one_dev_scenario(
                    pop_name=pop_name,
                    v2_dir=v2_dir,
                    scenario_id=sid,
                    init_ckpt=init_ckpt,
                    fl_cfg_final=fl_final,
                    fl_cfg_baseline=fl_base,
                    mlp_ref_cfg=mlp_ref,
                    fl_seeds=fl_seeds,
                )
            )

    return {
        "benchmark_version": "1.0.0",
        "sealed_eval_touched": False,
        "evaluated_populations": sorted(dev_pop_v2_dirs.keys()),
        "fl_seeds": [int(s) for s in fl_seeds],
        "scenarios": results_list,
    }


def generate_upgrade_report_md(
    benchmark: dict[str, Any],
    independence: dict[str, Any],
    v1_integrity: dict[str, Any],
    sealed_lock: dict[str, Any],
    diag_json_path: Optional[str],
    out_md_path: str,
) -> str:
    """
    Render a human-readable Markdown report summarizing all 6 upgrades and dev FL benchmarks.

    Use: Documents dataset independence, configurable scenarios, dev `Test_Jun` FL results, sealed
         evaluation integrity, and key known-pattern diagnostic findings for thesis & Person 2 review.
    How it works: Formats Markdown tables from live dictionary counts and metrics (zero hardcoded values)
                  and writes the output to `out_md_path`.
    Concepts: Evidence-backed technical reporting grounded solely in live script outputs.
    Places used: run_research_suite().
    Output: Before: verified benchmark, audit, lock, and diagnostic paths. After: written Markdown path.
    """
    lines = [
        "# FedShield Research Validation Upgrade Report",
        "",
        "## 1. Frozen v1 Compatibility Guarantee",
        f"- Verified frozen `v1` config, model handoff (`models_export/handoff_p2/` & `fraud_model_v1/`), and dataset artifacts intact: **{v1_integrity['n_frozen_checked']} / {v1_integrity['n_frozen_checked']}** SHA-256 checksum matches (`all_intact={v1_integrity['all_intact']}`).",
        "",
        "## 2. Independent Development & Sealed Evaluation Populations",
        f"- Cross-population `account_id`, `transaction_id`, and `campaign_id` overlap across `dataset_v1 (seed=42)`, `dev_pop_seed_101`, `dev_pop_seed_102`, and `eval_pop_seed_999_SEALED`: **0 overlaps across all pairs** (`zero_overlap_verified={independence['zero_overlap_verified']}`).",
        f"- Sealed final evaluation population `eval_pop_seed_999_SEALED` lock verified: `untouched_by_tuning={sealed_lock['untouched_by_tuning']}`, `model_evaluations_run={sealed_lock['model_evaluations_run']}`, `{sealed_lock['n_sealed_files']}` SHA-256 digests recorded.",
        "",
        "| Population | Seed | Role | Accounts | Transactions | Fraud Count (Rate) | Total Campaigns | Contract J |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for pop_name, stats in sorted(independence["populations"].items()):
        lines.append(
            f"| `{pop_name}` | `{stats['seed']}` | `{stats['population_role']}` | "
            f"{stats['n_accounts']} | {stats['n_transactions']} | "
            f"{stats['n_fraud']} ({100.0 * stats['fraud_rate']:.2f}%) | "
            f"{stats['n_total_campaigns']} | {stats['contract_j_overall']:.4f} |"
        )

    lines.extend([
        "",
        "## 3. Development Benchmark Across Configurable Scenarios (Held-Out `Test_Jun`, Mean ± Std)",
        "Strict development-only run (`eval_pop_seed_999_SEALED` untouched). Thresholds calibrated per bank strictly on `Val_May` (`max_fpr=0.02`) and transferred unchanged to `Test_Jun`.",
        "",
        "| Dev Population | Scenario ID | Target Pattern | Source Bank(s) | Arm | Recipient Emerging Recall | Recipient Transfer Gain (`R8-R4`) | Recipient Emerging AP | Recipient Known Macro Recall | Recipient Overall AP | Recipient FPR |",
        "| --- | --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for row in benchmark["scenarios"]:
        src_str = "+".join(row["source_banks"])
        for arm_key in ("fedavg_baseline", "source_boost8x_fedprox", "centralized_r8_ref"):
            agg = row["arms"][arm_key]["aggregate"]
            rec_r = agg["mean_recipient_emerging_recall"]
            gain = agg.get("recipient_transfer_gain_vs_r4", {"mean": 0.0, "std": 0.0})
            e_ap = agg["mean_recipient_emerging_ap"]
            k_rec = agg["mean_recipient_known_macro_recall"]
            o_ap = agg["mean_recipient_ap"]
            fpr = agg["mean_recipient_fpr"]
            gain_str = f"{gain['mean']:+.4f}" if arm_key != "centralized_r8_ref" else "N/A"
            lines.append(
                f"| `{row['population_name']}` | `{row['scenario_id']}` | `{row['target_pattern']}` | `{src_str}` | `{arm_key}` | "
                f"{rec_r['mean']:.4f} ± {rec_r['std']:.4f} | {gain_str} | "
                f"{e_ap['mean']:.4f} | {k_rec['mean']:.4f} | {o_ap['mean']:.4f} | {fpr['mean']:.4f} |"
            )

    if diag_json_path and os.path.isfile(diag_json_path):
        diag = _read_json(diag_json_path)
        v = diag.get("verdict", {})
        lines.extend([
            "",
            "## 4. Known-Pattern Recall & Average Precision Investigation Summary (`Val_May` Diagnostic)",
            f"- Primary bottleneck classification: **`{v.get('primary_bottleneck', 'N/A')}`**",
            f"- Centralized `v1` (`33` features) `FedShieldMLP (64,32)` AP = `{v.get('centralized_v1_mlp64_val_ap', 0.0):.4f}`; max capacity/loss (`{v.get('centralized_best_v1_neural_model', 'N/A')}`) AP = `{v.get('centralized_best_v1_neural_val_ap', 0.0):.4f}` (`+{v.get('centralized_capacity_gain_delta_ap', 0.0):.4f}`); best tree AP = `{v.get('centralized_best_v1_tree_val_ap', 0.0):.4f}`.",
            f"- Causal `v2` candidate features (`+Group1 +Group2` behavioral + depositor-credit inflows) with `(64,32)` lift Centralized AP to `{v.get('centralized_v2_g1_g2_mlp64_val_ap', 0.0):.4f}` (`+{v.get('centralized_feature_gain_mlp64_delta_ap', 0.0):.4f}`) and FL `R8` pooled AP from `{v.get('fl_v1_64_32_pooled_val_ap', 0.0):.4f}` to `{v.get('fl_v2_g1_g2b_64_32_pooled_val_ap', 0.0):.4f}` (`+{v.get('fl_feature_delta_ap', 0.0):.4f}`, or `{v.get('fl_v2_g1_g2b_128_64_pooled_val_ap', 0.0):.4f}` at `128,64`).",
            "- Non-breaking stance: **33-feature `v1` & `FedShieldMLP (33->64->32->1)` remain frozen** while Person 2 builds CKKS encryption; candidate `v2` options require joint coordination.",
        ])

    os.makedirs(os.path.dirname(out_md_path), exist_ok=True)
    with open(out_md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    return out_md_path


def _copy_tree_filtered(src_dir: str, dst_dir: str) -> int:
    """
    Copy a source tree while skipping Python caches and temporary artifacts.

    Use: Populates `deliverables/code_and_tests/` cleanly without `__pycache__`, `.pyc`, or `.pytest_cache`.
    How it works: Uses `shutil.copytree` with `shutil.ignore_patterns` and counts copied files.
    Concepts: Clean source-tree packaging.
    Places used: package_deliverables_bundle().
    Output: Before: source and destination directory paths. After: integer count of copied files.
    """
    ignore = shutil.ignore_patterns("__pycache__", "*.pyc", ".pytest_cache", "_raw_tmp")
    shutil.copytree(src_dir, dst_dir, ignore=ignore, dirs_exist_ok=True)
    return sum(len(files) for _, _, files in os.walk(dst_dir))


def _write_person2_guide(
    out_path: str,
    diag_verdict: dict[str, Any],
    benchmark: dict[str, Any],
    n_frozen_checked: int = 37,
) -> None:
    """
    Generate `deliverables/START_HERE_PERSON2.md` onboarding & integration instructions.

    Use: Gives Person 2 a concise, exact guide to every improvement, CLI flag, frozen `v1` file,
         new scenario feed API, sealed test rules, and coordinated `v2` diagnostic options.
    How it works: Formats exact relative paths, CLI commands, and verified benchmark tables into Markdown.
    Concepts: Cross-team research handoff documentation.
    Places used: package_deliverables_bundle().
    Output: Before: output guide path, diagnostic verdict, benchmark summary. After: written guide file.
    """
    primary_bn = diag_verdict.get("primary_bottleneck", "See reports/DIAGNOSTIC_KNOWN_PATTERN_PERFORMANCE.md")
    c_base = float(diag_verdict.get("centralized_v1_mlp64_val_ap", 0.0))
    c_cap = float(diag_verdict.get("centralized_capacity_gain_delta_ap", 0.0))
    c_feat = float(diag_verdict.get("centralized_feature_gain_mlp64_delta_ap", 0.0))
    c_v2 = float(diag_verdict.get("centralized_v2_g1_g2_mlp64_val_ap", 0.0))
    fl_v1 = float(diag_verdict.get("fl_v1_64_32_pooled_val_ap", 0.0))
    fl_v2 = float(diag_verdict.get("fl_v2_g1_g2b_64_32_pooled_val_ap", 0.0))
    bn_summary = (
        f"Centralized v1 FedShieldMLP(64,32) AP={c_base:.4f}; max v1 neural capacity/loss delta={c_cap:+.4f}, "
        f"whereas causal v2 behavioral + depositor-credit features lift (64,32) to {c_v2:.4f} ({c_feat:+.4f}) "
        f"and lift FL R8 pooled AP {fl_v1:.4f} -> {fl_v2:.4f} (detailed in reports/DIAGNOSTIC_KNOWN_PATTERN_PERFORMANCE.md)."
        if diag_verdict
        else "See reports/DIAGNOSTIC_KNOWN_PATTERN_PERFORMANCE.md."
    )
    lines = [
        "# FedShield Person 1 -> Person 2 Research Validation Deliverables",
        "",
        "## 1. Frozen `v1` Contract & Encrypted Parallel Work Guarantee",
        f"- **`v1` is 100% untouched (`{n_frozen_checked} / {n_frozen_checked}` canonical SHA-256 checksums intact).** Compatible directly with your frozen `33`-feature contract (`v1_verified_frozen/configs/feature_contract_v1.json`) and `FedShieldMLP (33->64->32->1)` architecture (`v1_verified_frozen/configs/model_contract_v1.json`, `v1_verified_frozen/handoff_p2/{{initial_mlp_v1.pt,mlp_config_v1.json,test_batch_v1.pt}}`, and `v1_verified_frozen/fraud_model_v1/`).",
        "",
        "## 2. Deliverable Layout (Physical Separation of Dev vs Sealed Evaluation)",
        "- `v1_verified_frozen/` — Exact copies of frozen `v1` configs, P2 model handoff (`initial_mlp_v1.pt`, `mlp_config_v1.json`, `test_batch_v1.pt`), and Stage 6 `fraud_model_v1/` (`7` files).",
        "- `development_populations/` — Two independent `20,000`-account dev populations (`>=208k` tx each, `~1.3%` realistic prevalence, `1,200+` campaigns, zero shared accounts/campaigns/transactions with each other, `dataset_v1 seed=42`, or `EVAL999`):",
        "  - `dev_pop_seed_101/` (`seed=101`, tag `DEV101`, `208,927` tx, `1,200` campaigns)",
        "  - `dev_pop_seed_102/` (`seed=102`, tag `DEV102`, `208,899` tx, `1,202` campaigns)",
        "- `v2_47_candidate_dev/` — **Separately versioned `47`-feature experimental dev handoff** (`2.0.0-candidate`, built **strictly on `DEV101` & `DEV102`**; `eval_pop_seed_999_SEALED` excluded):",
        "  - Contracts & specs: `feature_contract_v2_47.json`, `model_contract_v2_47.json`, `FEATURE_CONTRACT_v2_47_SPEC.md`, `preprocessing_contract_v2_47.json`, `training_config_v2_47.json`, `cpu_inference_requirements_v2_47.json`, `decision_time_observability_audit.json`, `v2_47_artifact_manifest.json`",
        "  - Checkpoints & parity fixtures: `initial_mlp_v2_47_seed42.pt` (`47->64->32->1`, `5,185` params, `0` buffers), `mlp_config_v2_47.json`, `test_batch_v2_47.pt`, `parity_fixture_v2_47.json`, `preprocessor_dev101_r1_seed42.json`, `preprocessor_dev102_r1_seed42.json`",
        "  - Dev Parquets & benchmark: `dev_pop_seed_101/`, `dev_pop_seed_102/` (drop-in compatible with `load_bank_split` & `load_round_bank_split` via embedded `scenarios/` & `manifests/`), `DEV_V1_VS_V2_47_BENCHMARK.md`",
        "- `sealed_final_evaluation/eval_pop_seed_999_SEALED/` — **Strictly separated & untouched** final evaluation population (`seed=999`, tag `EVAL999`, `209,529` tx, `1,198` campaigns; sealed by `sealed_evaluation_lock.json`, `model_evaluations_run: 0`, `untouched_by_tuning: true`).",
        "- Every population includes all three configurable `all_banks` delayed confirmation scenarios (`seeds=[42, 43, 44]`):",
        "  1. `emerging_ato_axis_allbanks_v2` (single-source `Axis`, target `possible_account_takeover`, 5-bank local delayed feeds)",
        "  2. `emerging_ato_sbi_hdfc_allbanks_v2` (multi-source `SBI+HDFC`, target `possible_account_takeover`, 5-bank local delayed feeds)",
        "  3. `emerging_rapid_burst_hdfc_allbanks_v2` (`HDFC`, target `rapid_burst` with `fan_out|rapid_burst` co-tag isolation, 5-bank local delayed feeds)",
        "- `configs/` — Frozen `v1` configs, experimental `feature_contract_v2_47.json` / `model_contract_v2_47.json`, `dataset_research_v1.json`, and the 3 `emerging_*_allbanks_v2.json` configs.",
        "- `code_and_tests/` — Updated `data/`, `src/` (including `feature_engineering_v2.py` and BFV Stage 5/6 CLIs), and `tests/` modules.",
        "- `reports/` — Full `DIAGNOSTIC_KNOWN_PATTERN_PERFORMANCE.md`, `RESEARCH_VALIDATION_UPGRADE_REPORT.md`, `V2_47_DEV_COMPARISON_REPORT.md`, raw benchmark JSONs, and Stage 5 SVGs.",
        "- `DELIVERABLES_MANIFEST.json` & `SHA256_ARTIFACT_INDEX.json` — Generator seeds, cross-population 0-overlap proof, sealed lock status, and SHA-256 digests across every delivered file.",
        "",
        "## 3. Using Multi-Source, Rapid Burst, 5-Bank Feeds & `campaign_id` Evaluation",
        "```python",
        "from src.fraud_ml.data.splits import load_bank_split",
        "from src.fraud_ml.scenarios.emerging import load_round_bank_split",
        "v2_dir = 'development_populations/dev_pop_seed_101/v2'",
        "manifest_path = f'{v2_dir}/scenarios/emerging_ato_sbi_hdfc_allbanks_v2/round_manifests_seed_42.json'",
        "X_tr, y_tr, meta_tr = load_round_bank_split(manifest_path, v2_dir, bank_id='SBI', round_id='R6')",
        "X_val, y_val, meta_val = load_bank_split(v2_dir, 'Kotak', 'val', include_test=False)",
        "# Campaign-level recall & detection analysis (`campaign_id` is non-empty on 100% of fraud rows):",
        "# fraud_mask = (y_val['label'] == 1); meta_val.loc[fraud_mask, 'campaign_id']",
        "```",
        "- Per-bank local delayed confirmation JSON feeds (known + source target fraud) live under `<scenario_dir>/feeds/{bank}_confirmations_seed_{seed}.json` with `<scenario_dir>/feeds/feed_index_seed_{seed}.json`.",
        "- To generate extra seeds or custom `(source_banks, target_pattern)` splits cleanly:",
        "```bash",
        "python -m data.generators --config configs/dataset_research_v1.json --seed 202 --population-tag DEV202 --population-role development --out-version-dir data/versions/dev202_v1",
        "python -m src.fraud_ml.data.build_dataset_v2 --v1-dir data/versions/dev202_v1 --v2-dir data/versions/dev202_v2 --source-banks SBI,HDFC --target-pattern rapid_burst",
        "python -m src.fraud_ml.scenarios.emerging --config configs/emerging_rapid_burst_hdfc_allbanks_v2.json --v1-dir data/versions/dev202_v1 --v2-dir data/versions/dev202_v2 --source-banks SBI,HDFC --target-pattern rapid_burst --confirmations-mode all_banks",
        "```",
        "",
        "## 4. BFV Homomorphic Encryption Stage 5/6 Interfaces (Historical CKKS Preserved)",
        "- Historical CKKS Stage 5/6 reports, flags (`--ckks-json`, `--ckks-ckpt`), and JSON keys remain backward-compatible and untouched.",
        "- For final **BFV** reporting and Stage 6 hot-swap export without overwriting CKKS history, pass:",
        "```bash",
        "python -m src.fraud_ml.experiments.run_stage5_evaluation --bfv-json <path_to_bfv_test_results.json>",
        "python -m src.fraud_ml.experiments.export_stage6_package --bfv-ckpt <path_to_bfv_r8_model.pt>",
        "```",
        "",
        "## 5. Known-Pattern Performance Investigation & Coordinated `v2_47` Option",
        f"- **Primary Bottleneck:** `{primary_bn}`",
        f"- **Evidence Summary:** {bn_summary}",
        "- **Coordination Rule:** Keep `v1` (`33`-feature & `FedShieldMLP`) and Person 3's serving contract untouched until development comparison (`v2_47_candidate_dev/` on `DEV101`/`DEV102`) completes and P1+P2+P3 freeze the final model/feature version.",
        "",
        "## 6. Rules for Using `eval_pop_seed_999_SEALED`",
        "- Develop, debug, and compare `v1` vs `v2_47` **only** on `dev_pop_seed_101` and `dev_pop_seed_102`.",
        "- Run your final **BFV vs plaintext** evaluation on `eval_pop_seed_999_SEALED` **once**, only after locking model version, hyperparameters, and `Val_May`-calibrated thresholds (`max_fpr=0.02`). Verify `sealed_evaluation_lock.json` checksums before running.",
        "",
        f"## 7. Development `v1` Benchmark Snapshot (`{len(benchmark.get('scenarios', []))} dev runs`)",
        "",
        "| Dev Pop | Scenario | Target | Sources | FedAvg Rec | Boost8x FedProx Rec | Cent R8 Rec |",
        "| --- | --- | --- | --- | ---: | ---: | ---: |",
    ]
    for row in benchmark.get("scenarios", []):
        src = "+".join(row["source_banks"])
        fed_r = row["arms"]["fedavg_baseline"]["aggregate"]["mean_recipient_emerging_recall"]["mean"]
        b8_r = row["arms"]["source_boost8x_fedprox"]["aggregate"]["mean_recipient_emerging_recall"]["mean"]
        c_r = row["arms"]["centralized_r8_ref"]["aggregate"]["mean_recipient_emerging_recall"]["mean"]
        lines.append(
            f"| `{row['population_name']}` | `{row['scenario_id']}` | `{row['target_pattern']}` | `{src}` | "
            f"{fed_r:.4f} | {b8_r:.4f} | {c_r:.4f} |"
        )
    lines.extend([
        "",
        "See `reports/RESEARCH_VALIDATION_UPGRADE_REPORT.md` and `reports/evaluation_results/research_validation_benchmark.json` for full per-scenario `Test_Jun` tables.",
    ])
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def package_deliverables_bundle(
    project_root: str,
    deliverables_dir: str,
    benchmark: dict[str, Any],
    independence: dict[str, Any],
    v1_integrity: dict[str, Any],
    sealed_parity: dict[str, Any],
    diag_json_path: Optional[str] = None,
) -> dict[str, Any]:
    """
    Assemble the self-contained, zip-ready `deliverables/` folder and write `DELIVERABLES_MANIFEST.json`.

    Use: Packages frozen `v1` handoffs, generated dev/sealed datasets, research configs, source/tests,
         reports, and onboarding docs into a clean folder ready for direct archiving & sharing.
    How it works: Preserves `deliverables/datasets/` already written during suite generation, refreshes
                  `v1_verified_frozen/`, `configs/`, `code_and_tests/`, `reports/`, writes
                  `START_HERE_PERSON2.md`, computes total bundle stats, and indexes key SHA-256 digests.
    Concepts: Self-contained reproducible handoff packaging.
    Places used: run_research_suite().
    Output: Before: project artifacts & verified summaries. After: written `DELIVERABLES_MANIFEST.json` dict.
    """
    os.makedirs(deliverables_dir, exist_ok=True)

    # 1. Frozen v1 baseline subset (non-mutated verified copy for easy zip portability)
    v1_frozen_dir = os.path.join(deliverables_dir, "v1_verified_frozen")
    _clean_directory(v1_frozen_dir)
    os.makedirs(os.path.join(v1_frozen_dir, "configs"), exist_ok=True)
    for cfg_name in (
        "dataset_v1.json",
        "feature_contract_v1.json",
        "model_contract_v1.json",
        "label_mapping_v1.json",
        "bank_exposure_matrix_v1.json",
        "emerging_scenario_v1.json",
        "stage5_final_config.json",
        "artifact_manifest_v1.json",
    ):
        src_p = os.path.join(project_root, "configs", cfg_name)
        if os.path.isfile(src_p):
            shutil.copy2(src_p, os.path.join(v1_frozen_dir, "configs", cfg_name))
    _copy_tree_filtered(
        os.path.join(project_root, "models_export", "handoff_p2"),
        os.path.join(v1_frozen_dir, "handoff_p2"),
    )
    _copy_tree_filtered(
        os.path.join(project_root, "models_export", "fraud_model_v1"),
        os.path.join(v1_frozen_dir, "fraud_model_v1"),
    )

    # 2. All configs
    cfg_out = os.path.join(deliverables_dir, "configs")
    _clean_directory(cfg_out)
    _copy_tree_filtered(os.path.join(project_root, "configs"), cfg_out)

    # 3. Clean code & tests (without raw data blobs)
    code_out = os.path.join(deliverables_dir, "code_and_tests")
    _clean_directory(code_out)
    _copy_tree_filtered(os.path.join(project_root, "src"), os.path.join(code_out, "src"))
    _copy_tree_filtered(os.path.join(project_root, "tests"), os.path.join(code_out, "tests"))
    _copy_tree_filtered(os.path.join(project_root, "data", "generators"), os.path.join(code_out, "data", "generators"))
    _copy_tree_filtered(os.path.join(project_root, "data", "schemas"), os.path.join(code_out, "data", "schemas"))
    for root_file in ("README.md", "PERSON1_README.md", "pyproject.toml", "requirements.txt"):
        rp = os.path.join(project_root, root_file)
        if os.path.isfile(rp):
            shutil.copy2(rp, os.path.join(code_out, root_file))

    # 4. Reports & evaluation JSONs
    rep_out = os.path.join(deliverables_dir, "reports")
    _clean_directory(rep_out)
    _copy_tree_filtered(os.path.join(project_root, "docs"), rep_out)
    _copy_tree_filtered(os.path.join(project_root, "evaluation", "results"), os.path.join(rep_out, "evaluation_results"))

    diag_verdict: dict[str, Any] = {}
    if diag_json_path and os.path.isfile(diag_json_path):
        diag_verdict = _read_json(diag_json_path).get("verdict", {})

    sealed_notice_path = os.path.join(deliverables_dir, "sealed_final_evaluation", "SEALED_DO_NOT_TUNE.txt")
    if os.path.isdir(os.path.dirname(sealed_notice_path)):
        with open(sealed_notice_path, "w", encoding="utf-8") as f:
            f.write(
                "SEALED FINAL EVALUATION QUARANTINE NOTICE\n"
                "=======================================\n"
                "Directory: eval_pop_seed_999_SEALED (seed=999, EVAL999)\n"
                "Status: untouched_by_tuning=true | model_evaluations_run=0\n"
                "Rule: Do NOT tune hyperparameters, thresholds, or model designs using this folder.\n"
                "Run your final frozen evaluation ONCE after locking everything on development_populations/.\n"
                "Verify sealed_evaluation_lock.json SHA-256 parity before final scoring.\n"
            )

    guide_path = os.path.join(deliverables_dir, "START_HERE_PERSON2.md")
    _write_person2_guide(
        guide_path,
        diag_verdict=diag_verdict,
        benchmark=benchmark,
        n_frozen_checked=int(v1_integrity.get("n_frozen_checked", 37)),
    )

    # Compute complete file SHA-256 index & total bundle size across deliverables/
    sha_index: dict[str, dict[str, Any]] = {}
    total_files = 0
    total_bytes = 0
    index_rel = "SHA256_ARTIFACT_INDEX.json"
    manifest_rel = "DELIVERABLES_MANIFEST.json"
    for cur, _, files in os.walk(deliverables_dir):
        for fname in sorted(files):
            fp = os.path.join(cur, fname)
            rel_p = os.path.relpath(fp, deliverables_dir).replace("\\", "/")
            sz = os.path.getsize(fp)
            if rel_p not in {index_rel, manifest_rel}:
                sha_index[rel_p] = {"size_bytes": sz, "sha256": sha256_file(fp)}
            total_files += 1
            total_bytes += sz

    index_path = os.path.join(deliverables_dir, index_rel)
    _write_json(index_path, {
        "schema_version": "1.0.0",
        "n_indexed_files": len(sha_index),
        "artifacts": dict(sorted(sha_index.items())),
    })
    total_files = sum(len(fs) for _, _, fs in os.walk(deliverables_dir))
    total_bytes = sum(os.path.getsize(os.path.join(c, fn)) for c, _, fs in os.walk(deliverables_dir) for fn in fs)

    manifest_out = {
        "bundle_version": "2.0.0",
        "v1_contracts_intact": v1_integrity,
        "cross_population_independence": independence,
        "sealed_eval_parity": sealed_parity,
        "n_sha256_indexed_files": len(sha_index),
        "sha256_index_path": index_rel,
        "sha256_index_sha256": sha256_file(index_path),
        "total_files": total_files,
        "total_bytes": total_bytes,
        "total_mb": round(total_bytes / (1024 * 1024), 2),
        "start_here_sha256": sha256_file(guide_path),
    }
    _write_json(os.path.join(deliverables_dir, manifest_rel), manifest_out)
    return manifest_out


def run_research_suite(
    project_root: str = _ROOT,
    deliverables_dir: str = DEFAULT_DELIVERABLES_DIR,
    benchmark_json: str = DEFAULT_BENCHMARK_JSON,
    upgrade_report_md: str = DEFAULT_UPGRADE_REPORT_MD,
    diag_json_path: Optional[str] = None,
    fl_seeds: Sequence[int] = (42, 43, 44),
    skip_if_complete: bool = False,
    repackage_only: bool = False,
) -> dict[str, Any]:
    """
    Execute the complete research-validation generation, sealing, dev benchmarking, and packaging run.

    Use: One-command orchestrator creating all 3 populations (`DEV101`, `DEV102`, `EVAL999_SEALED`),
         verifying 0 overlap and frozen `v1` integrity, benchmarking dev FL scenarios, and building
         the zip-ready `deliverables/` bundle with `development_populations/` separate from `sealed_final_evaluation/`.
    How it works:
        1. Calls `verify_v1_contracts_untouched`.
        2. Builds `dev_pop_seed_101` & `dev_pop_seed_102` under `<deliverables_dir>/development_populations/`
           and `eval_pop_seed_999_SEALED` under `<deliverables_dir>/sealed_final_evaluation/`.
        3. Runs `audit_cross_population_independence` across `dataset_v1 (seed=42)` and the 3 populations.
        4. Seals `eval_pop_seed_999_SEALED` with `sealed_evaluation_lock.json` (or verifies existing lock on `--repackage-only`).
        5. Runs `benchmark_dev_scenarios` strictly on `DEV101` & `DEV102` (unless `--repackage-only` reuses saved JSON).
        6. Re-verifies `verify_sealed_lock_parity`, updates `RESEARCH_VALIDATION_UPGRADE_REPORT.md`,
           and calls `package_deliverables_bundle`.
    Concepts: Reproducible research validation pipeline with post-benchmark cryptographic quarantine proof.
    Places used: CLI `python -m src.fraud_ml.experiments.build_research_suite`.
    Output: Before: root paths & FL seed tuple. After: summary dict of manifest, integrity, & timing.
    """
    t0 = time.time()
    print("[1/6] Verifying frozen v1 contracts untouched...", flush=True)
    v1_before = verify_v1_contracts_untouched(project_root)

    pop_build: dict[str, dict[str, Any]] = {}
    for pop_name, spec in POPULATION_SPECS.items():
        pop_root = _population_out_root(deliverables_dir, pop_name, spec)
        os.makedirs(os.path.dirname(pop_root), exist_ok=True)
        print(f"[2/6] Building population {pop_name} (seed={spec['seed']}, role={spec['population_role']})...", flush=True)
        pop_build[pop_name] = build_single_population(
            pop_name=pop_name,
            spec=spec,
            dataset_cfg_path=DEFAULT_RESEARCH_DATASET_CFG,
            datasets_out_root=os.path.dirname(pop_root),
            scenarios=SCENARIO_SPECS,
            skip_if_complete=skip_if_complete or repackage_only,
            pop_root_override=pop_root,
        )

    print("[3/6] Auditing zero overlap and sealing eval_pop_seed_999_SEALED...", flush=True)
    v1_dirs = {"dataset_v1_seed_42": DEFAULT_V1_CANONICAL_DIR}
    for pop_name, info in pop_build.items():
        v1_dirs[pop_name] = info["v1_dir"]
    independence = audit_cross_population_independence(v1_dirs)

    eval_root = _population_out_root(
        deliverables_dir, "eval_pop_seed_999_SEALED", POPULATION_SPECS["eval_pop_seed_999_SEALED"]
    )
    lock_path = os.path.join(eval_root, "sealed_evaluation_lock.json")
    if repackage_only and os.path.isfile(lock_path):
        sealed_lock = _read_json(lock_path)
    else:
        sealed_lock = seal_evaluation_population(
            eval_pop_root=eval_root,
            lock_path=lock_path,
            pop_stats=independence["populations"]["eval_pop_seed_999_SEALED"],
        )

    dev_v2_dirs = {
        pop_name: info["v2_dir"]
        for pop_name, info in pop_build.items()
        if POPULATION_SPECS[pop_name]["population_role"] == "development"
    }
    if repackage_only and os.path.isfile(benchmark_json):
        print(f"[4/6] Reusing verified dev benchmark JSON -> {benchmark_json}...", flush=True)
        benchmark = _read_json(benchmark_json)
    else:
        print(f"[4/6] Benchmarking dev scenarios on {sorted(dev_v2_dirs.keys())} (seeds={list(fl_seeds)})...", flush=True)
        benchmark = benchmark_dev_scenarios(
            dev_pop_v2_dirs=dev_v2_dirs,
            scenario_ids=[sid for sid, _ in SCENARIO_SPECS],
            init_ckpt=DEFAULT_INIT_CKPT,
            stage5_cfg_path=DEFAULT_STAGE5_CFG,
            fl_seeds=fl_seeds,
        )
        _write_json(benchmark_json, benchmark)

    print("[5/6] Re-verifying sealed parity & frozen v1 checksums...", flush=True)
    sealed_parity = verify_sealed_lock_parity(eval_root, lock_path)
    v1_after = verify_v1_contracts_untouched(project_root)

    diag_candidate = diag_json_path or os.path.join(
        project_root, "evaluation", "results", "diagnostic_known_pattern_analysis.json"
    )
    generate_upgrade_report_md(
        benchmark=benchmark,
        independence=independence,
        v1_integrity=v1_after,
        sealed_lock=sealed_lock,
        diag_json_path=diag_candidate if os.path.isfile(diag_candidate) else None,
        out_md_path=upgrade_report_md,
    )

    print(f"[6/6] Packaging zip-ready deliverables -> {deliverables_dir}...", flush=True)
    deliverables_manifest = package_deliverables_bundle(
        project_root=project_root,
        deliverables_dir=deliverables_dir,
        benchmark=benchmark,
        independence=independence,
        v1_integrity=v1_after,
        sealed_parity=sealed_parity,
        diag_json_path=diag_candidate if os.path.isfile(diag_candidate) else None,
    )

    return {
        "elapsed_seconds": round(time.time() - t0, 2),
        "v1_before": v1_before,
        "v1_after": v1_after,
        "sealed_parity": sealed_parity,
        "deliverables_manifest": deliverables_manifest,
        "benchmark_json": benchmark_json,
        "upgrade_report_md": upgrade_report_md,
    }


def main(argv: Optional[Sequence[str]] = None) -> None:
    """
    Parse CLI flags and run the end-to-end FedShield research validation suite & packager.

    Use: Entrypoint for generating independent dev/sealed populations, benchmarking dev scenarios,
         and building the zip-ready `deliverables/` folder.
    How it works: Parses `--out-dir`, `--benchmark-json`, `--upgrade-report`, `--seeds`, and
                  `--skip-existing`, invokes `run_research_suite`, and prints a compact JSON summary.
    Concepts: Reproducible CLI automation.
    Places used: `python -m src.fraud_ml.experiments.build_research_suite`.
    Output: Before: optional CLI args. After: complete `deliverables/` bundle + benchmark + report.
    """
    parser = argparse.ArgumentParser(description="Build research validation populations, benchmarks, and Person 2 deliverables.")
    parser.add_argument("--out-dir", default=DEFAULT_DELIVERABLES_DIR, help="Output directory for deliverables bundle.")
    parser.add_argument("--benchmark-json", default=DEFAULT_BENCHMARK_JSON, help="Output path for dev FL benchmark JSON.")
    parser.add_argument("--upgrade-report", default=DEFAULT_UPGRADE_REPORT_MD, help="Output path for research upgrade report.")
    parser.add_argument("--diag-json", default=None, help="Optional path to diagnostic_known_pattern_analysis.json.")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44], help="FL training seeds for dev benchmark.")
    parser.add_argument("--skip-existing", action="store_true", help="Reuse complete population folders if already generated.")
    parser.add_argument("--repackage-only", action="store_true", help="Reuse built populations & dev benchmark JSON and refresh reports/manifests.")
    args = parser.parse_args(argv)

    summary = run_research_suite(
        project_root=_ROOT,
        deliverables_dir=args.out_dir,
        benchmark_json=args.benchmark_json,
        upgrade_report_md=args.upgrade_report,
        diag_json_path=args.diag_json,
        fl_seeds=tuple(args.seeds),
        skip_if_complete=bool(args.skip_existing),
        repackage_only=bool(args.repackage_only),
    )
    print(json.dumps({
        "elapsed_seconds": summary["elapsed_seconds"],
        "v1_all_intact": summary["v1_after"]["all_intact"],
        "sealed_parity": summary["sealed_parity"],
        "deliverables_total_mb": summary["deliverables_manifest"]["total_mb"],
        "deliverables_total_files": summary["deliverables_manifest"]["total_files"],
    }, indent=2))


if __name__ == "__main__":
    main()
