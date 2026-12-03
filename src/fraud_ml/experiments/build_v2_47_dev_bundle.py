"""
build_v2_47_dev_bundle.py — Separately versioned v2_47 (47-feature) dev dataset builder & comparator.

What this file does:
    Assembles and evaluates Person 1's separately versioned `v2_47` causal feature candidate
    (`FEATURE_CONTRACT_V2_VERSION = "2.0.0-candidate"`, `47` features = `33` base + `9` Group 1 behavioral
    + `5` Group 2b depositor-credit pass-through inflows) STRICTLY on the independent development
    populations (`dev_pop_seed_101`, `dev_pop_seed_102`), leaving:
      - All frozen `v1` contracts, Person 3's `models_export/fraud_model_v1/`, and `dataset_v1`/`dataset_v2` untouched.
      - `deliverables/sealed_final_evaluation/eval_pop_seed_999_SEALED` 100% SEALED & UNTOUCHED.
    Runs 3-seed (`[42, 43, 44]`) `source_boost8x_fedprox` `Test_Jun` comparisons (thresholds calibrated
    strictly on `Val_May`) between frozen `v1 (33)` and candidate `v2_47 (47)` across all 3 scenarios
    (`Axis` ATO, `SBI+HDFC` ATO, `HDFC rapid_burst`), recording Overall AP, Known Macro Recall,
    `possible_mule_network` AP/Recall, Emerging Recall, Transfer Gain, and FPR.

Overall design:
    Composes `feature_engineering_v2.build_v2_47_splits_for_population`, `CausalPreprocessor.from_federated_stats`,
    `fl_helpers.run_fedprox_fl_rounds`, and `build_research_suite.verify_sealed_lock_parity`, outputting
    a clean self-contained `deliverables/v2_47_candidate_dev/` bundle + Markdown specs & reports.

Elements:
    DEFAULT_V2_47_DIR, write_feature_contract_v2_47_spec, run_v2_47_dev_benchmark,
    write_v2_47_comparison_report_md, build_v2_47_dev_bundle, main.

Final output:
    `deliverables/v2_47_candidate_dev/` (Parquet splits for `DEV101`/`DEV102`, initial checkpoint
    `initial_mlp_v2_47_seed42.pt`, contracts, spec Markdown, benchmark Markdown),
    `evaluation/results/v2_47_dev_comparison.json`, and `docs/V2_47_DEV_COMPARISON_REPORT.md`.
"""

import argparse
import json
import os
import shutil
import time
from typing import Any, Optional, Sequence

import numpy as np
import pandas as pd
import torch

from src.fraud_ml.data.preprocessing import CausalPreprocessor
from src.fraud_ml.data.torch_loaders import BankTransactionDataset
from src.fraud_ml.evaluation.emerging_metrics import (
    compute_cross_bank_transfer_summary,
    evaluate_scope_with_patterns,
)
from src.fraud_ml.evaluation.metrics import select_threshold_for_max_fpr
from src.fraud_ml.experiments.build_research_suite import (
    DEFAULT_DELIVERABLES_DIR,
    DEFAULT_INIT_CKPT,
    DEFAULT_STAGE5_CFG,
    SCENARIO_SPECS,
    _assert_not_sealed_population,
    _read_json,
    _score_tensor_probs,
    _write_json,
    sha256_file,
    verify_sealed_lock_parity,
    verify_v1_contracts_untouched,
)
from src.fraud_ml.experiments.fl_helpers import (
    prepare_scaled_scopes,
    run_fedprox_fl_rounds,
)
from src.fraud_ml.experiments.run_stage4_protocol import (
    _resolve_manifest_path,
    _resolve_protocol_spec,
)
from src.fraud_ml.features.feature_engineering_v2 import (
    BINARY_FEATURE_COLUMNS_V2_47,
    CONTINUOUS_FEATURE_COLUMNS_V2_47,
    FEATURE_COLUMNS_V2_47,
    FEATURE_CONTRACT_V2_VERSION,
    GROUP1_BEHAVIORAL_COLUMNS,
    GROUP2B_DEPOSITOR_INFLOW_COLUMNS,
    build_v2_47_splits_for_population,
    engineer_features_v2_47,
)
from src.fraud_ml.models.mlp import FedShieldMLP

_ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
DEFAULT_V2_47_DIR = os.path.join(DEFAULT_DELIVERABLES_DIR, "v2_47_candidate_dev")
DEFAULT_FEATURE_CONTRACT_V2 = os.path.join(_ROOT, "configs", "feature_contract_v2_47.json")
DEFAULT_MODEL_CONTRACT_V2 = os.path.join(_ROOT, "configs", "model_contract_v2_47.json")
DEFAULT_V2_47_BENCH_JSON = os.path.join(_ROOT, "evaluation", "results", "v2_47_dev_comparison.json")
DEFAULT_V2_47_REPORT_MD = os.path.join(_ROOT, "docs", "V2_47_DEV_COMPARISON_REPORT.md")


def _load_split_parquet_dir(
    v2_root: str,
    bank_id: str,
    split: str,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Load aligned `(X, y, meta)` Parquets from any `v1` (`33`) or `v2_47` (`47`) bank folder.

    Use: Shared loader enabling clean side-by-side FL evaluation across both feature contracts
         without mutating `v1` loaders or touching sealed evaluation populations.
    How it works: Reads `<v2_root>/banks/<bank_id>/<split>_{features,labels,metadata}.parquet`.
    Concepts: Contract-agnostic bank split reading inside quarantined development trees.
    Places used: `_fit_r1_preprocessor_for_contract()`, `_load_round_datasets_for_contract()`, `run_v2_47_dev_benchmark()`.
    Output: Before: dataset root, bank ID, split name. After: `(X_df, y_df, meta_df)` tuple.
    """
    bdir = os.path.join(v2_root, "banks", bank_id)
    return (
        pd.read_parquet(os.path.join(bdir, f"{split}_features.parquet")),
        pd.read_parquet(os.path.join(bdir, f"{split}_labels.parquet")),
        pd.read_parquet(os.path.join(bdir, f"{split}_metadata.parquet")),
    )


def _fit_r1_preprocessor_for_contract(
    v2_root: str,
    manifest: dict[str, Any],
    banks: Sequence[str],
    continuous_cols: Optional[Sequence[str]] = None,
    binary_cols: Optional[Sequence[str]] = None,
    contract_version: Optional[str] = None,
) -> CausalPreprocessor:
    """
    Fit a federated `CausalPreprocessor` strictly from bank-local `R1` sufficient statistics.

    Use: Reconstructs identical global scalers for both `v1 (33)` and `v2_47 (47)` without pooling
         raw rows or peeking at `Val_May` / `Test_Jun`.
    How it works: Filters each bank's `train` Parquet to `manifest['rounds']['R1']['banks'][b]['transaction_ids']`,
                  computes `(count, sum, sum_sq)` locally via `compute_local_stats`, and combines via
                  `from_federated_stats`.
    Concepts: Privacy-preserving federated first/second moment aggregation across contracts.
    Places used: `run_v2_47_dev_benchmark()`.
    Output: Before: dataset root, manifest, bank list, schema cols. After: fitted `CausalPreprocessor`.
    """
    stats_list: list[dict[str, Any]] = []
    for bank in banks:
        tids = set(str(t) for t in manifest["rounds"]["R1"]["banks"][bank]["transaction_ids"])
        bx, _, bm = _load_split_parquet_dir(v2_root, bank, "train")
        mask = bm["transaction_id"].astype(str).isin(tids).to_numpy()
        stats_list.append(
            CausalPreprocessor.compute_local_stats(bx.loc[mask], continuous_columns=continuous_cols)
        )
    return CausalPreprocessor.from_federated_stats(
        stats_list,
        continuous_columns=continuous_cols,
        binary_columns=binary_cols,
        feature_contract_version=contract_version,
    )


def _load_round_datasets_for_contract(
    manifest: dict[str, Any],
    v2_feat_root: str,
    v2_label_root: str,
    preprocessor: CausalPreprocessor,
    rounds: Sequence[str],
    banks: Sequence[str],
) -> dict[tuple[str, str], BankTransactionDataset]:
    """
    Build `{(round_id, bank_id): BankTransactionDataset}` reusing causal round confirmation manifests.

    Use: Replays exact Stage 4 delayed confirmation round schedules (`R1..R8`) on both `v1` and `v2_47`
         feature Parquets cleanly, ensuring apples-to-apples training supervision across contracts.
    How it works: Loads each bank's `train` features once, applies `manifest['rounds'][rid]['banks'][b]`
                  allowed `transaction_ids` and delayed target label masking (`confirmed_target_tids`),
                  transforms features with `preprocessor`, and caches `BankTransactionDataset`.
    Concepts: Identical delayed supervision alignment across separate feature contracts.
    Places used: `run_v2_47_dev_benchmark()`.
    Output: Before: manifest, feature root, label root, scaler. After: cached round datasets dict.
    """
    bank_train_cache = {b: _load_split_parquet_dir(v2_feat_root, b, "train") for b in banks}
    datasets: dict[tuple[str, str], BankTransactionDataset] = {}
    for rid in rounds:
        for bank in banks:
            r_meta = manifest["rounds"][rid]["banks"][bank]
            allowed_tids = set(str(t) for t in r_meta["transaction_ids"])
            target_tids = set(
                str(t)
                for t in r_meta.get("confirmed_target_tids", r_meta.get("confirmed_ato_tids", []))
            )
            bx, by, bm = bank_train_cache[bank]
            bm_tids = bm["transaction_id"].astype(str)
            mask = bm_tids.isin(allowed_tids).to_numpy()
            y_arr = by.loc[mask, "label"].to_numpy(dtype=np.float32).copy()
            # Preserve exact manifest target confirmation gate when co-tags or delayed confirms exist
            if "fraud_type" in bm.columns and "emerging_target_rows" in r_meta:
                tgt_pat = str(manifest.get("target_pattern", "possible_account_takeover"))
                sub_bm = bm.loc[mask]
                is_tgt = (sub_bm["fraud_type"].fillna("") == tgt_pat).to_numpy()
                is_conf_t = sub_bm["transaction_id"].astype(str).isin(target_tids).to_numpy()
                y_arr[is_tgt & (~is_conf_t)] = 0.0
            x_scaled = preprocessor.transform(bx.loc[mask], dtype=np.float32)
            datasets[(rid, bank)] = BankTransactionDataset(x_scaled, y_arr)
    return datasets


def _evaluate_contract_val_and_test(
    model: FedShieldMLP,
    val_scaled: dict[str, tuple[torch.Tensor, np.ndarray, pd.DataFrame]],
    test_scaled: dict[str, tuple[torch.Tensor, np.ndarray, pd.DataFrame]],
    spec: dict[str, Any],
    max_fpr: float = 0.02,
) -> dict[str, Any]:
    """
    Calibrate `max_fpr` thresholds on `Val_May` and evaluate unchanged on `Test_Jun` (with Mule telemetry).

    Use: Quantifies `v1` vs `v2_47` improvements across both emerging transfer AND known-pattern /
         `possible_mule_network` recall and AP on strictly development `Test_Jun`.
    How it works: Selects per-bank thresholds via `select_threshold_for_max_fpr` on `Val_May`, evaluates
                  `Test_Jun` via `evaluate_scope_with_patterns`, and summarizes recipient means plus
                  `possible_mule_network` mean recall/AP across recipient banks.
    Concepts: Frozen validation calibration & per-pattern diagnostic tracking on dev splits.
    Places used: `run_v2_47_dev_benchmark()`.
    Output: Before: trained model & scaled val/test splits. After: structured `Test_Jun` summary dict.
    """
    all_banks = list(spec["all_banks"])
    recipient_banks = list(spec["recipient_banks"])
    target_pattern = str(spec["target_pattern"])
    known_patterns = tuple(spec["known_patterns"])

    by_bank_test: dict[str, dict[str, Any]] = {}
    for bank in all_banks:
        vx, vy, _ = val_scaled[bank]
        v_probs = _score_tensor_probs(model, vx)
        thr = float(select_threshold_for_max_fpr(vy, v_probs, max_fpr=max_fpr)["threshold"])
        tx, ty, tm = test_scaled[bank]
        t_probs = _score_tensor_probs(model, tx)
        by_bank_test[bank] = evaluate_scope_with_patterns(
            y_true=ty,
            y_prob=t_probs,
            meta_df=tm,
            threshold=thr,
            target_pattern=target_pattern,
            known_patterns=known_patterns,
        )

    rec_emg_r = [by_bank_test[b]["emerging"]["recall_at_op"] for b in recipient_banks]
    rec_emg_ap = [by_bank_test[b]["emerging"]["emerging_ap"] for b in recipient_banks]
    rec_known = [by_bank_test[b]["known"]["known_macro_recall"] for b in recipient_banks]
    rec_ap = [by_bank_test[b]["overall"]["average_precision"] for b in recipient_banks]
    rec_fpr = [by_bank_test[b]["overall"]["fpr"] for b in recipient_banks]
    mule_rec = [
        by_bank_test[b]["known"]["per_pattern"]["possible_mule_network"]["recall"]
        for b in recipient_banks
        if "possible_mule_network" in by_bank_test[b]["known"]["per_pattern"]
        and by_bank_test[b]["known"]["per_pattern"]["possible_mule_network"]["count"] > 0
    ]
    return {
        "by_bank_test": by_bank_test,
        "mean_recipient_emerging_recall": float(np.mean(rec_emg_r)),
        "mean_recipient_emerging_ap": float(np.mean(rec_emg_ap)),
        "mean_recipient_known_macro_recall": float(np.mean(rec_known)),
        "mean_recipient_ap": float(np.mean(rec_ap)),
        "mean_recipient_fpr": float(np.mean(rec_fpr)),
        "mean_recipient_mule_recall": float(np.mean(mule_rec)) if mule_rec else 0.0,
    }


def _aggregate_arm_metrics(entries: Sequence[dict[str, Any]]) -> dict[str, dict[str, float]]:
    """
    Aggregate mean and sample std of `v1` vs `v2_47` scalar benchmark metrics across FL seeds.

    Use: Produces compact `{metric: {mean, std}}` summaries per dev scenario & contract.
    How it works: Averages scalar keys across `entries` using `np.mean` / `np.std(ddof=1)`.
    Concepts: Multi-seed stochastic variance reporting.
    Places used: `run_v2_47_dev_benchmark()`.
    Output: Before: per-seed result dicts. After: `{metric: {"mean": float, "std": float}}`.
    """
    keys = (
        "mean_recipient_emerging_recall",
        "mean_recipient_emerging_ap",
        "mean_recipient_known_macro_recall",
        "mean_recipient_ap",
        "mean_recipient_fpr",
        "mean_recipient_mule_recall",
        "recipient_transfer_gain_vs_r4",
    )
    out: dict[str, dict[str, float]] = {}
    for k in keys:
        vals = [float(e[k]) for e in entries if k in e]
        out[k] = {
            "mean": round(float(np.mean(vals)), 6),
            "std": round(float(np.std(vals, ddof=1) if len(vals) > 1 else 0.0), 6),
        }
    return out


def run_v2_47_dev_benchmark(
    dev_pairs: dict[str, tuple[str, str]],
    scenario_ids: Sequence[str],
    v1_init_ckpt: str,
    v2_init_ckpt: str,
    fl_cfg: dict[str, Any],
    fl_seeds: Sequence[int] = (42, 43, 44),
) -> list[dict[str, Any]]:
    """
    Benchmark `v1 (33)` vs `v2_47 (47)` strictly on development populations under identical FL settings.

    Use: Supplies Person 2 with quantitative `DEV101` & `DEV102` `Test_Jun` comparison metrics
         without touching `eval_pop_seed_999_SEALED` or altering frozen `v1` contracts.
    How it works: Enforces `_assert_not_sealed_population`, verifies `v2_47` causality & federated R1
                  scaler equivalence, trains `source_boost8x_fedprox` across `fl_seeds` for both `v1 (33)`
                  and `v2_47 (47)` using exact `Val_May`-calibrated thresholds -> `Test_Jun`, and returns
                  per-scenario paired deltas.
    Concepts: Controlled single-factor ablation (`33` vs `47` causal features) in federated optimization.
    Places used: `build_v2_47_dev_bundle()`.
    Output: Before: dev `(v1_v2_dir, v2_47_dir)` pairs & configs. After: paired comparison record list.
    """
    results: list[dict[str, Any]] = []
    for pop_name, (v1_v2_dir, v2_47_dir) in sorted(dev_pairs.items()):
        _assert_not_sealed_population(pop_name, v1_v2_dir)
        _assert_not_sealed_population(pop_name, v2_47_dir)

        for sid in scenario_ids:
            print(f"    -> comparing v1(33) vs v2_47(47) on {pop_name}/{sid}...", flush=True)
            scenario_dir = os.path.join(v1_v2_dir, "scenarios", sid)
            manifest_path = _resolve_manifest_path(scenario_dir, seed=42)
            manifest = _read_json(manifest_path)
            spec = _resolve_protocol_spec(scenario_dir, manifest)
            all_banks = list(spec["all_banks"])
            source_banks = list(spec["source_banks"])
            recipient_banks = list(spec["recipient_banks"])

            contract_outputs: dict[str, Any] = {}
            for cname, root_dir, init_p, c_cols, b_cols, c_ver in (
                ("v1_33", v1_v2_dir, v1_init_ckpt, None, None, None),
                (
                    "v2_47",
                    v2_47_dir,
                    v2_init_ckpt,
                    CONTINUOUS_FEATURE_COLUMNS_V2_47,
                    BINARY_FEATURE_COLUMNS_V2_47,
                    FEATURE_CONTRACT_V2_VERSION,
                ),
            ):
                prep = _fit_r1_preprocessor_for_contract(
                    root_dir,
                    manifest,
                    banks=all_banks,
                    continuous_cols=c_cols,
                    binary_cols=b_cols,
                    contract_version=c_ver,
                )
                round_ds = _load_round_datasets_for_contract(
                    manifest,
                    v2_feat_root=root_dir,
                    v2_label_root=v1_v2_dir,
                    preprocessor=prep,
                    rounds=("R1", "R2", "R3", "R4", "R5", "R6", "R7", "R8"),
                    banks=all_banks,
                )
                val_scaled = prepare_scaled_scopes(
                    prep, {b: _load_split_parquet_dir(root_dir, b, "val") for b in all_banks}
                )
                test_scaled = prepare_scaled_scopes(
                    prep, {b: _load_split_parquet_dir(root_dir, b, "test") for b in all_banks}
                )

                per_seed: list[dict[str, Any]] = []
                for s in fl_seeds:
                    r4_box: dict[str, np.ndarray] = {}

                    def _snap_r4(
                        rid: str,
                        _meta: dict[str, Any],
                        gm: FedShieldMLP,
                        _cmeta: dict[str, dict[str, Any]],
                        _box: dict[str, np.ndarray] = r4_box,
                    ) -> None:
                        """
                        Snapshot pre-confirmation `R4` model weights inside FL rounds.

                        Use: Enables exact `R8 - R4` recipient transfer gain computation on `Test_Jun`.
                        How it works: Stores a flat float vector copy when `rid == 'R4'`.
                        Concepts: Round callback state snapshot.
                        Places used: `run_v2_47_dev_benchmark()`.
                        Output: Before: round callback args. After: vector stored in `_box['r4']`.
                        """
                        if rid == "R4":
                            _box["r4"] = gm.get_parameters_vector().copy()

                    r8_m = run_fedprox_fl_rounds(
                        manifest_dict=manifest,
                        round_datasets=round_ds,
                        init_ckpt=init_p,
                        fl_cfg=fl_cfg,
                        seed=int(s),
                        banks=all_banks,
                        round_callback=_snap_r4,
                        source_banks=source_banks,
                    )
                    r8_res = _evaluate_contract_val_and_test(r8_m, val_scaled, test_scaled, spec=spec)
                    mcfg = r8_m.get_config()
                    r4_m = FedShieldMLP(
                        input_dim=int(mcfg["input_dim"]),
                        hidden_dims=tuple(int(h) for h in mcfg["hidden_dims"]),
                        dropout=float(mcfg["dropout"]),
                    )
                    r4_m.set_parameters_vector(r4_box["r4"])
                    r4_res = _evaluate_contract_val_and_test(r4_m, val_scaled, test_scaled, spec=spec)
                    xfer = compute_cross_bank_transfer_summary(
                        before_by_bank=r4_res["by_bank_test"],
                        after_by_bank=r8_res["by_bank_test"],
                        source_bank=source_banks,
                        recipient_banks=recipient_banks,
                    )
                    per_seed.append({
                        "seed": int(s),
                        **{k: v for k, v in r8_res.items() if k != "by_bank_test"},
                        "recipient_transfer_gain_vs_r4": float(xfer["mean_recipient_transfer_gain"]),
                    })

                contract_outputs[cname] = {
                    "per_seed": per_seed,
                    "aggregate": _aggregate_arm_metrics(per_seed),
                }

            a1 = contract_outputs["v1_33"]["aggregate"]
            a2 = contract_outputs["v2_47"]["aggregate"]
            results.append({
                "population_name": pop_name,
                "scenario_id": sid,
                "target_pattern": spec["target_pattern"],
                "source_banks": source_banks,
                "v1_33": contract_outputs["v1_33"],
                "v2_47": contract_outputs["v2_47"],
                "delta_v2_47_minus_v1_33": {
                    k: round(float(a2[k]["mean"] - a1[k]["mean"]), 6)
                    for k in a1
                },
            })
    return results


def write_feature_contract_v2_47_spec(out_md_path: str) -> str:
    """
    Write the detailed Markdown specification for `feature_contract_v2_47.json`.

    Use: Documents exact column order (`0..46`), scaling partition (`34` continuous + `13` binary),
         depositor-credit ledger privacy scope, BFV architecture (`5,185` scalar params), and Python APIs.
    How it works: Generates structured reference tables strictly matching `FEATURE_COLUMNS_V2_47` and writes Markdown.
    Concepts: Self-contained separate versioned contract documentation prior to production coordination.
    Places used: `build_v2_47_dev_bundle()`.
    Output: Before: target Markdown path. After: written spec path.
    """
    lines = [
        "# FedShield Candidate Feature & Model Contract (`v2_47`, `2.0.0-candidate`)",
        "",
        "> **COORDINATION NOTICE:** This contract is **experimental and development-only** (`dev_pop_seed_101`, `dev_pop_seed_102`). Frozen `v1` (`33` features, `4,289` params), Person 3's serving contract (`models_export/fraud_model_v1/`), and sealed `eval_pop_seed_999_SEALED` remain **100% untouched** until Person 1, Person 2, and Person 3 explicitly coordinate.",
        "",
        "## 1. Overview",
        f"- **Feature Contract Version:** `{FEATURE_CONTRACT_V2_VERSION}` ([`feature_contract_v2_47.json`](feature_contract_v2_47.json), also in [`../configs/feature_contract_v2_47.json`](../configs/feature_contract_v2_47.json))",
        "- **Total Inputs:** `47` features = `34` continuous (`indices 0..33`, standardized via federated R1 `(n, sum, sum_sq)`) + `13` binary (`indices 34..46`, unscaled `0.0/1.0`).",
        "- **Model Architecture:** `FedShieldMLP(input_dim=47, hidden_dims=(64, 32), dropout=0.15)` -> **`5,185` scalar parameters, `0` buffers** (BFV exact-integer flat-vector compatible; optional wide alternative `(128, 64)` = `14,465` params, `0` buffers).",
        "- **Implementation Module:** `src/fraud_ml/features/feature_engineering_v2.py` (`engineer_features_v2_47`, `build_bank_depositor_inflow_ledger`).",
        "",
        "## 2. Privacy Boundary of `Group 2b` Depositor-Credit Ledger",
        "- For every bank `B`, `Group 1` (`9` features) uses strictly `bank_id == B` causal sender history.",
        "- `Group 2b` (`5` features) uses **strictly inflows settled to accounts whose `home_bank == B`** (`build_bank_depositor_inflow_ledger(B, tx_df, acct_bank_map)` -> `receiver_bank == B`). Bank `B` never inspects external banks' sender ledgers.",
        "",
        "## 3. Feature Layout (`47` Columns)",
        "| Indices | Group | Count | Columns | Scaling |",
        "| --- | --- | ---: | --- | --- |",
        "| `0..19` | `v1` Continuous Base | `20` | Identical to `feature_contract_v1.json` (`amount`..`receiver_amount_sum_1h`) | Standardized |",
        f"| `20..28` | `Group 1` Local Multi-Scale Behavioral | `9` | `{'`, `'.join(GROUP1_BEHAVIORAL_COLUMNS)}` | Standardized |",
        f"| `29..33` | `Group 2b` Depositor-Credit Pass-Through | `5` | `{'`, `'.join(GROUP2B_DEPOSITOR_INFLOW_COLUMNS)}` | Standardized |",
        "| `34..46` | `v1` Binary Base | `13` | `is_new_beneficiary`, 6 `tx_type_*`, 6 `mcat_*` | Identity (`0/1`) |",
        "",
        "## 4. Python Loader Snippet (Development Populations Only)",
        "```python",
        "from src.fraud_ml.features.feature_engineering_v2 import CONTINUOUS_FEATURE_COLUMNS_V2_47, BINARY_FEATURE_COLUMNS_V2_47, FEATURE_CONTRACT_V2_VERSION",
        "from src.fraud_ml.data.preprocessing import CausalPreprocessor",
        "from src.fraud_ml.models.mlp import FedShieldMLP",
        "# Load precomputed Parquets from v2_47_candidate_dev/dev_pop_seed_101/banks/{bank}/",
        "# Initial deterministic weights: v2_47_candidate_dev/initial_mlp_v2_47_seed42.pt (47 -> 64 -> 32 -> 1, 5,185 params)",
        "```",
    ]
    os.makedirs(os.path.dirname(out_md_path), exist_ok=True)
    with open(out_md_path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    return out_md_path


def write_v2_47_comparison_report_md(
    payload: dict[str, Any],
    out_md_path: str,
) -> str:
    """
    Write the quantitative `DEV101` & `DEV102` `v1 (33)` vs `v2_47 (47)` Markdown report.

    Use: Reports exact 3-seed `Test_Jun` deltas across `Overall AP`, `Known Macro Recall`, `Mule Recall`,
         and `Emerging Recall` so Person 2 can judge whether to advance `v2_47` after coordination.
    How it works: Formats causality checks, federated R1 scaler parity, sealed parity, and paired
                  benchmark tables directly from live computed dicts.
    Concepts: Evidence-backed side-by-side development benchmark reporting.
    Places used: `build_v2_47_dev_bundle()`.
    Output: Before: computed comparison payload & path. After: written Markdown path.
    """
    lines = [
        "# FedShield Separately Versioned `v2_47` (47-Feature) vs `v1` (33-Feature) Development Report",
        "",
        f"- **Evaluated Populations (Dev Only):** `{', '.join(payload['evaluated_populations'])}`",
        f"- **Sealed Population Quarantine:** `eval_pop_seed_999_SEALED` untouched (`sealed_eval_touched={payload['sealed_eval_touched']}`, `{payload['sealed_parity']['sealed_files_verified']}` files verified at `parity_passed={payload['sealed_parity']['parity_passed']}`).",
        f"- **Frozen `v1` Integrity:** `{payload['v1_integrity']['n_frozen_checked']} / {payload['v1_integrity']['n_frozen_checked']}` canonical SHA-256 checksums intact.",
        f"- **Causality & Federated R1 Scaler Parity (`v2_47`):** Future-mutation diff = `{payload['v2_47_causality_max_diff']:.1e}`, federated vs pooled R1 max scaler diff = `{payload['v2_47_scaler_max_diff']:.2e}`.",
        "",
        "## Paired `Test_Jun` Comparison (`source_boost8x_fedprox`, `seeds = [42, 43, 44]`, `Val_May`-Calibrated Thresholds)",
        "",
        "| Dev Pop | Scenario | Contract | Overall AP | Δ AP | Known Macro Recall | Δ Known | Mule Recall | Δ Mule | Emerging Recall | Δ Emerging | FPR |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in payload["comparisons"]:
        d = row["delta_v2_47_minus_v1_33"]
        for ckey, label in (("v1_33", "`v1 (33f)`"), ("v2_47", "**`v2_47 (47f)`**")):
            agg = row[ckey]["aggregate"]
            d_ap = f"{d['mean_recipient_ap']:+.4f}" if ckey == "v2_47" else "—"
            d_kn = f"{d['mean_recipient_known_macro_recall']:+.4f}" if ckey == "v2_47" else "—"
            d_mu = f"{d['mean_recipient_mule_recall']:+.4f}" if ckey == "v2_47" else "—"
            d_em = f"{d['mean_recipient_emerging_recall']:+.4f}" if ckey == "v2_47" else "—"
            lines.append(
                f"| `{row['population_name']}` | `{row['scenario_id']}` | {label} | "
                f"{agg['mean_recipient_ap']['mean']:.4f} | {d_ap} | "
                f"{agg['mean_recipient_known_macro_recall']['mean']:.4f} | {d_kn} | "
                f"{agg['mean_recipient_mule_recall']['mean']:.4f} | {d_mu} | "
                f"{agg['mean_recipient_emerging_recall']['mean']:.4f} | {d_em} | "
                f"{agg['mean_recipient_fpr']['mean']:.4f} |"
            )

    os.makedirs(os.path.dirname(out_md_path), exist_ok=True)
    with open(out_md_path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    return out_md_path


def build_v2_47_dev_bundle(
    deliverables_dir: str = DEFAULT_DELIVERABLES_DIR,
    bench_json: str = DEFAULT_V2_47_BENCH_JSON,
    report_md: str = DEFAULT_V2_47_REPORT_MD,
    fl_seeds: Sequence[int] = (42, 43, 44),
) -> dict[str, Any]:
    """
    Build all `v2_47` development artifacts, run paired `v1` vs `v2_47` benchmarks, and seal-verify.

    Use: One-command generator producing `deliverables/v2_47_candidate_dev/` strictly from `DEV101`/`DEV102`
         while certifying zero impact on `v1` and `eval_pop_seed_999_SEALED`.
    How it works:
        1. Verifies frozen `v1` checksums and `eval_pop_seed_999_SEALED` 151-file parity upfront.
        2. Generates `47`-feature Parquets cleanly for `dev_pop_seed_101` & `dev_pop_seed_102`.
        3. Runs `v2_47` future-mutation causality check & federated R1 scaler equivalence check.
        4. Exports `initial_mlp_v2_47_seed42.pt` (`47->64->32->1`, `5,185` params, `0` buffers) + contracts.
        5. Benchmarks paired `v1` vs `v2_47` FL runs across all 6 dev cases (`DEV101`/`DEV102` x 3 scenarios).
        6. Writes spec & benchmark reports and re-verifies `eval_pop_seed_999_SEALED` & `v1` parity.
    Concepts: Segregated experimental feature-versioning & verified zero-leakage development workflow.
    Places used: CLI `python -m src.fraud_ml.experiments.build_v2_47_dev_bundle`.
    Output: Before: deliverables & output paths. After: complete comparison & verification summary.
    """
    t0 = time.time()
    print("[1/5] Verifying frozen v1 contracts & sealed population 999 intact...", flush=True)
    verify_v1_contracts_untouched(_ROOT)
    eval_root = os.path.join(deliverables_dir, "sealed_final_evaluation", "eval_pop_seed_999_SEALED")
    lock_path = os.path.join(eval_root, "sealed_evaluation_lock.json")
    verify_sealed_lock_parity(eval_root, lock_path)

    out_root = os.path.join(deliverables_dir, "v2_47_candidate_dev")
    os.makedirs(out_root, exist_ok=True)
    shutil.copy2(DEFAULT_FEATURE_CONTRACT_V2, os.path.join(out_root, "feature_contract_v2_47.json"))
    shutil.copy2(DEFAULT_MODEL_CONTRACT_V2, os.path.join(out_root, "model_contract_v2_47.json"))

    init_v2_ckpt = os.path.join(out_root, "initial_mlp_v2_47_seed42.pt")
    torch.manual_seed(42)
    m_init = FedShieldMLP(input_dim=len(FEATURE_COLUMNS_V2_47), hidden_dims=(64, 32), dropout=0.15)
    assert m_init.count_parameters() == 5185 and len(list(m_init.buffers())) == 0
    m_init.save_checkpoint(
        init_v2_ckpt,
        extra_meta={"feature_contract_version": FEATURE_CONTRACT_V2_VERSION, "he_scheme": "BFV"},
    )

    dev_pairs: dict[str, tuple[str, str]] = {}
    for pop_name in ("dev_pop_seed_101", "dev_pop_seed_102"):
        print(f"[2/5] Building v2_47 Parquets for {pop_name} (development only)...", flush=True)
        pop_dir = os.path.join(deliverables_dir, "development_populations", pop_name)
        v1_dir = os.path.join(pop_dir, "v1")
        v1_v2_dir = os.path.join(pop_dir, "v2")
        v2_47_dir = os.path.join(out_root, pop_name)
        build_v2_47_splits_for_population(
            v1_dir=v1_dir,
            out_v2_47_dir=v2_47_dir,
            population_name=pop_name,
            population_role="development",
        )
        dev_pairs[pop_name] = (v1_v2_dir, v2_47_dir)

    print("[3/5] Verifying v2_47 causality and federated R1 scaler equivalence...", flush=True)
    sample_tx = pd.read_csv(
        os.path.join(deliverables_dir, "development_populations", "dev_pop_seed_101", "v1", "transactions.csv")
    ).iloc[:400].copy()
    feats_orig = engineer_features_v2_47(sample_tx)
    mut_tx = sample_tx.copy()
    mut_tx.loc[250:, "amount"] = 999999.0
    feats_mut = engineer_features_v2_47(mut_tx)
    causality_diff = float(np.max(np.abs(feats_orig.iloc[:250].to_numpy() - feats_mut.iloc[:250].to_numpy())))
    assert causality_diff == 0.0, f"Future causality drift detected: {causality_diff}"

    # Verify federated R1 scaler equals pooled train R1 scaler on dev_pop_seed_101
    sample_v1_v2, sample_v2_47 = dev_pairs["dev_pop_seed_101"]
    m_s = _read_json(os.path.join(sample_v1_v2, "scenarios", SCENARIO_SPECS[0][0], "round_manifests_seed_42.json"))
    banks = list(m_s["rounds"]["R1"]["banks"].keys())
    fed_p = _fit_r1_preprocessor_for_contract(
        sample_v2_47,
        m_s,
        banks=banks,
        continuous_cols=CONTINUOUS_FEATURE_COLUMNS_V2_47,
        binary_cols=BINARY_FEATURE_COLUMNS_V2_47,
        contract_version=FEATURE_CONTRACT_V2_VERSION,
    )
    r1_frames = []
    for b in banks:
        tids = set(str(t) for t in m_s["rounds"]["R1"]["banks"][b]["transaction_ids"])
        bx, _, bm = _load_split_parquet_dir(sample_v2_47, b, "train")
        r1_frames.append(bx.loc[bm["transaction_id"].astype(str).isin(tids)])
    pool_p = CausalPreprocessor(
        continuous_columns=CONTINUOUS_FEATURE_COLUMNS_V2_47,
        binary_columns=BINARY_FEATURE_COLUMNS_V2_47,
        feature_contract_version=FEATURE_CONTRACT_V2_VERSION,
    ).fit(pd.concat(r1_frames, ignore_index=True))
    scaler_diff = float(max(np.max(np.abs(fed_p.mean_ - pool_p.mean_)), np.max(np.abs(fed_p.scale_ - pool_p.scale_))))
    assert scaler_diff < 1e-9, f"Federated v2_47 scaler drift: {scaler_diff}"

    print("[4/5] Benchmarking paired v1(33) vs v2_47(47) on DEV101 & DEV102...", flush=True)
    fl_cfg = _read_json(DEFAULT_STAGE5_CFG)["fedavg_tuned"]
    comparisons = run_v2_47_dev_benchmark(
        dev_pairs=dev_pairs,
        scenario_ids=[sid for sid, _ in SCENARIO_SPECS],
        v1_init_ckpt=DEFAULT_INIT_CKPT,
        v2_init_ckpt=init_v2_ckpt,
        fl_cfg=fl_cfg,
        fl_seeds=fl_seeds,
    )

    print("[5/5] Writing v2_47 specs, reports, and verifying sealed parity...", flush=True)
    sealed_parity = verify_sealed_lock_parity(eval_root, lock_path)
    v1_integrity = verify_v1_contracts_untouched(_ROOT)
    spec_md = write_feature_contract_v2_47_spec(os.path.join(out_root, "FEATURE_CONTRACT_v2_47_SPEC.md"))

    payload = {
        "bundle_version": "1.0.0",
        "feature_contract_version": FEATURE_CONTRACT_V2_VERSION,
        "sealed_eval_touched": False,
        "evaluated_populations": sorted(dev_pairs.keys()),
        "fl_seeds": [int(s) for s in fl_seeds],
        "v1_integrity": v1_integrity,
        "sealed_parity": sealed_parity,
        "v2_47_causality_max_diff": causality_diff,
        "v2_47_scaler_max_diff": scaler_diff,
        "initial_ckpt_sha256": sha256_file(init_v2_ckpt),
        "spec_md": spec_md,
        "comparisons": comparisons,
        "elapsed_seconds": round(time.time() - t0, 2),
    }
    _write_json(bench_json, payload)
    write_v2_47_comparison_report_md(payload, report_md)
    shutil.copy2(report_md, os.path.join(out_root, "DEV_V1_VS_V2_47_BENCHMARK.md"))
    return payload


def main(argv: Optional[Sequence[str]] = None) -> None:
    """
    CLI entrypoint building the development-only `v2_47` package and paired benchmark reports.

    Use: Runs `.\\.venv\\Scripts\\python.exe -m src.fraud_ml.experiments.build_v2_47_dev_bundle`.
    How it works: Parses `--deliverables-dir`, `--bench-json`, `--report-md`, and `--seeds`, calls
                  `build_v2_47_dev_bundle()`, and prints a compact JSON summary.
    Concepts: Reproducible standalone candidate bundle packaging.
    Places used: CLI execution.
    Output: Before: optional CLI args. After: `v2_47_candidate_dev/` artifacts & comparison JSON.
    """
    parser = argparse.ArgumentParser(description="Build and benchmark separately versioned v2_47 dev bundle.")
    parser.add_argument("--deliverables-dir", default=DEFAULT_DELIVERABLES_DIR)
    parser.add_argument("--bench-json", default=DEFAULT_V2_47_BENCH_JSON)
    parser.add_argument("--report-md", default=DEFAULT_V2_47_REPORT_MD)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    args = parser.parse_args(argv)

    res = build_v2_47_dev_bundle(
        deliverables_dir=args.deliverables_dir,
        bench_json=args.bench_json,
        report_md=args.report_md,
        fl_seeds=tuple(args.seeds),
    )
    print(json.dumps({
        "elapsed_seconds": res["elapsed_seconds"],
        "sealed_eval_touched": res["sealed_eval_touched"],
        "sealed_parity": res["sealed_parity"],
        "v1_all_intact": res["v1_integrity"]["all_intact"],
        "n_comparisons": len(res["comparisons"]),
    }, indent=2))


if __name__ == "__main__":
    main()
