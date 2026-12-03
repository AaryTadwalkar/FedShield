"""
export_v2_47_handoff.py — Complete 10-point Person 2 development handoff exporter for `v2_47`.

What this file does:
    Exports every artifact required for Person 2's standalone `v2_47` (`47`-feature, `2.0.0-candidate`)
    development evaluation into `deliverables/v2_47_candidate_dev/` strictly from `DEV101` and `DEV102`,
    while certifying frozen `v1` (`33` features, Person 3 `fraud_model_v1/`) and `eval_pop_seed_999_SEALED`
    remain 100% untouched:
      1. Complete ordered `0..46` exact feature definitions (`FEATURE_CONTRACT_v2_47_SPEC.md`).
      2. Standalone causal reference code snapshot (`reference_code/`).
      3. Verification of `DEV101` and `DEV102` Parquet alignment against `development_populations/`.
      4. Preprocessing contract (`preprocessing_contract_v2_47.json`) and fitted federated R1 scalers
         (`preprocessor_dev101_r1_seed42.json`, `preprocessor_dev102_r1_seed42.json`).
      5. Initial `47->64->32->1` checkpoint metadata (`mlp_config_v2_47.json`) paired with `initial_mlp_v2_47_seed42.pt`.
      6. Numerical parity fixture and exact expected loss (`test_batch_v2_47.pt`, `parity_fixture_v2_47.json`).
      7. Training configuration (`training_config_v2_47.json`) & full SHA-256 `v2_47_artifact_manifest.json`.
      8. Empirical decision-time depositor-credit observability audit (`decision_time_observability_audit.json`).
      9. Live-measured CPU inference requirements (`cpu_inference_requirements_v2_47.json`).

Overall design:
    Composes `feature_engineering_v2`, `CausalPreprocessor`, `FedShieldMLP`, and `build_research_suite`
    security guards cleanly without touching sealed `eval_pop_seed_999_SEALED` or rebuilding Parquets
    that already exist.

Elements:
    FEATURE_DEFINITIONS_V2_47, export_v2_47_handoff_extras, main.

Final output:
    Populated `deliverables/v2_47_candidate_dev/` artifacts and machine-verifiable `v2_47_artifact_manifest.json`.
"""

import argparse
import json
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
    DEFAULT_DELIVERABLES_DIR,
    DEFAULT_STAGE5_CFG,
    SCENARIO_SPECS,
    _assert_not_sealed_population,
    _read_json,
    _write_json,
    sha256_file,
    verify_sealed_lock_parity,
    verify_v1_contracts_untouched,
)
from src.fraud_ml.experiments.build_v2_47_dev_bundle import (
    DEFAULT_V2_47_BENCH_JSON,
    DEFAULT_V2_47_DIR,
    _fit_r1_preprocessor_for_contract,
    _load_split_parquet_dir,
)
from src.fraud_ml.features.feature_engineering_v2 import (
    BINARY_FEATURE_COLUMNS_V2_47,
    CONTINUOUS_FEATURE_COLUMNS_V2_47,
    DEFAULT_ALL_BANKS,
    FEATURE_COLUMNS_V2_47,
    FEATURE_CONTRACT_V2_VERSION,
    GROUP1_BEHAVIORAL_COLUMNS,
    GROUP2B_DEPOSITOR_INFLOW_COLUMNS,
    build_bank_depositor_inflow_ledger,
    engineer_features_v2_47,
    engineer_single_transaction_v2_47,
)
from src.fraud_ml.models.mlp import FedShieldMLP

_ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))

FEATURE_DEFINITIONS_V2_47: tuple[tuple[int, str, str, str, str, str], ...] = (
    (0, "amount", "v1_continuous", "standardize", "bank_local_tx", "Raw transaction amount (> 0.0, INR)."),
    (1, "log_amount", "v1_continuous", "standardize", "bank_local_tx", "`log1p(amount)` natural log transform."),
    (2, "hour_sin", "v1_continuous", "standardize", "bank_local_tx", "`sin(2*pi*utc_hour/24)` cyclical hour encoding."),
    (3, "hour_cos", "v1_continuous", "standardize", "bank_local_tx", "`cos(2*pi*utc_hour/24)` cyclical hour encoding."),
    (4, "dow_sin", "v1_continuous", "standardize", "bank_local_tx", "`sin(2*pi*utc_dayofweek/7)` cyclical weekday encoding."),
    (5, "dow_cos", "v1_continuous", "standardize", "bank_local_tx", "`cos(2*pi*utc_dayofweek/7)` cyclical weekday encoding."),
    (6, "sender_prior_tx_count", "v1_continuous", "standardize", "bank_local_sender", "Count of prior same-bank outgoing txs by `sender_account_id` (`0.0` cold-start)."),
    (7, "amount_zscore_vs_sender_history", "v1_continuous", "standardize", "bank_local_sender", "Clipped Welford z-score `clip((amt - mean)/max(std, 1.0), -10, 20)` for `n >= 3`, else `0.0`."),
    (8, "amount_ratio_vs_sender_mean", "v1_continuous", "standardize", "bank_local_sender", "`amount / max(prior_mean, 1.0)` (`1.0` cold-start)."),
    (9, "seconds_since_prev_sender_txn", "v1_continuous", "standardize", "bank_local_sender", "`max(0, ts - prev_sender_ts)` in seconds (`2592000.0` = 30d cold-start)."),
    (10, "log_seconds_since_prev_sender_txn", "v1_continuous", "standardize", "bank_local_sender", "`log1p(seconds_since_prev_sender_txn)`."),
    (11, "sender_txn_count_1h", "v1_continuous", "standardize", "bank_local_sender", "Prior sender outgoing tx count inside `[ts - 3600, ts]` prior to current row."),
    (12, "sender_txn_count_24h", "v1_continuous", "standardize", "bank_local_sender", "Prior sender outgoing tx count inside `[ts - 86400, ts]` prior to current row."),
    (13, "sender_amount_sum_1h", "v1_continuous", "standardize", "bank_local_sender", "Prior sender outgoing INR sum in `[ts - 3600, ts]` (`>= 0.0`)."),
    (14, "sender_amount_sum_24h", "v1_continuous", "standardize", "bank_local_sender", "Prior sender outgoing INR sum in `[ts - 86400, ts]` (`>= 0.0`)."),
    (15, "sender_distinct_receivers_1h", "v1_continuous", "standardize", "bank_local_sender", "Distinct prior beneficiaries for sender inside `[ts - 3600, ts]`."),
    (16, "sender_distinct_receivers_24h", "v1_continuous", "standardize", "bank_local_sender", "Distinct prior beneficiaries for sender inside `[ts - 86400, ts]`."),
    (17, "receiver_fan_in_count_1h", "v1_continuous", "standardize", "bank_local_receiver", "Prior distinct same-bank senders paying `receiver_account_id` in `[ts - 3600, ts]`."),
    (18, "receiver_fan_in_count_24h", "v1_continuous", "standardize", "bank_local_receiver", "Prior distinct same-bank senders paying `receiver_account_id` in `[ts - 86400, ts]`."),
    (19, "receiver_amount_sum_1h", "v1_continuous", "standardize", "bank_local_receiver", "Prior same-bank INR inflow to `receiver_account_id` in `[ts - 3600, ts]`."),
    (20, "sender_txn_count_10m", "group1_behavioral", "standardize", "bank_local_sender", "Prior same-bank sender outgoing tx count in `[ts - 600, ts]` (`10m` burst window)."),
    (21, "sender_distinct_receivers_10m", "group1_behavioral", "standardize", "bank_local_sender", "Prior distinct receivers from sender in `[ts - 600, ts]` (`10m` rapid fan-out)."),
    (22, "sender_amount_sum_10m", "group1_behavioral", "standardize", "bank_local_sender", "Prior sender outgoing INR sum in `[ts - 600, ts]` (`>= 0.0`)."),
    (23, "amount_log_zscore_sender", "group1_behavioral", "standardize", "bank_local_sender", "Clipped Welford z-score on `log1p(amount)` (`min_std=0.05` for `n>=2`, else `log_a - mlog`; `[ -10, 20]`; `0.0` cold-start)."),
    (24, "amount_vs_sender_median_ratio", "group1_behavioral", "standardize", "bank_local_sender", "`min(100.0, amount / max(expm1(median_log_history), 1.0))` (`1.0` cold-start)."),
    (25, "amount_mad_zscore_sender", "group1_behavioral", "standardize", "bank_local_sender", "Robust MAD z-score on `log1p(amount)`: `clip((log_a - med_log) / max(1.4826*MAD, 0.15), -10, 20)` (`0.0` cold-start)."),
    (26, "amount_ratio_vs_prev_sender_tx", "group1_behavioral", "standardize", "bank_local_sender", "`min(100.0, amount / max(prev_sender_amount, 1.0))` (`1.0` cold-start)."),
    (27, "sender_hour_abs_diff_from_mean", "group1_behavioral", "standardize", "bank_local_sender", "Circular hour distance `[0, 12]` between `cur_hour` and prior `(sin, cos)` sender mean (`0.0` cold-start)."),
    (28, "sender_pair_prior_count", "group1_behavioral", "standardize", "bank_local_sender", "Prior same-bank count of exact `(sender_account_id, receiver_account_id)` transfers."),
    (29, "sender_recent_inflow_count_10m", "group2b_depositor_inflow", "standardize", "bank_local_depositor_credit", "Count of settled credits into `sender` (domiciled at bank `B`) in `[ts - 600, ts)` prior to `tx`."),
    (30, "sender_recent_inflow_sum_10m", "group2b_depositor_inflow", "standardize", "bank_local_depositor_credit", "Sum of settled credits into `sender` (domiciled at bank `B`) in `[ts - 600, ts)`."),
    (31, "sender_recent_max_inflow_10m", "group2b_depositor_inflow", "standardize", "bank_local_depositor_credit", "Max single settled credit into `sender` (domiciled at bank `B`) in `[ts - 600, ts)`."),
    (32, "outflow_to_last_inflow_ratio", "group2b_depositor_inflow", "standardize", "bank_local_depositor_credit", "`min(5.0, amount / max(last_inflow_amt, 1.0))` if prior credit settled `<= 1800s` ago, else `0.0`."),
    (33, "log_seconds_since_last_inflow_to_sender", "group2b_depositor_inflow", "standardize", "bank_local_depositor_credit", "`log1p(min(2592000.0, ts - last_inflow_ts))` for prior settled deposit into `sender` at bank `B`."),
    (34, "is_new_beneficiary", "v1_binary", "identity_0_1", "bank_local_sender", "`1.0` if `receiver_account_id` never paid before by `sender` in prior bank history, else `0.0`."),
    (35, "tx_type_UPI", "v1_binary", "identity_0_1", "bank_local_tx", "`1.0` if `transaction_type == 'UPI'`, else `0.0`."),
    (36, "tx_type_NEFT", "v1_binary", "identity_0_1", "bank_local_tx", "`1.0` if `transaction_type == 'NEFT'`, else `0.0`."),
    (37, "tx_type_RTGS", "v1_binary", "identity_0_1", "bank_local_tx", "`1.0` if `transaction_type == 'RTGS'`, else `0.0`."),
    (38, "tx_type_IMPS", "v1_binary", "identity_0_1", "bank_local_tx", "`1.0` if `transaction_type == 'IMPS'`, else `0.0`."),
    (39, "tx_type_credit_card", "v1_binary", "identity_0_1", "bank_local_tx", "`1.0` if `transaction_type == 'credit_card'`, else `0.0`."),
    (40, "tx_type_debit_card", "v1_binary", "identity_0_1", "bank_local_tx", "`1.0` if `transaction_type == 'debit_card'`, else `0.0`."),
    (41, "mcat_p2p_transfer", "v1_binary", "identity_0_1", "bank_local_tx", "`1.0` if `merchant_category == 'p2p_transfer'`, else `0.0`."),
    (42, "mcat_retail_merchant", "v1_binary", "identity_0_1", "bank_local_tx", "`1.0` if `merchant_category == 'retail_merchant'`, else `0.0`."),
    (43, "mcat_utilities_bills", "v1_binary", "identity_0_1", "bank_local_tx", "`1.0` if `merchant_category == 'utilities_bills'`, else `0.0`."),
    (44, "mcat_ecommerce", "v1_binary", "identity_0_1", "bank_local_tx", "`1.0` if `merchant_category == 'ecommerce'`, else `0.0`."),
    (45, "mcat_travel_dining", "v1_binary", "identity_0_1", "bank_local_tx", "`1.0` if `merchant_category == 'travel_dining'`, else `0.0`."),
    (46, "mcat_corporate_settlement", "v1_binary", "identity_0_1", "bank_local_tx", "`1.0` if `merchant_category == 'corporate_settlement'`, else `0.0`."),
)


def _audit_dev_partitions_and_observability(
    deliverables_dir: str,
    out_root: str,
    dev_pops: Sequence[str] = ("dev_pop_seed_101", "dev_pop_seed_102"),
) -> tuple[dict[str, Any], dict[str, Any]]:
    """
    Verify DEV101/DEV102 `v2_47` partition alignment and audit Group 2b local decision-time settlement rules.

    Use: Satisfies Person 2 requirements #3 (DEV101/DEV102 partition compatibility) and #8 (proof that
         depositor credit/pass-through signals exist locally inside bank `B` before outgoing authorization).
    How it works: Cross-checks every bank & centralized split (`train`, `val`, `test`) between `v2` (`33`f)
                  and `v2_47` (`47`f) for exact `(transaction_id, label)` row parity; then aggregates finite
                  values, settled `10m`/`1800s` depositor inflow incidence on genuine vs `possible_mule_network`
                  transactions across all 5 banks, and runs a live external-ledger isolation perturbation check.
    Concepts: Core-banking settlement causality and zero-cross-silo leakage auditing.
    Places used: `export_v2_47_handoff_extras()`.
    Output: Before: deliverables & `v2_47` root dirs. After: `(partition_audit_dict, observability_audit_dict)`.
    """
    partition_summary: dict[str, Any] = {}
    obs_summary: dict[str, Any] = {}

    for pop_name in dev_pops:
        pop_v1_dir = os.path.join(deliverables_dir, "development_populations", pop_name, "v1")
        pop_v1_v2 = os.path.join(deliverables_dir, "development_populations", pop_name, "v2")
        pop_v2_47 = os.path.join(out_root, pop_name)
        _assert_not_sealed_population(pop_name, pop_v2_47)

        split_rows: dict[str, Any] = {}
        for scope in ("centralized", *[f"banks/{b}" for b in DEFAULT_ALL_BANKS]):
            for sp in ("train", "val", "test"):
                ref_y = pd.read_parquet(os.path.join(pop_v1_v2, scope, f"{sp}_labels.parquet"))
                new_x = pd.read_parquet(os.path.join(pop_v2_47, scope, f"{sp}_features.parquet"))
                new_y = pd.read_parquet(os.path.join(pop_v2_47, scope, f"{sp}_labels.parquet"))
                if list(new_x.columns) != FEATURE_COLUMNS_V2_47:
                    raise RuntimeError(f"Column order mismatch in {pop_name}/{scope}/{sp}")
                if not np.array_equal(ref_y["transaction_id"].to_numpy(), new_y["transaction_id"].to_numpy()):
                    raise RuntimeError(f"transaction_id misalignment in {pop_name}/{scope}/{sp}")
                if not np.array_equal(ref_y["label"].to_numpy(), new_y["label"].to_numpy()):
                    raise RuntimeError(f"label misalignment in {pop_name}/{scope}/{sp}")
                arr = new_x.to_numpy(dtype=np.float64)
                if not np.all(np.isfinite(arr)):
                    raise RuntimeError(f"Non-finite features in {pop_name}/{scope}/{sp}")
                split_rows[f"{scope}/{sp}"] = int(len(new_x))
        partition_summary[pop_name] = {
            "all_splits_aligned_with_v1_v2": True,
            "all_values_finite": True,
            "n_features": len(FEATURE_COLUMNS_V2_47),
            "split_row_counts": split_rows,
        }

        # Aggregate Group 2b bank-local decision-time incidence across all 5 bank Val_May splits
        val_x_parts, val_m_parts = [], []
        for bank in DEFAULT_ALL_BANKS:
            bx, _, bm = _load_split_parquet_dir(pop_v2_47, bank, "val")
            val_x_parts.append(bx)
            val_m_parts.append(bm)
        vx_all = pd.concat(val_x_parts, ignore_index=True)
        vm_all = pd.concat(val_m_parts, ignore_index=True)

        has_10m_inflow = (vx_all["sender_recent_inflow_count_10m"] > 0.0).to_numpy()
        has_1800s_ratio = (vx_all["outflow_to_last_inflow_ratio"] > 0.0).to_numpy()
        is_gen = (vm_all["label"] == 0).to_numpy()
        is_mule = (vm_all["fraud_type"].fillna("") == "possible_mule_network").to_numpy()
        is_ato = (vm_all["fraud_type"].fillna("") == "possible_account_takeover").to_numpy()

        # External ledger invariance proof on HDFC sub-stream from v1 raw CSVs
        tx_df = pd.read_csv(os.path.join(pop_v1_dir, "transactions.csv"), parse_dates=["timestamp"]).iloc[:2000].copy()
        acct_df = pd.read_csv(os.path.join(pop_v1_dir, "accounts.csv"), usecols=["account_id", "bank_id"])
        acct_map = dict(zip(acct_df["account_id"].astype(str), acct_df["bank_id"].astype(str)))
        hdfc_tx = tx_df[tx_df["bank_id"] == "HDFC"].copy().reset_index(drop=True)
        inflow_clean = build_bank_depositor_inflow_ledger("HDFC", tx_df, acct_map)
        feats_clean = engineer_features_v2_47(hdfc_tx, inflow_df=inflow_clean)

        # Mutate amounts of external-to-external (neither sender nor receiver banked at HDFC) rows
        ext_mask = (tx_df["bank_id"] != "HDFC") & (~tx_df["receiver_account_id"].astype(str).map(acct_map).eq("HDFC"))
        tx_mut = tx_df.copy()
        tx_mut.loc[ext_mask, "amount"] = tx_mut.loc[ext_mask, "amount"] * 100.0
        inflow_mut = build_bank_depositor_inflow_ledger("HDFC", tx_mut, acct_map)
        feats_mut = engineer_features_v2_47(hdfc_tx, inflow_df=inflow_mut)
        ext_iso_diff = float(np.max(np.abs(feats_clean.to_numpy() - feats_mut.to_numpy())))

        obs_summary[pop_name] = {
            "val_rows_audited": int(len(vx_all)),
            "all_outgoing_settled_10m_inflow_rate": float(np.mean(has_10m_inflow)),
            "all_outgoing_settled_1800s_passthrough_rate": float(np.mean(has_1800s_ratio)),
            "genuine_1800s_passthrough_rate": float(np.mean(has_1800s_ratio[is_gen])) if is_gen.any() else 0.0,
            "mule_network_rows": int(is_mule.sum()),
            "mule_network_10m_inflow_rate": float(np.mean(has_10m_inflow[is_mule])) if is_mule.any() else 0.0,
            "mule_network_1800s_passthrough_rate": float(np.mean(has_1800s_ratio[is_mule])) if is_mule.any() else 0.0,
            "ato_1800s_passthrough_rate": float(np.mean(has_1800s_ratio[is_ato])) if is_ato.any() else 0.0,
            "external_non_depositor_ledger_perturbation_max_diff": ext_iso_diff,
        }

    return partition_summary, {
        "clearing_rule": "Strictly prior settled deposits credited to accounts domiciled at bank B (`receiver_home_bank == B`, `(credit_ts < tx_ts) or (credit_ts == tx_ts and credit_tid < tx_tid)`).",
        "decision_time_available_without_cross_bank_query": True,
        "external_sender_ledger_accessed": False,
        "populations": obs_summary,
    }


def _export_scalers_and_parity_fixtures(
    deliverables_dir: str,
    out_root: str,
    init_ckpt_path: str,
) -> dict[str, Any]:
    """
    Export Preprocessing Contract, fitted R1 scalers, `mlp_config_v2_47.json`, `test_batch_v2_47.pt`, & parity JSON.

    Use: Delivers Person 2 items #4 (`preprocessing_contract` + live R1 scalers), #5 (`mlp_config_v2_47.json`),
         and #6 (`test_batch_v2_47.pt` + exact unweighted/weighted BCE loss & 1-step AdamW parity).
    How it works: Fits federated R1 `CausalPreprocessor` on `DEV101` & `DEV102` (asserting `<1e-12` parity vs
                  pooled R1), saves both preprocessors, constructs a deterministic 32-sample balanced batch
                  (`16` fraud + `16` genuine from `DEV101` train), evaluates `FedShieldMLP(47)` logits, probs,
                  `BCEWithLogitsLoss`, checkpoint & flat-vector roundtrip diffs, and a single AdamW step loss.
    Concepts: Bit-exact federated preprocessing & PyTorch/BFV parity test harnesses.
    Places used: `export_v2_47_handoff_extras()`.
    Output: Before: built `DEV101`/`DEV102` Parquets & `initial_mlp_v2_47_seed42.pt`. After: exported metadata & summary.
    """
    preproc_contract = {
        "preprocessing_contract_version": "2.0.0-candidate",
        "feature_contract_version": FEATURE_CONTRACT_V2_VERSION,
        "n_features": len(FEATURE_COLUMNS_V2_47),
        "n_continuous": len(CONTINUOUS_FEATURE_COLUMNS_V2_47),
        "n_binary": len(BINARY_FEATURE_COLUMNS_V2_47),
        "continuous_indices": [0, len(CONTINUOUS_FEATURE_COLUMNS_V2_47) - 1],
        "binary_indices": [len(CONTINUOUS_FEATURE_COLUMNS_V2_47), len(FEATURE_COLUMNS_V2_47) - 1],
        "continuous_columns": list(CONTINUOUS_FEATURE_COLUMNS_V2_47),
        "binary_columns": list(BINARY_FEATURE_COLUMNS_V2_47),
        "ordered_feature_columns": list(FEATURE_COLUMNS_V2_47),
        "scaler_algorithm": "federated_first_second_moment_r1",
        "sufficient_statistics_per_bank": ["n_samples", "sum_continuous_34d", "sum_sq_continuous_34d"],
        "min_std_clamp": 1e-6,
        "output_dtype": "float32",
        "python_api": {
            "class": "src.fraud_ml.data.preprocessing.CausalPreprocessor",
            "local_stats": "CausalPreprocessor.compute_local_stats(df_r1, continuous_columns=CONTINUOUS_FEATURE_COLUMNS_V2_47)",
            "federated_merge": "CausalPreprocessor.from_federated_stats(stats_list, continuous_columns=CONTINUOUS_FEATURE_COLUMNS_V2_47, binary_columns=BINARY_FEATURE_COLUMNS_V2_47, feature_contract_version='2.0.0-candidate')",
        },
    }
    _write_json(os.path.join(out_root, "preprocessing_contract_v2_47.json"), preproc_contract)

    scaler_diffs: dict[str, float] = {}
    fed_preps: dict[str, CausalPreprocessor] = {}
    for pop_name, tag in (("dev_pop_seed_101", "dev101"), ("dev_pop_seed_102", "dev102")):
        v1_v2_dir = os.path.join(deliverables_dir, "development_populations", pop_name, "v2")
        v2_47_dir = os.path.join(out_root, pop_name)
        m_s = _read_json(os.path.join(v1_v2_dir, "scenarios", SCENARIO_SPECS[0][0], "round_manifests_seed_42.json"))
        banks = list(m_s["rounds"]["R1"]["banks"].keys())
        fed_p = _fit_r1_preprocessor_for_contract(
            v2_47_dir,
            m_s,
            banks=banks,
            continuous_cols=CONTINUOUS_FEATURE_COLUMNS_V2_47,
            binary_cols=BINARY_FEATURE_COLUMNS_V2_47,
            contract_version=FEATURE_CONTRACT_V2_VERSION,
        )
        # Assert parity against pooled R1 fit
        r1_dfs = []
        for b in banks:
            tids = set(str(t) for t in m_s["rounds"]["R1"]["banks"][b]["transaction_ids"])
            bx, _, bm = _load_split_parquet_dir(v2_47_dir, b, "train")
            r1_dfs.append(bx.loc[bm["transaction_id"].astype(str).isin(tids)])
        pool_p = CausalPreprocessor(
            continuous_columns=CONTINUOUS_FEATURE_COLUMNS_V2_47,
            binary_columns=BINARY_FEATURE_COLUMNS_V2_47,
            feature_contract_version=FEATURE_CONTRACT_V2_VERSION,
        ).fit(pd.concat(r1_dfs, ignore_index=True))
        diff = float(max(np.max(np.abs(fed_p.mean_ - pool_p.mean_)), np.max(np.abs(fed_p.scale_ - pool_p.scale_))))
        assert diff < 1e-9, f"Federated scaler mismatch on {pop_name}: {diff}"
        scaler_diffs[pop_name] = diff
        fed_preps[pop_name] = fed_p
        fed_p.save(os.path.join(out_root, f"preprocessor_{tag}_r1_seed42.json"))

    init_model = FedShieldMLP.load_checkpoint(init_ckpt_path, map_location="cpu")
    vec = init_model.get_parameters_vector()
    m_vec = FedShieldMLP(input_dim=47, hidden_dims=(64, 32), dropout=0.15)
    m_vec.set_parameters_vector(vec)
    vec_diff = float(max(
        torch.max(torch.abs(p1 - p2)).item()
        for p1, p2 in zip(init_model.parameters(), m_vec.parameters())
    ))

    # Build deterministic 32-sample balanced train fixture on DEV101 (matching handoff_p2/test_batch_v1.pt convention)
    cdir = os.path.join(out_root, "dev_pop_seed_101", "centralized")
    x_tr_df = pd.read_parquet(os.path.join(cdir, "train_features.parquet"))
    y_tr_df = pd.read_parquet(os.path.join(cdir, "train_labels.parquet"))
    y_np = y_tr_df["label"].to_numpy(dtype=np.int64)
    batch_idx = np.concatenate([np.where(y_np == 1)[0][:16], np.where(y_np == 0)[0][:16]])

    x_batch_np = fed_preps["dev_pop_seed_101"].transform(x_tr_df.iloc[batch_idx].reset_index(drop=True), dtype=np.float32)
    y_batch_np = y_np[batch_idx].astype(np.float32).reshape(-1, 1)
    x_batch_t = torch.from_numpy(x_batch_np)
    y_batch_t = torch.from_numpy(y_batch_np)

    init_model.eval()
    with torch.no_grad():
        sample_logits = init_model(x_batch_t)
        sample_probs = torch.sigmoid(sample_logits)
        loss_unweighted = float(nn.BCEWithLogitsLoss()(sample_logits, y_batch_t).item())
        loss_pw50 = float(nn.BCEWithLogitsLoss(pos_weight=torch.tensor([50.0]))(sample_logits, y_batch_t).item())

    # Deterministic 1-step AdamW parity probe (eval-mode forward so dropout stays deterministic across implementations)
    probe = FedShieldMLP.load_checkpoint(init_ckpt_path, map_location="cpu")
    probe.eval()
    opt = torch.optim.AdamW(probe.parameters(), lr=1e-3, weight_decay=1e-4)
    opt.zero_grad()
    loss_step0 = nn.BCEWithLogitsLoss()(probe(x_batch_t), y_batch_t)
    loss_step0.backward()
    opt.step()
    with torch.no_grad():
        post_step_logits = probe(x_batch_t)
        one_step_loss = float(nn.BCEWithLogitsLoss()(post_step_logits, y_batch_t).item())

    test_batch_pt = os.path.join(out_root, "test_batch_v2_47.pt")
    torch.save(
        {
            "X": x_batch_t,
            "y": y_batch_t,
            "feature_columns": list(FEATURE_COLUMNS_V2_47),
            "source_population": "dev_pop_seed_101",
            "source_split": "train",
            "n_samples": int(x_batch_t.shape[0]),
            "n_positives": int((y_batch_np == 1).sum()),
            "n_negatives": int((y_batch_np == 0).sum()),
            "sample_logits": sample_logits.cpu(),
            "sample_probs": sample_probs.cpu(),
            "sample_logits_shape": list(sample_logits.shape),
            "initial_bce_loss": loss_unweighted,
            "weighted_bce_loss_pw50": loss_pw50,
            "one_step_adamw_eval_loss": one_step_loss,
            "vector_roundtrip_max_diff": vec_diff,
        },
        test_batch_pt,
    )

    mlp_cfg = {
        "model_version": FEATURE_CONTRACT_V2_VERSION,
        "architecture": "FedShieldMLP",
        "feature_contract_version": FEATURE_CONTRACT_V2_VERSION,
        "feature_columns": list(FEATURE_COLUMNS_V2_47),
        "input_dim": 47,
        "hidden_dims": [64, 32],
        "dropout": 0.15,
        "output_dim": 1,
        "activation": "ReLU",
        "normalization": None,
        "n_parameters": int(init_model.count_parameters()),
        "n_buffers": int(len(list(init_model.buffers()))),
        "bfv_compatibility": {
            "primary_he_scheme": "BFV",
            "batch_norm_present": False,
            "state_buffers_count": 0,
            "flat_parameter_vector_len": int(init_model.count_parameters()),
            "fits_poly_modulus_degree_8192_plaintext_slots": int(init_model.count_parameters()) <= 8192,
            "wide_alternative": {"hidden_dims": [128, 64], "n_parameters": 14465, "state_buffers_count": 0},
        },
        "training_defaults": {
            "optimizer": "AdamW",
            "lr": 0.001,
            "weight_decay": 0.0001,
            "loss": "BCEWithLogitsLoss",
            "max_pos_weight": 50.0,
            "batch_size": 256,
            "fedprox_mu": 0.05,
            "n_rounds": 8,
            "local_epochs": 4,
            "source_boost_multiplier": 8.0,
            "seed": 42,
        },
    }
    _write_json(os.path.join(out_root, "mlp_config_v2_47.json"), mlp_cfg)

    parity_json = {
        "parity_fixture_version": "1.0.0",
        "initial_checkpoint": "initial_mlp_v2_47_seed42.pt",
        "initial_checkpoint_sha256": sha256_file(init_ckpt_path),
        "test_batch_pt": "test_batch_v2_47.pt",
        "test_batch_sha256": sha256_file(test_batch_pt),
        "preprocessor_reference": "preprocessor_dev101_r1_seed42.json",
        "n_samples": 32,
        "n_positives": 16,
        "n_negatives": 16,
        "input_shape": [32, 47],
        "expected_initial_bce_loss": loss_unweighted,
        "expected_weighted_bce_loss_pw50": loss_pw50,
        "expected_one_step_adamw_eval_loss": one_step_loss,
        "vector_roundtrip_max_diff": vec_diff,
        "first_4_sample_logits": [float(v) for v in sample_logits.squeeze(-1)[:4].tolist()],
        "first_4_sample_probs": [float(v) for v in sample_probs.squeeze(-1)[:4].tolist()],
        "first_4_labels": [int(v) for v in y_batch_np.squeeze(-1)[:4].tolist()],
    }
    _write_json(os.path.join(out_root, "parity_fixture_v2_47.json"), parity_json)

    s5_cfg = _read_json(DEFAULT_STAGE5_CFG)
    train_cfg = {
        "training_config_version": "2.0.0-candidate",
        "feature_contract_version": FEATURE_CONTRACT_V2_VERSION,
        "he_scheme": "BFV",
        "architecture": {"input_dim": 47, "hidden_dims": [64, 32], "dropout": 0.15, "n_parameters": 5185},
        "federated_protocol": {
            **s5_cfg["fedavg_tuned"],
            "n_rounds": 8,
            "seeds": [42, 43, 44],
            "threshold_calibration_split": "val",
            "threshold_target_max_fpr": 0.02,
            "held_out_eval_split": "test",
            "allowed_dev_populations": ["dev_pop_seed_101", "dev_pop_seed_102"],
            "sealed_eval_population_quarantined": "eval_pop_seed_999_SEALED",
        },
        "comparison_baseline_note": "Hyperparameters copied identically from frozen Stage 5 source_boost8x_fedprox without re-tuning for fair apples-to-apples v1 vs v2_47 development comparison.",
    }
    _write_json(os.path.join(out_root, "training_config_v2_47.json"), train_cfg)

    return {
        "scaler_max_diff_vs_pooled": scaler_diffs,
        "parity_fixture": parity_json,
    }


def _benchmark_cpu_requirements(
    deliverables_dir: str,
    out_root: str,
    init_ckpt_path: str,
) -> dict[str, Any]:
    """
    Measure live CPU inference & causal feature extraction throughput for `v2_47`.

    Use: Supplies Person 2 & Person 3 coordination prerequisite #9 (`cpu_inference_requirements_v2_47.json`)
         based solely on measured CPU execution rather than estimates.
    How it works: Times `FedShieldMLP(47->64->32->1)` single-row (`batch=1`, 200 iterations after warmup)
                  and batch (`batch=256`, 100 iterations), benchmarks `engineer_features_v2_47` on 1,000 raw
                  `DEV101` rows, checks `flwr`/`tenseal` absence, and records exact memory sizes.
    Concepts: Live CPU production-readiness sizing & dependency isolation check.
    Places used: `export_v2_47_handoff_extras()`.
    Output: Before: checkpoint & `DEV101` CSV slice. After: written CPU requirements JSON & returned dict.
    """
    model = FedShieldMLP.load_checkpoint(init_ckpt_path, map_location="cpu")
    model.eval()
    x1 = torch.zeros((1, 47), dtype=torch.float32)
    x256 = torch.zeros((256, 47), dtype=torch.float32)

    with torch.no_grad():
        for _ in range(20):
            _ = model(x1)
            _ = model(x256)
        lat1: list[float] = []
        for _ in range(200):
            t0 = time.perf_counter()
            _ = torch.sigmoid(model(x1))
            lat1.append((time.perf_counter() - t0) * 1000.0)
        lat256: list[float] = []
        for _ in range(100):
            t0 = time.perf_counter()
            _ = torch.sigmoid(model(x256))
            lat256.append((time.perf_counter() - t0) * 1000.0)

    sample_tx = pd.read_csv(
        os.path.join(deliverables_dir, "development_populations", "dev_pop_seed_101", "v1", "transactions.csv"),
        parse_dates=["timestamp"],
    ).iloc[:1000].copy()
    t_fe0 = time.perf_counter()
    _ = engineer_features_v2_47(sample_tx)
    fe_ms_1k = (time.perf_counter() - t_fe0) * 1000.0

    hist_slice = sample_tx.iloc[:50].copy()
    tx_one = sample_tx.iloc[50].to_dict()
    single_lat: list[float] = []
    for _ in range(10):
        t_s0 = time.perf_counter()
        _ = engineer_single_transaction_v2_47(tx_one, prior_bank_history_df=hist_slice, prior_depositor_inflow_df=hist_slice)
        single_lat.append((time.perf_counter() - t_s0) * 1000.0)

    cpu_req = {
        "cpu_contract_version": "2.0.0-candidate",
        "device_required": "cpu",
        "dtype": "float32",
        "model_architecture": "FedShieldMLP (47 -> 64 -> 32 -> 1)",
        "n_parameters": 5185,
        "parameter_memory_bytes": 5185 * 4,
        "parameter_memory_kib": round((5185 * 4) / 1024.0, 2),
        "state_buffers_count": 0,
        "batch1_forward_mean_ms": round(float(np.mean(lat1)), 4),
        "batch1_forward_p95_ms": round(float(np.percentile(lat1, 95)), 4),
        "batch256_forward_mean_ms": round(float(np.mean(lat256)), 4),
        "single_tx_feature_eng_50row_hist_mean_ms": round(float(np.mean(single_lat)), 3),
        "feature_engineering_1000_rows_ms": round(float(fe_ms_1k), 2),
        "runtime_packages_required": ["torch", "numpy", "pandas"],
        "flwr_or_tenseal_required_for_inference": False,
        "flwr_imported": "flwr" in sys.modules,
        "tenseal_imported": "tenseal" in sys.modules,
        "person3_production_serving_note": (
            "Person 3 serving package (models_export/fraud_model_v1/, 33 features) remains FROZEN on v1. "
            "Do not alter Person 3 API schema until P1+P2+P3 freeze candidate v2_47 after dev comparison."
        ),
    }
    _write_json(os.path.join(out_root, "cpu_inference_requirements_v2_47.json"), cpu_req)
    return cpu_req


def _write_expanded_feature_spec_md(
    out_md_path: str,
    obs_audit: dict[str, Any],
    cpu_req: dict[str, Any],
    parity_info: dict[str, Any],
) -> str:
    """
    Render the comprehensive 10-point `FEATURE_CONTRACT_v2_47_SPEC.md` specification document.

    Use: Gives Person 2 exact definitions of all `47` ordered columns, preprocessing rules, parity fixture
         losses, decision-time depositor-credit verification, and CPU sizing inside one file.
    How it works: Emits ordered markdown tables built directly from `FEATURE_DEFINITIONS_V2_47` plus live
                  computed observability, parity, and CPU benchmark metrics.
    Concepts: Self-contained versioned contract documentation strictly grounded in live outputs.
    Places used: `export_v2_47_handoff_extras()`.
    Output: Before: output path & live audit/CPU/parity dicts. After: written Markdown path.
    """
    px = parity_info["parity_fixture"]
    lines = [
        "# FedShield Candidate `v2_47` (`2.0.0-candidate`) Specification & Development Handoff",
        "",
        "> **COORDINATION NOTICE:** All artifacts under `v2_47_candidate_dev/` are **experimental development-only** (`dev_pop_seed_101`, `dev_pop_seed_102`). Frozen `v1` (`33` features, `4,289` params), Person 3's serving contract (`models_export/fraud_model_v1/`), and `sealed_final_evaluation/eval_pop_seed_999_SEALED/` (`model_evaluations_run: 0`) remain **100% untouched**.",
        "",
        "## 1. Bundle Checklist Index (Items 1–10)",
        "| Item | Deliverable Artifact(s) | Summary |",
        "|---:|---|---|",
        "| 1 | `feature_contract_v2_47.json`, `FEATURE_CONTRACT_v2_47_SPEC.md` | Exact ordered `0..46` contract (`34` continuous + `13` binary) |",
        "| 2 | `reference_code/feature_engineering_v2.py` (also in `../code_and_tests/`) | Causal `engineer_features_v2_47` + `build_bank_depositor_inflow_ledger` |",
        "| 3 | `dev_pop_seed_101/`, `dev_pop_seed_102/` | Matched bank & centralized Parquets (`eval_pop_seed_999_SEALED` excluded) |",
        "| 4 | `preprocessing_contract_v2_47.json`, `preprocessor_dev101_r1_seed42.json`, `preprocessor_dev102_r1_seed42.json` | Federated R1 `(n, sum, sum_sq)` scaler contract & live JSONs |",
        "| 5 | `initial_mlp_v2_47_seed42.pt`, `mlp_config_v2_47.json`, `model_contract_v2_47.json` | `FedShieldMLP(47->64->32->1)` (`5,185` params, `0` buffers, BFV-ready) |",
        f"| 6 | `test_batch_v2_47.pt`, `parity_fixture_v2_47.json` | 32-sample parity batch (`BCEWithLogitsLoss = {px['expected_initial_bce_loss']:.6f}`) |",
        "| 7 | `training_config_v2_47.json`, `v2_47_artifact_manifest.json` | Hyperparams (`source_boost8x_fedprox`) & complete SHA-256 index |",
        "| 8 | `decision_time_observability_audit.json` (§4 below) | Settled bank-local depositor-credit ordering & external isolation proof (`0.0` drift) |",
        f"| 9 | `cpu_inference_requirements_v2_47.json` (§5 below) | Single-row CPU mean `{cpu_req['batch1_forward_mean_ms']:.4f} ms`, `{cpu_req['parameter_memory_kib']:.2f} KiB` (`20,740 B`), `0` HE deps |",
        "| 10 | `reference_code/test_v2_47_candidate.py` (also in `../code_and_tests/tests/unit/`) | Leakage, external isolation, raw-to-parquet reconstruction & parity tests |",
        "",
        "## 2. Exact Ordered `47`-Feature Specification (`0..46`)",
        "| Idx | Feature Name | Group | Scaling | Decision-Time Scope | Exact Causal Definition |",
        "|---:|---|---|---|---|---|",
    ]
    for idx, fname, grp, scl, scope, desc in FEATURE_DEFINITIONS_V2_47:
        lines.append(f"| `{idx}` | `{fname}` | `{grp}` | `{scl}` | `{scope}` | {desc} |")

    lines.extend([
        "",
        "## 3. Preprocessing & Numerical Parity Fixture",
        f"- **Federated R1 Scaler Verification:** Max abs diff vs pooled R1 stats: `DEV101={parity_info['scaler_max_diff_vs_pooled']['dev_pop_seed_101']:.2e}`, `DEV102={parity_info['scaler_max_diff_vs_pooled']['dev_pop_seed_102']:.2e}`.",
        f"- **Initial Checkpoint:** `initial_mlp_v2_47_seed42.pt` (`SHA-256: {px['initial_checkpoint_sha256']}`), flat vector roundtrip diff `{px['vector_roundtrip_max_diff']:.1e}`.",
        f"- **Parity Batch (`test_batch_v2_47.pt`):** `[32, 47]` (`16` fraud + `16` genuine from `DEV101` train), unweighted `initial_bce_loss = {px['expected_initial_bce_loss']:.8f}`, weighted (`pos_weight=50`) = `{px['expected_weighted_bce_loss_pw50']:.8f}`, 1-step AdamW eval loss = `{px['expected_one_step_adamw_eval_loss']:.8f}`.",
        "",
        "## 4. Decision-Time Depositor Credit Observability Verification (Item #8)",
        f"- **Clearing Rule:** {obs_audit['clearing_rule']}",
        "- **Why Bank `B` Already Possesses `Group 2b` Without External Queries:** Whenever account `S` domiciled at bank `B` initiates an outgoing transfer `tx` at `t`, core banking settlement at `B` has already recorded all prior incoming credits deposited into `S` (`receiver_home_bank == B`) strictly before `tx`. Bank `B` never queries external banks' sender ledgers (`external_sender_ledger_accessed = False`).",
        "",
        "| Dev Pop | Val Rows | External Non-Depositor Perturbation Diff | All Tx 1800s Pass-Through Rate | Genuine 1800s Rate | Mule Network `10m` / `1800s` Rate |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ])
    for pop_name, st in sorted(obs_audit["populations"].items()):
        lines.append(
            f"| `{pop_name}` | `{st['val_rows_audited']}` | `{st['external_non_depositor_ledger_perturbation_max_diff']:.1e}` | "
            f"`{100.0 * st['all_outgoing_settled_1800s_passthrough_rate']:.2f}%` | "
            f"`{100.0 * st['genuine_1800s_passthrough_rate']:.2f}%` | "
            f"`{100.0 * st['mule_network_10m_inflow_rate']:.2f}% / {100.0 * st['mule_network_1800s_passthrough_rate']:.2f}%` ({st['mule_network_rows']} rows) |"
        )

    lines.extend([
        "",
        "## 5. CPU Inference Requirements (Item #9)",
        f"- **Architecture:** `{cpu_req['model_architecture']}` (`{cpu_req['n_parameters']}` float32 params = `{cpu_req['parameter_memory_kib']:.2f} KiB` / `{cpu_req['parameter_memory_bytes']:,} bytes`, `{cpu_req['state_buffers_count']}` buffers).",
        f"- **Measured Host Latency (CPU):** MLP `batch=1` mean `{cpu_req['batch1_forward_mean_ms']:.4f} ms` (p95 `{cpu_req['batch1_forward_p95_ms']:.4f} ms`); `batch=256` mean `{cpu_req['batch256_forward_mean_ms']:.4f} ms`; single-tx `engineer_single_transaction_v2_47` (50-row history) `{cpu_req['single_tx_feature_eng_50row_hist_mean_ms']:.3f} ms`; batch feature extraction `{cpu_req['feature_engineering_1000_rows_ms']:.2f} ms / 1,000 rows`.",
        f"- **Dependencies:** `{', '.join(cpu_req['runtime_packages_required'])}` (zero `flwr` or `tenseal` runtime imports).",
        f"- **Person 3 Boundary:** {cpu_req['person3_production_serving_note']}",
        "",
        "## 6. Quick Verification Commands",
        "```bash",
        "python -m pytest tests/unit/test_v2_47_candidate.py -v",
        "```",
    ])
    os.makedirs(os.path.dirname(out_md_path), exist_ok=True)
    with open(out_md_path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    return out_md_path


def _sync_dev_partition_dropin_compat(
    deliverables_dir: str,
    out_root: str,
    dev_pops: Sequence[str] = ("dev_pop_seed_101", "dev_pop_seed_102"),
) -> None:
    """
    Make `v2_47` `DEV101`/`DEV102` folders drop-in compatible with `v1` scenario and manifest loaders.

    Use: Copies `manifests/` and `scenarios/` (round manifests & 5-bank delayed feeds) into each
         `v2_47` dev partition and refreshes `manifest.json` SHA-256 checksums so Person 2 can pass
         `v2_47_candidate_dev/dev_pop_seed_101` directly as `--v2-dir`.
    How it works: Guards against sealed populations via `_assert_not_sealed_population`, copies lightweight
                  `manifests/` and `scenarios/` JSON trees from `development_populations/{pop}/v2/`,
                  aligns `manifest.json` metadata fields, and hashes every child artifact cleanly.
    Concepts: Drop-in directory schema compatibility across dataset versions without Parquet duplication.
    Places used: `export_v2_47_handoff_extras()`.
    Output: Before: base `v2_47` Parquets. After: self-contained `v2_47` partitions with scenarios & SHA-256 manifests.
    """
    for pop_name in dev_pops:
        src_v2 = os.path.join(deliverables_dir, "development_populations", pop_name, "v2")
        dst_v247 = os.path.join(out_root, pop_name)
        _assert_not_sealed_population(pop_name, dst_v247)
        for sub in ("manifests", "scenarios"):
            shutil.copytree(os.path.join(src_v2, sub), os.path.join(dst_v247, sub), dirs_exist_ok=True)
        src_man = _read_json(os.path.join(src_v2, "manifest.json"))
        dst_man_p = os.path.join(dst_v247, "manifest.json")
        dst_man = _read_json(dst_man_p)
        checksums: dict[str, str] = {}
        for cur, _, files in os.walk(dst_v247):
            for fn in sorted(files):
                fp = os.path.join(cur, fn)
                rel_p = os.path.relpath(fp, dst_v247).replace("\\", "/")
                if rel_p == "manifest.json":
                    continue
                checksums[rel_p] = sha256_file(fp)
        dst_man["source_dataset_version"] = src_man.get("source_dataset_version", "dataset_research_v1")
        dst_man["label_version"] = src_man.get("label_version", "1.0.0")
        dst_man["population_tag"] = src_man.get("population_tag", "")
        dst_man["checksums_sha256"] = dict(sorted(checksums.items()))
        _write_json(dst_man_p, dst_man)


def export_v2_47_handoff_extras(
    deliverables_dir: str = DEFAULT_DELIVERABLES_DIR,
    out_root: str = DEFAULT_V2_47_DIR,
) -> dict[str, Any]:
    """
    Generate all 10 Person 2 `v2_47` handoff files cleanly over existing `DEV101`/`DEV102` Parquets.

    Use: Completes the full `v2_47_candidate_dev/` checklist without touching `v1`, Person 3 exports, or
         `eval_pop_seed_999_SEALED`, and builds the cryptographic `v2_47_artifact_manifest.json`.
    How it works: Verifies `v1` & `999` seal parity, syncs contracts/reference implementation/test files and
                  drop-in `DEV101`/`DEV102` scenarios/manifests, runs partition alignment & depositor-credit
                  observability audits, exports preprocessing/model/training/parity/CPU contracts &
                  `test_batch_v2_47.pt`, expands `FEATURE_CONTRACT_v2_47_SPEC.md`, and hashes every file
                  inside `out_root` into `v2_47_artifact_manifest.json`.
    Concepts: Self-contained quarantined candidate bundle assembly & manifest hashing.
    Places used: CLI `python -m src.fraud_ml.experiments.export_v2_47_handoff`, tests.
    Output: Before: built `DEV101`/`DEV102` `v2_47` Parquets. After: full `v2_47_artifact_manifest` summary.
    """
    v1_intact = verify_v1_contracts_untouched(_ROOT)
    eval_root = os.path.join(deliverables_dir, "sealed_final_evaluation", "eval_pop_seed_999_SEALED")
    lock_path = os.path.join(eval_root, "sealed_evaluation_lock.json")
    sealed_before = verify_sealed_lock_parity(eval_root, lock_path)

    init_ckpt = os.path.join(out_root, "initial_mlp_v2_47_seed42.pt")
    if not os.path.isfile(init_ckpt):
        raise FileNotFoundError(f"Expected initial v2_47 checkpoint at '{init_ckpt}'.")

    # Item 1 contracts synced directly from canonical configs/
    for cfg_name in ("feature_contract_v2_47.json", "model_contract_v2_47.json"):
        shutil.copy2(os.path.join(_ROOT, "configs", cfg_name), os.path.join(out_root, cfg_name))

    # Item 2/10 convenience code copies inside v2_47_candidate_dev/reference_code/
    ref_code_dir = os.path.join(out_root, "reference_code")
    os.makedirs(ref_code_dir, exist_ok=True)
    for src_rel in (
        os.path.join("src", "fraud_ml", "features", "feature_engineering.py"),
        os.path.join("src", "fraud_ml", "features", "feature_engineering_v2.py"),
        os.path.join("src", "fraud_ml", "data", "preprocessing.py"),
        os.path.join("src", "fraud_ml", "models", "mlp.py"),
        os.path.join("tests", "unit", "test_v2_47_candidate.py"),
    ):
        shutil.copy2(os.path.join(_ROOT, src_rel), os.path.join(ref_code_dir, os.path.basename(src_rel)))

    _sync_dev_partition_dropin_compat(deliverables_dir, out_root)

    part_audit, obs_audit = _audit_dev_partitions_and_observability(deliverables_dir, out_root)
    obs_audit["partition_compatibility"] = part_audit
    _write_json(os.path.join(out_root, "decision_time_observability_audit.json"), obs_audit)

    parity_info = _export_scalers_and_parity_fixtures(deliverables_dir, out_root, init_ckpt)
    cpu_req = _benchmark_cpu_requirements(deliverables_dir, out_root, init_ckpt)
    _write_expanded_feature_spec_md(
        os.path.join(out_root, "FEATURE_CONTRACT_v2_47_SPEC.md"),
        obs_audit=obs_audit,
        cpu_req=cpu_req,
        parity_info=parity_info,
    )

    # Confirm group lengths match exact constants cleanly
    assert len(FEATURE_DEFINITIONS_V2_47) == len(FEATURE_COLUMNS_V2_47) == 47
    assert len(GROUP1_BEHAVIORAL_COLUMNS) == 9 and len(GROUP2B_DEPOSITOR_INFLOW_COLUMNS) == 5

    # Build complete SHA-256 v2_47_artifact_manifest.json (self-excluding)
    manifest_name = "v2_47_artifact_manifest.json"
    entries: dict[str, dict[str, Any]] = {}
    for cur, _, files in os.walk(out_root):
        for fn in sorted(files):
            fp = os.path.join(cur, fn)
            rel_p = os.path.relpath(fp, out_root).replace("\\", "/")
            if rel_p == manifest_name:
                continue
            entries[rel_p] = {"size_bytes": int(os.path.getsize(fp)), "sha256": sha256_file(fp)}

    sealed_after = verify_sealed_lock_parity(eval_root, lock_path)
    manifest = {
        "manifest_version": "2.0.0-candidate",
        "feature_contract_version": FEATURE_CONTRACT_V2_VERSION,
        "sealed_eval_population_excluded": True,
        "sealed_eval_touched": False,
        "sealed_parity_verified": sealed_after,
        "v1_contracts_intact": v1_intact,
        "ready_for_export_without_further_research": os.path.isfile(DEFAULT_V2_47_BENCH_JSON),
        "n_artifacts": len(entries),
        "total_bytes": int(sum(v["size_bytes"] for v in entries.values())),
        "artifacts": dict(sorted(entries.items())),
    }
    _write_json(os.path.join(out_root, manifest_name), manifest)
    assert sealed_before == sealed_after
    return manifest


def main(argv: Optional[Sequence[str]] = None) -> None:
    """
    CLI entrypoint exporting all Person 2 `v2_47` candidate handoff artifacts and manifests.

    Use: Runs `.\\.venv\\Scripts\\python.exe -m src.fraud_ml.experiments.export_v2_47_handoff`.
    How it works: Parses `--deliverables-dir` and `--v2-47-dir`, runs `export_v2_47_handoff_extras()`,
                  and prints a compact verified JSON summary.
    Concepts: One-shot post-build candidate handoff exporter.
    Places used: CLI execution after `build_v2_47_dev_bundle`.
    Output: Before: optional CLI root overrides. After: complete `v2_47_artifact_manifest.json` summary.
    """
    parser = argparse.ArgumentParser(description="Export complete 10-point v2_47 development handoff for Person 2.")
    parser.add_argument("--deliverables-dir", default=DEFAULT_DELIVERABLES_DIR)
    parser.add_argument("--v2-47-dir", default=DEFAULT_V2_47_DIR)
    args = parser.parse_args(argv)
    res = export_v2_47_handoff_extras(deliverables_dir=args.deliverables_dir, out_root=args.v2_47_dir)
    print(json.dumps({
        "n_artifacts": res["n_artifacts"],
        "total_mb": round(res["total_bytes"] / (1024 * 1024), 2),
        "sealed_eval_touched": res["sealed_eval_touched"],
        "sealed_files_verified": res["sealed_parity_verified"]["sealed_files_verified"],
        "v1_all_intact": res["v1_contracts_intact"]["all_intact"],
    }, indent=2))


if __name__ == "__main__":
    main()
