"""
test_v2_47_rev2_candidate.py — Regression, causality, precision, parity, and quarantine tests for v2_47_rev2.

What this file does:
    Tests `src/fraud_ml/features/feature_engineering_v2_rev2.py` and `build_v2_47_rev2_handoff.py`:
      1. Reproduces Person 2's Defect 1 counterexample (credit initiated before decision but pending /
         settled afterward) and confirms `v2_47_rev2` strictly excludes pending and future-settled credits.
      2. Reproduces Person 2's Defect 2 counterexample (`09:00:00.900` with smaller `transaction_id` vs
         `09:00:00.200` decision) and confirms `v2_47_rev2` preserves nanosecond precision with identical
         strictly-prior (`< decision_ts`) batch and online ordering independent of `transaction_id`.
      3. Verifies equal-timestamp tie handling (both same-timestamp outgoing txs and inflows), input row
         permutation invariance, and mixed-timezone subsecond normalization.
      4. Verifies explicit missing-ledger vs confirmed-empty contract (`on_missing_settlement_ledger`),
         external-bank isolation, sealed `999` quarantine, `v1` & original `v2_47` preservation, AST hygiene,
         and live `deliverables_v2/` reconstruction/parity/manifests once generated.

Overall design:
    Self-contained synthetic counterexample tests paired with live artifact verification when built.

Elements:
    TestV247Rev2CausalFixesAndHandoff.

Final output:
    pytest verification of `v2_47_rev2` (`2.1.0-candidate`) causal & observability guarantees.
"""

import ast
import hashlib
import json
import math
import os
from typing import Any

import numpy as np
import pandas as pd
import pytest
import torch
from torch import nn

from src.fraud_ml.data.preprocessing import CausalPreprocessor
from src.fraud_ml.data.splits import assign_chronological_splits, load_bank_split
from src.fraud_ml.experiments.build_research_suite import (
    verify_sealed_lock_parity,
    verify_v1_contracts_untouched,
)
from src.fraud_ml.features.feature_engineering import FEATURE_COLUMNS
from src.fraud_ml.features.feature_engineering_v2 import (
    build_bank_depositor_inflow_ledger,
    engineer_features_v2_47,
    engineer_single_transaction_v2_47,
)
from src.fraud_ml.features.feature_engineering_v2_rev2 import (
    BINARY_FEATURE_COLUMNS_V2_47_REV2,
    CONTINUOUS_FEATURE_COLUMNS_V2_47_REV2,
    FEATURE_COLUMNS_V2_47_REV2,
    FEATURE_CONTRACT_V2_REV2_VERSION,
    build_bank_depositor_inflow_ledger_rev2,
    build_v2_47_rev2_splits_for_population,
    engineer_features_v2_47_rev2,
    engineer_single_transaction_v2_47_rev2,
)
from src.fraud_ml.models.mlp import FedShieldMLP
from src.fraud_ml.scenarios.emerging import load_round_bank_split

_ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))


class TestV247Rev2CausalFixesAndHandoff:
    """
    Verify both causal counterexamples are resolved without altering v1, original v2_47, or Population 999.

    Use: Regression suite gating the `v2_47_rev2` (`2.1.0-candidate`) development revision.
    What this class contains: Counterexample reproduction tests, equal-timestamp & permutation checks,
                             missing-vs-empty ledger contract tests, isolation/quarantine checks, AST
                             docstring/import hygiene, and live `deliverables_v2/` verification.
    Technologies used and why: pytest, pandas, numpy, PyTorch, AST, hashlib, JSON contracts.
    Key design and overall design: Explicitly asserts original `v2_47` fails the counterexamples while
                                   `v2_47_rev2` passes batch and online parity identically.
    """

    def test_counterexample1_future_settlement_and_pending_exclusion(self) -> None:
        """
        Reproduce Defect 1 (pending/future-settled credit) and verify strict posting availability filtering.

        Use: Ensures credits initiated before scoring only enter Group 2b once actually settled/posted
             strictly before decision time (`settled_at < decision_ts` and settled status).
        How it works: Builds a credit of `50.0` initiated at `08:59:00` that is `PENDING` until `09:05:00`,
                      scores `MULE -> OUT` at `09:01:00` (proving original `v2_47` leaked `50.0`, while
                      `v2_47_rev2` batch & online return `0.0`), then tests settled (`09:00:30` -> `50.0`),
                      equal-timestamp (`09:01:00` -> `0.0`), and `FAILED`/null rows (`0.0`).
        Concepts: Decision-time core-banking posting observability without initiation-time proxy leakage.
        Places used: pytest `v2_47_rev2` regression suite.
        Output: Before: synthetic pending/settled inflow frames. After: all assertions pass.
        """
        acct_map = {"VIC": "SBI", "MULE": "HDFC", "OUT": "ICICI"}
        inflows = pd.DataFrame([
            {
                "transaction_id": "TXN_IN_PENDING",
                "timestamp": "2026-04-01 08:59:00",
                "available_at": "2026-04-01 09:05:00",
                "settlement_status": "PENDING",
                "bank_id": "SBI",
                "sender_account_id": "VIC",
                "receiver_account_id": "MULE",
                "amount": 50.0,
                "currency": "INR",
                "transaction_type": "NEFT",
                "merchant_category": "p2p_transfer",
            },
        ])
        out_tx = pd.DataFrame([
            {
                "transaction_id": "TXN_OUT_DECISION",
                "timestamp": "2026-04-01 09:01:00",
                "available_at": "2026-04-01 09:01:00",
                "settlement_status": "SETTLED",
                "bank_id": "HDFC",
                "sender_account_id": "MULE",
                "receiver_account_id": "OUT",
                "amount": 45.0,
                "currency": "INR",
                "transaction_type": "UPI",
                "merchant_category": "p2p_transfer",
            },
        ])

        # Original v2_47 reproduced Defect 1 by leaking 50.0 from initiation timestamp
        orig_ledger = build_bank_depositor_inflow_ledger("HDFC", inflows, acct_map)
        orig_feats = engineer_features_v2_47(out_tx, inflow_df=orig_ledger)
        assert float(orig_feats.iloc[0]["sender_recent_inflow_sum_10m"]) == pytest.approx(50.0)

        # Revised v2_47_rev2 excludes PENDING / future-settled credits in ledger builder, batch, and online
        rev_ledger = build_bank_depositor_inflow_ledger_rev2("HDFC", inflows, acct_map)
        assert len(rev_ledger) == 0

        rev_batch = engineer_features_v2_47_rev2(out_tx, inflow_df=rev_ledger)
        rev_batch_raw = engineer_features_v2_47_rev2(out_tx, inflow_df=inflows)  # defense-in-depth on raw inflows
        rev_online = engineer_single_transaction_v2_47_rev2(
            out_tx.iloc[0].to_dict(),
            prior_bank_history_df=out_tx.iloc[:0],
            prior_depositor_inflow_df=inflows,
            acct_bank_map=acct_map,
        )
        for frame in (rev_batch, rev_batch_raw, rev_online):
            assert float(frame.iloc[0]["sender_recent_inflow_count_10m"]) == 0.0
            assert float(frame.iloc[0]["sender_recent_inflow_sum_10m"]) == 0.0
            assert float(frame.iloc[0]["sender_recent_max_inflow_10m"]) == 0.0
            assert float(frame.iloc[0]["outflow_to_last_inflow_ratio"]) == 0.0
            assert float(frame.iloc[0]["log_seconds_since_last_inflow_to_sender"]) == pytest.approx(
                math.log1p(30.0 * 86400.0), abs=1e-12
            )

        # Now add one genuinely SETTLED credit before decision (09:00:30), one equal (09:01:00), one FAILED, one null
        mixed_inflows = pd.DataFrame([
            {
                "transaction_id": "TXN_IN_SETTLED_PRIOR",
                "timestamp": "2026-04-01 08:59:00",
                "settled_at": "2026-04-01 09:00:30",
                "settlement_status": "SETTLED",
                "bank_id": "SBI",
                "sender_account_id": "VIC",
                "receiver_account_id": "MULE",
                "amount": 50.0,
                "currency": "INR",
                "transaction_type": "UPI",
                "merchant_category": "p2p_transfer",
            },
            {
                "transaction_id": "TXN_IN_SETTLED_AT_EXACT_TIE",
                "timestamp": "2026-04-01 09:00:00",
                "settled_at": "2026-04-01 09:01:00",
                "settlement_status": "POSTED",
                "bank_id": "SBI",
                "sender_account_id": "VIC",
                "receiver_account_id": "MULE",
                "amount": 999.0,
                "currency": "INR",
                "transaction_type": "UPI",
                "merchant_category": "p2p_transfer",
            },
            {
                "transaction_id": "TXN_IN_FAILED",
                "timestamp": "2026-04-01 09:00:10",
                "settled_at": "2026-04-01 09:00:20",
                "settlement_status": "FAILED",
                "bank_id": "SBI",
                "sender_account_id": "VIC",
                "receiver_account_id": "MULE",
                "amount": 888.0,
                "currency": "INR",
                "transaction_type": "UPI",
                "merchant_category": "p2p_transfer",
            },
            {
                "transaction_id": "TXN_IN_NULL_TS",
                "timestamp": "2026-04-01 09:00:15",
                "settled_at": None,
                "settlement_status": "PENDING",
                "bank_id": "SBI",
                "sender_account_id": "VIC",
                "receiver_account_id": "MULE",
                "amount": 777.0,
                "currency": "INR",
                "transaction_type": "UPI",
                "merchant_category": "p2p_transfer",
            },
        ])
        clean_ledger = build_bank_depositor_inflow_ledger_rev2("HDFC", mixed_inflows, acct_map)
        assert list(clean_ledger["transaction_id"]) == ["TXN_IN_SETTLED_PRIOR", "TXN_IN_SETTLED_AT_EXACT_TIE"]
        as_of_ledger = build_bank_depositor_inflow_ledger_rev2(
            "HDFC", mixed_inflows, acct_map, decision_ts="2026-04-01 09:01:00"
        )
        assert list(as_of_ledger["transaction_id"]) == ["TXN_IN_SETTLED_PRIOR"]
        b_ok = engineer_features_v2_47_rev2(out_tx, inflow_df=clean_ledger)
        o_ok = engineer_single_transaction_v2_47_rev2(
            out_tx.iloc[0].to_dict(),
            prior_bank_history_df=out_tx.iloc[:0],
            prior_depositor_inflow_df=mixed_inflows,
            acct_bank_map=acct_map,
        )
        np.testing.assert_allclose(b_ok.to_numpy(), o_ok.to_numpy(), atol=1e-12)
        assert float(b_ok.iloc[0]["sender_recent_inflow_count_10m"]) == 1.0
        assert float(b_ok.iloc[0]["sender_recent_inflow_sum_10m"]) == pytest.approx(50.0)
        assert float(b_ok.iloc[0]["outflow_to_last_inflow_ratio"]) == pytest.approx(45.0 / 50.0)
        assert float(b_ok.iloc[0]["log_seconds_since_last_inflow_to_sender"]) == pytest.approx(math.log1p(30.0))

    def test_counterexample2_subsecond_precision_and_no_txid_chronology(self) -> None:
        """
        Reproduce Defect 2 (subsecond 09:00:00.900 vs 09:00:00.200 with smaller ID) and verify batch/online parity.

        Use: Ensures full nanosecond timestamp precision is preserved across ALL 47 features and that
             arbitrary `transaction_id` values never invert subsecond or same-timestamp causality.
        How it works: Tests (1) settled inflow at `09:00:00.900` (`TXN_A_SMALL`) vs decision at `09:00:00.200`
                      (`TXN_Z_LARGE`), showing original `v2_47` disagreed between batch (`50`) and online (`0`),
                      while `v2_47_rev2` returns `0.0` for both and `50.0` at `09:00:01.000` with `0.1s` gap;
                      and (2) sender's own outgoing txs at `09:00:00.900` (`TXN_A`) vs `09:00:00.200` (`TXN_Z`).
        Concepts: Subsecond UTC nanosecond ordering & train-serving parity independent of transaction IDs.
        Places used: pytest `v2_47_rev2` regression suite.
        Output: Before: subsecond counterexample DataFrames. After: exact batch/online parity & exclusions.
        """
        inflow = pd.DataFrame([
            {
                "transaction_id": "TXN_A_0001_SMALLER_ID",
                "timestamp": "2026-04-01 09:00:00.900",
                "available_at": "2026-04-01 09:00:00.900",
                "settlement_status": "SETTLED",
                "bank_id": "SBI",
                "sender_account_id": "VIC",
                "receiver_account_id": "MULE",
                "amount": 50.0,
                "currency": "INR",
                "transaction_type": "UPI",
                "merchant_category": "p2p_transfer",
            },
        ])
        outflows = pd.DataFrame([
            {
                "transaction_id": "TXN_Z_9999_LARGER_ID",
                "timestamp": "2026-04-01 09:00:00.200",
                "bank_id": "HDFC",
                "sender_account_id": "MULE",
                "receiver_account_id": "OUT1",
                "amount": 40.0,
                "currency": "INR",
                "transaction_type": "UPI",
                "merchant_category": "p2p_transfer",
            },
            {
                "transaction_id": "TXN_M_5000_AFTER",
                "timestamp": "2026-04-01 09:00:01.000",
                "bank_id": "HDFC",
                "sender_account_id": "MULE",
                "receiver_account_id": "OUT2",
                "amount": 45.0,
                "currency": "INR",
                "transaction_type": "UPI",
                "merchant_category": "p2p_transfer",
            },
        ])

        # Original v2_47 reproduced Defect 2: batch leaked 50.0 while online gave 0.0
        orig_batch = engineer_features_v2_47(outflows.iloc[[0]], inflow_df=inflow)
        orig_online = engineer_single_transaction_v2_47(
            outflows.iloc[0].to_dict(),
            prior_bank_history_df=outflows.iloc[:0],
            prior_depositor_inflow_df=inflow,
        )
        assert float(orig_batch.iloc[0]["sender_recent_inflow_sum_10m"]) == pytest.approx(50.0)
        assert float(orig_online.iloc[0]["sender_recent_inflow_sum_10m"]) == 0.0

        # Revised v2_47_rev2 batch and online match identically on both rows
        rev_batch = engineer_features_v2_47_rev2(outflows, inflow_df=inflow)
        rev_on_0 = engineer_single_transaction_v2_47_rev2(
            outflows.iloc[0].to_dict(),
            prior_bank_history_df=outflows,
            prior_depositor_inflow_df=inflow,
        )
        rev_on_1 = engineer_single_transaction_v2_47_rev2(
            outflows.iloc[1].to_dict(),
            prior_bank_history_df=outflows,
            prior_depositor_inflow_df=inflow,
        )
        np.testing.assert_allclose(rev_batch.iloc[[0]].to_numpy(), rev_on_0.to_numpy(), atol=1e-12)
        np.testing.assert_allclose(rev_batch.iloc[[1]].to_numpy(), rev_on_1.to_numpy(), atol=1e-12)
        assert float(rev_batch.iloc[0]["sender_recent_inflow_sum_10m"]) == 0.0
        assert float(rev_batch.iloc[1]["sender_recent_inflow_sum_10m"]) == pytest.approx(50.0)
        assert float(rev_batch.iloc[1]["log_seconds_since_last_inflow_to_sender"]) == pytest.approx(
            math.log1p(0.1), abs=1e-9
        )
        assert float(rev_batch.iloc[1]["seconds_since_prev_sender_txn"]) == pytest.approx(0.8, abs=1e-9)

        # Also check base-33 + Group 1 when sender's own later subsecond event has smaller transaction_id
        snd_sub = pd.DataFrame([
            {
                "transaction_id": "ID_000_LATER_SUBSEC",
                "timestamp": "2026-04-01 09:00:00.900",
                "bank_id": "HDFC",
                "sender_account_id": "S1",
                "receiver_account_id": "R1",
                "amount": 100.0,
                "currency": "INR",
                "transaction_type": "UPI",
                "merchant_category": "p2p_transfer",
            },
            {
                "transaction_id": "ID_999_EARLIER_SUBSEC",
                "timestamp": "2026-04-01 09:00:00.200",
                "bank_id": "HDFC",
                "sender_account_id": "S1",
                "receiver_account_id": "R1",
                "amount": 200.0,
                "currency": "INR",
                "transaction_type": "UPI",
                "merchant_category": "p2p_transfer",
            },
            {
                "transaction_id": "ID_500_THIRD",
                "timestamp": "2026-04-01 09:00:01.100",
                "bank_id": "HDFC",
                "sender_account_id": "S1",
                "receiver_account_id": "R1",
                "amount": 300.0,
                "currency": "INR",
                "transaction_type": "UPI",
                "merchant_category": "p2p_transfer",
            },
        ])
        empty_in = pd.DataFrame(columns=["receiver_account_id", "amount", "settled_at", "settlement_status"])
        snd_batch = engineer_features_v2_47_rev2(snd_sub, inflow_df=empty_in)
        assert float(snd_batch.iloc[1]["sender_prior_tx_count"]) == 0.0
        assert float(snd_batch.iloc[1]["sender_txn_count_10m"]) == 0.0
        assert float(snd_batch.iloc[1]["is_new_beneficiary"]) == 1.0
        assert float(snd_batch.iloc[0]["sender_prior_tx_count"]) == 1.0
        assert float(snd_batch.iloc[0]["seconds_since_prev_sender_txn"]) == pytest.approx(0.7, abs=1e-9)
        assert float(snd_batch.iloc[2]["sender_prior_tx_count"]) == 2.0
        assert float(snd_batch.iloc[2]["seconds_since_prev_sender_txn"]) == pytest.approx(0.2, abs=1e-9)
        for i in range(3):
            on_i = engineer_single_transaction_v2_47_rev2(
                snd_sub.iloc[i].to_dict(),
                prior_bank_history_df=snd_sub,
                prior_depositor_inflow_df=empty_in,
            )
            np.testing.assert_allclose(snd_batch.iloc[[i]].to_numpy(), on_i.to_numpy(), atol=1e-12)

    def test_equal_timestamp_ties_permutation_invariance_and_tz_mix(self) -> None:
        """
        Verify equal-timestamp events never leak to each other, ignore transaction_id, and match online.

        Use: Confirms row order invariance, transaction_id invariance, symmetric state commit across
             exact simultaneous events, and UTC+offset subsecond consistency.
        How it works: Constructs two outgoing transactions at identical `09:00:00.500` plus two settled
                      credits at identical `09:00:00.250` and a follow-up at `09:01:00.500` (via `+05:30`),
                      then shuffles rows and swaps IDs to assert exact `0.0` drift and batch/online parity.
        Concepts: Strict `<` timestamp group barrier & symmetric non-ID state evolution.
        Places used: pytest `v2_47_rev2` regression suite.
        Output: Before: simultaneous events fixture. After: `0.0` shuffle/ID drift & `1e-12` parity.
        """
        inflows = pd.DataFrame([
            {
                "transaction_id": "IN_Z",
                "timestamp": "2026-04-01 08:59:00.000",
                "posted_at": "2026-04-01 09:00:00.250",
                "settlement_status": "SETTLED",
                "receiver_account_id": "M1",
                "amount": 400.0,
            },
            {
                "transaction_id": "IN_A",
                "timestamp": "2026-04-01 08:59:10.000",
                "posted_at": "2026-04-01 09:00:00.250",
                "settlement_status": "SETTLED",
                "receiver_account_id": "M1",
                "amount": 600.0,
            },
            {
                "transaction_id": "IN_EQ",
                "timestamp": "2026-04-01 08:59:50.000",
                "posted_at": "2026-04-01 09:00:00.500",
                "settlement_status": "SETTLED",
                "receiver_account_id": "M1",
                "amount": 900.0,
            },
        ])
        txs = pd.DataFrame([
            {
                "transaction_id": "OUT_B",
                "timestamp": "2026-04-01 09:00:00.500",
                "bank_id": "HDFC",
                "sender_account_id": "M1",
                "receiver_account_id": "R1",
                "amount": 100.0,
                "transaction_type": "UPI",
                "merchant_category": "p2p_transfer",
            },
            {
                "transaction_id": "OUT_A",
                "timestamp": "2026-04-01 09:00:00.500",
                "bank_id": "HDFC",
                "sender_account_id": "M1",
                "receiver_account_id": "R2",
                "amount": 300.0,
                "transaction_type": "UPI",
                "merchant_category": "p2p_transfer",
            },
            {
                "transaction_id": "OUT_NEXT",
                "timestamp": "2026-04-01 14:31:00.500+05:30",  # == 09:01:00.500 UTC
                "bank_id": "HDFC",
                "sender_account_id": "M1",
                "receiver_account_id": "R1",
                "amount": 250.0,
                "transaction_type": "UPI",
                "merchant_category": "p2p_transfer",
            },
        ])
        res = engineer_features_v2_47_rev2(txs, inflow_df=inflows)

        # Simultaneous outflows at 09:00:00.500 do NOT see each other or IN_EQ (09:00:00.500), only IN_A/IN_Z (09:00:00.250)
        for row_i in (0, 1):
            assert float(res.iloc[row_i]["sender_prior_tx_count"]) == 0.0
            assert float(res.iloc[row_i]["sender_txn_count_10m"]) == 0.0
            assert float(res.iloc[row_i]["is_new_beneficiary"]) == 1.0
            assert float(res.iloc[row_i]["sender_recent_inflow_count_10m"]) == 2.0
            assert float(res.iloc[row_i]["sender_recent_inflow_sum_10m"]) == pytest.approx(1000.0)
            assert float(res.iloc[row_i]["sender_recent_max_inflow_10m"]) == pytest.approx(600.0)

        # Follow-up at 09:01:00.500 sees both prior outflows (mean prev_amt = 200.0) and all 3 settled inflows
        assert float(res.iloc[2]["sender_prior_tx_count"]) == 2.0
        assert float(res.iloc[2]["amount_ratio_vs_prev_sender_tx"]) == pytest.approx(250.0 / 200.0)
        assert float(res.iloc[2]["sender_recent_inflow_count_10m"]) == 3.0
        assert float(res.iloc[2]["sender_recent_inflow_sum_10m"]) == pytest.approx(1900.0)
        assert float(res.iloc[2]["seconds_since_prev_sender_txn"]) == pytest.approx(60.0)

        # Shuffled rows + reversed arbitrary transaction_ids produce IDENTICAL features (0.0 drift)
        txs_shuf = txs.iloc[[2, 1, 0]].copy()
        txs_shuf["transaction_id"] = ["ZZZ_1", "AAA_2", "MMM_3"]
        in_shuf = inflows.iloc[[2, 0, 1]].copy()
        in_shuf["transaction_id"] = ["X_9", "X_1", "X_5"]
        res_shuf = engineer_features_v2_47_rev2(txs_shuf, inflow_df=in_shuf).loc[txs.index]
        np.testing.assert_allclose(res.to_numpy(), res_shuf.to_numpy(), atol=0.0)

        # Online single-tx parity across all 3 rows
        for i in range(3):
            on_i = engineer_single_transaction_v2_47_rev2(
                txs.iloc[i].to_dict(),
                prior_bank_history_df=txs,
                prior_depositor_inflow_df=inflows,
            )
            np.testing.assert_allclose(res.iloc[[i]].to_numpy(), on_i.to_numpy(), atol=1e-12)

    def test_missing_vs_empty_ledger_contract_isolation_and_quarantine(self, tmp_path: Any) -> None:
        """
        Verify fail-closed missing-ledger guards, explicit empty-vs-unavailable status, isolation, and 999 lock.

        Use: Guarantees missing settlement fields fail loudly by default rather than falling back to
             initiation timestamps, while allowing explicit `unavailable_cold_start` audit mode.
        How it works: Tests `ValueError` on `None` and initiation-only inflows, tests `CONFIRMED_EMPTY` vs
                      `UNAVAILABLE_MISSING_SETTLEMENT_SCHEMA` audit payloads, checks `0.0` external-bank
                      perturbation drift, and checks `PermissionError` on sealed `999`.
        Concepts: Explicit missing-vs-absent ledger contract & cross-silo privacy quarantine.
        Places used: pytest `v2_47_rev2` regression suite.
        Output: Before: sample tx & schema variants. After: contract & quarantine checks pass.
        """
        acct_map = {"VIC": "SBI", "MULE": "HDFC", "OUT": "ICICI", "EXT1": "Axis", "EXT2": "Kotak"}
        tx = pd.DataFrame([
            {
                "transaction_id": "T1",
                "timestamp": "2026-04-01 10:00:00",
                "bank_id": "HDFC",
                "sender_account_id": "MULE",
                "receiver_account_id": "OUT",
                "amount": 500.0,
                "currency": "INR",
                "transaction_type": "UPI",
                "merchant_category": "p2p_transfer",
            },
        ])
        no_settlement_inflow = pd.DataFrame([
            {
                "transaction_id": "T0",
                "timestamp": "2026-04-01 09:59:00",
                "bank_id": "SBI",
                "sender_account_id": "VIC",
                "receiver_account_id": "MULE",
                "amount": 1000.0,
                "currency": "INR",
                "transaction_type": "NEFT",
                "merchant_category": "p2p_transfer",
            },
        ])

        with pytest.raises(ValueError, match="settlement"):
            build_bank_depositor_inflow_ledger_rev2("HDFC", no_settlement_inflow, acct_map)
        with pytest.raises(ValueError, match="inflow_df"):
            engineer_features_v2_47_rev2(tx, inflow_df=None)
        with pytest.raises(ValueError, match="settlement"):
            engineer_features_v2_47_rev2(tx, inflow_df=no_settlement_inflow)

        empty_valid = pd.DataFrame(columns=["receiver_account_id", "amount", "settled_at", "settlement_status"])
        f_empty, audit_empty = engineer_features_v2_47_rev2(tx, inflow_df=empty_valid, return_ledger_audit=True)
        assert audit_empty["inflow_ledger_status"] == "CONFIRMED_EMPTY"

        f_unavail, audit_unavail = engineer_features_v2_47_rev2(
            tx,
            inflow_df=no_settlement_inflow,
            on_missing_settlement_ledger="unavailable_cold_start",
            return_ledger_audit=True,
        )
        assert audit_unavail["inflow_ledger_status"] == "UNAVAILABLE_MISSING_SETTLEMENT_SCHEMA"
        assert float(f_unavail.iloc[0]["sender_recent_inflow_sum_10m"]) == 0.0
        np.testing.assert_allclose(f_empty.to_numpy(), f_unavail.to_numpy(), atol=0.0)

        # External-bank isolation test (Axis->Kotak settled inflows perturbed 100x -> 0.0 drift on HDFC)
        full_ledg = pd.DataFrame([
            {
                "transaction_id": "IN_HDFC",
                "timestamp": "2026-04-01 09:58:00",
                "settled_at": "2026-04-01 09:59:00",
                "settlement_status": "SETTLED",
                "bank_id": "SBI",
                "sender_account_id": "VIC",
                "receiver_account_id": "MULE",
                "amount": 1000.0,
            },
            {
                "transaction_id": "IN_EXT",
                "timestamp": "2026-04-01 09:58:00",
                "settled_at": "2026-04-01 09:59:00",
                "settlement_status": "SETTLED",
                "bank_id": "Axis",
                "sender_account_id": "EXT1",
                "receiver_account_id": "EXT2",
                "amount": 5000.0,
            },
        ])
        ledg_clean = build_bank_depositor_inflow_ledger_rev2("HDFC", full_ledg, acct_map)
        assert list(ledg_clean["transaction_id"]) == ["IN_HDFC"]
        pert_ledg = full_ledg.copy()
        pert_ledg.loc[1, "amount"] = 999999.0
        f_c = engineer_features_v2_47_rev2(tx, inflow_df=ledg_clean)
        f_p = engineer_features_v2_47_rev2(tx, inflow_df=build_bank_depositor_inflow_ledger_rev2("HDFC", pert_ledg, acct_map))
        np.testing.assert_allclose(f_c.to_numpy(), f_p.to_numpy(), atol=0.0)

        # Sealed Population 999 quarantine
        with pytest.raises(PermissionError, match="sealed"):
            build_v2_47_rev2_splits_for_population(
                v1_dir=str(tmp_path),
                out_v2_dir=str(tmp_path / "out_999"),
                population_name="eval_pop_seed_999_SEALED",
                population_role="untouched_final_evaluation",
            )

    def test_v2_47_rev2_contracts_ast_hygiene_and_preservation(self) -> None:
        """
        Verify versioned contracts, frozen v1 / original v2 preservation, and AST docstrings/imports.

        Use: Enforces zero accidental mutation to frozen v1 or original v2_47 and checks code quality.
        How it works: Validates `feature_contract_v2_47_rev2.json` & `model_contract_v2_47_rev2.json`,
                      verifies `verify_v1_contracts_untouched(_ROOT)` and `FEATURE_COLUMNS` (33),
                      and AST-checks `feature_engineering_v2_rev2.py`, `build_v2_47_rev2_handoff.py`,
                      and this test file for docstrings and unused imports.
        Concepts: Non-breaking dual-candidate versioning and automated static AST verification.
        Places used: pytest `v2_47_rev2` regression suite.
        Output: Before: repo configs & modules. After: contract, integrity, and AST checks pass.
        """
        assert len(FEATURE_COLUMNS) == 33
        assert len(FEATURE_COLUMNS_V2_47_REV2) == 47
        assert len(CONTINUOUS_FEATURE_COLUMNS_V2_47_REV2) == 34
        assert len(BINARY_FEATURE_COLUMNS_V2_47_REV2) == 13
        assert FEATURE_CONTRACT_V2_REV2_VERSION == "2.1.0-candidate"
        assert verify_v1_contracts_untouched(_ROOT)["all_intact"] is True

        fc_orig = json.loads(open(os.path.join(_ROOT, "configs", "feature_contract_v2_47.json"), encoding="utf-8").read())
        fc_rev2 = json.loads(open(os.path.join(_ROOT, "configs", "feature_contract_v2_47_rev2.json"), encoding="utf-8").read())
        mc_rev2 = json.loads(open(os.path.join(_ROOT, "configs", "model_contract_v2_47_rev2.json"), encoding="utf-8").read())
        assert fc_orig["feature_contract_version"] == "2.0.0-candidate"
        assert fc_rev2["feature_contract_version"] == "2.1.0-candidate"
        assert fc_rev2["timestamp_contract"]["transaction_id_used_for_chronology"] is False
        assert fc_rev2["settlement_ledger_contract"]["initiation_timestamp_fallback_allowed"] is False
        assert fc_rev2["settlement_ledger_contract"]["simulator_settlement_fields_available"] is False
        assert fc_rev2["ordered_feature_list"] == FEATURE_COLUMNS_V2_47_REV2
        assert mc_rev2["architecture"]["input_dim"] == 47
        assert mc_rev2["architecture"]["n_parameters"] == 5185

        for rel in (
            os.path.join("src", "fraud_ml", "features", "feature_engineering_v2_rev2.py"),
            os.path.join("src", "fraud_ml", "experiments", "build_v2_47_rev2_handoff.py"),
            os.path.join("tests", "unit", "test_v2_47_rev2_candidate.py"),
        ):
            abs_p = os.path.join(_ROOT, rel)
            if not os.path.isfile(abs_p):
                continue
            tree = ast.parse(open(abs_p, "r", encoding="utf-8").read())
            assert ast.get_docstring(tree), f"Missing module docstring: {rel}"
            imported: dict[str, int] = {}
            used: set[str] = set()
            for node in ast.walk(tree):
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    assert ast.get_docstring(node), f"Missing docstring: {rel}:{node.name}"
                elif isinstance(node, ast.Import):
                    for a in node.names:
                        imported[a.asname or a.name.split(".")[0]] = node.lineno
                elif isinstance(node, ast.ImportFrom) and node.module != "__future__":
                    for a in node.names:
                        imported[a.asname or a.name] = node.lineno
                elif isinstance(node, ast.Name):
                    used.add(node.id)
            unused = [k for k in imported if k not in used]
            assert not unused, f"Unused imports in {rel}: {unused}"

    def test_live_deliverables_v2_manifest_reconstruction_and_parity(self) -> None:
        """
        Verify generated `deliverables_v2/` SHA-256 digests, DEV101/102 reconstruction, parity, and sealed 999 lock.

        Use: End-to-end validation of the packaged `deliverables_v2/` folder ready for Person 2.
        How it works: Skips if `deliverables_v2/v2_47_rev2_candidate_dev/v2_47_rev2_artifact_manifest.json` is not
                      generated yet; otherwise verifies every SHA-256 entry in `v2_47_rev2_artifact_manifest.json`
                      and `SHA256_ARTIFACT_INDEX.json`, confirms `eval_pop_seed_999_SEALED` excluded and untouched,
                      reconstructs `DEV101` `HDFC` `Val_May` features (`atol=1e-12`), checks R1 scaler and
                      `test_batch_v2_47_rev2.pt` numerical parity (`atol=1e-6`), and checks observability audit.
        Concepts: Cryptographic, causal, and numerical handoff verification for `deliverables_v2`.
        Places used: pytest `v2_47_rev2` regression suite.
        Output: Before: built `deliverables_v2/` folder. After: all manifest, reconstruction & parity checks pass.
        """
        deliv_v2 = os.path.join(_ROOT, "deliverables_v2")
        v2_cand = os.path.join(deliv_v2, "v2_47_rev2_candidate_dev")
        man_p = os.path.join(v2_cand, "v2_47_rev2_artifact_manifest.json")
        if not os.path.isfile(man_p):
            pytest.skip("deliverables_v2 handoff bundle not generated yet")

        assert not os.path.exists(os.path.join(deliv_v2, "sealed_final_evaluation"))
        eval_root = os.path.join(_ROOT, "deliverables", "sealed_final_evaluation", "eval_pop_seed_999_SEALED")
        sealed_parity = verify_sealed_lock_parity(eval_root, os.path.join(eval_root, "sealed_evaluation_lock.json"))
        assert sealed_parity["parity_passed"] is True
        assert sealed_parity["model_evaluations_run"] == 0

        man = json.loads(open(man_p, encoding="utf-8").read())
        assert man["feature_contract_version"] == "2.1.0-candidate"
        assert man["sealed_eval_touched"] is False
        assert man["sealed_eval_population_excluded"] is True
        assert man["v1_contracts_intact"]["all_intact"] is True

        for rel_p, info in man["artifacts"].items():
            abs_p = os.path.join(v2_cand, *rel_p.split("/"))
            assert os.path.isfile(abs_p), rel_p
            assert os.path.getsize(abs_p) == int(info["size_bytes"]), rel_p
            assert hashlib.sha256(open(abs_p, "rb").read()).hexdigest() == info["sha256"], rel_p

        outer_idx = json.loads(open(os.path.join(deliv_v2, "SHA256_ARTIFACT_INDEX.json"), encoding="utf-8").read())
        for rel_p, info in outer_idx["artifacts"].items():
            abs_p = os.path.join(deliv_v2, *rel_p.split("/"))
            assert os.path.isfile(abs_p), rel_p
            assert hashlib.sha256(open(abs_p, "rb").read()).hexdigest() == info["sha256"], rel_p

        dev101_v1 = os.path.join(_ROOT, "deliverables", "development_populations", "dev_pop_seed_101", "v1")
        dev101_rev2 = os.path.join(v2_cand, "dev_pop_seed_101")
        x_val_saved, y_val_saved, m_val_saved = load_bank_split(dev101_rev2, "HDFC", "val", include_test=False)
        assert list(x_val_saved.columns) == FEATURE_COLUMNS_V2_47_REV2
        assert len(x_val_saved) == len(y_val_saved) == len(m_val_saved)

        r6_manifest = os.path.join(dev101_rev2, "scenarios", "emerging_ato_axis_allbanks_v2", "round_manifests_seed_42.json")
        x_r6, y_r6, _ = load_round_bank_split(r6_manifest, dev101_rev2, bank_id="Axis", round_id="R6")
        assert list(x_r6.columns) == FEATURE_COLUMNS_V2_47_REV2 and len(x_r6) == len(y_r6) > 0

        tx_raw = pd.read_csv(os.path.join(dev101_v1, "transactions.csv"), parse_dates=["timestamp"])
        split_s, _ = assign_chronological_splits(tx_raw["timestamp"])
        hdfc_mask = (tx_raw["bank_id"] == "HDFC").to_numpy()
        hdfc_tx = tx_raw.loc[hdfc_mask].reset_index(drop=True)
        reconstructed = engineer_features_v2_47_rev2(
            hdfc_tx,
            inflow_df=tx_raw,
            on_missing_settlement_ledger="unavailable_cold_start",
        )
        hdfc_val_recon = reconstructed.loc[(split_s[hdfc_mask] == "val").to_numpy()].reset_index(drop=True)
        np.testing.assert_allclose(hdfc_val_recon.to_numpy(), x_val_saved.to_numpy(), atol=1e-12)

        prep = CausalPreprocessor.load(os.path.join(v2_cand, "preprocessor_dev101_r1_seed42.json"))
        assert prep.feature_contract_version == "2.1.0-candidate"
        assert len(prep.feature_columns) == 47
        init_m = FedShieldMLP.load_checkpoint(os.path.join(v2_cand, "initial_mlp_v2_47_rev2_seed42.pt"), map_location="cpu")
        batch = torch.load(os.path.join(v2_cand, "test_batch_v2_47_rev2.pt"), map_location="cpu", weights_only=True)
        parity_meta = json.loads(open(os.path.join(v2_cand, "parity_fixture_v2_47_rev2.json"), encoding="utf-8").read())
        init_m.eval()
        with torch.no_grad():
            logits = init_m(batch["X"])
            bce = float(nn.BCEWithLogitsLoss()(logits, batch["y"]).item())
            bce_pw50 = float(nn.BCEWithLogitsLoss(pos_weight=torch.tensor([50.0]))(logits, batch["y"]).item())
        np.testing.assert_allclose(logits.numpy(), batch["sample_logits"].numpy(), atol=1e-6)
        assert bce == pytest.approx(float(parity_meta["expected_initial_bce_loss"]), abs=1e-6)
        assert bce_pw50 == pytest.approx(float(parity_meta["expected_weighted_bce_loss_pw50"]), abs=1e-6)

        obs_audit = json.loads(open(os.path.join(v2_cand, "decision_time_observability_audit_rev2.json"), encoding="utf-8").read())
        assert obs_audit["simulator_provides_settlement_timestamps"] is False
        assert obs_audit["cross_bank_initiation_fallback_disabled"] is True
        assert obs_audit["external_sender_ledger_accessed"] is False
