"""
test_stage2_features_and_splits.py — Unit and integration tests for FedShield Stage 2.

What this file does:
    Tests feature engineering correctness, causal time-safety, Welford z-score
    math, sliding window eviction, single-transaction CPU inference parity (including
    mixed timezones, self-ID exclusion, null categoricals, and equal-timestamp ties),
    CausalPreprocessor federated scaling equivalence, split test-guard, label frame
    structural binding, and dataset_v2 validation end-to-end.

Overall design:
    Synthetic micro-fixtures for exact analytical verification, isolated tmp_path
    dataset_v2 validation negative tests, plus dataset_v2 integration checks.

Elements:
    _sample_df() -> pd.DataFrame
    TestFeatureEngineeringUnit, TestCausalPreprocessor, TestDatasetV2AndSplits,
    TestConfigurableExposureAndMultiPopulation.

Final output:
    pytest verification of Stage 2 pipeline, configurable exposure matrix, and handoff contracts.
"""

import json
import os
import numpy as np
import pandas as pd
import pytest

from src.fraud_ml.data.build_dataset_v2 import (
    build_dataset_v2,
    build_label_frame,
    main as build_v2_main,
)
from src.fraud_ml.data.preprocessing import CausalPreprocessor
from src.fraud_ml.data.splits import (
    EMERGING_RECIPIENT_BANKS,
    EMERGING_SOURCE_BANK,
    EMERGING_TARGET_PATTERN,
    build_bank_exposure_matrix,
    load_bank_split,
    load_centralized_split,
    normalize_source_banks,
    normalize_target_patterns,
)
from src.fraud_ml.data.validate_v2 import main as validate_v2_main, validate_dataset_v2
from src.fraud_ml.features import (
    FEATURE_COLUMNS,
    FEATURE_CONTRACT_VERSION,
    engineer_features,
    engineer_single_transaction,
)

_ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
V1_DIR = os.path.join(_ROOT, "data", "versions", "dataset_v1")
V2_DIR = os.path.join(_ROOT, "data", "versions", "dataset_v2")


def _sample_df() -> pd.DataFrame:
    """
    Create a small multi-transaction chronological fixture for analytical checks.

    Use:
        Shared deterministic synthetic fixture for testing causal Welford, sliding
        window eviction, beneficiary tracking, and preprocessor equivalence.
    How it works:
        Constructs a 5-row DataFrame spanning 10:00..11:40 with known amounts and peers.
    Concepts:
        Analytical ground-truth micro-fixture.
    Places used:
        TestFeatureEngineeringUnit, TestCausalPreprocessor.
    Output:
        Before: none. After: 5-row scoring-time DataFrame.
    """
    return pd.DataFrame([
        {
            "transaction_id": "TXN_00000000_00000001",
            "timestamp": "2026-02-01 10:00:00",
            "sender_account_id": "SBI_000001",
            "receiver_account_id": "HDFC_000001",
            "amount": 100.0,
            "transaction_type": "UPI",
            "merchant_category": "p2p_transfer",
        },
        {
            "transaction_id": "TXN_00000001_00000002",
            "timestamp": "2026-02-01 10:10:00",
            "sender_account_id": "SBI_000001",
            "receiver_account_id": "ICICI_000001",
            "amount": 200.0,
            "transaction_type": "IMPS",
            "merchant_category": "retail_merchant",
        },
        {
            "transaction_id": "TXN_00000002_00000003",
            "timestamp": "2026-02-01 10:20:00",
            "sender_account_id": "SBI_000001",
            "receiver_account_id": "HDFC_000001",
            "amount": 300.0,
            "transaction_type": "UPI",
            "merchant_category": "p2p_transfer",
        },
        {
            "transaction_id": "TXN_00000003_00000004",
            "timestamp": "2026-02-01 11:30:00",
            "sender_account_id": "SBI_000001",
            "receiver_account_id": "AXIS_000001",
            "amount": 500.0,
            "transaction_type": "NEFT",
            "merchant_category": "utilities_bills",
        },
        {
            "transaction_id": "TXN_00000004_00000005",
            "timestamp": "2026-02-01 11:40:00",
            "sender_account_id": "HDFC_000099",
            "receiver_account_id": "AXIS_000001",
            "amount": 150.0,
            "transaction_type": "credit_card",
            "merchant_category": "ecommerce",
        },
    ])


class TestFeatureEngineeringUnit:
    """
    Analytical & time-safety unit tests for engineer_features and engineer_single_transaction.

    Use:
        Verifies feature contract ordering, Welford online math, sliding windows,
        future-mutation invariance, timezone normalization, self-ID exclusion, and tie ordering.
    What this class contains:
        Unit tests covering batch feature engineering and single-transaction inference parity.
    Technologies used and why:
        numpy.testing.assert_allclose + pytest.raises for strict numerical and validation checks.
    Key design and overall design:
        Isolates every causal edge case on small analytical DataFrames.
    """

    def test_contract_dimensions_and_order(self):
        """
        Verify frozen 33-feature contract metadata and leakage exclusions.

        Use: Guards FEATURE_COLUMNS count, version string, and excluded metadata names.
        How it works: Checks FEATURE_CONTRACT_VERSION, length 33, and excluded fields.
        Concepts: Frozen feature contract v1.0.0.
        Places used: pytest Stage 2 suite.
        Output: Before: module constants. After: contract assertions.
        """
        assert FEATURE_CONTRACT_VERSION == "1.0.0"
        assert len(FEATURE_COLUMNS) == 33
        assert "bank_id" not in FEATURE_COLUMNS
        assert "label" not in FEATURE_COLUMNS

    def test_welford_windows_and_beneficiary_logic(self):
        """
        Verify exact analytical Welford stats, 1h/24h sliding windows, and is_new_beneficiary.

        Use: Confirms zero off-by-one or window-eviction defects.
        How it works: Evaluates engineer_features(_sample_df()) against hand-calculated values.
        Concepts: Welford online variance, sliding window eviction, beneficiary memory.
        Places used: pytest Stage 2 suite.
        Output: Before: 5-row fixture. After: exact analytical feature assertions.
        """
        df = _sample_df()
        feats = engineer_features(df)
        assert list(feats.columns) == FEATURE_COLUMNS

        r0 = feats.iloc[0]
        assert r0["sender_prior_tx_count"] == 0.0
        assert r0["amount_zscore_vs_sender_history"] == 0.0
        assert r0["amount_ratio_vs_sender_mean"] == 1.0
        assert r0["seconds_since_prev_sender_txn"] == 2592000.0
        assert r0["is_new_beneficiary"] == 1.0
        assert r0["tx_type_UPI"] == 1.0
        assert r0["mcat_p2p_transfer"] == 1.0

        r2 = feats.iloc[2]
        assert r2["sender_prior_tx_count"] == 2.0
        assert r2["amount_zscore_vs_sender_history"] == 0.0
        assert pytest.approx(r2["amount_ratio_vs_sender_mean"], rel=1e-9) == 300.0 / 150.0
        assert r2["seconds_since_prev_sender_txn"] == 600.0
        assert r2["sender_txn_count_1h"] == 2.0
        assert r2["sender_amount_sum_1h"] == 300.0
        assert r2["sender_distinct_receivers_1h"] == 2.0
        assert r2["is_new_beneficiary"] == 0.0

        r3 = feats.iloc[3]
        assert r3["sender_prior_tx_count"] == 3.0
        assert pytest.approx(r3["amount_zscore_vs_sender_history"], rel=1e-9) == 3.0
        assert r3["sender_txn_count_1h"] == 0.0
        assert r3["sender_txn_count_24h"] == 3.0
        assert r3["sender_amount_sum_24h"] == 600.0

        r4 = feats.iloc[4]
        assert r4["receiver_fan_in_count_1h"] == 1.0
        assert r4["receiver_amount_sum_1h"] == 500.0

    def test_future_mutation_invariance_and_unsorted_input(self):
        """
        Verify row order invariance and zero leakage from future transactions.

        Use: Proves features at t depend strictly on timestamps <= t.
        How it works: Shuffles input rows and mutates rows >= 3, asserting rows 0..2 match identically.
        Concepts: Causal invariance under permutation and future mutation.
        Places used: pytest Stage 2 suite.
        Output: Before: _sample_df(). After: 1e-12 numerical parity assertions.
        """
        df = _sample_df()
        shuffled = df.sample(frac=1.0, random_state=7)
        feats_orig = engineer_features(df)
        feats_shuf = engineer_features(shuffled).loc[df.index]
        np.testing.assert_allclose(feats_orig.to_numpy(), feats_shuf.to_numpy(), atol=1e-12)

        df_fut = df.copy()
        df_fut.loc[3:, "amount"] = 999999.0
        feats_fut = engineer_features(df_fut)
        np.testing.assert_allclose(feats_orig.iloc[:3].to_numpy(), feats_fut.iloc[:3].to_numpy(), atol=1e-12)

    def test_single_transaction_parity_and_future_history_filter(self):
        """
        Verify single-transaction scoring filters future history and matches batch output.

        Use: Confirms train-serving parity for Person 3 live inference.
        How it works: Passes full df (including future rows 3 & 4) as prior_history_df
                      while scoring row 2, verifying exact match with batch_feats.iloc[2].
        Concepts: Train-inference parity and future-history quarantine.
        Places used: pytest Stage 2 suite.
        Output: Before: _sample_df(). After: 1e-12 parity assertion.
        """
        df = _sample_df()
        batch_feats = engineer_features(df)
        tx = df.iloc[2].to_dict()
        single_feats = engineer_single_transaction(tx, prior_history_df=df.iloc[[0, 1, 3, 4]])
        np.testing.assert_allclose(single_feats.iloc[0].to_numpy(), batch_feats.iloc[2].to_numpy(), atol=1e-12)

    def test_single_transaction_tz_mix_self_id_and_equal_ts_tie(self):
        """
        Verify UTC timezone normalization, self-ID deduplication, and equal-timestamp tie ordering.

        Use: Protects live API scoring when DB rows share tx IDs, arrive with UTC+05:30
             offsets alongside naive DB history, or tie timestamps with 'API_0001'.
        How it works:
            1. Scores tx at '2026-02-01 15:30:00+05:30' (= 10:00:00 UTC) against naive
               history at '09:00:00' and future '10:30:00', verifying hour_sin/cos reflect
               10:00 UTC and only '09:00:00' counts.
            2. Includes tx itself inside prior_history_df and confirms zero double-counting.
            3. Scores tx with transaction_id='API_0001' against ID-less history at equal
               timestamp and verifies history still precedes tx (sender_prior_tx_count == 1).
        Concepts: Timezone canonicalization, idempotent DB lookup, deterministic tie breaking.
        Places used: pytest Stage 2 suite.
        Output: Before: mixed-TZ & tie payloads. After: exact UTC & count assertions.
        """
        df = _sample_df()
        batch_feats = engineer_features(df)

        # 1. Mixed TZ: +05:30 payload at 15:30+05:30 == 10:00 UTC
        hist_naive = pd.DataFrame([
            {
                "timestamp": "2026-02-01 09:00:00",
                "sender_account_id": "SBI_000001",
                "receiver_account_id": "HDFC_000001",
                "amount": 100.0,
                "transaction_type": "UPI",
                "merchant_category": "p2p_transfer",
            },
            {
                "timestamp": "2026-02-01 10:30:00",  # strictly future relative to 10:00 UTC
                "sender_account_id": "SBI_000001",
                "receiver_account_id": "ICICI_000001",
                "amount": 900.0,
                "transaction_type": "UPI",
                "merchant_category": "p2p_transfer",
            },
        ])
        tx_ist = {
            "timestamp": "2026-02-01 15:30:00+05:30",
            "sender_account_id": "SBI_000001",
            "receiver_account_id": "HDFC_000001",
            "amount": 250.0,
            "transaction_type": "UPI",
            "merchant_category": "p2p_transfer",
        }
        f_ist = engineer_single_transaction(tx_ist, prior_history_df=hist_naive).iloc[0]
        assert f_ist["sender_prior_tx_count"] == 1.0
        assert f_ist["seconds_since_prev_sender_txn"] == 3600.0
        assert pytest.approx(f_ist["hour_sin"], abs=1e-12) == np.sin(10.0 * 2.0 * np.pi / 24.0)
        assert pytest.approx(f_ist["hour_cos"], abs=1e-12) == np.cos(10.0 * 2.0 * np.pi / 24.0)

        # Verify batch engineer_features matches UTC hour extraction too
        batch_mixed = engineer_features(pd.DataFrame([tx_ist]))
        assert pytest.approx(batch_mixed.iloc[0]["hour_sin"], abs=1e-12) == np.sin(10.0 * 2.0 * np.pi / 24.0)

        # 2. Self-ID exclusion when DB already contains tx itself
        tx_row2 = df.iloc[2].to_dict()
        f_self = engineer_single_transaction(tx_row2, prior_history_df=df)
        np.testing.assert_allclose(f_self.iloc[0].to_numpy(), batch_feats.iloc[2].to_numpy(), atol=1e-12)

        # 3. Equal-timestamp tie with 'API_0001' (< 'HIST_' in ASCII) & ID-less prior_history_df
        hist_no_id = pd.DataFrame([{
            "timestamp": "2026-02-01 10:00:00",
            "sender_account_id": "SBI_000001",
            "receiver_account_id": "HDFC_000001",
            "amount": 100.0,
            "transaction_type": "UPI",
            "merchant_category": "p2p_transfer",
        }])
        tx_api = {
            "transaction_id": "API_0001",
            "timestamp": "2026-02-01 10:00:00",
            "sender_account_id": "SBI_000001",
            "receiver_account_id": "HDFC_000001",
            "amount": 200.0,
            "transaction_type": "UPI",
            "merchant_category": "p2p_transfer",
        }
        f_tie = engineer_single_transaction(tx_api, prior_history_df=hist_no_id).iloc[0]
        assert f_tie["sender_prior_tx_count"] == 1.0
        assert f_tie["is_new_beneficiary"] == 0.0

    def test_invalid_inputs_fail_safely(self):
        """
        Verify missing columns, non-positive amounts, and null categoricals raise ValueError.

        Use: Prevents silent zero-vector corruption on malformed payloads.
        How it works: Tests dropped amount, negative amount, null transaction_type,
                      and null merchant_category on batch and single-tx entry points.
        Concepts: Fail-fast schema validation.
        Places used: pytest Stage 2 suite.
        Output: Before: malformed inputs. After: ValueError assertions.
        """
        df = _sample_df()
        with pytest.raises(ValueError):
            engineer_features(df.drop(columns=["amount"]))
        bad_amt = df.copy()
        bad_amt.loc[0, "amount"] = -5.0
        with pytest.raises(ValueError):
            engineer_features(bad_amt)

        bad_type = df.copy()
        bad_type.loc[1, "transaction_type"] = None
        with pytest.raises(ValueError):
            engineer_features(bad_type)

        bad_cat = df.copy()
        bad_cat.loc[2, "merchant_category"] = np.nan
        with pytest.raises(ValueError):
            engineer_features(bad_cat)

        bad_tx = df.iloc[0].to_dict()
        bad_tx["transaction_type"] = None
        with pytest.raises(ValueError):
            engineer_single_transaction(bad_tx, prior_history_df=None)


class TestCausalPreprocessor:
    """
    Scaling isolation, federated stats equivalence, and JSON persistence tests.

    Use:
        Validates CausalPreprocessor exact pooled-vs-federated parity and JSON round-trips.
    What this class contains:
        Federated sufficient-statistics equivalence and save/load tests.
    Technologies used and why:
        CausalPreprocessor with tmp_path JSON serialization.
    Key design and overall design:
        Verifies 1e-12 numerical agreement without raw data sharing.
    """

    def test_federated_stats_equivalence_and_json_roundtrip(self, tmp_path):
        """
        Verify federated (count, sum, sum_sq) matches pooled .fit() and survives JSON save/load.

        Use: Guarantees Person 2's federated scaler matches pooled scaling identically.
        How it works: Splits features into 2 silos, aggregates via from_federated_stats,
                      compares mean_/scale_ against pooled fit, and tests JSON round-trip.
        Concepts: Decentralized sufficient-statistics equivalence.
        Places used: pytest Stage 2 suite.
        Output: Before: sample features. After: 1e-12/1e-7 parity assertions.
        """
        feats = engineer_features(_sample_df())
        pooled = CausalPreprocessor().fit(feats)
        s1 = CausalPreprocessor.compute_local_stats(feats.iloc[:2])
        s2 = CausalPreprocessor.compute_local_stats(feats.iloc[2:])
        fed = CausalPreprocessor.from_federated_stats([s1, s2])

        np.testing.assert_allclose(pooled.mean_, fed.mean_, atol=1e-12)
        np.testing.assert_allclose(pooled.scale_, fed.scale_, atol=1e-12)

        save_path = str(tmp_path / "prep.json")
        fed.save(save_path)
        reloaded = CausalPreprocessor.load(save_path)
        np.testing.assert_allclose(fed.transform(feats), reloaded.transform(feats), atol=1e-7)


class TestDatasetV2AndSplits:
    """
    Integration and unit checks on dataset_v2 splits, guards, labels, and validation.

    Use:
        Enforces held-out test lockout, build_label_frame integrity, validate_dataset_v2
        leakage assertions, and Person 3 parity fixtures.
    What this class contains:
        Held-out test guard, label builder check, validate_v2 negative test, and live v2 audit.
    Technologies used and why:
        load_bank_split, load_centralized_split, build_label_frame, validate_dataset_v2.
    Key design and overall design:
        Uses tmp_path fixtures for negative validation tests so live dataset_v2 stays untouched.
    """

    def test_heldout_test_guard(self):
        """
        Verify load_bank_split and load_centralized_split block 'test' unless include_test=True.

        Use: Prevents accidental test evaluation during Stage 3-5 training/tuning.
        How it works: Calls both loaders with split='test' and asserts PermissionError.
        Concepts: Programmatic held-out test lockout.
        Places used: pytest Stage 2 suite.
        Output: Before: V2_DIR splits. After: PermissionError assertions.
        """
        if not os.path.exists(os.path.join(V2_DIR, "manifest.json")):
            pytest.skip("dataset_v2 not built yet.")
        with pytest.raises(PermissionError):
            load_bank_split(V2_DIR, "Axis", "test")
        with pytest.raises(PermissionError):
            load_centralized_split(V2_DIR, "test")

    def test_build_label_frame_validation_and_mapping(self):
        """
        Verify build_label_frame parses multi-label pattern tags and rejects mismatched lists.

        Use: Ensures pattern names bind strictly to their pattern_taxonomy multi_label_column.
        How it works: Tests pipe-delimited tags, fraud_type fallback, and mismatched list lengths.
        Concepts: Dual binary + multi-label schema consistency.
        Places used: pytest Stage 2 suite.
        Output: Before: mini metadata DF. After: exact target DataFrame and ValueError checks.
        """
        meta = pd.DataFrame([
            {"transaction_id": "T1", "label": 0, "fraud_type": None, "pattern_tags": None},
            {"transaction_id": "T2", "label": 1, "fraud_type": "possible_account_takeover", "pattern_tags": "possible_account_takeover|abnormal_spending"},
        ])
        y = build_label_frame(
            meta,
            ["abnormal_spending", "possible_account_takeover"],
            ["y_pat_abnormal_spending", "y_pat_possible_account_takeover"],
        )
        assert y["label"].tolist() == [0, 1]
        assert y["y_pat_abnormal_spending"].tolist() == [0, 1]
        assert y["y_pat_possible_account_takeover"].tolist() == [0, 1]

        with pytest.raises(ValueError):
            build_label_frame(meta, ["abnormal_spending"], ["y_a", "y_b"])

    def test_validate_dataset_v2_and_p3_feature_parity(self, tmp_path):
        """
        Verify validate_dataset_v2 passes with zero leakage and produces dynamic report status.

        Use: Gates Stage 2 data quality, zero campaign/pair reuse, and P3 parity features.
        How it works: Runs validate_dataset_v2 writing report to tmp_path, asserts zero
                      cross-split campaigns/pairs and zero FAIL lines, and checks P3 JSON.
        Concepts: End-to-end Stage 2 leakage & contract audit.
        Places used: pytest Stage 2 suite.
        Output: Before: V1_DIR and V2_DIR. After: audit assertions and report check.
        """
        if not os.path.exists(os.path.join(V2_DIR, "manifest.json")):
            pytest.skip("dataset_v2 not built yet.")
        report_file = tmp_path / "val_report.md"
        res = validate_dataset_v2(V1_DIR, V2_DIR, report_path=str(report_file))
        assert res["cross_split_campaigns"] == 0
        assert res["cross_split_fraud_pairs"] == 0
        assert res["causality_max_diff"] == 0.0
        assert res["scaler_max_diff"] < 1e-9

        report_txt = report_file.read_text(encoding="utf-8")
        assert "| PASS |" in report_txt
        assert "| FAIL |" not in report_txt

        with open(os.path.join(V2_DIR, "handoffs", "sample_features_p3.json"), "r", encoding="utf-8") as fh:
            p3_samples = json.load(fh)
        assert len(p3_samples) == 20
        for item in p3_samples:
            assert len(item["bank_local_features_ordered"]) == 33

    def test_build_and_validate_v2_negative_guards_in_tmp(self, tmp_path):
        """
        Verify build_dataset_v2 + validate_dataset_v2 end-to-end in tmp_path and negative guards.

        Use: Confirms validate_v2 fails loudly on cross-split fraud pair reuse and tagged genuine rows.
        How it works: Builds a minimal valid dataset_v1 in tmp_path, runs build_dataset_v2 +
                      validate_dataset_v2 cleanly, then injects a repeated fraud pair across splits
                      and a tagged genuine row to verify AssertionError enforcement.
        Concepts: Isolated end-to-end Stage 2 regression verification without mutating live data/.
        Places used: pytest Stage 2 suite.
        Output: Before: empty tmp_path. After: clean pass + expected AssertionError checks.
        """
        v1 = tmp_path / "v1"
        v2 = tmp_path / "v2"
        v1.mkdir()
        tx_rows = [
            ("TXN_00000001_00000001", "2026-01-10 10:00:00", "SBI", "SBI_000001", "HDFC_000001", 500.0, "INR", "UPI", "p2p_transfer", 0, None, None, None),
            ("TXN_00000002_00000002", "2026-02-10 10:00:00", "HDFC", "HDFC_000001", "SBI_000001", 800.0, "INR", "NEFT", "retail_merchant", 1, "abnormal_spending", "abnormal_spending", "CMP_1"),
            ("TXN_00000003_00000003", "2026-05-10 10:00:00", "SBI", "SBI_000002", "HDFC_000002", 600.0, "INR", "UPI", "p2p_transfer", 0, None, None, None),
            ("TXN_00000004_00000004", "2026-05-11 10:00:00", "HDFC", "HDFC_000002", "SBI_000002", 900.0, "INR", "IMPS", "retail_merchant", 1, "rapid_burst", "rapid_burst", "CMP_2"),
            ("TXN_00000005_00000005", "2026-06-10 10:00:00", "SBI", "SBI_000003", "HDFC_000003", 700.0, "INR", "UPI", "p2p_transfer", 0, None, None, None),
            ("TXN_00000006_00000006", "2026-06-11 10:00:00", "HDFC", "HDFC_000003", "SBI_000003", 950.0, "INR", "UPI", "ecommerce", 1, "possible_account_takeover", "possible_account_takeover", "CMP_3"),
        ]
        cols = [
            "transaction_id", "timestamp", "bank_id", "sender_account_id", "receiver_account_id",
            "amount", "currency", "transaction_type", "merchant_category",
            "label", "fraud_type", "pattern_tags", "campaign_id",
        ]
        full_df = pd.DataFrame(tx_rows, columns=cols)
        full_df[["transaction_id", "timestamp", "bank_id", "sender_account_id", "receiver_account_id", "amount", "currency", "transaction_type", "merchant_category"]].to_csv(v1 / "transactions.csv", index=False)
        full_df[["transaction_id", "label", "fraud_type", "pattern_tags", "campaign_id"]].to_csv(v1 / "evaluation_metadata.csv", index=False)
        (v1 / "sample_p3_requests.json").write_text(json.dumps([
            {
                "example_category": "genuine_daytime",
                "payload": {
                    "transaction_id": "TXN_00000001_00000001",
                    "timestamp": "2026-01-10 10:00:00",
                    "bank_id": "SBI",
                    "sender_account_id": "SBI_000001",
                    "receiver_account_id": "HDFC_000001",
                    "amount": 500.0,
                    "currency": "INR",
                    "transaction_type": "UPI",
                    "merchant_category": "p2p_transfer",
                },
            }
        ]), encoding="utf-8")

        label_cfg = os.path.join(_ROOT, "configs", "label_mapping_v1.json")
        exp_out = str(tmp_path / "exp.json")
        build_dataset_v2(v1_dir=str(v1), v2_dir=str(v2), label_cfg_path=label_cfg, exposure_cfg_path=exp_out)
        res = validate_dataset_v2(v1_dir=str(v1), v2_dir=str(v2), report_path=str(tmp_path / "rep.md"))
        assert res["cross_split_fraud_pairs"] == 0

        # Negative test 1: genuine row carrying y_pat_* tag must fail
        val_lbl_path = v2 / "centralized" / "val_labels.parquet"
        val_lbl = pd.read_parquet(val_lbl_path)
        orig_lbl = val_lbl.copy()
        val_lbl.loc[val_lbl["label"] == 0, "y_pat_rapid_burst"] = 1
        val_lbl.to_parquet(val_lbl_path, index=False)
        with pytest.raises(AssertionError, match="genuine rows carry pattern tags"):
            validate_dataset_v2(v1_dir=str(v1), v2_dir=str(v2), report_path=str(tmp_path / "rep2.md"))
        orig_lbl.to_parquet(val_lbl_path, index=False)

        # Negative test 2: fraud actor-pair repeated across splits must fail
        val_meta_path = v2 / "centralized" / "val_metadata.parquet"
        val_meta = pd.read_parquet(val_meta_path)
        val_meta.loc[val_meta["campaign_id"].notna(), "sender_account_id"] = "HDFC_000001"
        val_meta.loc[val_meta["campaign_id"].notna(), "receiver_account_id"] = "SBI_000001"
        val_meta.to_parquet(val_meta_path, index=False)
        with pytest.raises(AssertionError, match="fraud pairs repeated across splits"):
            validate_dataset_v2(v1_dir=str(v1), v2_dir=str(v2), report_path=str(tmp_path / "rep3.md"))


class TestConfigurableExposureAndMultiPopulation:
    """
    Unit and CLI tests for configurable source_banks, target_pattern, and population metadata.

    Use:
        Verifies splits.normalize_source_banks, splits.normalize_target_patterns,
        single non-Axis and multi-source build_bank_exposure_matrix, build_dataset_v2 CLI
        metadata recording, and validate_v2 --skip-report with tagged account IDs.
    What this class contains:
        Normalization validation tests, configurable exposure matrix tests, and
        tagged-population CLI build + validate round-trip tests in tmp_path.
    Technologies used and why:
        pytest, pandas, splits helpers, build_dataset_v2.main, validate_v2.main.
    Key design and overall design:
        Uses isolated synthetic metadata frames and tmp_path directories without touching
        canonical configs/bank_exposure_matrix_v1.json or data/versions/dataset_v2/.
    """

    def test_normalize_source_banks_and_target_patterns(self):
        """
        Verify source-bank and target-pattern normalizers handle None, strings, sequences, and errors.

        Use: Guards order preservation, deduplication, and invalid/empty input rejections.
        How it works: Tests None fallback, comma-separated strings, list inputs, and invalid
                      cases raising ValueError across both normalization helpers.
        Concepts: Defensive protocol specification parsing.
        Places used: pytest Stage 2 suite.
        Output: Before: raw bank/pattern specs. After: normalized tuple and ValueError assertions.
        """
        banks = ["Axis", "HDFC", "ICICI", "Kotak", "SBI"]
        patterns = ["abnormal_spending", "rapid_burst", "possible_account_takeover", "fan_out"]

        assert normalize_source_banks(None, banks) == (
            (EMERGING_SOURCE_BANK,),
            tuple(EMERGING_RECIPIENT_BANKS),
        )
        assert normalize_source_banks("SBI", banks) == (
            ("SBI",),
            ("Axis", "HDFC", "ICICI", "Kotak"),
        )
        assert normalize_source_banks("Axis, HDFC, Axis", banks) == (
            ("Axis", "HDFC"),
            ("ICICI", "Kotak", "SBI"),
        )
        assert normalize_source_banks(["Kotak", "SBI"], banks) == (
            ("Kotak", "SBI"),
            ("Axis", "HDFC", "ICICI"),
        )

        with pytest.raises(ValueError, match="Unknown source bank"):
            normalize_source_banks("NOPE", banks)
        with pytest.raises(ValueError, match="cannot be empty"):
            normalize_source_banks(" , ", banks)
        with pytest.raises(ValueError, match="At least one recipient bank"):
            normalize_source_banks(banks, banks)

        assert normalize_target_patterns(EMERGING_TARGET_PATTERN, patterns) == (
            EMERGING_TARGET_PATTERN,
            (EMERGING_TARGET_PATTERN,),
        )
        assert normalize_target_patterns(["rapid_burst", "fan_out", "rapid_burst"], patterns) == (
            "rapid_burst,fan_out",
            ("rapid_burst", "fan_out"),
        )
        with pytest.raises(ValueError, match="Unknown target pattern"):
            normalize_target_patterns("bad_pattern", patterns)
        with pytest.raises(ValueError, match="cannot be empty"):
            normalize_target_patterns("", patterns)

    def test_build_bank_exposure_matrix_non_axis_and_multi_source(self):
        """
        Verify build_bank_exposure_matrix supports any target_pattern and 1+ source_banks.

        Use: Ensures Stage 4 exposure matrices generalize cleanly beyond Axis/ATO.
        How it works: Builds a multi-bank, multi-phase metadata DataFrame and tests both
                      single non-Axis source ('SBI', 'rapid_burst') and multi-source
                      (['Axis', 'HDFC'], 'rapid_burst') protocols.
        Concepts: Dynamic single-source and multi-source exposure matrix generation.
        Places used: pytest Stage 2 suite.
        Output: Before: synthetic df_meta. After: policy, counts, and rationale assertions.
        """
        banks = ["Axis", "HDFC", "ICICI", "Kotak", "SBI"]
        patterns = ["abnormal_spending", "rapid_burst", "possible_account_takeover"]
        rows = []
        for idx, bank in enumerate(banks):
            for phase in ["T0_JanFeb", "T1_MarApr", "Val_May", "Test_Jun"]:
                rows.append({"bank_id": bank, "phase": phase, "label": 0, "fraud_type": None})
                rows.append({"bank_id": bank, "phase": phase, "label": 1, "fraud_type": "abnormal_spending"})
                n_rb = (idx + 1) if phase == "Test_Jun" else 2
                for _ in range(n_rb):
                    rows.append({"bank_id": bank, "phase": phase, "label": 1, "fraud_type": "rapid_burst"})
        df_meta = pd.DataFrame(rows)

        # Single non-Axis source bank with rapid_burst
        m_single = build_bank_exposure_matrix(
            df_meta, banks, patterns, target_pattern="rapid_burst", source_banks="SBI",
        )
        ep_s = m_single["emerging_protocol"]
        assert ep_s["target_pattern"] == "rapid_burst"
        assert ep_s["source_bank"] == "SBI"
        assert ep_s["source_banks"] == ["SBI"]
        assert ep_s["recipient_banks_zero_initial_exposure"] == ["Axis", "HDFC", "ICICI", "Kotak"]
        assert "rapid_burst" in ep_s["rationale"] and "1-4" in ep_s["rationale"]
        assert m_single["bank_exposure_policy"]["SBI"]["role"] == "source_bank"
        assert m_single["bank_exposure_policy"]["SBI"]["t1_emerging_confirmed_count"] == 2
        assert "rapid_burst" in m_single["bank_exposure_policy"]["SBI"]["t1_mar_apr_allowed_patterns"]
        assert m_single["bank_exposure_policy"]["Axis"]["role"] == "recipient_bank"
        assert m_single["bank_exposure_policy"]["Axis"]["t1_emerging_confirmed_count"] == 0
        assert "rapid_burst" not in m_single["bank_exposure_policy"]["Axis"]["t1_mar_apr_allowed_patterns"]

        # Multi-source protocol
        m_multi = build_bank_exposure_matrix(
            df_meta, banks, patterns, target_pattern="rapid_burst", source_banks=["Axis", "HDFC"],
        )
        ep_m = m_multi["emerging_protocol"]
        assert ep_m["source_bank"] == "Axis,HDFC"
        assert ep_m["source_banks"] == ["Axis", "HDFC"]
        assert ep_m["recipient_banks_zero_initial_exposure"] == ["ICICI", "Kotak", "SBI"]
        assert "3-5" in ep_m["rationale"]
        for src_b in ("Axis", "HDFC"):
            assert m_multi["bank_exposure_policy"][src_b]["role"] == "source_bank"
            assert m_multi["bank_exposure_policy"][src_b]["t1_emerging_confirmed_count"] == 2
        for rec_b in ("ICICI", "Kotak", "SBI"):
            assert m_multi["bank_exposure_policy"][rec_b]["role"] == "recipient_bank"
            assert m_multi["bank_exposure_policy"][rec_b]["t1_emerging_confirmed_count"] == 0

    def test_build_v2_cli_and_validate_tagged_population_in_tmp(self, tmp_path):
        """
        Verify build_dataset_v2 CLI flags and validate_v2 with DEV101 account IDs and skip_report.

        Use: Confirms --source-banks, --target-pattern, --dataset-version, --population-role,
             and validate_v2 --skip-report work cleanly with prefixed DEV101_* IDs without
             modifying canonical configs/bank_exposure_matrix_v1.json.
        How it works: Creates a DEV101-tagged v1 directory with manifest.json in tmp_path,
                      runs build_v2_main([...]) and validate_v2_main([..., '--skip-report']),
                      and verifies manifests, exposure matrix, and zero report creation.
        Concepts: End-to-end configurable Stage 2 CLI & prefix-agnostic validation.
        Places used: pytest Stage 2 suite.
        Output: Before: tagged synthetic v1 in tmp_path. After: validated v2 manifests & audit checks.
        """
        v1 = tmp_path / "dev101_v1"
        v2 = tmp_path / "dev101_v2"
        v1.mkdir()
        tx_rows = [
            ("TXN_00000001_00000001", "2026-01-10 10:00:00", "SBI", "DEV101_SBI_000001", "DEV101_HDFC_000001", 500.0, "INR", "UPI", "p2p_transfer", 0, None, None, None),
            ("TXN_00000002_00000002", "2026-03-10 10:00:00", "HDFC", "DEV101_HDFC_000001", "DEV101_SBI_000001", 800.0, "INR", "NEFT", "retail_merchant", 1, "rapid_burst", "rapid_burst", "CMP_1_DEV101"),
            ("TXN_00000003_00000003", "2026-05-10 10:00:00", "SBI", "DEV101_SBI_000002", "DEV101_HDFC_000002", 600.0, "INR", "UPI", "p2p_transfer", 0, None, None, None),
            ("TXN_00000004_00000004", "2026-05-11 10:00:00", "ICICI", "DEV101_ICICI_000001", "DEV101_SBI_000002", 900.0, "INR", "IMPS", "retail_merchant", 1, "rapid_burst", "rapid_burst", "CMP_2_DEV101"),
            ("TXN_00000005_00000005", "2026-06-10 10:00:00", "SBI", "DEV101_SBI_000003", "DEV101_HDFC_000003", 700.0, "INR", "UPI", "p2p_transfer", 0, None, None, None),
            ("TXN_00000006_00000006", "2026-06-11 10:00:00", "ICICI", "DEV101_ICICI_000002", "DEV101_SBI_000003", 950.0, "INR", "UPI", "ecommerce", 1, "possible_account_takeover", "possible_account_takeover", "CMP_3_DEV101"),
        ]
        cols = [
            "transaction_id", "timestamp", "bank_id", "sender_account_id", "receiver_account_id",
            "amount", "currency", "transaction_type", "merchant_category",
            "label", "fraud_type", "pattern_tags", "campaign_id",
        ]
        full_df = pd.DataFrame(tx_rows, columns=cols)
        full_df[["transaction_id", "timestamp", "bank_id", "sender_account_id", "receiver_account_id", "amount", "currency", "transaction_type", "merchant_category"]].to_csv(v1 / "transactions.csv", index=False)
        full_df[["transaction_id", "label", "fraud_type", "pattern_tags", "campaign_id"]].to_csv(v1 / "evaluation_metadata.csv", index=False)
        (v1 / "manifest.json").write_text(json.dumps({
            "dataset_version": "dataset_research_v1",
            "population_tag": "DEV101",
            "population_role": "dev",
        }), encoding="utf-8")
        (v1 / "sample_p3_requests.json").write_text(json.dumps([{
            "example_category": "genuine_daytime",
            "payload": {
                "transaction_id": "TXN_00000001_00000001",
                "timestamp": "2026-01-10 10:00:00",
                "bank_id": "SBI",
                "sender_account_id": "DEV101_SBI_000001",
                "receiver_account_id": "DEV101_HDFC_000001",
                "amount": 500.0,
                "currency": "INR",
                "transaction_type": "UPI",
                "merchant_category": "p2p_transfer",
            },
        }]), encoding="utf-8")

        build_v2_main([
            "--v1-dir", str(v1),
            "--v2-dir", str(v2),
            "--source-banks", "SBI,HDFC",
            "--target-pattern", "rapid_burst",
            "--dataset-version", "research_dev_v2",
            "--population-role", "dev",
        ])

        v2_manifest = json.loads((v2 / "manifest.json").read_text(encoding="utf-8"))
        sp_manifest = json.loads((v2 / "manifests" / "split_manifest_v1.json").read_text(encoding="utf-8"))
        exp_matrix = json.loads((v2 / "manifests" / "bank_exposure_matrix_v1.json").read_text(encoding="utf-8"))

        for mf in (v2_manifest, sp_manifest):
            assert mf["dataset_version"] == "research_dev_v2"
            assert mf["source_dataset_version"] == "dataset_research_v1"
            assert mf["population_role"] == "dev"
            assert mf["population_tag"] == "DEV101"

        assert exp_matrix["emerging_protocol"]["source_banks"] == ["SBI", "HDFC"]
        assert exp_matrix["emerging_protocol"]["source_bank"] == "SBI,HDFC"
        assert exp_matrix["emerging_protocol"]["target_pattern"] == "rapid_burst"
        assert exp_matrix["bank_exposure_policy"]["HDFC"]["t1_emerging_confirmed_count"] == 1

        rep_skipped = tmp_path / "skipped_report.md"
        validate_v2_main([
            "--v1-dir", str(v1),
            "--v2-dir", str(v2),
            "--report-path", str(rep_skipped),
            "--skip-report",
        ])
        assert not rep_skipped.exists()
        audit = validate_dataset_v2(v1_dir=str(v1), v2_dir=str(v2), skip_report=True)
        assert audit["causality_max_diff"] == 0.0
        assert audit["cross_split_fraud_pairs"] == 0
        assert audit["report_path"] is None
