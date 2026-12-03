"""
test_dataset_generation.py — Comprehensive validation suite for FedShield Stage 1.

What this file does:
    Validates generated raw CSVs (data/raw/), versioned pilot deliverables
    (data/versions/dataset_v1/), JSON Schema compliance (transaction_schema_v1.json),
    Phase 1.5 data-quality checks, all 6 FedShield behavioural patterns, Contract A/B/C/D/E/J,
    deterministic reproducibility inside pytest tmp_path, and Stage 1 defect fixes
    (rapid_burst span <= 600s, per-bank abnormal_spending spend shift, genuine repeat
    beneficiary rate, dynamic config vocabularies, fan_in uniqueness, and SVG margins).

Overall design:
    pytest-based suite with session-scoped DataFrame fixtures on disk plus isolated
    tmp_path generator runs so tests never overwrite live workspace data/ files.

Elements:
    Fixtures: transactions_df, accounts_df, fraud_df, genuine_df, v1_tx_df, v1_meta_df,
              generated_tmp_run
    Test classes: TestSchemaAndQuality, TestMetadataSeparation, TestContractA,
                  TestContractB, TestContractCAndPatterns, TestCoverageAndPrevalence,
                  TestContractJ, TestContractD, TestTemporalDrift, TestReproducibility,
                  TestStage1DefectRegressions, TestResearchPopulationAndIndependence,
                  TestEngineerFeaturesPlaceholder.

Final output:
    pytest report verifying every Stage 1 gate, regression fix, and research population feature.
"""

import hashlib
import json
import os
import re
import subprocess
import sys

import jsonschema
import numpy as np
import pandas as pd
import pytest

from data.generators.__main__ import main as generator_main
from data.generators.config import load_config
from data.generators.fraud_scenarios import FraudGenerator
from data.generators.genuine import _pick_receivers_batch, generate_genuine_transactions
from data.generators.overlap import compute_amount_overlap, compute_hour_overlap
from data.generators.partition import generate_accounts
from data.generators.profiling import _plot_bank_volume
from src.fraud_ml.data.build_dataset_v2 import build_dataset_v2
from src.fraud_ml.data.validate_v2 import validate_dataset_v2
from src.fraud_ml.features import engineer_features

_ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
TRANSACTIONS_CSV = os.path.join(_ROOT, "data", "raw", "synthetic_transactions.csv")
ACCOUNTS_CSV = os.path.join(_ROOT, "data", "raw", "accounts.csv")
V1_DIR = os.path.join(_ROOT, "data", "versions", "dataset_v1")
V1_TX_CSV = os.path.join(V1_DIR, "transactions.csv")
V1_META_CSV = os.path.join(V1_DIR, "evaluation_metadata.csv")
V1_DEV_TX_CSV = os.path.join(V1_DIR, "sample_dev_transactions.csv")
V1_DEV_META_CSV = os.path.join(V1_DIR, "sample_dev_metadata.csv")
V1_P3_JSON = os.path.join(V1_DIR, "sample_p3_requests.json")
SCHEMA_JSON = os.path.join(_ROOT, "data", "schemas", "transaction_schema_v1.json")


@pytest.fixture(scope="session")
def transactions_df():
    """
    Load data/raw/synthetic_transactions.csv (skip if not yet generated).

    Use:
        Supplies session-shared raw transaction DataFrame for live-artifact tests.
    How it works:
        Checks file existence and reads CSV with parsed timestamp column.
    Concepts:
        Session-scoped pytest test fixture with clean skip fallback.
    Places used:
        Stage 1 live-artifact test classes in test_dataset_generation.py.
    Output:
        Before: CSV path on disk. After: pd.DataFrame of generated transactions.
    """
    if not os.path.exists(TRANSACTIONS_CSV):
        pytest.skip(f"Missing {TRANSACTIONS_CSV}. Run 'python -m data.generators' first.")
    return pd.read_csv(TRANSACTIONS_CSV, parse_dates=["timestamp"], low_memory=False)


@pytest.fixture(scope="session")
def accounts_df():
    """
    Load data/raw/accounts.csv.

    Use:
        Supplies session-shared account registry DataFrame.
    How it works:
        Checks file existence and reads CSV via pandas.
    Concepts:
        Contract A/B account reference fixture.
    Places used:
        TestContractA, TestContractB, TestContractCAndPatterns, TestContractD.
    Output:
        Before: CSV path on disk. After: pd.DataFrame of accounts.
    """
    if not os.path.exists(ACCOUNTS_CSV):
        pytest.skip(f"Missing {ACCOUNTS_CSV}.")
    return pd.read_csv(ACCOUNTS_CSV)


@pytest.fixture(scope="session")
def fraud_df(transactions_df):
    """
    Subset of fraud rows (label == 1).

    Use:
        Avoids repeatedly filtering transactions_df across pattern tests.
    How it works:
        Filters rows where label == 1 and returns a copy.
    Concepts:
        Filtered ground-truth fixture.
    Places used:
        TestContractCAndPatterns, TestCoverageAndPrevalence, TestContractJ.
    Output:
        Before: full transactions_df. After: fraud-only DataFrame copy.
    """
    return transactions_df[transactions_df["label"] == 1].copy()


@pytest.fixture(scope="session")
def genuine_df(transactions_df):
    """
    Subset of genuine rows (label == 0).

    Use:
        Avoids repeatedly filtering transactions_df across genuine tests.
    How it works:
        Filters rows where label == 0 and returns a copy.
    Concepts:
        Filtered non-fraud fixture.
    Places used:
        TestContractCAndPatterns, TestContractJ.
    Output:
        Before: full transactions_df. After: genuine-only DataFrame copy.
    """
    return transactions_df[transactions_df["label"] == 0].copy()


@pytest.fixture(scope="session")
def v1_tx_df():
    """
    Load scoring-time dataset_v1/transactions.csv.

    Use:
        Provides isolated scoring-time dataset_v1 fixture for metadata boundary tests.
    How it works:
        Checks file existence and parses timestamp column.
    Concepts:
        Stage 1 scoring-vs-evaluation separation verification.
    Places used:
        TestMetadataSeparation.
    Output:
        Before: dataset_v1 CSV path. After: scoring-time pd.DataFrame.
    """
    if not os.path.exists(V1_TX_CSV):
        pytest.skip(f"Missing {V1_TX_CSV}.")
    return pd.read_csv(V1_TX_CSV, parse_dates=["timestamp"])


@pytest.fixture(scope="session")
def v1_meta_df():
    """
    Load evaluation-only dataset_v1/evaluation_metadata.csv.

    Use:
        Provides evaluation metadata fixture aligned 1-to-1 with v1_tx_df.
    How it works:
        Checks file existence and loads CSV via pandas.
    Concepts:
        Evaluation metadata separation verification.
    Places used:
        TestMetadataSeparation.
    Output:
        Before: metadata CSV path. After: metadata pd.DataFrame.
    """
    if not os.path.exists(V1_META_CSV):
        pytest.skip(f"Missing {V1_META_CSV}.")
    return pd.read_csv(V1_META_CSV, low_memory=False)


@pytest.fixture(scope="module")
def generated_tmp_run(tmp_path_factory):
    """
    Execute the Stage 1 generator cleanly into an isolated tmp_path directory.

    Use:
        Allows testing the current generator code and determinism without mutating
        live workspace data/raw/ or data/versions/ files.
    How it works:
        Runs `python -m data.generators --skip-profiling --out-raw-dir ... --out-version-dir ...`
        and returns paths plus loaded raw DataFrame.
    Concepts:
        Non-destructive temporary-directory integration fixture.
    Places used:
        TestReproducibility, TestStage1DefectRegressions.
    Output:
        Before: temporary directory factory. After: dict with run1/raw paths and df.
    """
    base = tmp_path_factory.mktemp("stage1_gen")
    raw_dir = base / "raw1"
    ver_dir = base / "ver1"
    res = subprocess.run(
        [
            sys.executable, "-m", "data.generators", "--skip-profiling",
            "--out-raw-dir", str(raw_dir), "--out-version-dir", str(ver_dir),
        ],
        capture_output=True, text=True, cwd=_ROOT,
    )
    assert res.returncode == 0, res.stderr
    df = pd.read_csv(raw_dir / "synthetic_transactions.csv", parse_dates=["timestamp"], low_memory=False)
    return {"base": base, "raw_dir": raw_dir, "ver_dir": ver_dir, "df": df}


class TestSchemaAndQuality:
    """
    Phase 1.2 schema & Phase 1.5 quality checks.

    Use:
        Verifies column presence, zero nulls, uniqueness, positive amounts, and bounds.
    What this class contains:
        Column/null/ID/amount/currency/label/self-transfer/timestamp tests.
    Technologies used and why:
        pandas & numpy for vectorized validation across ~105k rows.
    Key design and overall design:
        Consumes session-scoped transactions_df fixture without mutating disk files.
    """

    SCORING_COLS = [
        "transaction_id", "timestamp", "bank_id",
        "sender_account_id", "receiver_account_id",
        "amount", "currency", "transaction_type", "merchant_category",
    ]

    def test_schema_columns(self, transactions_df):
        """
        All scoring and raw label columns must be present.

        Use: Guards against accidental column drops in raw CSV exports.
        How it works: Checks membership of SCORING_COLS + metadata columns.
        Concepts: Schema completeness invariant.
        Places used: pytest Stage 1 suite.
        Output: Before: transactions_df. After: assertion of zero missing columns.
        """
        required = self.SCORING_COLS + ["label", "fraud_type", "pattern_tags", "campaign_id"]
        missing = [c for c in required if c not in transactions_df.columns]
        assert missing == [], f"Missing columns: {missing}"

    def test_no_missing_required_fields(self, transactions_df):
        """
        Phase 1.5: zero nulls across all scoring-time columns and label.

        Use: Prevents missing scoring values from breaking feature extraction.
        How it works: Sums .isna() across SCORING_COLS + ['label'] and asserts 0.
        Concepts: Defensive completeness gating.
        Places used: pytest Stage 1 suite.
        Output: Before: transactions_df. After: zero-null assertion.
        """
        for col in self.SCORING_COLS + ["label"]:
            n_null = int(transactions_df[col].isna().sum())
            assert n_null == 0, f"Column {col} has {n_null} null(s)"

    def test_transaction_id_unique(self, transactions_df):
        """
        No duplicate transaction_id values.

        Use: Guarantees 1-to-1 primary key integrity across all rows.
        How it works: Counts duplicated transaction_id strings and asserts 0.
        Concepts: Primary key uniqueness invariant.
        Places used: pytest Stage 1 suite.
        Output: Before: transactions_df. After: zero-duplicate assertion.
        """
        dupes = int(transactions_df["transaction_id"].duplicated().sum())
        assert dupes == 0, f"{dupes} duplicate transaction_id(s)"

    def test_amounts_positive_finite(self, transactions_df):
        """
        All amounts must be finite and strictly > 0.

        Use: Ensures log1p and ratio features never hit division-by-zero or NaN.
        How it works: Validates np.isfinite and > 0 across amount array.
        Concepts: Numeric domain invariant.
        Places used: pytest Stage 1 suite.
        Output: Before: transactions_df. After: finite positive amount assertion.
        """
        amts = transactions_df["amount"].values
        assert np.all(np.isfinite(amts)) and (amts > 0).all()

    def test_currency_inr(self, transactions_df):
        """
        Currency field must consistently equal INR in v1.

        Use: Validates single-currency INR assumption across all rows.
        How it works: Asserts unique currency set equals {'INR'}.
        Concepts: Schema constant consistency.
        Places used: pytest Stage 1 suite.
        Output: Before: transactions_df. After: currency set assertion.
        """
        assert set(transactions_df["currency"].unique()) == {"INR"}

    def test_labels_binary(self, transactions_df):
        """
        label must be strictly 0 or 1.

        Use: Prevents unexpected integer or NaN target values.
        How it works: Checks unique label values are subset of {0, 1}.
        Concepts: Binary classification target domain check.
        Places used: pytest Stage 1 suite.
        Output: Before: transactions_df. After: binary label assertion.
        """
        assert set(transactions_df["label"].unique()).issubset({0, 1})

    def test_sender_ne_receiver(self, transactions_df):
        """
        Self-transfers are forbidden.

        Use: Enforces graph integrity invariant sender_account_id != receiver_account_id.
        How it works: Counts rows where sender == receiver and asserts 0.
        Concepts: Acyclic self-loop exclusion.
        Places used: pytest Stage 1 suite.
        Output: Before: transactions_df. After: zero self-transfer assertion.
        """
        assert (transactions_df["sender_account_id"] == transactions_df["receiver_account_id"]).sum() == 0

    def test_no_receiver_bank_id(self, transactions_df):
        """
        Contract B forbids exposing receiver_bank_id in transaction schema.

        Use: Prevents cross-bank receiver leakage in scoring-time payloads.
        How it works: Asserts 'receiver_bank_id' is absent from columns.
        Concepts: Contract B federated silo isolation.
        Places used: pytest Stage 1 suite.
        Output: Before: transactions_df. After: column exclusion assertion.
        """
        assert "receiver_bank_id" not in transactions_df.columns

    def test_timestamps_within_bounds_and_sorted(self, transactions_df):
        """
        Phase 1.5: timestamps parse cleanly, lie inside 2026-01-01..2026-06-30, and are non-decreasing.

        Use: Verifies UTC generation bounds and chronological sorting.
        How it works: Checks datetime dtype, min/max bounds, and is_monotonic_increasing.
        Concepts: UTC temporal boundary & monotonic sort verification.
        Places used: pytest Stage 1 suite.
        Output: Before: transactions_df. After: bounded monotonic timestamp assertion.
        """
        ts = transactions_df["timestamp"]
        assert pd.api.types.is_datetime64_any_dtype(ts)
        assert (ts >= pd.Timestamp("2026-01-01 00:00:00")).all()
        assert (ts <= pd.Timestamp("2026-06-30 23:59:59")).all()
        assert ts.is_monotonic_increasing, "Transactions CSV should be chronologically ordered"


class TestMetadataSeparation:
    """
    Stage 1 Gate: evaluation-only metadata stored separately from scoring-time inputs.

    Use:
        Verifies strict feature/label isolation, schema safety, and dev sample coverage.
    What this class contains:
        Metadata exclusion, 1-to-1 ID alignment, JSON Schema validation, and dev sample checks.
    Technologies used and why:
        jsonschema Draft202012Validator + pandas to enforce transaction_schema_v1.json.
    Key design and overall design:
        Checks both dataset_v1 CSVs and Person 3 JSON payloads.
    """

    FORBIDDEN_IN_SCORING = {"label", "fraud_type", "pattern_tags", "campaign_id", "receiver_bank_id"}

    def test_v1_transactions_free_of_eval_metadata(self, v1_tx_df):
        """
        Scoring-time CSV must contain ZERO target or evaluation metadata columns.

        Use: Ensures Stage 1 gate prevents target leakage into scoring loaders.
        How it works: Intersects v1_tx_df columns with FORBIDDEN_IN_SCORING.
        Concepts: Scoring vs evaluation file separation (DEC-003).
        Places used: pytest Stage 1 suite.
        Output: Before: v1_tx_df. After: empty intersection assertion.
        """
        leaked = self.FORBIDDEN_IN_SCORING.intersection(set(v1_tx_df.columns))
        assert leaked == set(), f"Evaluation metadata leaked into scoring CSV: {leaked}"

    def test_v1_one_to_one_alignment(self, v1_tx_df, v1_meta_df):
        """
        transactions.csv and evaluation_metadata.csv align 1-to-1 on transaction_id.

        Use: Guarantees exact row-by-row join integrity between scoring and eval files.
        How it works: Compares lengths and element-wise transaction_id equality.
        Concepts: Foreign-key 1-to-1 relational alignment.
        Places used: pytest Stage 1 suite.
        Output: Before: v1_tx_df and v1_meta_df. After: exact ID equality assertion.
        """
        assert len(v1_tx_df) == len(v1_meta_df)
        assert (v1_tx_df["transaction_id"].values == v1_meta_df["transaction_id"].values).all()

    def test_json_schema_validation_on_p3_examples(self):
        """
        All 20 Person 3 JSON payloads validate cleanly against transaction_schema_v1.json.

        Use: Verifies JSON API examples conform to ScoringTimeTransaction schema and
             that bank_id and raw timestamp carry x-safe-model-input=false.
        How it works: Builds Draft202012Validator on ScoringTimeTransaction and validates all 20 payloads.
        Concepts: JSON Schema contract enforcement (DEC-005).
        Places used: pytest Stage 1 suite.
        Output: Before: schema JSON and P3 JSON file. After: schema & safety flag assertions.
        """
        with open(SCHEMA_JSON, "r", encoding="utf-8") as fh:
            root_schema = json.load(fh)
        scoring_props = root_schema["$defs"]["ScoringTimeTransaction"]["properties"]
        assert scoring_props["bank_id"]["x-safe-model-input"] is False
        assert scoring_props["timestamp"]["x-safe-model-input"] is False
        tx_validator = jsonschema.Draft202012Validator({
            "$schema": root_schema["$schema"],
            "$defs": root_schema["$defs"],
            "$ref": "#/$defs/ScoringTimeTransaction",
        })
        with open(V1_P3_JSON, "r", encoding="utf-8") as fh:
            examples = json.load(fh)
        assert len(examples) == 20
        for item in examples:
            tx_validator.validate(item["payload"])

    def test_dev_sample_covers_all_banks_and_patterns(self):
        """
        Small dev sample covers all 5 banks and all 6 FedShield patterns.

        Use: Confirms sample_dev_* files remain representative for quick local smoke tests.
        How it works: Reads sample_dev CSVs and checks bank_id and fraud_type sets.
        Concepts: Stratified complete-campaign dev sampling.
        Places used: pytest Stage 1 suite.
        Output: Before: sample_dev CSVs. After: full bank & pattern coverage assertion.
        """
        dev_tx = pd.read_csv(V1_DEV_TX_CSV)
        dev_meta = pd.read_csv(V1_DEV_META_CSV, low_memory=False)
        assert set(dev_tx["bank_id"].unique()) == {"SBI", "HDFC", "ICICI", "Axis", "Kotak"}
        assert set(dev_meta["fraud_type"].dropna().unique()) == {
            "abnormal_spending", "rapid_burst", "possible_account_takeover",
            "fan_out", "fan_in", "possible_mule_network",
        }


class TestContractA:
    """
    Contract A: exactly 5 simulated banks.

    Use:
        Verifies both transactions and accounts cover the exact 5 FedShield banks.
    What this class contains:
        Bank set equality check across transactions_df and accounts_df.
    Technologies used and why:
        pandas unique set comparison.
    Key design and overall design:
        Frozen bank set {SBI, HDFC, ICICI, Axis, Kotak}.
    """

    FROZEN_BANKS = {"SBI", "HDFC", "ICICI", "Axis", "Kotak"}

    def test_exactly_five_banks(self, transactions_df, accounts_df):
        """
        Verify transactions and accounts contain the exact 5 banks.

        Use: Enforces Contract A institutional silo set.
        How it works: Compares unique bank_id sets against FROZEN_BANKS.
        Concepts: Contract A silo membership.
        Places used: pytest Stage 1 suite.
        Output: Before: DataFrames. After: set equality assertions.
        """
        assert set(transactions_df["bank_id"].unique()) == self.FROZEN_BANKS
        assert set(accounts_df["bank_id"].unique()) == self.FROZEN_BANKS


class TestContractB:
    """
    Contract B: permanent account->bank ownership invariant & no broken account refs.

    Use:
        Ensures every transaction's bank_id matches its sender account's bank_id.
    What this class contains:
        Sender-bank ownership test and sender/receiver foreign-key subset checks.
    Technologies used and why:
        pandas merge and Python set subset checks.
    Key design and overall design:
        Enforces Contract B across 100% of generated transactions.
    """

    def test_contract_b_invariant(self, transactions_df, accounts_df):
        """
        Verify transaction.bank_id == accounts[sender_account_id].bank_id on all rows.

        Use: Prevents misrouted transactions across federated bank silos.
        How it works: Merges sender_account_id onto accounts_df and counts mismatches.
        Concepts: Contract B immutable account-to-bank ownership.
        Places used: pytest Stage 1 suite.
        Output: Before: transactions_df and accounts_df. After: zero mismatch assertion.
        """
        merged = transactions_df[["transaction_id", "sender_account_id", "bank_id"]].merge(
            accounts_df[["account_id", "bank_id"]].rename(columns={"bank_id": "expected_bank"}),
            left_on="sender_account_id", right_on="account_id", how="left",
        )
        assert (merged["bank_id"] != merged["expected_bank"]).sum() == 0

    def test_every_sender_and_receiver_in_accounts(self, transactions_df, accounts_df):
        """
        Phase 1.5: zero broken account references for both senders and receivers.

        Use: Guarantees referential integrity with accounts.csv.
        How it works: Asserts sender and receiver ID sets are subsets of account_id set.
        Concepts: Relational foreign-key completeness.
        Places used: pytest Stage 1 suite.
        Output: Before: transactions_df and accounts_df. After: subset assertions.
        """
        acct_set = set(accounts_df["account_id"])
        assert set(transactions_df["sender_account_id"]).issubset(acct_set)
        assert set(transactions_df["receiver_account_id"]).issubset(acct_set)


class TestContractCAndPatterns:
    """
    Contract C + FedShield 6 behavioural patterns structural verification.

    Use:
        Verifies genuine cross-bank traffic and structural integrity of fan_out,
        fan_in, and possible_mule_network campaigns.
    What this class contains:
        Cross-bank genuine check, 6-pattern completeness, and structural campaign checks.
    Technologies used and why:
        pandas groupby campaign checks.
    Key design and overall design:
        Checks structural invariants independently per campaign_id.
    """

    def test_genuine_cross_bank(self, genuine_df, accounts_df):
        """
        Verify genuine traffic crosses bank boundaries per Contract C.

        Use: Prevents cross-bank transfers from becoming a trivial fraud shortcut.
        How it works: Maps receiver_account_id to bank_id and asserts >0 cross-bank genuine rows.
        Concepts: Contract C genuine cross-bank overlap.
        Places used: pytest Stage 1 suite.
        Output: Before: genuine_df and accounts_df. After: positive count assertion.
        """
        acct_bank = accounts_df.set_index("account_id")["bank_id"].to_dict()
        recv_banks = genuine_df["receiver_account_id"].map(acct_bank)
        assert (genuine_df["bank_id"] != recv_banks).sum() > 0

    def test_all_six_fedshield_patterns_present(self, fraud_df):
        """
        Verify all 6 FedShield behavioural patterns exist in fraud_df.

        Use: Confirms complete pattern ontology coverage.
        How it works: Compares unique fraud_type set against the 6 canonical names.
        Concepts: Contract E multi-pattern scenario coverage.
        Places used: pytest Stage 1 suite.
        Output: Before: fraud_df. After: exact 6-pattern set assertion.
        """
        expected = {
            "abnormal_spending", "rapid_burst", "possible_account_takeover",
            "fan_out", "fan_in", "possible_mule_network",
        }
        assert set(fraud_df["fraud_type"].dropna().unique()) == expected

    def test_fanout_structural(self, fraud_df, accounts_df):
        """
        Verify >= 10 valid cross-bank fan_out campaigns.

        Use: Checks >=3 receivers across >=2 external banks within <=300s and >=10k INR.
        How it works: Groups fan_out rows by campaign_id and evaluates thresholds.
        Concepts: Pattern 4 structural verification.
        Places used: pytest Stage 1 suite.
        Output: Before: fraud_df and accounts_df. After: >=10 valid campaigns assertion.
        """
        fo = fraud_df[fraud_df["fraud_type"] == "fan_out"]
        assert len(fo) >= 3
        acct_bank = accounts_df.set_index("account_id")["bank_id"].to_dict()
        valid = 0
        for _, grp in fo.groupby("campaign_id"):
            recvs = grp["receiver_account_id"].unique()
            span = (grp["timestamp"].max() - grp["timestamp"].min()).total_seconds()
            rbanks = {acct_bank.get(r) for r in recvs} - {grp["bank_id"].iloc[0], None}
            if len(recvs) >= 3 and span <= 300 and grp["amount"].sum() >= 10_000 and len(rbanks) >= 2:
                valid += 1
        assert valid >= 10, f"Expected >=10 valid fan_out campaigns, got {valid}"

    def test_fanin_structural(self, fraud_df):
        """
        Verify >= 10 valid cross-bank fan_in campaigns.

        Use: Checks >=4 distinct senders across >=2 banks to 1 receiver within <=600s.
        How it works: Groups fan_in rows by campaign_id and evaluates thresholds.
        Concepts: Pattern 5 structural verification.
        Places used: pytest Stage 1 suite.
        Output: Before: fraud_df. After: >=10 valid campaigns assertion.
        """
        fi = fraud_df[fraud_df["fraud_type"] == "fan_in"]
        assert len(fi) >= 4
        valid = 0
        for _, grp in fi.groupby("campaign_id"):
            span = (grp["timestamp"].max() - grp["timestamp"].min()).total_seconds()
            if (grp["receiver_account_id"].nunique() == 1 and
                    grp["sender_account_id"].nunique() >= 4 and
                    span <= 600 and grp["bank_id"].nunique() >= 2):
                valid += 1
        assert valid >= 10, f"Expected >=10 valid fan_in campaigns, got {valid}"

    def test_mule_chain_structural_and_victim_label(self, transactions_df, accounts_df):
        """
        Verify >= 5 complete 5-node / 3-fraud-hop mule chains with label=0 victim leg.

        Use: Validates cross-bank pass-through timing <=300s/hop and >=80% retention.
        How it works: Sorts each 3-hop chain chronologically and joins matching victim leg.
        Concepts: Pattern 6 multi-hop network structure.
        Places used: pytest Stage 1 suite.
        Output: Before: transactions_df and accounts_df. After: >=5 valid chains assertion.
        """
        mule = transactions_df[transactions_df["fraud_type"] == "possible_mule_network"]
        gen = transactions_df[transactions_df["label"] == 0]
        acct_bank = accounts_df.set_index("account_id")["bank_id"].to_dict()
        valid = 0
        for _, grp in mule.groupby("campaign_id"):
            if len(grp) != 3:
                continue
            hops = grp.sort_values("timestamp").reset_index(drop=True)
            h1, h2, h3 = hops.iloc[0], hops.iloc[1], hops.iloc[2]
            if h1["receiver_account_id"] != h2["sender_account_id"] or h2["receiver_account_id"] != h3["sender_account_id"]:
                continue
            g12 = (h2["timestamp"] - h1["timestamp"]).total_seconds()
            g23 = (h3["timestamp"] - h2["timestamp"]).total_seconds()
            if not (0 <= g12 <= 300 and 0 <= g23 <= 300):
                continue
            if h2["amount"] / h1["amount"] < 0.80 or h3["amount"] / h2["amount"] < 0.80:
                continue
            vic = gen[gen["receiver_account_id"] == h1["sender_account_id"]]
            td = (h1["timestamp"] - vic["timestamp"]).dt.total_seconds()
            ok = vic[(td >= 0) & (td <= 300)]
            if len(ok) > 0 and h1["amount"] / ok.iloc[0]["amount"] >= 0.80:
                b_seq = [acct_bank[a] for a in [
                    ok.iloc[0]["sender_account_id"], h1["sender_account_id"],
                    h2["sender_account_id"], h3["sender_account_id"], h3["receiver_account_id"],
                ]]
                if all(b_seq[i] != b_seq[i + 1] for i in range(4)):
                    valid += 1
        assert valid >= 5, f"Expected >=5 valid 5-node mule chains, got {valid}"


class TestCoverageAndPrevalence:
    """
    Coverage across all banks and payment rails + class imbalance bounds.

    Use:
        Ensures every bank/rail has fraud rows and global prevalence stays in [0.1%, 1.5%].
    What this class contains:
        Bank/type coverage test and prevalence range test.
    Technologies used and why:
        pandas unique set and mean checks.
    Key design and overall design:
        Matches configs/dataset_v1.json fraud_prevalence bounds.
    """

    def test_fraud_in_every_bank_and_type(self, fraud_df):
        """
        Verify fraud rows exist across all 5 banks and all 6 transaction types.

        Use: Prevents empty fraud classes in any bank or rail slice.
        How it works: Asserts exact set equality on bank_id and transaction_type in fraud_df.
        Concepts: Multi-silo and multi-rail coverage guarantee.
        Places used: pytest Stage 1 suite.
        Output: Before: fraud_df. After: bank and rail set assertions.
        """
        assert set(fraud_df["bank_id"].unique()) == {"SBI", "HDFC", "ICICI", "Axis", "Kotak"}
        assert set(fraud_df["transaction_type"].unique()) == {"UPI", "NEFT", "RTGS", "IMPS", "credit_card", "debit_card"}

    def test_fraud_prevalence_range(self, transactions_df):
        """
        Verify overall fraud prevalence lies inside [0.1%, 1.5%].

        Use: Enforces realistic severe class imbalance.
        How it works: Computes mean of label == 1 and asserts [0.001, 0.015].
        Concepts: Class imbalance specification.
        Places used: pytest Stage 1 suite.
        Output: Before: transactions_df. After: prevalence range assertion.
        """
        prev = float((transactions_df["label"] == 1).mean())
        assert 0.001 <= prev <= 0.015, f"Prevalence {prev:.4%} outside [0.1%, 1.5%]"


class TestContractJ:
    """
    Contract J: >= 0.95 histogram intersection overlap for amount and hour.

    Use:
        Verifies anti-shortcut overlap between genuine and fraud distributions.
    What this class contains:
        Amount (20 quantile bins) and hour (24 bins) overlap test.
    Technologies used and why:
        data.generators.overlap exact histogram intersection functions.
    Key design and overall design:
        Hard >= 0.95 Contract J threshold on both axes.
    """

    def test_amount_and_hour_overlap(self, fraud_df, genuine_df):
        """
        Verify amount overlap >= 0.95 and hour overlap >= 0.95.

        Use: Confirms models cannot cheat using global amount or hour histograms alone.
        How it works: Calls compute_amount_overlap and compute_hour_overlap.
        Concepts: Contract J histogram intersection.
        Places used: pytest Stage 1 suite.
        Output: Before: fraud_df and genuine_df. After: >= 0.95 assertions.
        """
        ov_amt = compute_amount_overlap(fraud_df["amount"].values, genuine_df["amount"].values, n_bins=20)
        ov_hr = compute_hour_overlap(fraud_df["timestamp"].dt.hour.values, genuine_df["timestamp"].dt.hour.values)
        assert ov_amt >= 0.95, f"Amount overlap {ov_amt:.6f} < 0.95"
        assert ov_hr >= 0.95, f"Hour overlap {ov_hr:.6f} < 0.95"


class TestContractD:
    """
    Contract D: measurable Non-IID divergence across all 5 axes.

    Use:
        Quantifies cross-bank heterogeneity across rails, amounts, frequency,
        fraud types, and temporal UPI drift.
    What this class contains:
        Multi-axis Non-IID verification across the 5 banks.
    Technologies used and why:
        numpy & pandas per-bank summary metrics.
    Key design and overall design:
        Enforces empirical Non-IID thresholds matching Contract D.
    """

    BANKS = ["SBI", "HDFC", "ICICI", "Axis", "Kotak"]

    def test_non_iid_measured(self, transactions_df, accounts_df):
        """
        Verify all 5 Non-IID axes differ substantially across banks.

        Use: Confirms federated client heterogeneity is genuinely Non-IID.
        How it works: Computes UPI share std, median amount ratio, tx/sender std,
                      dominant fraud types, and Jan-Feb -> May-Jun UPI drift per bank.
        Concepts: Contract D 5-axis Non-IID quantification.
        Places used: pytest Stage 1 suite.
        Output: Before: transactions_df and accounts_df. After: 5-axis assertions.
        """
        acct_counts = accounts_df.groupby("bank_id").size().to_dict()
        fraud_df = transactions_df[transactions_df["label"] == 1]
        upi_fracs, medians, freqs, dominants, drifts = [], [], [], [], []
        for bank in self.BANKS:
            bdf = transactions_df[transactions_df["bank_id"] == bank]
            bfraud = fraud_df[fraud_df["bank_id"] == bank]
            upi_fracs.append(float((bdf["transaction_type"] == "UPI").mean()))
            medians.append(float(bdf["amount"].median()))
            freqs.append(len(bdf) / acct_counts[bank])
            dominants.append(bfraud["fraud_type"].value_counts().index[0])
            p1 = bdf[bdf["timestamp"].dt.month.isin([1, 2])]
            p3 = bdf[bdf["timestamp"].dt.month.isin([5, 6])]
            drifts.append(float((p3["transaction_type"] == "UPI").mean()) - float((p1["transaction_type"] == "UPI").mean()))

        assert np.std(upi_fracs) > 0.05
        assert max(medians) / min(medians) > 3.0
        assert np.std(freqs) > 1.0
        assert len(set(dominants)) >= 2
        assert all(d > 0.04 for d in drifts)


class TestTemporalDrift:
    """
    Verify progressive volume and UPI drift across Jan-Feb, Mar-Apr, May-Jun.

    Use:
        Ensures longitudinal covariate non-stationarity from T0 to Test_Jun.
    What this class contains:
        Period volume and UPI fraction increase test.
    Technologies used and why:
        pandas timestamp window filtering.
    Key design and overall design:
        Compares May-Jun against Jan-Feb baseline.
    """

    def test_temporal_drift(self, transactions_df):
        """
        Verify May-Jun volume and UPI share exceed Jan-Feb.

        Use: Confirms temporal drift across the 6-month simulation horizon.
        How it works: Slices Jan-Feb and May-Jun rows and compares count and UPI fraction.
        Concepts: Longitudinal covariate shift.
        Places used: pytest Stage 1 suite.
        Output: Before: transactions_df. After: volume & UPI growth assertions.
        """
        ts = transactions_df["timestamp"]
        p1 = transactions_df[(ts >= "2026-01-01") & (ts <= "2026-02-28 23:59:59")]
        p3 = transactions_df[(ts >= "2026-05-01") & (ts <= "2026-06-30 23:59:59")]
        assert len(p3) > len(p1)
        assert float((p3["transaction_type"] == "UPI").mean()) > float((p1["transaction_type"] == "UPI").mean())


class TestReproducibility:
    """
    Verify deterministic SHA-256 stability across repeated generator invocations in tmp_path.

    Use:
        Confirms identical seeded output byte-for-byte without mutating live workspace files.
    What this class contains:
        Double-invocation SHA-256 parity test isolated inside tmp_path.
    Technologies used and why:
        subprocess + hashlib.sha256 + --out-raw-dir/--out-version-dir CLI flags.
    Key design and overall design:
        Compares two independent runs inside tmp_path so live data/ stays untouched.
    """

    def test_reproducibility(self, generated_tmp_run):
        """
        Run a second seeded generation inside tmp_path and verify exact SHA-256 parity.

        Use: Ensures Stage 1 generation is 100% deterministic without overwriting live data/.
        How it works: Compares SHA-256 hashes of raw CSVs and versioned transactions.csv
                      between generated_tmp_run and a second tmp_path invocation.
        Concepts: Seeded bit-for-bit reproducibility in isolated temp directories.
        Places used: pytest Stage 1 suite.
        Output: Before: generated_tmp_run fixture. After: identical SHA-256 assertions.
        """
        base = generated_tmp_run["base"]
        raw1 = generated_tmp_run["raw_dir"]
        ver1 = generated_tmp_run["ver_dir"]
        raw2 = base / "raw2"
        ver2 = base / "ver2"

        res = subprocess.run(
            [
                sys.executable, "-m", "data.generators", "--skip-profiling",
                "--out-raw-dir", str(raw2), "--out-version-dir", str(ver2),
            ],
            capture_output=True, text=True, cwd=_ROOT,
        )
        assert res.returncode == 0, res.stderr

        h_raw1 = hashlib.sha256((raw1 / "synthetic_transactions.csv").read_bytes()).hexdigest()
        h_raw2 = hashlib.sha256((raw2 / "synthetic_transactions.csv").read_bytes()).hexdigest()
        assert h_raw1 == h_raw2, f"Raw CSV SHA-256 mismatch: {h_raw1} != {h_raw2}"

        h_ver1 = hashlib.sha256((ver1 / "transactions.csv").read_bytes()).hexdigest()
        h_ver2 = hashlib.sha256((ver2 / "transactions.csv").read_bytes()).hexdigest()
        assert h_ver1 == h_ver2, f"Versioned CSV SHA-256 mismatch: {h_ver1} != {h_ver2}"


class TestStage1DefectRegressions:
    """
    Regression suite verifying all Stage 1 Track 1 fixes in isolated tmp_path and unit fixtures.

    Use:
        Prevents regressions in rapid_burst burst windows, abnormal_spending per-bank
        elevation, genuine repeat-beneficiary behavior, Contract J calibration,
        fan_in fallback safety, custom cfg vocabularies, and SVG margin clearance.
    What this class contains:
        Full-pipeline tmp_path checks plus fast targeted unit tests.
    Technologies used and why:
        engineer_features, FraudGenerator, generate_genuine_transactions, _plot_bank_volume.
    Key design and overall design:
        Tests both end-to-end generated data (in tmp_path) and boundary unit edge cases.
    """

    def test_contract_j_and_rapid_burst_window_and_tags_preserved(self, generated_tmp_run):
        """
        Verify Contract J >= 0.95 AND 100% of rapid_burst & rapid_burst-tagged campaigns span <= 600s with 3-7 txs.

        Use: Prevents _calibrate_contract_j from scattering burst timestamps or tagging 2-tx rows as rapid_burst.
        How it works: Checks Contract J overlaps, rapid_burst campaign spans <= 600s, and every
                      campaign carrying 'rapid_burst' in pattern_tags has 3-7 rows within <= 600s.
        Concepts: Campaign-preserving Contract J calibration + crisp multi-label ontology.
        Places used: pytest Stage 1 regression suite.
        Output: Before: generated_tmp_run df. After: 100% burst and tag integrity assertions.
        """
        df = generated_tmp_run["df"]
        frd = df[df["label"] == 1]
        gen = df[df["label"] == 0]

        assert compute_amount_overlap(frd["amount"].values, gen["amount"].values, n_bins=20) >= 0.95
        assert compute_hour_overlap(frd["timestamp"].dt.hour.values, gen["timestamp"].dt.hour.values) >= 0.95

        rb = frd[frd["fraud_type"] == "rapid_burst"]
        assert len(rb) > 0
        rb_spans = rb.groupby("campaign_id").apply(
            lambda g: (g["timestamp"].max() - g["timestamp"].min()).total_seconds(),
            include_groups=False,
        )
        assert (rb_spans <= 600.0).all(), f"Broken rapid_burst span(s): max={rb_spans.max()}"

        tagged_rb = frd[frd["pattern_tags"].fillna("").str.contains("rapid_burst", regex=False)]
        sizes = tagged_rb.groupby("campaign_id").size()
        spans = tagged_rb.groupby("campaign_id").apply(
            lambda g: (g["timestamp"].max() - g["timestamp"].min()).total_seconds(),
            include_groups=False,
        )
        assert (sizes >= 3).all() and (sizes <= 7).all()
        assert (spans <= 600.0).all()

    def test_abnormal_spending_positive_shift_in_every_bank(self, generated_tmp_run):
        """
        Verify abnormal_spending maintains higher mean INR and positive sender z-score in every bank.

        Use: Confirms _calibrate_contract_j never overwrites abnormal_spending amounts with lower globals.
        How it works: Computes engineer_features on generated_tmp_run['df'] and checks per-bank
                      abnormal_spending mean > genuine mean and mean zscore > 0 across all 5 banks.
        Concepts: Per-bank behavioural signal preservation under Contract J.
        Places used: pytest Stage 1 regression suite.
        Output: Before: generated_tmp_run df. After: positive per-bank spend shift assertions.
        """
        df = generated_tmp_run["df"].copy()
        feats = engineer_features(df)
        df["zscore"] = feats["amount_zscore_vs_sender_history"]

        for bank in sorted(df["bank_id"].unique()):
            gen_b = df[(df["bank_id"] == bank) & (df["label"] == 0)]
            abn_b = df[(df["bank_id"] == bank) & (df["fraud_type"] == "abnormal_spending")]
            assert len(abn_b) > 0
            assert abn_b["amount"].mean() > gen_b["amount"].mean(), (
                f"{bank}: abn mean {abn_b['amount'].mean():.1f} <= gen mean {gen_b['amount'].mean():.1f}"
            )
            assert abn_b["zscore"].mean() > 0.0, f"{bank}: abn mean zscore {abn_b['zscore'].mean():.3f} <= 0"

    def test_genuine_repeat_beneficiary_vs_ato(self, generated_tmp_run):
        """
        Verify genuine repeat-beneficiary wiring keeps genuine is_new_beneficiary well below ATO.

        Use: Confirms new_beneficiary_rate=0.20 reverses the old inverted 0.998 genuine rate.
        How it works: Checks genuine is_new_beneficiary < 0.40 (and ~0.20-0.30 on repeat txs)
                      while possible_account_takeover is >= 0.65.
        Concepts: Chronological counterparty history realism vs ATO fresh-drop signal.
        Places used: pytest Stage 1 regression suite.
        Output: Before: generated_tmp_run df. After: beneficiary separation assertions.
        """
        df = generated_tmp_run["df"].copy()
        feats = engineer_features(df)
        df["is_new_beneficiary"] = feats["is_new_beneficiary"]
        df["prior_cnt"] = feats["sender_prior_tx_count"]

        gen_new = float(df.loc[df["label"] == 0, "is_new_beneficiary"].mean())
        gen_repeat_new = float(df.loc[(df["label"] == 0) & (df["prior_cnt"] > 0), "is_new_beneficiary"].mean())
        ato_new = float(df.loc[df["fraud_type"] == "possible_account_takeover", "is_new_beneficiary"].mean())

        assert gen_new < 0.40, f"Genuine is_new_beneficiary too high: {gen_new:.4f}"
        assert 0.15 <= gen_repeat_new <= 0.35, f"Unexpected repeat new_beneficiary rate: {gen_repeat_new:.4f}"
        assert ato_new >= 0.65, f"ATO is_new_beneficiary too low: {ato_new:.4f}"
        assert ato_new - gen_new >= 0.25

    def test_pick_receivers_batch_respects_rate_and_dynamic_cfg(self):
        """
        Unit-test _pick_receivers_batch at rate=0.0 vs 1.0 and dynamic cfg vocabularies.

        Use: Directly verifies counterparty reuse mechanics and dynamic config vocab reading.
        How it works: Tests _pick_receivers_batch with new_beneficiary_rate=0.0 (only first
                      tx new) vs 1.0 (always seeks unseen), plus custom cfg transaction_types.
        Concepts: Isolated unit verification of genuine counterparty selection and cfg wiring.
        Places used: pytest Stage 1 regression suite.
        Output: Before: synthetic sender arrays & mini cfg. After: exact reuse/vocab assertions.
        """
        rng = np.random.default_rng(7)
        senders = np.array(["SBI_000001"] * 5, dtype=object)
        same_pool = np.array(["SBI_000001", "SBI_000002", "SBI_000003", "SBI_000004"], dtype=object)
        other_pool = np.array(["HDFC_000001", "HDFC_000002"], dtype=object)
        cross_false = np.zeros(5, dtype=bool)
        epochs = np.array([10, 20, 30, 40, 50], dtype=np.int64)

        r_reuse = _pick_receivers_batch(
            rng, 5, senders, same_pool, other_pool, cross_false, new_beneficiary_rate=0.0, epochs=epochs,
        )
        assert np.all(r_reuse != senders)
        assert len(set(r_reuse.tolist())) == 1  # first picked, then 100% reused

        r_fresh = _pick_receivers_batch(
            rng, 3, senders[:3], same_pool, other_pool, cross_false[:3], new_beneficiary_rate=1.0, epochs=epochs[:3],
        )
        assert len(set(r_fresh.tolist())) == 3  # all 3 distinct unseen peers in same_pool

        cfg = load_config()
        cfg["target_accounts"] = 20
        cfg["transaction_types"] = ["FAST_UPI", "CARD_CUSTOM"]
        cfg["merchant_categories"] = ["cat_a", "cat_b"]
        cfg["genuine_hard_negatives"]["legit_fanout_events"] = 1
        cfg["genuine_hard_negatives"]["legit_fanin_events"] = 1
        for b_cfg in cfg["banks"].values():
            b_cfg["tx_lambda"] = 2
            b_cfg["type_weights"] = [0.6, 0.4]
        accts = generate_accounts(np.random.default_rng(11), 20, cfg=cfg)
        rows = generate_genuine_transactions(accts, np.random.default_rng(11), cfg=cfg)
        assert set(r["transaction_type"] for r in rows).issubset({"FAST_UPI", "CARD_CUSTOM"})
        assert set(r["merchant_category"] for r in rows).issubset({"cat_a", "cat_b"})

    def test_fanin_guaranteed_unique_senders_and_svg_margin(self, tmp_path):
        """
        Verify fan_in guarantees distinct senders != receiver and SVG labels stay inside viewBox.

        Use: Prevents duplicate/self-sender collisions on tiny pools and SVG right-edge clipping.
        How it works: Invokes _inject_fan_ins on minimal 5-bank accounts and parses SVG geometry
                      from _plot_bank_volume to assert text right edge < viewBox width.
        Concepts: Guaranteed exclusion fallback + SVG geometry bounds checking.
        Places used: pytest Stage 1 regression suite.
        Output: Before: minimal account table and bank_stats. After: uniqueness and margin assertions.
        """
        accts = pd.DataFrame([
            {"account_id": f"{b.upper()}_{i:06d}", "bank_id": b, "customer_segment": "retail_salaried"}
            for b in ["SBI", "HDFC", "ICICI", "Axis", "Kotak"]
            for i in range(1, 3)
        ])
        fg = FraudGenerator(accts, np.random.default_rng(3))
        fi_rows = fg._inject_fan_ins(5)
        fi_df = pd.DataFrame(fi_rows)
        for _, grp in fi_df.groupby("campaign_id"):
            assert grp["sender_account_id"].nunique() == len(grp)
            assert (grp["sender_account_id"] != grp["receiver_account_id"]).all()

        svg_path = tmp_path / "bank_vol.svg"
        bank_stats = {
            "SBI": {"total_tx": 32959, "fraud_tx": 311},
            "HDFC": {"total_tx": 34895, "fraud_tx": 248},
            "ICICI": {"total_tx": 20986, "fraud_tx": 271},
            "Axis": {"total_tx": 10150, "fraud_tx": 281},
            "Kotak": {"total_tx": 6087, "fraud_tx": 251},
        }
        _plot_bank_volume(bank_stats, list(bank_stats.keys()), str(svg_path))
        svg_txt = svg_path.read_text(encoding="utf-8")
        vb_match = re.search(r'viewBox="0 0 (\d+) (\d+)"', svg_txt)
        assert vb_match is not None
        canvas_w = int(vb_match.group(1))
        assert canvas_w >= 800
        text_xs = [float(x) for x in re.findall(r'<text x="([\d.]+)"[^>]*>\d[\d,]* tx', svg_txt)]
        assert len(text_xs) == 5
        assert max(text_xs) + 210.0 < canvas_w


class TestResearchPopulationAndIndependence:
    """
    Verify population_tag isolation, independent_fraud_senders, profiling paths, and research preset.

    Use:
        Tests Track 1 Stage 1 upgrades: disjoint research populations (DEV101 vs EVAL999),
        zero cross-split fraud pairs under independent_fraud_senders across multiple seeds,
        backward compatibility of default seed=42, and custom profiling directories.
    What this class contains:
        Backward-compatibility SHA check, two-population disjoint ID/campaign/profiling CLI test,
        and full research preset + multi-seed Stage 1->2 end-to-end validation in tmp_path.
    Technologies used and why:
        data.generators.__main__.main, build_dataset_v2, validate_dataset_v2 inside pytest tmp_path.
    Key design and overall design:
        Executes every test strictly inside tmp_path so canonical data/versions/ and docs/ stay untouched.
    """

    def test_default_seed42_backward_compatible_with_live_v1(self, generated_tmp_run):
        """
        Verify default seed=42 run in tmp_path matches canonical dataset_v1 byte-for-byte.

        Use: Confirms zero regressions to canonical dataset_v1 when population_tag='' and
             independent_fraud_senders=False.
        How it works: Compares SHA-256 of transactions.csv, accounts.csv, and manifest.json
                      keys between generated_tmp_run and live data/versions/dataset_v1/.
        Concepts: Strict backward compatibility for seed=42 canonical artifacts.
        Places used: pytest Stage 1 research regression suite.
        Output: Before: generated_tmp_run & V1_DIR. After: byte-for-byte SHA-256 parity.
        """
        live_manifest_path = os.path.join(V1_DIR, "manifest.json")
        if not os.path.exists(live_manifest_path):
            pytest.skip("Canonical dataset_v1 not present on disk.")

        ver_dir = generated_tmp_run["ver_dir"]
        for fname in ("transactions.csv", "accounts.csv", "evaluation_metadata.csv"):
            h_tmp = hashlib.sha256((ver_dir / fname).read_bytes()).hexdigest()
            h_live = hashlib.sha256(open(os.path.join(V1_DIR, fname), "rb").read()).hexdigest()
            assert h_tmp == h_live, f"Backward-compatibility SHA mismatch for {fname}"

        tmp_manifest = json.loads((ver_dir / "manifest.json").read_text(encoding="utf-8"))
        assert "population_tag" not in tmp_manifest
        assert "population_role" not in tmp_manifest

    def test_population_tag_disjoint_ids_and_custom_profiling_dirs(self, tmp_path):
        """
        Verify population_tag disjoint account/campaign IDs and custom profiling output dirs.

        Use: Ensures DEV101 and EVAL999 populations share zero account or campaign IDs and
             write profiling docs/SVGs strictly into custom directories.
        How it works: Writes a compact research config in tmp_path, invokes generator_main
                      with --population-tag DEV101/--population-role dev (and --profiling-docs-dir /
                      --profiling-plots-dir) and --population-tag EVAL999/--population-role eval
                      (--skip-profiling), then checks IDs, manifest fields, and plot files.
        Concepts: Disjoint multi-population isolation & non-destructive profiling routing.
        Places used: pytest Stage 1 research suite.
        Output: Before: empty tmp_path. After: verified disjoint IDs, manifests, and plots.
        """
        cfg = load_config(os.path.join(_ROOT, "configs", "dataset_research_v1.json"))
        cfg["target_accounts"] = 3500
        cfg["genuine_hard_negatives"]["legit_fanout_events"] = 10
        cfg["genuine_hard_negatives"]["legit_fanin_events"] = 12
        cfg["structural_patterns"]["fanout_events"] = 10
        cfg["structural_patterns"]["fanin_events"] = 10
        cfg["structural_patterns"]["mule_events"] = 6
        cfg_path = tmp_path / "mini_research.json"
        cfg_path.write_text(json.dumps(cfg, indent=2), encoding="utf-8")

        raw_dev, ver_dev = tmp_path / "raw_dev", tmp_path / "ver_dev"
        docs_dev, plots_dev = tmp_path / "custom_docs", tmp_path / "custom_plots"
        generator_main([
            "--config", str(cfg_path),
            "--seed", "101",
            "--population-tag", "DEV101",
            "--population-role", "dev",
            "--out-raw-dir", str(raw_dev),
            "--out-version-dir", str(ver_dev),
            "--profiling-docs-dir", str(docs_dev),
            "--profiling-plots-dir", str(plots_dev),
        ])

        raw_eval, ver_eval = tmp_path / "raw_eval", tmp_path / "ver_eval"
        generator_main([
            "--config", str(cfg_path),
            "--seed", "202",
            "--population-tag", "EVAL999",
            "--population-role", "eval",
            "--skip-profiling",
            "--out-raw-dir", str(raw_eval),
            "--out-version-dir", str(ver_eval),
        ])

        dev_accts = pd.read_csv(ver_dev / "accounts.csv")
        eval_accts = pd.read_csv(ver_eval / "accounts.csv")
        dev_meta = pd.read_csv(ver_dev / "evaluation_metadata.csv", low_memory=False)
        eval_meta = pd.read_csv(ver_eval / "evaluation_metadata.csv", low_memory=False)

        assert dev_accts["account_id"].str.startswith("DEV101_").all()
        assert eval_accts["account_id"].str.startswith("EVAL999_").all()
        assert set(dev_accts["account_id"]).isdisjoint(set(eval_accts["account_id"]))

        dev_cmps = dev_meta["campaign_id"].dropna().astype(str)
        eval_cmps = eval_meta["campaign_id"].dropna().astype(str)
        assert dev_cmps.str.endswith("_DEV101").all()
        assert eval_cmps.str.endswith("_EVAL999").all()
        assert set(dev_cmps).isdisjoint(set(eval_cmps))

        m_dev = json.loads((ver_dev / "manifest.json").read_text(encoding="utf-8"))
        m_eval = json.loads((ver_eval / "manifest.json").read_text(encoding="utf-8"))
        assert m_dev["population_tag"] == "DEV101" and m_dev["population_role"] == "dev"
        assert m_eval["population_tag"] == "EVAL999" and m_eval["population_role"] == "eval"

        assert (docs_dev / "dataset_profiling_report.md").is_file()
        assert len(list(plots_dev.glob("*.svg"))) == 6

    def test_research_preset_and_independent_senders_multi_seed_validation(self, tmp_path):
        """
        Verify dataset_research_v1.json config, multi-seed zero cross-split fraud pairs, and validate_v2.

        Use: Confirms scaled 20k research preset preserves realistic difficulty and Contract J >= 0.95
             while independent_fraud_senders yields zero cross-split fraud pairs across seeds.
        How it works:
            1. Checks configs/dataset_research_v1.json bank/difficulty parity against dataset_v1.json.
            2. Runs full configs/dataset_research_v1.json (seed=101, DEV101) -> build_dataset_v2 ->
               validate_dataset_v2(..., skip_report=True).
            3. Runs an additional independent seed (seed=102, DEV102) on a scaled research config
               through build_dataset_v2 -> validate_dataset_v2(..., skip_report=True).
        Concepts: Multi-seed cross-split fraud actor independence & end-to-end Stage 1->2 gating.
        Places used: pytest Stage 1 research suite.
        Output: Before: configs/dataset_research_v1.json. After: zero-pair-reuse & Contract J assertions.
        """
        v1_cfg = load_config(os.path.join(_ROOT, "configs", "dataset_v1.json"))
        res_cfg_path = os.path.join(_ROOT, "configs", "dataset_research_v1.json")
        res_cfg = load_config(res_cfg_path)

        assert res_cfg["target_accounts"] == 20000
        assert res_cfg["independent_fraud_senders"] is True
        assert res_cfg["fraud_prevalence"] == v1_cfg["fraud_prevalence"]
        assert res_cfg["overlap_contract_j"] == v1_cfg["overlap_contract_j"]
        assert res_cfg["banks"] == v1_cfg["banks"]
        assert res_cfg["time_window"] == v1_cfg["time_window"]
        assert res_cfg["genuine_hard_negatives"]["legit_fanout_events"] == 24
        assert res_cfg["genuine_hard_negatives"]["legit_fanin_events"] == 28
        assert res_cfg["structural_patterns"]["fanout_events"] == 65
        assert res_cfg["structural_patterns"]["fanin_events"] == 65
        assert res_cfg["structural_patterns"]["mule_events"] == 40

        # Full 20k-account research run (seed=101, DEV101) -> Stage 2 -> validate(skip_report=True)
        raw_101, v1_101, v2_101 = tmp_path / "raw_101", tmp_path / "v1_101", tmp_path / "v2_101"
        generator_main([
            "--config", res_cfg_path,
            "--seed", "101",
            "--population-tag", "DEV101",
            "--population-role", "dev",
            "--skip-profiling",
            "--out-raw-dir", str(raw_101),
            "--out-version-dir", str(v1_101),
        ])
        df_101 = pd.read_csv(raw_101 / "synthetic_transactions.csv", parse_dates=["timestamp"], low_memory=False)
        frd_101 = df_101[df_101["label"] == 1]
        gen_101 = df_101[df_101["label"] == 0]
        prev_101 = float((df_101["label"] == 1).mean())
        assert 0.001 <= prev_101 <= 0.015
        assert compute_amount_overlap(frd_101["amount"].values, gen_101["amount"].values, n_bins=20) >= 0.95
        assert compute_hour_overlap(frd_101["timestamp"].dt.hour.values, gen_101["timestamp"].dt.hour.values) >= 0.95

        build_dataset_v2(
            v1_dir=str(v1_101),
            v2_dir=str(v2_101),
            source_banks="SBI",
            target_pattern="rapid_burst",
            dataset_version="research_dev101_v2",
            population_role="dev",
        )
        audit_101 = validate_dataset_v2(
            v1_dir=str(v1_101),
            v2_dir=str(v2_101),
            report_path=str(tmp_path / "should_not_exist.md"),
            skip_report=True,
        )
        assert audit_101["cross_split_campaigns"] == 0
        assert audit_101["cross_split_fraud_pairs"] == 0
        assert audit_101["causality_max_diff"] == 0.0
        assert audit_101["report_path"] is None
        assert not (tmp_path / "should_not_exist.md").exists()

        # Second seed (seed=102) verifies multi-seed zero cross-split fraud pairs under independent_fraud_senders
        cfg_102 = load_config(res_cfg_path)
        cfg_102["target_accounts"] = 10000
        cfg_102["genuine_hard_negatives"]["legit_fanout_events"] = 10
        cfg_102["genuine_hard_negatives"]["legit_fanin_events"] = 12
        cfg_102["structural_patterns"]["fanout_events"] = 25
        cfg_102["structural_patterns"]["fanin_events"] = 25
        cfg_102["structural_patterns"]["mule_events"] = 15
        cfg_102_path = tmp_path / "res_102.json"
        cfg_102_path.write_text(json.dumps(cfg_102, indent=2), encoding="utf-8")

        raw_102, v1_102, v2_102 = tmp_path / "raw_102", tmp_path / "v1_102", tmp_path / "v2_102"
        generator_main([
            "--config", str(cfg_102_path),
            "--seed", "102",
            "--population-tag", "DEV102",
            "--population-role", "dev",
            "--skip-profiling",
            "--out-raw-dir", str(raw_102),
            "--out-version-dir", str(v1_102),
        ])
        build_dataset_v2(v1_dir=str(v1_102), v2_dir=str(v2_102), dataset_version="research_dev102_v2", population_role="dev")
        audit_102 = validate_dataset_v2(v1_dir=str(v1_102), v2_dir=str(v2_102), skip_report=True)
        assert audit_102["cross_split_campaigns"] == 0
        assert audit_102["cross_split_fraud_pairs"] == 0


class TestEngineerFeaturesPlaceholder:
    """
    Verify Stage 2 feature pipeline compatibility when implemented.

    Use:
        Smoke-checks engineer_features compatibility with generated raw DataFrames.
    What this class contains:
        33-column feature output verification test.
    Technologies used and why:
        src.fraud_ml.features.engineer_features.
    Key design and overall design:
        Gracefully skips only if Stage 2 module were absent.
    """

    def test_engineer_features_compatibility(self, transactions_df):
        """
        Verify engineer_features produces 33 columns on generated transactions.

        Use: Bridges Stage 1 schema compliance directly into Stage 2 feature pipeline.
        How it works: Runs engineer_features on first 50 rows of transactions_df.
        Concepts: Cross-stage Stage 1 -> Stage 2 smoke compatibility.
        Places used: pytest Stage 1 suite.
        Output: Before: 50-row sample. After: 33-column feature DataFrame assertion.
        """
        feats = engineer_features(transactions_df.head(50).copy())
        assert feats.shape == (50, 33)
