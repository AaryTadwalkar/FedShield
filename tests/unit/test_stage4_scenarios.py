"""
test_stage4_scenarios.py — Automated QA and verification suite for FedShield Stage 4.

What this file does:
    Validates all Stage 4 emerging-fraud scenario completion gates across artifacts,
    data splits, delayed-review simulation, PyTorch round DataLoaders, and metrics:
      1. Exposure and causal delay invariants across multi-seed round manifests (42, 43, 44).
      2. Cross-bank campaign/sender/pair independence and Person 3 replay safety/parity.
      3. Delayed-review causality, triage capacity caps, deterministic seed 42 manifest
         reproduction, and contract-compliant round DataLoaders.
      4. Stage 4 evaluation metrics: pattern-stratified evaluation, cross-bank transfer and
         forgetting boundaries, adaptation delay, and heterogeneous arm table normalization.

Overall design:
    Uses module-scoped fixtures to load Stage 4 JSON artifacts and dataset_v2 train splits
    once so the entire suite executes in well under 15 seconds with zero skipped gates,
    paired with fast deterministic synthetic tests for edge cases and boundary conditions.

Elements:
    Fixtures & helpers:
        stage4_artifacts, bank_train_splits, t0_preprocessor, _synthetic_scope_inputs
    Test classes:
        TestStage4ExposureAndDelayInvariants
        TestIndependenceAndReplaySafety
        TestReviewSimulatorAndLoaders
        TestEmergingMetricsEngine
        TestMultiSourceRapidBurstAndAllBanksFeeds

Final output:
    pytest verification report confirming all Stage 4 contracts pass with 0 skips/failures.
"""

from datetime import timedelta
import json
import os
from typing import Any

import jsonschema
import numpy as np
import pandas as pd
import pytest
import torch

from src.fraud_ml.data.preprocessing import CausalPreprocessor
from src.fraud_ml.data.splits import load_bank_split
from src.fraud_ml.evaluation.emerging_metrics import (
    EMERGING_PATTERN,
    RECIPIENT_BANKS,
    SOURCE_BANK,
    build_stage4_comparison_table,
    compute_adaptation_delay,
    compute_cross_bank_transfer_summary,
    evaluate_scope_with_patterns,
)
from src.fraud_ml.experiments.run_stage4_protocol import DEFAULT_SEEDS, run_stage4_protocol
from src.fraud_ml.features.feature_engineering import FEATURE_COLUMNS
from src.fraud_ml.models.mlp import FedShieldMLP
from src.fraud_ml.scenarios.emerging import (
    SCORING_TIME_COLUMNS,
    _resolve_arrival_round,
    _summarize_bank_round,
    build_emerging_scenario,
    build_person3_replay,
    build_round_manifests_for_seed,
    load_round_bank_dataloader,
    load_round_bank_split,
    resolve_round_schedule,
)
from src.fraud_ml.scenarios.review_simulator import (
    CausalPreEmergenceScorer,
    DelayedReviewSimulator,
    resolve_eligible_round,
)

_ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
V2_DIR = os.path.join(_ROOT, "data", "versions", "dataset_v2")
SCENARIO_CFG_PATH = os.path.join(_ROOT, "configs", "emerging_scenario_v1.json")
TX_SCHEMA_PATH = os.path.join(_ROOT, "data", "schemas", "transaction_schema_v1.json")
SCENARIO_DIR = os.path.join(V2_DIR, "scenarios", "emerging_ato_v1")
CANONICAL_MANIFEST_PATH = os.path.join(SCENARIO_DIR, "round_manifests.json")
INDEPENDENCE_AUDIT_PATH = os.path.join(SCENARIO_DIR, "independence_audit.json")
ROUND_SCHEDULE_PATH = os.path.join(SCENARIO_DIR, "round_schedule.json")
TIMELINE_JSON_PATH = os.path.join(_ROOT, "evaluation", "results", "stage4_review_timeline_v1.json")
REPLAY_JSON_PATH = os.path.join(V2_DIR, "handoffs", "stage4_replay_p3.json")
REPLAY_CSV_PATH = os.path.join(V2_DIR, "handoffs", "stage4_replay_p3.csv")

EXPECTED_ROUNDS = [f"R{i}" for i in range(1, 9)]
EXPECTED_SEEDS = [42, 43, 44]
ALL_BANKS = ["Axis", "HDFC", "ICICI", "Kotak", "SBI"]
FORBIDDEN_SCORING_KEYS = {
    "label",
    "fraud_type",
    "pattern_tags",
    "campaign_id",
    "receiver_bank_id",
    "ground_truth_label",
    "ground_truth_fraud_type",
    "review_outcome",
    "confirmed_at",
    "flagged_at",
    "eligible_from_round",
    "split",
    "phase",
}


def _read_json(path: str) -> Any:
    """
    Read and parse a UTF-8 JSON file from disk.

    Use: Shared file loader for Stage 4 configs, manifests, timelines, and replay payloads.
    How it works: Opens `path` as UTF-8 text and parses JSON via `json.load`.
    Concepts: Clean file-I/O reuse across module-scoped fixtures and tests.
    Places used: stage4_artifacts(), TestIndependenceAndReplaySafety.
    Output: Before: file path string. After: decoded Python dict or list.
    """
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def _synthetic_scope_inputs(
    n_genuine: int = 80,
    n_emg: int = 10,
    known_counts: dict[str, int] | None = None,
    emg_prob: float = 0.85,
    known_prob: float = 0.80,
    gen_prob: float = 0.10,
) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    """
    Build deterministic aligned `(y_true, y_prob, meta_df)` inputs for emerging metric tests.

    Use: Supplies exact controllable scores per pattern for verifying emerging and known metrics.
    How it works: Concatenates genuine rows (`label=0`), known-fraud rows across `KNOWN_PATTERNS`,
                  and optional `possible_account_takeover` rows with specified probabilities.
    Concepts: Deterministic synthetic classification arrays for unit testing.
    Places used: TestEmergingMetricsEngine.
    Output: Before: counts & probability levels. After: `(y_true, y_prob, meta_df)` tuple.
    """
    if known_counts is None:
        known_counts = {"abnormal_spending": 4, "rapid_burst": 4}

    labels: list[int] = [0] * n_genuine
    probs: list[float] = [gen_prob] * n_genuine
    fraud_types: list[Any] = [None] * n_genuine

    for pat, cnt in known_counts.items():
        labels.extend([1] * cnt)
        probs.extend([known_prob] * cnt)
        fraud_types.extend([pat] * cnt)

    if n_emg > 0:
        labels.extend([1] * n_emg)
        probs.extend([emg_prob] * n_emg)
        fraud_types.extend([EMERGING_PATTERN] * n_emg)

    y_true = np.asarray(labels, dtype=np.int64)
    y_prob = np.asarray(probs, dtype=np.float64)
    meta_df = pd.DataFrame({"label": y_true, "fraud_type": fraud_types})
    return y_true, y_prob, meta_df


@pytest.fixture(scope="module")
def stage4_artifacts() -> dict[str, Any]:
    """
    Load all generated Stage 4 JSON and CSV artifacts once per test module.

    Use: Keeps Stage 4 integration verification fast (<15s) by avoiding repeated disk JSON reads.
    How it works: Asserts existence of every required Stage 4 artifact and loads them into a dict.
    Concepts: Module-scoped fixture caching for immutable Stage 4 verification artifacts.
    Places used: TestStage4ExposureAndDelayInvariants, TestIndependenceAndReplaySafety,
                 TestReviewSimulatorAndLoaders.
    Output: Before: artifact file paths on disk. After: consolidated dictionary of parsed artifacts.
    """
    required_paths = [
        SCENARIO_CFG_PATH,
        TX_SCHEMA_PATH,
        CANONICAL_MANIFEST_PATH,
        INDEPENDENCE_AUDIT_PATH,
        ROUND_SCHEDULE_PATH,
        TIMELINE_JSON_PATH,
        REPLAY_JSON_PATH,
        REPLAY_CSV_PATH,
        *[os.path.join(SCENARIO_DIR, f"round_manifests_seed_{s}.json") for s in EXPECTED_SEEDS],
    ]
    for path in required_paths:
        assert os.path.exists(path), f"Missing required Stage 4 artifact: {path}"

    return {
        "scenario_cfg": _read_json(SCENARIO_CFG_PATH),
        "tx_schema": _read_json(TX_SCHEMA_PATH),
        "canonical_manifest": _read_json(CANONICAL_MANIFEST_PATH),
        "seed_manifests": {
            s: _read_json(os.path.join(SCENARIO_DIR, f"round_manifests_seed_{s}.json"))
            for s in EXPECTED_SEEDS
        },
        "independence_audit": _read_json(INDEPENDENCE_AUDIT_PATH),
        "round_schedule": _read_json(ROUND_SCHEDULE_PATH),
        "timeline": _read_json(TIMELINE_JSON_PATH),
        "replay_json": _read_json(REPLAY_JSON_PATH),
        "replay_csv": pd.read_csv(REPLAY_CSV_PATH),
    }


@pytest.fixture(scope="module")
def bank_train_splits() -> dict[str, dict[str, Any]]:
    """
    Load all 5 banks' `train` splits from `dataset_v2` once with `include_test=False`.

    Use: Enables fast row-level verification of labels, ATO flags, timestamps, and hard negatives
         across all 8 rounds and 3 seeds without re-reading parquet files.
    How it works: Calls `load_bank_split(V2_DIR, bank, 'train', include_test=False)` and indexes
                  `(X, y, meta)` by `transaction_id` for O(1) subset slicing.
    Concepts: Locked-test train split caching with 1-to-1 transaction_id indexing.
    Places used: TestStage4ExposureAndDelayInvariants, TestReviewSimulatorAndLoaders.
    Output: Before: dataset_v2 path. After: per-bank dict of aligned DataFrames and ID-indexed views.
    """
    cache: dict[str, dict[str, Any]] = {}
    for bank in ALL_BANKS:
        x_df, y_df, m_df = load_bank_split(V2_DIR, bank, "train", include_test=False)
        tids = m_df["transaction_id"].astype(str).tolist()
        tid_to_pos = {tid: pos for pos, tid in enumerate(tids)}
        cache[bank] = {
            "x_df": x_df,
            "y_df": y_df,
            "m_df": m_df,
            "tid_to_pos": tid_to_pos,
            "label_arr": y_df["label"].to_numpy(dtype=np.int64),
            "y_ato_arr": y_df["y_pat_possible_account_takeover"].to_numpy(dtype=np.int64),
            "fraud_type_arr": m_df["fraud_type"].astype(object).where(m_df["fraud_type"].notna(), "").to_numpy(),
            "split_arr": m_df["split"].to_numpy(),
            "phase_arr": m_df["phase"].to_numpy(),
            "ts_arr": pd.to_datetime(m_df["timestamp"]).to_numpy(),
        }
    return cache


@pytest.fixture(scope="module")
def t0_preprocessor(bank_train_splits: dict[str, dict[str, Any]]) -> CausalPreprocessor:
    """
    Fit a strictly T0_JanFeb federated `CausalPreprocessor` excluding `possible_account_takeover`.

    Use: Standardizes continuous features for hard-negative counting and DataLoader construction
         without accessing T1_MarApr, Val_May, or Test_Jun statistics.
    How it works: Aggregates `CausalPreprocessor.compute_local_stats` across the 5 banks'
                  `T0_JanFeb` non-ATO training rows and constructs `from_federated_stats`.
    Concepts: Privacy-preserving federated feature scaling strictly on pre-emergence data.
    Places used: TestStage4ExposureAndDelayInvariants, TestReviewSimulatorAndLoaders.
    Output: Before: cached bank train splits. After: fitted `CausalPreprocessor`.
    """
    stats = []
    for bank in ALL_BANKS:
        x_df = bank_train_splits[bank]["x_df"]
        m_df = bank_train_splits[bank]["m_df"]
        mask = ((m_df["phase"] == "T0_JanFeb") & (m_df["fraud_type"] != EMERGING_PATTERN)).to_numpy()
        stats.append(CausalPreprocessor.compute_local_stats(x_df.loc[mask]))
    return CausalPreprocessor.from_federated_stats(stats)


class TestStage4ExposureAndDelayInvariants:
    """
    Verify Stage 4 round-manifest schema, zero ATO recipient leakage, causal delay gating, and hard negatives.

    Use:
        Pytest test suite guarding Stage 4 multi-seed exposure isolation, temporal release order,
        and hard-negative retention before FL model training consumes manifests.
    What this class contains:
        Integration tests auditing `round_manifests.json` and `round_manifests_seed_{42,43,44}.json`
        directly against `dataset_v2` ground-truth labels (`y_pat_possible_account_takeover`,
        `fraud_type`, `label`) and `stage4_review_timeline_v1.json` confirmation timestamps.
    Technologies used and why:
        Pandas/NumPy set & mask checks over cached parquet splits for millisecond-level row auditing.
    Key design and overall design:
        Separates schema checks, pre-emergence/recipient zero-ATO checks, source delay monotonicity
        and post-T1 lockouts, and genuine hard-negative preservation into crisp gate assertions.
    """

    def test_manifests_match_schema_across_all_seeds(self, stage4_artifacts: dict[str, Any]) -> None:
        """
        Verify canonical and multi-seed manifests match Stage 4 schema and split guards.

        Use: Enforces `val_split_touched == False`, `test_split_touched == False`, and `R1..R8`.
        How it works: Iterates over `round_manifests.json` and seeds `[42, 43, 44]`, verifying
                      top-level metadata, round ordering, 5-bank entries, and exact count sums.
        Concepts: Self-auditing manifest schema consistency across experimental seeds.
        Places used: pytest Stage 4 exposure & schema gate.
        Output: Before: loaded manifest JSONs. After: validated manifest metadata and count invariants.
        """
        manifests = [("canonical", stage4_artifacts["canonical_manifest"])] + [
            (f"seed_{s}", stage4_artifacts["seed_manifests"][s]) for s in EXPECTED_SEEDS
        ]
        for label, manifest in manifests:
            assert manifest["manifest_version"] == "1.0.0", label
            assert manifest["scenario_id"] == "emerging_ato_v1", label
            assert manifest["dataset_version"] == "dataset_v2", label
            assert manifest["target_pattern"] == EMERGING_PATTERN, label
            assert manifest["source_bank"] == SOURCE_BANK, label
            assert manifest["recipient_banks"] == list(RECIPIENT_BANKS), label
            assert manifest["val_split_touched"] is False, label
            assert manifest["test_split_touched"] is False, label
            assert list(manifest["rounds"].keys()) == EXPECTED_ROUNDS, label

            for idx, rid in enumerate(EXPECTED_ROUNDS, start=1):
                r_obj = manifest["rounds"][rid]
                assert r_obj["round_id"] == rid
                assert r_obj["round_index"] == idx
                assert set(r_obj["banks"].keys()) == set(ALL_BANKS)
                for bank in ALL_BANKS:
                    b_entry = r_obj["banks"][bank]
                    assert b_entry["total_rows"] == len(b_entry["transaction_ids"])
                    assert b_entry["genuine_rows"] + b_entry["fraud_rows"] == b_entry["total_rows"]
                    assert b_entry["known_fraud_rows"] + b_entry["emerging_ato_rows"] == b_entry["fraud_rows"]
                    assert b_entry["role"] == ("source_bank" if bank == SOURCE_BANK else "recipient_bank")

    def test_zero_ato_in_pre_emergence_and_all_recipient_rounds(
        self,
        stage4_artifacts: dict[str, Any],
        bank_train_splits: dict[str, dict[str, Any]],
    ) -> None:
        """
        Verify zero ATO rows in R1..R3 for all 5 banks and in R1..R8 for every recipient bank.

        Use: Guarantees zero labelled emerging-pattern leakage before emergence or at recipient silos.
        How it works: Checks manifest counts plus actual `dataset_v2` `fraud_type` and
                      `y_pat_possible_account_takeover == 1` across all seeds `[42, 43, 44]`.
        Concepts: Pre-emergence isolation and zero-exposure recipient bank enforcement.
        Places used: pytest Stage 4 exposure isolation gate.
        Output: Before: manifests & train labels/metadata. After: zero ATO exposure verified.
        """
        for seed in EXPECTED_SEEDS:
            manifest = stage4_artifacts["seed_manifests"][seed]
            for rid in EXPECTED_ROUNDS:
                r_idx = int(rid[1:])
                r_obj = manifest["rounds"][rid]
                cutoff_ts = np.datetime64(pd.Timestamp(r_obj["cutoff"]))
                for bank in ALL_BANKS:
                    b_entry = r_obj["banks"][bank]
                    b_cache = bank_train_splits[bank]
                    t_map = b_cache["tid_to_pos"]
                    idx = np.fromiter((t_map[t] for t in b_entry["transaction_ids"]), dtype=np.int64)

                    assert bool((b_cache["split_arr"][idx] == "train").all())
                    assert bool((b_cache["ts_arr"][idx] <= cutoff_ts).all())
                    if r_idx <= 3:
                        assert bool((b_cache["phase_arr"][idx] == "T0_JanFeb").all())

                    if r_idx <= 3 or bank in RECIPIENT_BANKS:
                        assert b_entry["emerging_ato_rows"] == 0, f"seed={seed} {rid} {bank}"
                        assert EMERGING_PATTERN not in b_entry["patterns_present"]
                        assert int((b_cache["fraud_type_arr"][idx] == EMERGING_PATTERN).sum()) == 0
                        assert int((b_cache["y_ato_arr"][idx] == 1).sum()) == 0

    def test_source_bank_delay_gate_monotonicity_and_pending_lockout(
        self,
        stage4_artifacts: dict[str, Any],
        bank_train_splits: dict[str, dict[str, Any]],
    ) -> None:
        """
        Verify Axis R4 lag gate, R5..R8 monotonic ATO release, causal cutoffs, and post-T1 lockout.

        Use: Ensures confirmed ATO labels only enter Axis training after `confirmed_at <= cutoff`.
        How it works: Resolves `R4` cutoff dynamically, checks Axis ATO == 0 in `R4`, verifies
                      monotonically non-decreasing ATO counts across `R5..R8`, validates every
                      confirmed ATO satisfies `confirmed_at <= round_cutoff < 2026-05-01`, and
                      confirms zero `PENDING_POST_T1` rows enter `R1..R8` across all seeds.
        Concepts: Causal delayed supervision and zero future-confirmation leakage.
        Places used: pytest Stage 4 causal delay gate.
        Output: Before: multi-seed manifests & timelines. After: verified monotonic causal release.
        """
        resolved_sched, first_ato_ts = resolve_round_schedule(V2_DIR, stage4_artifacts["scenario_cfg"])
        expected_r4 = (pd.Timestamp(first_ato_ts) + timedelta(hours=24)).strftime("%Y-%m-%d %H:%M:%S")
        r4_entry = next(r for r in resolved_sched if r["round_id"] == "R4")
        assert r4_entry["cutoff"] == expected_r4

        val_start_ts = pd.Timestamp("2026-05-01 00:00:00")
        t1_end_ts = pd.Timestamp("2026-04-30 23:59:59")

        for seed in EXPECTED_SEEDS:
            manifest = stage4_artifacts["seed_manifests"][seed]
            seed_tl = stage4_artifacts["timeline"]["per_seed"][str(seed)]
            pending_ids = set(manifest["pending_post_t1_ato_transaction_ids"])
            assert len(pending_ids) > 0
            assert pending_ids == set(seed_tl["pending_post_t1_ato_transaction_ids"])

            ev_map = {str(e["transaction_id"]): e for e in seed_tl["events"]}
            for pid in pending_ids:
                assert ev_map[pid]["eligible_from_round"] == "PENDING_POST_T1"
                assert pd.Timestamp(ev_map[pid]["confirmed_at"]) > t1_end_ts

            # R4 delay gate: zero Axis ATO released despite R4 occurring post-emergence
            r4_axis = manifest["rounds"]["R4"]["banks"][SOURCE_BANK]
            assert r4_axis["emerging_ato_rows"] == 0
            assert r4_axis["excluded_t1_unconfirmed_ato_rows"] > 0

            ax_cache = bank_train_splits[SOURCE_BANK]
            ax_map = ax_cache["tid_to_pos"]
            cum_counts: list[int] = []
            for rid in ["R5", "R6", "R7", "R8"]:
                r_obj = manifest["rounds"][rid]
                cutoff_ts = pd.Timestamp(r_obj["cutoff"])
                assert cutoff_ts < val_start_ts

                ax_tids = r_obj["banks"][SOURCE_BANK]["transaction_ids"]
                idx = np.fromiter((ax_map[t] for t in ax_tids), dtype=np.int64)
                ato_mask = ax_cache["fraud_type_arr"][idx] == EMERGING_PATTERN
                ato_tids = [ax_tids[i] for i in np.flatnonzero(ato_mask)]
                assert len(ato_tids) == int((ax_cache["y_ato_arr"][idx] == 1).sum())
                assert len(ato_tids) == r_obj["banks"][SOURCE_BANK]["emerging_ato_rows"]
                cum_counts.append(len(ato_tids))

                for tid in ato_tids:
                    ev = ev_map[tid]
                    conf_ts = pd.Timestamp(ev["confirmed_at"])
                    assert ev["review_outcome"] == "CONFIRMED_EMERGING_ATO"
                    assert ev["eligible_from_round"] != "PENDING_POST_T1"
                    assert conf_ts <= cutoff_ts < val_start_ts

            assert cum_counts[0] > 0
            assert all(cum_counts[i] <= cum_counts[i + 1] for i in range(len(cum_counts) - 1))

            # Zero PENDING_POST_T1 leakage across ALL rounds & ALL banks
            for rid in EXPECTED_ROUNDS:
                for bank in ALL_BANKS:
                    bank_tids = set(manifest["rounds"][rid]["banks"][bank]["transaction_ids"])
                    assert bank_tids.isdisjoint(pending_ids)

    def test_genuine_and_hard_negative_rows_preserved_across_rounds(
        self,
        stage4_artifacts: dict[str, Any],
        bank_train_splits: dict[str, dict[str, Any]],
        t0_preprocessor: CausalPreprocessor,
    ) -> None:
        """
        Verify genuine and non-ATO hard-negative rows remain present in every bank and round.

        Use: Prevents trivial threshold inflation or accidental exclusion of challenging benign rows.
        How it works: Precomputes T0-standardized z-scores per bank, slices each `(round, bank)`
                      in the canonical manifest, and verifies genuine rows (`label == 0`),
                      hard negatives (`zscore >= 2.0 & is_new_beneficiary == 1.0`), and known
                      fraud (`label == 1 & fraud_type != target_pattern`) stay strictly positive.
        Concepts: Legitimate hard-negative retention for false-alert discipline.
        Places used: pytest Stage 4 data quality gate.
        Output: Before: canonical manifest, cached splits, T0 scaler. After: verified positive counts.
        """
        manifest = stage4_artifacts["canonical_manifest"]
        audit_hn = stage4_artifacts["independence_audit"]["hard_negative_preservation_by_round"]
        z_idx = FEATURE_COLUMNS.index("amount_zscore_vs_sender_history")
        nb_idx = FEATURE_COLUMNS.index("is_new_beneficiary")

        pre_masks: dict[str, dict[str, np.ndarray]] = {}
        for bank in ALL_BANKS:
            b_cache = bank_train_splits[bank]
            scaled = t0_preprocessor.transform(b_cache["x_df"], dtype=np.float32)
            labels = b_cache["label_arr"]
            ftypes = b_cache["fraud_type_arr"]
            pre_masks[bank] = {
                "is_gen": labels == 0,
                "is_hn": (labels == 0) & (scaled[:, z_idx] >= 2.0) & (scaled[:, nb_idx] == 1.0),
                "is_known": (labels == 1) & (ftypes != EMERGING_PATTERN),
            }

        for rid in EXPECTED_ROUNDS:
            for bank in ALL_BANKS:
                t_map = bank_train_splits[bank]["tid_to_pos"]
                idx = np.fromiter(
                    (t_map[t] for t in manifest["rounds"][rid]["banks"][bank]["transaction_ids"]),
                    dtype=np.int64,
                )
                pm = pre_masks[bank]
                n_gen = int(pm["is_gen"][idx].sum())
                n_hn = int(pm["is_hn"][idx].sum())
                n_known = int(pm["is_known"][idx].sum())
                assert n_gen > 0, f"Zero genuine rows at ({rid}, {bank})"
                assert n_hn > 0, f"Zero hard-negative rows at ({rid}, {bank})"
                assert n_known > 0, f"Zero known-fraud rows at ({rid}, {bank})"
                assert n_gen == audit_hn[rid][bank]["genuine_rows"]
                assert n_hn == audit_hn[rid][bank]["genuine_high_zscore_new_beneficiary_hard_negatives"]


class TestIndependenceAndReplaySafety:
    """
    Verify cross-bank ATO independence (`Val_May`/`Test_Jun`) and Person 3 replay stream integrity.

    Use:
        Pytest verification suite enforcing zero cross-bank ATO entity/template leakage and
        contract compliance of Person 3's exported `stage4_replay_p3` handoff stream.
    What this class contains:
        Audit verification of `independence_audit.json` against `dataset_v2` ID sets and full
        contract validation of `stage4_replay_p3.json` & `.csv` against `transaction_schema_v1.json`
        and the 33-feature contract.
    Technologies used and why:
        `jsonschema.Draft202012Validator`, pandas DataFrame checks, and read-only set intersection
        audits (no tuning on or exporting of `Test_Jun` data).
    Key design and overall design:
        Separates cross-bank independence verification from Person 3 replay schema/parity/category checks.
    """

    def test_independence_audit_zero_overlap_against_val_and_test(
        self,
        stage4_artifacts: dict[str, Any],
        bank_train_splits: dict[str, dict[str, Any]],
    ) -> None:
        """
        Verify zero campaign, sender, pair, and tx overlap between Axis T1 ATO and recipient val/test.

        Use: Confirms cross-bank transfer improvements reflect genuine behavioural generalization
             rather than shared campaigns or repeated accounts across banks.
        How it works: Validates `independence_audit.json` fields and independently checks read-only
                      ID intersections between Axis `T1_MarApr` ATO and each recipient bank's
                      `Val_May` and `Test_Jun` metadata.
        Concepts: Cross-bank template & entity independence auditing without test export.
        Places used: pytest Stage 4 independence gate.
        Output: Before: independence_audit.json & metadata parquets. After: verified 0 overlaps.
        """
        audit = stage4_artifacts["independence_audit"]
        assert audit["scenario_id"] == "emerging_ato_v1"
        assert audit["source_bank"] == SOURCE_BANK
        assert audit["t0_scaler_basis"] == "T0_JanFeb_known_patterns_only"
        assert audit["all_zero_overlap_verified"] is True

        ax_m = bank_train_splits[SOURCE_BANK]["m_df"]
        ax_ato = ax_m[(ax_m["phase"] == "T1_MarApr") & (ax_m["fraud_type"] == EMERGING_PATTERN)]
        ax_camps = set(ax_ato["campaign_id"].dropna().astype(str))
        ax_senders = set(ax_ato["sender_account_id"].astype(str))
        ax_pairs = set(zip(ax_ato["sender_account_id"].astype(str), ax_ato["receiver_account_id"].astype(str)))
        ax_tids = set(ax_ato["transaction_id"].astype(str))
        assert len(ax_ato) == audit["source_t1_ato_count"]

        checks = audit["recipient_independence_checks"]
        assert set(checks.keys()) == set(RECIPIENT_BANKS)

        for rbank in RECIPIENT_BANKS:
            for split_name, phase_label, inc_test in [("val", "Val_May", False), ("test", "Test_Jun", True)]:
                entry = checks[rbank][phase_label]
                assert entry["recipient_ato_count"] > 0
                assert entry["overlapping_campaign_ids"] == 0
                assert entry["overlapping_sender_accounts"] == 0
                assert entry["overlapping_sender_receiver_pairs"] == 0
                assert entry["overlapping_transaction_ids"] == 0
                assert entry["min_euclidean_distance"] > 0.5
                assert np.isfinite(entry["mean_euclidean_distance"])

                _, _, rm = load_bank_split(V2_DIR, rbank, split_name, include_test=inc_test)
                r_ato = rm[rm["fraud_type"] == EMERGING_PATTERN]
                assert len(r_ato) == entry["recipient_ato_count"]
                assert ax_camps.isdisjoint(set(r_ato["campaign_id"].dropna().astype(str)))
                assert ax_senders.isdisjoint(set(r_ato["sender_account_id"].astype(str)))
                assert ax_pairs.isdisjoint(
                    set(zip(r_ato["sender_account_id"].astype(str), r_ato["receiver_account_id"].astype(str)))
                )
                assert ax_tids.isdisjoint(set(r_ato["transaction_id"].astype(str)))

    def test_person3_replay_test_lockout_schema_features_and_categories(
        self,
        stage4_artifacts: dict[str, Any],
    ) -> None:
        """
        Verify `stage4_replay_p3.{json,csv}` schema safety, feature parity, zero test rows, and steps.

        Use: Ensures Person 3's end-to-end demo stream conforms strictly to ScoringTimeTransaction,
             33-feature ordering, zero metadata leakage, and all Stage 4 workflow states.
        How it works: Validates every JSON item against `transaction_schema_v1.json`, confirms zero
                      `Test_Jun` / `split=='test'` items (and zero overlap with test parquets), checks
                      33 finite float features against CSV & parquet, and verifies all categories/steps.
        Concepts: Contract-safe API replay validation & train/val vs test boundary enforcement.
        Places used: pytest Stage 4 Person 3 handoff gate.
        Output: Before: replay JSON, replay CSV, and transaction schema. After: verified replay contract.
        """
        replay_json: list[dict[str, Any]] = stage4_artifacts["replay_json"]
        replay_csv: pd.DataFrame = stage4_artifacts["replay_csv"]
        root_schema = stage4_artifacts["tx_schema"]
        tx_validator = jsonschema.Draft202012Validator(
            {
                "$schema": root_schema["$schema"],
                "$defs": root_schema["$defs"],
                "$ref": "#/$defs/ScoringTimeTransaction",
            }
        )

        assert stage4_artifacts["scenario_cfg"]["replay_export"]["include_test"] is False
        assert len(replay_json) > 0
        assert len(replay_json) == len(replay_csv)
        assert list(replay_csv["replay_index"]) == list(range(1, len(replay_json) + 1))

        # Collect Test_Jun transaction_ids read-only solely to prove zero replay leakage
        test_tids: set[str] = set()
        for bank in ALL_BANKS:
            _, _, tm = load_bank_split(V2_DIR, bank, "test", include_test=True)
            test_tids.update(tm["transaction_id"].astype(str))

        prev_key: tuple[str, str] | None = None
        seen_categories: set[str] = set()
        seen_steps: set[str] = set()
        val_banks_seen: set[str] = set()

        for idx, item in enumerate(replay_json):
            assert item["replay_index"] == idx + 1
            tx = item["transaction"]
            tx_validator.validate(tx)
            assert list(tx.keys()) == SCORING_TIME_COLUMNS
            assert FORBIDDEN_SCORING_KEYS.isdisjoint(set(tx.keys()))
            assert tx["transaction_id"] not in test_tids

            cur_key = (tx["timestamp"], tx["transaction_id"])
            if prev_key is not None:
                assert cur_key >= prev_key, f"Replay stream out of chronological order at index {idx + 1}"
            prev_key = cur_key

            dm = item["demo_metadata"]
            assert dm["split"] in {"train", "val"}
            assert dm["phase"] in {"T1_MarApr", "Val_May"}
            assert pd.Timestamp(tx["timestamp"]) < pd.Timestamp("2026-06-01 00:00:00")
            if dm["split"] == "val":
                val_banks_seen.add(tx["bank_id"])
            if item["event_category"] == "axis_t1_emerging_ato_pending_post_t1":
                assert dm["eligible_from_round"] == "PENDING_POST_T1"
                assert pd.Timestamp(dm["confirmed_at"]) > pd.Timestamp("2026-04-30 23:59:59")

            feats_dict = item["bank_local_features"]
            feats_ord = item["bank_local_features_ordered"]
            assert list(feats_dict.keys()) == FEATURE_COLUMNS
            assert FORBIDDEN_SCORING_KEYS.isdisjoint(set(feats_dict.keys()))
            assert len(feats_ord) == 33
            assert all(isinstance(v, (int, float)) and np.isfinite(v) for v in feats_ord)
            assert feats_ord == [feats_dict[c] for c in FEATURE_COLUMNS]

            csv_row = replay_csv.iloc[idx]
            assert str(csv_row["transaction_id"]) == tx["transaction_id"]
            assert str(csv_row["event_category"]) == item["event_category"]
            assert str(csv_row["expected_workflow_step"]) == dm["expected_workflow_step"]
            np.testing.assert_allclose(
                np.asarray(feats_ord, dtype=np.float64),
                csv_row[FEATURE_COLUMNS].to_numpy(dtype=np.float64),
                rtol=1e-12,
                atol=1e-12,
            )

            seen_categories.add(str(item["event_category"]))
            seen_steps.add(str(dm["expected_workflow_step"]))

        expected_categories = {
            "axis_t1_genuine",
            "axis_t1_false_positive_rejected",
            "axis_t1_known_fraud",
            "axis_t1_emerging_ato_triage",
            "axis_t1_emerging_ato_dispute",
            "axis_t1_emerging_ato_pending_post_t1",
            "recipient_val_genuine",
            "recipient_val_known_fraud",
            "recipient_val_emerging_ato",
        }
        expected_steps = {
            "1_score_normal_approve",
            "2_human_review_reject_false_positive",
            "2_confirm_known_fraud",
            "3_flag_and_confirm_emerging_ato_triage",
            "3_customer_dispute_confirm_emerging_ato",
            "4_pending_post_t1_excluded_from_train",
            "5_recipient_val_genuine_control",
            "5_recipient_val_known_fraud_retention",
            "5_recipient_val_emerging_ato_transfer",
        }
        assert seen_categories == expected_categories
        assert seen_steps == expected_steps
        assert val_banks_seen == set(RECIPIENT_BANKS)

    def test_resolve_arrival_round_and_summarize_bank_round_guards(
        self,
        stage4_artifacts: dict[str, Any],
        tmp_path: Any,
    ) -> None:
        """
        Verify `_resolve_arrival_round`, `build_person3_replay`, and `_summarize_bank_round` guards.

        Use: Confirms unresolved `None`/`NaT` cutoffs and out-of-range timestamps raise `ValueError`,
             and verifies `_summarize_bank_round` honors custom `target_pattern` and `pd.NA` safely.
        How it works: Tests `_resolve_arrival_round` with raw unresolved `R4` (`cutoff=None`),
                      `NaT` cutoff, and a post-`R8` May timestamp; calls `build_person3_replay`
                      with raw `configs/emerging_scenario_v1.json` into `tmp_path`; and invokes
                      `_summarize_bank_round` with a custom `target_pattern` and nullable `pd.NA`.
        Concepts: Fail-fast temporal boundary guards and null-safe parameterized pattern counting.
        Places used: pytest Stage 4 replay & manifest defensive unit tests.
        Output: Before: unresolved schedules, out-of-range dates, custom metadata. After: verified guards.
        """
        unresolved_cfg = stage4_artifacts["scenario_cfg"]
        resolved_sched = stage4_artifacts["timeline"]["round_schedule"]

        # Raw configs/emerging_scenario_v1.json has R4 cutoff=None -> must reject instead of falling through to R5
        with pytest.raises(ValueError, match="unresolved cutoff"):
            _resolve_arrival_round(pd.Timestamp("2026-03-02 00:00:00"), unresolved_cfg["rounds"])

        nat_sched = [dict(r) for r in resolved_sched]
        nat_sched[4] = {**nat_sched[4], "cutoff": pd.NaT}
        with pytest.raises(ValueError, match="non-finite/NaT cutoff"):
            _resolve_arrival_round(pd.Timestamp("2026-03-02 00:00:00"), nat_sched)

        # Past-R8 timestamp must raise instead of silently clamping to R8
        with pytest.raises(ValueError, match="out of range"):
            _resolve_arrival_round(pd.Timestamp("2026-05-01 00:00:00"), resolved_sched)

        # Valid R4 and R8 boundaries still resolve deterministically
        r4_cutoff = pd.Timestamp(next(r["cutoff"] for r in resolved_sched if r["round_id"] == "R4"))
        assert _resolve_arrival_round(r4_cutoff, resolved_sched) == "R4"
        assert _resolve_arrival_round(pd.Timestamp("2026-04-30 23:59:59"), resolved_sched) == "R8"

        # Calling build_person3_replay directly with unresolved scenario_cfg must fail clearly
        with pytest.raises(ValueError, match="unresolved cutoff"):
            build_person3_replay(
                v1_dir=os.path.join(_ROOT, "data", "versions", "dataset_v1"),
                v2_dir=V2_DIR,
                scenario_cfg=unresolved_cfg,
                canonical_timeline=stage4_artifacts["timeline"]["per_seed"]["42"],
                output_json=str(tmp_path / "replay.json"),
                output_csv=str(tmp_path / "replay.csv"),
            )

        # Custom target_pattern parameterization and pd.NA null safety in _summarize_bank_round
        custom_df = pd.DataFrame({
            "transaction_id": ["TX_1", "TX_2", "TX_3"],
            "timestamp": pd.to_datetime(["2026-03-05 10:00:00", "2026-03-05 11:00:00", "2026-03-05 12:00:00"]),
            "label": [0, 1, 1],
            "fraud_type": pd.Series([pd.NA, "rapid_burst", "custom_emerging_x"], dtype="string"),
        })
        summary = _summarize_bank_round(
            m_filt=custom_df,
            role="source_bank",
            excluded_t0_ato=0,
            excluded_t1_unconfirmed_ato=2,
            target_pattern="custom_emerging_x",
        )
        assert summary["genuine_rows"] == 1
        assert summary["fraud_rows"] == 2
        assert summary["emerging_ato_rows"] == 1
        assert summary["known_fraud_rows"] == 1
        assert summary["transaction_ids"] == ["TX_1", "TX_2", "TX_3"]


class TestReviewSimulatorAndLoaders:
    """
    Verify delayed-review timeline causality, seed 42 manifest reproducibility, and round DataLoaders.

    Use:
        Pytest test suite guarding offline delayed human-review simulation invariants, queue
        capacity constraints, deterministic seed reproduction, and PyTorch DataLoader contracts.
    What this class contains:
        Multi-seed timeline causality/capacity audits on `stage4_review_timeline_v1.json`,
        synthetic unit tests for `DelayedReviewSimulator` capacity overflow and `resolve_eligible_round`,
        deterministic seed 42 manifest reproduction, and contract checks on `load_round_bank_split`
        and `load_round_bank_dataloader`.
    Technologies used and why:
        PyTorch `DataLoader`, Pandas timestamps, and deterministic seeded `DelayedReviewSimulator`.
    Key design and overall design:
        Verifies both offline simulator invariants across seeds 42-44 and downstream FL loader
        tensor/column contracts without mutating any repository artifacts.
    """

    def test_timeline_causality_and_daily_capacity_across_seeds(
        self,
        stage4_artifacts: dict[str, Any],
    ) -> None:
        """
        Verify event timestamp causality and daily triage capacity <= 25 across seeds [42, 43, 44].

        Use: Ensures no simulated review event resolves earlier than occurrence or exceeds SLA caps.
        How it works: Parses every event's `occurred_at`, `flagged_at`, `confirmed_at` per seed,
                      asserts strict ordering, checks daily triage review histogram <= 25, and
                      verifies `eligible_from_round` matches `resolve_eligible_round`.
        Concepts: Causal delayed-label integrity and operational queue capacity verification.
        Places used: pytest Stage 4 simulator causality gate.
        Output: Before: stage4_review_timeline_v1.json. After: verified causality across 3 seeds.
        """
        tl = stage4_artifacts["timeline"]
        assert tl["val_split_touched"] is False
        assert tl["test_split_touched"] is False
        assert tl["seeds"] == EXPECTED_SEEDS
        assert tl["canonical_seed"] == 42

        sched = tl["round_schedule"]
        t1_end_ts = pd.Timestamp(stage4_artifacts["scenario_cfg"]["split_boundaries"]["t1_end"])

        for seed in EXPECTED_SEEDS:
            ps = tl["per_seed"][str(seed)]
            assert ps["daily_triage_stats"]["max_daily_capacity"] == 25
            assert ps["daily_triage_stats"]["max_daily_reviews_completed"] <= 25

            daily_counts: dict[Any, int] = {}
            for ev in ps["events"]:
                occ = pd.Timestamp(ev["occurred_at"])
                flg = pd.Timestamp(ev["flagged_at"])
                cnf = pd.Timestamp(ev["confirmed_at"])
                assert flg >= occ
                assert cnf > occ
                assert cnf > flg
                assert ev["eligible_from_round"] in {"R5", "R6", "R7", "R8", "PENDING_POST_T1"}
                assert ev["eligible_from_round"] == resolve_eligible_round(cnf, sched, t1_end_ts)
                if ev["confirmation_channel"] == "HUMAN_TRIAGE_REVIEW":
                    day_key = cnf.date()
                    daily_counts[day_key] = daily_counts.get(day_key, 0) + 1
                else:
                    assert ev["confirmation_channel"] == "CUSTOMER_DISPUTE_CHARGEBACK"
                    assert ev["delay_hours"] >= 168.0

            assert daily_counts
            assert max(daily_counts.values()) <= 25
            assert max(daily_counts.values()) == ps["daily_triage_stats"]["max_daily_reviews_completed"]

    def test_synthetic_review_simulator_overflow_dispute_and_scorer_guards(
        self,
        stage4_artifacts: dict[str, Any],
    ) -> None:
        """
        Verify `DelayedReviewSimulator` capacity overflow, dispute lag, and unfitted scorer guard.

        Use: Exercises queue overflow (>25 alerts/day) and boundary cutoffs directly in unit code.
        How it works: Feeds 30 same-day suspicious alerts + 1 unflagged late-April ATO into
                      `DelayedReviewSimulator`, checks overflow rollover to day+3 and `PENDING_POST_T1`,
                      and asserts `CausalPreEmergenceScorer().score_features(...)` fails before fit.
        Concepts: Deterministic queue overflow rollover and defensive API state validation.
        Places used: pytest Stage 4 simulator unit tests.
        Output: Before: synthetic T1 events & scores. After: verified overflow counts and guards.
        """
        sched = stage4_artifacts["timeline"]["round_schedule"]
        sim = DelayedReviewSimulator(round_schedule=sched, max_daily_reviews=25)

        n_flag = 30
        n_total = n_flag + 1
        meta = pd.DataFrame({
            "transaction_id": [f"TXN_SYN_{i:04d}" for i in range(n_total)],
            "bank_id": ["Axis"] * n_total,
            "timestamp": [pd.Timestamp("2026-03-05 10:00:00") + timedelta(minutes=i) for i in range(n_flag)]
            + [pd.Timestamp("2026-04-28 12:00:00")],
            "label": [0] * (n_flag - 2) + [1, 1, 1],
            "fraud_type": [None] * (n_flag - 2) + ["rapid_burst", EMERGING_PATTERN, EMERGING_PATTERN],
        })
        scores = {
            "fraud_probability": np.array([0.8] * n_flag + [0.05], dtype=np.float64),
            "mlp_flagged": np.array([True] * n_flag + [False], dtype=bool),
            "rule_flagged": np.array([False] * n_total, dtype=bool),
            "suspicious": np.array([True] * n_flag + [False], dtype=bool),
        }

        res_a = sim.simulate(meta, scores, seed=99)
        res_b = sim.simulate(meta, scores, seed=99)
        assert res_a == res_b
        assert res_a["daily_triage_stats"]["max_daily_reviews_completed"] == 25
        assert res_a["daily_triage_stats"]["overflow_delayed_items"] == 5
        assert res_a["pending_post_t1_ato_count"] == 1
        assert res_a["ato_cumulative_eligible_per_round"]["R4"] == 0
        assert res_a["ato_cumulative_eligible_per_round"]["R5"] == 1

        unfitted = CausalPreEmergenceScorer()
        with pytest.raises(RuntimeError):
            unfitted.score_features(pd.DataFrame(np.zeros((2, 33)), columns=FEATURE_COLUMNS))

        with pytest.raises(ValueError):
            DelayedReviewSimulator(round_schedule=sched, review_delay_hours=0.0)

    def test_delayed_review_simulator_jitter_bounds_and_fifo_spillover(
        self,
        stage4_artifacts: dict[str, Any],
    ) -> None:
        """
        Verify invalid jitter range rejections and chronological FIFO queue spillover across midnight.

        Use: Confirms `DelayedReviewSimulator` rejects malformed jitter ranges and prevents a later
             `candidate_ts` item from jumping ahead of an earlier `candidate_ts` item during overflow.
        How it works: Tests invalid `review_jitter_range`/`dispute_jitter_range` lengths, negative
                      bounds, inverted intervals, and non-finite floats, then runs `simulate()` with
                      `max_daily_reviews=1` and `seed=141` where `TX_FIFO_2` (`22:00` + 5.98h jitter ->
                      Mar 4) has a later `candidate_ts` than `TX_FIFO_3` (`23:30` + 0.01h -> Mar 3),
                      verifying `TX_FIFO_3` claims Mar 4 ahead of `TX_FIFO_2` (Mar 5). Also checks
                      `DEFAULT_SEEDS == (42, 43, 44)`.
        Concepts: Chronological candidate queue ordering and SLA hyperparameter validation.
        Places used: pytest Stage 4 simulator queue ordering & validation gate.
        Output: Before: invalid jitter inputs and midnight-crossing queue. After: verified FIFO order.
        """
        assert DEFAULT_SEEDS == (42, 43, 44)
        sched = stage4_artifacts["timeline"]["round_schedule"]

        for bad_jitter in [(0.0,), (0.0, 1.0, 2.0), (-0.5, 2.0), (5.0, 2.0), (0.0, float("nan")), (0.0, float("inf"))]:
            with pytest.raises(ValueError):
                DelayedReviewSimulator(round_schedule=sched, review_jitter_range=bad_jitter)  # type: ignore[arg-type]
            with pytest.raises(ValueError):
                DelayedReviewSimulator(round_schedule=sched, dispute_jitter_range=bad_jitter)  # type: ignore[arg-type]

        sim_fifo = DelayedReviewSimulator(
            round_schedule=sched,
            max_daily_reviews=1,
            review_delay_hours=48.0,
            review_jitter_range=(0.0, 6.0),
        )
        meta_fifo = pd.DataFrame({
            "transaction_id": ["TX_FIFO_1", "TX_FIFO_2", "TX_FIFO_3"],
            "bank_id": ["Axis", "Axis", "Axis"],
            "timestamp": pd.to_datetime([
                "2026-03-01 10:00:00",
                "2026-03-01 22:00:00",
                "2026-03-01 23:30:00",
            ]),
            "label": [0, 1, 1],
            "fraud_type": pd.Series([pd.NA, "rapid_burst", EMERGING_PATTERN], dtype="string"),
        })
        scores_fifo = {
            "fraud_probability": np.array([0.85, 0.90, 0.92], dtype=np.float64),
            "mlp_flagged": np.array([True, True, True], dtype=bool),
            "rule_flagged": np.array([False, False, False], dtype=bool),
            "suspicious": np.array([True, True, True], dtype=bool),
        }
        res_fifo = sim_fifo.simulate(meta_fifo, scores_fifo, seed=141)
        ev_by_id = {ev["transaction_id"]: ev for ev in res_fifo["events"]}
        # Seed 141 draws jitter [4.418, 5.984, 0.011] -> TX_FIFO_3 candidate is Mar 3 23:30 < TX_FIFO_2 Mar 4 03:59
        assert pd.Timestamp(ev_by_id["TX_FIFO_1"]["confirmed_at"]).strftime("%Y-%m-%d") == "2026-03-03"
        assert pd.Timestamp(ev_by_id["TX_FIFO_3"]["confirmed_at"]).strftime("%Y-%m-%d") == "2026-03-04"
        assert pd.Timestamp(ev_by_id["TX_FIFO_2"]["confirmed_at"]).strftime("%Y-%m-%d") == "2026-03-05"
        assert res_fifo["daily_triage_stats"]["overflow_delayed_items"] == 2

        # Verify non-ATO triage resolving before an R4 cutoff (e.g. Mar 4) does not trip ATO R4->R5 guard
        late_r4_sched = [
            {**r, "cutoff": "2026-03-04 12:00:00"} if r["round_id"] == "R4" else dict(r)
            for r in sched
        ]
        res_early = DelayedReviewSimulator(
            round_schedule=late_r4_sched, max_daily_reviews=25
        ).simulate(meta_fifo.iloc[[0]], {k: v[:1] for k, v in scores_fifo.items()}, seed=42)
        assert res_early["events"][0]["eligible_from_round"] == "R5"
        assert res_early["ato_cumulative_eligible_per_round"]["R4"] == 0

    def test_seed_42_deterministic_manifest_reproduction(
        self,
        stage4_artifacts: dict[str, Any],
    ) -> None:
        """
        Verify `round_manifests.json == round_manifests_seed_42.json` and builder determinism.

        Use: Proves canonical manifest reproduces identically from seed 42 simulation results.
        How it works: Compares on-disk `round_manifests.json` to `round_manifests_seed_42.json`,
                      then re-runs `build_round_manifests_for_seed` for seed 42 and checks equality.
        Concepts: Bitwise deterministic manifest generation.
        Places used: pytest Stage 4 reproducibility gate.
        Output: Before: seed 42 manifest & timeline. After: verified exact dictionary equality.
        """
        canonical = stage4_artifacts["canonical_manifest"]
        seed42_disk = stage4_artifacts["seed_manifests"][42]
        assert canonical == seed42_disk

        rebuilt = build_round_manifests_for_seed(
            v2_dir=V2_DIR,
            scenario_cfg=stage4_artifacts["scenario_cfg"],
            round_schedule=stage4_artifacts["timeline"]["round_schedule"],
            seed_timeline=stage4_artifacts["timeline"]["per_seed"]["42"],
        )
        assert rebuilt == canonical

    def test_round_bank_split_and_dataloader_contracts(
        self,
        stage4_artifacts: dict[str, Any],
        t0_preprocessor: CausalPreprocessor,
    ) -> None:
        """
        Verify `load_round_bank_split` and `load_round_bank_dataloader` feature/tensor/ATO gates.

        Use: Validates Person 2's round-filtered FL data pipeline across R4 (0 ATO) and R8 (ATO > 0).
        How it works: Checks strict 33 `FEATURE_COLUMNS` in `X`, loads `R4` & `R8` Axis DataLoaders
                      plus `R8` recipient (`Kotak`), verifies `(B, 33)`/`(B, 1)` `float32` finite
                      tensors, deterministic shuffling, zero ATO in R4, and confirmed ATO in R8.
        Concepts: Contract-compliant FL client batching with causal round label gating.
        Places used: pytest Stage 4 Person 2 DataLoader gate.
        Output: Before: scenario dir & T0 scaler. After: verified tensor shapes, dtypes, and positives.
        """
        canonical = stage4_artifacts["canonical_manifest"]
        x_r4, y_r4, m_r4 = load_round_bank_split(SCENARIO_DIR, V2_DIR, SOURCE_BANK, "R4")
        assert list(x_r4.columns) == FEATURE_COLUMNS
        assert len(x_r4.columns) == 33
        assert FORBIDDEN_SCORING_KEYS.isdisjoint(set(x_r4.columns))
        assert "transaction_id" not in x_r4.columns
        assert "bank_id" not in x_r4.columns
        assert int((y_r4["y_pat_possible_account_takeover"] == 1).sum()) == 0
        assert int((m_r4["fraud_type"] == EMERGING_PATTERN).sum()) == 0

        _, y_r8, m_r8 = load_round_bank_split(canonical, V2_DIR, SOURCE_BANK, "R8")
        expected_r8_ato = canonical["rounds"]["R8"]["banks"][SOURCE_BANK]["emerging_ato_rows"]
        assert expected_r8_ato > 0
        assert int((y_r8["y_pat_possible_account_takeover"] == 1).sum()) == expected_r8_ato
        assert int((m_r8["fraud_type"] == EMERGING_PATTERN).sum()) == expected_r8_ato

        dl_r4 = load_round_bank_dataloader(
            SCENARIO_DIR, V2_DIR, SOURCE_BANK, "R4", t0_preprocessor, batch_size=256, shuffle=False
        )
        assert len(dl_r4.dataset) == len(x_r4)
        xb4, yb4 = next(iter(dl_r4))
        assert xb4.shape == (256, 33) and xb4.dtype == torch.float32
        assert yb4.shape == (256, 1) and yb4.dtype == torch.float32
        assert torch.isfinite(xb4).all()
        total_pos_r4 = int(sum(float(yb.sum().item()) for _, yb in dl_r4))
        assert total_pos_r4 == canonical["rounds"]["R4"]["banks"][SOURCE_BANK]["known_fraud_rows"]

        dl_r8 = load_round_bank_dataloader(
            SCENARIO_DIR, V2_DIR, SOURCE_BANK, "R8", t0_preprocessor, batch_size=256, shuffle=True, seed=42
        )
        dl_r8_dup = load_round_bank_dataloader(
            SCENARIO_DIR, V2_DIR, SOURCE_BANK, "R8", t0_preprocessor, batch_size=256, shuffle=True, seed=42
        )
        xb8, yb8 = next(iter(dl_r8))
        xb8_dup, yb8_dup = next(iter(dl_r8_dup))
        assert xb8.shape == (256, 33) and xb8.dtype == torch.float32
        assert yb8.shape == (256, 1) and yb8.dtype == torch.float32
        assert torch.isfinite(xb8).all()
        assert torch.equal(xb8, xb8_dup) and torch.equal(yb8, yb8_dup)
        total_pos_r8 = int(sum(float(yb.sum().item()) for _, yb in dl_r8))
        assert total_pos_r8 == canonical["rounds"]["R8"]["banks"][SOURCE_BANK]["fraud_rows"]
        assert total_pos_r8 == canonical["rounds"]["R8"]["banks"][SOURCE_BANK]["known_fraud_rows"] + expected_r8_ato

        dl_kotak_r8 = load_round_bank_dataloader(
            SCENARIO_DIR, V2_DIR, "Kotak", "R8", t0_preprocessor, batch_size=256, shuffle=False
        )
        kotak_pos_r8 = int(sum(float(yb.sum().item()) for _, yb in dl_kotak_r8))
        assert kotak_pos_r8 == canonical["rounds"]["R8"]["banks"]["Kotak"]["known_fraud_rows"]

        with pytest.raises(KeyError):
            load_round_bank_split(canonical, V2_DIR, SOURCE_BANK, "R99")
        with pytest.raises(KeyError):
            load_round_bank_split(canonical, V2_DIR, "UnknownBank", "R4")
        with pytest.raises(TypeError):
            load_round_bank_split(123, V2_DIR, SOURCE_BANK, "R4")  # type: ignore[arg-type]
        with pytest.raises(TypeError):
            load_round_bank_dataloader(SCENARIO_DIR, V2_DIR, SOURCE_BANK, "R4", "not_a_scaler")  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            load_round_bank_dataloader(SCENARIO_DIR, V2_DIR, SOURCE_BANK, "R4", t0_preprocessor, batch_size=0)


class TestEmergingMetricsEngine:
    """
    Unit tests for Stage 4 emerging-fraud evaluation, transfer, delay, and comparison tables.

    Use:
        Pytest unit suite guarding stratified emerging-vs-known metrics, forgetting boundaries,
        adaptation delay math, and heterogeneous comparison table normalization.
    What this class contains:
        Comprehensive verification of `evaluate_scope_with_patterns`,
        `compute_cross_bank_transfer_summary`, `compute_adaptation_delay`, and
        `build_stage4_comparison_table` including boundary conditions and error guards.
    Technologies used and why:
        Pure NumPy, Pandas, and JSON roundtrip checks without touching disk artifacts.
    Key design and overall design:
        Tests analytical accuracy and defensive guards across edge inputs (0 emerging rows,
        missing columns, -0.05 vs -0.050001 forgetting trigger, unachieved gain, empty trace,
        and heterogeneous arm schemas).
    """

    def test_evaluate_scope_with_patterns_valid_and_edge_cases(self) -> None:
        """
        Verify `evaluate_scope_with_patterns` on mixed patterns, 0 ATO, missing columns, and empty inputs.

        Use: Confirms emerging vs known fraud metrics compute accurately without NaNs or KeyErrors.
        How it works: Evaluates mixed known+ATO inputs, zero-ATO inputs, metadata missing
                      `fraud_type`/`label`, genuine-only labels, empty arrays, and NaN error checks.
        Concepts: Stratified emerging-vs-known evaluation and defensive edge-case handling.
        Places used: pytest Stage 4 metrics unit suite.
        Output: Before: synthetic labels/probs/meta. After: verified JSON-safe metric dicts.
        """
        y_true, y_prob, meta_df = _synthetic_scope_inputs(
            n_genuine=90,
            n_emg=10,
            known_counts={"abnormal_spending": 4, "rapid_burst": 4},
            emg_prob=0.90,
            known_prob=0.80,
            gen_prob=0.10,
        )
        # Put 4 genuine rows at 0.35 (4/90 = 4.44% > 2% FPR), 2 emerging & 1 known at 0.20
        y_prob[:4] = 0.35
        y_prob[-2:] = 0.20
        y_prob[90] = 0.20
        res = evaluate_scope_with_patterns(y_true, y_prob, meta_df, threshold=0.5)
        assert res["emerging"]["count"] == 10
        assert res["emerging"]["detected"] == 8
        assert res["emerging"]["recall_at_op"] == pytest.approx(0.8)
        assert res["emerging"]["emerging_ap"] > 0.8
        assert res["emerging"]["emerging_recall_at_2pct_fpr"] == pytest.approx(0.8)
        assert res["known"]["known_total_count"] == 8
        assert res["known"]["known_total_detected"] == 7
        assert res["known"]["known_micro_recall"] == pytest.approx(7 / 8)
        assert res["known"]["known_macro_recall"] == pytest.approx((0.75 + 1.0) / 2.0)
        assert res["known"]["n_present_known_patterns"] == 2
        json.dumps(res)

        # Edge 1: 0 emerging positives
        y0, p0, m0 = _synthetic_scope_inputs(n_genuine=40, n_emg=0, known_counts={"fan_in": 4})
        res0 = evaluate_scope_with_patterns(y0, p0, m0, threshold=0.5)
        assert res0["emerging"]["count"] == 0
        assert res0["emerging"]["recall_at_op"] == 0.0
        assert res0["emerging"]["emerging_ap"] == 0.0
        assert res0["known"]["known_macro_recall"] == pytest.approx(1.0)

        # Edge 2: missing fraud_type & label columns in meta_df
        res_no_pat = evaluate_scope_with_patterns(y_true, y_prob, pd.DataFrame({"row_id": range(len(y_true))}))
        assert res_no_pat["per_pattern"] == {}
        assert res_no_pat["emerging"]["count"] == 0
        assert res_no_pat["known"]["known_macro_recall"] == 0.0

        # Edge 3: genuine-only and empty input
        y_gen = np.zeros(20, dtype=np.int64)
        p_gen = np.linspace(0.01, 0.3, 20)
        res_gen = evaluate_scope_with_patterns(y_gen, p_gen, pd.DataFrame({"fraud_type": [None] * 20}), threshold=0.5)
        assert res_gen["overall"]["n_positives"] == 0
        assert res_gen["emerging"]["count"] == 0
        assert res_gen["known"]["known_total_count"] == 0

        res_empty = evaluate_scope_with_patterns(
            np.array([], dtype=np.int64),
            np.array([], dtype=np.float64),
            pd.DataFrame({"fraud_type": []}),
        )
        assert res_empty["overall"]["n_samples"] == 0
        json.dumps(res_empty)

        # Edge 4: mismatched meta_df["label"] must never desync per-pattern/known recall from y_true
        mismatched_meta = meta_df.copy()
        mismatched_meta["label"] = 1 - mismatched_meta["label"]
        mismatched_snapshot = mismatched_meta["label"].copy()
        res_mismatch = evaluate_scope_with_patterns(y_true, y_prob, mismatched_meta, threshold=0.5)
        assert res_mismatch["known"]["known_macro_recall"] == pytest.approx(res["known"]["known_macro_recall"])
        assert res_mismatch["known"]["known_total_count"] == res["known"]["known_total_count"]
        assert res_mismatch["emerging"]["emerging_ap"] == pytest.approx(res["emerging"]["emerging_ap"])
        assert res_mismatch["per_pattern"] == res["per_pattern"]
        assert mismatched_meta["label"].equals(mismatched_snapshot)

        with pytest.raises(ValueError):
            evaluate_scope_with_patterns(y_true, y_prob[:-1], meta_df)
        bad_p = y_prob.copy()
        bad_p[0] = np.nan
        with pytest.raises(ValueError):
            evaluate_scope_with_patterns(y_true, bad_p, meta_df)

    def test_cross_bank_transfer_forgetting_boundary_and_missing_bank_guard(self) -> None:
        """
        Verify transfer gain, worst-bank selection, `-0.05` forgetting threshold, and missing banks.

        Use: Ensures catastrophic forgetting triggers strictly at `delta < -0.05` and missing banks
             are cleanly reported rather than crashing evaluation pipelines.
        How it works: Constructs per-bank scope dicts testing exact gain/worst-bank math, checks
                      `delta = -0.05` (`False`) vs `delta = -0.050001` (`True`), and omits Kotak/Axis.
        Concepts: Cross-bank transfer delta, worst-silo equity, and strict forgetting threshold.
        Places used: pytest Stage 4 transfer summary unit suite.
        Output: Before: per-bank before/after eval dicts. After: verified transfer & forgetting flags.
        """
        def _fake_scope(emg_r: float, known_r: float, emg_ap: float = 0.5, ov_ap: float = 0.6, fpr: float = 0.01) -> dict[str, Any]:
            """
            Construct minimal synthetic per-bank scope dict for transfer summary tests.

            Use: Supplies concise mock outputs matching `evaluate_scope_with_patterns` schema.
            How it works: Populates `overall`, `emerging`, and `known` scalar dicts from arguments.
            Concepts: Lightweight test fixture helper for cross-bank transfer metrics.
            Places used: test_cross_bank_transfer_forgetting_boundary_and_missing_bank_guard().
            Output: Before: scalar metric floats. After: nested scope evaluation dictionary.
            """
            return {
                "overall": {"average_precision": ov_ap, "fpr": fpr},
                "emerging": {"recall_at_op": emg_r, "emerging_ap": emg_ap, "emerging_recall_at_2pct_fpr": emg_r},
                "known": {"known_macro_recall": known_r, "known_micro_recall": known_r, "known_ap": ov_ap},
            }

        before = {
            "Axis": _fake_scope(0.20, 0.80),
            "HDFC": _fake_scope(0.10, 0.80, emg_ap=0.20),
            "ICICI": _fake_scope(0.20, 0.80, emg_ap=0.30),
            "Kotak": _fake_scope(0.10, 0.80, emg_ap=0.25),
            "SBI": _fake_scope(0.00, 0.80, emg_ap=0.15),
        }
        after_exact_boundary = {
            "Axis": _fake_scope(0.75, 0.82),
            "HDFC": _fake_scope(0.50, 0.75, emg_ap=0.55),       # delta == -0.05 -> False
            "ICICI": _fake_scope(0.60, 0.80, emg_ap=0.65),      # delta == 0.00 -> False
            "Kotak": _fake_scope(0.40, 0.78, emg_ap=0.45),      # delta == -0.02 -> False
            "SBI": _fake_scope(0.30, 0.79, emg_ap=0.40),        # worst recipient
        }
        summary = compute_cross_bank_transfer_summary(before, after_exact_boundary)
        assert summary["mean_recipient_emerging_recall_before"] == pytest.approx(0.10)
        assert summary["mean_recipient_emerging_recall_after"] == pytest.approx(0.45)
        assert summary["mean_recipient_transfer_gain"] == pytest.approx(0.35)
        assert summary["worst_recipient_bank_after"] == "SBI"
        assert summary["worst_recipient_emerging_recall_after"] == pytest.approx(0.30)
        assert summary["per_recipient_bank"]["HDFC"]["forgetting_detected"] is False
        assert summary["any_forgetting_detected"] is False
        assert summary["source_bank_summary"]["present"] is True
        assert summary["source_bank_summary"]["emerging_gain"] == pytest.approx(0.55)
        json.dumps(summary)

        # Trigger forgetting strictly past -0.05 (delta = -0.050001)
        after_forget = dict(after_exact_boundary)
        after_forget["HDFC"] = _fake_scope(0.50, 0.749999, emg_ap=0.55)
        summary_f = compute_cross_bank_transfer_summary(before, after_forget)
        assert summary_f["per_recipient_bank"]["HDFC"]["forgetting_detected"] is True
        assert summary_f["any_forgetting_detected"] is True

        # Missing recipient bank and missing source bank guard
        partial_after = {"HDFC": after_exact_boundary["HDFC"], "ICICI": after_exact_boundary["ICICI"]}
        summary_partial = compute_cross_bank_transfer_summary(before, partial_after)
        assert summary_partial["recipient_banks_evaluated"] == ["HDFC", "ICICI"]
        assert summary_partial["missing_recipient_banks"] == ["Kotak", "SBI"]
        assert summary_partial["source_bank_summary"]["present"] is False
        assert compute_cross_bank_transfer_summary({}, {})["worst_recipient_bank_after"] is None

    def test_adaptation_delay_exact_unachieved_and_empty_trace(self) -> None:
        """
        Verify `compute_adaptation_delay` lag decomposition, unachieved `None`s, and empty trace guard.

        Use: Tests exact math for `confirmation_lag`, `post_release_rounds_to_gain`, and `total_delay`.
        How it works: Evaluates an 8-round trace achieving gain at R6, a per-bank trace never meeting
                      `threshold_gain`, and an empty `[]` trace.
        Concepts: Confirmation lag vs FL propagation delay decomposition.
        Places used: pytest Stage 4 adaptation delay unit suite.
        Output: Before: round trace lists. After: verified delay metrics and `None` safety.
        """
        trace = [
            {"round_id": "R1", "mean_recipient_emerging_recall": 0.08, "worst_recipient_emerging_recall": 0.00},
            {"round_id": "R2", "mean_recipient_emerging_recall": 0.09, "worst_recipient_emerging_recall": 0.02},
            {"round_id": "R3", "mean_recipient_emerging_recall": 0.10, "worst_recipient_emerging_recall": 0.05},
            {"round_id": "R4", "mean_recipient_emerging_recall": 0.10, "worst_recipient_emerging_recall": 0.05},
            {"round_id": "R5", "mean_recipient_emerging_recall": 0.12, "worst_recipient_emerging_recall": 0.08},
            {"round_id": "R6", "mean_recipient_emerging_recall": 0.25, "worst_recipient_emerging_recall": 0.15},
            {"round_id": "R7", "mean_recipient_emerging_recall": 0.42, "worst_recipient_emerging_recall": 0.30},
            {"round_id": "R8", "mean_recipient_emerging_recall": 0.40, "worst_recipient_emerging_recall": 0.28},
        ]
        res = compute_adaptation_delay(trace, occurrence_round="R4", release_round="R5", threshold_gain=0.05)
        assert res["baseline_round_id"] == "R3"
        assert res["pre_emergence_recall"] == pytest.approx(0.10)
        assert res["confirmation_lag_rounds"] == 1
        assert res["first_gain_round"] == "R6"
        assert res["post_release_rounds_to_gain"] == 1
        assert res["total_adaptation_delay_rounds"] == 2
        assert res["peak_transfer_round"] == "R7"
        assert res["peak_mean_recipient_emerging_recall"] == pytest.approx(0.42)
        assert res["peak_transfer_gain"] == pytest.approx(0.32)
        assert res["achieved"] is True
        assert len(res["per_round_trajectory"]) == 8
        json.dumps(res)

        # Unachieved trace using raw per_bank dicts
        def _per_bank(r: float) -> dict[str, dict[str, Any]]:
            """
            Build synthetic per-bank emerging recall dictionary for adaptation delay tests.

            Use: Generates uniform `RECIPIENT_BANKS` scope entries at recall `r` for round traces.
            How it works: Maps each bank in `RECIPIENT_BANKS` to a minimal nested dict with
                          `emerging.recall_at_op = r`.
            Concepts: Mock per-bank round evaluation map for adaptation-delay parsing.
            Places used: test_adaptation_delay_exact_unachieved_and_empty_trace().
            Output: Before: recall float `r`. After: `{bank: scope_dict}` dictionary.
            """
            return {b: {"emerging": {"recall_at_op": r}, "overall": {}, "known": {}} for b in RECIPIENT_BANKS}

        flat_trace = [
            {"round_id": "R3", "by_bank": _per_bank(0.10)},
            {"round_id": "R4", "by_bank": _per_bank(0.10)},
            {"round_id": "R5", "by_bank": _per_bank(0.12)},
            {"round_id": "R6", "by_bank": _per_bank(0.13)},
        ]
        unach = compute_adaptation_delay(flat_trace, threshold_gain=0.10)
        assert unach["achieved"] is False
        assert unach["confirmation_lag_rounds"] == 1
        assert unach["first_gain_round"] is None
        assert unach["post_release_rounds_to_gain"] is None
        assert unach["total_adaptation_delay_rounds"] is None

        # Empty trace guard
        empty_res = compute_adaptation_delay([])
        assert empty_res["achieved"] is False
        assert empty_res["confirmation_lag_rounds"] is None
        assert empty_res["first_gain_round"] is None
        assert empty_res["post_release_rounds_to_gain"] is None
        assert empty_res["total_adaptation_delay_rounds"] is None
        assert empty_res["per_round_trajectory"] == []
        json.dumps(empty_res)

    def test_build_stage4_comparison_table_heterogeneous_arms_and_json_safe(self) -> None:
        """
        Verify `build_stage4_comparison_table` normalizes heterogeneous arms and stays JSON-safe.

        Use: Ensures Stage 4/5 comparison matrices accept local, transfer, pooled, and flat inputs.
        How it works: Feeds all 5 canonical arm schemas (raw bank map, transfer summary before,
                      `by_bank` wrapper after, wrapped `transfer_summary`, pooled scope) plus a custom
                      flat row, checks exact 9-column alignment, gain backfill, and error guards.
        Concepts: Polymorphic arm normalization for Stage 4-5 experiment reporting.
        Places used: pytest Stage 4 comparison table unit suite.
        Output: Before: heterogeneous arms dict. After: uniform 9-column JSON-serializable list.
        """
        def _scope(emg: float, known: float, ap: float = 0.5, fpr: float = 0.01) -> dict[str, Any]:
            """
            Create minimal synthetic scope dictionary for comparison table normalization tests.

            Use: Builds mock `evaluate_scope_with_patterns`-shaped payloads with controlled scalars.
            How it works: Returns a 3-key dictionary (`overall`, `emerging`, `known`) populated from
                          the provided recall, AP, and FPR values.
            Concepts: Compact test fixture builder for heterogeneous schema normalization.
            Places used: test_build_stage4_comparison_table_heterogeneous_arms_and_json_safe().
            Output: Before: scalar metric floats. After: synthetic scope dictionary.
            """
            return {
                "overall": {"average_precision": ap, "fpr": fpr},
                "emerging": {"recall_at_op": emg, "emerging_ap": ap, "emerging_recall_at_2pct_fpr": emg},
                "known": {"known_macro_recall": known, "known_micro_recall": known, "known_ap": ap},
            }

        before_map = {"Axis": _scope(0.15, 0.80), **{b: _scope(0.10, 0.80) for b in RECIPIENT_BANKS}}
        after_map = {
            "Axis": _scope(0.75, 0.82),
            "HDFC": _scope(0.45, 0.79),
            "ICICI": _scope(0.55, 0.81),
            "Kotak": _scope(0.35, 0.78),
            "SBI": _scope(0.45, 0.80),
        }
        transfer_sum = compute_cross_bank_transfer_summary(before_map, after_map)

        arms = {
            "recipient_local_only_before": before_map,
            "fedavg_before": {**transfer_sum, "phase": "before"},
            "fedavg_after": {"by_bank": after_map},  # triggers transfer_gain backfill vs fedavg_before
            "ckks_fedavg_after": {"transfer_summary": transfer_sum},
            "centralized_non_private_ref": _scope(0.65, 0.85, ap=0.70, fpr=0.015),
            "custom_metrics_arm": {"metrics": after_map},
            "custom_flat_arm": {
                "mean_recipient_emerging_recall": 0.50,
                "worst_recipient_emerging_recall": 0.40,
                "source_emerging_recall": 0.70,
                "mean_recipient_transfer_gain": 0.40,
            },
        }
        table = build_stage4_comparison_table(arms)
        assert [r["arm_name"] for r in table] == [
            "recipient_local_only_before",
            "fedavg_before",
            "fedavg_after",
            "ckks_fedavg_after",
            "centralized_non_private_ref",
            "custom_metrics_arm",
            "custom_flat_arm",
        ]
        custom_metrics_row = next(r for r in table if r["arm_name"] == "custom_metrics_arm")
        assert custom_metrics_row["mean_recipient_emerging_recall"] == pytest.approx(0.45)
        assert custom_metrics_row["source_emerging_recall"] == pytest.approx(0.75)
        expected_cols = {
            "arm_name",
            "privacy_scope",
            "source_emerging_recall",
            "mean_recipient_emerging_recall",
            "worst_recipient_emerging_recall",
            "mean_recipient_transfer_gain",
            "mean_recipient_known_macro_recall",
            "mean_recipient_ap",
            "mean_recipient_fpr",
        }
        for row in table:
            assert set(row.keys()) == expected_cols

        fedavg_after_row = next(r for r in table if r["arm_name"] == "fedavg_after")
        assert fedavg_after_row["mean_recipient_emerging_recall"] == pytest.approx(0.45)
        assert fedavg_after_row["worst_recipient_emerging_recall"] == pytest.approx(0.35)
        assert fedavg_after_row["mean_recipient_transfer_gain"] == pytest.approx(0.35)

        ckks_row = next(r for r in table if r["arm_name"] == "ckks_fedavg_after")
        assert ckks_row["mean_recipient_transfer_gain"] == pytest.approx(0.35)

        serialized = json.dumps(table)
        assert isinstance(serialized, str)


class TestMultiSourceRapidBurstAndAllBanksFeeds:
    """
    End-to-end integration tests for configurable multi-source, rapid_burst, and 5-bank feeds.

    Use:
        Verifies Requirements #1 (configurable source banks), #2 (alternative target pattern like
        `rapid_burst` with `fan_out|rapid_burst` co-tag isolation), and #5 (bank-local delayed
        confirmation feeds for all 5 banks) strictly inside an isolated `tmp_path` fixture.
    What this class contains:
        Synthetic 5-bank v1+v2 builder and assertions over `build_emerging_scenario` manifests,
        per-bank JSON confirmation feeds, zero T1 unconfirmed fraud leakage, zero co-tag leakage,
        and dynamic `run_stage4_protocol` execution.
    Technologies used and why:
        Pandas, PyTorch (`FedShieldMLP`), `build_dataset_v2`, `build_emerging_scenario`, and
        `run_stage4_protocol` in an isolated `tmp_path`.
    Key design and overall design:
        Builds a compact realistic 5-bank synthetic corpus containing genuine rows, known fraud,
        `fan_out|rapid_burst` co-tagged fraud, and `rapid_burst` events across T0/T1/Val/Test
        with disjoint actors across splits so end-to-end assertions execute in seconds.
    """

    def test_multi_source_rapid_burst_all_banks_feeds_and_protocol(self, tmp_path: Any) -> None:
        """
        Verify multi-source `rapid_burst` scenario with co-tag exclusion and 5-bank delayed feeds.

        Use: Confirms zero co-tag/T1-unconfirmed fraud leakage across all 5 banks, per-bank feed
             serialization, recipient zero-target quarantine, and `run_stage4_protocol` support.
        How it works: Synthesizes a 5-bank dataset across T0/T1/Val/Test, builds `v2`, generates an
                      `emerging_scenario` targeting `rapid_burst` at `["HDFC", "SBI"]` with
                      `confirmations_mode="all_banks"` and `exclude_co_tagged_target_from_known=True`,
                      audits feeds/manifests/audit JSON, and executes `run_stage4_protocol` on `Val_May`.
        Concepts: Multi-source dynamic emergence, co-tag isolation, and per-bank delayed triage.
        Places used: pytest Stage 4 upgrade verification suite.
        Output: Before: tmp_path. After: verified manifests, 5 feeds, audit JSON, and Val metrics.
        """
        from src.fraud_ml.data.build_dataset_v2 import build_dataset_v2

        banks = ["Axis", "HDFC", "ICICI", "Kotak", "SBI"]
        rows: list[tuple[Any, ...]] = []
        tx_counter = 1

        def _add_row(ts_str: str, bank: str, snd: str, rcv: str, amt: float, lbl: int, ftype: Any, ptags: Any, cmp_id: Any) -> None:
            """
            Append one synthetic scoring-and-metadata tuple to the local test corpus buffer.

            Use: Eliminates repetitive transaction tuple assembly in multi-source Stage 4 fixture construction.
            How it works: Formats sequential `TXN_{n:08d}_00000001` ID and appends canonical 13-column tuple.
            Concepts: Compact test fixture row emission.
            Places used: test_multi_source_rapid_burst_all_banks_feeds_and_protocol().
            Output: Before: scalar field args. After: extends `rows` list in place.
            """
            nonlocal tx_counter
            rows.append((
                f"TXN_{tx_counter:08d}_00000001", ts_str, bank, snd, rcv,
                amt, "INR", "UPI", "p2p_transfer", lbl, ftype, ptags, cmp_id,
            ))
            tx_counter += 1

        rng = np.random.default_rng(123)
        # Build T0 (Jan-Feb), T1 (Mar-Apr), Val (May), Test (Jun) across all 5 banks with disjoint fraud actors
        for b_idx, bank in enumerate(banks):
            other_b = banks[(b_idx + 1) % len(banks)]
            # T0 genuine + known abnormal_spending + co-tagged fan_out + held-out rapid_burst
            for i in range(18):
                day = 2 + (i % 25)
                snd = f"SYN_{bank}_G_{i % 6:03d}"
                rcv = f"SYN_{other_b}_G_{(i + 1) % 6:03d}"
                _add_row(f"2026-01-{day:02d} 10:{i % 60:02d}:00", bank, snd, rcv, float(600 + 20 * i), 0, None, None, None)
            for j in range(3):
                _add_row(
                    f"2026-02-{5 + j:02d} 12:00:00", bank,
                    f"SYN_{bank}_K0_{j}", f"SYN_{other_b}_K0_{j}", float(15000 + j * 100),
                    1, "abnormal_spending", "abnormal_spending", f"CMP_K0_{bank}_{j}",
                )
            _add_row(
                f"2026-02-15 14:00:00", bank,
                f"SYN_{bank}_FO0", f"SYN_{other_b}_FO0", 12000.0,
                1, "fan_out", "fan_out|rapid_burst", f"CMP_FO0_{bank}",
            )
            _add_row(
                f"2026-02-18 16:00:00", bank,
                f"SYN_{bank}_RB0", f"SYN_{other_b}_RB0", 4000.0,
                1, "rapid_burst", "rapid_burst", f"CMP_RB0_{bank}",
            )

            # T1 genuine + T1 known fraud (early Mar & late Apr) + co-tagged + emerging rapid_burst
            for i in range(14):
                day = 3 + (i % 24)
                month = 3 if i < 8 else 4
                snd = f"SYN_{bank}_G_{i % 6:03d}"
                rcv = f"SYN_{other_b}_G_{(i + 2) % 6:03d}"
                _add_row(f"2026-{month:02d}-{day:02d} 11:{i % 60:02d}:00", bank, snd, rcv, float(700 + rng.integers(10, 90)), 0, None, None, None)
            # Known fraud in T1 (early Mar -> confirms by R5/R6; late Apr 30 -> PENDING_POST_T1)
            _add_row(
                "2026-03-08 09:00:00", bank,
                f"SYN_{bank}_K1E", f"SYN_{other_b}_K1E", 18000.0,
                1, "abnormal_spending", "abnormal_spending", f"CMP_K1E_{bank}",
            )
            _add_row(
                "2026-04-30 18:00:00", bank,
                f"SYN_{bank}_K1L", f"SYN_{other_b}_K1L", 19000.0,
                1, "abnormal_spending", "abnormal_spending", f"CMP_K1L_{bank}",
            )
            _add_row(
                "2026-03-12 13:00:00", bank,
                f"SYN_{bank}_FO1", f"SYN_{other_b}_FO1", 14000.0,
                1, "fan_out", "fan_out|rapid_burst", f"CMP_FO1_{bank}",
            )
            _add_row(
                "2026-03-05 10:00:00", bank,
                f"SYN_{bank}_RB1E", f"SYN_{other_b}_RB1E", 5500.0,
                1, "rapid_burst", "rapid_burst", f"CMP_RB1E_{bank}",
            )
            _add_row(
                "2026-04-29 22:00:00", bank,
                f"SYN_{bank}_RB1L", f"SYN_{other_b}_RB1L", 6000.0,
                1, "rapid_burst", "rapid_burst", f"CMP_RB1L_{bank}",
            )

            # Val_May & Test_Jun genuine + known + rapid_burst with completely disjoint actor IDs
            for split_m, tag_p in ((5, "VAL"), (6, "TST")):
                for i in range(10):
                    _add_row(
                        f"2026-{split_m:02d}-{3 + i:02d} 12:00:00", bank,
                        f"SYN_{bank}_{tag_p}G_{i % 4:02d}", f"SYN_{other_b}_{tag_p}G_{(i + 1) % 4:02d}",
                        float(800 + i * 25), 0, None, None, None,
                    )
                _add_row(
                    f"2026-{split_m:02d}-10 15:00:00", bank,
                    f"SYN_{bank}_{tag_p}K", f"SYN_{other_b}_{tag_p}K", 17000.0,
                    1, "abnormal_spending", "abnormal_spending", f"CMP_{tag_p}K_{bank}",
                )
                _add_row(
                    f"2026-{split_m:02d}-15 17:00:00", bank,
                    f"SYN_{bank}_{tag_p}RB", f"SYN_{other_b}_{tag_p}RB", 6500.0,
                    1, "rapid_burst", "rapid_burst", f"CMP_{tag_p}RB_{bank}",
                )

        cols = [
            "transaction_id", "timestamp", "bank_id", "sender_account_id", "receiver_account_id",
            "amount", "currency", "transaction_type", "merchant_category",
            "label", "fraud_type", "pattern_tags", "campaign_id",
        ]
        full_df = pd.DataFrame(rows, columns=cols).sort_values(["timestamp", "transaction_id"]).reset_index(drop=True)
        v1_dir = tmp_path / "syn_v1"
        v2_dir = tmp_path / "syn_v2"
        v1_dir.mkdir()
        full_df[SCORING_TIME_COLUMNS].to_csv(v1_dir / "transactions.csv", index=False)
        full_df[["transaction_id", "label", "fraud_type", "pattern_tags", "campaign_id"]].to_csv(
            v1_dir / "evaluation_metadata.csv", index=False
        )
        (v1_dir / "sample_p3_requests.json").write_text(json.dumps([{
            "example_category": "genuine_daytime",
            "payload": {col: (float(full_df.iloc[0][col]) if col == "amount" else str(full_df.iloc[0][col])) for col in SCORING_TIME_COLUMNS},
        }]), encoding="utf-8")

        build_dataset_v2(
            v1_dir=str(v1_dir),
            v2_dir=str(v2_dir),
            source_banks="HDFC,SBI",
            target_pattern="rapid_burst",
            dataset_version="syn_multi_v2",
        )

        # Configure rapid_burst at ["HDFC", "SBI"] with 5-bank local delayed feeds
        base_cfg = _read_json(os.path.join(_ROOT, "configs", "emerging_rapid_burst_hdfc_allbanks_v2.json"))
        base_cfg["scenario_id"] = "test_multi_rb_allbanks"
        base_cfg["source_banks"] = ["HDFC", "SBI"]
        base_cfg["source_bank"] = "HDFC"
        base_cfg["recipient_banks"] = ["Axis", "ICICI", "Kotak"]
        base_cfg["seeds"] = [42]
        base_cfg["canonical_seed"] = 42
        base_cfg["review_simulator"]["scorer_model"]["oof_folds"] = 2
        base_cfg["review_simulator"]["scorer_model"]["oof_epochs"] = 2
        base_cfg["review_simulator"]["scorer_model"]["full_epochs"] = 2
        cfg_path = tmp_path / "multi_rb_cfg.json"
        cfg_path.write_text(json.dumps(base_cfg, indent=2), encoding="utf-8")

        tl_path = tmp_path / "timeline_multi.json"
        rep_json = tmp_path / "replay_multi.json"
        rep_csv = tmp_path / "replay_multi.csv"
        res = build_emerging_scenario(
            scenario_cfg_path=str(cfg_path),
            v1_dir=str(v1_dir),
            v2_dir=str(v2_dir),
            timeline_json=str(tl_path),
            replay_json_override=str(rep_json),
            replay_csv_override=str(rep_csv),
        )
        assert res["source_banks"] == ["HDFC", "SBI"]
        assert res["recipient_banks"] == ["Axis", "ICICI", "Kotak"]
        assert res["target_pattern"] == "rapid_burst"
        assert res["confirmations_mode"] == "all_banks"
        assert res["independence_all_zero_overlap"] is True

        scenario_dir = tmp_path / "syn_v2" / "scenarios" / "test_multi_rb_allbanks"
        manifest = _read_json(str(scenario_dir / "round_manifests_seed_42.json"))
        audit = _read_json(str(scenario_dir / "independence_audit.json"))
        assert manifest["manifest_version"] == "2.0.0"
        assert audit["co_tagged_known_rows"]["zero_co_tagged_leakage_verified"] is True
        assert audit["co_tagged_known_rows"]["r1_r3_leaked_rows"] == 0
        assert audit["co_tagged_known_rows"]["recipient_r1_r8_leaked_rows"] == 0

        # Check all 5 per-bank feed files and recipient zero-target quarantine
        feed_idx = _read_json(str(scenario_dir / "feeds" / "feed_index_seed_42.json"))
        assert set(feed_idx["banks"].keys()) == set(banks)
        for bank in banks:
            feed = _read_json(str(scenario_dir / "feeds" / f"{bank}_confirmations_seed_42.json"))
            assert feed["scorer_scope"] == "bank_local"
            assert feed["zero_recipient_target_exposure"] is True
            if bank in ("HDFC", "SBI"):
                assert any(e["review_outcome"] in {"CONFIRMED_EMERGING_ATO", "CONFIRMED_EMERGING_TARGET"} for e in feed["confirmed_events"])
            else:
                assert all(e["ground_truth_fraud_type"] != "rapid_burst" for e in feed["confirmed_events"])
                assert all(e["review_outcome"] == "CONFIRMED_KNOWN_FRAUD" or e["review_outcome"] == "FALSE_POSITIVE_REJECTED" for e in feed["confirmed_events"])

        # R4 has zero T1 fraud at all 5 banks; late-Apr K1L stays excluded as unconfirmed/pending
        for bank in banks:
            assert manifest["rounds"]["R4"]["banks"][bank]["known_fraud_rows"] >= 3  # T0 only
            r4_tids = set(manifest["rounds"]["R4"]["banks"][bank]["transaction_ids"])
            assert not any(
                full_df.set_index("transaction_id").loc[t, "timestamp"].startswith("2026-03")
                and int(full_df.set_index("transaction_id").loc[t, "label"]) == 1
                for t in r4_tids
            )
            r8_info = manifest["rounds"]["R8"]["banks"][bank]
            assert r8_info["excluded_t1_unconfirmed_known_rows"] >= 1

        # End-to-end dynamic Stage 4 protocol on configurable multi-source rapid_burst scenario
        ckpt_path = tmp_path / "init_tmp.pt"
        torch.manual_seed(42)
        FedShieldMLP(input_dim=33, hidden_dims=(64, 32), dropout=0.15).save_checkpoint(str(ckpt_path))
        proto_res = run_stage4_protocol(
            v2_dir=str(v2_dir),
            scenario_dir=str(scenario_dir),
            init_ckpt=str(ckpt_path),
            output_json=str(tmp_path / "stage4_proto.json"),
            seeds=[42],
            fedavg_local_epochs=1,
            ref_epochs=1,
        )
        assert proto_res["target_pattern"] == "rapid_burst"
        assert proto_res["source_banks"] == ["HDFC", "SBI"]
        assert proto_res["confirmations_mode"] == "all_banks"
        assert proto_res["test_split_touched"] is False
        assert len(proto_res["canonical_comparison_table"]) == 6
        assert build_stage4_comparison_table({}) == []

        with pytest.raises(TypeError):
            build_stage4_comparison_table({"bad_arm": ["not", "a", "dict"]})
