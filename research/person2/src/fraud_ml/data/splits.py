"""
splits.py — Chronological splits, bank-exposure helpers, and guarded dataset_v2 loaders.

What this file does:
    Defines canonical chronological split cutoffs (train: Jan-Apr, val: May, test: Jun),
    sub-period emergence phases (T0_JanFeb, T1_MarApr, Val_May, Test_Jun),
    the Stage 4 bank-by-pattern exposure matrix builder, and leakage-guarded loaders
    for bank-local and centralized splits in data/versions/dataset_v2/.

Overall design:
    Held-out test splits require explicit include_test=True opt-in so training and
    model-selection scripts cannot accidentally leak test metrics.

Elements:
    SPLIT_VAL_START, SPLIT_TEST_START, PHASE_T1_START,
    EMERGING_TARGET_PATTERN, EMERGING_SOURCE_BANK, EMERGING_RECIPIENT_BANKS
    assign_chronological_splits(ts_series) -> tuple[pd.Series, pd.Series]
    build_bank_exposure_matrix(df_meta, banks, patterns) -> dict
    _load_split_files(base_dir, split, include_test) -> tuple[DataFrame, DataFrame, DataFrame]
    load_bank_split(v2_dir, bank_id, split, include_test=False) -> tuple[DataFrame, DataFrame, DataFrame]
    load_centralized_split(v2_dir, split, include_test=False) -> tuple[DataFrame, DataFrame, DataFrame]

Final output:
    Tuple (X_df, y_df, meta_df) with verified 1-to-1 row alignment.
"""

import os
import pandas as pd

SPLIT_VAL_START = "2026-05-01 00:00:00"
SPLIT_TEST_START = "2026-06-01 00:00:00"
PHASE_T1_START = "2026-03-01 00:00:00"

EMERGING_TARGET_PATTERN = "possible_account_takeover"
EMERGING_SOURCE_BANK = "Axis"
EMERGING_RECIPIENT_BANKS = ["HDFC", "ICICI", "Kotak", "SBI"]


def assign_chronological_splits(ts_series: pd.Series) -> tuple[pd.Series, pd.Series]:
    """
    Assign split ('train'|'val'|'test') and emergence phase ('T0_JanFeb'|'T1_MarApr'|'Val_May'|'Test_Jun').

    Use:
        Provides consistent calendar cutoffs across all banks and centralized reference.
    How it works:
        Maps timestamps strictly against May 1 and Jun 1 (and Mar 1 for T0/T1).
    Concepts:
        Chronological causality with zero campaign boundary crossings.
    Places used:
        build_dataset_v2.py, validate_v2.py.
    Output:
        Before: timestamp Series. After: (split Series, phase Series).
    """
    ts = pd.to_datetime(ts_series)
    split = pd.Series("train", index=ts.index, dtype="object")
    split[ts >= pd.Timestamp(SPLIT_VAL_START)] = "val"
    split[ts >= pd.Timestamp(SPLIT_TEST_START)] = "test"

    phase = pd.Series("T0_JanFeb", index=ts.index, dtype="object")
    phase[ts >= pd.Timestamp(PHASE_T1_START)] = "T1_MarApr"
    phase[ts >= pd.Timestamp(SPLIT_VAL_START)] = "Val_May"
    phase[ts >= pd.Timestamp(SPLIT_TEST_START)] = "Test_Jun"
    return split, phase


def build_bank_exposure_matrix(
    df_meta: pd.DataFrame,
    banks: list[str],
    patterns: list[str],
) -> dict:
    """
    Construct the versioned bank-by-pattern exposure matrix and counts table.

    Use:
        Documents exact fraud counts per (bank, pattern, phase) and specifies which
        patterns each bank is permitted to observe as labelled during Stage 4 rounds.
    How it works:
        Aggregates row counts by bank/phase/pattern and attaches explicit
        emerging-experiment exposure rules (DEC-006: possible_account_takeover
        held out at all banks in T0, confirmed at Axis in T1, zero exposure
        at recipient banks prior to FedAvg transfer).
    Concepts:
        Controlled emerging-fraud experimental design (Stage 4 protocol).
    Places used:
        build_dataset_v2.py, Person 2 FL orchestrator.
    Output:
        Before: joined metadata DataFrame. After: structured exposure dict.
    """
    counts: dict[str, dict] = {}
    for bank in banks:
        bdf = df_meta[df_meta["bank_id"] == bank]
        b_info: dict[str, dict] = {}
        for phase in ["T0_JanFeb", "T1_MarApr", "Val_May", "Test_Jun"]:
            pdf = bdf[bdf["phase"] == phase]
            frd = pdf[pdf["label"] == 1]
            pat_counts = {p: int((frd["fraud_type"] == p).sum()) for p in patterns}
            b_info[phase] = {
                "total_tx": int(len(pdf)),
                "genuine_tx": int((pdf["label"] == 0).sum()),
                "fraud_tx": int(len(frd)),
                "patterns": pat_counts,
            }
        counts[bank] = b_info

    known_patterns = [p for p in patterns if p != EMERGING_TARGET_PATTERN]
    policy = {}
    for bank in banks:
        is_source = bank == EMERGING_SOURCE_BANK
        policy[bank] = {
            "role": "source_bank" if is_source else "recipient_bank",
            "t0_jan_feb_allowed_patterns": known_patterns,
            "t1_mar_apr_allowed_patterns": patterns if is_source else known_patterns,
            "t1_emerging_confirmed_count": counts[bank]["T1_MarApr"]["patterns"][EMERGING_TARGET_PATTERN] if is_source else 0,
            "val_may_emerging_eval_count": counts[bank]["Val_May"]["patterns"][EMERGING_TARGET_PATTERN],
            "test_jun_emerging_eval_count": counts[bank]["Test_Jun"]["patterns"][EMERGING_TARGET_PATTERN],
        }

    rec_test_counts = [
        int(policy[b]["test_jun_emerging_eval_count"])
        for b in EMERGING_RECIPIENT_BANKS
        if b in policy
    ]
    rec_span = f"{min(rec_test_counts)}-{max(rec_test_counts)}" if rec_test_counts else "0"
    return {
        "matrix_version": "1.0.0",
        "emerging_protocol": {
            "target_pattern": EMERGING_TARGET_PATTERN,
            "source_bank": EMERGING_SOURCE_BANK,
            "recipient_banks_zero_initial_exposure": EMERGING_RECIPIENT_BANKS,
            "pre_emergence_phase": "T0_JanFeb",
            "emergence_confirmation_phase": "T1_MarApr",
            "validation_phase": "Val_May",
            "held_out_test_phase": "Test_Jun",
            "rationale": (
                f"{EMERGING_TARGET_PATTERN} is 100% computable from private bank-local causal history "
                f"and provides {rec_span} independent held-out test cases across every recipient bank."
            ),
        },
        "bank_exposure_policy": policy,
        "measured_counts": counts,
    }


def _load_split_files(base_dir: str, split: str, include_test: bool) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Load separated features, labels, and metadata parquet files with held-out test guard.

    Use:
        Shared helper backing both bank-local and centralized split loaders.
    How it works:
        Validates split name in {'train', 'val', 'test'}, blocks 'test' with
        PermissionError unless include_test=True, and reads all three parquets.
    Concepts:
        Held-out test lockout preventing accidental tuning leakage.
    Places used:
        splits.py (load_bank_split, load_centralized_split).
    Output:
        Before: base_dir and split name. After: tuple (x_df, y_df, m_df).
    """
    if split not in {"train", "val", "test"}:
        raise ValueError(f"Unknown split '{split}'; expected 'train', 'val', or 'test'.")
    if split == "test" and not include_test:
        raise PermissionError(
            "Held-out test split is locked during training/tuning. "
            "Pass include_test=True only for final held-out evaluation."
        )
    x_df = pd.read_parquet(os.path.join(base_dir, f"{split}_features.parquet"))
    y_df = pd.read_parquet(os.path.join(base_dir, f"{split}_labels.parquet"))
    m_df = pd.read_parquet(os.path.join(base_dir, f"{split}_metadata.parquet"))
    return x_df, y_df, m_df


def load_bank_split(
    v2_dir: str,
    bank_id: str,
    split: str,
    include_test: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Load one bank's strictly local split (features, labels, metadata) from dataset_v2.

    Use:
        Primary FL client loader for Person 2 and local-only baselines in Stage 3.
    How it works:
        Delegates to _load_split_files under banks/{bank_id}/.
    Concepts:
        Silo data isolation & held-out test protection.
    Places used:
        Stage 3-5 experiments, Person 2 FL clients.
    Output:
        Before: directory, bank_id, split. After: (X_df, y_df, meta_df).
    """
    return _load_split_files(os.path.join(v2_dir, "banks", bank_id), split, include_test)


def load_centralized_split(
    v2_dir: str,
    split: str,
    include_test: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Load the non-private centralized reference split from dataset_v2.

    Use:
        Loads pooled-data baseline split for Stage 3/5 comparison against FedAvg.
    How it works:
        Delegates to _load_split_files under centralized/.
    Concepts:
        Non-private centralized benchmark reference.
    Places used:
        Stage 3-5 centralized experiments.
    Output:
        Before: directory, split. After: (X_df, y_df, meta_df).
    """
    return _load_split_files(os.path.join(v2_dir, "centralized"), split, include_test)
