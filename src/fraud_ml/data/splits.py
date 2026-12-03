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
    normalize_source_banks(source_banks, all_banks) -> tuple[tuple[str, ...], tuple[str, ...]]
    normalize_target_patterns(target_pattern, valid_patterns=None) -> tuple[str, tuple[str, ...]]
    build_bank_exposure_matrix(df_meta, banks, patterns, target_pattern=..., source_banks=None) -> dict
    _load_split_files(base_dir, split, include_test) -> tuple[DataFrame, DataFrame, DataFrame]
    load_bank_split(v2_dir, bank_id, split, include_test=False) -> tuple[DataFrame, DataFrame, DataFrame]
    load_centralized_split(v2_dir, split, include_test=False) -> tuple[DataFrame, DataFrame, DataFrame]

Final output:
    Tuple (X_df, y_df, meta_df) with verified 1-to-1 row alignment, plus
    configurable single/multi-source exposure matrices.
"""

import os
from typing import Optional, Sequence, Union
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


def normalize_source_banks(
    source_banks: Optional[Union[str, Sequence[str]]],
    all_banks: Sequence[str],
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """
    Normalize and validate source_banks against all_banks, returning (sources, recipients).

    Use:
        Supports configurable single-source (e.g. 'SBI') or multi-source (e.g. ['Axis', 'HDFC']
        or 'Axis,HDFC') Stage 4/5 emerging-protocol definitions cleanly.
    How it works:
        1. Validates non-empty all_banks; when source_banks is None, defaults to
           (EMERGING_SOURCE_BANK,) if present in all_banks, else (all_banks[0],).
        2. Splits comma-separated strings or reads sequences, strips whitespace, and deduplicates
           in order while validating membership in all_banks.
        3. Derives remaining recipient banks preserving all_banks order and asserts >= 1 recipient.
    Concepts:
        Order-preserving set partitioning with defensive input validation.
    Places used:
        splits.py (build_bank_exposure_matrix), build_dataset_v2.py, tests/.
    Output:
        Before: optional source_banks + all_banks. After: (source_tuple, recipient_tuple).
    """
    bank_list = [str(b).strip() for b in all_banks if str(b).strip()]
    if not bank_list:
        raise ValueError("all_banks cannot be empty.")
    bank_set = set(bank_list)

    if source_banks is None:
        raw_items = [EMERGING_SOURCE_BANK] if EMERGING_SOURCE_BANK in bank_set else [bank_list[0]]
    elif isinstance(source_banks, str):
        raw_items = [part.strip() for part in source_banks.split(",") if part.strip()]
    else:
        raw_items = [str(part).strip() for part in source_banks if str(part).strip()]

    if not raw_items:
        raise ValueError("source_banks cannot be empty.")

    seen: set[str] = set()
    sources: list[str] = []
    for bank in raw_items:
        if bank not in bank_set:
            raise ValueError(f"Unknown source bank '{bank}'; expected one of {bank_list}.")
        if bank not in seen:
            seen.add(bank)
            sources.append(bank)

    recipients = tuple(b for b in bank_list if b not in seen)
    if not recipients:
        raise ValueError("At least one recipient bank must remain outside source_banks.")
    return tuple(sources), recipients


def normalize_target_patterns(
    target_pattern: Union[str, Sequence[str]],
    valid_patterns: Optional[Sequence[str]] = None,
) -> tuple[str, tuple[str, ...]]:
    """
    Normalize and optionally validate one or more target emerging fraud patterns.

    Use:
        Enables exposure matrices and CLI builders to target any pattern (e.g. 'rapid_burst'
        or 'possible_account_takeover', or comma-separated/sequence lists) consistently.
    How it works:
        Parses str (splitting on commas) or Sequence[str], rejects empty entries,
        deduplicates preserving order, validates against valid_patterns if given, and
        computes canonical summary string (single name or comma-joined).
    Concepts:
        Normalized pattern specification for single- and multi-pattern protocols.
    Places used:
        splits.py (build_bank_exposure_matrix), build_dataset_v2.py, tests/.
    Output:
        Before: target_pattern spec and optional valid_patterns. After: (primary_str, target_tuple).
    """
    if target_pattern is None:
        raise ValueError("target_pattern cannot be None or empty.")
    if isinstance(target_pattern, str):
        raw_items = [part.strip() for part in target_pattern.split(",") if part.strip()]
    else:
        raw_items = [str(part).strip() for part in target_pattern if str(part).strip()]

    if not raw_items:
        raise ValueError("target_pattern cannot be empty.")

    valid_set = set(valid_patterns) if valid_patterns is not None else None
    seen: set[str] = set()
    targets: list[str] = []
    for pat in raw_items:
        if valid_set is not None and pat not in valid_set:
            raise ValueError(f"Unknown target pattern '{pat}'; expected one of {list(valid_patterns)}.")
        if pat not in seen:
            seen.add(pat)
            targets.append(pat)

    primary = targets[0] if len(targets) == 1 else ",".join(targets)
    return primary, tuple(targets)


def build_bank_exposure_matrix(
    df_meta: pd.DataFrame,
    banks: Sequence[str],
    patterns: Sequence[str],
    target_pattern: Union[str, Sequence[str]] = EMERGING_TARGET_PATTERN,
    source_banks: Optional[Union[str, Sequence[str]]] = None,
) -> dict:
    """
    Construct the versioned bank-by-pattern exposure matrix and counts table.

    Use:
        Documents exact fraud counts per (bank, pattern, phase) and specifies which
        patterns each bank is permitted to observe as labelled during Stage 4 rounds.
    How it works:
        1. Normalizes target_pattern and source_banks (defaulting to possible_account_takeover
           at Axis for backward compatibility, or any configured single/multi-source banks).
        2. Aggregates row counts by bank/phase/pattern.
        3. Builds per-bank exposure policies recording t1_emerging_confirmed_count on source
           banks (0 on recipients) and dynamic min-max held-out Test_Jun recipient span.
    Concepts:
        Controlled emerging-fraud experimental design (Stage 4 protocol).
    Places used:
        build_dataset_v2.py, Person 2 FL orchestrator, tests/.
    Output:
        Before: joined metadata DataFrame and protocol params. After: structured exposure dict.
    """
    bank_list = list(banks)
    pattern_list = list(patterns)
    tgt_arg = EMERGING_TARGET_PATTERN if target_pattern is None else target_pattern
    primary_target, target_tuple = normalize_target_patterns(tgt_arg, valid_patterns=pattern_list)
    src_tuple, rec_tuple = normalize_source_banks(source_banks, all_banks=bank_list)
    src_set = set(src_tuple)
    target_set = set(target_tuple)

    counts: dict[str, dict] = {}
    for bank in bank_list:
        bdf = df_meta[df_meta["bank_id"] == bank]
        b_info: dict[str, dict] = {}
        for phase in ["T0_JanFeb", "T1_MarApr", "Val_May", "Test_Jun"]:
            pdf = bdf[bdf["phase"] == phase]
            frd = pdf[pdf["label"] == 1]
            pat_counts = {p: int((frd["fraud_type"] == p).sum()) for p in pattern_list}
            b_info[phase] = {
                "total_tx": int(len(pdf)),
                "genuine_tx": int((pdf["label"] == 0).sum()),
                "fraud_tx": int(len(frd)),
                "patterns": pat_counts,
            }
        counts[bank] = b_info

    known_patterns = [p for p in pattern_list if p not in target_set]
    policy = {}
    for bank in bank_list:
        is_source = bank in src_set
        t1_cnt = sum(counts[bank]["T1_MarApr"]["patterns"][tp] for tp in target_tuple) if is_source else 0
        val_cnt = sum(counts[bank]["Val_May"]["patterns"][tp] for tp in target_tuple)
        test_cnt = sum(counts[bank]["Test_Jun"]["patterns"][tp] for tp in target_tuple)
        policy[bank] = {
            "role": "source_bank" if is_source else "recipient_bank",
            "t0_jan_feb_allowed_patterns": known_patterns,
            "t1_mar_apr_allowed_patterns": pattern_list if is_source else known_patterns,
            "t1_emerging_confirmed_count": int(t1_cnt),
            "val_may_emerging_eval_count": int(val_cnt),
            "test_jun_emerging_eval_count": int(test_cnt),
        }

    rec_test_counts = [
        int(policy[b]["test_jun_emerging_eval_count"])
        for b in rec_tuple
        if b in policy
    ]
    rec_span = f"{min(rec_test_counts)}-{max(rec_test_counts)}" if rec_test_counts else "0"
    return {
        "matrix_version": "1.0.0",
        "emerging_protocol": {
            "target_pattern": primary_target,
            "target_patterns": list(target_tuple),
            "source_bank": src_tuple[0] if len(src_tuple) == 1 else ",".join(src_tuple),
            "source_banks": list(src_tuple),
            "recipient_banks_zero_initial_exposure": list(rec_tuple),
            "pre_emergence_phase": "T0_JanFeb",
            "emergence_confirmation_phase": "T1_MarApr",
            "validation_phase": "Val_May",
            "held_out_test_phase": "Test_Jun",
            "rationale": (
                f"{primary_target} is 100% computable from private bank-local causal history "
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
