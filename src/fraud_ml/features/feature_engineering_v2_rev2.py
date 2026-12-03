"""
feature_engineering_v2_rev2.py — Revised 47-feature causal extractor (v2.1.0-candidate).

What this file does:
    Implements the separately versioned `v2_47_rev2` candidate feature contract
    (`FEATURE_CONTRACT_V2_REV2_VERSION = "2.1.0-candidate"`) resolving both blocking
    defects discovered during Stage 5B causal verification without modifying frozen `v1`
    (`feature_engineering.py`), original `v2_47` (`feature_engineering_v2.py`), or
    sealed Population 999:
      1. Settlement / Posting Availability Enforcement (Defect 1): `build_bank_depositor_inflow_ledger_rev2`
         and `Group 2b` features require explicit settlement status (`SETTLED`/`POSTED`/etc.)
         and explicit posting availability timestamp (`available_at`/`posted_at`/`settled_at`/etc.),
         never falling back to sender-side initiation `timestamp`. Pending, unsettled, null-posted,
         and future-posted (`avail_ts >= decision_ts`) credits are strictly excluded. Missing ledgers
         fail closed by default (`on_missing_settlement_ledger="raise"`), while an explicit
         `"unavailable_cold_start"` mode separates unavailable simulator schemas from confirmed-empty
         ledgers (`CONFIRMED_EMPTY` vs `UNAVAILABLE_MISSING_SETTLEMENT_SCHEMA`).
      2. Full Nanosecond Precision & Consistent Non-ID Event Ordering (Defect 2): Computes ALL 47
         features natively in UTC nanosecond precision (`as_unit("ns")`) using one strict
         `event_time < decision_time` causal boundary in both batch and online inference without
         truncating to seconds or assuming arbitrary `transaction_id` strings establish chronology.

Overall design:
    - Normalizes all timestamps via `_normalize_utc_naive` and converts to `int64` UTC nanoseconds.
    - Sorts events strictly by nanosecond timestamp (`kind="mergesort"`), processes equal-timestamp
      events as simultaneous atomic batches that cannot see one another, and commits post-timestamp
      updates in deterministic value-sorted order (symmetric `mean` for simultaneous `prev_amt` and
      `max` for simultaneous `last_inflow_amt`), guaranteeing `0.0` permutation drift and bit-exact
      batch/online parity.
    - Preserves `eval_pop_seed_999_SEALED` quarantine via fail-closed `PermissionError`.

Elements:
    FEATURE_CONTRACT_V2_REV2_VERSION, SETTLEMENT_AVAILABILITY_TIME_ALIASES,
    SETTLEMENT_STATUS_ALIASES, SETTLED_STATUS_VALUES, UNSETTLED_STATUS_VALUES,
    CONTINUOUS_FEATURE_COLUMNS_V2_47_REV2, BINARY_FEATURE_COLUMNS_V2_47_REV2,
    FEATURE_COLUMNS_V2_47_REV2, build_bank_depositor_inflow_ledger_rev2,
    engineer_features_v2_47_rev2, engineer_single_transaction_v2_47_rev2,
    build_v2_47_rev2_splits_for_population.

Final output:
    47-column finite causal DataFrames, explicit ledger audit metadata, and development-only
    `v2_47_rev2` Parquet partitions.
"""

import bisect
from collections import defaultdict, deque
import json
import math
import os
from typing import Any, Optional, Sequence, Union

import numpy as np
import pandas as pd

from src.fraud_ml.data.build_dataset_v2 import DEFAULT_LABEL_CFG, build_label_frame
from src.fraud_ml.data.splits import assign_chronological_splits
from src.fraud_ml.features.feature_engineering import (
    BINARY_FEATURE_COLUMNS,
    CONTINUOUS_FEATURE_COLUMNS,
    MERCHANT_CATEGORY_VOCAB,
    REQUIRED_INPUT_COLUMNS,
    TRANSACTION_TYPE_VOCAB,
    _evict_window,
    _normalize_utc_naive,
)

FEATURE_CONTRACT_V2_REV2_VERSION = "2.1.0-candidate"
DEFAULT_ALL_BANKS: tuple[str, ...] = ("Axis", "HDFC", "ICICI", "Kotak", "SBI")

_NS_PER_SEC = 1_000_000_000
_WIN_10M_NS = 600 * _NS_PER_SEC
_WIN_1H_NS = 3600 * _NS_PER_SEC
_WIN_24H_NS = 86400 * _NS_PER_SEC
_WIN_1800S_NS = 1800 * _NS_PER_SEC
_DEFAULT_RECENCY_SEC = float(30 * 86400)

_TX_TYPE_INDEX = {t: i for i, t in enumerate(TRANSACTION_TYPE_VOCAB)}
_MCAT_INDEX = {c: i for i, c in enumerate(MERCHANT_CATEGORY_VOCAB)}

SETTLEMENT_AVAILABILITY_TIME_ALIASES: tuple[str, ...] = (
    "available_at",
    "posted_at",
    "settled_at",
    "posting_availability_time",
    "availability_timestamp",
    "settlement_timestamp",
)
SETTLEMENT_STATUS_ALIASES: tuple[str, ...] = ("settlement_status", "posting_status", "status")
BOOLEAN_SETTLED_ALIASES: tuple[str, ...] = ("is_settled", "is_posted", "settled")
SETTLED_STATUS_VALUES: frozenset[str] = frozenset({"SETTLED", "POSTED", "CLEARED", "COMPLETED", "AVAILABLE"})
UNSETTLED_STATUS_VALUES: frozenset[str] = frozenset({
    "PENDING",
    "INITIATED",
    "UNSETTLED",
    "IN_FLIGHT",
    "HOLD",
    "HELD",
    "PROCESSING",
    "FAILED",
    "CANCELLED",
    "CANCELED",
    "REJECTED",
    "REVERSED",
})

GROUP1_BEHAVIORAL_COLUMNS: tuple[str, ...] = (
    "sender_txn_count_10m",
    "sender_distinct_receivers_10m",
    "sender_amount_sum_10m",
    "amount_log_zscore_sender",
    "amount_vs_sender_median_ratio",
    "amount_mad_zscore_sender",
    "amount_ratio_vs_prev_sender_tx",
    "sender_hour_abs_diff_from_mean",
    "sender_pair_prior_count",
)

GROUP2B_DEPOSITOR_INFLOW_COLUMNS: tuple[str, ...] = (
    "sender_recent_inflow_count_10m",
    "sender_recent_inflow_sum_10m",
    "sender_recent_max_inflow_10m",
    "outflow_to_last_inflow_ratio",
    "log_seconds_since_last_inflow_to_sender",
)

CONTINUOUS_FEATURE_COLUMNS_V2_47_REV2: tuple[str, ...] = (
    tuple(CONTINUOUS_FEATURE_COLUMNS) + GROUP1_BEHAVIORAL_COLUMNS + GROUP2B_DEPOSITOR_INFLOW_COLUMNS
)
BINARY_FEATURE_COLUMNS_V2_47_REV2: tuple[str, ...] = tuple(BINARY_FEATURE_COLUMNS)
FEATURE_COLUMNS_V2_47_REV2: list[str] = (
    list(CONTINUOUS_FEATURE_COLUMNS_V2_47_REV2) + list(BINARY_FEATURE_COLUMNS_V2_47_REV2)
)


def _to_utc_epoch_ns(ts_series: pd.Series, field_name: str = "timestamp") -> tuple[pd.Series, np.ndarray]:
    """
    Parse timestamps cleanly to UTC tz-naive and convert to exact int64 nanoseconds.

    Use: Preserves full subsecond timestamp precision across pandas 2/3 without second truncation.
    How it works: Normalizes via `_normalize_utc_naive`, rejects nulls, and casts `.dt.as_unit('ns')`
                  to `int64` POSIX nanoseconds.
    Concepts: Full-precision UTC chronological epoch representation.
    Places used: `_filter_settled_inflows()`, `engineer_features_v2_47_rev2()`,
                 `engineer_single_transaction_v2_47_rev2()`.
    Output: Before: timestamp Series. After: `(utc_naive_dt_series, int64_ns_ndarray)`.
    """
    if ts_series.isna().any():
        raise ValueError(f"Null values not permitted in timestamp column '{field_name}'.")
    dt_series = _normalize_utc_naive(ts_series)
    if dt_series.isna().any():
        raise ValueError(f"Unparseable values in timestamp column '{field_name}'.")
    ns_arr = dt_series.dt.as_unit("ns").astype("int64").to_numpy()
    return dt_series, ns_arr


def _resolve_settlement_columns(
    df: pd.DataFrame,
    availability_time_col: Optional[str] = None,
    status_col: Optional[str] = None,
) -> tuple[Optional[str], Optional[str]]:
    """
    Resolve explicit posting-availability timestamp and settlement-status column names.

    Use: Detects valid bank-ledger settlement metadata without ever substituting initiation `timestamp`.
    How it works: Validates caller overrides when supplied; otherwise scans canonical alias tuples
                  and checks for conflicting multiple availability columns when present.
    Concepts: Explicit schema resolution preventing silent fallback to sender initiation timestamps.
    Places used: `build_bank_depositor_inflow_ledger_rev2()`, `_filter_settled_inflows()`.
    Output: Before: DataFrame & optional overrides. After: `(avail_col_or_None, status_col_or_None)`.
    """
    if availability_time_col is not None:
        if availability_time_col not in df.columns:
            raise ValueError(f"Specified availability_time_col '{availability_time_col}' not found in ledger.")
        avail_col: Optional[str] = availability_time_col
    else:
        found_avail = [c for c in SETTLEMENT_AVAILABILITY_TIME_ALIASES if c in df.columns]
        avail_col = found_avail[0] if found_avail else None

    if status_col is not None:
        if status_col not in df.columns:
            raise ValueError(f"Specified status_col '{status_col}' not found in ledger.")
        st_col: Optional[str] = status_col
    else:
        found_st = [c for c in (*SETTLEMENT_STATUS_ALIASES, *BOOLEAN_SETTLED_ALIASES) if c in df.columns]
        st_col = found_st[0] if found_st else None

    return avail_col, st_col


def _settled_status_mask(series: pd.Series, col_name: str) -> np.ndarray:
    """
    Evaluate which ledger rows carry a confirmed settled/posted status.

    Use: Excludes pending, initiated, failed, cancelled, or null ledger rows cleanly.
    How it works: Evaluates boolean `is_settled`/`is_posted`/`settled` columns strictly against `True`
                  and string status columns against `SETTLED_STATUS_VALUES`, rejecting unknown strings.
    Concepts: Fail-closed settlement status filtering.
    Places used: `build_bank_depositor_inflow_ledger_rev2()`, `_filter_settled_inflows()`.
    Output: Before: status Series & column name. After: boolean ndarray of settled rows.
    """
    if col_name in BOOLEAN_SETTLED_ALIASES or pd.api.types.is_bool_dtype(series.dtype):
        out = np.zeros(len(series), dtype=bool)
        for idx, val in enumerate(series.tolist()):
            if val is None or (isinstance(val, float) and math.isnan(val)):
                continue
            if isinstance(val, (bool, np.bool_)):
                out[idx] = bool(val)
            else:
                raise ValueError(f"Boolean settlement column '{col_name}' received non-bool value: {val!r}.")
        return out

    out = np.zeros(len(series), dtype=bool)
    for idx, val in enumerate(series.tolist()):
        if val is None or (isinstance(val, float) and math.isnan(val)) or pd.isna(val):
            continue
        norm = str(val).strip().upper()
        if not norm:
            continue
        if norm in SETTLED_STATUS_VALUES:
            out[idx] = True
        elif norm in UNSETTLED_STATUS_VALUES:
            out[idx] = False
        else:
            raise ValueError(f"Unrecognized settlement status value {val!r} in column '{col_name}'.")
    return out


def build_bank_depositor_inflow_ledger_rev2(
    bank_id: str,
    all_tx_df: pd.DataFrame,
    acct_bank_map: dict[str, str],
    *,
    require_settlement_schema: bool = True,
    availability_time_col: Optional[str] = None,
    status_col: Optional[str] = None,
    decision_ts: Optional[Any] = None,
) -> pd.DataFrame:
    """
    Extract strictly bank-visible, actually settled depositor credits for accounts at `bank_id`.

    Use: Enforces both cross-silo privacy (`receiver_home_bank == bank_id`) and decision-time core-ledger
         settlement observability (`settled_status` + non-null posting availability timestamp).
    How it works: Validates required receiver/amount columns and explicit settlement schema (raising
                  `ValueError` when missing and `require_settlement_schema=True`), filters to accounts
                  domiciled at `bank_id`, keeps only settled rows with non-null availability timestamps
                  (and `avail_ts < decision_ts` when `decision_ts` is supplied), and validates amounts.
    Concepts: Bank-local posted-credit observability without initiation-timestamp proxy leakage.
    Places used: `engineer_single_transaction_v2_47_rev2()`, `build_v2_47_rev2_splits_for_population()`, tests.
    Output: Before: transfer ledger DF & account map. After: filtered settled depositor-credit DF.
    """
    for req_c in ("receiver_account_id", "amount"):
        if req_c not in all_tx_df.columns:
            raise ValueError(f"Depositor ledger missing required column '{req_c}'.")

    avail_col, st_col = _resolve_settlement_columns(
        all_tx_df, availability_time_col=availability_time_col, status_col=status_col
    )
    if avail_col is None or st_col is None:
        if require_settlement_schema:
            raise ValueError(
                "Depositor inflow ledger requires explicit settlement status and posting/settlement "
                f"availability timestamp columns (found avail_col={avail_col!r}, status_col={st_col!r}); "
                "sender-side initiation timestamp is insufficient."
            )
        return all_tx_df.iloc[:0].copy()

    if len(all_tx_df) == 0:
        return all_tx_df.copy()

    recv_home = all_tx_df["receiver_account_id"].astype(str).map(acct_bank_map)
    settled = _settled_status_mask(all_tx_df[st_col], st_col)
    has_avail = (~all_tx_df[avail_col].isna()).to_numpy()
    keep = (recv_home == str(bank_id)).to_numpy() & settled & has_avail

    filtered = all_tx_df.loc[keep].copy().reset_index(drop=True)
    if len(filtered) > 0:
        amts = pd.to_numeric(filtered["amount"], errors="raise").to_numpy(dtype=np.float64)
        if not np.all(np.isfinite(amts)) or np.any(amts <= 0.0):
            raise ValueError("All settled depositor inflow amounts must be finite and > 0.")
        if avail_col is not None:
            _, avail_ns = _to_utc_epoch_ns(filtered[avail_col], field_name=str(avail_col))
            if decision_ts is not None:
                _, dec_ns_arr = _to_utc_epoch_ns(pd.Series([decision_ts]), field_name="decision_ts")
                filtered = filtered.loc[avail_ns < int(dec_ns_arr[0])].copy().reset_index(drop=True)
    return filtered


def _prepare_inflow_arrays(
    inflow_df: Optional[pd.DataFrame],
    *,
    on_missing_settlement_ledger: str,
    availability_time_col: Optional[str],
    status_col: Optional[str],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, str]:
    """
    Validate and extract `(avail_ns, receiver_ids, amounts, ledger_status)` from `inflow_df`.

    Use: Implements explicit distinction between confirmed-present, confirmed-empty, and unavailable
         settlement ledgers while rejecting initiation-time fallback.
    How it works: Validates `on_missing_settlement_ledger` in `{"raise", "unavailable_cold_start"}`;
                  checks `inflow_df` presence and explicit settlement columns; filters to settled rows
                  with non-null availability timestamp; parses availability timestamps at nanosecond resolution.
    Concepts: Explicit missing-vs-absent ledger contract & defense-in-depth settlement filtering.
    Places used: `engineer_features_v2_47_rev2()`.
    Output: Before: optional `inflow_df` & policy. After: `(in_avail_ns, in_rcv, in_amt, status_str)`.
    """
    if on_missing_settlement_ledger not in {"raise", "unavailable_cold_start"}:
        raise ValueError(
            f"Unsupported on_missing_settlement_ledger={on_missing_settlement_ledger!r}; "
            "expected 'raise' or 'unavailable_cold_start'."
        )
    empty_ns = np.empty(0, dtype=np.int64)
    empty_obj = np.empty(0, dtype=object)
    empty_amt = np.empty(0, dtype=np.float64)

    if inflow_df is None:
        if on_missing_settlement_ledger == "raise":
            raise ValueError(
                "inflow_df is required and must include explicit settlement status and posting availability "
                "timestamp columns; pass an empty schema-valid DataFrame for confirmed absence or "
                "on_missing_settlement_ledger='unavailable_cold_start' when unavailable."
            )
        return empty_ns, empty_obj, empty_amt, "UNAVAILABLE_NO_LEDGER"

    for req_c in ("receiver_account_id", "amount"):
        if req_c not in inflow_df.columns:
            raise ValueError(f"inflow_df missing required column '{req_c}'.")

    avail_col, st_col = _resolve_settlement_columns(
        inflow_df, availability_time_col=availability_time_col, status_col=status_col
    )
    if avail_col is None or st_col is None:
        if on_missing_settlement_ledger == "raise":
            raise ValueError(
                "inflow_df lacks explicit settlement status and posting/settlement availability timestamp "
                f"columns (found avail_col={avail_col!r}, status_col={st_col!r}); sender initiation time "
                "cannot substitute for settled posting time."
            )
        return empty_ns, empty_obj, empty_amt, "UNAVAILABLE_MISSING_SETTLEMENT_SCHEMA"

    if len(inflow_df) == 0:
        return empty_ns, empty_obj, empty_amt, "CONFIRMED_EMPTY"

    settled = _settled_status_mask(inflow_df[st_col], st_col)
    has_avail = (~inflow_df[avail_col].isna()).to_numpy()
    sub = inflow_df.loc[settled & has_avail]
    if len(sub) == 0:
        return empty_ns, empty_obj, empty_amt, "CONFIRMED_PRESENT"

    _, in_avail_ns = _to_utc_epoch_ns(sub[avail_col], field_name=avail_col)
    in_rcv = sub["receiver_account_id"].astype(str).to_numpy()
    in_amt = pd.to_numeric(sub["amount"], errors="raise").to_numpy(dtype=np.float64)
    if not np.all(np.isfinite(in_amt)) or np.any(in_amt <= 0.0):
        raise ValueError("All settled inflow amounts must be finite and > 0.")
    return in_avail_ns, in_rcv, in_amt, "CONFIRMED_PRESENT"


def _compute_sender_stats_row(
    amt: float,
    log_a: float,
    hour_val: float,
    ts_ns: int,
    wf: Optional[list[float]],
    wfl: Optional[list[float]],
    sorted_logs_snd: list[float],
    prev_t_ns: Optional[int],
    prev_amt_snd: Optional[float],
    hour_sc_snd: list[float],
) -> tuple[float, float, float, float, float, float, float, float, float]:
    """
    Compute sender Welford, log-Welford, MAD/median, recency, and circular-hour features before update.

    Use: Keeps `engineer_features_v2_47_rev2` compact and shallow while maintaining exact `v1` + `Group 1`
         math with full-precision nanosecond recency.
    How it works: Evaluates cold-start defaults when prior history is absent; otherwise computes raw
                  and log Welford z-scores, median/prev ratios, MAD z-score, fractional-second recency,
                  and circular hour deviation using strictly prior sender state.
    Concepts: Strictly prior causal sender statistics and cold-start safety.
    Places used: `engineer_features_v2_47_rev2()`.
    Output: Before: current row scalars & sender trackers. After: 9-tuple of derived float64 features.
    """
    two_pi_24 = 2.0 * math.pi / 24.0
    if wf is None:
        prior_n, zscore, ratio = 0.0, 0.0, 1.0
    else:
        n_prev, mean_prev, m2_prev = wf
        prior_n = n_prev
        ratio = amt / max(mean_prev, 1.0)
        if n_prev >= 3.0 and m2_prev > 0.0:
            std_prev = math.sqrt(m2_prev / (n_prev - 1.0))
            zscore = max(-10.0, min(20.0, (amt - mean_prev) / max(std_prev, 1.0)))
        else:
            zscore = 0.0

    recency = max(0.0, float(ts_ns - prev_t_ns) / float(_NS_PER_SEC)) if prev_t_ns is not None else _DEFAULT_RECENCY_SEC

    if wfl is None:
        log_z, med_ratio, mad_z, prev_ratio, h_diff = 0.0, 1.0, 0.0, 1.0, 0.0
    else:
        npv, mlog, m2log = wfl
        if npv >= 2.0:
            slog = math.sqrt(max(0.0, m2log / (npv - 1.0)))
            log_z = max(-10.0, min(20.0, (log_a - mlog) / max(slog, 0.05)))
        else:
            log_z = max(-10.0, min(20.0, log_a - mlog))
        m_idx = len(sorted_logs_snd) // 2
        med_log = (
            sorted_logs_snd[m_idx]
            if len(sorted_logs_snd) % 2 == 1
            else 0.5 * (sorted_logs_snd[m_idx - 1] + sorted_logs_snd[m_idx])
        )
        med_ratio = min(100.0, amt / max(math.expm1(med_log), 1.0))
        if len(sorted_logs_snd) >= 2:
            devs = sorted(abs(v - med_log) for v in sorted_logs_snd)
            d_idx = len(devs) // 2
            mad_l = devs[d_idx] if len(devs) % 2 == 1 else 0.5 * (devs[d_idx - 1] + devs[d_idx])
            mad_z = max(-10.0, min(20.0, (log_a - med_log) / max(1.4826 * mad_l, 0.15)))
        else:
            mad_z = max(-10.0, min(20.0, log_a - med_log))
        prev_ratio = min(100.0, amt / max(float(prev_amt_snd), 1.0))
        mean_ang = math.atan2(hour_sc_snd[0], hour_sc_snd[1])
        cur_ang = hour_val * two_pi_24
        ang_diff = abs((cur_ang - mean_ang + math.pi) % (2.0 * math.pi) - math.pi)
        h_diff = ang_diff / two_pi_24

    return prior_n, zscore, ratio, recency, log_z, med_ratio, mad_z, prev_ratio, h_diff


def engineer_features_v2_47_rev2(
    df: pd.DataFrame,
    inflow_df: Optional[pd.DataFrame] = None,
    *,
    on_missing_settlement_ledger: str = "raise",
    availability_time_col: Optional[str] = None,
    status_col: Optional[str] = None,
    return_ledger_audit: bool = False,
) -> Union[pd.DataFrame, tuple[pd.DataFrame, dict[str, Any]]]:
    """
    Compute all 47 causal features (`FEATURE_COLUMNS_V2_47_REV2`) with full precision & settled-credit gating.

    Use: Batch feature builder for `v2_47_rev2` (`2.1.0-candidate`) ensuring consistent non-ID event
         ordering, nanosecond precision across all 47 columns, and actual posting availability enforcement.
    How it works:
        1. Validates `REQUIRED_INPUT_COLUMNS` (presence, non-null, finite `amount > 0`).
        2. Prepares settled depositor inflows via `_prepare_inflow_arrays` (using explicit settlement
           status + posting availability timestamp; never falling back to initiation `timestamp`).
        3. Sorts outgoing transactions strictly by UTC nanosecond timestamp (`ts_ns`), grouping rows with
           identical `ts_ns` into simultaneous timestamp buckets so no event at `t` observes another at `t`.
        4. Advances settled inflows strictly prior (`in_avail_ns < t`), evicts expired nanosecond windows,
           extracts all 47 features before committing state, and commits simultaneous buckets in symmetric
           value-sorted order (`(amt, hour)`) so outputs are invariant to row order and `transaction_id`.
    Concepts: Strict `< decision_ts` causality, nanosecond precision, and symmetric simultaneous-tie commits.
    Places used: `engineer_single_transaction_v2_47_rev2()`, `build_v2_47_rev2_splits_for_population()`, tests.
    Output: Before: raw transactions DF & optional settled inflow DF. After: `N x 47` float64 DF (plus audit).
    """
    missing = [c for c in REQUIRED_INPUT_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required input columns: {missing}")

    in_avail_ns, in_rcv, in_amt, ledger_status = _prepare_inflow_arrays(
        inflow_df,
        on_missing_settlement_ledger=on_missing_settlement_ledger,
        availability_time_col=availability_time_col,
        status_col=status_col,
    )
    audit_info = {
        "feature_contract_version": FEATURE_CONTRACT_V2_REV2_VERSION,
        "inflow_ledger_status": ledger_status,
        "n_settled_inflows_retained": int(len(in_avail_ns)),
        "timestamp_precision": "nanosecond_utc",
        "ordering_rule": "strictly_prior_event_time_lt_decision_time_no_txid",
    }

    n_rows = len(df)
    if n_rows == 0:
        empty_out = pd.DataFrame(columns=FEATURE_COLUMNS_V2_47_REV2, index=df.index, dtype=np.float64)
        return (empty_out, audit_info) if return_ledger_audit else empty_out

    for col in REQUIRED_INPUT_COLUMNS:
        if df[col].isna().any():
            raise ValueError(f"Null values not permitted in column '{col}'.")

    amts = pd.to_numeric(df["amount"], errors="raise").to_numpy(dtype=np.float64)
    if not np.all(np.isfinite(amts)) or np.any(amts <= 0.0):
        raise ValueError("All transaction amounts must be finite and > 0.")

    dt_series, ts_ns = _to_utc_epoch_ns(df["timestamp"], field_name="timestamp")
    hours = dt_series.dt.hour.to_numpy(dtype=np.float64)
    dows = dt_series.dt.dayofweek.to_numpy(dtype=np.float64)
    order = np.argsort(ts_ns, kind="mergesort")

    snds = df["sender_account_id"].astype(str).to_numpy()
    rcvs = df["receiver_account_id"].astype(str).to_numpy()
    tx_types = df["transaction_type"].astype(str).to_numpy()
    mcats = df["merchant_category"].astype(str).to_numpy()

    in_ord = np.argsort(in_avail_ns, kind="mergesort") if len(in_avail_ns) > 0 else np.empty(0, dtype=np.int64)
    n_in = len(in_ord)
    in_ptr = 0

    out = np.zeros((n_rows, len(FEATURE_COLUMNS_V2_47_REV2)), dtype=np.float64)

    welford: dict[str, list[float]] = {}
    wf_log: dict[str, list[float]] = {}
    sorted_logs: dict[str, list[float]] = defaultdict(list)
    last_ts: dict[str, int] = {}
    prev_amt: dict[str, float] = {}
    hour_sc: dict[str, list[float]] = defaultdict(lambda: [0.0, 0.0])
    seen_recv: dict[str, set[str]] = defaultdict(set)
    pair_cnt: dict[tuple[str, str], int] = defaultdict(int)

    s_10m_q: dict[str, deque] = defaultdict(deque)
    s_10m_sum: dict[str, list[float]] = defaultdict(lambda: [0.0])
    s_10m_peers: dict[str, dict[str, int]] = defaultdict(dict)

    s_1h_q: dict[str, deque] = defaultdict(deque)
    s_1h_sum: dict[str, list[float]] = defaultdict(lambda: [0.0])
    s_1h_peers: dict[str, dict[str, int]] = defaultdict(dict)

    s_24h_q: dict[str, deque] = defaultdict(deque)
    s_24h_sum: dict[str, list[float]] = defaultdict(lambda: [0.0])
    s_24h_peers: dict[str, dict[str, int]] = defaultdict(dict)

    r_1h_q: dict[str, deque] = defaultdict(deque)
    r_1h_sum: dict[str, list[float]] = defaultdict(lambda: [0.0])
    r_1h_peers: dict[str, dict[str, int]] = defaultdict(dict)

    r_24h_q: dict[str, deque] = defaultdict(deque)
    r_24h_sum: dict[str, list[float]] = defaultdict(lambda: [0.0])
    r_24h_peers: dict[str, dict[str, int]] = defaultdict(dict)

    in_10m_q: dict[str, deque] = defaultdict(deque)
    in_last: dict[str, tuple[int, float]] = {}

    two_pi_24 = 2.0 * math.pi / 24.0
    two_pi_7 = 2.0 * math.pi / 7.0
    offset_bin = len(CONTINUOUS_FEATURE_COLUMNS_V2_47_REV2)
    offset_tx = offset_bin + 1
    offset_mc = offset_tx + len(TRANSACTION_TYPE_VOCAB)

    pos = 0
    while pos < n_rows:
        t_cur = int(ts_ns[order[pos]])
        g_end = pos + 1
        while g_end < n_rows and int(ts_ns[order[g_end]]) == t_cur:
            g_end += 1
        bucket = order[pos:g_end]

        # Advance settled depositor inflows strictly prior to t_cur (grouped by exact availability time)
        while in_ptr < n_in and int(in_avail_ns[in_ord[in_ptr]]) < t_cur:
            t_in = int(in_avail_ns[in_ord[in_ptr]])
            in_g_end = in_ptr + 1
            while in_g_end < n_in and int(in_avail_ns[in_ord[in_g_end]]) == t_in:
                in_g_end += 1
            in_bucket = sorted(
                (int(j) for j in in_ord[in_ptr:in_g_end]),
                key=lambda j: (float(in_amt[j]), str(in_rcv[j])),
            )
            max_at_tin: dict[str, float] = {}
            for j in in_bucket:
                j_rcv = in_rcv[j]
                j_amt = float(in_amt[j])
                in_10m_q[j_rcv].append((t_in, j_amt))
                prev_m = max_at_tin.get(j_rcv)
                max_at_tin[j_rcv] = j_amt if prev_m is None or j_amt > prev_m else prev_m
            for j_rcv, m_amt in max_at_tin.items():
                in_last[j_rcv] = (t_in, m_amt)
            in_ptr = in_g_end

        # Extract features for ALL rows at timestamp t_cur strictly BEFORE any row at t_cur updates state
        for idx in bucket:
            amt = float(amts[idx])
            log_a = math.log1p(amt)
            hr = float(hours[idx])
            dw = float(dows[idx])
            snd = snds[idx]
            rcv = rcvs[idx]

            _evict_window(s_10m_q[snd], t_cur - _WIN_10M_NS, s_10m_sum[snd], s_10m_peers[snd])
            _evict_window(s_1h_q[snd], t_cur - _WIN_1H_NS, s_1h_sum[snd], s_1h_peers[snd])
            _evict_window(s_24h_q[snd], t_cur - _WIN_24H_NS, s_24h_sum[snd], s_24h_peers[snd])
            _evict_window(r_1h_q[rcv], t_cur - _WIN_1H_NS, r_1h_sum[rcv], r_1h_peers[rcv])
            _evict_window(r_24h_q[rcv], t_cur - _WIN_24H_NS, r_24h_sum[rcv], r_24h_peers[rcv])
            iq = in_10m_q[snd]
            while iq and iq[0][0] < t_cur - _WIN_10M_NS:
                iq.popleft()

            prior_n, zscore, ratio, recency, log_z, med_ratio, mad_z, prev_ratio, h_diff = (
                _compute_sender_stats_row(
                    amt=amt,
                    log_a=log_a,
                    hour_val=hr,
                    ts_ns=t_cur,
                    wf=welford.get(snd),
                    wfl=wf_log.get(snd),
                    sorted_logs_snd=sorted_logs[snd],
                    prev_t_ns=last_ts.get(snd),
                    prev_amt_snd=prev_amt.get(snd),
                    hour_sc_snd=hour_sc[snd],
                )
            )

            li = in_last.get(snd)
            if li is None:
                ret_ratio, in_rec = 0.0, _DEFAULT_RECENCY_SEC
            else:
                gap_ns = max(0, t_cur - li[0])
                in_rec = min(_DEFAULT_RECENCY_SEC, float(gap_ns) / float(_NS_PER_SEC))
                ret_ratio = min(5.0, amt / max(li[1], 1.0)) if gap_ns <= _WIN_1800S_NS else 0.0

            row = out[idx]
            row[0] = amt
            row[1] = log_a
            row[2] = math.sin(hr * two_pi_24)
            row[3] = math.cos(hr * two_pi_24)
            row[4] = math.sin(dw * two_pi_7)
            row[5] = math.cos(dw * two_pi_7)
            row[6] = prior_n
            row[7] = zscore
            row[8] = ratio
            row[9] = recency
            row[10] = math.log1p(recency)
            row[11] = float(len(s_1h_q[snd]))
            row[12] = float(len(s_24h_q[snd]))
            row[13] = max(0.0, float(s_1h_sum[snd][0]))
            row[14] = max(0.0, float(s_24h_sum[snd][0]))
            row[15] = float(len(s_1h_peers[snd]))
            row[16] = float(len(s_24h_peers[snd]))
            row[17] = float(len(r_1h_peers[rcv]))
            row[18] = float(len(r_24h_peers[rcv]))
            row[19] = max(0.0, float(r_1h_sum[rcv][0]))
            row[20] = float(len(s_10m_q[snd]))
            row[21] = float(len(s_10m_peers[snd]))
            row[22] = max(0.0, float(s_10m_sum[snd][0]))
            row[23] = log_z
            row[24] = med_ratio
            row[25] = mad_z
            row[26] = prev_ratio
            row[27] = h_diff
            row[28] = float(pair_cnt[(snd, rcv)])
            row[29] = float(len(iq))
            row[30] = float(sum(x[1] for x in iq)) if iq else 0.0
            row[31] = float(max(x[1] for x in iq)) if iq else 0.0
            row[32] = ret_ratio
            row[33] = math.log1p(in_rec)

            row[offset_bin] = 0.0 if rcv in seen_recv[snd] else 1.0
            t_i = _TX_TYPE_INDEX.get(tx_types[idx])
            if t_i is not None:
                row[offset_tx + t_i] = 1.0
            m_i = _MCAT_INDEX.get(mcats[idx])
            if m_i is not None:
                row[offset_mc + m_i] = 1.0

        # Commit simultaneous bucket in value-sorted order (zero row-order or transaction_id dependence)
        commit_bucket = sorted(
            (int(idx) for idx in bucket),
            key=lambda i: (float(amts[i]), float(hours[i]), str(snds[i]), str(rcvs[i])),
        )
        snd_amts_at_t: dict[str, list[float]] = defaultdict(list)
        for idx in commit_bucket:
            amt = float(amts[idx])
            log_a = math.log1p(amt)
            hr = float(hours[idx])
            snd = snds[idx]
            rcv = rcvs[idx]

            wf = welford.get(snd)
            if wf is None:
                welford[snd] = [1.0, amt, 0.0]
            else:
                n_new = wf[0] + 1.0
                delta = amt - wf[1]
                mn = wf[1] + delta / n_new
                wf[0] = n_new
                wf[1] = mn
                wf[2] += delta * (amt - mn)

            wfl = wf_log.get(snd)
            if wfl is None:
                wf_log[snd] = [1.0, log_a, 0.0]
            else:
                n_new = wfl[0] + 1.0
                delta = log_a - wfl[1]
                mn = wfl[1] + delta / n_new
                wfl[0] = n_new
                wfl[1] = mn
                wfl[2] += delta * (log_a - mn)

            bisect.insort(sorted_logs[snd], log_a)
            last_ts[snd] = t_cur
            snd_amts_at_t[snd].append(amt)
            hour_sc[snd][0] += math.sin(hr * two_pi_24)
            hour_sc[snd][1] += math.cos(hr * two_pi_24)
            seen_recv[snd].add(rcv)
            pair_cnt[(snd, rcv)] += 1

            s_10m_q[snd].append((t_cur, rcv, amt))
            s_10m_sum[snd][0] += amt
            s_10m_peers[snd][rcv] = s_10m_peers[snd].get(rcv, 0) + 1

            s_1h_q[snd].append((t_cur, rcv, amt))
            s_1h_sum[snd][0] += amt
            s_1h_peers[snd][rcv] = s_1h_peers[snd].get(rcv, 0) + 1

            s_24h_q[snd].append((t_cur, rcv, amt))
            s_24h_sum[snd][0] += amt
            s_24h_peers[snd][rcv] = s_24h_peers[snd].get(rcv, 0) + 1

            r_1h_q[rcv].append((t_cur, snd, amt))
            r_1h_sum[rcv][0] += amt
            r_1h_peers[rcv][snd] = r_1h_peers[rcv].get(snd, 0) + 1

            r_24h_q[rcv].append((t_cur, snd, amt))
            r_24h_sum[rcv][0] += amt
            r_24h_peers[rcv][snd] = r_24h_peers[rcv].get(snd, 0) + 1

        for snd, vals in snd_amts_at_t.items():
            prev_amt[snd] = sum(vals) / float(len(vals))

        pos = g_end

    out_df = pd.DataFrame(out, columns=FEATURE_COLUMNS_V2_47_REV2, index=df.index)
    return (out_df, audit_info) if return_ledger_audit else out_df


def engineer_single_transaction_v2_47_rev2(
    tx: dict[str, Any],
    prior_bank_history_df: Optional[pd.DataFrame] = None,
    prior_depositor_inflow_df: Optional[pd.DataFrame] = None,
    *,
    on_missing_settlement_ledger: str = "raise",
    availability_time_col: Optional[str] = None,
    status_col: Optional[str] = None,
    acct_bank_map: Optional[dict[str, str]] = None,
    return_ledger_audit: bool = False,
) -> Union[pd.DataFrame, tuple[pd.DataFrame, dict[str, Any]]]:
    """
    Compute the 47 causal features (`FEATURE_COLUMNS_V2_47_REV2`) for one decision-time transaction.

    Use: Guarantees exact train-serving parity for online scoring using full nanosecond timestamps,
         strict `< decision_ts` filtering, external-bank isolation, and settlement-ledger validation.
    How it works: Validates `tx`, parses `tx['timestamp']` in UTC nanoseconds (`tx_ns`), filters
                  `prior_bank_history_df` strictly to `hist_ns < tx_ns` (excluding self ID), optionally
                  isolates `prior_depositor_inflow_df` via `build_bank_depositor_inflow_ledger_rev2`
                  when `acct_bank_map` is provided, and delegates to `engineer_features_v2_47_rev2`.
    Concepts: Exact batch/online causal parity without `transaction_id`-based tie ordering.
    Places used: CPU latency benchmarks, parity audits, regression tests.
    Output: Before: single `tx` dict & optional history/inflow frames. After: `1 x 47` DataFrame (or with audit).
    """
    tx_df = pd.DataFrame([tx])
    missing_tx = [c for c in REQUIRED_INPUT_COLUMNS if c not in tx_df.columns]
    if missing_tx:
        raise ValueError(f"Missing required input columns: {missing_tx}")
    for col in REQUIRED_INPUT_COLUMNS:
        if tx_df[col].isna().any():
            raise ValueError(f"Null values not permitted in tx column '{col}'.")

    _, tx_ns_arr = _to_utc_epoch_ns(tx_df["timestamp"], field_name="timestamp")
    tx_ns = int(tx_ns_arr[0])
    tx_id = tx.get("transaction_id")
    has_tx_id = tx_id is not None and not pd.isna(tx_id)

    if prior_bank_history_df is not None and len(prior_bank_history_df) > 0:
        missing_hist = [c for c in REQUIRED_INPUT_COLUMNS if c not in prior_bank_history_df.columns]
        if missing_hist:
            raise ValueError(f"Missing required input columns in prior_bank_history_df: {missing_hist}")
        hist = prior_bank_history_df.copy()
        _, hist_ns = _to_utc_epoch_ns(hist["timestamp"], field_name="timestamp")
        keep_h = hist_ns < tx_ns
        if has_tx_id and "transaction_id" in hist.columns:
            keep_h = keep_h & (hist["transaction_id"].astype(str) != str(tx_id)).to_numpy()
        hist = hist.loc[keep_h].copy()
    else:
        hist = pd.DataFrame(columns=tx_df.columns)

    combined = pd.concat([hist, tx_df], ignore_index=True) if len(hist) > 0 else tx_df.copy()

    inflow = prior_depositor_inflow_df
    if inflow is not None and acct_bank_map is not None:
        scoring_bank = tx.get("bank_id") or acct_bank_map.get(str(tx["sender_account_id"]))
        if scoring_bank is None:
            raise ValueError("Unable to determine scoring bank for external-bank inflow isolation.")
        inflow = build_bank_depositor_inflow_ledger_rev2(
            str(scoring_bank),
            inflow,
            acct_bank_map,
            require_settlement_schema=(on_missing_settlement_ledger == "raise"),
            availability_time_col=availability_time_col,
            status_col=status_col,
        )
    if inflow is not None and len(inflow) > 0 and has_tx_id and "transaction_id" in inflow.columns:
        inflow = inflow.loc[inflow["transaction_id"].astype(str) != str(tx_id)].copy()

    feats, audit = engineer_features_v2_47_rev2(
        combined,
        inflow_df=inflow,
        on_missing_settlement_ledger=on_missing_settlement_ledger,
        availability_time_col=availability_time_col,
        status_col=status_col,
        return_ledger_audit=True,
    )
    row_out = feats.iloc[[-1]].reset_index(drop=True)
    return (row_out, audit) if return_ledger_audit else row_out


def build_v2_47_rev2_splits_for_population(
    v1_dir: str,
    out_v2_dir: str,
    population_name: str,
    population_role: Optional[str] = None,
    banks: Sequence[str] = DEFAULT_ALL_BANKS,
) -> dict[str, Any]:
    """
    Build development-only `v2_47_rev2` Parquet partitions cleanly from `v1` CSVs.

    Use: Regenerates `DEV101`/`DEV102` feature partitions with full nanosecond non-ID ordering and
         honest unconfirmed cold-start `Group 2b` handling (since raw `v1` CSVs lack settlement timestamps
         and status) while hard-blocking `eval_pop_seed_999_SEALED`.
    How it works: Raises `PermissionError` on sealed population names/roles, loads `transactions.csv`
                  and `evaluation_metadata.csv`, inspects whether raw CSVs contain settlement fields
                  (setting `on_missing_settlement_ledger="unavailable_cold_start"` when absent rather than
                  fabricating or falling back to initiation time), computes centralized & bank-local splits,
                  writes Parquets, and records explicit operational audit fields in `manifest.json`.
    Concepts: Quarantine-enforced, zero-fabrication `v2_47_rev2` Parquet construction.
    Places used: `build_v2_47_rev2_handoff.py`, unit tests.
    Output: Before: `v1_dir` & output path. After: written Parquets & manifest summary dict.
    """
    if "SEALED" in population_name.upper() or "EVAL" in population_name.upper():
        raise PermissionError(f"Refusing to build v2_47_rev2 splits on sealed population '{population_name}'.")
    if population_role == "untouched_final_evaluation":
        raise PermissionError(f"Refusing to build v2_47_rev2 splits for role '{population_role}'.")
    gen_cfg_p = os.path.join(v1_dir, "generation_config_v1.json")
    if os.path.isfile(gen_cfg_p):
        with open(gen_cfg_p, "r", encoding="utf-8") as fh:
            gcfg = json.load(fh)
        if str(gcfg.get("population_role", "")) == "untouched_final_evaluation":
            raise PermissionError(f"Refusing to access sealed v1 population at '{v1_dir}'.")

    with open(DEFAULT_LABEL_CFG, "r", encoding="utf-8") as fh:
        label_cfg = json.load(fh)
    taxonomy = label_cfg["pattern_taxonomy"]
    patterns = [p["name"] for p in taxonomy]
    ml_cols = [p["multi_label_column"] for p in taxonomy]

    tx_df = pd.read_csv(os.path.join(v1_dir, "transactions.csv"), parse_dates=["timestamp"])
    meta_raw = pd.read_csv(os.path.join(v1_dir, "evaluation_metadata.csv"), low_memory=False)
    if len(tx_df) != len(meta_raw) or not (tx_df["transaction_id"].values == meta_raw["transaction_id"].values).all():
        raise ValueError(f"transactions.csv and evaluation_metadata.csv in '{v1_dir}' are misaligned.")
    acct_df = pd.read_csv(os.path.join(v1_dir, "accounts.csv"), usecols=["account_id", "bank_id"])
    acct_bank_map = dict(zip(acct_df["account_id"].astype(str), acct_df["bank_id"].astype(str)))

    avail_col, st_col = _resolve_settlement_columns(tx_df)
    has_settlement_schema = (avail_col is not None) and (st_col is not None)
    ledger_policy = "raise" if has_settlement_schema else "unavailable_cold_start"

    split_s, phase_s = assign_chronological_splits(tx_df["timestamp"])
    labels_df = build_label_frame(meta_raw, patterns, ml_cols)
    meta_df = pd.DataFrame({
        "transaction_id": tx_df["transaction_id"].astype(str),
        "timestamp": tx_df["timestamp"],
        "bank_id": tx_df["bank_id"].astype(str),
        "sender_account_id": tx_df["sender_account_id"].astype(str),
        "receiver_account_id": tx_df["receiver_account_id"].astype(str),
        "label": meta_raw["label"].astype(np.int64),
        "fraud_type": meta_raw["fraud_type"].astype("object"),
        "pattern_tags": meta_raw["pattern_tags"].astype("object"),
        "campaign_id": meta_raw["campaign_id"].astype("object"),
        "split": split_s,
        "phase": phase_s,
    })

    cent_feats, cent_audit = engineer_features_v2_47_rev2(
        tx_df,
        inflow_df=tx_df,
        on_missing_settlement_ledger=ledger_policy,
        return_ledger_audit=True,
    )
    cent_dir = os.path.join(out_v2_dir, "centralized")
    os.makedirs(cent_dir, exist_ok=True)
    for sp in ("train", "val", "test"):
        m = (meta_df["split"] == sp).to_numpy()
        cent_feats.loc[m].reset_index(drop=True).to_parquet(os.path.join(cent_dir, f"{sp}_features.parquet"), index=False)
        labels_df.loc[m].reset_index(drop=True).to_parquet(os.path.join(cent_dir, f"{sp}_labels.parquet"), index=False)
        meta_df.loc[m].reset_index(drop=True).to_parquet(os.path.join(cent_dir, f"{sp}_metadata.parquet"), index=False)

    bank_counts: dict[str, dict[str, int]] = {}
    bank_audits: dict[str, dict[str, Any]] = {}
    for bank in banks:
        b_mask = (tx_df["bank_id"] == bank).to_numpy()
        b_tx = tx_df.loc[b_mask].copy().reset_index(drop=True)
        b_lbl = labels_df.loc[b_mask].copy().reset_index(drop=True)
        b_meta = meta_df.loc[b_mask].copy().reset_index(drop=True)
        inflow_b = build_bank_depositor_inflow_ledger_rev2(
            bank,
            tx_df,
            acct_bank_map,
            require_settlement_schema=has_settlement_schema,
        )
        b_feats, b_audit = engineer_features_v2_47_rev2(
            b_tx,
            inflow_df=inflow_b,
            on_missing_settlement_ledger=ledger_policy,
            return_ledger_audit=True,
        )
        bank_audits[bank] = b_audit

        b_dir = os.path.join(out_v2_dir, "banks", bank)
        os.makedirs(b_dir, exist_ok=True)
        bank_counts[bank] = {}
        for sp in ("train", "val", "test"):
            sp_m = (b_meta["split"] == sp).to_numpy()
            b_feats.loc[sp_m].reset_index(drop=True).to_parquet(os.path.join(b_dir, f"{sp}_features.parquet"), index=False)
            b_lbl.loc[sp_m].reset_index(drop=True).to_parquet(os.path.join(b_dir, f"{sp}_labels.parquet"), index=False)
            b_meta.loc[sp_m].reset_index(drop=True).to_parquet(os.path.join(b_dir, f"{sp}_metadata.parquet"), index=False)
            bank_counts[bank][sp] = int(sp_m.sum())

    manifest = {
        "dataset_version": f"{population_name}_v2_47_rev2",
        "source_population": population_name,
        "population_role": population_role or "development",
        "feature_contract_version": FEATURE_CONTRACT_V2_REV2_VERSION,
        "n_features": len(FEATURE_COLUMNS_V2_47_REV2),
        "n_continuous": len(CONTINUOUS_FEATURE_COLUMNS_V2_47_REV2),
        "n_binary": len(BINARY_FEATURE_COLUMNS_V2_47_REV2),
        "total_rows": int(len(tx_df)),
        "bank_split_rows": bank_counts,
        "simulator_provides_settlement_timestamps": has_settlement_schema,
        "inflow_ledger_status": cent_audit["inflow_ledger_status"],
        "group2b_population_mode": (
            "settled_posted_ledger"
            if has_settlement_schema
            else "unconfirmed_cold_start_defaults_no_initiation_fallback"
        ),
        "inflow_privacy_scope": "bank_local_posted_depositor_credit_ledger",
        "bank_ledger_audits": bank_audits,
    }
    os.makedirs(out_v2_dir, exist_ok=True)
    with open(os.path.join(out_v2_dir, "manifest.json"), "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2)
    return manifest
