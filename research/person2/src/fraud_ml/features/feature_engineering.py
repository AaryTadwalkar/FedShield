"""
feature_engineering.py — Time-safe causal behavioural feature pipeline (Contract v1).

What this file does:
    Computes the frozen 33-dimensional feature vector (FEATURE_COLUMNS) from raw
    scoring-time transaction records using strictly causal (past-only) rolling
    state. Zero future transactions, labels, or campaign IDs are ever accessed.

Overall design:
    - Freezes FEATURE_CONTRACT_VERSION, FEATURE_COLUMNS, CONTINUOUS_FEATURE_COLUMNS,
      and BINARY_FEATURE_COLUMNS as canonical ordered lists shared with Person 2 & 3.
    - Normalizes all timestamps to UTC tz-naive cleanly across pandas 2/3 before
      extracting hour/dayofweek and POSIX epoch seconds via .dt.as_unit('s').
    - Runs a single deterministic O(N) chronological pass with Welford online stats
      and reference-counted 1h / 24h deques, reading features BEFORE updating state.
    - Exposes engineer_single_transaction() sharing the exact same engine for CPU APIs.

Elements:
    FEATURE_CONTRACT_VERSION, FEATURE_COLUMNS, CONTINUOUS_FEATURE_COLUMNS,
    BINARY_FEATURE_COLUMNS, TRANSACTION_TYPE_VOCAB, MERCHANT_CATEGORY_VOCAB,
    REQUIRED_INPUT_COLUMNS
    _normalize_utc_naive(ts_series) -> pd.Series
    _to_utc_epoch_seconds(ts_series) -> np.ndarray
    _evict_window(q, cutoff_ts, amt_sum_ref, peer_counts) -> None
    engineer_features(df) -> pd.DataFrame
    engineer_single_transaction(tx, prior_history_df=None) -> pd.DataFrame

Final output:
    float64 DataFrame with columns exactly matching FEATURE_COLUMNS, indexed identically to df.
"""

from collections import defaultdict, deque
import math
from typing import Any, Optional

import numpy as np
import pandas as pd

FEATURE_CONTRACT_VERSION = "1.0.0"

TRANSACTION_TYPE_VOCAB = ["UPI", "NEFT", "RTGS", "IMPS", "credit_card", "debit_card"]
MERCHANT_CATEGORY_VOCAB = [
    "p2p_transfer", "retail_merchant", "utilities_bills",
    "ecommerce", "travel_dining", "corporate_settlement",
]

CONTINUOUS_FEATURE_COLUMNS = [
    "amount",
    "log_amount",
    "hour_sin",
    "hour_cos",
    "dow_sin",
    "dow_cos",
    "sender_prior_tx_count",
    "amount_zscore_vs_sender_history",
    "amount_ratio_vs_sender_mean",
    "seconds_since_prev_sender_txn",
    "log_seconds_since_prev_sender_txn",
    "sender_txn_count_1h",
    "sender_txn_count_24h",
    "sender_amount_sum_1h",
    "sender_amount_sum_24h",
    "sender_distinct_receivers_1h",
    "sender_distinct_receivers_24h",
    "receiver_fan_in_count_1h",
    "receiver_fan_in_count_24h",
    "receiver_amount_sum_1h",
]

BINARY_FEATURE_COLUMNS = (
    ["is_new_beneficiary"]
    + [f"tx_type_{t}" for t in TRANSACTION_TYPE_VOCAB]
    + [f"mcat_{c}" for c in MERCHANT_CATEGORY_VOCAB]
)

FEATURE_COLUMNS = CONTINUOUS_FEATURE_COLUMNS + BINARY_FEATURE_COLUMNS

REQUIRED_INPUT_COLUMNS = [
    "timestamp", "sender_account_id", "receiver_account_id",
    "amount", "transaction_type", "merchant_category",
]
_DEFAULT_RECENCY_SEC = float(30 * 24 * 3600)
_TX_TYPE_INDEX = {t: i for i, t in enumerate(TRANSACTION_TYPE_VOCAB)}
_MCAT_INDEX = {c: i for i, c in enumerate(MERCHANT_CATEGORY_VOCAB)}


def _normalize_utc_naive(ts_series: pd.Series) -> pd.Series:
    """
    Parse and normalize any naive, tz-aware, or mixed timestamp Series to UTC tz-naive.

    Use:
        Guarantees consistent UTC hour/dayofweek extraction and POSIX comparisons when
        mixing tz-naive history records with ISO-8601 tz-aware live API payloads.
    How it works:
        Parses with pd.to_datetime(..., utc=True, errors='raise') and strips tz via
        tz_localize(None), falling back to format='mixed' on heterogeneous strings.
    Concepts:
        UTC canonicalization across pandas 2/3 datetime engines.
    Places used:
        feature_engineering.py (_to_utc_epoch_seconds, engineer_features, engineer_single_transaction).
    Output:
        Before: Series of datetime/string timestamps. After: tz-naive UTC datetime64 Series.
    """
    try:
        return pd.to_datetime(ts_series, utc=True, errors="raise").dt.tz_localize(None)
    except ValueError:
        return pd.to_datetime(ts_series, utc=True, format="mixed", errors="raise").dt.tz_localize(None)


def _to_utc_epoch_seconds(ts_series: pd.Series) -> np.ndarray:
    """
    Convert datetime/string timestamp series to int64 UTC epoch seconds safely across pandas 2/3.

    Use:
        Prevents datetime64[us] vs datetime64[ns] unit bugs in window calculations.
    How it works:
        Normalizes to UTC tz-naive with _normalize_utc_naive and calls .dt.as_unit('s').
    Concepts:
        Unit-agnostic POSIX epoch conversion in UTC.
    Places used:
        feature_engineering.py (engineer_features).
    Output:
        Before: Series of timestamps. After: int64 ndarray of seconds since UTC epoch.
    """
    dt = _normalize_utc_naive(ts_series)
    return dt.dt.as_unit("s").astype("int64").to_numpy()


def _evict_window(
    q: deque,
    cutoff_ts: int,
    amt_sum_ref: list[float],
    peer_counts: dict[str, int],
) -> None:
    """
    Evict expired entries strictly older than cutoff_ts and update running sum and peer counts.

    Use:
        Maintains exact O(1) amortized sliding window counts, sums, and distinct entity counts.
    How it works:
        Pops left while entry_ts < cutoff_ts, decrements running sum & peer count.
    Concepts:
        Reference-counted sliding deque.
    Places used:
        feature_engineering.py (engineer_features).
    Output:
        Before: deque possibly containing expired items. After: all items >= cutoff_ts.
    """
    while q and q[0][0] < cutoff_ts:
        _, peer, amt = q.popleft()
        amt_sum_ref[0] -= amt
        rem = peer_counts[peer] - 1
        if rem <= 0:
            del peer_counts[peer]
        else:
            peer_counts[peer] = rem
    if not q:
        amt_sum_ref[0] = 0.0


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute the frozen 33 causal behavioural features for a transaction DataFrame.

    Use:
        Core shared feature builder for offline training/splits (Stage 2-5) and
        online scoring parity (Stage 6 / Person 3).
    How it works:
        1. Validates all REQUIRED_INPUT_COLUMNS (presence, non-null, finite >0 amounts).
        2. Normalizes timestamps to UTC tz-naive before extracting hour, dayofweek, and epochs.
        3. Sorts stably by (timestamp, transaction_id) so state evolves monotonically.
        4. For each transaction i: reads prior Welford sender stats, 1h/24h sender/receiver
           sliding deques, seen-beneficiary set, cyclical timestamp encodings, and fixed
           one-hot encodings BEFORE updating state with row i.
        5. Restores original input DataFrame index ordering.
    Concepts:
        Strict causal ordering, Welford online variance (zero cancellation),
        amortized O(N) sliding window deques, vocabulary-pinned one-hot encoding.
    Places used:
        src/fraud_ml/data/build_dataset_v2.py, src/fraud_ml/data/validate_v2.py,
        tests/, Person 2 & 3 pipelines.
    Output:
        Before: raw scoring-time DataFrame. After: float64 DataFrame (N x 33) with FEATURE_COLUMNS.
    """
    missing = [c for c in REQUIRED_INPUT_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required input columns: {missing}")

    n_rows = len(df)
    if n_rows == 0:
        return pd.DataFrame(columns=FEATURE_COLUMNS, index=df.index, dtype=np.float64)

    for col in REQUIRED_INPUT_COLUMNS:
        if df[col].isna().any():
            raise ValueError(f"Null values not permitted in column '{col}'.")

    amts_raw = pd.to_numeric(df["amount"], errors="raise").to_numpy(dtype=np.float64)
    if not np.all(np.isfinite(amts_raw)) or np.any(amts_raw <= 0.0):
        raise ValueError("All transaction amounts must be finite and > 0.")

    dt_series = _normalize_utc_naive(df["timestamp"])
    ts_sec = dt_series.dt.as_unit("s").astype("int64").to_numpy()
    hours = dt_series.dt.hour.to_numpy(dtype=np.float64)
    dows = dt_series.dt.dayofweek.to_numpy(dtype=np.float64)

    if "transaction_id" in df.columns:
        order = np.lexsort((df["transaction_id"].astype(str).to_numpy(), ts_sec))
    else:
        order = np.argsort(ts_sec, kind="mergesort")

    senders = df["sender_account_id"].astype(str).to_numpy()
    receivers = df["receiver_account_id"].astype(str).to_numpy()
    tx_types = df["transaction_type"].astype(str).to_numpy()
    mcats = df["merchant_category"].astype(str).to_numpy()

    out = np.zeros((n_rows, len(FEATURE_COLUMNS)), dtype=np.float64)

    # Causal state tables (strictly updated AFTER feature extraction for each row)
    welford: dict[str, list[float]] = {}          # sender -> [n, mean, m2]
    last_ts: dict[str, int] = {}                  # sender -> prev ts_sec
    seen_recv: dict[str, set[str]] = defaultdict(set)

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

    two_pi_24 = 2.0 * math.pi / 24.0
    two_pi_7 = 2.0 * math.pi / 7.0
    offset_bin = len(CONTINUOUS_FEATURE_COLUMNS)
    offset_tx = offset_bin + 1
    offset_mc = offset_tx + len(TRANSACTION_TYPE_VOCAB)

    for idx in order:
        ts = int(ts_sec[idx])
        amt = float(amts_raw[idx])
        snd = senders[idx]
        rcv = receivers[idx]

        # Evict expired history prior to reading causal features
        _evict_window(s_1h_q[snd], ts - 3600, s_1h_sum[snd], s_1h_peers[snd])
        _evict_window(s_24h_q[snd], ts - 86400, s_24h_sum[snd], s_24h_peers[snd])
        _evict_window(r_1h_q[rcv], ts - 3600, r_1h_sum[rcv], r_1h_peers[rcv])
        _evict_window(r_24h_q[rcv], ts - 86400, r_24h_sum[rcv], r_24h_peers[rcv])

        wf = welford.get(snd)
        if wf is None:
            prior_n, zscore, ratio = 0.0, 0.0, 1.0
        else:
            n_prev, mean_prev, m2_prev = wf
            prior_n = n_prev
            ratio = amt / max(mean_prev, 1.0)
            if n_prev >= 3.0 and m2_prev > 0.0:
                std_prev = math.sqrt(m2_prev / (n_prev - 1.0))
                z_raw = (amt - mean_prev) / max(std_prev, 1.0)
                zscore = max(-10.0, min(20.0, z_raw))
            else:
                zscore = 0.0

        prev_t = last_ts.get(snd)
        recency = float(ts - prev_t) if prev_t is not None else _DEFAULT_RECENCY_SEC
        if recency < 0.0:
            recency = 0.0

        row = out[idx]
        row[0] = amt
        row[1] = math.log1p(amt)
        row[2] = math.sin(hours[idx] * two_pi_24)
        row[3] = math.cos(hours[idx] * two_pi_24)
        row[4] = math.sin(dows[idx] * two_pi_7)
        row[5] = math.cos(dows[idx] * two_pi_7)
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

        row[offset_bin] = 0.0 if rcv in seen_recv[snd] else 1.0
        t_i = _TX_TYPE_INDEX.get(tx_types[idx])
        if t_i is not None:
            row[offset_tx + t_i] = 1.0
        m_i = _MCAT_INDEX.get(mcats[idx])
        if m_i is not None:
            row[offset_mc + m_i] = 1.0

        # Update causal state AFTER feature extraction
        if wf is None:
            welford[snd] = [1.0, amt, 0.0]
        else:
            n_new = wf[0] + 1.0
            delta = amt - wf[1]
            mean_new = wf[1] + delta / n_new
            wf[0] = n_new
            wf[1] = mean_new
            wf[2] = wf[2] + delta * (amt - mean_new)

        last_ts[snd] = ts
        seen_recv[snd].add(rcv)

        s_1h_q[snd].append((ts, rcv, amt))
        s_1h_sum[snd][0] += amt
        s_1h_peers[snd][rcv] = s_1h_peers[snd].get(rcv, 0) + 1

        s_24h_q[snd].append((ts, rcv, amt))
        s_24h_sum[snd][0] += amt
        s_24h_peers[snd][rcv] = s_24h_peers[snd].get(rcv, 0) + 1

        r_1h_q[rcv].append((ts, snd, amt))
        r_1h_sum[rcv][0] += amt
        r_1h_peers[rcv][snd] = r_1h_peers[rcv].get(snd, 0) + 1

        r_24h_q[rcv].append((ts, snd, amt))
        r_24h_sum[rcv][0] += amt
        r_24h_peers[rcv][snd] = r_24h_peers[rcv].get(snd, 0) + 1

    return pd.DataFrame(out, columns=FEATURE_COLUMNS, index=df.index)


def engineer_single_transaction(
    tx: dict[str, Any],
    prior_history_df: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    """
    Compute the 33 causal features for one incoming transaction given strictly prior history.

    Use:
        Guarantees train-inference feature parity for Person 3's CPU API service.
    How it works:
        Validates tx and prior_history_df columns, normalizes timestamps to UTC tz-naive
        before filtering hist_ts <= tx_ts (rejecting future leaks), excludes any row in
        prior_history_df sharing tx's transaction_id (preventing self double-counting),
        guarantees prior history sorts before tx on equal timestamps when either lacks
        a shared batch transaction_id, and delegates to engineer_features().
    Concepts:
        Train-serving feature parity, TZ-safe causality, self-ID deduplication, and
        deterministic equal-timestamp tie ordering.
    Places used:
        Stage 6 inference packaging, Person 3 scoring integration, unit tests.
    Output:
        Before: single tx dict + optional history DataFrame. After: 1 x 33 float64 DataFrame.
    """
    tx_df = pd.DataFrame([tx])
    missing_tx = [c for c in REQUIRED_INPUT_COLUMNS if c not in tx_df.columns]
    if missing_tx:
        raise ValueError(f"Missing required input columns: {missing_tx}")

    if prior_history_df is None or len(prior_history_df) == 0:
        return engineer_features(tx_df)

    missing_hist = [c for c in REQUIRED_INPUT_COLUMNS if c not in prior_history_df.columns]
    if missing_hist:
        raise ValueError(f"Missing required input columns in prior_history_df: {missing_hist}")

    tx_ts_series = _normalize_utc_naive(tx_df["timestamp"])
    tx_ts = tx_ts_series.iloc[0]
    tx_df["timestamp"] = tx_ts_series

    hist = prior_history_df.copy()
    hist_ts = _normalize_utc_naive(hist["timestamp"])
    hist["timestamp"] = hist_ts

    tx_id = tx.get("transaction_id")
    keep = hist_ts <= tx_ts
    if tx_id is not None and not pd.isna(tx_id) and "transaction_id" in hist.columns:
        keep = keep & (hist["transaction_id"].astype(str) != str(tx_id))

    hist = hist.loc[keep].copy()
    if len(hist) == 0:
        return engineer_features(tx_df)

    has_tx_id = "transaction_id" in tx_df.columns and not pd.isna(tx_df["transaction_id"].iloc[0])
    has_hist_id = "transaction_id" in hist.columns and not hist["transaction_id"].isna().any()

    if not (has_tx_id and has_hist_id):
        if "transaction_id" in hist.columns:
            hist["transaction_id"] = [
                f"0000_PRIOR_{tid}" for tid in hist["transaction_id"].astype(str)
            ]
        else:
            hist["transaction_id"] = [f"0000_PRIOR_{i:08d}" for i in range(len(hist))]
        tx_df["transaction_id"] = "ZZZZ_TARGET"

    combined = pd.concat([hist, tx_df], ignore_index=True)
    feats = engineer_features(combined)
    return feats.iloc[[-1]].reset_index(drop=True)
