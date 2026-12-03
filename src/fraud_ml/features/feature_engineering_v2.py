"""
feature_engineering_v2.py — Separately versioned 47-feature causal candidate extractor (v2.0.0-candidate).

What this file does:
    Implements the experimental 47-feature causal contract (`FEATURE_CONTRACT_V2_VERSION = "2.0.0-candidate"`)
    combining the frozen 33 `v1` features with two empirically verified causal feature blocks from the
    known-pattern bottleneck investigation (`DIAGNOSTIC_KNOWN_PATTERN_PERFORMANCE.md`) without mutating `v1`:
      - Group 1 (`9` continuous): multi-scale 10m sender velocity/peers/sum, log-Welford & MAD z-scores,
        median & previous-transaction amount ratios, circular hour deviation vs sender mean, and pair prior count.
      - Group 2b (`5` continuous): depositor-credit pass-through inflow observability (`10m` inflow count/sum/max,
        outflow-to-last-inflow retention ratio within `1800s`, and `log1p` seconds since last inflow).
    Also provides privacy-bounded bank depositor credit ledger filtering (`build_bank_depositor_inflow_ledger`)
    and chronological development-only `v2_47` Parquet builder (`build_v2_47_splits_for_population`) with a
    hard `PermissionError` guard blocking `eval_pop_seed_999_SEALED` or `untouched_final_evaluation` roles.

Overall design:
    Composes `engineer_features` (frozen `v1` 33 columns), performs a single strict chronological pass
    ordered by `(timestamp, transaction_id)` using bounded deques/Welford/median trackers, orders all `34`
    continuous features followed by `13` binary features so `CausalPreprocessor` aligns seamlessly, and
    quarantines sealed evaluation populations at the code boundary.

Elements:
    FEATURE_CONTRACT_V2_VERSION, GROUP1_BEHAVIORAL_COLUMNS, GROUP2B_DEPOSITOR_INFLOW_COLUMNS,
    CONTINUOUS_FEATURE_COLUMNS_V2_47, BINARY_FEATURE_COLUMNS_V2_47, FEATURE_COLUMNS_V2_47,
    build_bank_depositor_inflow_ledger, engineer_features_v2_47,
    engineer_single_transaction_v2_47, build_v2_47_splits_for_population.

Final output:
    Standalone `47`-column causal DataFrames and development-only `v2_47` Parquet splits.
"""

import bisect
from collections import defaultdict, deque
import json
import math
import os
from typing import Any, Optional, Sequence

import numpy as np
import pandas as pd

from src.fraud_ml.data.build_dataset_v2 import DEFAULT_LABEL_CFG, build_label_frame
from src.fraud_ml.data.splits import assign_chronological_splits
from src.fraud_ml.features.feature_engineering import (
    BINARY_FEATURE_COLUMNS,
    CONTINUOUS_FEATURE_COLUMNS,
    REQUIRED_INPUT_COLUMNS,
    _evict_window,
    _normalize_utc_naive,
    engineer_features,
)

FEATURE_CONTRACT_V2_VERSION = "2.0.0-candidate"
DEFAULT_ALL_BANKS: tuple[str, ...] = ("Axis", "HDFC", "ICICI", "Kotak", "SBI")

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

CONTINUOUS_FEATURE_COLUMNS_V2_47: tuple[str, ...] = (
    tuple(CONTINUOUS_FEATURE_COLUMNS) + GROUP1_BEHAVIORAL_COLUMNS + GROUP2B_DEPOSITOR_INFLOW_COLUMNS
)
BINARY_FEATURE_COLUMNS_V2_47: tuple[str, ...] = tuple(BINARY_FEATURE_COLUMNS)
FEATURE_COLUMNS_V2_47: list[str] = list(CONTINUOUS_FEATURE_COLUMNS_V2_47) + list(BINARY_FEATURE_COLUMNS_V2_47)


def build_bank_depositor_inflow_ledger(
    bank_id: str,
    all_tx_df: pd.DataFrame,
    acct_bank_map: dict[str, str],
) -> pd.DataFrame:
    """
    Extract strictly bank-visible depositor inflows where the credited account belongs to `bank_id`.

    Use: Preserves cross-bank silo privacy for `Group 2b` pass-through features: bank `B` observes
         incoming credits settled into accounts banked at `B`, never inspecting external senders' ledgers.
    How it works: Maps `receiver_account_id` via `acct_bank_map` and retains rows whose receiving account's
                  home bank equals `bank_id`, stripping any extra non-scoring columns cleanly.
    Concepts: Depositor-credit observability boundary matching domestic clearing settlement telemetry.
    Places used: `build_v2_47_splits_for_population()`, unit tests.
    Output: Before: bank ID, full ledger DF, account->bank map. After: filtered depositor-credit DF.
    """
    if len(all_tx_df) == 0:
        return all_tx_df.copy()
    recv_home = all_tx_df["receiver_account_id"].astype(str).map(acct_bank_map)
    return all_tx_df.loc[recv_home == str(bank_id)].copy().reset_index(drop=True)


def engineer_features_v2_47(
    df: pd.DataFrame,
    inflow_df: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    """
    Compute the strictly causal 47-feature candidate vector (`FEATURE_COLUMNS_V2_47`) for every row.

    Use: Separately versioned causal extractor for assessing `Group 1 + Group 2b` across development
         populations without modifying frozen `v1` (`engineer_features`).
    How it works:
        1. Computes the exact 33 base `v1` features via `engineer_features(df)`.
        2. Processes rows strictly in `(timestamp_utc, transaction_id)` order while advancing settled
           entries from `inflow_df` (`inflow_ts < ts` or `inflow_ts == ts and inflow_tid < tid`).
        3. Computes Group 1 (`10m` sender velocity/peers/sum, log-Welford & MAD z-scores, median/prev ratios,
           circular hour deviation, pair prior count) and Group 2b (`10m` depositor inflow stats,
           outflow-to-last-inflow ratio within `1800s`, `log1p` gap since last inflow) strictly prior to state update.
        4. Reorders columns cleanly as `CONTINUOUS_FEATURE_COLUMNS_V2_47` (`34`) + `BINARY_FEATURE_COLUMNS_V2_47` (`13`).
    Concepts: Zero-lookahead streaming tabular feature engineering for multi-scale & pass-through fraud.
    Places used: `build_v2_47_splits_for_population()`, Person 2 `v2_47` evaluation scripts, unit tests.
    Output: Before: raw scoring-time transaction DataFrame. After: finite DataFrame indexed like `df` with `47` cols.
    """
    if len(df) == 0:
        return pd.DataFrame(columns=FEATURE_COLUMNS_V2_47, index=df.index, dtype=np.float64)

    base_df = engineer_features(df)
    dt = _normalize_utc_naive(df["timestamp"])
    ts_sec = dt.dt.as_unit("s").astype("int64").to_numpy()
    hours = dt.dt.hour.to_numpy(dtype=np.float64)
    df_tid = (
        df["transaction_id"].astype(str).to_numpy()
        if "transaction_id" in df.columns
        else np.array([f"{i:09d}" for i in range(len(df))])
    )
    order = np.lexsort((df_tid, ts_sec))
    snds = df["sender_account_id"].astype(str).to_numpy()
    rcvs = df["receiver_account_id"].astype(str).to_numpy()
    amts = pd.to_numeric(df["amount"], errors="raise").to_numpy(dtype=np.float64)

    in_src = df if inflow_df is None else inflow_df
    if len(in_src) > 0:
        in_dt = _normalize_utc_naive(in_src["timestamp"])
        in_ts = in_dt.dt.as_unit("s").astype("int64").to_numpy()
        in_tid = (
            in_src["transaction_id"].astype(str).to_numpy()
            if "transaction_id" in in_src.columns
            else np.array([f"{i:09d}" for i in range(len(in_src))])
        )
        in_ord = np.lexsort((in_tid, in_ts))
        in_rcv = in_src["receiver_account_id"].astype(str).to_numpy()
        in_amt = pd.to_numeric(in_src["amount"], errors="raise").to_numpy(dtype=np.float64)
    else:
        in_ts = np.empty(0, dtype=np.int64)
        in_tid = np.empty(0, dtype=object)
        in_ord = np.empty(0, dtype=np.int64)
        in_rcv = np.empty(0, dtype=object)
        in_amt = np.empty(0, dtype=np.float64)

    n = len(df)
    g1 = np.zeros((n, len(GROUP1_BEHAVIORAL_COLUMNS)), dtype=np.float64)
    g2b = np.zeros((n, len(GROUP2B_DEPOSITOR_INFLOW_COLUMNS)), dtype=np.float64)

    s_10m_q: dict[str, deque] = defaultdict(deque)
    s_10m_sum: dict[str, list[float]] = defaultdict(lambda: [0.0])
    s_10m_peers: dict[str, dict[str, int]] = defaultdict(dict)
    wf_log: dict[str, list[float]] = {}
    sorted_logs: dict[str, list[float]] = defaultdict(list)
    prev_amt: dict[str, float] = {}
    hour_sc: dict[str, list[float]] = defaultdict(lambda: [0.0, 0.0])
    pair_cnt: dict[tuple[str, str], int] = defaultdict(int)

    in_10m_q: dict[str, deque] = defaultdict(deque)
    in_last: dict[str, tuple[int, float]] = {}

    in_ptr = 0
    n_in = len(in_ord)
    two_pi_24 = 2.0 * math.pi / 24.0
    def_rec = float(30 * 86400)

    for idx in order:
        ts = int(ts_sec[idx])
        amt = float(amts[idx])
        log_a = math.log1p(amt)
        snd = snds[idx]
        rcv = rcvs[idx]
        tid = df_tid[idx]

        while in_ptr < n_in:
            j = in_ord[in_ptr]
            j_ts = int(in_ts[j])
            if j_ts > ts or (j_ts == ts and in_tid[j] >= tid):
                break
            j_rcv, j_amt = in_rcv[j], float(in_amt[j])
            in_10m_q[j_rcv].append((j_ts, j_amt))
            in_last[j_rcv] = (j_ts, j_amt)
            in_ptr += 1

        _evict_window(s_10m_q[snd], ts - 600, s_10m_sum[snd], s_10m_peers[snd])
        iq = in_10m_q[snd]
        while iq and iq[0][0] < ts - 600:
            iq.popleft()

        wfl = wf_log.get(snd)
        if wfl is None:
            log_z, med_ratio, mad_z, prev_ratio, h_diff = 0.0, 1.0, 0.0, 1.0, 0.0
        else:
            npv, mlog, m2log = wfl
            if npv >= 2.0:
                slog = math.sqrt(max(0.0, m2log / (npv - 1.0)))
                log_z = max(-10.0, min(20.0, (log_a - mlog) / max(slog, 0.05)))
            else:
                log_z = max(-10.0, min(20.0, log_a - mlog))
            sl = sorted_logs[snd]
            m_idx = len(sl) // 2
            med_log = sl[m_idx] if len(sl) % 2 == 1 else 0.5 * (sl[m_idx - 1] + sl[m_idx])
            med_ratio = min(100.0, amt / max(math.expm1(med_log), 1.0))
            if len(sl) >= 2:
                devs = sorted(abs(v - med_log) for v in sl)
                d_idx = len(devs) // 2
                mad_l = devs[d_idx] if len(devs) % 2 == 1 else 0.5 * (devs[d_idx - 1] + devs[d_idx])
                mad_z = max(-10.0, min(20.0, (log_a - med_log) / max(1.4826 * mad_l, 0.15)))
            else:
                mad_z = max(-10.0, min(20.0, log_a - med_log))
            prev_ratio = min(100.0, amt / max(prev_amt[snd], 1.0))
            ss, sc = hour_sc[snd]
            mean_ang = math.atan2(ss, sc)
            cur_ang = hours[idx] * two_pi_24
            ang_diff = abs((cur_ang - mean_ang + math.pi) % (2.0 * math.pi) - math.pi)
            h_diff = ang_diff / two_pi_24

        g1[idx] = [
            float(len(s_10m_q[snd])),
            float(len(s_10m_peers[snd])),
            max(0.0, float(s_10m_sum[snd][0])),
            log_z,
            med_ratio,
            mad_z,
            prev_ratio,
            h_diff,
            float(pair_cnt[(snd, rcv)]),
        ]

        li = in_last.get(snd)
        if li is None:
            ret_ratio, in_rec = 0.0, def_rec
        else:
            gap = max(0.0, float(ts - li[0]))
            in_rec = min(def_rec, gap)
            ret_ratio = min(5.0, amt / max(li[1], 1.0)) if gap <= 1800.0 else 0.0
        g2b[idx] = [
            float(len(iq)),
            float(sum(x[1] for x in iq)) if iq else 0.0,
            float(max(x[1] for x in iq)) if iq else 0.0,
            ret_ratio,
            math.log1p(in_rec),
        ]

        # Causal state update strictly AFTER feature extraction
        s_10m_q[snd].append((ts, rcv, amt))
        s_10m_sum[snd][0] += amt
        s_10m_peers[snd][rcv] = s_10m_peers[snd].get(rcv, 0) + 1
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
        prev_amt[snd] = amt
        hour_sc[snd][0] += math.sin(hours[idx] * two_pi_24)
        hour_sc[snd][1] += math.cos(hours[idx] * two_pi_24)
        pair_cnt[(snd, rcv)] += 1

    ext_df = pd.DataFrame(
        np.hstack([g1, g2b]),
        columns=list(GROUP1_BEHAVIORAL_COLUMNS) + list(GROUP2B_DEPOSITOR_INFLOW_COLUMNS),
        index=df.index,
    )
    combined = pd.concat([base_df, ext_df], axis=1)
    return combined[FEATURE_COLUMNS_V2_47]


def engineer_single_transaction_v2_47(
    tx: dict[str, Any],
    prior_bank_history_df: Optional[pd.DataFrame] = None,
    prior_depositor_inflow_df: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    """
    Compute the 47 causal features (`FEATURE_COLUMNS_V2_47`) for one transaction at decision time.

    Use: Guarantees train-serving feature parity for single-event CPU inference (`Group 1` bank-local
         history + `Group 2b` settled same-bank depositor credits) with strict zero future leakage.
    How it works: Validates `tx` and optional history/inflow frames, canonicalizes timestamps to UTC naive,
                  excludes self (`transaction_id == tx['transaction_id']`) and future rows (`hist_ts > tx_ts`),
                  applies settled-before-tie ordering (`inflow_ts < tx_ts` or same-second prior ID), and
                  delegates to `engineer_features_v2_47()`, returning the final row (`1 x 47` float64).
    Concepts: Decision-time online/offline feature parity & causal self-deduplication.
    Places used: CPU inference sizing checks, Person 2/3 parity validation, unit tests.
    Output: Before: single transaction dict + optional bank/depositor frames. After: `1 x 47` DataFrame.
    """
    tx_df = pd.DataFrame([tx])
    missing_tx = [c for c in REQUIRED_INPUT_COLUMNS if c not in tx_df.columns]
    if missing_tx:
        raise ValueError(f"Missing required input columns: {missing_tx}")

    tx_ts_series = _normalize_utc_naive(tx_df["timestamp"])
    tx_ts = tx_ts_series.iloc[0]
    tx_df["timestamp"] = tx_ts_series
    tx_id = tx.get("transaction_id")
    has_tx_id = tx_id is not None and not pd.isna(tx_id)

    if prior_bank_history_df is not None and len(prior_bank_history_df) > 0:
        missing_hist = [c for c in REQUIRED_INPUT_COLUMNS if c not in prior_bank_history_df.columns]
        if missing_hist:
            raise ValueError(f"Missing required input columns in prior_bank_history_df: {missing_hist}")
        hist = prior_bank_history_df.copy()
        hist_ts = _normalize_utc_naive(hist["timestamp"])
        hist["timestamp"] = hist_ts
        keep_h = hist_ts <= tx_ts
        if has_tx_id and "transaction_id" in hist.columns:
            keep_h = keep_h & (hist["transaction_id"].astype(str) != str(tx_id))
        hist = hist.loc[keep_h].copy()
    else:
        hist = pd.DataFrame(columns=tx_df.columns)

    if len(hist) > 0:
        has_hist_id = "transaction_id" in hist.columns and not hist["transaction_id"].isna().any()
        if not (has_tx_id and has_hist_id):
            if "transaction_id" in hist.columns:
                hist["transaction_id"] = [f"0000_PRIOR_{tid}" for tid in hist["transaction_id"].astype(str)]
            else:
                hist["transaction_id"] = [f"0000_PRIOR_{i:08d}" for i in range(len(hist))]
            tx_df["transaction_id"] = "ZZZZ_TARGET"
        combined = pd.concat([hist, tx_df], ignore_index=True)
    else:
        combined = tx_df.copy()

    if prior_depositor_inflow_df is not None and len(prior_depositor_inflow_df) > 0:
        inflow = prior_depositor_inflow_df.copy()
        inflow_ts = _normalize_utc_naive(inflow["timestamp"])
        inflow["timestamp"] = inflow_ts
        keep_in = inflow_ts <= tx_ts
        if has_tx_id and "transaction_id" in inflow.columns:
            keep_in = keep_in & (inflow["transaction_id"].astype(str) != str(tx_id))
        inflow = inflow.loc[keep_in].copy()
        if len(inflow) > 0:
            has_in_id = "transaction_id" in inflow.columns and not inflow["transaction_id"].isna().any()
            if not (has_tx_id and has_in_id):
                if "transaction_id" in inflow.columns:
                    inflow["transaction_id"] = [f"0000_PRIOR_{tid}" for tid in inflow["transaction_id"].astype(str)]
                else:
                    inflow["transaction_id"] = [f"0000_PRIOR_{i:08d}" for i in range(len(inflow))]
                combined.loc[combined.index[-1], "transaction_id"] = "ZZZZ_TARGET"
    else:
        inflow = pd.DataFrame(columns=combined.columns)

    feats = engineer_features_v2_47(combined, inflow_df=inflow)
    return feats.iloc[[-1]].reset_index(drop=True)


def build_v2_47_splits_for_population(
    v1_dir: str,
    out_v2_47_dir: str,
    population_name: str,
    population_role: Optional[str] = None,
    banks: Sequence[str] = DEFAULT_ALL_BANKS,
) -> dict[str, Any]:
    """
    Build development-only `47`-feature bank-local and centralized Parquet splits from `v1` CSVs.

    Use: Generates self-contained `v2_47` development datasets for Person 2 evaluation while blocking
         any build against sealed `eval_pop_seed_999_SEALED` until joint final-evaluation freeze.
    How it works: Enforces fail-closed `PermissionError` if `population_name`/`population_role`/
                  `generation_config_v1.json` belongs to `eval`/`SEALED`/`untouched_final_evaluation`,
                  computes causal bank-local (`Group 1 + depositor-credit Group 2b`) and pooled centralized
                  47-feature DataFrames, builds aligned labels/metadata Parquets per chronological split,
                  and saves `manifest.json`.
    Concepts: Quarantine-enforced separately versioned `v2_47` feature store construction.
    Places used: `build_v2_47_dev_bundle.py`, unit tests.
    Output: Before: `v1_dir` & output root. After: written `v2_47` Parquet dirs & summary dict.
    """
    if "SEALED" in population_name.upper() or "EVAL" in population_name.upper():
        raise PermissionError(f"Refusing to build v2_47 candidate splits on sealed population '{population_name}'.")
    if population_role == "untouched_final_evaluation":
        raise PermissionError(f"Refusing to build v2_47 candidate splits for role '{population_role}'.")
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

    cent_feats = engineer_features_v2_47(tx_df, inflow_df=tx_df)
    cent_dir = os.path.join(out_v2_47_dir, "centralized")
    os.makedirs(cent_dir, exist_ok=True)
    for sp in ("train", "val", "test"):
        m = (meta_df["split"] == sp).to_numpy()
        cent_feats.loc[m].reset_index(drop=True).to_parquet(os.path.join(cent_dir, f"{sp}_features.parquet"), index=False)
        labels_df.loc[m].reset_index(drop=True).to_parquet(os.path.join(cent_dir, f"{sp}_labels.parquet"), index=False)
        meta_df.loc[m].reset_index(drop=True).to_parquet(os.path.join(cent_dir, f"{sp}_metadata.parquet"), index=False)

    bank_counts: dict[str, dict[str, int]] = {}
    for bank in banks:
        b_mask = (tx_df["bank_id"] == bank).to_numpy()
        b_tx = tx_df.loc[b_mask].copy().reset_index(drop=True)
        b_lbl = labels_df.loc[b_mask].copy().reset_index(drop=True)
        b_meta = meta_df.loc[b_mask].copy().reset_index(drop=True)
        inflow_b = build_bank_depositor_inflow_ledger(bank, tx_df, acct_bank_map)
        b_feats = engineer_features_v2_47(b_tx, inflow_df=inflow_b)

        b_dir = os.path.join(out_v2_47_dir, "banks", bank)
        os.makedirs(b_dir, exist_ok=True)
        bank_counts[bank] = {}
        for sp in ("train", "val", "test"):
            sp_m = (b_meta["split"] == sp).to_numpy()
            b_feats.loc[sp_m].reset_index(drop=True).to_parquet(os.path.join(b_dir, f"{sp}_features.parquet"), index=False)
            b_lbl.loc[sp_m].reset_index(drop=True).to_parquet(os.path.join(b_dir, f"{sp}_labels.parquet"), index=False)
            b_meta.loc[sp_m].reset_index(drop=True).to_parquet(os.path.join(b_dir, f"{sp}_metadata.parquet"), index=False)
            bank_counts[bank][sp] = int(sp_m.sum())

    manifest = {
        "dataset_version": f"{population_name}_v2_47",
        "source_population": population_name,
        "population_role": population_role or "development",
        "feature_contract_version": FEATURE_CONTRACT_V2_VERSION,
        "n_features": len(FEATURE_COLUMNS_V2_47),
        "n_continuous": len(CONTINUOUS_FEATURE_COLUMNS_V2_47),
        "n_binary": len(BINARY_FEATURE_COLUMNS_V2_47),
        "total_rows": int(len(tx_df)),
        "bank_split_rows": bank_counts,
        "inflow_privacy_scope": "bank_local_depositor_credit_ledger",
    }
    os.makedirs(out_v2_47_dir, exist_ok=True)
    with open(os.path.join(out_v2_47_dir, "manifest.json"), "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2)
    return manifest
