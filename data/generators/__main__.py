"""
__main__.py — FedShield Stage 1 dataset generation & verification orchestrator.

What this file does:
    Executes the complete reproducible Stage 1 pipeline:
      1. Loads JSON configuration (default configs/dataset_v1.json) and seeds RNG.
      2. Generates heterogeneous accounts and internal customer latent baselines.
      3. Generates genuine transactions + hard negatives (label=0).
      4. Generates all 6 FedShield fraud patterns + mule victim rows (Contract E).
      5. Calibrates stochastic distributions to Contract J (>= 0.95 overlap) via
         deficit histogram matching while preserving whole campaigns and bursts,
         sorts chronologically, and assigns deterministic unique transaction_ids.
      6. Runs Phase 1.5 data-quality & Contract B/C/D/J validations.
      7. Writes developer raw outputs (data/raw/ or --out-raw-dir) and strictly
         separated versioned pilot artifacts (data/versions/dataset_v1/ or
         --out-version-dir) with dev sample, Person 3 JSON examples, frozen
         config snapshot, and SHA-256 manifest (recording population_tag /
         population_role when configured).
      8. Generates SVG distribution plots and docs/dataset_profiling_report.md
         (or custom --profiling-docs-dir / --profiling-plots-dir when given).

Overall design:
    Modular orchestrator invoking partition.py, genuine.py, fraud_scenarios.py,
    overlap.py, and profiling.py. Raises SystemExit on any quality/contract failure.

Elements:
    main(argv=None) -> None
    _sha256_file(path) -> str
    _assign_tx_ids(df, rng) -> pd.DataFrame
    _validate_quality_and_contracts(df, accounts_df, p_start, p_end, prev_min, prev_max) -> None
    _phase_bounds_list(t_start, t_end) -> list[tuple[pd.Timestamp, pd.Timestamp]]
    _calibrate_contract_j(df, rng, min_ov, amt_bins, p_start=None, p_end=None) -> tuple[pd.DataFrame, float, float]
    _verify_fanout_structure(...) -> dict
    _verify_fanin_structure(...) -> dict
    _verify_mule_chain_structure(...) -> dict
    _measure_non_iid(df, accounts_df, bank_names) -> dict
    _measure_temporal_drift(df, periods) -> dict
    _write_versioned_dataset(df, accounts_df, cfg, version_dir) -> dict
    _write_notes(path, stats, bank_names, raw_label, version_label) -> None

Final output:
    synthetic_transactions.csv, accounts.csv, GENERATION_NOTES.md,
    dataset_v1/*, docs/plots/*.svg, docs/dataset_profiling_report.md.
"""

import argparse
from datetime import datetime
import hashlib
import json
import os
import sys
from typing import Optional

import numpy as np
import pandas as pd

from data.generators.config import (
    ROOT_DIR, RAW_DIR, DOCS_DIR, PLOTS_DIR, load_config,
)
from data.generators.partition import generate_accounts, generate_account_latents
from data.generators.genuine import generate_genuine_transactions
from data.generators.fraud_scenarios import FraudGenerator
from data.generators.overlap import compute_amount_overlap, compute_hour_overlap
from data.generators.profiling import generate_profiling_report

SCORING_COLUMNS = [
    "transaction_id", "timestamp", "bank_id",
    "sender_account_id", "receiver_account_id",
    "amount", "currency", "transaction_type", "merchant_category",
]
METADATA_COLUMNS = ["transaction_id", "label", "fraud_type", "pattern_tags", "campaign_id"]
RAW_COLUMNS = SCORING_COLUMNS + ["label", "fraud_type", "pattern_tags", "campaign_id"]


def _sha256_file(path: str) -> str:
    """
    Compute SHA-256 hex digest of a file on disk.

    Use:
        Records immutable checksums in GENERATION_NOTES.md and manifest.json.
    How it works:
        Streams file in 64 KiB binary chunks into hashlib.sha256.
    Concepts:
        Cryptographic artifact provenance.
    Places used:
        data/generators/__main__.py (_write_versioned_dataset, main).
    Output:
        Before: file path string. After: 64-char lowercase hex SHA-256 string.
    """
    sha = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            sha.update(chunk)
    return sha.hexdigest()


def _assign_tx_ids(df: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    """
    Sort chronologically and assign deterministic unique TXN_{8d}_{8hex} IDs.

    Use:
        Ensures final CSV is strictly sorted by timestamp with non-leaking IDs.
    How it works:
        Sorts stably by timestamp/sender/receiver/amount/label and draws 8 hex chars per row.
    Concepts:
        Deterministic identity assignment independent of class ordering.
    Places used:
        data/generators/__main__.py (main).
    Output:
        Before: DataFrame without transaction_id. After: sorted df with transaction_id.
    """
    df = df.sort_values(
        ["timestamp", "sender_account_id", "receiver_account_id", "amount", "label"],
        kind="mergesort",
    ).reset_index(drop=True)
    hex_chars = np.array(list("0123456789abcdef"))
    suffix_arr = rng.choice(hex_chars, size=(len(df), 8))
    df["transaction_id"] = [f"TXN_{i:08d}_{''.join(suffix_arr[i])}" for i in range(len(df))]
    return df


def _validate_quality_and_contracts(
    df: pd.DataFrame,
    accounts_df: pd.DataFrame,
    p_start: datetime,
    p_end: datetime,
    prev_min: float,
    prev_max: float,
) -> None:
    """
    Run Phase 1.5 data-quality checks and Contract B invariant checks.

    Use:
        Hard gate before export so invalid or broken records fail loudly.
    How it works:
        Checks nulls on scoring fields & label, duplicate IDs, timestamp bounds,
        positive finite amounts, valid sender & receiver account references,
        sender != receiver, Contract B bank match, and prevalence bounds.
    Concepts:
        Automated defensive data validation (Phase 1.5).
    Places used:
        data/generators/__main__.py (main).
    Output:
        Before: unvalidated df. After: prints pass summary or raises SystemExit(1).
    """
    for col in SCORING_COLUMNS + ["label"]:
        if df[col].isna().any():
            print(f"[FAIL] Null values detected in required column '{col}'.", file=sys.stderr)
            sys.exit(1)
    if df["transaction_id"].duplicated().any():
        print("[FAIL] Duplicate transaction_id values detected.", file=sys.stderr)
        sys.exit(1)
    if ((df["timestamp"] < p_start) | (df["timestamp"] > p_end)).any():
        print("[FAIL] Timestamps outside configured generation bounds.", file=sys.stderr)
        sys.exit(1)
    if (~np.isfinite(df["amount"]) | (df["amount"] <= 0)).any():
        print("[FAIL] Invalid or non-positive amounts detected.", file=sys.stderr)
        sys.exit(1)
    if (df["sender_account_id"] == df["receiver_account_id"]).any():
        print("[FAIL] Self-transfers (sender == receiver) detected.", file=sys.stderr)
        sys.exit(1)

    acct_set = set(accounts_df["account_id"])
    if not set(df["sender_account_id"]).issubset(acct_set):
        print("[FAIL] Broken sender_account_id reference not in accounts.", file=sys.stderr)
        sys.exit(1)
    if not set(df["receiver_account_id"]).issubset(acct_set):
        print("[FAIL] Broken receiver_account_id reference not in accounts.", file=sys.stderr)
        sys.exit(1)

    merged = df[["sender_account_id", "bank_id"]].merge(
        accounts_df[["account_id", "bank_id"]].rename(columns={"bank_id": "expected_bank"}),
        left_on="sender_account_id", right_on="account_id", how="left",
    )
    if (merged["bank_id"] != merged["expected_bank"]).any():
        print("[FAIL] Contract B violated: transaction.bank_id != sender bank.", file=sys.stderr)
        sys.exit(1)

    prev = float((df["label"] == 1).mean())
    if not (prev_min <= prev <= prev_max):
        print(f"[FAIL] Fraud prevalence {prev:.4%} outside [{prev_min:.1%}, {prev_max:.1%}].", file=sys.stderr)
        sys.exit(1)
    print(f"[OK]   Quality & Contract B checks passed for all {len(df):,} rows (prevalence {prev:.4%}).")


def _phase_bounds_list(
    t_start: pd.Timestamp,
    t_end: pd.Timestamp,
) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    """
    Compute non-overlapping sub-window bounds that respect Stage 2 split/phase cutoffs.

    Use:
        Prevents atomic whole-campaign hour shifts in _calibrate_contract_j from
        pushing a campaign across a chronological train/val/test or T0/T1 boundary.
    How it works:
        Intersects fixed FedShield split cutoffs (2026-03-01, 2026-05-01, 2026-06-01)
        with [t_start, t_end] and returns inclusive [lo, hi] interval tuples.
    Concepts:
        Zero cross-split campaign boundary preservation across Stage 1 -> Stage 2.
    Places used:
        data/generators/__main__.py (_calibrate_contract_j).
    Output:
        Before: global [t_start, t_end]. After: list of inclusive (lo, hi) intervals.
    """
    split_cuts = [
        pd.Timestamp("2026-03-01 00:00:00"),
        pd.Timestamp("2026-05-01 00:00:00"),
        pd.Timestamp("2026-06-01 00:00:00"),
    ]
    inner = [c for c in split_cuts if t_start < c < t_end]
    edges = [t_start] + inner + [t_end]
    out: list[tuple[pd.Timestamp, pd.Timestamp]] = []
    for idx in range(len(edges) - 1):
        lo = edges[idx]
        hi = edges[idx + 1] if idx == len(edges) - 2 else edges[idx + 1] - pd.Timedelta(seconds=1)
        out.append((lo, hi))
    return out


def _calibrate_contract_j(
    df: pd.DataFrame,
    rng: np.random.Generator,
    min_ov: float,
    amt_bins: int,
    p_start: Optional[datetime] = None,
    p_end: Optional[datetime] = None,
) -> tuple[pd.DataFrame, float, float]:
    """
    Calibrate fraud amount and hour distributions to Contract J (>= 0.95 overlap) without
    breaking bursts, abnormal_spending spikes, multi-tx ATO probes, or structural campaigns.

    Use:
        Prevents global amount/hour histograms from trivially separating fraud while
        preserving 100% of burst timing windows, abnormal_spending magnitudes, ATO probe<drain
        ordering, and structural network patterns.
    How it works:
        1. Hour calibration: computes genuine vs fraud 24-hour relative distributions and
           groups non-structural fraud rows by campaign_id. Only campaigns starting in
           excess hour bins (`f_dist[h] > g_dist[h]`) are shifted atomically as a whole
           campaign (`ts += timedelta(hours=delta)`) into deficit hour bins (`g_dist > f_dist`)
           when all rows stay inside [p_start, p_end] and the campaign's split phase.
        2. Amount calibration: keeps abnormal_spending, any row tagged `abnormal_spending`,
           multi-tx ATO (`probe+drain`), and structural patterns untouched; moves only excess
           eligible rows (`rapid_burst`, single-tx non-elevated `ATO`) from over-represented
           quantile bins into deficit quantile bins by sampling genuine amounts in the target
           bin, preferring same-bank genuine candidates first before cross-bank fallback.
    Concepts:
        Targeted histogram deficit matching with atomic campaign-preserving invariance.
    Places used:
        data/generators/__main__.py (main), tests/unit/test_dataset_generation.py.
    Output:
        Before: uncalibrated DataFrame. After: (calibrated df, overlap_amount, overlap_hour).
    """
    t_start = pd.Timestamp(p_start) if p_start is not None else df["timestamp"].min()
    t_end = pd.Timestamp(p_end) if p_end is not None else df["timestamp"].max()
    phase_intervals = _phase_bounds_list(t_start, t_end)

    def _campaign_phase_bounds(ts_min: pd.Timestamp, ts_max: pd.Timestamp) -> tuple[pd.Timestamp, pd.Timestamp]:
        """
        Return the enclosing phase bounds [lo, hi] for a campaign's timestamps.

        Use:
            Keeps shifted campaigns strictly inside [p_start, p_end] and one split phase.
        How it works:
            Finds the interval in phase_intervals enclosing [ts_min, ts_max]; falls back to [t_start, t_end].
        Concepts:
            Boundary-preserving interval lookup.
        Places used:
            _calibrate_contract_j().
        Output:
            Before: campaign min/max timestamps. After: inclusive (lo, hi) bounds.
        """
        for lo, hi in phase_intervals:
            if lo <= ts_min and ts_max <= hi:
                return lo, hi
        return t_start, t_end

    overlap_amt, overlap_hr = 0.0, 0.0
    g_mask = df["label"] == 0
    f_mask = df["label"] == 1
    g_amts_all = df.loc[g_mask, "amount"].to_numpy()
    g_banks_all = df.loc[g_mask, "bank_id"].to_numpy()
    g_hrs_all = df.loc[g_mask, "timestamp"].dt.hour.to_numpy()

    g_hr_hist, _ = np.histogram(g_hrs_all, bins=np.arange(25))
    g_hr_dist = g_hr_hist / max(int(g_hr_hist.sum()), 1)

    for _ in range(25):
        f_amts = df.loc[f_mask, "amount"].to_numpy()
        f_hrs = df.loc[f_mask, "timestamp"].dt.hour.to_numpy()
        overlap_amt = compute_amount_overlap(f_amts, g_amts_all, n_bins=amt_bins)
        overlap_hr = compute_hour_overlap(f_hrs, g_hrs_all)
        if overlap_amt >= min_ov and overlap_hr >= min_ov:
            break

        # 1. Whole-campaign hour calibration (excess bin -> deficit bin)
        if overlap_hr < min_ov:
            non_struct = f_mask & (~df["fraud_type"].isin(["fan_out", "fan_in", "possible_mule_network"]))
            sub = df.loc[non_struct, ["timestamp", "campaign_id"]].copy()
            sub["_cmp_key"] = sub["campaign_id"].fillna(sub.index.to_series().astype(str))
            campaigns = [grp.index.to_numpy() for _, grp in sub.groupby("_cmp_key", sort=False)]
            f_hr_counts, _ = np.histogram(f_hrs, bins=np.arange(25))
            n_f_hr = max(int(f_hr_counts.sum()), 1)
            cur_hr_ov = float(np.sum(np.minimum(f_hr_counts / n_f_hr, g_hr_dist)))
            target_hr_ov = min(0.99, min_ov + 0.005)

            for c_pos in rng.permutation(len(campaigns)):
                if cur_hr_ov >= target_hr_ov:
                    break
                idx_arr = campaigns[c_pos]
                ts_arr = df.loc[idx_arr, "timestamp"]
                old_hrs = ts_arr.dt.hour.to_numpy()
                h_start = int(ts_arr.min().hour)
                f_hr_dist = f_hr_counts / n_f_hr
                if f_hr_dist[h_start] <= g_hr_dist[h_start] + 1e-12:
                    continue

                deficits = np.maximum(0.0, g_hr_dist - f_hr_dist)
                if deficits.sum() <= 0.0:
                    break
                phase_lo, phase_hi = _campaign_phase_bounds(ts_arr.min(), ts_arr.max())
                probs = deficits / deficits.sum()

                for _ in range(3):
                    h_t = int(rng.choice(24, p=probs))
                    delta_h = h_t - h_start
                    if delta_h == 0:
                        continue
                    new_ts = ts_arr + pd.Timedelta(hours=delta_h)
                    if new_ts.min() < phase_lo or new_ts.max() > phase_hi:
                        continue
                    new_hrs = new_ts.dt.hour.to_numpy()
                    cand_counts = f_hr_counts.copy()
                    np.add.at(cand_counts, old_hrs, -1)
                    np.add.at(cand_counts, new_hrs, 1)
                    new_ov = float(np.sum(np.minimum(cand_counts / n_f_hr, g_hr_dist)))
                    if new_ov > cur_hr_ov + 1e-12:
                        df.loc[idx_arr, "timestamp"] = new_ts
                        f_hr_counts = cand_counts
                        cur_hr_ov = new_ov
                        break

        # 2. Protected amount calibration (excess bin -> deficit bin, same-bank preferred)
        if overlap_amt < min_ov:
            edges = np.unique(np.percentile(df["amount"].to_numpy(), np.linspace(0.0, 100.0, amt_bins + 1)))
            if len(edges) >= 2:
                n_q = len(edges) - 1
                g_bins = np.clip(np.searchsorted(edges[1:-1], g_amts_all, side="right"), 0, n_q - 1)
                g_hist = np.bincount(g_bins, minlength=n_q)
                g_prob = g_hist / max(int(g_hist.sum()), 1)

                g_pool_global = {q: g_amts_all[g_bins == q] for q in range(n_q)}
                g_pool_bank: dict[tuple[str, int], np.ndarray] = {}
                for bk in np.unique(g_banks_all):
                    bk_mask = g_banks_all == bk
                    for q in range(n_q):
                        vals = g_amts_all[bk_mask & (g_bins == q)]
                        if len(vals):
                            g_pool_bank[(str(bk), q)] = vals

                f_indices = df.index[f_mask].to_numpy()
                f_vals = df.loc[f_indices, "amount"].to_numpy()
                f_bins = np.clip(np.searchsorted(edges[1:-1], f_vals, side="right"), 0, n_q - 1)
                f_counts = np.bincount(f_bins, minlength=n_q)
                n_f_amt = max(int(f_counts.sum()), 1)

                f_sub = df.loc[f_indices]
                cmp_sizes = f_sub["campaign_id"].map(f_sub["campaign_id"].value_counts()).fillna(1)
                has_abn_tag = f_sub["pattern_tags"].fillna("").str.contains("abnormal_spending", regex=False)
                is_multi_ato = (f_sub["fraud_type"] == "possible_account_takeover") & (cmp_sizes > 1)
                is_protected = (
                    f_sub["fraud_type"].isin(["abnormal_spending", "fan_out", "fan_in", "possible_mule_network"])
                    | has_abn_tag
                    | is_multi_ato
                )
                elig_mask = (~is_protected).to_numpy()
                elig_indices = f_indices[elig_mask]
                elig_bins = f_bins[elig_mask]

                target_amt_ov = min(0.99, min_ov + 0.005)
                cur_amt_ov = float(np.sum(np.minimum(f_counts / n_f_amt, g_prob)))
                excess_order = sorted(
                    range(n_q),
                    key=lambda q: float(f_counts[q] / n_f_amt - g_prob[q]),
                    reverse=True,
                )
                for q in excess_order:
                    if cur_amt_ov >= target_amt_ov:
                        break
                    excess_frac = float(f_counts[q] / n_f_amt - g_prob[q])
                    if excess_frac <= 0.0:
                        break
                    q_elig = elig_indices[elig_bins == q]
                    if len(q_elig) == 0:
                        continue
                    move_n = min(len(q_elig), max(1, int(np.ceil(excess_frac * n_f_amt))))
                    chosen = rng.choice(q_elig, size=move_n, replace=False)
                    for row_idx in chosen:
                        deficits = np.maximum(0.0, g_prob - (f_counts / n_f_amt))
                        if deficits.sum() <= 0.0:
                            break
                        q_t = int(rng.choice(n_q, p=deficits / deficits.sum()))
                        bank = str(df.at[row_idx, "bank_id"])
                        pool = g_pool_bank.get((bank, q_t))
                        if pool is None or len(pool) == 0:
                            pool = g_pool_global[q_t]
                        if len(pool) == 0:
                            continue
                        df.at[row_idx, "amount"] = float(pool[int(rng.integers(0, len(pool)))])
                        f_counts[q] -= 1
                        f_counts[q_t] += 1
                        cur_amt_ov = float(np.sum(np.minimum(f_counts / n_f_amt, g_prob)))
                        if cur_amt_ov >= target_amt_ov:
                            break

    f_amts = df.loc[f_mask, "amount"].to_numpy()
    f_hrs = df.loc[f_mask, "timestamp"].dt.hour.to_numpy()
    overlap_amt = compute_amount_overlap(f_amts, g_amts_all, n_bins=amt_bins)
    overlap_hr = compute_hour_overlap(f_hrs, g_hrs_all)
    return df, overlap_amt, overlap_hr


def _verify_fanout_structure(
    df: pd.DataFrame, accounts_df: pd.DataFrame, win_sec: int, min_rec: int, min_amt: float
) -> dict:
    """
    Verify valid cross-bank fan_out campaigns exist in generated data.

    Use:
        Validates Pattern 4 structural integrity before exporting dataset_v1.
    How it works:
        Groups fan_out rows by campaign_id and checks single sender, distinct receiver
        count >= min_rec, span <= win_sec, total >= min_amt, and >= 2 external banks.
    Concepts:
        Contract C cross-bank fan-out verification.
    Places used:
        data/generators/__main__.py (main).
    Output:
        Before: generated df and accounts_df. After: summary dict with passes flag.
    """
    fo = df[df["fraud_type"] == "fan_out"].copy()
    if len(fo) == 0:
        return {"found": False, "passes": False, "n_valid_campaigns": 0}
    acct_bank = accounts_df.set_index("account_id")["bank_id"].to_dict()
    valid_campaigns = 0
    first_info = {}
    for cmp_id, grp in fo.groupby("campaign_id"):
        if grp["sender_account_id"].nunique() != 1:
            continue
        recvs = grp["receiver_account_id"].unique()
        span = (grp["timestamp"].max() - grp["timestamp"].min()).total_seconds()
        tot = float(grp["amount"].sum())
        rbanks = {acct_bank.get(r) for r in recvs} - {grp["bank_id"].iloc[0], None}
        if len(recvs) >= min_rec and span <= win_sec and tot >= min_amt and len(rbanks) >= 2:
            valid_campaigns += 1
            if not first_info:
                first_info = {
                    "campaign_id": cmp_id,
                    "sender": grp["sender_account_id"].iloc[0],
                    "sender_bank": grp["bank_id"].iloc[0],
                    "n_receivers": int(len(recvs)),
                    "window_seconds": int(span),
                    "total_amount": round(tot, 2),
                    "n_receiver_banks": int(len(rbanks)),
                }
    return {"found": True, "passes": valid_campaigns >= 1, "n_valid_campaigns": valid_campaigns, **first_info}


def _verify_fanin_structure(df: pd.DataFrame, win_sec: int, min_snd: int) -> dict:
    """
    Verify valid cross-bank fan_in campaigns exist in generated data.

    Use:
        Validates Pattern 5 structural integrity before exporting dataset_v1.
    How it works:
        Groups fan_in rows by campaign_id and checks single receiver, unique senders >= min_snd,
        span <= win_sec, and >= 2 origin sender banks.
    Concepts:
        Contract C cross-bank fan-in concentration verification.
    Places used:
        data/generators/__main__.py (main).
    Output:
        Before: generated df. After: summary dict with passes flag.
    """
    fi = df[df["fraud_type"] == "fan_in"].copy()
    if len(fi) == 0:
        return {"found": False, "passes": False, "n_valid_campaigns": 0}
    valid_campaigns = 0
    first_info = {}
    for cmp_id, grp in fi.groupby("campaign_id"):
        if grp["receiver_account_id"].nunique() != 1:
            continue
        senders = grp["sender_account_id"].unique()
        span = (grp["timestamp"].max() - grp["timestamp"].min()).total_seconds()
        sbanks = grp["bank_id"].nunique()
        if len(senders) >= min_snd and span <= win_sec and sbanks >= 2:
            valid_campaigns += 1
            if not first_info:
                first_info = {
                    "campaign_id": cmp_id,
                    "receiver": grp["receiver_account_id"].iloc[0],
                    "n_senders": int(len(senders)),
                    "n_sender_banks": int(sbanks),
                    "window_seconds": int(span),
                }
    return {"found": True, "passes": valid_campaigns >= 1, "n_valid_campaigns": valid_campaigns, **first_info}


def _verify_mule_chain_structure(df: pd.DataFrame, win_sec: int, min_ret: float) -> dict:
    """
    Verify complete 5-node / 3-fraud-hop possible_mule_network chains exist.

    Use:
        Validates Pattern 6 multi-hop chain structure and victim leg linkage.
    How it works:
        Checks each 3-hop campaign has continuous receiver->sender chain links,
        hop intervals <= win_sec, amount retention >= min_ret, and valid genuine victim leg.
    Concepts:
        Multi-hop cross-bank retention & Contract B/E verification.
    Places used:
        data/generators/__main__.py (main).
    Output:
        Before: generated df. After: summary dict with passes flag.
    """
    mule = df[df["fraud_type"] == "possible_mule_network"].copy()
    if len(mule) == 0:
        return {"found": False, "passes": False, "n_valid_chains": 0}
    gen = df[df["label"] == 0]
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
        if not (0 <= g12 <= win_sec and 0 <= g23 <= win_sec):
            continue
        if h2["amount"] / h1["amount"] < min_ret or h3["amount"] / h2["amount"] < min_ret:
            continue
        vic = gen[gen["receiver_account_id"] == h1["sender_account_id"]]
        if len(vic) == 0:
            continue
        td = (h1["timestamp"] - vic["timestamp"]).dt.total_seconds()
        ok = vic[(td >= 0) & (td <= win_sec)]
        if len(ok) > 0 and float(h1["amount"]) / float(ok.iloc[0]["amount"]) >= min_ret:
            valid += 1
    return {"found": True, "passes": valid >= 1, "n_valid_chains": valid}


def _measure_non_iid(df: pd.DataFrame, accounts_df: pd.DataFrame, bank_names: list[str]) -> dict:
    """
    Compute per-bank Non-IID measurements across all 5 axes (Contract D).

    Use:
        Summarizes bank scale, rail mix, amount distributions, tx/sender, fraud mix, and mean hour.
    How it works:
        Slices df and accounts_df per bank and computes normalized summary metrics.
    Concepts:
        Contract D multi-axis Non-IID federated heterogeneity quantification.
    Places used:
        data/generators/__main__.py (main) -> profiling.py & GENERATION_NOTES.md.
    Output:
        Before: df, accounts_df, bank_names. After: dict keyed by bank_id.
    """
    acct_counts = accounts_df.groupby("bank_id").size().to_dict()
    stats = {}
    for bank in bank_names:
        bdf = df[df["bank_id"] == bank]
        frd = bdf[bdf["label"] == 1]
        n_accts = max(int(acct_counts.get(bank, 1)), 1)
        stats[bank] = {
            "total_tx": int(len(bdf)),
            "fraud_tx": int(len(frd)),
            "type_mix": {k: round(float(v), 4) for k, v in bdf["transaction_type"].value_counts(normalize=True).to_dict().items()},
            "amount_median": round(float(bdf["amount"].median()), 2),
            "amount_mean": round(float(bdf["amount"].mean()), 2),
            "tx_per_sender": round(len(bdf) / n_accts, 2),
            "fraud_type_mix": {k: round(float(v), 4) for k, v in frd["fraud_type"].value_counts(normalize=True).to_dict().items()},
            "mean_hour": round(float(bdf["timestamp"].dt.hour.mean()), 2),
        }
    return stats


def _measure_temporal_drift(df: pd.DataFrame, periods: list[dict]) -> dict:
    """
    Compute per-period volume, fraud count, UPI share, and mean amount.

    Use:
        Documents temporal non-stationarity across Jan-Feb, Mar-Apr, and May-Jun.
    How it works:
        Filters df per configured period window and computes volume, fraud, UPI share, and mean.
    Concepts:
        Longitudinal covariate drift measurement.
    Places used:
        data/generators/__main__.py (main) -> profiling.py.
    Output:
        Before: df and period configs. After: dict keyed by period label.
    """
    ts = df["timestamp"]
    out = {}
    for p in periods:
        s = datetime.strptime(p["start"], "%Y-%m-%d %H:%M:%S")
        e = datetime.strptime(p["end"], "%Y-%m-%d %H:%M:%S")
        pdf = df[(ts >= s) & (ts <= e)]
        out[p["label"]] = {
            "total_tx": int(len(pdf)),
            "fraud_tx": int((pdf["label"] == 1).sum()),
            "upi_frac": round(float((pdf["transaction_type"] == "UPI").mean()), 4) if len(pdf) else 0.0,
            "mean_amount": round(float(pdf["amount"].mean()), 2) if len(pdf) else 0.0,
        }
    return out


def _write_versioned_dataset(
    df: pd.DataFrame,
    accounts_df: pd.DataFrame,
    cfg: dict,
    version_dir: str,
) -> dict:
    """
    Export dataset_v1 with separated scoring-time CSV, metadata CSV, complete-campaign
    dev sample, 20 Person 3 JSON examples, frozen config snapshot, and SHA-256 manifest.

    Use:
        Produces Stage 1 deliverables consumable by Person 2 and Person 3 without leakage.
    How it works:
        Separates SCORING_COLUMNS from METADATA_COLUMNS, builds a stratified
        dev sample keeping full campaigns intact, writes JSON examples & manifest.
    Concepts:
        Strict feature/label separation (Stage 1 gate) + handoff packaging.
    Places used:
        data/generators/__main__.py (main).
    Output:
        Before: combined validated df. After: written dataset_v1/ files + manifest dict.
    """
    os.makedirs(version_dir, exist_ok=True)
    df_fmt = df.copy()
    df_fmt["timestamp"] = df_fmt["timestamp"].dt.strftime("%Y-%m-%d %H:%M:%S")

    tx_path = os.path.join(version_dir, "transactions.csv")
    meta_path = os.path.join(version_dir, "evaluation_metadata.csv")
    acct_path = os.path.join(version_dir, "accounts.csv")
    dev_tx_path = os.path.join(version_dir, "sample_dev_transactions.csv")
    dev_meta_path = os.path.join(version_dir, "sample_dev_metadata.csv")
    p3_json_path = os.path.join(version_dir, "sample_p3_requests.json")
    cfg_snap_path = os.path.join(version_dir, "generation_config_v1.json")
    manifest_path = os.path.join(version_dir, "manifest.json")

    df_fmt[SCORING_COLUMNS].to_csv(tx_path, index=False)
    df_fmt[METADATA_COLUMNS].to_csv(meta_path, index=False)
    accounts_df.to_csv(acct_path, index=False)

    dev_indices = set()
    for bank in cfg["banks"].keys():
        gen_idx = df_fmt[(df_fmt["bank_id"] == bank) & (df_fmt["label"] == 0)].index[:320]
        dev_indices.update(gen_idx.tolist())
    for pat in cfg["fraud_pattern_names"]:
        cids = df_fmt.loc[df_fmt["fraud_type"] == pat, "campaign_id"].dropna().unique()[:12]
        pat_sub = df_fmt[df_fmt["campaign_id"].isin(cids)]
        dev_indices.update(pat_sub.index.tolist())
        if pat == "possible_mule_network":
            mules = set(pat_sub["sender_account_id"].unique())
            vic_idx = df_fmt[(df_fmt["label"] == 0) & (df_fmt["receiver_account_id"].isin(mules))].index
            dev_indices.update(vic_idx.tolist())

    dev_df = df_fmt.loc[sorted(dev_indices)].reset_index(drop=True)
    dev_df[SCORING_COLUMNS].to_csv(dev_tx_path, index=False)
    dev_df[METADATA_COLUMNS].to_csv(dev_meta_path, index=False)

    examples = []
    hrs = df["timestamp"].dt.hour
    for bank in cfg["banks"].keys():
        day_gen = df_fmt[(df_fmt["bank_id"] == bank) & (df_fmt["label"] == 0) & (hrs >= 10) & (hrs <= 18)]
        row = day_gen.iloc[0] if len(day_gen) else df_fmt[(df_fmt["bank_id"] == bank) & (df_fmt["label"] == 0)].iloc[0]
        examples.append({
            "example_category": "genuine_daytime",
            "payload": {c: (float(row[c]) if c == "amount" else str(row[c])) for c in SCORING_COLUMNS},
            "expected_ground_truth_eval_only": {"label": 0, "fraud_type": None},
        })
    for pat in cfg["fraud_pattern_names"]:
        sub = df_fmt[df_fmt["fraud_type"] == pat].head(2)
        for _, row in sub.iterrows():
            examples.append({
                "example_category": f"pattern:{pat}",
                "payload": {c: (float(row[c]) if c == "amount" else str(row[c])) for c in SCORING_COLUMNS},
                "expected_ground_truth_eval_only": {
                    "label": 1,
                    "fraud_type": str(row["fraud_type"]),
                    "pattern_tags": str(row["pattern_tags"]),
                    "campaign_id": str(row["campaign_id"]),
                },
            })
    extra_gen = df_fmt[(df_fmt["label"] == 0) & (hrs >= 12) & (df_fmt["transaction_type"].isin(["UPI", "RTGS", "credit_card"]))].iloc[5:8]
    for _, row in extra_gen.iterrows():
        examples.append({
            "example_category": "genuine_cross_rail",
            "payload": {c: (float(row[c]) if c == "amount" else str(row[c])) for c in SCORING_COLUMNS},
            "expected_ground_truth_eval_only": {"label": 0, "fraud_type": None},
        })
    examples = examples[:20]

    with open(p3_json_path, "w", encoding="utf-8") as fh:
        json.dump(examples, fh, indent=2)
    with open(cfg_snap_path, "w", encoding="utf-8") as fh:
        json.dump(cfg, fh, indent=2)

    artifacts = {
        "transactions.csv": tx_path,
        "evaluation_metadata.csv": meta_path,
        "accounts.csv": acct_path,
        "sample_dev_transactions.csv": dev_tx_path,
        "sample_dev_metadata.csv": dev_meta_path,
        "sample_p3_requests.json": p3_json_path,
        "generation_config_v1.json": cfg_snap_path,
    }
    manifest = {
        "dataset_version": cfg["dataset_version"],
        "schema_version": cfg["schema_version"],
        "generator_version": cfg["generator_version"],
        "seed": cfg["seed"],
        "total_rows": int(len(df_fmt)),
        "genuine_rows": int((df_fmt["label"] == 0).sum()),
        "fraud_rows": int((df_fmt["label"] == 1).sum()),
        "dev_sample_rows": int(len(dev_df)),
        "p3_example_count": len(examples),
        "checksums_sha256": {name: _sha256_file(p) for name, p in artifacts.items()},
    }
    pop_tag = str(cfg.get("population_tag", "")).strip()
    if pop_tag or "population_role" in cfg:
        manifest["population_tag"] = pop_tag
        manifest["population_role"] = str(cfg.get("population_role", "canonical")).strip() or "canonical"
    with open(manifest_path, "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2)
    return manifest


def _write_notes(path: str, stats: dict, bank_names: list[str]) -> None:
    """
    Write machine-readable GENERATION_NOTES.md summary into the raw output directory.

    Use:
        Captures dataset dimensions, Contract J/D metrics, structural checks, and SHA-256 hashes.
    How it works:
        Formats stats dict into markdown sections and writes to path.
    Concepts:
        Self-documenting raw dataset release notes.
    Places used:
        data/generators/__main__.py (main).
    Output:
        Before: summary stats dict. After: written GENERATION_NOTES.md on disk.
    """
    lines = [
        "# GENERATION_NOTES.md",
        f"## Generator Version: {stats['generator_version']}",
        f"## Seed: {stats['seed']}",
        f"## Generation Date: {stats['generation_date']}",
        "",
        "---",
        "",
        "## Dataset Dimensions",
        f"- Total rows:       {stats['total_rows']:,}",
        f"- Genuine rows:     {stats['genuine_rows']:,}",
        f"- Fraud rows:       {stats['fraud_rows']:,}",
        f"- Fraud prevalence: {stats['fraud_prevalence']:.4%}",
        f"- Prevalence in range [0.1%, 1.5%]: {stats['prevalence_ok']}",
        "",
        "## Contract J - Overlap Coefficients",
        f"- Amount overlap (20 quantile bins): **{stats['overlap_amount']:.6f}**",
        f"- Hour overlap   (24 hourly bins):   **{stats['overlap_hour']:.6f}**",
        "",
        "## Structural Pattern Checks",
        f"- fan_out:               {stats['fanout']}",
        f"- fan_in:                {stats['fanin']}",
        f"- possible_mule_network: {stats['mule']}",
        "",
        "## Bank Summary (Contract D)",
        "| Bank | Total TX | Fraud TX | Median INR | Mean INR | TX/Sender | Mean Hour |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for b in bank_names:
        bs = stats["bank_stats"][b]
        lines.append(
            f"| {b} | {bs['total_tx']:,} | {bs['fraud_tx']:,} | "
            f"{bs['amount_median']:,.2f} | {bs['amount_mean']:,.2f} | "
            f"{bs['tx_per_sender']:.2f} | {bs['mean_hour']:.2f} |"
        )
    lines += [
        "",
        "## Reproducibility SHA-256",
        f"- data/raw/synthetic_transactions.csv:         {stats['raw_tx_sha256']}",
        f"- data/versions/dataset_v1/transactions.csv:   {stats['v1_tx_sha256']}",
        f"- engineer_features compatibility:             {stats['engineer_features_result']}",
    ]
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")


def main(argv: Optional[list[str]] = None) -> None:
    """
    Execute the complete FedShield Stage 1 dataset generation pipeline.

    Use:
        CLI entry point via `python -m data.generators`.
    How it works:
        Loads config, applies optional seed/population overrides, runs generation ->
        targeted Contract J calibration -> chronological sorting/IDs -> quality validation ->
        structural checks -> raw & versioned exports (supporting --out-raw-dir /
        --out-version-dir / --profiling-docs-dir / --profiling-plots-dir) -> SVG report.
    Concepts:
        End-to-end reproducible synthetic data engineering (Stage 1).
    Places used:
        CLI, tests/unit/test_dataset_generation.py.
    Output:
        Before: empty/prior output dirs. After: validated raw, versioned, and optional docs.
    """
    parser = argparse.ArgumentParser(description="FedShield Stage 1 Dataset Generator")
    parser.add_argument("--config", type=str, default=None, help="Path to JSON config")
    parser.add_argument("--seed", type=int, default=None, help="Optional RNG seed override")
    parser.add_argument("--skip-profiling", action="store_true", help="Skip SVG report generation")
    parser.add_argument("--out-raw-dir", type=str, default=None, help="Optional directory for raw CSV outputs")
    parser.add_argument("--out-version-dir", type=str, default=None, help="Optional directory for versioned dataset outputs")
    parser.add_argument("--population-tag", type=str, default=None, help="Optional population tag override (e.g. DEV101)")
    parser.add_argument("--population-role", type=str, default=None, help="Optional population role label (e.g. canonical, dev, eval)")
    parser.add_argument("--profiling-docs-dir", type=str, default=None, help="Optional directory for profiling markdown report")
    parser.add_argument("--profiling-plots-dir", type=str, default=None, help="Optional directory for profiling SVG plots")
    args = parser.parse_args(argv)

    cfg = load_config(config_path=args.config, seed_override=args.seed)
    if args.population_tag is not None:
        cfg["population_tag"] = args.population_tag
    if args.population_role is not None:
        cfg["population_role"] = args.population_role
    seed = int(cfg["seed"])
    rng = np.random.default_rng(seed)
    bank_names = list(cfg["banks"].keys())
    tx_types = list(cfg["transaction_types"])

    raw_dir = args.out_raw_dir or RAW_DIR
    version_dir = args.out_version_dir or os.path.join(ROOT_DIR, "data", "versions", cfg["dataset_version"])
    docs_dir = args.profiling_docs_dir or DOCS_DIR
    plots_dir = args.profiling_plots_dir or (
        os.path.join(args.profiling_docs_dir, "plots") if args.profiling_docs_dir else PLOTS_DIR
    )
    tx_out_path = os.path.join(raw_dir, "synthetic_transactions.csv")
    acct_out_path = os.path.join(raw_dir, "accounts.csv")
    notes_out_path = os.path.join(raw_dir, "GENERATION_NOTES.md")

    print("=" * 62)
    print(f"  FedShield Stage 1 -- Dataset Generator  v{cfg['generator_version']}")
    print(f"  Seed: {seed}  |  Dataset: {cfg['dataset_version']}")
    print("=" * 62)

    print("\n[1/7] Generating heterogeneous accounts & customer latents...")
    accounts_df = generate_accounts(rng, int(cfg["target_accounts"]), cfg=cfg)
    latents = generate_account_latents(accounts_df, rng, cfg=cfg)
    print(f"      Accounts: {len(accounts_df):,} across {accounts_df['bank_id'].nunique()} banks")

    print("\n[2/7] Generating genuine transactions & hard negatives...")
    genuine_rows = generate_genuine_transactions(accounts_df, rng, account_latents=latents, cfg=cfg)
    print(f"      Genuine rows: {len(genuine_rows):,}")

    print("\n[3/7] Generating 6 FedShield fraud patterns (Contract E)...")
    fraud_gen = FraudGenerator(accounts_df, rng, account_latents=latents, cfg=cfg)
    fraud_rows, victim_rows = fraud_gen.generate_all(total_genuine_count=len(genuine_rows))
    print(f"      Fraud rows: {len(fraud_rows):,} | Victim rows (label=0): {len(victim_rows):,}")

    print("\n[4/7] Calibrating Contract J overlaps & assigning chronological IDs...")
    df = pd.DataFrame(genuine_rows + victim_rows + fraud_rows)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    p_start = datetime.strptime(cfg["time_window"]["start"], "%Y-%m-%d %H:%M:%S")
    p_end = datetime.strptime(cfg["time_window"]["end"], "%Y-%m-%d %H:%M:%S")
    min_ov = float(cfg["overlap_contract_j"]["min_overlap"])
    df, overlap_amt, overlap_hr = _calibrate_contract_j(
        df, rng, min_ov, int(cfg["overlap_contract_j"]["amount_bins"]), p_start=p_start, p_end=p_end,
    )
    print(f"      Amount overlap: {overlap_amt:.6f} | Hour overlap: {overlap_hr:.6f}")
    if overlap_amt < min_ov or overlap_hr < min_ov:
        print(f"[FAIL] Contract J overlap below {min_ov}.", file=sys.stderr)
        sys.exit(1)
    df = _assign_tx_ids(df, rng)

    print("\n[5/7] Validating Phase 1.5 quality checks & Contract B...")
    _validate_quality_and_contracts(
        df, accounts_df, p_start, p_end,
        float(cfg["fraud_prevalence"]["min"]), float(cfg["fraud_prevalence"]["max"]),
    )

    print("\n[6/7] Verifying structural network patterns (fan_out, fan_in, mule)...")
    sp = cfg["structural_patterns"]
    fanout_res = _verify_fanout_structure(df, accounts_df, sp["fanout_window_seconds"], sp["fanout_min_receivers"], sp["fanout_min_amount"])
    fanin_res = _verify_fanin_structure(df, sp["fanin_window_seconds"], sp["fanin_min_senders"])
    mule_res = _verify_mule_chain_structure(df, sp["mule_hop_window_seconds"], sp["mule_min_retention"])
    print(f"      fan_out valid: {fanout_res.get('n_valid_campaigns', 0)} | fan_in valid: {fanin_res.get('n_valid_campaigns', 0)} | mule chains valid: {mule_res.get('n_valid_chains', 0)}")
    if not (fanout_res.get("passes") and fanin_res.get("passes") and mule_res.get("passes")):
        print("[FAIL] One or more structural fraud pattern checks failed.", file=sys.stderr)
        sys.exit(1)

    print("\n[7/7] Writing raw outputs, versioned dataset, and profiling report...")
    os.makedirs(raw_dir, exist_ok=True)
    df_raw = df[RAW_COLUMNS].copy()
    df_raw["timestamp"] = df_raw["timestamp"].dt.strftime("%Y-%m-%d %H:%M:%S")
    df_raw.to_csv(tx_out_path, index=False)
    accounts_df.to_csv(acct_out_path, index=False)

    manifest = _write_versioned_dataset(df, accounts_df, cfg, version_dir)

    acct_bank = accounts_df.set_index("account_id")["bank_id"].to_dict()
    gen_df = df[df["label"] == 0]
    cross_gen_frac = float((gen_df["bank_id"] != gen_df["receiver_account_id"].map(acct_bank)).mean())

    ef_status = "Person 1 engineer_features() deferred to Stage 2."
    try:
        from src.fraud_ml.features import engineer_features  # type: ignore
        feats = engineer_features(df.head(50).copy())
        ef_status = f"engineer_features() verified: {feats.shape[1]} feature columns."
    except ImportError:
        pass
    except Exception as exc:
        ef_status = f"engineer_features() raised: {exc}"

    total_rows = len(df)
    fraud_count = int((df["label"] == 1).sum())
    stats = {
        "generator_version": cfg["generator_version"],
        "seed": seed,
        "generation_date": cfg["generation_date"],
        "total_rows": total_rows,
        "genuine_rows": total_rows - fraud_count,
        "fraud_rows": fraud_count,
        "fraud_prevalence": fraud_count / total_rows,
        "prevalence_ok": True,
        "overlap_amount": overlap_amt,
        "overlap_hour": overlap_hr,
        "fanout": fanout_res,
        "fanin": fanin_res,
        "mule": mule_res,
        "bank_stats": _measure_non_iid(df, accounts_df, bank_names),
        "temporal_stats": _measure_temporal_drift(df, cfg["time_window"]["periods"]),
        "cross_bank_genuine_frac": cross_gen_frac,
        "raw_tx_sha256": _sha256_file(tx_out_path),
        "v1_tx_sha256": manifest["checksums_sha256"]["transactions.csv"],
        "engineer_features_result": ef_status,
    }
    _write_notes(notes_out_path, stats, bank_names)

    if not args.skip_profiling:
        report_path = generate_profiling_report(df, accounts_df, stats, docs_dir, plots_dir, bank_names, tx_types)
        print(f"[OK]   Profiling report -> {report_path}")

    print("\n" + "=" * 62)
    print("  STAGE 1 GENERATION COMPLETE")
    print("=" * 62)
    print(f"  Rows: {total_rows:,} | Fraud: {fraud_count:,} ({fraud_count / total_rows:.4%})")
    print(f"  Raw CSV SHA-256:       {stats['raw_tx_sha256']}")
    print(f"  dataset_v1 tx SHA-256: {stats['v1_tx_sha256']}")
    print("  Dataset is READY for Person 2 (FL/privacy) and Person 3 (app/DB).")


if __name__ == "__main__":
    main()
