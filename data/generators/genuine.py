"""
genuine.py — Normal (non-fraudulent) transaction and hard-negative generator.

What this file does:
    Generates ordinary banking transactions across all five simulated banks using
    per-account latent profiles (amount baseline and activity rate), chronological
    per-sender repeat-vs-new beneficiary selection (`new_beneficiary_rate`), and
    legitimate hard negatives: off-peak activity, occasional 2-3.5x purchases,
    burst days, cross-bank transfers, legitimate batch fan-out disbursements,
    and legitimate merchant fan-in inflows.

Overall design:
    Vectorised numpy batch generation per bank for base + burst transactions,
    chronological counterparty book (`seen_same` / `seen_cross`) per sender,
    plus compact hard-negative lookalike injections. All timestamps use UTC
    POSIX arithmetic and are strictly clamped within configured period bounds.

Elements:
    generate_genuine_transactions(accounts_df, rng, account_latents=None, cfg=None)
    _utc_epoch(dt) -> int
    _period_epochs(period_bounds) -> tuple[np.ndarray, np.ndarray, np.ndarray]
    _sample_merchant_categories(rng, type_arr, cats_arr=None) -> np.ndarray
    _period_for_batch(rng, n, weights) -> np.ndarray
    _epochs_for_batch(rng, period_arr, hour_arr, p_starts, p_spans, p_ends) -> np.ndarray
    _hours_for_batch(rng, mu, sigma, n, unusual_mask) -> np.ndarray
    _amounts_for_batch(rng, mu_arr, sigma, period_arr, scales, extra_large_mask) -> np.ndarray
    _types_for_batch(rng, base_weights, period_arr, upi_drift, types_arr=None) -> np.ndarray
    _pick_receivers_batch(...) -> np.ndarray
    _rows_from_arrays(...) -> list[dict]

Final output:
    list[dict] where every row has label=0 and evaluation metadata fields set to None.
"""

import calendar
from collections import defaultdict
from datetime import datetime
from typing import Optional
import numpy as np
import pandas as pd

from data.generators.config import (
    BANKS, TRANSACTION_TYPES, MERCHANT_CATEGORIES, MERCHANT_WEIGHTS_BY_TYPE,
    CURRENCY, PERIOD_BOUNDS, PERIOD_VOLUME_WEIGHTS, PERIOD_AMOUNT_SCALE, PERIOD_UPI_DRIFT,
    CROSS_BANK_GENUINE_RATE, GENUINE_UNUSUAL_HOUR_RATE, GENUINE_BURST_PROB,
    GENUINE_LARGE_TX_PROB, GENUINE_NEW_BENEFICIARY_RATE,
    LEGIT_FANOUT_EVENTS, LEGIT_FANIN_EVENTS,
)
from data.generators.partition import get_bank_accounts, get_other_bank_accounts

_TYPES_ARR = np.array(TRANSACTION_TYPES, dtype=object)
_CATS_ARR = np.array(MERCHANT_CATEGORIES, dtype=object)


def _utc_epoch(dt: datetime) -> int:
    """
    Convert a tz-naive datetime to a UTC POSIX epoch integer without local TZ drift.

    Use:
        Prevents Windows local-timezone offsets from shifting midnight boundaries.
    How it works:
        Uses calendar.timegm(dt.timetuple()) assuming naive datetimes are UTC.
    Concepts:
        Timezone-safe epoch arithmetic.
    Places used:
        data/generators/genuine.py (_period_epochs).
    Output:
        Before: naive datetime. After: int POSIX seconds in UTC.
    """
    return int(calendar.timegm(dt.timetuple()))


def _period_epochs(period_bounds: list) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Precompute UTC start, span, and end POSIX epoch arrays for period bounds.

    Use:
        Enables vectorised timestamp sampling strictly within configured dates.
    How it works:
        Converts each (start, end) tuple with _utc_epoch.
    Concepts:
        Vectorised date boundary lookup.
    Places used:
        data/generators/genuine.py (generate_genuine_transactions).
    Output:
        Before: list of datetime tuples. After: (starts, spans, ends) int64 arrays.
    """
    starts = np.array([_utc_epoch(s) for s, _ in period_bounds], dtype=np.int64)
    ends = np.array([_utc_epoch(e) for _, e in period_bounds], dtype=np.int64)
    spans = ends - starts
    return starts, spans, ends


def _sample_merchant_categories(
    rng: np.random.Generator,
    type_arr: np.ndarray,
    cats_arr: Optional[np.ndarray] = None,
) -> np.ndarray:
    """
    Sample merchant_category causally from transaction_type alone.

    Use:
        Populates merchant_category without referencing label or fraud_type.
    How it works:
        Groups indices by transaction_type, looks up causal rail weights with
        uniform fallback matching len(cats), and samples from cats_arr.
    Concepts:
        Causal attribute generation independent of target labels.
    Places used:
        data/generators/genuine.py (generate_genuine_transactions).
    Output:
        Before: object array of transaction types. After: object array of categories.
    """
    cats = cats_arr if cats_arr is not None else _CATS_ARR
    n_cats = len(cats)
    fallback = [1.0 / n_cats] * n_cats
    n = len(type_arr)
    out = np.empty(n, dtype=object)
    for tx_type in np.unique(type_arr):
        mask = type_arr == tx_type
        raw_w = MERCHANT_WEIGHTS_BY_TYPE.get(str(tx_type), fallback)
        w = np.array(raw_w if len(raw_w) == n_cats else fallback, dtype=float)
        w /= w.sum()
        out[mask] = rng.choice(cats, size=int(mask.sum()), p=w)
    return out


def _period_for_batch(rng: np.random.Generator, n: int, weights: list) -> np.ndarray:
    """
    Sample n period indices weighted by volume drift weights.

    Use:
        Distributes transactions across temporal drift periods.
    How it works:
        Normalizes weights and draws n period indices via rng.choice.
    Concepts:
        Multinomial temporal sampling.
    Places used:
        data/generators/genuine.py (generate_genuine_transactions).
    Output:
        Before: batch size n. After: int32 period index array (n,).
    """
    w = np.array(weights, dtype=float)
    w /= w.sum()
    return rng.choice(len(w), size=n, p=w).astype(np.int32)


def _epochs_for_batch(
    rng: np.random.Generator,
    period_arr: np.ndarray,
    hour_arr: np.ndarray,
    p_starts: np.ndarray,
    p_spans: np.ndarray,
    p_ends: np.ndarray,
) -> np.ndarray:
    """
    Generate n UTC POSIX epoch-second ints clamped strictly within each period.

    Use:
        Converts (period, hour) pairs to valid timestamps without Python loops.
    How it works:
        Samples random day offsets inside each period, floors to UTC midnight,
        adds desired hour/minute/second, and clamps to [p_starts, p_ends].
    Concepts:
        Vectorised calendar arithmetic in UTC.
    Places used:
        data/generators/genuine.py (generate_genuine_transactions).
    Output:
        Before: period_arr and hour_arr. After: int64 epoch array strictly in bounds.
    """
    n = len(period_arr)
    offsets = np.empty(n, dtype=np.int64)
    for p in range(len(p_starts)):
        mask = period_arr == p
        cnt = int(mask.sum())
        if cnt:
            offsets[mask] = rng.integers(0, int(p_spans[p]), size=cnt)

    epochs = ((p_starts[period_arr] + offsets) // 86400) * 86400
    minutes = rng.integers(0, 60, size=n, dtype=np.int64)
    secs = rng.integers(0, 60, size=n, dtype=np.int64)
    epochs = epochs + hour_arr.astype(np.int64) * 3600 + minutes * 60 + secs
    return np.clip(epochs, p_starts[period_arr], p_ends[period_arr])


def _hours_for_batch(
    rng: np.random.Generator,
    mu: float,
    sigma: float,
    n: int,
    unusual_mask: np.ndarray,
) -> np.ndarray:
    """
    Sample n hours in [0, 23]; unusual_mask rows get 25% off-peak probability.

    Use:
        Generates genuine transaction hours including legitimate late-night traffic.
    How it works:
        Normal draw clipped to [0, 23], overridden on 25% of unusual_mask rows.
    Concepts:
        Hard-negative overlap against unusual-hour anomaly signals.
    Places used:
        data/generators/genuine.py (generate_genuine_transactions).
    Output:
        Before: mu, sigma, mask. After: int32 hour array in [0, 23].
    """
    hours = np.clip(np.round(rng.normal(mu, sigma, size=n)), 0, 23).astype(np.int32)
    n_un = int(unusual_mask.sum())
    if n_un:
        fire = rng.random(size=n_un) < 0.25
        override = rng.choice(np.array([0, 1, 2, 3, 4, 22, 23], dtype=np.int32), size=n_un)
        tmp = hours[unusual_mask]
        tmp[fire] = override[fire]
        hours[unusual_mask] = tmp
    return hours


def _amounts_for_batch(
    rng: np.random.Generator,
    mu_arr: np.ndarray,
    sigma: float,
    period_arr: np.ndarray,
    scales: list,
    extra_large_mask: np.ndarray,
) -> np.ndarray:
    """
    Sample n INR amounts from per-account lognormal baselines with period drift.

    Use:
        Produces realistic per-customer spending plus 2-3.5x legitimate high-spend outliers.
    How it works:
        Draws exp(N(mu_arr, sigma)) * period_scale; scales extra_large_mask by U(2.0, 3.5).
    Concepts:
        Customer-personalized lognormal expenditure + hard negatives.
    Places used:
        data/generators/genuine.py (generate_genuine_transactions).
    Output:
        Before: per-tx mu array and drift indices. After: float64 INR amounts >= 1.0.
    """
    scale = np.array([scales[p] for p in period_arr], dtype=float)
    raw = np.exp(rng.normal(mu_arr, sigma)) * scale
    n_xl = int(extra_large_mask.sum())
    if n_xl:
        raw[extra_large_mask] *= rng.uniform(2.0, 3.5, size=n_xl)
    return np.maximum(1.0, np.round(raw, 2))


def _types_for_batch(
    rng: np.random.Generator,
    base_weights: list,
    period_arr: np.ndarray,
    upi_drift: float,
    types_arr: Optional[np.ndarray] = None,
) -> np.ndarray:
    """
    Sample n transaction types with progressive UPI-adoption drift across periods.

    Use:
        Simulates non-stationarity in payment rail popularity over 6 months.
    How it works:
        Shifts weight toward UPI (+upi_drift per period) when schema matches,
        normalizes probabilities, and draws from types_arr.
    Concepts:
        Covariate temporal drift across periods.
    Places used:
        data/generators/genuine.py (generate_genuine_transactions).
    Output:
        Before: base weights and period array. After: object array of transaction_type.
    """
    t_arr = types_arr if types_arr is not None else _TYPES_ARR
    n_types = len(t_arr)
    n = len(period_arr)
    result = np.empty(n, dtype=object)
    for p_idx in np.unique(period_arr):
        w = list(base_weights) if len(base_weights) == n_types else [1.0 / n_types] * n_types
        if n_types >= 3 and str(t_arr[0]) == "UPI":
            drift = int(p_idx) * upi_drift
            w[0] = w[0] + drift
            w[1] = max(0.01, w[1] - drift * 0.5)
            w[2] = max(0.01, w[2] - drift * 0.5)
        total = sum(w)
        probs = [x / total for x in w]
        mask = period_arr == p_idx
        cnt = int(mask.sum())
        if cnt:
            result[mask] = rng.choice(t_arr, size=cnt, p=probs)
    return result


def _pick_unseen_from_pool(
    rng: np.random.Generator,
    pool: list[str],
    sender: str,
    seen_set: set[str],
    fallback_pool: list[str],
) -> str:
    """
    Sample one receiver account != sender, preferring accounts outside seen_set.

    Use:
        Supports fast unseen-beneficiary selection in _pick_receivers_batch without
        scanning the entire account pool on every transaction.
    How it works:
        Tries 20 fast random index lookups before building an explicit filtered
        candidate list; falls back to already-seen or cross-pool valid accounts
        only if the pool is exhausted.
    Concepts:
        Amortized O(1) rejection sampling with deterministic exhaustive fallback.
    Places used:
        data/generators/genuine.py (_pick_receivers_batch).
    Output:
        Before: candidate pool and seen set. After: single receiver account_id != sender.
    """
    n_pool = len(pool)
    if n_pool > 0:
        for _ in range(20):
            cand = pool[int(rng.integers(0, n_pool))]
            if cand != sender and cand not in seen_set:
                return cand
        unseen = [a for a in pool if a != sender and a not in seen_set]
        if unseen:
            return unseen[int(rng.integers(0, len(unseen)))]
        valid = [a for a in pool if a != sender]
        if valid:
            return valid[int(rng.integers(0, len(valid)))]
    fb = [a for a in fallback_pool if a != sender]
    if not fb:
        raise ValueError(f"No valid receiver account available other than '{sender}'.")
    return fb[int(rng.integers(0, len(fb)))]


def _pick_receivers_batch(
    rng: np.random.Generator,
    n: int,
    sender_ids: np.ndarray,
    pool_same: np.ndarray,
    pool_other: np.ndarray,
    cross_mask: np.ndarray,
    new_beneficiary_rate: float = GENUINE_NEW_BENEFICIARY_RATE,
    epochs: Optional[np.ndarray] = None,
) -> np.ndarray:
    """
    Pick n receiver accounts chronologically respecting cross_mask, repeat rate, and sender != receiver.

    Use:
        Generates both intra-bank and legitimate cross-bank transfers (Contract C)
        while giving genuine senders realistic repeat-beneficiary histories so
        `is_new_beneficiary` separates genuine routine transfers from ATO drops.
    How it works:
        Processes transactions in chronological order (via epochs when provided),
        maintaining `seen_same` and `seen_cross` per sender. On first tx in the
        matching pool or with probability `new_beneficiary_rate`, picks a fresh
        unseen beneficiary and records it; otherwise reuses a seen beneficiary.
    Concepts:
        Contract C genuine cross-bank traffic, chronological counterparty graph,
        and non-self-loop invariant.
    Places used:
        data/generators/genuine.py (generate_genuine_transactions).
    Output:
        Before: sender_ids, pools, cross_mask. After: object array of receiver account_ids.
    """
    receivers = np.empty(n, dtype=object)
    if n == 0:
        return receivers

    same_list = pool_same.tolist()
    other_list = pool_other.tolist()
    order = np.argsort(epochs, kind="mergesort") if epochs is not None else np.arange(n)
    rolls = rng.random(n)

    seen_same_list: dict[str, list[str]] = defaultdict(list)
    seen_same_set: dict[str, set[str]] = defaultdict(set)
    seen_cross_list: dict[str, list[str]] = defaultdict(list)
    seen_cross_set: dict[str, set[str]] = defaultdict(set)

    for pos, idx in enumerate(order):
        snd = str(sender_ids[idx])
        want_cross = bool(cross_mask[idx])

        has_other = any(a != snd for a in other_list) if want_cross else False
        has_same = len(same_list) > 1 or (len(same_list) == 1 and same_list[0] != snd)

        if (want_cross and has_other) or not has_same:
            pool, fb_pool = other_list, same_list
            s_list, s_set = seen_cross_list[snd], seen_cross_set[snd]
        else:
            pool, fb_pool = same_list, other_list
            s_list, s_set = seen_same_list[snd], seen_same_set[snd]

        if not s_list or rolls[pos] < new_beneficiary_rate:
            cand = _pick_unseen_from_pool(rng, pool, snd, s_set, fb_pool)
            if cand not in s_set:
                s_set.add(cand)
                s_list.append(cand)
        else:
            cand = s_list[int(rng.integers(0, len(s_list)))]

        receivers[idx] = cand

    return receivers


def _rows_from_arrays(
    ts_series: pd.DatetimeIndex,
    senders: np.ndarray,
    receivers: np.ndarray,
    bank: str,
    amounts: np.ndarray,
    types: np.ndarray,
    categories: np.ndarray,
    currency: str,
) -> list[dict]:
    """
    Pack vectorised field arrays into genuine transaction dicts (label=0).

    Use:
        Avoids duplicating dict-construction logic across base, burst, and lookalike rows.
    How it works:
        Iterates over parallel numpy arrays once per bank batch.
    Concepts:
        Clean schema assembly with Contract B (bank == sender's bank).
    Places used:
        data/generators/genuine.py (generate_genuine_transactions).
    Output:
        Before: parallel arrays. After: list[dict] matching canonical schema.
    """
    dt_list = ts_series.to_pydatetime()
    return [
        {
            "timestamp": dt_list[i],
            "sender_account_id": str(senders[i]),
            "receiver_account_id": str(receivers[i]),
            "bank_id": bank,
            "amount": float(amounts[i]),
            "currency": currency,
            "transaction_type": str(types[i]),
            "merchant_category": str(categories[i]),
            "label": 0,
            "fraud_type": None,
            "pattern_tags": None,
            "campaign_id": None,
        }
        for i in range(len(dt_list))
    ]


def generate_genuine_transactions(
    accounts_df: pd.DataFrame,
    rng: np.random.Generator,
    account_latents: Optional[dict] = None,
    cfg: Optional[dict] = None,
) -> list[dict]:
    """
    Generate all genuine (label=0) transactions and legitimate hard negatives.

    Use:
        Called by __main__.py after generate_accounts() to produce the genuine pool.
    How it works:
        1. Reads bank/vocab/hard-negative parameters dynamically from cfg when provided.
        2. Generates vectorised base + burst arrays per bank, sorts counterparty selection
           chronologically across base+burst so `new_beneficiary_rate` shapes repeat
           beneficiary books consistently with causal feature extraction.
        3. Appends legitimate fan-out (disbursement) and fan-in (popular merchant)
           hard negatives so structural patterns are not trivially separable.
    Concepts:
        Contract B/C/D/E compliance, hierarchical baselines, realistic counterparty books.
    Places used:
        data/generators/__main__.py, tests/unit/test_dataset_generation.py.
    Output:
        Before: accounts_df and seeded RNG.
        After: list[dict] of genuine rows strictly inside time window.
    """
    banks_cfg = cfg["banks"] if cfg else BANKS
    bank_names = list(banks_cfg.keys())
    currency = cfg["currency"] if cfg else CURRENCY
    types_arr = np.array(cfg["transaction_types"], dtype=object) if cfg else _TYPES_ARR
    cats_arr = np.array(cfg["merchant_categories"], dtype=object) if cfg else _CATS_ARR

    if cfg:
        tw = cfg["time_window"]
        p_bounds = [
            (datetime.strptime(p["start"], "%Y-%m-%d %H:%M:%S"),
             datetime.strptime(p["end"], "%Y-%m-%d %H:%M:%S"))
            for p in tw["periods"]
        ]
        p_weights = [float(p["volume_weight"]) for p in tw["periods"]]
        p_scales = [float(p["amount_scale"]) for p in tw["periods"]]
        upi_drift = float(tw["upi_drift_per_period"])
        hn = cfg["genuine_hard_negatives"]
        cross_rate = float(hn["cross_bank_rate"])
        unusual_rate = float(hn["unusual_hour_rate"])
        burst_prob = float(hn["burst_prob"])
        large_prob = float(hn["large_tx_prob"])
        new_ben_rate = float(hn.get("new_beneficiary_rate", GENUINE_NEW_BENEFICIARY_RATE))
        n_legit_fo = int(hn["legit_fanout_events"])
        n_legit_fi = int(hn["legit_fanin_events"])
    else:
        p_bounds = PERIOD_BOUNDS
        p_weights = PERIOD_VOLUME_WEIGHTS
        p_scales = PERIOD_AMOUNT_SCALE
        upi_drift = PERIOD_UPI_DRIFT
        cross_rate = CROSS_BANK_GENUINE_RATE
        unusual_rate = GENUINE_UNUSUAL_HOUR_RATE
        burst_prob = GENUINE_BURST_PROB
        large_prob = GENUINE_LARGE_TX_PROB
        new_ben_rate = GENUINE_NEW_BENEFICIARY_RATE
        n_legit_fo = LEGIT_FANOUT_EVENTS
        n_legit_fi = LEGIT_FANIN_EVENTS

    p_starts, p_spans, p_ends = _period_epochs(p_bounds)
    acct_bank_map = accounts_df.set_index("account_id")["bank_id"].to_dict()
    all_rows: list[dict] = []

    for bank in bank_names:
        b_cfg = banks_cfg[bank]
        bank_accts = get_bank_accounts(accounts_df, bank)
        other_accts = get_other_bank_accounts(accounts_df, bank)
        n_accts = len(bank_accts)
        if n_accts == 0:
            continue

        sigma = float(b_cfg["amount_sigma"])
        b_tw = b_cfg["type_weights"]
        peak_mu = float(b_cfg["peak_hour_mu"])
        peak_sig = float(b_cfg["peak_hour_sigma"])
        bank_arr = np.array(bank_accts, dtype=object)
        other_arr = np.array(other_accts, dtype=object)

        if account_latents:
            acct_mus = np.array([account_latents[a]["amount_mu"] for a in bank_accts], dtype=float)
            acct_lams = np.array([account_latents[a]["tx_lambda"] for a in bank_accts], dtype=float)
        else:
            acct_mus = np.full(n_accts, float(b_cfg["amount_mu"]), dtype=float)
            acct_lams = np.full(n_accts, float(b_cfg["tx_lambda"]), dtype=float)

        tx_counts = np.maximum(1, rng.poisson(acct_lams))
        is_unusual = rng.random(n_accts) < unusual_rate
        is_burst = rng.random(n_accts) < burst_prob
        n_total = int(tx_counts.sum())

        sender_arr = np.repeat(bank_arr, tx_counts)
        mu_flat = np.repeat(acct_mus, tx_counts)
        unusual_flat = np.repeat(is_unusual, tx_counts)

        period_arr = _period_for_batch(rng, n_total, p_weights)
        hour_arr = _hours_for_batch(rng, peak_mu, peak_sig, n_total, unusual_flat)
        epoch_arr = _epochs_for_batch(rng, period_arr, hour_arr, p_starts, p_spans, p_ends)
        extra_large = rng.random(n_total) < large_prob
        amount_arr = _amounts_for_batch(rng, mu_flat, sigma, period_arr, p_scales, extra_large)
        type_arr = _types_for_batch(rng, b_tw, period_arr, upi_drift, types_arr=types_arr)
        cat_arr = _sample_merchant_categories(rng, type_arr, cats_arr=cats_arr)
        cross_mask = rng.random(n_total) < cross_rate

        # Legitimate burst hard negatives combined into chronological counterparty pass
        b_ep_parts, b_snd_parts, b_amt_parts, b_type_parts, b_cat_parts, b_cross_parts = (
            [], [], [], [], [], []
        )
        for idx in np.where(is_burst)[0]:
            acct_id = bank_accts[idx]
            bp = int(_period_for_batch(rng, 1, p_weights)[0])
            b_hour = int(np.clip(round(rng.normal(peak_mu, peak_sig)), 0, 23))
            b_count = int(rng.integers(3, 7))
            b_period = np.full(b_count, bp, dtype=np.int32)
            b_base_ep = _epochs_for_batch(
                rng, np.array([bp]), np.array([b_hour]), p_starts, p_spans, p_ends
            )[0]
            b_epochs = np.minimum(b_base_ep + np.sort(rng.integers(0, 1200, size=b_count)), p_ends[bp])
            b_mus = np.full(b_count, acct_mus[idx], dtype=float)
            b_amounts = _amounts_for_batch(
                rng, b_mus, sigma, b_period, p_scales, np.zeros(b_count, dtype=bool)
            )
            b_types = _types_for_batch(rng, b_tw, b_period, upi_drift, types_arr=types_arr)
            b_cats = _sample_merchant_categories(rng, b_types, cats_arr=cats_arr)

            b_ep_parts.append(b_epochs)
            b_snd_parts.append(np.full(b_count, acct_id, dtype=object))
            b_amt_parts.append(b_amounts)
            b_type_parts.append(b_types)
            b_cat_parts.append(b_cats)
            b_cross_parts.append(rng.random(b_count) < cross_rate)

        if b_ep_parts:
            all_epochs = np.concatenate([epoch_arr, *b_ep_parts])
            all_senders = np.concatenate([sender_arr, *b_snd_parts])
            all_amounts = np.concatenate([amount_arr, *b_amt_parts])
            all_types = np.concatenate([type_arr, *b_type_parts])
            all_cats = np.concatenate([cat_arr, *b_cat_parts])
            all_cross = np.concatenate([cross_mask, *b_cross_parts])
        else:
            all_epochs, all_senders, all_amounts, all_types, all_cats, all_cross = (
                epoch_arr, sender_arr, amount_arr, type_arr, cat_arr, cross_mask
            )

        all_receivers = _pick_receivers_batch(
            rng,
            len(all_senders),
            all_senders,
            bank_arr,
            other_arr,
            all_cross,
            new_beneficiary_rate=new_ben_rate,
            epochs=all_epochs,
        )
        ts_series = pd.to_datetime(all_epochs, unit="s", utc=False)
        all_rows.extend(_rows_from_arrays(
            ts_series, all_senders, all_receivers, bank, all_amounts, all_types, all_cats, currency,
        ))

    # Legitimate fan-out lookalikes (e.g. corporate/merchant vendor payouts, label=0)
    corp_pool = accounts_df[
        accounts_df["customer_segment"].isin(["affluent_corporate", "micro_merchant"])
    ]["account_id"].tolist()
    all_accts = accounts_df["account_id"].tolist()
    for _ in range(n_legit_fo):
        sender = str(rng.choice(corp_pool if corp_pool else all_accts))
        s_bank = acct_bank_map[sender]
        b_cfg = banks_cfg[s_bank]
        bp = int(_period_for_batch(rng, 1, p_weights)[0])
        hr = int(np.clip(round(rng.normal(b_cfg["peak_hour_mu"], b_cfg["peak_hour_sigma"])), 0, 23))
        base_ep = _epochs_for_batch(rng, np.array([bp]), np.array([hr]), p_starts, p_spans, p_ends)[0]
        cands = [a for a in all_accts if a != sender]
        k = min(len(cands), int(rng.integers(3, 5)))
        if k == 0:
            continue
        recvs = rng.choice(cands, size=k, replace=False)
        epochs = np.minimum(base_ep + np.sort(rng.integers(0, 360, size=k)), p_ends[bp])
        mu_val = account_latents[sender]["amount_mu"] if account_latents else float(b_cfg["amount_mu"])
        amts = _amounts_for_batch(
            rng, np.full(k, mu_val), float(b_cfg["amount_sigma"]),
            np.full(k, bp, dtype=np.int32), p_scales, np.zeros(k, dtype=bool),
        )
        t_arr = _types_for_batch(
            rng, b_cfg["type_weights"], np.full(k, bp, dtype=np.int32), upi_drift, types_arr=types_arr
        )
        c_arr = _sample_merchant_categories(rng, t_arr, cats_arr=cats_arr)
        all_rows.extend(_rows_from_arrays(
            pd.to_datetime(epochs, unit="s", utc=False),
            np.full(k, sender, dtype=object), recvs, s_bank, amts, t_arr, c_arr, currency,
        ))

    # Legitimate fan-in lookalikes (popular micro_merchants receiving payments, label=0)
    merch_pool = accounts_df[accounts_df["customer_segment"] == "micro_merchant"]["account_id"].tolist()
    for _ in range(n_legit_fi):
        receiver = str(rng.choice(merch_pool if merch_pool else all_accts))
        bp = int(_period_for_batch(rng, 1, p_weights)[0])
        hr = int(np.clip(round(rng.normal(14.0, 3.0)), 8, 22))
        base_ep = _epochs_for_batch(rng, np.array([bp]), np.array([hr]), p_starts, p_spans, p_ends)[0]
        cands = [a for a in all_accts if a != receiver]
        k = min(len(cands), int(rng.integers(4, 8)))
        if k == 0:
            continue
        senders = rng.choice(cands, size=k, replace=False)
        epochs = np.minimum(base_ep + np.sort(rng.integers(0, 600, size=k)), p_ends[bp])
        ts_list = pd.to_datetime(epochs, unit="s", utc=False).to_pydatetime()
        for idx in range(k):
            s_id = str(senders[idx])
            s_bank = acct_bank_map[s_id]
            b_cfg = banks_cfg[s_bank]
            mu_val = account_latents[s_id]["amount_mu"] if account_latents else float(b_cfg["amount_mu"])
            amt = max(1.0, round(float(np.exp(rng.normal(mu_val, float(b_cfg["amount_sigma"]))) * p_scales[bp]), 2))
            tx_type = str(_types_for_batch(
                rng, b_cfg["type_weights"], np.array([bp], dtype=np.int32), upi_drift, types_arr=types_arr
            )[0])
            cat = str(_sample_merchant_categories(rng, np.array([tx_type], dtype=object), cats_arr=cats_arr)[0])
            all_rows.append({
                "timestamp": ts_list[idx],
                "sender_account_id": s_id,
                "receiver_account_id": receiver,
                "bank_id": s_bank,
                "amount": amt,
                "currency": currency,
                "transaction_type": tx_type,
                "merchant_category": cat,
                "label": 0,
                "fraud_type": None,
                "pattern_tags": None,
                "campaign_id": None,
            })

    return all_rows
