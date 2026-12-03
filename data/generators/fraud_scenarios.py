"""
fraud_scenarios.py — FedShield 6-pattern Contract E fraud scenario generator.

What this file does:
    Implements all six FedShield working behavioural patterns using the mandatory
    scenario-then-label pipeline (Contract E):
      1. abnormal_spending         (spending deviation vs customer baseline)
      2. rapid_burst               (short-window 3-7 tx frequency burst in 180-600s)
      3. possible_account_takeover (composite shift: timing + new beneficiary + spend/probe)
      4. fan_out                   (one sender -> >=3 receivers across banks <=300s, >=10k INR)
      5. fan_in                    (>=4 distinct senders across banks -> one receiver <=600s)
      6. possible_mule_network     (5-node / 3-fraud-hop cross-bank pass-through chain)

    Tracks campaign_id and overlapping pattern_tags for evaluation-only metadata
    and enforces bank, transaction_type, and pattern coverage.

Overall design:
    Single FraudGenerator class with generate_all(total_genuine_count) entry point.
    All randomness uses the shared seeded numpy Generator. All timestamps stay
    strictly inside configured period bounds.

Elements:
    FraudGenerator(accounts_df, rng, account_latents=None, cfg=None)
    FraudGenerator.generate_all(total_genuine_count) -> (fraud_rows, victim_rows)

Final output:
    Tuple (fraud_rows: list[dict] with label=1, victim_rows: list[dict] with label=0).
"""

from collections import defaultdict
from datetime import datetime, timedelta
from typing import Optional
import numpy as np
import pandas as pd

from data.generators.config import (
    BANKS, TRANSACTION_TYPES, MERCHANT_CATEGORIES, MERCHANT_WEIGHTS_BY_TYPE,
    CURRENCY, PERIOD_BOUNDS, PERIOD_VOLUME_WEIGHTS, PERIOD_AMOUNT_SCALE,
    FRAUD_PREVALENCE_TARGET,
    FANOUT_WINDOW_SECONDS, FANOUT_MIN_AMOUNT, FANOUT_EVENTS,
    FANIN_WINDOW_SECONDS, FANIN_MIN_SENDERS, FANIN_EVENTS,
    MULE_CHAIN_MIN_RETENTION, MULE_CHAIN_HOP_WINDOW_SEC, MULE_EVENTS,
)
from data.generators.partition import get_bank_accounts


class FraudGenerator:
    """
    Generates all six FedShield fraud patterns under Contract B, C, D, E, and J.

    Use:
        Instantiated once per dataset run by data/generators/__main__.py.
    What this class contains:
        Sampling helpers respecting per-account latent baselines, optional population
        tagging and cross-split independent fraud actor/pair tracking, six pattern
        generators (3 stochastic, 3 structural/network), campaign ID tracking,
        multi-label pattern_tags tagging, and coverage enforcement.
    Technologies used and why:
        numpy.random.Generator for single-stream deterministic RNG; pandas for
        account lookup tables; datetime for safe bounded event spacing.
    Key design and overall design:
        Labels and campaign IDs derive exclusively from generative events (Contract E).
        Structural events reserve safe margins before period end so hop gaps never clip.
        When independent_fraud_senders=False and population_tag="", preserves 100%
        legacy RNG draws and identifiers.
    """

    def __init__(
        self,
        accounts_df: pd.DataFrame,
        rng: np.random.Generator,
        account_latents: Optional[dict] = None,
        cfg: Optional[dict] = None,
    ) -> None:
        """
        Initialise FraudGenerator with accounts, shared RNG, optional latents, and config.

        Use:
            Prepares per-bank account caches, optional population tags, independence
            trackers, and configuration parameters.
        How it works:
            Extracts bank dicts, vocabularies, period bounds, population_tag,
            independent_fraud_senders flag, and pattern counts from cfg.
        Concepts:
            Single-RNG state continuity, Contract B bank ownership, and cross-split
            fraud actor independence.
        Places used:
            data/generators/__main__.py, tests/unit/test_dataset_generation.py.
        Output:
            Before: uninitialised. After: ready FraudGenerator instance.
        """
        self._accounts = accounts_df
        self._rng = rng
        self._latents = account_latents or {}
        self._cfg = cfg
        self._banks = cfg["banks"] if cfg else BANKS
        self._bank_names = list(self._banks.keys())
        self._tx_types = list(cfg["transaction_types"]) if cfg else TRANSACTION_TYPES
        self._cats = list(cfg["merchant_categories"]) if cfg else MERCHANT_CATEGORIES
        self._currency = str(cfg["currency"]) if cfg else CURRENCY
        self._pop_tag = str(cfg.get("population_tag", "")).strip() if cfg else ""
        self._independent_senders = bool(cfg.get("independent_fraud_senders", False)) if cfg else False
        self._used_fraud_senders: set[str] = set()
        self._used_fraud_pairs: set[tuple[str, str]] = set()
        self._used_receivers_by_sender: dict[str, set[str]] = defaultdict(set)
        self._used_fanin_receivers: set[str] = set()
        self._acct_bank = accounts_df.set_index("account_id")["bank_id"].to_dict()
        self._bank_accounts: dict[str, list[str]] = {
            b: get_bank_accounts(accounts_df, b) for b in self._bank_names
        }
        self._all_accounts = accounts_df["account_id"].tolist()

        if cfg:
            tw = cfg["time_window"]
            self._p_bounds = [
                (datetime.strptime(p["start"], "%Y-%m-%d %H:%M:%S"),
                 datetime.strptime(p["end"], "%Y-%m-%d %H:%M:%S"))
                for p in tw["periods"]
            ]
            self._p_weights = [float(p["volume_weight"]) for p in tw["periods"]]
            self._p_scales = [float(p["amount_scale"]) for p in tw["periods"]]
            self._prev_target = float(cfg["fraud_prevalence"]["target"])
            sp = cfg["structural_patterns"]
            self._fo_win = int(sp["fanout_window_seconds"])
            self._fo_min_amt = float(sp["fanout_min_amount"])
            self._fo_events = int(sp["fanout_events"])
            self._fi_win = int(sp["fanin_window_seconds"])
            self._fi_min_send = int(sp["fanin_min_senders"])
            self._fi_events = int(sp["fanin_events"])
            self._mule_ret = float(sp["mule_min_retention"])
            self._mule_win = int(sp["mule_hop_window_seconds"])
            self._mule_events = int(sp["mule_events"])
        else:
            self._p_bounds = PERIOD_BOUNDS
            self._p_weights = PERIOD_VOLUME_WEIGHTS
            self._p_scales = PERIOD_AMOUNT_SCALE
            self._prev_target = FRAUD_PREVALENCE_TARGET
            self._fo_win = FANOUT_WINDOW_SECONDS
            self._fo_min_amt = FANOUT_MIN_AMOUNT
            self._fo_events = FANOUT_EVENTS
            self._fi_win = FANIN_WINDOW_SECONDS
            self._fi_min_send = FANIN_MIN_SENDERS
            self._fi_events = FANIN_EVENTS
            self._mule_ret = MULE_CHAIN_MIN_RETENTION
            self._mule_win = MULE_CHAIN_HOP_WINDOW_SEC
            self._mule_events = MULE_EVENTS

    def _sample_period(self) -> int:
        """
        Sample a period index weighted by configured volume weights.

        Use:
            Selects one bi-monthly temporal period for stochastic scenario events.
        How it works:
            Normalizes self._p_weights and draws a single index with self._rng.choice.
        Concepts:
            Multinomial period sampling under covariate drift.
        Places used:
            FraudGenerator (_scenario_*, _ensure_coverage).
        Output:
            Before: period weights list. After: int period index in [0, len(periods)-1].
        """
        w = np.array(self._p_weights, dtype=float)
        return int(self._rng.choice(len(w), p=w / w.sum()))

    def _make_ts(self, period_idx: int, hour: int, offset_sec: int = 0, margin_sec: int = 0) -> datetime:
        """
        Produce a bounded tz-naive datetime within period_idx.

        Use:
            Ensures every generated timestamp stays strictly within [start, end], and
            under independent_fraud_senders guards the May->Jun split boundary too.
        How it works:
            Draws day inside period with optional end margin, sets hour/min/sec, adds offset,
            clamps, and shifts back from 2026-06-01 00:00:00 if within campaign margin.
        Concepts:
            Safe bounded calendar synthesis with split-boundary campaign integrity.
        Places used:
            All scenario methods in FraudGenerator.
        Output:
            Before: indices/offsets. After: datetime within period bounds.
        """
        start, end = self._p_bounds[period_idx]
        max_span = max(3600, int((end - start).total_seconds()) - margin_sec - 86400)
        base = start + timedelta(seconds=int(self._rng.integers(0, max_span)))
        ts = base.replace(hour=hour, minute=int(self._rng.integers(0, 60)), second=int(self._rng.integers(0, 60)))
        ts += timedelta(seconds=offset_sec)
        if self._independent_senders:
            split_cut = datetime(2026, 6, 1, 0, 0, 0)
            buf_sec = max(margin_sec, 900)
            if start < split_cut < end and split_cut - timedelta(seconds=buf_sec) <= ts < split_cut:
                ts = max(start, split_cut - timedelta(seconds=buf_sec + 60))
        if ts < start:
            ts = start
        if ts > end:
            ts = end
        return ts

    def _make_hour(self, bank: str, unusual_prob: float = 0.0) -> int:
        """
        Sample hour-of-day in [0, 23], shifting to off-peak hours with probability unusual_prob.

        Use:
            Produces realistic transaction hours per bank plus occasional late-night ATO shifts.
        How it works:
            With probability unusual_prob chooses from [0..4, 22, 23]; else draws clipped Normal.
        Concepts:
            Per-bank diurnal profile with controlled off-peak anomaly shift.
        Places used:
            All scenario and coverage methods in FraudGenerator.
        Output:
            Before: bank name and shift prob. After: int hour in [0, 23].
        """
        mu = float(self._banks[bank]["peak_hour_mu"])
        sig = float(self._banks[bank]["peak_hour_sigma"])
        if unusual_prob > 0.0 and self._rng.random() < unusual_prob:
            return int(self._rng.choice([0, 1, 2, 3, 4, 22, 23]))
        return int(np.clip(round(self._rng.normal(mu, sig)), 0, 23))

    def _acct_mu(self, account_id: str, bank: str) -> float:
        """
        Return account's latent amount_mu or bank fallback.

        Use:
            Grounds spending anomalies in each account's individualized normal baseline.
        How it works:
            Looks up account_id in self._latents, falling back to bank amount_mu.
        Concepts:
            Hierarchical latent profile lookup.
        Places used:
            FraudGenerator (_make_amount, _inject_fan_outs, _inject_mule_chains).
        Output:
            Before: account_id and bank. After: float lognormal location parameter mu.
        """
        if account_id in self._latents:
            return float(self._latents[account_id]["amount_mu"])
        return float(self._banks[bank]["amount_mu"])

    def _make_amount(self, bank: str, account_id: Optional[str] = None, shift: float = 0.0, period_idx: int = 1) -> float:
        """
        Sample an INR amount using account's baseline mu plus optional ln-scale shift.

        Use:
            Models spending relative to individual customer baseline while preserving global overlap.
        How it works:
            Evaluates exp(N(mu + shift, sigma)) * period_scale clamped to >= 1.0.
        Concepts:
            Account-personalized lognormal synthesis.
        Places used:
            All scenario methods in FraudGenerator.
        Output:
            Before: account/bank/shift. After: float amount >= 1.0.
        """
        mu = self._acct_mu(account_id, bank) if account_id else float(self._banks[bank]["amount_mu"])
        sig = float(self._banks[bank]["amount_sigma"])
        raw = float(np.exp(self._rng.normal(mu + shift, sig)) * self._p_scales[period_idx])
        return max(1.0, round(raw, 2))

    def _category_for_type(self, tx_type: str) -> str:
        """
        Sample merchant_category causally from transaction_type with length-safe fallback.

        Use:
            Centralizes merchant category sampling for both scenario and coverage rows.
        How it works:
            Looks up MERCHANT_WEIGHTS_BY_TYPE[tx_type]; falls back to uniform weights
            matching len(self._cats) if custom categories differ in length.
        Concepts:
            Causal rail-to-category dependence independent of fraud labels.
        Places used:
            FraudGenerator (_make_type_and_cat, _ensure_coverage).
        Output:
            Before: transaction_type string. After: merchant_category string.
        """
        fallback = [1.0 / len(self._cats)] * len(self._cats)
        raw_w = MERCHANT_WEIGHTS_BY_TYPE.get(tx_type, fallback)
        mw = np.array(raw_w if len(raw_w) == len(self._cats) else fallback, dtype=float)
        return str(self._rng.choice(self._cats, p=mw / mw.sum()))

    def _make_type_and_cat(self, bank: str) -> tuple[str, str]:
        """
        Sample transaction_type from bank rail mix and merchant_category causally from rail.

        Use:
            Generates bank-heterogeneous payment rails and causal merchant categories.
        How it works:
            Draws tx_type from bank type_weights (falling back to uniform if needed)
            and delegates merchant_category to _category_for_type.
        Concepts:
            Non-IID Axis 1 rail mix + causal category independence.
        Places used:
            All scenario and coverage methods in FraudGenerator.
        Output:
            Before: bank name. After: tuple (transaction_type, merchant_category).
        """
        raw_tw = self._banks[bank]["type_weights"]
        tw = np.array(
            raw_tw if len(raw_tw) == len(self._tx_types) else [1.0 / len(self._tx_types)] * len(self._tx_types),
            dtype=float,
        )
        tx_type = str(self._rng.choice(self._tx_types, p=tw / tw.sum()))
        return tx_type, self._category_for_type(tx_type)

    def _fmt_campaign_id(self, base_id: str) -> str:
        """
        Format a campaign_id with optional population_tag suffix.

        Use:
            Guarantees campaign IDs across independent population runs never collide.
        How it works:
            Appends f"_{self._pop_tag}" when self._pop_tag is non-empty, else returns base_id.
        Concepts:
            Population-scoped campaign provenance.
        Places used:
            All scenario and coverage methods in FraudGenerator.
        Output:
            Before: base campaign string. After: scoped campaign_id string.
        """
        return f"{base_id}_{self._pop_tag}" if self._pop_tag else base_id

    def _pick_account(self, bank: str) -> str:
        """
        Pick one random account belonging to bank.

        Use:
            Selects a valid sender or target account owned by the specified bank.
        How it works:
            Draws uniformly from self._bank_accounts[bank].
        Concepts:
            Contract B bank-account ownership lookup.
        Places used:
            All scenario and coverage methods in FraudGenerator.
        Output:
            Before: bank name. After: account_id string.
        """
        return str(self._rng.choice(self._bank_accounts[bank]))

    def _pick_fraud_sender(self, bank: str, exclude: Optional[set[str]] = None) -> str:
        """
        Pick a sender account in bank, preferring unused fraud senders when configured.

        Use:
            Prevents fraud actor reuse across campaigns/splits when independent_fraud_senders
            is enabled while preserving 100% legacy RNG behavior when disabled.
        How it works:
            Delegates directly to _pick_account(bank) when independent_fraud_senders is False
            and exclude is None; otherwise prioritizes accounts absent from _used_fraud_senders
            and exclude before falling back cleanly on small pools.
        Concepts:
            Cross-split fraud actor independence with backward-compatible RNG fallback.
        Places used:
            _scenario_abnormal_spending, _scenario_rapid_burst, _scenario_account_takeover,
            _inject_fan_outs, _ensure_coverage.
        Output:
            Before: bank name and optional exclusions. After: selected sender account_id.
        """
        if not self._independent_senders and not exclude:
            return self._pick_account(bank)
        ex = exclude or set()
        pool = self._bank_accounts[bank]
        cands = [
            a for a in pool
            if a not in ex and (not self._independent_senders or a not in self._used_fraud_senders)
        ]
        if not cands:
            cands = [a for a in pool if a not in ex]
        if not cands:
            cands = [a for a in self._all_accounts if a not in ex]
        if not cands:
            raise ValueError(f"Insufficient accounts available in bank '{bank}'.")
        sender = str(self._rng.choice(cands))
        if self._independent_senders:
            self._used_fraud_senders.add(sender)
        return sender

    def _pick_receiver(
        self,
        sender_id: str,
        target_bank: Optional[str] = None,
        exclude: Optional[set[str]] = None,
    ) -> str:
        """
        Pick a receiver account != sender_id, optionally restricted to target_bank and excluding seen accounts.

        Use:
            Selects beneficiary accounts while enforcing no self-transfers, supporting
            fresh unseen drop-account selection for ATO scenarios, and avoiding prior
            fraud pairs when independent_fraud_senders is enabled.
        How it works:
            Filters target_bank (or all accounts) excluding sender_id, optional exclude set,
            and previously used fraud receivers for sender_id when tracking independence;
            falls back gracefully if constrained pool is exhausted.
        Concepts:
            Contract C cross-bank selection, ATO fresh-beneficiary signal, and pair uniqueness.
        Places used:
            All stochastic and fan_out/coverage scenario methods in FraudGenerator.
        Output:
            Before: sender_id and optional constraints. After: valid receiver account_id.
        """
        ex = set(exclude) if exclude else set()
        used_for_sender = self._used_receivers_by_sender[sender_id] if self._independent_senders else set()
        combined_ex = ex | used_for_sender
        pool = self._bank_accounts[target_bank] if target_bank else self._all_accounts
        cands = [a for a in pool if a != sender_id and a not in combined_ex]
        if not cands and ex:
            cands = [a for a in pool if a != sender_id and a not in used_for_sender]
        if not cands:
            cands = [a for a in self._all_accounts if a != sender_id and a not in combined_ex]
        if not cands and used_for_sender:
            cands = [a for a in pool if a != sender_id]
        if not cands:
            cands = [a for a in self._all_accounts if a != sender_id]
        return str(self._rng.choice(cands))

    def _weighted_bank_choices(self, n: int, scenario_idx: int) -> list[str]:
        """
        Draw n bank names weighted by fraud_scenario_weights[scenario_idx].

        Use:
            Implements Non-IID Axis 4 (distinct dominant fraud types across banks).
        How it works:
            Extracts scenario_idx weight from each bank config, normalizes, and samples n banks.
        Concepts:
            Non-IID label-skewed federated client sampling.
        Places used:
            _scenario_abnormal_spending, _scenario_rapid_burst, _scenario_account_takeover, _inject_fan_outs.
        Output:
            Before: event count and scenario index. After: list[str] of n bank names.
        """
        w = np.array([self._banks[b]["fraud_scenario_weights"][scenario_idx] for b in self._bank_names], dtype=float)
        return [str(x) for x in self._rng.choice(self._bank_names, size=n, p=w / w.sum())]

    def _row(
        self,
        ts: datetime,
        sender: str,
        receiver: str,
        bank: str,
        amount: float,
        tx_type: str,
        cat: str,
        fraud_type: str,
        pattern_tags: str,
        campaign_id: str,
    ) -> dict:
        """
        Build one canonical fraud transaction dict with evaluation metadata.

        Use:
            Standardizes output dict structure across all 6 scenario generators and
            records actor/pair usage when independent_fraud_senders is enabled.
        How it works:
            Updates _used_fraud_senders, _used_fraud_pairs, and _used_receivers_by_sender
            when tracking independence, then assembles scoring + Contract E metadata fields.
        Concepts:
            Canonical transaction schema + evaluation-only metadata + pair tracking.
        Places used:
            All scenario and coverage methods in FraudGenerator.
        Output:
            Before: field scalars. After: canonical transaction dict with label=1.
        """
        if self._independent_senders:
            self._used_fraud_senders.add(sender)
            self._used_fraud_pairs.add((sender, receiver))
            self._used_receivers_by_sender[sender].add(receiver)
        return {
            "timestamp": ts,
            "sender_account_id": sender,
            "receiver_account_id": receiver,
            "bank_id": bank,
            "amount": amount,
            "currency": self._currency,
            "transaction_type": tx_type,
            "merchant_category": cat,
            "label": 1,
            "fraud_type": fraud_type,
            "pattern_tags": pattern_tags,
            "campaign_id": campaign_id,
        }

    # ── Stochastic pattern scenarios ────────────────────────────────────────

    def _scenario_abnormal_spending(self, n_events: int) -> list[dict]:
        """
        Generate Pattern 1: abnormal_spending events relative to customer's own baseline.

        Use:
            Models anomalous spend spikes on compromised or misused accounts.
        How it works:
            Shifts sender's latent amount_mu by +0.50..+0.90 (75%) or +0.20 (25%),
            emitting 1-2 abnormal_spending transactions per campaign.
        Concepts:
            Contract E event labelling with hard-negative overlap and crisp taxonomy tags.
        Places used:
            FraudGenerator.generate_all().
        Output:
            Before: n_events. After: list[dict] with fraud_type='abnormal_spending'.
        """
        rows = []
        for idx, bank in enumerate(self._weighted_bank_choices(n_events, 0)):
            sender = self._pick_fraud_sender(bank)
            period = self._sample_period()
            hour = self._make_hour(bank)
            shift = float(self._rng.uniform(0.50, 0.90)) if self._rng.random() > 0.25 else 0.20
            n_txs = int(self._rng.integers(1, 3))
            cmp_id = self._fmt_campaign_id(f"CMP_ABN_{idx + 1:04d}")
            base_ts = self._make_ts(period, hour, margin_sec=600)
            for k in range(n_txs):
                ts = min(self._p_bounds[period][1], base_ts + timedelta(seconds=k * int(self._rng.integers(20, 90))))
                tx_type, cat = self._make_type_and_cat(bank)
                amt = self._make_amount(bank, sender, shift=shift, period_idx=period)
                recv = self._pick_receiver(sender)
                rows.append(self._row(
                    ts, sender, recv, bank, amt, tx_type, cat,
                    "abnormal_spending", "abnormal_spending", cmp_id,
                ))
        return rows

    def _scenario_rapid_burst(self, n_events: int) -> list[dict]:
        """
        Generate Pattern 2: rapid_burst velocity events (3-7 txs in 180-600s).

        Use:
            Models automated/rapid burst payment extraction.
        How it works:
            Places 3-7 clustered transfers from one sender strictly within 180-600s.
        Concepts:
            Contract E burst scenario with genuine burst hard negatives in genuine.py.
        Places used:
            FraudGenerator.generate_all().
        Output:
            Before: n_events. After: list[dict] with fraud_type='rapid_burst'.
        """
        rows = []
        for idx, bank in enumerate(self._weighted_bank_choices(n_events, 1)):
            sender = self._pick_fraud_sender(bank)
            period = self._sample_period()
            hour = self._make_hour(bank)
            base_ts = self._make_ts(period, hour, margin_sec=900)
            n_txs = int(self._rng.integers(3, 8))
            win = int(self._rng.integers(180, 600))
            cmp_id = self._fmt_campaign_id(f"CMP_BST_{idx + 1:04d}")
            for i in range(n_txs):
                ts = min(self._p_bounds[period][1], base_ts + timedelta(seconds=int(i * win / max(n_txs - 1, 1))))
                tx_type, cat = self._make_type_and_cat(bank)
                amt = self._make_amount(bank, sender, shift=0.0, period_idx=period)
                cross = self._rng.random() < 0.35
                tb = str(self._rng.choice([b for b in self._bank_names if b != bank])) if cross else None
                recv = self._pick_receiver(sender, target_bank=tb)
                rows.append(self._row(ts, sender, recv, bank, amt, tx_type, cat, "rapid_burst", "rapid_burst", cmp_id))
        return rows

    def _scenario_account_takeover(self, n_events: int) -> list[dict]:
        """
        Generate Pattern 3: possible_account_takeover composite behavioural events.

        Use:
            Combines timing shift + fresh unseen beneficiary + spend/probe behaviour so
            no single column leaks the label (FedShield Proposal §02 & Plan Phase 1.4 #3).
        How it works:
            Samples off-peak shift (22%), cross-bank fresh receiver (55%, excluding prior
            ATO receivers for the same sender), elevated amount (+0.45 on 55% events),
            and optional 2-tx probe+drain without adding spurious 2-tx rapid_burst tags.
        Concepts:
            Multi-signal behavioural composition & valid overlapping pattern_tags.
        Places used:
            FraudGenerator.generate_all().
        Output:
            Before: n_events. After: list[dict] with fraud_type='possible_account_takeover'.
        """
        rows = []
        ato_used_receivers: dict[str, set[str]] = defaultdict(set)
        for idx, bank in enumerate(self._weighted_bank_choices(n_events, 2)):
            sender = self._pick_fraud_sender(bank)
            period = self._sample_period()
            hour = self._make_hour(bank, unusual_prob=0.22)
            base_ts = self._make_ts(period, hour, margin_sec=900)
            elevated = self._rng.random() < 0.55
            probe_and_drain = self._rng.random() < 0.50
            n_txs = 2 if probe_and_drain else 1
            cmp_id = self._fmt_campaign_id(f"CMP_ATO_{idx + 1:04d}")

            tag_list = ["possible_account_takeover"]
            if elevated:
                tag_list.append("abnormal_spending")
            tags = "|".join(tag_list)

            cross = self._rng.random() < 0.55
            tb = str(self._rng.choice([b for b in self._bank_names if b != bank])) if cross else None
            recv = self._pick_receiver(sender, target_bank=tb, exclude=ato_used_receivers[sender])
            ato_used_receivers[sender].add(recv)

            for k in range(n_txs):
                offset = 0 if k == 0 else int(self._rng.integers(90, 420))
                ts = min(self._p_bounds[period][1], base_ts + timedelta(seconds=offset))
                tx_type, cat = self._make_type_and_cat(bank)
                if probe_and_drain and k == 0:
                    shift = -0.75  # small initial verification probe
                else:
                    shift = 0.45 if elevated else 0.0
                amt = self._make_amount(bank, sender, shift=shift, period_idx=period)
                rows.append(self._row(
                    ts, sender, recv, bank, amt, tx_type, cat,
                    "possible_account_takeover", tags, cmp_id,
                ))
        return rows

    # ── Structural / network scenarios ──────────────────────────────────────

    def _inject_fan_outs(self, n_structural: int) -> list[dict]:
        """
        Generate Pattern 4: fan_out (1 sender -> >=3 cross-bank receivers <=300s, >=10k INR).

        Use:
            Emits structurally verifiable cross-bank disbursement campaigns across banks/periods.
        How it works:
            Event 0 creates canonical SBI->4 banks; remaining events distribute across
            banks and periods with unique campaign_ids and >=3 clustered transfers in <=300s.
        Concepts:
            Contract C fan-out graph signature & multi-bank campaign diversity.
        Places used:
            FraudGenerator.generate_all().
        Output:
            Before: n_structural. After: list[dict] with fraud_type='fan_out'.
        """
        rows = []
        bank_choices = self._weighted_bank_choices(n_structural, 3)
        for ev_idx in range(n_structural):
            if ev_idx == 0:
                s_bank = "SBI"
                target_banks = ["HDFC", "ICICI", "Axis", "Kotak"]
            else:
                s_bank = bank_choices[ev_idx]
                others = [b for b in self._bank_names if b != s_bank]
                k_banks = min(len(others), 4 if self._rng.random() < 0.6 else 3)
                target_banks = [str(b) for b in self._rng.choice(others, size=k_banks, replace=False)]

            sender = self._pick_fraud_sender(s_bank)
            period = ev_idx % len(self._p_bounds)
            hour = self._make_hour(s_bank)
            base_ts = self._make_ts(period, hour, margin_sec=self._fo_win + 60)

            total_amt = max(
                self._fo_min_amt,
                float(np.exp(self._rng.normal(self._acct_mu(sender, s_bank) + 0.4, 0.7)) * self._p_scales[period]),
            )
            splits = self._rng.dirichlet(np.ones(len(target_banks)))
            amounts = [max(1.0, round(float(s * total_amt), 2)) for s in splits]
            if sum(amounts) < self._fo_min_amt:
                amounts[0] = round(amounts[0] + (self._fo_min_amt - sum(amounts)) + 0.05, 2)
            cmp_id = self._fmt_campaign_id(f"CMP_FO_{ev_idx + 1:04d}")

            for tb, amt in zip(target_banks, amounts):
                jitter = int(self._rng.integers(0, self._fo_win - 10))
                ts = min(self._p_bounds[period][1], base_ts + timedelta(seconds=jitter))
                recv = self._pick_receiver(sender, target_bank=tb)
                tx_type, cat = self._make_type_and_cat(s_bank)
                rows.append(self._row(
                    ts, sender, recv, s_bank, amt, tx_type, cat,
                    "fan_out", "fan_out|rapid_burst", cmp_id,
                ))
        return rows

    def _inject_fan_ins(self, n_structural: int) -> list[dict]:
        """
        Generate Pattern 5: fan_in (>=4 distinct senders across >=2 banks -> 1 receiver <=600s).

        Use:
            Implements FedShield's fifth behavioural pattern (fund concentration / collection)
            across all 5 banks and 3 time periods.
        How it works:
            Cycles target receiver bank across all banks, draws 4-7 unique senders with
            guaranteed exclusion fallback (plus independent actor/pair preference when
            enabled), and spaces arrivals within 600s.
        Concepts:
            Cross-bank receiver fan-in concentration + campaign isolation.
        Places used:
            FraudGenerator.generate_all().
        Output:
            Before: n_structural. After: list[dict] with fraud_type='fan_in'.
        """
        rows = []
        for ev_idx in range(n_structural):
            recv_bank = self._bank_names[ev_idx % len(self._bank_names)]
            if self._independent_senders:
                r_pool = self._bank_accounts[recv_bank]
                r_cands = [
                    a for a in r_pool
                    if a not in self._used_fanin_receivers and a not in self._used_fraud_senders
                ]
                if not r_cands:
                    r_cands = [a for a in r_pool if a not in self._used_fanin_receivers] or r_pool
                receiver = str(self._rng.choice(r_cands))
                self._used_fanin_receivers.add(receiver)
            else:
                receiver = self._pick_account(recv_bank)
            period = ev_idx % len(self._p_bounds)
            hour = self._make_hour(recv_bank)
            base_ts = self._make_ts(period, hour, margin_sec=self._fi_win + 60)

            n_senders = int(self._rng.integers(self._fi_min_send, 8))
            senders: list[str] = []
            used = {receiver}
            for s_i in range(n_senders):
                s_bank = self._bank_names[(ev_idx + s_i) % len(self._bank_names)]
                if self._independent_senders:
                    s_pool = self._bank_accounts[s_bank]
                    cands = [
                        a for a in s_pool
                        if a not in used and a not in self._used_fraud_senders
                        and (a, receiver) not in self._used_fraud_pairs
                    ]
                    if not cands:
                        cands = [a for a in s_pool if a not in used and (a, receiver) not in self._used_fraud_pairs]
                    if not cands:
                        cands = [a for a in s_pool if a not in used]
                    if not cands:
                        cands = [a for a in self._all_accounts if a not in used and (a, receiver) not in self._used_fraud_pairs]
                    if not cands:
                        cands = [a for a in self._all_accounts if a not in used]
                    if not cands:
                        raise ValueError(f"Insufficient distinct accounts for fan_in campaign {ev_idx + 1}.")
                    cand = str(self._rng.choice(cands))
                    self._used_fraud_senders.add(cand)
                else:
                    cand = self._pick_account(s_bank)
                    if cand in used:
                        cands = [a for a in self._bank_accounts[s_bank] if a not in used]
                        if not cands:
                            cands = [a for a in self._all_accounts if a not in used]
                        if not cands:
                            raise ValueError(f"Insufficient distinct accounts for fan_in campaign {ev_idx + 1}.")
                        cand = str(self._rng.choice(cands))
                used.add(cand)
                senders.append(cand)

            cmp_id = self._fmt_campaign_id(f"CMP_FI_{ev_idx + 1:04d}")
            for sender in senders:
                s_bank = self._acct_bank[sender]
                jitter = int(self._rng.integers(0, self._fi_win - 10))
                ts = min(self._p_bounds[period][1], base_ts + timedelta(seconds=jitter))
                tx_type, cat = self._make_type_and_cat(s_bank)
                amt = self._make_amount(s_bank, sender, shift=0.0, period_idx=period)
                rows.append(self._row(
                    ts, sender, receiver, s_bank, amt, tx_type, cat,
                    "fan_in", "fan_in", cmp_id,
                ))
        return rows

    def _inject_mule_chains(self, n_structural: int) -> tuple[list[dict], list[dict]]:
        """
        Generate Pattern 6: possible_mule_network (5-node / 3-fraud-hop cross-bank chains).

        Use:
            Builds linked multi-hop money-mule pipelines across distinct adjacent banks.
        How it works:
            Emits Victim->MuleA (label=0) and 3 downstream hops (label=1), each
            within 300s of prior hop and retaining 80-90% of incoming amount.
        Concepts:
            Multi-hop cross-bank retention & Contract B (sender bank per edge).
        Places used:
            FraudGenerator.generate_all().
        Output:
            Before: n_structural. After: (fraud_rows [3*n], victim_rows [n, label=0]).
        """
        fraud_rows: list[dict] = []
        victim_rows: list[dict] = []

        for chain_idx in range(n_structural):
            banks = list(self._rng.choice(self._bank_names, size=5, replace=False))
            v_bank, a_bank, b_bank, c_bank, _ = banks

            used: set[str] = set()
            actors: list[str] = []
            for bk in banks:
                if self._independent_senders:
                    bk_pool = self._bank_accounts[bk]
                    cands = [
                        a for a in bk_pool
                        if a not in used and a not in self._used_fraud_senders
                        and a not in self._used_fanin_receivers
                    ]
                    if not cands:
                        cands = [a for a in bk_pool if a not in used]
                    if not cands:
                        raise ValueError(f"Insufficient distinct accounts in bank '{bk}' for mule chain {chain_idx + 1}.")
                    acct = str(self._rng.choice(cands))
                else:
                    acct = self._pick_account(bk)
                    if acct in used:
                        cands = [a for a in self._bank_accounts[bk] if a not in used]
                        if not cands:
                            raise ValueError(f"Insufficient distinct accounts in bank '{bk}' for mule chain {chain_idx + 1}.")
                        acct = str(self._rng.choice(cands))
                used.add(acct)
                actors.append(acct)
            victim, mule_a, mule_b, mule_c, consolidator = actors

            period = chain_idx % len(self._p_bounds)
            hour = self._make_hour(v_bank)
            base_ts = self._make_ts(period, hour, margin_sec=3 * self._mule_win + 120)

            init_amt = max(5000.0, round(float(np.exp(
                self._rng.normal(self._acct_mu(victim, v_bank) + 0.3, 0.5)
            ) * self._p_scales[period]), 2))
            hop1_amt = round(init_amt * self._rng.uniform(self._mule_ret, 0.90), 2)
            hop2_amt = round(hop1_amt * self._rng.uniform(self._mule_ret, 0.90), 2)
            hop3_amt = round(hop2_amt * self._rng.uniform(self._mule_ret, 0.90), 2)

            j1 = int(self._rng.integers(30, self._mule_win))
            j2 = int(self._rng.integers(30, self._mule_win))
            j3 = int(self._rng.integers(30, self._mule_win))
            t1 = base_ts + timedelta(seconds=j1)
            t2 = t1 + timedelta(seconds=j2)
            t3 = t2 + timedelta(seconds=j3)

            tv, cv = self._make_type_and_cat(v_bank)
            victim_rows.append({
                "timestamp": base_ts,
                "sender_account_id": victim,
                "receiver_account_id": mule_a,
                "bank_id": v_bank,
                "amount": init_amt,
                "currency": self._currency,
                "transaction_type": tv,
                "merchant_category": cv,
                "label": 0,
                "fraud_type": None,
                "pattern_tags": None,
                "campaign_id": None,
            })

            cmp_id = self._fmt_campaign_id(f"CMP_MN_{chain_idx + 1:04d}")
            for ts, snd, rcv, bk, amt in [
                (t1, mule_a, mule_b, a_bank, hop1_amt),
                (t2, mule_b, mule_c, b_bank, hop2_amt),
                (t3, mule_c, consolidator, c_bank, hop3_amt),
            ]:
                tt, cc = self._make_type_and_cat(bk)
                fraud_rows.append(self._row(
                    ts, snd, rcv, bk, amt, tt, cc,
                    "possible_mule_network", "possible_mule_network", cmp_id,
                ))

        return fraud_rows, victim_rows

    def _ensure_coverage(self, existing_fraud: list[dict]) -> list[dict]:
        """
        Guarantee every bank and every transaction_type has >= 1 fraud row.

        Use:
            Prevents degenerate zero-fraud banks or missing payment-rail columns on small runs.
        How it works:
            Scans covered_banks and covered_types; emits minimal single-tx fraud rows
            with unique per-row campaign IDs (`CMP_COV_BANK_XXXX`, `CMP_COV_TYPE_XXXX`).
        Concepts:
            Coverage invariant without campaign_id collisions across splits.
        Places used:
            FraudGenerator.generate_all().
        Output:
            Before: existing_fraud list. After: supplemental coverage rows list[dict].
        """
        covered_banks = {r["bank_id"] for r in existing_fraud}
        covered_types = {r["transaction_type"] for r in existing_fraud}
        extra: list[dict] = []
        cov_b_idx = 0
        cov_t_idx = 0

        for bank in self._bank_names:
            if bank not in covered_banks:
                cov_b_idx += 1
                sender = self._pick_fraud_sender(bank)
                period = self._sample_period()
                ts = self._make_ts(period, self._make_hour(bank))
                uncovered = [t for t in self._tx_types if t not in covered_types]
                tx_type = uncovered[0] if uncovered else self._make_type_and_cat(bank)[0]
                cat = self._category_for_type(tx_type)
                extra.append(self._row(
                    ts, sender, self._pick_receiver(sender), bank,
                    self._make_amount(bank, sender, shift=0.5, period_idx=period),
                    tx_type, cat, "abnormal_spending", "abnormal_spending",
                    self._fmt_campaign_id(f"CMP_COV_BANK_{cov_b_idx:04d}"),
                ))
                covered_banks.add(bank)
                covered_types.add(tx_type)

        for tx_type in self._tx_types:
            if tx_type not in covered_types:
                cov_t_idx += 1
                bank = str(self._rng.choice(self._bank_names))
                sender = self._pick_fraud_sender(bank)
                period = self._sample_period()
                ts = self._make_ts(period, self._make_hour(bank))
                cat = self._category_for_type(tx_type)
                extra.append(self._row(
                    ts, sender, self._pick_receiver(sender), bank,
                    self._make_amount(bank, sender, shift=0.3, period_idx=period),
                    tx_type, cat, "possible_account_takeover", "possible_account_takeover",
                    self._fmt_campaign_id(f"CMP_COV_TYPE_{cov_t_idx:04d}"),
                ))
                covered_types.add(tx_type)

        return extra

    def generate_all(self, total_genuine_count: int) -> tuple[list[dict], list[dict]]:
        """
        Generate all 6 FedShield fraud patterns and return (fraud_rows, victim_rows).

        Use:
            Primary entry point called by __main__.py after generate_genuine_transactions().
        How it works:
            Computes target fraud budget, allocates structural events (fan_out, fan_in,
            possible_mule_network), splits remaining budget across stochastic scenarios
            (abnormal_spending, rapid_burst, possible_account_takeover), and checks coverage.
        Concepts:
            Contract C/D/E compliance with balanced coverage across all 6 patterns.
        Places used:
            data/generators/__main__.py, tests/unit/test_dataset_generation.py.
        Output:
            Before: total_genuine_count. After: (fraud_rows [label=1], victim_rows [label=0]).
        """
        target_fraud = max(400, int(round(total_genuine_count * self._prev_target)))
        fanout_fraud = self._inject_fan_outs(self._fo_events)
        fanin_fraud = self._inject_fan_ins(self._fi_events)
        mule_fraud, victim_rows = self._inject_mule_chains(self._mule_events)

        structural_count = len(fanout_fraud) + len(fanin_fraud) + len(mule_fraud)
        stochastic_budget = max(150, target_fraud - structural_count)

        avg_w = [
            sum(self._banks[b]["fraud_scenario_weights"][i] for b in self._bank_names)
            for i in range(3)
        ]
        tot_w = sum(avg_w)
        avg_w = [w / tot_w for w in avg_w]

        n_abn = max(10, int(round(stochastic_budget * avg_w[0] / 1.4)))
        n_bst = max(10, int(round(stochastic_budget * avg_w[1] / 5.0)))
        n_ato = max(10, int(round(stochastic_budget * avg_w[2] / 1.5)))

        fraud_rows: list[dict] = []
        fraud_rows.extend(self._scenario_abnormal_spending(n_abn))
        fraud_rows.extend(self._scenario_rapid_burst(n_bst))
        fraud_rows.extend(self._scenario_account_takeover(n_ato))
        fraud_rows.extend(fanout_fraud)
        fraud_rows.extend(fanin_fraud)
        fraud_rows.extend(mule_fraud)
        fraud_rows.extend(self._ensure_coverage(fraud_rows))

        return fraud_rows, victim_rows
