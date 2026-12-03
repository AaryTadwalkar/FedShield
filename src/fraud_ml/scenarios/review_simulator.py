"""
review_simulator.py — Causal pre-emergence scoring and delayed human-review simulator (Stage 4 Phase 4.3).

What this file does:
    Implements the Stage 4 Phase 4.3 delayed-label confirmation simulator for FedShield:
      1. Trains strictly T0_JanFeb pre-emergence FedShieldMLP(33, (64, 32), 0.15) scorer(s) and
         CausalPreprocessor (excluding target_pattern and optional co-tagged rows, never touching val or test),
         under either `"federated_t0"` (`source_only` legacy) or `"bank_local"` (`all_banks` local feeds).
      2. Scores T1_MarApr transactions causally using ONLY standardized 33-feature X vectors via
         alert_threshold (from T0 OOF @ 2% FPR) OR the standardized causal rule heuristic
         (amount_zscore_vs_sender_history >= 2.0 and is_new_beneficiary == 1.0).
      3. Simulates capacity-limited daily human review triage (48h SLA + seed jitter, max 25/day)
         for flagged items and customer dispute chargebacks (168h SLA + seed jitter) for missed
         fraud across configured seeds, sanitizing recipient target-pattern alerts under
         `zero_recipient_target_exposure: true` and exporting per-bank JSON confirmation feeds.

Overall design:
    Clean separation between scoring-time inference (X-only, zero metadata/label access) and
    offline delayed label resolution (evaluation_metadata accessed strictly post-flagging to model
    human confirmation and chargeback lag without leaking future labels into earlier FL rounds).

Elements:
    CausalPreEmergenceScorer, DelayedReviewSimulator
    resolve_eligible_round(confirmed_at, round_schedule, t1_end_ts) -> str
    run_multi_seed_review_simulation(v2_dir, scenario_cfg, round_schedule, output_json=None, feeds_dir=None) -> dict

Final output:
    Multi-seed review simulation timelines, structured JSON summary, and optional per-bank
    delayed confirmation feeds under `<scenario_dir>/feeds/`.
"""

from collections import defaultdict
from datetime import timedelta
import json
import math
import os
import random
from typing import Any, Optional, Sequence, Union

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.fraud_ml.data import splits as _splits_mod
from src.fraud_ml.data.preprocessing import CausalPreprocessor
from src.fraud_ml.data.splits import load_bank_split
from src.fraud_ml.data.torch_loaders import BankTransactionDataset, compute_pos_weight
from src.fraud_ml.evaluation.metrics import select_threshold_for_max_fpr
from src.fraud_ml.features.feature_engineering import FEATURE_COLUMNS
from src.fraud_ml.models.mlp import FedShieldMLP

_EMERGING_OUTCOMES: frozenset[str] = frozenset({"CONFIRMED_EMERGING_ATO", "CONFIRMED_EMERGING_TARGET"})
_DEFAULT_ALL_BANKS: tuple[str, ...] = ("Axis", "HDFC", "ICICI", "Kotak", "SBI")


def _normalize_source_banks_local(
    source_banks: Union[str, Sequence[str]],
    all_banks: Sequence[str],
) -> list[str]:
    """
    Normalize single or multiple emerging source banks against configured `all_banks`.

    Use: Supports both `"source_bank": "Axis"` and `"source_banks": ["SBI", "HDFC"]` uniformly,
         delegating to `splits.normalize_source_banks` when available.
    How it works: Delegates to `splits.normalize_source_banks` if defined; otherwise parses strings
                  (including comma-separated lists) or sequences, deduplicates preserving order,
                  and validates non-emptiness and membership in `all_banks`.
    Concepts: Backward-compatible multi-source bank validation across decoupled tracks.
    Places used: `_resolve_sim_banks()`.
    Output: Before: raw string or sequence of bank IDs. After: validated deduplicated `list[str]`.
    """
    if hasattr(_splits_mod, "normalize_source_banks"):
        sources, _ = _splits_mod.normalize_source_banks(source_banks, list(all_banks))
        return list(sources)
    valid = [str(b) for b in all_banks]
    valid_set = set(valid)
    if isinstance(source_banks, str):
        raw_items = [s.strip() for s in source_banks.split(",") if s.strip()]
    elif isinstance(source_banks, (list, tuple, set)):
        raw_items = [str(s).strip() for s in source_banks if str(s).strip()]
    else:
        raise TypeError(f"source_banks must be a string or sequence of bank IDs, got {type(source_banks).__name__}.")
    deduped = list(dict.fromkeys(raw_items))
    if not deduped:
        raise ValueError("source_banks must contain at least one valid bank ID.")
    unknown = [b for b in deduped if b not in valid_set]
    if unknown:
        raise ValueError(f"Unknown source bank(s) {unknown}; valid banks: {valid}.")
    return deduped


def _resolve_sim_banks(scenario_cfg: dict[str, Any]) -> tuple[list[str], list[str], list[str]]:
    """
    Resolve `(all_banks, source_banks, recipient_banks)` from a Stage 4 scenario config.

    Use: Extracts consistent bank role lists whether `scenario_cfg` specifies legacy `source_bank`
         or multi-source `source_banks`.
    How it works: Reads `all_banks` (default 5 FedShield banks), resolves `source_banks` via
                  `_normalize_source_banks_local`, and sets `recipient_banks = [b for b in all_banks if b not in source_set]`.
    Concepts: Uniform single-source and multi-source scenario parameterization.
    Places used: `run_multi_seed_review_simulation()`.
    Output: Before: scenario config dict. After: `(all_banks, source_banks, recipient_banks)`.
    """
    all_banks = [str(b) for b in scenario_cfg.get("all_banks", _DEFAULT_ALL_BANKS)]
    raw_src = scenario_cfg.get("source_banks")
    if raw_src is None:
        raw_src = scenario_cfg.get("source_bank", "Axis")
    source_banks = _normalize_source_banks_local(raw_src, all_banks)
    source_set = set(source_banks)
    recipient_banks = [b for b in all_banks if b not in source_set]
    return all_banks, source_banks, recipient_banks


def _co_tagged_mask(
    meta_df: pd.DataFrame,
    target_pattern: str,
    exclude_co_tagged: bool,
) -> np.ndarray:
    """
    Identify rows whose `fraud_type != target_pattern` yet `target_pattern` appears in `pattern_tags`.

    Use: Detects overlapping known-fraud rows (e.g., `fan_out` tagged `fan_out|rapid_burst`) that
         would leak emerging-pattern physics into `T0_JanFeb` or recipient training when enabled.
    How it works: Returns all-False if `exclude_co_tagged` is False or `pattern_tags` is absent;
                  otherwise splits `pattern_tags` on `|` and excludes primary `target_pattern` rows.
    Concepts: Co-tagged pattern overlap isolation without affecting legacy `v1` behavior.
    Places used: `_load_t0_known_training_data()`, `_fit_and_simulate_bank_feed()`.
    Output: Before: metadata DataFrame and flags. After: 1-D boolean NumPy mask.
    """
    n_rows = len(meta_df)
    if not exclude_co_tagged or n_rows == 0 or "pattern_tags" not in meta_df.columns:
        return np.zeros(n_rows, dtype=bool)
    is_primary = (meta_df["fraud_type"].fillna("") == target_pattern).to_numpy(dtype=bool)
    tags_series = meta_df["pattern_tags"].astype(object).where(meta_df["pattern_tags"].notna(), "").astype(str)
    has_tag = np.fromiter(
        (target_pattern in tag_str.split("|") for tag_str in tags_series),
        dtype=bool,
        count=n_rows,
    )
    return (~is_primary) & has_tag


def _set_seed(seed: int) -> None:
    """
    Seed Python, NumPy, and PyTorch CPU RNGs deterministically for reproducible simulation.

    Use: Guarantees identical OOF splits, MLP initialization, shuffling, and review jitter per seed.
    How it works: Sets random.seed, np.random.seed, and torch.manual_seed to integer seed.
    Concepts: Deterministic multi-seed experimentation.
    Places used: CausalPreEmergenceScorer._train_mlp(), CausalPreEmergenceScorer.fit_t0_scorer().
    Output: Before: unseeded/prior RNG state. After: deterministic RNG state locked to seed.
    """
    random.seed(int(seed))
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))


def _load_t0_known_training_data(
    v2_dir: str,
    banks: Sequence[str],
    target_pattern: str,
    exclude_co_tagged: bool = False,
) -> tuple[pd.DataFrame, np.ndarray, CausalPreprocessor]:
    """
    Load strictly T0_JanFeb known-pattern rows across banks and fit T0 preprocessor.

    Use: Prepares leak-free pre-emergence training features, binary labels, and scaler without
         ever accessing T1_MarApr, Val_May, Test_Jun, target_pattern, or optional co-tagged rows.
    How it works: Iterates over banks calling load_bank_split(..., split='train', include_test=False),
                  filters to phase == 'T0_JanFeb', fraud_type != target_pattern, and (if enabled)
                  non-co-tagged rows, computes local sufficient statistics per bank, and builds
                  CausalPreprocessor.from_federated_stats.
    Concepts: Pre-emergence isolation, federated/local sufficient-statistics scaling, zero leakage.
    Places used: CausalPreEmergenceScorer.fit_t0_scorer(), emerging.py.
    Output: Before: dataset_v2 path and bank list. After: (X_t0_df, y_t0_array, fitted T0 scaler).
    """
    x_parts: list[pd.DataFrame] = []
    y_parts: list[np.ndarray] = []
    local_stats: list[dict[str, Any]] = []

    for bank in banks:
        bx, by, bm = load_bank_split(v2_dir, bank, "train", include_test=False)
        co_mask = _co_tagged_mask(bm, target_pattern, exclude_co_tagged)
        mask = (
            (bm["phase"] == "T0_JanFeb")
            & (bm["fraud_type"].fillna("") != target_pattern)
        ).to_numpy(dtype=bool) & (~co_mask)
        if not np.any(mask):
            continue
        xb = bx.loc[mask].reset_index(drop=True)
        yb = by.loc[mask, "label"].to_numpy(dtype=np.int64)
        x_parts.append(xb)
        y_parts.append(yb)
        local_stats.append(CausalPreprocessor.compute_local_stats(xb))

    if not x_parts:
        raise RuntimeError(f"No T0_JanFeb known-pattern training rows found across banks={list(banks)}.")

    x_t0 = pd.concat(x_parts, ignore_index=True)
    y_t0 = np.concatenate(y_parts, axis=0)
    prep = CausalPreprocessor.from_federated_stats(local_stats)
    return x_t0, y_t0, prep


def resolve_eligible_round(
    confirmed_at: pd.Timestamp,
    round_schedule: Sequence[dict[str, Any]],
    t1_end_ts: pd.Timestamp,
) -> str:
    """
    Map a review/dispute confirmation timestamp to the earliest eligible FL round >= R5.

    Use: Enforces causal delayed-label availability so confirmed examples only enter future
         rounds after human/dispute confirmation and late confirmations stay out of train.
    How it works: If confirmed_at > t1_end_ts (2026-04-30 23:59:59), returns 'PENDING_POST_T1'.
                  Otherwise scans rounds ordered by round_index with round_index >= 5 and
                  returns the first round_id whose cutoff >= confirmed_at.
    Concepts: Causal temporal gating and zero future-confirmation leakage.
    Places used: DelayedReviewSimulator.simulate(), Stage 4 round manifest validation.
    Output: Before: confirmation timestamp. After: round_id in {'R5','R6','R7','R8','PENDING_POST_T1'}.
    """
    if confirmed_at > t1_end_ts:
        return "PENDING_POST_T1"

    eligible_rounds = sorted(
        [r for r in round_schedule if int(r["round_index"]) >= 5],
        key=lambda r: int(r["round_index"]),
    )
    for r in eligible_rounds:
        if confirmed_at <= pd.Timestamp(r["cutoff"]):
            return str(r["round_id"])
    return "PENDING_POST_T1"


class CausalPreEmergenceScorer:
    """
    Strictly T0_JanFeb pre-emergence FedShieldMLP + causal rule scorer for arriving transactions.

    Use:
        Simulates real-time arrival scoring during T1_MarApr using ONLY a pre-emergence model
        trained on T0_JanFeb known patterns and standardized 33-feature X vectors, never reading
        labels, fraud_type, campaign_ids, val, or test data during scoring.
    What this class contains:
        Fitted T0 CausalPreprocessor, trained FedShieldMLP(33, (64, 32), 0.15), T0 OOF alert
        threshold (max_fpr=0.02), and feature column indices for causal heuristic evaluation.
    Technologies used and why:
        PyTorch FedShieldMLP + BCEWithLogitsLoss (matching MODEL_CONTRACT_v1) and scikit-learn
        StratifiedKFold for leakage-free T0 out-of-fold threshold calibration.
    Key design and overall design:
        Separates fit_t0_scorer() from score_features(), verifying both MLP score flagging and
        standardized causal rule flagging (amount_zscore >= 2.0 & is_new_beneficiary == 1.0)
        strictly from X.
    """

    def __init__(
        self,
        hidden_dims: Sequence[int] = (64, 32),
        dropout: float = 0.15,
        oof_folds: int = 5,
        oof_epochs: int = 6,
        full_epochs: int = 10,
        batch_size: int = 256,
        lr: float = 1e-3,
        weight_decay: float = 1e-4,
        max_pos_weight: float = 50.0,
        max_fpr: float = 0.02,
        zscore_min: float = 2.0,
    ) -> None:
        """
        Initialize pre-emergence scorer hyperparameters aligned with MODEL_CONTRACT_v1.

        Use: Configures T0 OOF calibration and full-T0 MLP training settings.
        How it works: Stores architecture, optimization, FPR budget, and rule threshold attributes.
        Concepts: Contract-compliant pre-emergence scoring configuration.
        Places used: run_multi_seed_review_simulation().
        Output: Before: hyperparameter args. After: unfitted CausalPreEmergenceScorer instance.
        """
        self.hidden_dims: tuple[int, ...] = tuple(int(h) for h in hidden_dims)
        self.dropout: float = float(dropout)
        self.oof_folds: int = int(oof_folds)
        self.oof_epochs: int = int(oof_epochs)
        self.full_epochs: int = int(full_epochs)
        self.batch_size: int = int(batch_size)
        self.lr: float = float(lr)
        self.weight_decay: float = float(weight_decay)
        self.max_pos_weight: float = float(max_pos_weight)
        self.max_fpr: float = float(max_fpr)
        self.zscore_min: float = float(zscore_min)

        self.preprocessor: Optional[CausalPreprocessor] = None
        self.model: Optional[FedShieldMLP] = None
        self.alert_threshold: float = 0.5
        self.oof_calibration: dict[str, float] = {}
        self.t0_sample_count: int = 0
        self.t0_positive_count: int = 0
        self._zscore_idx: int = FEATURE_COLUMNS.index("amount_zscore_vs_sender_history")
        self._new_ben_idx: int = FEATURE_COLUMNS.index("is_new_beneficiary")

    def _train_mlp(
        self,
        x_scaled: np.ndarray,
        y_arr: np.ndarray,
        epochs: int,
        seed: int,
    ) -> FedShieldMLP:
        """
        Train one deterministic FedShieldMLP on pre-scaled T0 arrays without val/test access.

        Use: Shared trainer for both T0 OOF threshold folds and the full T0 scorer.
        How it works: Seeds RNGs, builds BankTransactionDataset + seeded DataLoader, optimizes
                      BCEWithLogitsLoss(pos_weight) via AdamW for fixed epochs, sets eval mode.
        Concepts: Deterministic imbalanced neural optimization.
        Places used: fit_t0_scorer().
        Output: Before: scaled T0 numpy arrays. After: eval-mode CPU FedShieldMLP.
        """
        _set_seed(seed)
        ds = BankTransactionDataset(x_scaled, y_arr)
        gen = torch.Generator().manual_seed(int(seed))
        loader = DataLoader(ds, batch_size=self.batch_size, shuffle=True, generator=gen)

        model = FedShieldMLP(
            input_dim=len(FEATURE_COLUMNS),
            hidden_dims=self.hidden_dims,
            dropout=self.dropout,
        )
        pw = compute_pos_weight(y_arr, max_weight=self.max_pos_weight)
        criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pw], dtype=torch.float32))
        optimizer = torch.optim.AdamW(model.parameters(), lr=self.lr, weight_decay=self.weight_decay)

        for _ in range(int(epochs)):
            model.train()
            for xb, yb in loader:
                optimizer.zero_grad(set_to_none=True)
                loss = criterion(model(xb), yb)
                loss.backward()
                optimizer.step()

        model.eval()
        return model

    def fit_t0_scorer(
        self,
        v2_dir: str,
        banks: Sequence[str],
        target_pattern: str,
        seed: int,
        exclude_co_tagged: bool = False,
    ) -> "CausalPreEmergenceScorer":
        """
        Fit T0 scaler, calibrate alert threshold via T0 OOF (with small-positive guard), and train full T0 MLP.

        Use: Produces a strictly pre-emergence scoring model parameterized by seed and bank scope.
        How it works:
            1. Loads T0_JanFeb known-pattern data across `banks` (excluding `target_pattern` and optional co-tagged rows).
            2. Validates `n_pos >= 1` / `n_neg >= 1`; when `n_pos >= 2` and `n_neg >= 2`, uses
               `n_splits = min(self.oof_folds, max(2, min(n_pos, n_neg)))` StratifiedKFold OOF probabilities
               to calibrate max-FPR<=0.02 threshold, falling back cleanly to in-sample calibration if `< 2`.
            3. Trains final FedShieldMLP on 100% of T0_JanFeb known patterns.
        Concepts: Out-of-fold threshold calibration strictly within pre-emergence training data.
        Places used: _fit_and_simulate_bank_feed(), run_multi_seed_review_simulation().
        Output: Before: unfitted scorer. After: fitted scorer ready for causal X-only inference.
        """
        x_t0_df, y_t0, prep = _load_t0_known_training_data(
            v2_dir, banks, target_pattern, exclude_co_tagged=exclude_co_tagged
        )
        n_pos = int((y_t0 == 1).sum())
        n_neg = int((y_t0 == 0).sum())
        if n_pos < 1 or n_neg < 1:
            raise RuntimeError(
                f"T0_JanFeb known-pattern data for banks={list(banks)} requires >= 1 positive and >= 1 negative "
                f"row; got n_pos={n_pos}, n_neg={n_neg}."
            )

        x_t0_scaled = prep.transform(x_t0_df, dtype=np.float32)
        if n_pos >= 2 and n_neg >= 2:
            n_splits = min(self.oof_folds, max(2, min(n_pos, n_neg)))
            skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=int(seed))
            oof_probs = np.zeros(len(y_t0), dtype=np.float64)
            for fold_idx, (tr_idx, va_idx) in enumerate(skf.split(x_t0_scaled, y_t0)):
                fold_model = self._train_mlp(
                    x_t0_scaled[tr_idx],
                    y_t0[tr_idx],
                    epochs=self.oof_epochs,
                    seed=int(seed) + fold_idx + 1,
                )
                with torch.no_grad():
                    logits = fold_model(torch.from_numpy(x_t0_scaled[va_idx]))
                    oof_probs[va_idx] = torch.sigmoid(logits).squeeze(-1).cpu().numpy()
            full_model = self._train_mlp(x_t0_scaled, y_t0, epochs=self.full_epochs, seed=int(seed))
            cal_probs = oof_probs
            folds_used = int(n_splits)
        else:
            full_model = self._train_mlp(x_t0_scaled, y_t0, epochs=self.full_epochs, seed=int(seed))
            with torch.no_grad():
                cal_probs = torch.sigmoid(full_model(torch.from_numpy(x_t0_scaled))).squeeze(-1).cpu().numpy()
            folds_used = 0

        thr_info = select_threshold_for_max_fpr(y_t0, cal_probs, max_fpr=self.max_fpr)
        self.preprocessor = prep
        self.model = full_model
        self.alert_threshold = float(thr_info["threshold"])
        self.oof_calibration = {**{k: float(v) for k, v in thr_info.items()}, "oof_folds_used": float(folds_used)}
        self.t0_sample_count = int(len(y_t0))
        self.t0_positive_count = n_pos
        return self

    def score_features(self, x_df: pd.DataFrame) -> dict[str, np.ndarray]:
        """
        Score incoming transaction feature rows strictly from 33 causal X columns.

        Use: Flags suspicious transactions at arrival time without reading labels or metadata.
        How it works: Validates X column alignment via CausalPreprocessor.transform(), runs
                      FedShieldMLP sigmoid scoring, applies alert_threshold and causal standardized
                      rule heuristic (zscore >= zscore_min and is_new_beneficiary == 1.0).
        Concepts: Strict feature-only scoring boundary with dual ML + rule triage triggers.
        Places used: run_multi_seed_review_simulation().
        Output: Before: raw feature DataFrame (N x 33). After: dict of probabilities & boolean flags.
        """
        if self.preprocessor is None or self.model is None:
            raise RuntimeError("CausalPreEmergenceScorer must be fitted before score_features().")
        if list(x_df.columns) != FEATURE_COLUMNS:
            x_ordered = x_df[FEATURE_COLUMNS]
        else:
            x_ordered = x_df

        x_scaled = self.preprocessor.transform(x_ordered, dtype=np.float32)
        self.model.eval()
        with torch.no_grad():
            probs = torch.sigmoid(self.model(torch.from_numpy(x_scaled))).squeeze(-1).cpu().numpy()

        mlp_flagged = probs >= self.alert_threshold
        rule_flagged = (
            (x_scaled[:, self._zscore_idx] >= self.zscore_min)
            & (x_scaled[:, self._new_ben_idx] == 1.0)
        )
        suspicious = mlp_flagged | rule_flagged
        return {
            "fraud_probability": probs.astype(np.float64),
            "mlp_flagged": mlp_flagged.astype(bool),
            "rule_flagged": rule_flagged.astype(bool),
            "suspicious": suspicious.astype(bool),
        }


def _validate_jitter_range(name: str, bounds: Any) -> tuple[float, float]:
    """
    Validate a 2-element `(lo, hi)` non-negative finite jitter interval in hours.

    Use: Guards `review_jitter_range` and `dispute_jitter_range` in `DelayedReviewSimulator.__init__`
         against malformed sequences, NaN/Inf values, negative lower bounds, or inverted intervals.
    How it works: Rejects strings/bytes/dicts and non-2-element inputs, parses finite floats `(lo, hi)`
                  while rejecting booleans, and asserts `0.0 <= lo <= hi`.
    Concepts: Defensive SLA configuration validation without duplicated tuple checks.
    Places used: DelayedReviewSimulator.__init__().
    Output: Before: raw bounds argument. After: validated `(lo, hi)` float tuple.
    """
    if isinstance(bounds, (str, bytes, dict)):
        raise ValueError(f"{name} must be a 2-element (lo, hi) sequence, got {type(bounds).__name__}.")
    try:
        pair = list(bounds)
    except TypeError as exc:
        raise ValueError(f"{name} must be a 2-element (lo, hi) sequence.") from exc
    if len(pair) != 2:
        raise ValueError(f"{name} must have length 2 (lo, hi), got length {len(pair)}.")
    if isinstance(pair[0], bool) or isinstance(pair[1], bool):
        raise ValueError(f"{name} bounds must be numeric floats, not bool: {pair!r}.")
    try:
        lo = float(pair[0])
        hi = float(pair[1])
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} bounds must be numeric floats, got {pair!r}.") from exc
    if not (math.isfinite(lo) and math.isfinite(hi)):
        raise ValueError(f"{name} bounds must be finite floats, got ({lo}, {hi}).")
    if lo < 0.0 or lo > hi:
        raise ValueError(f"{name} must satisfy 0.0 <= lo <= hi, got ({lo}, {hi}).")
    return lo, hi


class DelayedReviewSimulator:
    """
    Capacity-limited human review triage and customer dispute delay simulator (Stage 4 Phase 4.3).

    Use:
        Converts causal scoring flags into realistic delayed investigator review completions and
        customer chargeback disputes across Axis T1_MarApr transactions, producing exact
        confirmed_at timestamps and eligible_from_round assignments for Stage 4 FL manifests.
    What this class contains:
        SLA parameters (review_delay_hours=48, dispute_delay_hours=168, max_daily_reviews=25),
        seed-controlled jitter bounds, round schedule mapping, and invariant assertions.
    Technologies used and why:
        Pandas/datetime arithmetic and deterministic numpy.random.default_rng so multi-seed
        simulations stay reproducible and strictly assert zero future leakage.
    Key design and overall design:
        Accesses evaluation_metadata (label, fraud_type) ONLY inside simulate() after scoring
        decisions are already frozen, enforces daily triage capacity with overflow rollover, and
        validates flagged_at >= occurred_at, confirmed_at > occurred_at, and round bounds.
    """

    def __init__(
        self,
        round_schedule: Sequence[dict[str, Any]],
        t1_end: str = "2026-04-30 23:59:59",
        target_pattern: str = "possible_account_takeover",
        review_delay_hours: float = 48.0,
        dispute_delay_hours: float = 168.0,
        dispute_report_lead_hours: float = 24.0,
        max_daily_reviews: int = 25,
        review_jitter_range: tuple[float, float] = (0.0, 6.0),
        dispute_jitter_range: tuple[float, float] = (0.0, 12.0),
        source_banks: Optional[Sequence[str]] = None,
    ) -> None:
        """
        Configure delayed-confirmation review queue and dispute SLA parameters.

        Use: Instantiated once per scenario run using settings from emerging_scenario_v1.json.
        How it works: Validates SLA bounds, converts round cutoffs and t1_end into Timestamps,
                      and stores capacity and jitter settings.
        Concepts: Delayed supervision modeling with realistic operational constraints.
        Places used: run_multi_seed_review_simulation().
        Output: Before: SLA & schedule parameters. After: configured DelayedReviewSimulator.
        """
        review_delay_f = float(review_delay_hours)
        dispute_delay_f = float(dispute_delay_hours)
        lead_f = float(dispute_report_lead_hours)
        if not (math.isfinite(review_delay_f) and math.isfinite(dispute_delay_f)) or review_delay_f <= 0.0 or dispute_delay_f <= 0.0:
            raise ValueError("Review and dispute delays must be finite and strictly positive.")
        if not math.isfinite(lead_f) or lead_f <= 0.0 or lead_f >= dispute_delay_f:
            raise ValueError("dispute_report_lead_hours must satisfy 0 < lead < dispute_delay_hours.")
        if int(max_daily_reviews) <= 0:
            raise ValueError("max_daily_reviews must be positive.")

        self.round_schedule: list[dict[str, Any]] = list(round_schedule)
        self.t1_end_ts: pd.Timestamp = pd.Timestamp(t1_end)
        self.target_pattern: str = str(target_pattern)
        self.source_banks: Optional[frozenset[str]] = (
            frozenset(str(b) for b in source_banks) if source_banks is not None else None
        )
        self.review_delay_hours: float = review_delay_f
        self.dispute_delay_hours: float = dispute_delay_f
        self.dispute_report_lead_hours: float = lead_f
        self.max_daily_reviews: int = int(max_daily_reviews)
        self.review_jitter_range: tuple[float, float] = _validate_jitter_range(
            "review_jitter_range", review_jitter_range
        )
        self.dispute_jitter_range: tuple[float, float] = _validate_jitter_range(
            "dispute_jitter_range", dispute_jitter_range
        )
        self.round_cutoffs: dict[str, pd.Timestamp] = {
            str(r["round_id"]): pd.Timestamp(r["cutoff"]) for r in self.round_schedule
        }

    def _assign_review_outcome(self, label: int, fraud_type: Optional[str]) -> str:
        """
        Assign simulated investigator/dispute verdict strictly from ground-truth metadata.

        Use: Translates post-review offline ground truth into Stage 4 outcome categories.
        How it works: Maps label==0 to FALSE_POSITIVE_REJECTED, label==1 & target_pattern to
                      CONFIRMED_EMERGING_ATO (for possible_account_takeover) or
                      CONFIRMED_EMERGING_TARGET (for custom targets), and other label==1 rows
                      to CONFIRMED_KNOWN_FRAUD.
        Concepts: Post-hoc offline review simulation (never exposed to scoring inputs).
        Places used: DelayedReviewSimulator._build_verified_event().
        Output: Before: (label, fraud_type). After: outcome string enum.
        """
        if int(label) == 0:
            return "FALSE_POSITIVE_REJECTED"
        if fraud_type is not None and str(fraud_type) == self.target_pattern:
            return "CONFIRMED_EMERGING_ATO" if self.target_pattern == "possible_account_takeover" else "CONFIRMED_EMERGING_TARGET"
        return "CONFIRMED_KNOWN_FRAUD"

    def _build_verified_event(
        self,
        transaction_id: str,
        bank_id: str,
        occurred_at: pd.Timestamp,
        flagged_at: pd.Timestamp,
        confirmed_at: pd.Timestamp,
        is_suspicious: bool,
        trigger: str,
        fraud_probability: float,
        channel: str,
        label_int: int,
        fraud_type: Optional[str],
    ) -> dict[str, Any]:
        """
        Verify temporal causality invariants and serialize one completed review/dispute event.

        Use: Shared event finalizer for both capacity-queued triage completions and chargebacks.
        How it works: Resolves `eligible_from_round`, asserts `flagged_at >= occurred_at`,
                      `confirmed_at > occurred_at`, `confirmed_at > flagged_at`, and exact round
                      cutoff bounds, then formats timestamps and metadata into an event dict.
        Concepts: Zero-leakage causal invariant checking without duplicated serialization code.
        Places used: DelayedReviewSimulator.simulate().
        Output: Before: event timestamps and review fields. After: verified event dict.
        """
        eligible_round = resolve_eligible_round(confirmed_at, self.round_schedule, self.t1_end_ts)

        # Strict causal invariants
        assert flagged_at >= occurred_at, f"flagged_at < occurred_at for {transaction_id}"
        assert confirmed_at > occurred_at, f"confirmed_at <= occurred_at for {transaction_id}"
        assert confirmed_at > flagged_at, f"confirmed_at <= flagged_at for {transaction_id}"
        assert eligible_round in {"R5", "R6", "R7", "R8", "PENDING_POST_T1"}, (
            f"Invalid eligible_from_round '{eligible_round}' for {transaction_id}"
        )
        delay_hours = float((confirmed_at - occurred_at).total_seconds() / 3600.0)
        outcome = self._assign_review_outcome(label_int, fraud_type)
        if eligible_round != "PENDING_POST_T1":
            assert confirmed_at <= self.round_cutoffs[eligible_round]
            prev_idx = int(eligible_round[1:]) - 1
            # R4 excludes source-bank target confirmations; early T1 known fraud or early
            # recipient-bank rows resolving before R4_cutoff still enter train starting at R5.
            enforce_source_r4_post = (
                prev_idx == 4
                and outcome in _EMERGING_OUTCOMES
                and (self.source_banks is None or str(bank_id) in self.source_banks)
            )
            if prev_idx >= 5 or enforce_source_r4_post:
                prev_cutoff = self.round_cutoffs[f"R{prev_idx}"]
                assert confirmed_at > prev_cutoff
        return {
            "transaction_id": transaction_id,
            "bank_id": bank_id,
            "occurred_at": occurred_at.strftime("%Y-%m-%d %H:%M:%S"),
            "flagged_at": flagged_at.strftime("%Y-%m-%d %H:%M:%S"),
            "confirmed_at": confirmed_at.strftime("%Y-%m-%d %H:%M:%S"),
            "delay_hours": round(delay_hours, 3),
            "flagged_by_model": is_suspicious,
            "trigger_source": trigger,
            "pre_emergence_score": round(float(fraud_probability), 6),
            "confirmation_channel": channel,
            "review_outcome": outcome,
            "ground_truth_label": label_int,
            "ground_truth_fraud_type": fraud_type,
            "eligible_from_round": eligible_round,
        }

    def simulate(
        self,
        t1_meta_df: pd.DataFrame,
        scores: dict[str, np.ndarray],
        seed: int,
    ) -> dict[str, Any]:
        """
        Simulate deterministic human triage and customer dispute resolution on one bank's T1_MarApr.

        Use: Generates per-transaction review events, daily capacity stats, and round eligibility.
        How it works:
            1. Sorts T1_MarApr rows chronologically by `(timestamp, transaction_id)`.
            2. Samples `candidate_ts = occurred_at + review_delay_hours + jitter` for flagged rows
               and routes unflagged `label == 1` rows to customer disputes (`dispute_delay_hours + jitter`).
            3. Sorts flagged rows by `(candidate_ts, occurred_at, transaction_id)` BEFORE allocating
               `max_daily_reviews` calendar-day slots so capacity spillover preserves chronological
               candidate queue order across midnight.
            4. Summarizes both target-pattern and known-fraud confirmation progressions across `R4..R8`
               and verifies strict temporal causality on every event.
        Concepts: Causal delayed confirmation, FIFO queue capacity overflow, zero future leakage.
        Places used: _fit_and_simulate_bank_feed(), test_stage4_scenarios.
        Output: Before: T1 metadata + causal scores. After: complete bank seed simulation summary.
        """
        n_rows = len(t1_meta_df)
        if any(len(scores[k]) != n_rows for k in ("fraud_probability", "mlp_flagged", "rule_flagged", "suspicious")):
            raise ValueError("Score arrays must align 1-to-1 with t1_meta_df.")

        work = t1_meta_df.copy().reset_index(drop=True)
        work["fraud_probability"] = scores["fraud_probability"]
        work["mlp_flagged"] = scores["mlp_flagged"]
        work["rule_flagged"] = scores["rule_flagged"]
        work["suspicious"] = scores["suspicious"]
        work = work.sort_values(["timestamp", "transaction_id"], kind="mergesort").reset_index(drop=True)

        rng = np.random.default_rng(int(seed))
        daily_review_counts: dict[Any, int] = defaultdict(int)
        flagged_queue: list[dict[str, Any]] = []
        events: list[dict[str, Any]] = []
        outcome_counts: dict[str, int] = defaultdict(int)
        overflow_count = 0

        for row in work.itertuples(index=False):
            occurred_at = pd.Timestamp(row.timestamp)
            is_suspicious = bool(row.suspicious)
            label_int = int(row.label)
            fraud_type = None if pd.isna(row.fraud_type) else str(row.fraud_type)
            tid = str(row.transaction_id)
            bid = str(row.bank_id)
            prob = float(row.fraud_probability)

            if is_suspicious:
                jitter_h = float(rng.uniform(*self.review_jitter_range))
                candidate_ts = occurred_at + timedelta(hours=self.review_delay_hours + jitter_h)
                if bool(row.mlp_flagged) and bool(row.rule_flagged):
                    trigger = "mlp_and_rule"
                elif bool(row.mlp_flagged):
                    trigger = "mlp_score"
                else:
                    trigger = "causal_rule"
                flagged_queue.append({
                    "candidate_ts": candidate_ts,
                    "occurred_at": occurred_at,
                    "transaction_id": tid,
                    "bank_id": bid,
                    "label_int": label_int,
                    "fraud_type": fraud_type,
                    "fraud_probability": prob,
                    "trigger": trigger,
                })
            elif label_int == 1:
                jitter_h = float(rng.uniform(*self.dispute_jitter_range))
                confirmed_at = occurred_at + timedelta(hours=self.dispute_delay_hours + jitter_h)
                flagged_at = confirmed_at - timedelta(hours=self.dispute_report_lead_hours)
                ev = self._build_verified_event(
                    transaction_id=tid,
                    bank_id=bid,
                    occurred_at=occurred_at,
                    flagged_at=flagged_at,
                    confirmed_at=confirmed_at,
                    is_suspicious=False,
                    trigger="customer_dispute",
                    fraud_probability=prob,
                    channel="CUSTOMER_DISPUTE_CHARGEBACK",
                    label_int=label_int,
                    fraud_type=fraud_type,
                )
                outcome_counts[ev["review_outcome"]] += 1
                events.append(ev)
            else:
                outcome_counts["UNFLAGGED_GENUINE"] += 1

        # Sort by candidate completion time before daily slot allocation so spillover stays FIFO across midnight
        flagged_queue.sort(key=lambda item: (item["candidate_ts"], item["occurred_at"], item["transaction_id"]))
        for item in flagged_queue:
            candidate_ts = item["candidate_ts"]
            review_day = candidate_ts.date()
            overflow_days = 0
            while daily_review_counts[review_day] >= self.max_daily_reviews:
                review_day = review_day + timedelta(days=1)
                overflow_days += 1
            daily_review_counts[review_day] += 1
            if overflow_days > 0:
                overflow_count += 1
            confirmed_at = candidate_ts + timedelta(days=overflow_days)
            ev = self._build_verified_event(
                transaction_id=item["transaction_id"],
                bank_id=item["bank_id"],
                occurred_at=item["occurred_at"],
                flagged_at=item["occurred_at"],
                confirmed_at=confirmed_at,
                is_suspicious=True,
                trigger=item["trigger"],
                fraud_probability=item["fraud_probability"],
                channel="HUMAN_TRIAGE_REVIEW",
                label_int=item["label_int"],
                fraud_type=item["fraud_type"],
            )
            outcome_counts[ev["review_outcome"]] += 1
            events.append(ev)

        events.sort(key=lambda ev: (ev["occurred_at"], ev["transaction_id"]))

        def _summarize_outcome_events(subset: list[dict[str, Any]], enforce_r4_zero: bool) -> dict[str, Any]:
            """
            Summarize triage/dispute counts, per-round `R4..R8` releases, and post-T1 holdouts.

            Use: Shared aggregation helper for both emerging target confirmations and known-fraud confirmations.
            How it works: Buckets `eligible_from_round` across `R4..R8` and `PENDING_POST_T1`, computes
                          cumulative releases and confirmation delay stats, and enforces `R4 == 0` for target events.
            Concepts: Compact reusable delayed-label release summarization.
            Places used: DelayedReviewSimulator.simulate().
            Output: Before: filtered event list. After: dict of round progressions, pending IDs, and delays.
            """
            per_round_new = {f"R{i}": 0 for i in range(4, 9)}
            pending_ids: list[str] = []
            for ev in subset:
                er = ev["eligible_from_round"]
                if er == "PENDING_POST_T1":
                    pending_ids.append(ev["transaction_id"])
                else:
                    per_round_new[er] += 1
            if enforce_r4_zero:
                assert per_round_new["R4"] == 0, f"R4 leaked {per_round_new['R4']} target confirmations!"
            per_round_cum: dict[str, int] = {}
            running = 0
            for r_idx in range(4, 9):
                rid = f"R{r_idx}"
                running += per_round_new[rid]
                per_round_cum[rid] = running
            delays = [e["delay_hours"] for e in subset]
            return {
                "triage_confirmed_count": sum(1 for e in subset if e["flagged_by_model"]),
                "dispute_confirmed_count": sum(1 for e in subset if not e["flagged_by_model"]),
                "newly_confirmed_per_round": per_round_new,
                "cumulative_eligible_per_round": per_round_cum,
                "pending_post_t1_count": len(pending_ids),
                "pending_post_t1_transaction_ids": pending_ids,
                "delay_hours": {
                    "min": round(float(min(delays)), 3) if delays else 0.0,
                    "mean": round(float(np.mean(delays)), 3) if delays else 0.0,
                    "median": round(float(np.median(delays)), 3) if delays else 0.0,
                    "max": round(float(max(delays)), 3) if delays else 0.0,
                },
            }

        target_events = [e for e in events if e["review_outcome"] in _EMERGING_OUTCOMES]
        known_events = [e for e in events if e["review_outcome"] == "CONFIRMED_KNOWN_FRAUD"]
        tgt_sum = _summarize_outcome_events(target_events, enforce_r4_zero=True)
        kn_sum = _summarize_outcome_events(known_events, enforce_r4_zero=False)

        max_day_load = max(daily_review_counts.values()) if daily_review_counts else 0
        assert max_day_load <= self.max_daily_reviews, "Daily triage capacity exceeded!"

        n_gen = int((work["label"] == 0).sum())
        n_known = int(((work["label"] == 1) & (work["fraud_type"].fillna("") != self.target_pattern)).sum())
        n_tgt = int((work["fraud_type"].fillna("") == self.target_pattern).sum())
        return {
            "seed": int(seed),
            "t1_total_tx": int(len(work)),
            "t1_genuine_tx": n_gen,
            "t1_known_fraud_tx": n_known,
            "t1_emerging_target_tx": n_tgt,
            "axis_t1_total_tx": int(len(work)),
            "axis_t1_genuine_tx": n_gen,
            "axis_t1_known_fraud_tx": n_known,
            "axis_t1_emerging_ato_tx": n_tgt,
            "total_flagged_by_model": int(work["suspicious"].sum()),
            "mlp_flagged_count": int(work["mlp_flagged"].sum()),
            "rule_flagged_count": int(work["rule_flagged"].sum()),
            "review_outcome_counts": dict(outcome_counts),
            "ato_triage_confirmed_count": tgt_sum["triage_confirmed_count"],
            "ato_dispute_confirmed_count": tgt_sum["dispute_confirmed_count"],
            "ato_newly_confirmed_per_round": tgt_sum["newly_confirmed_per_round"],
            "ato_cumulative_eligible_per_round": tgt_sum["cumulative_eligible_per_round"],
            "pending_post_t1_ato_count": tgt_sum["pending_post_t1_count"],
            "pending_post_t1_ato_transaction_ids": tgt_sum["pending_post_t1_transaction_ids"],
            "target_triage_confirmed_count": tgt_sum["triage_confirmed_count"],
            "target_dispute_confirmed_count": tgt_sum["dispute_confirmed_count"],
            "target_newly_confirmed_per_round": tgt_sum["newly_confirmed_per_round"],
            "target_cumulative_eligible_per_round": tgt_sum["cumulative_eligible_per_round"],
            "pending_post_t1_target_count": tgt_sum["pending_post_t1_count"],
            "pending_post_t1_target_transaction_ids": tgt_sum["pending_post_t1_transaction_ids"],
            "known_triage_confirmed_count": kn_sum["triage_confirmed_count"],
            "known_dispute_confirmed_count": kn_sum["dispute_confirmed_count"],
            "known_newly_confirmed_per_round": kn_sum["newly_confirmed_per_round"],
            "known_cumulative_eligible_per_round": kn_sum["cumulative_eligible_per_round"],
            "pending_post_t1_known_count": kn_sum["pending_post_t1_count"],
            "pending_post_t1_known_transaction_ids": kn_sum["pending_post_t1_transaction_ids"],
            "daily_triage_stats": {
                "max_daily_capacity": self.max_daily_reviews,
                "active_review_days": int(len(daily_review_counts)),
                "max_daily_reviews_completed": int(max_day_load),
                "mean_daily_reviews_completed": round(
                    float(np.mean(list(daily_review_counts.values()))) if daily_review_counts else 0.0, 3
                ),
                "overflow_delayed_items": int(overflow_count),
            },
            "ato_confirmation_delay_hours": tgt_sum["delay_hours"],
            "events": events,
        }


def _sanitize_recipient_feed(
    sim_res: dict[str, Any],
    co_tagged_t1_tids: set[str],
    target_pattern: str,
) -> dict[str, Any]:
    """
    Sanitize a recipient bank's simulated feed so zero target-pattern (or co-tagged) alerts leak.

    Use: Enforces `zero_recipient_target_exposure: true` on recipient confirmation feeds while
         preserving `CONFIRMED_KNOWN_FRAUD` and `FALSE_POSITIVE_REJECTED` feedback.
    How it works: Removes events matching `CONFIRMED_EMERGING_*`, `ground_truth_fraud_type == target_pattern`,
                  or `transaction_id in co_tagged_t1_tids`, zeroes exposed recipient target counters,
                  and records `quarantined_target_events_count` / `quarantined_co_tagged_events_count`.
    Concepts: Recipient silo zero-exposure sanitization post arrival scoring.
    Places used: _fit_and_simulate_bank_feed().
    Output: Before: raw bank simulation dict. After: sanitized recipient bank feed dict.
    """
    clean_events: list[dict[str, Any]] = []
    q_target = 0
    q_co_tagged = 0
    for ev in sim_res["events"]:
        tid = str(ev["transaction_id"])
        is_target_ev = (
            ev["review_outcome"] in _EMERGING_OUTCOMES
            or ev.get("ground_truth_fraud_type") == target_pattern
        )
        if is_target_ev:
            q_target += 1
            continue
        if tid in co_tagged_t1_tids:
            q_co_tagged += 1
            continue
        clean_events.append(ev)

    out_counts: dict[str, int] = defaultdict(int)
    for k, v in sim_res["review_outcome_counts"].items():
        if k == "UNFLAGGED_GENUINE":
            out_counts[k] = int(v)
    for ev in clean_events:
        out_counts[ev["review_outcome"]] += 1

    zero_rounds = {f"R{i}": 0 for i in range(4, 9)}
    zero_delay = {"min": 0.0, "mean": 0.0, "median": 0.0, "max": 0.0}
    sanitized = dict(sim_res)
    sanitized.update({
        "events": clean_events,
        "review_outcome_counts": dict(out_counts),
        "ato_triage_confirmed_count": 0,
        "ato_dispute_confirmed_count": 0,
        "ato_newly_confirmed_per_round": dict(zero_rounds),
        "ato_cumulative_eligible_per_round": dict(zero_rounds),
        "pending_post_t1_ato_count": 0,
        "pending_post_t1_ato_transaction_ids": [],
        "target_triage_confirmed_count": 0,
        "target_dispute_confirmed_count": 0,
        "target_newly_confirmed_per_round": dict(zero_rounds),
        "target_cumulative_eligible_per_round": dict(zero_rounds),
        "pending_post_t1_target_count": 0,
        "pending_post_t1_target_transaction_ids": [],
        "ato_confirmation_delay_hours": zero_delay,
        "zero_recipient_target_exposure": True,
        "quarantined_target_events_count": int(q_target),
        "quarantined_co_tagged_events_count": int(q_co_tagged),
    })
    return sanitized


def _fit_and_simulate_bank_feed(
    v2_dir: str,
    bank_id: str,
    role: str,
    scorer_banks: Sequence[str],
    target_pattern: str,
    exclude_co_tagged: bool,
    sim_cfg: dict[str, Any],
    simulator: DelayedReviewSimulator,
    scenario_seed: int,
    rng_seed: int,
    scorer_scope: str,
    shared_scorer: Optional[CausalPreEmergenceScorer] = None,
) -> tuple[dict[str, Any], CausalPreEmergenceScorer]:
    """
    Fit (or reuse) a strictly T0 pre-emergence scorer, score `bank_id` `T1_MarApr`, and simulate review feed.

    Use: Shared per-bank confirmation feed generator supporting both `"bank_local"` (`all_banks`)
         and `"federated_t0"` (`source_only`) scorer scopes cleanly without code duplication.
    How it works: Fits `CausalPreEmergenceScorer` on `scorer_banks` (`[bank_id]` when bank-local)
                  if `shared_scorer is None`, scores `bank_id`'s `T1_MarApr` 33-feature `X` matrix
                  blindly, runs `simulator.simulate`, sanitizes recipient target/co-tagged alerts
                  under `zero_recipient_target_exposure=True`, and restores canonical `seed`.
    Concepts: Bank-local causal scoring & decoupled delayed review simulation.
    Places used: run_multi_seed_review_simulation().
    Output: Before: bank & simulator config. After: `(bank_feed_dict, fitted_scorer)`.
    """
    scorer_cfg = sim_cfg["scorer_model"]
    heur_cfg = sim_cfg["causal_rule_heuristic"]
    if shared_scorer is None:
        scorer = CausalPreEmergenceScorer(
            hidden_dims=scorer_cfg["hidden_dims"],
            dropout=scorer_cfg["dropout"],
            oof_folds=scorer_cfg["oof_folds"],
            oof_epochs=scorer_cfg["oof_epochs"],
            full_epochs=scorer_cfg["full_epochs"],
            batch_size=scorer_cfg["batch_size"],
            lr=scorer_cfg["lr"],
            weight_decay=scorer_cfg["weight_decay"],
            max_pos_weight=scorer_cfg["max_pos_weight"],
            max_fpr=sim_cfg["max_fpr"],
            zscore_min=heur_cfg["standardized_zscore_min"],
        ).fit_t0_scorer(
            v2_dir=v2_dir,
            banks=scorer_banks,
            target_pattern=target_pattern,
            seed=rng_seed,
            exclude_co_tagged=exclude_co_tagged,
        )
    else:
        scorer = shared_scorer

    bx, _, bm = load_bank_split(v2_dir, bank_id, "train", include_test=False)
    t1_mask = (bm["phase"] == "T1_MarApr").to_numpy()
    t1_x_df = bx.loc[t1_mask].reset_index(drop=True)
    t1_m_df = bm.loc[t1_mask].reset_index(drop=True)

    # Scoring consumes ONLY raw 33-feature DataFrame (zero labels/metadata access)
    scores = scorer.score_features(t1_x_df)
    sim_res = simulator.simulate(t1_m_df, scores, seed=rng_seed)
    sim_res["seed"] = int(scenario_seed)
    sim_res["bank_id"] = str(bank_id)
    sim_res["role"] = str(role)
    sim_res["scorer_metadata"] = {
        "scorer_scope": str(scorer_scope),
        "scorer_banks": list(scorer_banks),
        "t0_sample_count": scorer.t0_sample_count,
        "t0_positive_count": scorer.t0_positive_count,
        "alert_threshold": round(scorer.alert_threshold, 6),
        "t0_oof_calibration": scorer.oof_calibration,
    }

    if role != "source_bank":
        co_mask = _co_tagged_mask(t1_m_df, target_pattern, exclude_co_tagged)
        co_tids = set(t1_m_df.loc[co_mask, "transaction_id"].astype(str))
        sim_res = _sanitize_recipient_feed(sim_res, co_tids, target_pattern)
    else:
        sim_res["zero_recipient_target_exposure"] = True
        sim_res["quarantined_target_events_count"] = 0
        sim_res["quarantined_co_tagged_events_count"] = 0

    return sim_res, scorer


def _serialize_bank_feeds_for_seed(
    feeds_dir: str,
    scenario_cfg: dict[str, Any],
    seed: int,
    bank_feeds: dict[str, dict[str, Any]],
    source_banks: Sequence[str],
    recipient_banks: Sequence[str],
    confirmations_mode: str,
    scorer_scope: str,
) -> dict[str, Any]:
    """
    Persist per-bank delayed confirmation JSON feeds and `feed_index_seed_{seed}.json` to disk.

    Use: Exports chronologically ordered confirmation feeds per bank for auditability and downstream
         FL clients while guaranteeing recipient target-pattern alerts stay quarantined.
    How it works: Writes `{feeds_dir}/{bank}_confirmations_seed_{seed}.json` with `confirmed_events`
                  sorted by `(confirmed_at, transaction_id)` and builds `feed_index_seed_{seed}.json`.
    Concepts: Auditable per-silo delayed-label feed serialization.
    Places used: run_multi_seed_review_simulation().
    Output: Before: simulated per-bank feed dicts. After: written JSON files and index dict.
    """
    os.makedirs(feeds_dir, exist_ok=True)
    scenario_id = str(scenario_cfg["scenario_id"])
    target_pattern = str(scenario_cfg["target_pattern"])
    index_banks: dict[str, Any] = {}

    for bank, feed_res in bank_feeds.items():
        role = str(feed_res["role"])
        confirmed_sorted = sorted(
            [
                {
                    "transaction_id": str(ev["transaction_id"]),
                    "bank_id": str(ev["bank_id"]),
                    "occurred_at": str(ev["occurred_at"]),
                    "flagged_at": str(ev["flagged_at"]),
                    "confirmed_at": str(ev["confirmed_at"]),
                    "delay_hours": float(ev["delay_hours"]),
                    "flagged_by_model": bool(ev["flagged_by_model"]),
                    "trigger_source": str(ev["trigger_source"]),
                    "pre_emergence_score": float(ev["pre_emergence_score"]),
                    "confirmation_channel": str(ev["confirmation_channel"]),
                    "review_outcome": str(ev["review_outcome"]),
                    "ground_truth_label": int(ev["ground_truth_label"]),
                    "ground_truth_fraud_type": ev["ground_truth_fraud_type"],
                    "eligible_from_round": str(ev["eligible_from_round"]),
                }
                for ev in feed_res["events"]
            ],
            key=lambda ev: (ev["confirmed_at"], ev["transaction_id"]),
        )
        if role != "source_bank":
            assert all(
                ev["review_outcome"] not in _EMERGING_OUTCOMES
                and ev["ground_truth_fraud_type"] != target_pattern
                for ev in confirmed_sorted
            ), f"Recipient feed '{bank}' leaked target_pattern events!"

        fname = f"{bank}_confirmations_seed_{int(seed)}.json"
        feed_payload = {
            "feed_version": "1.0.0",
            "scenario_id": scenario_id,
            "bank_id": bank,
            "role": role,
            "seed": int(seed),
            "target_pattern": target_pattern,
            "source_banks": list(source_banks),
            "confirmations_mode": confirmations_mode,
            "scorer_scope": scorer_scope,
            "zero_recipient_target_exposure": True,
            "quarantined_target_events_count": int(feed_res.get("quarantined_target_events_count", 0)),
            "quarantined_co_tagged_events_count": int(feed_res.get("quarantined_co_tagged_events_count", 0)),
            "scorer_metadata": feed_res["scorer_metadata"],
            "daily_triage_stats": feed_res["daily_triage_stats"],
            "confirmed_events": confirmed_sorted,
        }
        with open(os.path.join(feeds_dir, fname), "w", encoding="utf-8") as fh:
            json.dump(feed_payload, fh, indent=2)

        index_banks[bank] = {
            "role": role,
            "feed_file": fname,
            "n_confirmed_events": len(confirmed_sorted),
            "n_confirmed_known_fraud": sum(1 for e in confirmed_sorted if e["review_outcome"] == "CONFIRMED_KNOWN_FRAUD"),
            "n_confirmed_target_fraud": sum(1 for e in confirmed_sorted if e["review_outcome"] in _EMERGING_OUTCOMES),
            "n_false_positives_rejected": sum(1 for e in confirmed_sorted if e["review_outcome"] == "FALSE_POSITIVE_REJECTED"),
            "quarantined_target_events_count": int(feed_res.get("quarantined_target_events_count", 0)),
            "quarantined_co_tagged_events_count": int(feed_res.get("quarantined_co_tagged_events_count", 0)),
        }

    index_payload = {
        "feed_index_version": "1.0.0",
        "scenario_id": scenario_id,
        "seed": int(seed),
        "target_pattern": target_pattern,
        "source_banks": list(source_banks),
        "recipient_banks": list(recipient_banks),
        "confirmations_mode": confirmations_mode,
        "scorer_scope": scorer_scope,
        "zero_recipient_target_exposure": True,
        "banks": index_banks,
    }
    with open(os.path.join(feeds_dir, f"feed_index_seed_{int(seed)}.json"), "w", encoding="utf-8") as fh:
        json.dump(index_payload, fh, indent=2)
    return index_payload


def _aggregate_source_seed_summary(
    seed: int,
    source_banks: Sequence[str],
    bank_feeds: dict[str, dict[str, Any]],
    confirmations_mode: str,
    scorer_scope: str,
) -> dict[str, Any]:
    """
    Aggregate per-source-bank feed outputs into one backward-compatible seed timeline entry.

    Use: Preserves all legacy top-level timeline keys for single-source `Axis` while cleanly
         aggregating multi-source runs and attaching full `bank_feeds` across simulated banks.
    How it works: For a single source bank in `source_only` mode, preserves exact field values;
                  for multi-source or `all_banks`, sums counts across `source_banks`, merges
                  chronological source events, and attaches `bank_feeds`.
    Concepts: Schema-preserving multi-bank timeline aggregation.
    Places used: run_multi_seed_review_simulation().
    Output: Before: per-bank feeds dict. After: unified seed timeline dict.
    """
    if len(source_banks) == 1 and confirmations_mode == "source_only":
        base = dict(bank_feeds[source_banks[0]])
        base["source_banks"] = list(source_banks)
        base["confirmations_mode"] = confirmations_mode
        base["scorer_scope"] = scorer_scope
        base["bank_feeds"] = bank_feeds
        return base

    src_feeds = [bank_feeds[sb] for sb in source_banks]
    src_events = sorted(
        [ev for sf in src_feeds for ev in sf["events"]],
        key=lambda ev: (ev["occurred_at"], ev["transaction_id"]),
    )
    merged_outcomes: dict[str, int] = defaultdict(int)
    for sf in src_feeds:
        for k, v in sf["review_outcome_counts"].items():
            merged_outcomes[k] += int(v)

    per_round_new = {
        f"R{i}": sum(int(sf["target_newly_confirmed_per_round"][f"R{i}"]) for sf in src_feeds)
        for i in range(4, 9)
    }
    per_round_cum = {
        f"R{i}": sum(int(sf["target_cumulative_eligible_per_round"][f"R{i}"]) for sf in src_feeds)
        for i in range(4, 9)
    }
    pending_ids = sorted(
        tid for sf in src_feeds for tid in sf["pending_post_t1_target_transaction_ids"]
    )
    tgt_delays = [e["delay_hours"] for e in src_events if e["review_outcome"] in _EMERGING_OUTCOMES]
    n_tot = sum(int(sf["t1_total_tx"]) for sf in src_feeds)
    n_gen = sum(int(sf["t1_genuine_tx"]) for sf in src_feeds)
    n_kn = sum(int(sf["t1_known_fraud_tx"]) for sf in src_feeds)
    n_tgt = sum(int(sf["t1_emerging_target_tx"]) for sf in src_feeds)

    return {
        "seed": int(seed),
        "source_banks": list(source_banks),
        "confirmations_mode": confirmations_mode,
        "scorer_scope": scorer_scope,
        "t1_total_tx": n_tot,
        "t1_genuine_tx": n_gen,
        "t1_known_fraud_tx": n_kn,
        "t1_emerging_target_tx": n_tgt,
        "axis_t1_total_tx": n_tot,
        "axis_t1_genuine_tx": n_gen,
        "axis_t1_known_fraud_tx": n_kn,
        "axis_t1_emerging_ato_tx": n_tgt,
        "total_flagged_by_model": sum(int(sf["total_flagged_by_model"]) for sf in src_feeds),
        "mlp_flagged_count": sum(int(sf["mlp_flagged_count"]) for sf in src_feeds),
        "rule_flagged_count": sum(int(sf["rule_flagged_count"]) for sf in src_feeds),
        "review_outcome_counts": dict(merged_outcomes),
        "ato_triage_confirmed_count": sum(int(sf["target_triage_confirmed_count"]) for sf in src_feeds),
        "ato_dispute_confirmed_count": sum(int(sf["target_dispute_confirmed_count"]) for sf in src_feeds),
        "ato_newly_confirmed_per_round": per_round_new,
        "ato_cumulative_eligible_per_round": per_round_cum,
        "pending_post_t1_ato_count": len(pending_ids),
        "pending_post_t1_ato_transaction_ids": pending_ids,
        "target_triage_confirmed_count": sum(int(sf["target_triage_confirmed_count"]) for sf in src_feeds),
        "target_dispute_confirmed_count": sum(int(sf["target_dispute_confirmed_count"]) for sf in src_feeds),
        "target_newly_confirmed_per_round": per_round_new,
        "target_cumulative_eligible_per_round": per_round_cum,
        "pending_post_t1_target_count": len(pending_ids),
        "pending_post_t1_target_transaction_ids": pending_ids,
        "daily_triage_stats": {
            "max_daily_capacity": max(int(sf["daily_triage_stats"]["max_daily_capacity"]) for sf in src_feeds),
            "active_review_days": sum(int(sf["daily_triage_stats"]["active_review_days"]) for sf in src_feeds),
            "max_daily_reviews_completed": max(
                int(sf["daily_triage_stats"]["max_daily_reviews_completed"]) for sf in src_feeds
            ),
            "mean_daily_reviews_completed": round(
                float(np.mean([sf["daily_triage_stats"]["mean_daily_reviews_completed"] for sf in src_feeds])), 3
            ),
            "overflow_delayed_items": sum(int(sf["daily_triage_stats"]["overflow_delayed_items"]) for sf in src_feeds),
        },
        "ato_confirmation_delay_hours": {
            "min": round(float(min(tgt_delays)), 3) if tgt_delays else 0.0,
            "mean": round(float(np.mean(tgt_delays)), 3) if tgt_delays else 0.0,
            "median": round(float(np.median(tgt_delays)), 3) if tgt_delays else 0.0,
            "max": round(float(max(tgt_delays)), 3) if tgt_delays else 0.0,
        },
        "scorer_metadata": src_feeds[0]["scorer_metadata"],
        "bank_feeds": bank_feeds,
        "events": src_events,
    }


def run_multi_seed_review_simulation(
    v2_dir: str,
    scenario_cfg: dict[str, Any],
    round_schedule: Sequence[dict[str, Any]],
    output_json: Optional[str] = None,
    feeds_dir: Optional[str] = None,
) -> dict[str, Any]:
    """
    Execute causal T0 scoring and delayed review simulation across all configured seeds and banks.

    Use: Produces multi-seed review timelines and confirmation feeds for Stage 4 Phase 4.3,
         supporting both legacy `"source_only"` and 5-bank local `"all_banks"` modes.
    How it works: Resolves bank roles, `confirmations_mode`, `scorer_scope`, and co-tag exclusion;
                  for each seed runs `_fit_and_simulate_bank_feed` across source banks (or all 5 banks
                  in `all_banks` mode) with recipient target-alert sanitization; optionally writes
                  per-bank JSON feeds under `feeds_dir`, aggregates cross-seed stats, and saves `output_json`.
    Concepts: Multi-seed delayed-label simulation with bank-local or federated pre-emergence scoring.
    Places used: emerging.py build pipeline and Stage 4 verification checks.
    Output: Before: scenario config & round schedule. After: multi-seed simulation payload dict.
    """
    sim_cfg = scenario_cfg["review_simulator"]
    seeds = [int(s) for s in scenario_cfg["seeds"]]
    all_banks, source_banks, recipient_banks = _resolve_sim_banks(scenario_cfg)
    source_set = set(source_banks)
    target_pattern = str(scenario_cfg["target_pattern"])
    t1_end = str(scenario_cfg["split_boundaries"]["t1_end"])
    confirmations_mode = str(scenario_cfg.get("confirmations_mode", "source_only"))
    if confirmations_mode not in {"source_only", "all_banks"}:
        raise ValueError(f"Unsupported confirmations_mode '{confirmations_mode}'; expected 'source_only' or 'all_banks'.")
    scorer_scope = str(
        scenario_cfg.get("scorer_scope", "bank_local" if confirmations_mode == "all_banks" else "federated_t0")
    )
    if scorer_scope not in {"bank_local", "federated_t0"}:
        raise ValueError(f"Unsupported scorer_scope '{scorer_scope}'; expected 'bank_local' or 'federated_t0'.")
    exclude_co_tagged = bool(scenario_cfg.get("exclude_co_tagged_target_from_known", False))

    simulator = DelayedReviewSimulator(
        round_schedule=round_schedule,
        t1_end=t1_end,
        target_pattern=target_pattern,
        review_delay_hours=float(sim_cfg["review_delay_hours"]),
        dispute_delay_hours=float(sim_cfg["dispute_delay_hours"]),
        dispute_report_lead_hours=float(sim_cfg["dispute_report_lead_hours"]),
        max_daily_reviews=int(sim_cfg["max_daily_reviews"]),
        review_jitter_range=(
            float(sim_cfg["review_jitter_hours_min"]),
            float(sim_cfg["review_jitter_hours_max"]),
        ),
        dispute_jitter_range=(
            float(sim_cfg["dispute_jitter_hours_min"]),
            float(sim_cfg["dispute_jitter_hours_max"]),
        ),
        source_banks=source_banks,
    )

    sim_banks = all_banks if confirmations_mode == "all_banks" else source_banks
    per_seed: dict[str, dict[str, Any]] = {}
    feed_indices: dict[str, Any] = {}
    for seed in seeds:
        shared_scorer: Optional[CausalPreEmergenceScorer] = None
        if scorer_scope == "federated_t0":
            scorer_cfg = sim_cfg["scorer_model"]
            heur_cfg = sim_cfg["causal_rule_heuristic"]
            shared_scorer = CausalPreEmergenceScorer(
                hidden_dims=scorer_cfg["hidden_dims"],
                dropout=scorer_cfg["dropout"],
                oof_folds=scorer_cfg["oof_folds"],
                oof_epochs=scorer_cfg["oof_epochs"],
                full_epochs=scorer_cfg["full_epochs"],
                batch_size=scorer_cfg["batch_size"],
                lr=scorer_cfg["lr"],
                weight_decay=scorer_cfg["weight_decay"],
                max_pos_weight=scorer_cfg["max_pos_weight"],
                max_fpr=sim_cfg["max_fpr"],
                zscore_min=heur_cfg["standardized_zscore_min"],
            ).fit_t0_scorer(
                v2_dir=v2_dir,
                banks=all_banks,
                target_pattern=target_pattern,
                seed=seed,
                exclude_co_tagged=exclude_co_tagged,
            )

        bank_feeds: dict[str, dict[str, Any]] = {}
        for b_idx, bank in enumerate(sim_banks):
            role = "source_bank" if bank in source_set else "recipient_bank"
            scorer_banks = [bank] if scorer_scope == "bank_local" else all_banks
            rng_seed = int(seed) if (confirmations_mode == "source_only" and len(source_banks) == 1) else (int(seed) + b_idx * 1000)
            feed_res, _ = _fit_and_simulate_bank_feed(
                v2_dir=v2_dir,
                bank_id=bank,
                role=role,
                scorer_banks=scorer_banks,
                target_pattern=target_pattern,
                exclude_co_tagged=exclude_co_tagged,
                sim_cfg=sim_cfg,
                simulator=simulator,
                scenario_seed=seed,
                rng_seed=rng_seed,
                scorer_scope=scorer_scope,
                shared_scorer=shared_scorer,
            )
            bank_feeds[bank] = feed_res

        if feeds_dir is not None:
            feed_indices[str(seed)] = _serialize_bank_feeds_for_seed(
                feeds_dir=feeds_dir,
                scenario_cfg=scenario_cfg,
                seed=seed,
                bank_feeds=bank_feeds,
                source_banks=source_banks,
                recipient_banks=recipient_banks,
                confirmations_mode=confirmations_mode,
                scorer_scope=scorer_scope,
            )

        per_seed[str(seed)] = _aggregate_source_seed_summary(
            seed=seed,
            source_banks=source_banks,
            bank_feeds=bank_feeds,
            confirmations_mode=confirmations_mode,
            scorer_scope=scorer_scope,
        )

    seed_list = [per_seed[str(s)] for s in seeds]
    agg = {
        "n_seeds": len(seeds),
        "mean_total_flagged": round(float(np.mean([r["total_flagged_by_model"] for r in seed_list])), 2),
        "mean_false_positive_rejected": round(
            float(np.mean([r["review_outcome_counts"].get("FALSE_POSITIVE_REJECTED", 0) for r in seed_list])), 2
        ),
        "mean_ato_triage_confirmed": round(float(np.mean([r["ato_triage_confirmed_count"] for r in seed_list])), 2),
        "mean_ato_dispute_confirmed": round(float(np.mean([r["ato_dispute_confirmed_count"] for r in seed_list])), 2),
        "mean_pending_post_t1_ato": round(float(np.mean([r["pending_post_t1_ato_count"] for r in seed_list])), 2),
        "mean_ato_cumulative_per_round": {
            f"R{i}": round(
                float(np.mean([r["ato_cumulative_eligible_per_round"][f"R{i}"] for r in seed_list])), 2
            )
            for i in range(4, 9)
        },
        "mean_ato_delay_hours": round(
            float(np.mean([r["ato_confirmation_delay_hours"]["mean"] for r in seed_list])), 3
        ),
    }

    payload: dict[str, Any] = {
        "timeline_version": "2.0.0" if confirmations_mode == "all_banks" or len(source_banks) > 1 else "1.0.0",
        "scenario_id": scenario_cfg["scenario_id"],
        "target_pattern": target_pattern,
        "source_bank": source_banks[0],
        "source_banks": list(source_banks),
        "recipient_banks": list(recipient_banks),
        "confirmations_mode": confirmations_mode,
        "scorer_scope": scorer_scope,
        "exclude_co_tagged_target_from_known": exclude_co_tagged,
        "val_split_touched": False,
        "test_split_touched": False,
        "seeds": seeds,
        "canonical_seed": int(scenario_cfg["canonical_seed"]),
        "round_schedule": list(round_schedule),
        "multi_seed_aggregate": agg,
        "per_seed": per_seed,
    }
    if feeds_dir is not None:
        payload["feeds_dir"] = feeds_dir
        payload["feed_indices"] = feed_indices

    if output_json is not None:
        parent = os.path.dirname(os.path.abspath(output_json))
        if parent:
            os.makedirs(parent, exist_ok=True)
        with open(output_json, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2)

    return payload
