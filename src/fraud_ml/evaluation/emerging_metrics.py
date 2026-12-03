"""
emerging_metrics.py — Stage 4-5 emerging-fraud cross-bank transfer and adaptation metrics.

What this file does:
    Provides Stage 4 Phase 4.4 evaluation metrics measuring emerging-pattern detection
    (`possible_account_takeover` from `Axis` to recipient banks), cross-bank transfer gain,
    catastrophic forgetting of known patterns, confirmation/adaptation delay across FL rounds,
    and unified Stage 4 arm comparison table normalization.

Overall design:
    Pure NumPy/pandas/scikit-learn utilities that build directly on Stage 3's
    `evaluate_binary_predictions`, `compute_per_pattern_recall`, and `recall_at_fpr` in
    `src.fraud_ml.evaluation.metrics`. Strictly returns JSON-serializable native Python types
    with defensive guards for missing patterns, zero positives, missing bank keys, and
    unachieved adaptation thresholds.

Elements:
    Constants: EMERGING_PATTERN, KNOWN_PATTERNS, SOURCE_BANK, RECIPIENT_BANKS
    Public functions:
        evaluate_scope_with_patterns(...) -> dict
        compute_cross_bank_transfer_summary(...) -> dict
        compute_adaptation_delay(...) -> dict
        build_stage4_comparison_table(...) -> list[dict]

Final output:
    JSON-serializable per-scope dicts, cross-bank transfer summaries, round adaptation traces,
    and normalized arm comparison rows for Stage 4-5 reporting and Person 2 FL integration.
"""

from typing import Any, Iterable, Optional, Union

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from src.fraud_ml.evaluation.metrics import (
    compute_per_pattern_recall,
    evaluate_binary_predictions,
    recall_at_fpr,
)

EMERGING_PATTERN: str = "possible_account_takeover"
KNOWN_PATTERNS: tuple[str, ...] = (
    "abnormal_spending",
    "rapid_burst",
    "fan_out",
    "fan_in",
    "possible_mule_network",
)
SOURCE_BANK: str = "Axis"
RECIPIENT_BANKS: tuple[str, ...] = ("HDFC", "ICICI", "Kotak", "SBI")

_FORGETTING_DELTA_LIMIT: float = -0.05
_CANONICAL_STAGE4_ARMS: tuple[str, ...] = (
    "recipient_local_only_before",
    "fedavg_before",
    "fedavg_after",
    "ckks_fedavg_after",
    "centralized_non_private_ref",
)
_DEFAULT_PRIVACY_SCOPES: dict[str, str] = {
    "recipient_local_only_before": "BANK-LOCAL SILO (NO COLLABORATION)",
    "fedavg_before": "FEDERATED PLAINTEXT (PRE-EMERGENCE)",
    "fedavg_after": "FEDERATED PLAINTEXT (POST-RELEASE)",
    "ckks_fedavg_after": "FEDERATED CKKS ENCRYPTED (POST-RELEASE)",
    "centralized_non_private_ref": "NON-PRIVATE POOLED REFERENCE",
}
_TABLE_COLUMNS: tuple[str, ...] = (
    "arm_name",
    "privacy_scope",
    "source_emerging_recall",
    "mean_recipient_emerging_recall",
    "worst_recipient_emerging_recall",
    "mean_recipient_transfer_gain",
    "mean_recipient_known_macro_recall",
    "mean_recipient_ap",
    "mean_recipient_fpr",
)


def _subset_vs_genuine_ranking(
    y_prob: np.ndarray,
    neg_mask: np.ndarray,
    pos_mask: np.ndarray,
    fpr_budget: float = 0.02,
) -> tuple[float, float]:
    """
    Compute Average Precision and Recall@FPR for a target fraud subset against genuine rows.

    Use: Scores emerging-pattern or known-pattern fraud rows strictly against genuine (`label == 0`)
         transactions without letting unrelated fraud patterns distort the precision-recall curve.
    How it works: Extracts probabilities under `neg_mask` (label 0) and `pos_mask` (target subset),
                  returns `(0.0, 0.0)` cleanly if either side is empty, and evaluates sklearn AP
                  plus `recall_at_fpr(..., fpr_budget)`.
    Concepts: Subset-vs-genuine AUPRC and fixed false-positive-rate operating recall.
    Places used: evaluate_scope_with_patterns().
    Output: Before: probability array and boolean masks. After: `(ap, recall_at_fpr)` float tuple.
    """
    n_neg = int(neg_mask.sum())
    n_pos = int(pos_mask.sum())
    if n_neg == 0 or n_pos == 0:
        return 0.0, 0.0
    sub_y = np.concatenate([np.zeros(n_neg, dtype=np.int64), np.ones(n_pos, dtype=np.int64)])
    sub_p = np.concatenate([y_prob[neg_mask], y_prob[pos_mask]])
    ap = float(average_precision_score(sub_y, sub_p))
    r_at_fpr = float(recall_at_fpr(sub_y, sub_p, float(fpr_budget))["recall"])
    return ap, r_at_fpr


def _extract_scope_scalars(scope_dict: dict[str, Any]) -> dict[str, float]:
    """
    Extract flat numeric summary metrics from an `evaluate_scope_with_patterns` result dict.

    Use: Shared extractor eliminating duplication between transfer summaries and comparison tables.
    How it works: Safely reads nested `overall`, `emerging`, and `known` sub-dicts with `0.0` defaults.
    Concepts: Normalized scalar projection over structured evaluation dictionaries.
    Places used: compute_cross_bank_transfer_summary(), _extract_round_recalls(),
                 _normalize_arm_entry().
    Output: Before: nested scope evaluation dict. After: flat float metric dict.
    """
    overall = scope_dict.get("overall", {})
    emerging = scope_dict.get("emerging", {})
    known = scope_dict.get("known", {})
    return {
        "emerging_recall": float(emerging.get("recall_at_op", 0.0)),
        "emerging_ap": float(emerging.get("emerging_ap", 0.0)),
        "emerging_recall_at_2pct_fpr": float(emerging.get("emerging_recall_at_2pct_fpr", 0.0)),
        "known_macro_recall": float(known.get("known_macro_recall", 0.0)),
        "known_micro_recall": float(known.get("known_micro_recall", 0.0)),
        "known_ap": float(known.get("known_ap", 0.0)),
        "overall_ap": float(overall.get("average_precision", 0.0)),
        "fpr": float(overall.get("fpr", 0.0)),
    }


def evaluate_scope_with_patterns(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    meta_df: pd.DataFrame,
    threshold: float = 0.5,
    target_pattern: str = EMERGING_PATTERN,
    known_patterns: Iterable[str] = KNOWN_PATTERNS,
    fpr_targets: Iterable[float] = (0.01, 0.02, 0.05),
) -> dict[str, Any]:
    """
    Evaluate overall, per-pattern, emerging-pattern, and known-pattern metrics for one bank or split.

    Use: Primary Stage 4-5 evaluation function capturing emerging detection alongside known-fraud
         retention and overall false-alert control at a fixed validation-calibrated operating threshold.
    How it works: Validates aligned finite inputs, delegates overall and per-pattern metrics to Stage 3
                  `evaluate_binary_predictions` and `compute_per_pattern_recall` (always overriding
                  `label` with `y_true` on a shallow copy so metadata label mismatches cannot desync
                  metrics), isolates emerging positives vs genuine (`label == 0`) for `emerging_ap`
                  and `emerging_recall_at_2pct_fpr`, and aggregates micro/macro recall (over present
                  patterns) and AP for `known_patterns`.
    Concepts: Stratified emerging-vs-known evaluation, subset-vs-genuine AUPRC, macro vs micro recall.
    Places used: Stage 4 FL round evaluators, Stage 5 comparison scripts, Person 2 FL client eval.
    Output: Before: ground-truth labels, probabilities, metadata, threshold. After: JSON-safe dict.
    """
    y_t = np.asarray(y_true, dtype=np.int64).reshape(-1)
    y_p = np.asarray(y_prob, dtype=np.float64).reshape(-1)
    if y_t.shape[0] != y_p.shape[0] or len(meta_df) != y_t.shape[0]:
        raise ValueError(
            f"Length mismatch: y_true={y_t.shape[0]}, y_prob={y_p.shape[0]}, meta_df={len(meta_df)}."
        )
    if y_p.size > 0 and not np.all(np.isfinite(y_p)):
        raise ValueError("y_prob contains NaN or Inf values.")

    thr = float(threshold)
    if y_t.size == 0:
        overall = {
            "n_samples": 0,
            "n_positives": 0,
            "prevalence": 0.0,
            "average_precision": 0.0,
            "roc_auc": 0.0,
            "threshold": thr,
            "precision": 0.0,
            "recall": 0.0,
            "f1": 0.0,
            "fpr": 0.0,
            "tp": 0,
            "fp": 0,
            "fn": 0,
            "tn": 0,
            "recall_at_fpr": {
                f"{float(t):.2f}": {"recall": 0.0, "actual_fpr": 0.0, "threshold": 1.0}
                for t in fpr_targets
            },
        }
    else:
        overall = evaluate_binary_predictions(y_t, y_p, threshold=thr, fpr_targets=fpr_targets)

    meta_for_pat = meta_df.copy(deep=False)
    meta_for_pat["label"] = y_t
    per_pattern = compute_per_pattern_recall(y_p, meta_for_pat, threshold=thr)

    if "fraud_type" in meta_df.columns and len(meta_df) > 0:
        fraud_series = meta_df["fraud_type"].astype(object).where(meta_df["fraud_type"].notna(), "")
        fraud_arr = fraud_series.astype(str).to_numpy()
    else:
        fraud_arr = np.full(len(y_t), "", dtype=object)

    neg_mask = y_t == 0
    pos_mask = y_t == 1

    target_pat = str(target_pattern)
    emg_mask = pos_mask & (fraud_arr == target_pat)
    emg_count = int(emg_mask.sum())
    emg_detected = int((y_p[emg_mask] >= thr).sum()) if emg_count > 0 else 0
    emg_ap, emg_r2 = _subset_vs_genuine_ranking(y_p, neg_mask, emg_mask, fpr_budget=0.02)

    known_list = tuple(dict.fromkeys(str(p) for p in known_patterns))
    known_per_pattern: dict[str, dict[str, Any]] = {}
    present_recalls: list[float] = []
    for pat in known_list:
        if pat in per_pattern:
            entry = dict(per_pattern[pat])
        else:
            pat_mask = pos_mask & (fraud_arr == pat)
            cnt = int(pat_mask.sum())
            hits = int((y_p[pat_mask] >= thr).sum()) if cnt > 0 else 0
            entry = {
                "count": cnt,
                "detected": hits,
                "recall": float(hits / cnt) if cnt > 0 else 0.0,
                "mean_prob": float(y_p[pat_mask].mean()) if cnt > 0 else 0.0,
            }
        known_per_pattern[pat] = entry
        if entry["count"] > 0:
            present_recalls.append(float(entry["recall"]))

    known_mask = pos_mask & np.isin(fraud_arr, known_list) if known_list else np.zeros(len(y_t), dtype=bool)
    known_total_count = int(known_mask.sum())
    known_total_detected = int((y_p[known_mask] >= thr).sum()) if known_total_count > 0 else 0
    known_ap, _ = _subset_vs_genuine_ranking(y_p, neg_mask, known_mask, fpr_budget=0.02)

    return {
        "target_pattern": target_pat,
        "threshold": thr,
        "overall": overall,
        "per_pattern": per_pattern,
        "emerging": {
            "target_pattern": target_pat,
            "count": emg_count,
            "detected": emg_detected,
            "recall_at_op": float(emg_detected / emg_count) if emg_count > 0 else 0.0,
            "mean_prob": float(y_p[emg_mask].mean()) if emg_count > 0 else 0.0,
            "emerging_ap": emg_ap,
            "emerging_recall_at_2pct_fpr": emg_r2,
        },
        "known": {
            "per_pattern": known_per_pattern,
            "known_total_count": known_total_count,
            "known_total_detected": known_total_detected,
            "known_micro_recall": float(known_total_detected / known_total_count) if known_total_count > 0 else 0.0,
            "known_macro_recall": float(np.mean(present_recalls)) if present_recalls else 0.0,
            "known_ap": known_ap,
            "n_present_known_patterns": int(len(present_recalls)),
        },
    }


def _normalize_source_list(source_bank: Union[str, Iterable[str]]) -> tuple[str, ...]:
    """
    Normalize single or multiple source-bank identifiers into a deduplicated ordered tuple.

    Use: Lets `compute_cross_bank_transfer_summary` and `build_stage4_comparison_table` support
         both single-source strings (`'Axis'`), comma strings (`'SBI,HDFC'`), and bank sequences.
    How it works: Splits strings on commas or iterates sequence elements, strips whitespace, and
                  deduplicates preserving order while falling back to `(SOURCE_BANK,)` if empty.
    Concepts: Backwards-compatible single/multi-source parameter normalization.
    Places used: emerging_metrics.py (compute_cross_bank_transfer_summary, _normalize_arm_entry,
                 build_stage4_comparison_table).
    Output: Before: string or iterable of bank names. After: ordered tuple of bank strings.
    """
    if isinstance(source_bank, str):
        items = [part.strip() for part in source_bank.split(",") if part.strip()]
    else:
        items = [str(part).strip() for part in source_bank if str(part).strip()]
    dedup = tuple(dict.fromkeys(items))
    return dedup if dedup else (SOURCE_BANK,)


def compute_cross_bank_transfer_summary(
    before_by_bank: dict[str, dict[str, Any]],
    after_by_bank: dict[str, dict[str, Any]],
    source_bank: Union[str, Iterable[str]] = SOURCE_BANK,
    recipient_banks: Iterable[str] = RECIPIENT_BANKS,
) -> dict[str, Any]:
    """
    Quantify cross-bank emerging transfer gain, worst-bank performance, and known-pattern retention.

    Use: Compares per-bank evaluations before and after federated collaboration to test whether
         zero-exposure recipient banks gain emerging-pattern detection without forgetting known fraud.
    How it works: Extracts scalar metrics per shared recipient bank, computes per-bank deltas and
                  forgetting flags (`known_retention_macro_delta < -0.05`), aggregates mean and
                  worst-recipient statistics, and summarizes single or multi-source bank pre/post
                  shifts cleanly even when bank keys are partially missing.
    Concepts: Cross-bank transfer gain, worst-case silo equity, catastrophic forgetting audit.
    Places used: Stage 4 FL comparison pipelines, Stage 5 evaluation tables.
    Output: Before: `before_by_bank` and `after_by_bank` dicts. After: structured summary dict.
    """
    rec_requested = [str(b) for b in recipient_banks]
    per_recipient: dict[str, dict[str, Any]] = {}
    missing_recipients: list[str] = []

    for bank in rec_requested:
        if bank not in before_by_bank or bank not in after_by_bank:
            missing_recipients.append(bank)
            continue
        b_m = _extract_scope_scalars(before_by_bank[bank])
        a_m = _extract_scope_scalars(after_by_bank[bank])
        macro_delta = float(a_m["known_macro_recall"] - b_m["known_macro_recall"])
        micro_delta = float(a_m["known_micro_recall"] - b_m["known_micro_recall"])
        per_recipient[bank] = {
            "emerging_recall_before": b_m["emerging_recall"],
            "emerging_recall_after": a_m["emerging_recall"],
            "transfer_gain_recall": float(a_m["emerging_recall"] - b_m["emerging_recall"]),
            "emerging_ap_before": b_m["emerging_ap"],
            "emerging_ap_after": a_m["emerging_ap"],
            "transfer_gain_ap": float(a_m["emerging_ap"] - b_m["emerging_ap"]),
            "known_macro_recall_before": b_m["known_macro_recall"],
            "known_macro_recall_after": a_m["known_macro_recall"],
            "known_retention_macro_delta": macro_delta,
            "known_micro_recall_delta": micro_delta,
            "forgetting_detected": bool(round(macro_delta, 12) < _FORGETTING_DELTA_LIMIT),
            "overall_ap_before": b_m["overall_ap"],
            "overall_ap_after": a_m["overall_ap"],
            "fpr_before": b_m["fpr"],
            "fpr_after": a_m["fpr"],
        }

    eval_banks = list(per_recipient.keys())
    if eval_banks:
        mean_emg_before = float(np.mean([per_recipient[b]["emerging_recall_before"] for b in eval_banks]))
        mean_emg_after = float(np.mean([per_recipient[b]["emerging_recall_after"] for b in eval_banks]))
        mean_gain = float(np.mean([per_recipient[b]["transfer_gain_recall"] for b in eval_banks]))
        worst_before = float(min(per_recipient[b]["emerging_recall_before"] for b in eval_banks))
        worst_bank_after = min(eval_banks, key=lambda b: per_recipient[b]["emerging_recall_after"])
        worst_after = float(per_recipient[worst_bank_after]["emerging_recall_after"])
        mean_known_delta = float(np.mean([per_recipient[b]["known_retention_macro_delta"] for b in eval_banks]))
        worst_known_delta = float(min(per_recipient[b]["known_retention_macro_delta"] for b in eval_banks))
        mean_ap_before = float(np.mean([per_recipient[b]["overall_ap_before"] for b in eval_banks]))
        mean_ap_after = float(np.mean([per_recipient[b]["overall_ap_after"] for b in eval_banks]))
        mean_fpr_before = float(np.mean([per_recipient[b]["fpr_before"] for b in eval_banks]))
        mean_fpr_after = float(np.mean([per_recipient[b]["fpr_after"] for b in eval_banks]))
        mean_emg_ap_before = float(np.mean([per_recipient[b]["emerging_ap_before"] for b in eval_banks]))
        mean_emg_ap_after = float(np.mean([per_recipient[b]["emerging_ap_after"] for b in eval_banks]))
        mean_known_macro_before = float(np.mean([per_recipient[b]["known_macro_recall_before"] for b in eval_banks]))
        mean_known_macro_after = float(np.mean([per_recipient[b]["known_macro_recall_after"] for b in eval_banks]))
        any_forgetting = bool(any(per_recipient[b]["forgetting_detected"] for b in eval_banks))
    else:
        mean_emg_before = mean_emg_after = mean_gain = 0.0
        worst_before = worst_after = 0.0
        worst_bank_after = None
        mean_known_delta = worst_known_delta = 0.0
        mean_ap_before = mean_ap_after = mean_fpr_before = mean_fpr_after = 0.0
        mean_emg_ap_before = mean_emg_ap_after = 0.0
        mean_known_macro_before = mean_known_macro_after = 0.0
        any_forgetting = False

    src_tuple = _normalize_source_list(source_bank)
    src_key = src_tuple[0] if len(src_tuple) == 1 else ",".join(src_tuple)
    per_source_bank: dict[str, dict[str, Any]] = {}
    for sb in src_tuple:
        if sb in before_by_bank and sb in after_by_bank:
            sb_b = _extract_scope_scalars(before_by_bank[sb])
            sb_a = _extract_scope_scalars(after_by_bank[sb])
            per_source_bank[sb] = {
                "before": sb_b,
                "after": sb_a,
                "emerging_gain": float(sb_a["emerging_recall"] - sb_b["emerging_recall"]),
                "known_retention_delta": float(sb_a["known_macro_recall"] - sb_b["known_macro_recall"]),
            }
    both_src = len(per_source_bank) > 0
    if len(per_source_bank) == 1:
        only = next(iter(per_source_bank.values()))
        src_before = only["before"]
        src_after = only["after"]
        src_emg_gain = only["emerging_gain"]
        src_known_delta = only["known_retention_delta"]
    elif per_source_bank:
        scalar_keys = list(next(iter(per_source_bank.values()))["before"].keys())
        src_before = {
            k: float(np.mean([v["before"][k] for v in per_source_bank.values()]))
            for k in scalar_keys
        }
        src_after = {
            k: float(np.mean([v["after"][k] for v in per_source_bank.values()]))
            for k in scalar_keys
        }
        src_emg_gain = float(np.mean([v["emerging_gain"] for v in per_source_bank.values()]))
        src_known_delta = float(np.mean([v["known_retention_delta"] for v in per_source_bank.values()]))
    else:
        src_before = None
        src_after = None
        src_emg_gain = 0.0
        src_known_delta = 0.0

    source_bank_summary = {
        "bank_id": src_key,
        "source_banks": list(src_tuple),
        "present": bool(both_src),
        "before": src_before,
        "after": src_after,
        "emerging_gain": src_emg_gain,
        "known_retention_delta": src_known_delta,
        "per_source_bank": per_source_bank,
    }

    return {
        "source_bank": src_key,
        "source_banks": list(src_tuple),
        "recipient_banks_requested": rec_requested,
        "recipient_banks_evaluated": eval_banks,
        "missing_recipient_banks": missing_recipients,
        "per_recipient_bank": per_recipient,
        "source_bank_summary": source_bank_summary,
        "mean_recipient_emerging_recall_before": mean_emg_before,
        "mean_recipient_emerging_recall_after": mean_emg_after,
        "mean_recipient_transfer_gain": mean_gain,
        "worst_recipient_emerging_recall_before": worst_before,
        "worst_recipient_emerging_recall_after": worst_after,
        "worst_recipient_bank_after": worst_bank_after,
        "mean_recipient_known_retention_delta": mean_known_delta,
        "worst_recipient_known_retention_delta": worst_known_delta,
        "mean_recipient_ap_before": mean_ap_before,
        "mean_recipient_ap_after": mean_ap_after,
        "mean_recipient_fpr_before": mean_fpr_before,
        "mean_recipient_fpr_after": mean_fpr_after,
        "mean_recipient_emerging_ap_before": mean_emg_ap_before,
        "mean_recipient_emerging_ap_after": mean_emg_ap_after,
        "mean_recipient_transfer_gain_ap": float(mean_emg_ap_after - mean_emg_ap_before),
        "mean_recipient_known_macro_recall_before": mean_known_macro_before,
        "mean_recipient_known_macro_recall_after": mean_known_macro_after,
        "any_forgetting_detected": any_forgetting,
    }


def _extract_round_recalls(entry: dict[str, Any], recipient_banks: tuple[str, ...]) -> tuple[float, float]:
    """
    Read `(mean_recipient_emerging_recall, worst_recipient_emerging_recall)` from one round trace item.

    Use: Supports both pre-aggregated round milestone dicts and raw per-bank round evaluation dicts.
    How it works: Reads `mean_recipient_emerging_recall` directly when provided, otherwise aggregates
                  over `recipient_banks` inside `by_bank` / `per_bank` / `banks` or `transfer_summary`.
    Concepts: Uniform round-milestone normalization across heterogeneous FL logging shapes.
    Places used: compute_adaptation_delay().
    Output: Before: single round dict. After: `(mean_recall, worst_recall)` float tuple.
    """
    if "mean_recipient_emerging_recall" in entry:
        mean_val = float(entry["mean_recipient_emerging_recall"])
        worst_val = float(entry.get("worst_recipient_emerging_recall", mean_val))
        return mean_val, worst_val

    bank_map: Optional[dict[str, Any]] = None
    for key in ("by_bank", "per_bank", "banks"):
        if isinstance(entry.get(key), dict):
            bank_map = entry[key]
            break
    if bank_map is None and any(b in entry for b in recipient_banks):
        bank_map = entry

    if bank_map is not None:
        vals = [_extract_scope_scalars(bank_map[b])["emerging_recall"] for b in recipient_banks if b in bank_map]
        if vals:
            return float(np.mean(vals)), float(min(vals))

    if isinstance(entry.get("transfer_summary"), dict):
        ts = entry["transfer_summary"]
        mean_val = float(ts.get("mean_recipient_emerging_recall_after", 0.0))
        worst_val = float(ts.get("worst_recipient_emerging_recall_after", mean_val))
        return mean_val, worst_val

    return 0.0, 0.0


def compute_adaptation_delay(
    round_trace: list[dict[str, Any]],
    occurrence_round: str = "R4",
    release_round: str = "R5",
    threshold_gain: float = 0.05,
    recipient_banks: Iterable[str] = RECIPIENT_BANKS,
) -> dict[str, Any]:
    """
    Compute confirmation lag, post-release rounds to gain, total delay, and peak transfer metrics.

    Use: Measures how rapidly federated collaboration transfers an emerging pattern to recipient
         banks after occurrence (`occurrence_round`) and delayed reviewer release (`release_round`).
    How it works: Locates `occurrence_round` and `release_round` in `round_trace`, selects the
                  pre-emergence baseline (`R3` before occurrence or nearest prior round), identifies
                  the first round `>= release_round` exceeding `pre_emergence_recall + threshold_gain`,
                  and records peak post-release recall/gain (returning `None` cleanly if unachieved).
    Concepts: Delayed-label adaptation lag decomposition (`total = confirmation_lag + post_release`).
    Places used: Stage 4 round-by-round evaluation and Stage 5 adaptation-curve plots.
    Output: Before: ordered list of round milestone dicts. After: adaptation-delay summary dict.
    """
    occ_id = str(occurrence_round)
    rel_id = str(release_round)
    thr_gain = float(threshold_gain)
    if not round_trace:
        return {
            "occurrence_round": occ_id,
            "release_round": rel_id,
            "threshold_gain": thr_gain,
            "baseline_round_id": None,
            "pre_emergence_recall": 0.0,
            "confirmation_lag_rounds": None,
            "first_gain_round": None,
            "post_release_rounds_to_gain": None,
            "total_adaptation_delay_rounds": None,
            "peak_transfer_round": None,
            "peak_mean_recipient_emerging_recall": 0.0,
            "peak_transfer_gain": 0.0,
            "achieved": False,
            "per_round_trajectory": [],
        }

    rec_tuple = tuple(str(b) for b in recipient_banks)
    round_ids = [str(item.get("round_id", f"round_{idx}")) for idx, item in enumerate(round_trace)]
    parsed = [_extract_round_recalls(item, rec_tuple) for item in round_trace]
    mean_recalls = [p[0] for p in parsed]
    worst_recalls = [p[1] for p in parsed]

    occ_idx = round_ids.index(occ_id) if occ_id in round_ids else None
    rel_idx = round_ids.index(rel_id) if rel_id in round_ids else None
    confirmation_lag = int(rel_idx - occ_idx) if (occ_idx is not None and rel_idx is not None) else None

    if occ_idx is not None and occ_idx > 0:
        pre_slice = round_ids[:occ_idx]
        base_idx = pre_slice.index("R3") if "R3" in pre_slice else (occ_idx - 1)
    elif rel_idx is not None and rel_idx > 0:
        pre_slice = round_ids[:rel_idx]
        base_idx = pre_slice.index("R3") if "R3" in pre_slice else (rel_idx - 1)
    else:
        base_idx = 0

    pre_emergence_recall = float(mean_recalls[base_idx])
    first_gain_round: Optional[str] = None
    post_release_rounds_to_gain: Optional[int] = None
    total_adaptation_delay_rounds: Optional[int] = None

    if rel_idx is not None:
        for idx in range(rel_idx, len(round_trace)):
            if (mean_recalls[idx] - pre_emergence_recall) >= thr_gain - 1e-12:
                first_gain_round = round_ids[idx]
                post_release_rounds_to_gain = int(idx - rel_idx)
                if occ_idx is not None:
                    total_adaptation_delay_rounds = int(idx - occ_idx)
                break

    search_range = range(rel_idx, len(round_trace)) if rel_idx is not None else range(len(round_trace))
    peak_idx = max(search_range, key=lambda idx: (mean_recalls[idx], -idx))
    peak_recall = float(mean_recalls[peak_idx])

    trajectory = [
        {
            "round_id": round_ids[i],
            "mean_recipient_emerging_recall": float(mean_recalls[i]),
            "worst_recipient_emerging_recall": float(worst_recalls[i]),
            "gain_vs_pre_emergence": float(mean_recalls[i] - pre_emergence_recall),
        }
        for i in range(len(round_trace))
    ]

    return {
        "occurrence_round": occ_id,
        "release_round": rel_id,
        "threshold_gain": thr_gain,
        "baseline_round_id": round_ids[base_idx],
        "pre_emergence_recall": pre_emergence_recall,
        "confirmation_lag_rounds": confirmation_lag,
        "first_gain_round": first_gain_round,
        "post_release_rounds_to_gain": post_release_rounds_to_gain,
        "total_adaptation_delay_rounds": total_adaptation_delay_rounds,
        "peak_transfer_round": round_ids[peak_idx],
        "peak_mean_recipient_emerging_recall": peak_recall,
        "peak_transfer_gain": float(peak_recall - pre_emergence_recall),
        "achieved": first_gain_round is not None,
        "per_round_trajectory": trajectory,
    }


def _normalize_arm_entry(
    arm_key: str,
    arm_val: Any,
    source_bank: Union[str, Iterable[str]],
    recipient_banks: tuple[str, ...],
) -> dict[str, Any]:
    """
    Convert one heterogeneous Stage 4 arm payload into the canonical comparison row schema.

    Use: Normalizes flat rows, transfer summaries, per-bank eval dicts, or single pooled scope
         dicts into identical column keys for `build_stage4_comparison_table`.
    How it works: Inspects payload keys to distinguish flat dicts, `compute_cross_bank_transfer_summary`
                  outputs, wrapper dicts (`by_bank`, `per_bank`, `banks`, `metrics_by_bank`, `metrics`),
                  per-bank maps, or single pooled `evaluate_scope_with_patterns` dicts, extracting
                  source/recipient averages and worst-bank scores.
    Concepts: Polymorphic adapter pattern for heterogeneous experimental result payloads.
    Places used: build_stage4_comparison_table().
    Output: Before: arm key and raw arm dict. After: normalized 9-column row dict.
    """
    if not isinstance(arm_val, dict):
        raise TypeError(f"Arm '{arm_key}' must be a dict, got {type(arm_val).__name__}.")

    arm_name = str(arm_val.get("arm_name", arm_key))
    privacy_scope = str(arm_val.get("privacy_scope", _DEFAULT_PRIVACY_SCOPES.get(arm_key, "CUSTOM")))

    if "transfer_summary" in arm_val and isinstance(arm_val["transfer_summary"], dict):
        merged = dict(arm_val["transfer_summary"])
        merged["arm_name"] = arm_name
        merged["privacy_scope"] = privacy_scope
        if "phase" in arm_val:
            merged["phase"] = arm_val["phase"]
        return _normalize_arm_entry(arm_key, merged, source_bank, recipient_banks)

    if "mean_recipient_emerging_recall" in arm_val and "per_recipient_bank" not in arm_val:
        src_val = arm_val.get("source_emerging_recall")
        gain_val = arm_val.get("mean_recipient_transfer_gain")
        return {
            "arm_name": arm_name,
            "privacy_scope": privacy_scope,
            "source_emerging_recall": float(src_val) if src_val is not None else None,
            "mean_recipient_emerging_recall": float(arm_val["mean_recipient_emerging_recall"]),
            "worst_recipient_emerging_recall": float(arm_val.get("worst_recipient_emerging_recall", arm_val["mean_recipient_emerging_recall"])),
            "mean_recipient_transfer_gain": float(gain_val) if gain_val is not None else None,
            "mean_recipient_known_macro_recall": float(arm_val.get("mean_recipient_known_macro_recall", 0.0)),
            "mean_recipient_ap": float(arm_val.get("mean_recipient_ap", 0.0)),
            "mean_recipient_fpr": float(arm_val.get("mean_recipient_fpr", 0.0)),
        }

    if "per_recipient_bank" in arm_val:
        is_before = str(arm_val.get("phase", "")).lower() == "before" or arm_key.lower().endswith("_before")
        suffix = "before" if is_before else "after"
        src_blk = (arm_val.get("source_bank_summary") or {}).get(suffix)
        src_val = float(src_blk["emerging_recall"]) if isinstance(src_blk, dict) and "emerging_recall" in src_blk else None
        per_rec = arm_val.get("per_recipient_bank", {})
        known_key = f"mean_recipient_known_macro_recall_{suffix}"
        if known_key in arm_val:
            mean_known = float(arm_val[known_key])
        elif per_rec:
            mean_known = float(np.mean([v[f"known_macro_recall_{suffix}"] for v in per_rec.values()]))
        else:
            mean_known = 0.0
        gain = 0.0 if is_before else float(arm_val.get("mean_recipient_transfer_gain", 0.0))
        return {
            "arm_name": arm_name,
            "privacy_scope": privacy_scope,
            "source_emerging_recall": src_val,
            "mean_recipient_emerging_recall": float(arm_val.get(f"mean_recipient_emerging_recall_{suffix}", 0.0)),
            "worst_recipient_emerging_recall": float(arm_val.get(f"worst_recipient_emerging_recall_{suffix}", 0.0)),
            "mean_recipient_transfer_gain": gain,
            "mean_recipient_known_macro_recall": mean_known,
            "mean_recipient_ap": float(arm_val.get(f"mean_recipient_ap_{suffix}", 0.0)),
            "mean_recipient_fpr": float(arm_val.get(f"mean_recipient_fpr_{suffix}", 0.0)),
        }

    if {"overall", "emerging", "known"}.issubset(arm_val.keys()):
        sc = _extract_scope_scalars(arm_val)
        return {
            "arm_name": arm_name,
            "privacy_scope": privacy_scope,
            "source_emerging_recall": sc["emerging_recall"],
            "mean_recipient_emerging_recall": sc["emerging_recall"],
            "worst_recipient_emerging_recall": sc["emerging_recall"],
            "mean_recipient_transfer_gain": None,
            "mean_recipient_known_macro_recall": sc["known_macro_recall"],
            "mean_recipient_ap": sc["overall_ap"],
            "mean_recipient_fpr": sc["fpr"],
        }

    if isinstance(arm_val.get("metrics"), dict) and {"overall", "emerging", "known"}.issubset(
        arm_val["metrics"].keys()
    ):
        if arm_val.get("bank_id") is not None:
            by_bank = {str(arm_val["bank_id"]): arm_val["metrics"]}
        else:
            merged = dict(arm_val["metrics"])
            merged["arm_name"] = arm_name
            merged["privacy_scope"] = privacy_scope
            return _normalize_arm_entry(arm_key, merged, source_bank, recipient_banks)
    else:
        by_bank = arm_val
        for wrapper_key in ("by_bank", "per_bank", "banks", "metrics_by_bank", "metrics"):
            if isinstance(arm_val.get(wrapper_key), dict):
                by_bank = arm_val[wrapper_key]
                break

    src_list = _normalize_source_list(source_bank)
    src_recalls = [
        float(_extract_scope_scalars(by_bank[sb])["emerging_recall"])
        for sb in src_list
        if sb in by_bank and isinstance(by_bank[sb], dict)
    ]
    src_val = float(np.mean(src_recalls)) if src_recalls else None
    rec_scalars = [
        _extract_scope_scalars(by_bank[b])
        for b in recipient_banks
        if b in by_bank and isinstance(by_bank[b], dict)
    ]
    if rec_scalars:
        mean_emg = float(np.mean([s["emerging_recall"] for s in rec_scalars]))
        worst_emg = float(min(s["emerging_recall"] for s in rec_scalars))
        mean_known = float(np.mean([s["known_macro_recall"] for s in rec_scalars]))
        mean_ap = float(np.mean([s["overall_ap"] for s in rec_scalars]))
        mean_fpr = float(np.mean([s["fpr"] for s in rec_scalars]))
    else:
        mean_emg = worst_emg = mean_known = mean_ap = mean_fpr = 0.0

    explicit_gain = arm_val.get("mean_recipient_transfer_gain")
    gain = float(explicit_gain) if explicit_gain is not None else (0.0 if arm_key.lower().endswith("_before") else None)
    return {
        "arm_name": arm_name,
        "privacy_scope": privacy_scope,
        "source_emerging_recall": src_val,
        "mean_recipient_emerging_recall": mean_emg,
        "worst_recipient_emerging_recall": worst_emg,
        "mean_recipient_transfer_gain": gain,
        "mean_recipient_known_macro_recall": mean_known,
        "mean_recipient_ap": mean_ap,
        "mean_recipient_fpr": mean_fpr,
    }


def build_stage4_comparison_table(
    arms_summary: dict[str, Any],
    source_bank: Union[str, Iterable[str]] = SOURCE_BANK,
    recipient_banks: Iterable[str] = RECIPIENT_BANKS,
) -> list[dict[str, Any]]:
    """
    Normalize heterogeneous Stage 4 arm outputs into uniform comparison rows for JSON & Markdown.

    Use: Produces one standardized comparison table across local-only, pre-emergence FedAvg,
         post-release FedAvg, optional CKKS-encrypted FedAvg, and centralized non-private runs.
    How it works: Orders canonical Stage 4 keys first (followed by any custom arms), normalizes each
                  arm via `_normalize_arm_entry`, and backfills missing `mean_recipient_transfer_gain`
                  for `*_after` collaborative arms relative to `fedavg_before` (or local-only).
    Concepts: Heterogeneous arm schema normalization for Stage 4-5 experiment reporting.
    Places used: Stage 4 protocol evaluation scripts, Stage 5 comparison matrix & Markdown reports.
    Output: Before: dict of heterogeneous arm results. After: list of uniform 9-column row dicts.
    """
    if not arms_summary:
        return []

    rec_tuple = tuple(str(b) for b in recipient_banks)
    ordered_keys = [k for k in _CANONICAL_STAGE4_ARMS if k in arms_summary] + [
        k for k in arms_summary if k not in _CANONICAL_STAGE4_ARMS
    ]

    rows = [
        _normalize_arm_entry(str(k), arms_summary[k], source_bank, rec_tuple)
        for k in ordered_keys
    ]
    by_name = {ordered_keys[idx]: rows[idx] for idx in range(len(ordered_keys))}

    baseline_row = by_name.get("fedavg_before") or by_name.get("recipient_local_only_before")
    baseline_mean = float(baseline_row["mean_recipient_emerging_recall"]) if baseline_row is not None else None

    for key, row in zip(ordered_keys, rows):
        if row["mean_recipient_transfer_gain"] is None and key.lower().endswith("_after") and baseline_mean is not None:
            row["mean_recipient_transfer_gain"] = float(row["mean_recipient_emerging_recall"] - baseline_mean)

    return [{col: row[col] for col in _TABLE_COLUMNS} for row in rows]
