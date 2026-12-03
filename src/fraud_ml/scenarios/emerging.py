"""
emerging.py — Stage 4 Phase 4.2 & 4.3 emerging scenario manifests, audit, loaders, and P3 replay.

What this file does:
    Orchestrates the FedShield Stage 4 emerging-pattern experiments (single or multiple
    source banks, configurable `target_pattern`, optional co-tagged exclusion, and
    `"source_only"` vs `"all_banks"` local delayed confirmation feeds):
      1. Resolves the 8-round chronological schedule (`R1..R3` pre-emergence, `R4` lag cutoff at
         `earliest_source_t1_target_ts + offset_hours`, `R5..R8` incremental `T1_MarApr` windows).
      2. Integrates multi-seed delayed review timelines (and 5-bank local confirmation feeds under
         `confirmations_mode="all_banks"`) from `review_simulator.py` to write leak-safe per-round
         `transaction_id` manifests (`round_manifests.json` + seeds).
      3. Runs read-only campaign/sender/pair, co-tag isolation, and feature-space independence
         auditing against recipient `Val_May` and `Test_Jun` metadata + hard-negative accounting.
      4. Exposes `load_round_bank_split()` and `load_round_bank_dataloader()` (`include_test=False`
         enforced ALWAYS) for Person 2 FL clients.
      5. Exports chronological Person 3 scenario replay stream (`*.json` & `*.csv`) strictly from
         source `T1_MarApr` + recipient `Val_May` (NEVER `Test_Jun`).

Overall design:
    Config-driven pipeline rooted at `configs/emerging_scenario_v1.json` (or v2 presets), enforcing
    strict causal gating (`confirmed_at <= round_cutoff`, `PENDING_POST_T1` exclusion after
    `t1_end`, `0` target labels at recipients across `R1..R8`, `0` unconfirmed `T1` fraud leaks
    across all 5 banks in `all_banks` mode, and `0` test leakage).

Elements:
    normalize_source_banks, resolve_scenario_banks, resolve_round_schedule,
    build_round_manifests_for_seed, run_independence_audit, load_round_bank_split,
    load_round_bank_dataloader, build_person3_replay, build_emerging_scenario, main.

Final output:
    Populated `data/versions/dataset_v2/scenarios/<scenario_id>/` artifacts, optional per-bank
    `feeds/*.json`, review timeline JSON, and Person 3 replay exports.
"""

import argparse
from datetime import timedelta
import json
import os
from typing import Any, Optional, Sequence, Union

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from src.fraud_ml.data.preprocessing import CausalPreprocessor
from src.fraud_ml.data.splits import EMERGING_TARGET_PATTERN, load_bank_split
from src.fraud_ml.data.torch_loaders import BankTransactionDataset
from src.fraud_ml.features.feature_engineering import CONTINUOUS_FEATURE_COLUMNS, FEATURE_COLUMNS
from src.fraud_ml.scenarios.review_simulator import (
    _EMERGING_OUTCOMES,
    _co_tagged_mask,
    _load_t0_known_training_data,
    _normalize_source_banks_local,
    run_multi_seed_review_simulation,
)

_ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
DEFAULT_SCENARIO_CFG = os.path.join(_ROOT, "configs", "emerging_scenario_v1.json")
DEFAULT_V1_DIR = os.path.join(_ROOT, "data", "versions", "dataset_v1")
DEFAULT_V2_DIR = os.path.join(_ROOT, "data", "versions", "dataset_v2")
DEFAULT_TIMELINE_JSON = os.path.join(_ROOT, "evaluation", "results", "stage4_review_timeline_v1.json")
_CANONICAL_ALL_PATTERNS: tuple[str, ...] = (
    "abnormal_spending",
    "rapid_burst",
    "possible_account_takeover",
    "fan_out",
    "fan_in",
    "possible_mule_network",
)

SCORING_TIME_COLUMNS: list[str] = [
    "transaction_id",
    "timestamp",
    "bank_id",
    "sender_account_id",
    "receiver_account_id",
    "amount",
    "currency",
    "transaction_type",
    "merchant_category",
]


def normalize_source_banks(
    source_banks: Union[str, Sequence[str]],
    all_banks: Sequence[str],
) -> list[str]:
    """
    Normalize single or multi-source bank specification against `all_banks`.

    Use: Public Stage 4 helper ensuring uniform validation for `"source_bank"` strings and
         `"source_banks"` lists across manifests, CLI overrides, and FL helpers.
    How it works: Delegates to `_normalize_source_banks_local` (which calls `splits.normalize_source_banks`
                  when available or parses/deduplicates/validates locally).
    Concepts: Backward-compatible multi-source bank normalization.
    Places used: resolve_scenario_banks(), build_emerging_scenario(), main().
    Output: Before: raw bank string or sequence. After: validated deduplicated `list[str]`.
    """
    return _normalize_source_banks_local(source_banks, all_banks)


def resolve_scenario_banks(scenario_cfg: dict[str, Any]) -> tuple[list[str], list[str], list[str]]:
    """
    Resolve `(all_banks, source_banks, recipient_banks)` consistently from `scenario_cfg`.

    Use: Derives source and recipient bank lists cleanly whether legacy `"source_bank"` or
         multi-source `"source_banks"` is configured.
    How it works: Reads `all_banks`, resolves `source_banks` via `normalize_source_banks`, and sets
                  `recipient_banks = [b for b in all_banks if b not in set(source_banks)]`.
    Concepts: Single-source and multi-source role partitioning.
    Places used: resolve_round_schedule(), build_round_manifests_for_seed(), run_independence_audit(),
                 build_person3_replay(), build_emerging_scenario().
    Output: Before: scenario config dict. After: `(all_banks, source_banks, recipient_banks)`.
    """
    all_banks = [str(b) for b in scenario_cfg.get("all_banks", ["Axis", "HDFC", "ICICI", "Kotak", "SBI"])]
    raw_src = scenario_cfg.get("source_banks")
    if raw_src is None:
        raw_src = scenario_cfg.get("source_bank", "Axis")
    source_banks = normalize_source_banks(raw_src, all_banks)
    source_set = set(source_banks)
    recipient_banks = [b for b in all_banks if b not in source_set]
    return all_banks, source_banks, recipient_banks


def _write_json(path: str, payload: Any) -> None:
    """
    Write a JSON-serializable payload to disk with parent directory auto-creation.

    Use: Shared persistence helper for configs, manifests, audits, timelines, and P3 replay.
    How it works: Creates parent directories if missing and dumps UTF-8 JSON with 2-space indent.
    Concepts: Reproducible structured artifact persistence.
    Places used: build_emerging_scenario(), run_independence_audit(), build_person3_replay().
    Output: Before: Python object. After: indented UTF-8 JSON file on disk.
    """
    parent = os.path.dirname(os.path.abspath(path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)


def _read_json(path: str) -> Any:
    """
    Read and parse a UTF-8 JSON artifact from disk.

    Use: Loads scenario configurations, round manifests, and review timelines cleanly.
    How it works: Opens `path` with UTF-8 encoding and calls `json.load`.
    Concepts: Config-driven reproducible execution.
    Places used: load_round_bank_split(), load_round_bank_dataloader(), build_emerging_scenario().
    Output: Before: JSON file path. After: parsed Python dict or list.
    """
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def resolve_round_schedule(v2_dir: str, scenario_cfg: dict[str, Any]) -> tuple[list[dict[str, Any]], str]:
    """
    Resolve all 8 Stage 4 round cutoffs including dynamic R4 emergence lag boundary.

    Use: Computes exact `R4` cutoff = `earliest_source_t1_target_ts + offset_hours` strictly from
         `train` metadata (`include_test=False`) across ALL `source_banks`, validating every source
         bank has `>= 1` `T1_MarApr` row matching `target_pattern`.
    How it works: Resolves `source_banks`, inspects `T1_MarApr` `target_pattern` timestamps across
                  each source bank, takes the earliest timestamp, resolves `R4` dynamic cutoff rules
                  (`first_source_t1_ato_ts_plus_24h` / `first_source_t1_target_ts_plus_offset`), and
                  asserts `R1 == R2 == R3 < R4 < R5 < R6 < R7 < R8`.
    Concepts: Multi-source dynamic causal emergence cutoff determination without val/test access.
    Places used: build_emerging_scenario(), test_stage4_scenarios.
    Output: Before: raw round templates. After: `(resolved schedule list, earliest_source_t1_target_ts str)`.
    """
    _, source_banks, _ = resolve_scenario_banks(scenario_cfg)
    target_pattern = str(scenario_cfg["target_pattern"])

    earliest_per_source: list[pd.Timestamp] = []
    for sb in source_banks:
        _, _, src_meta = load_bank_split(v2_dir, sb, "train", include_test=False)
        t1_tgt = src_meta[(src_meta["phase"] == "T1_MarApr") & (src_meta["fraud_type"].fillna("") == target_pattern)]
        if t1_tgt.empty:
            raise RuntimeError(f"No T1_MarApr '{target_pattern}' rows found at source bank '{sb}'.")
        earliest_per_source.append(pd.Timestamp(t1_tgt["timestamp"].min()))

    first_target_ts = min(earliest_per_source)
    dynamic_rules = {
        "first_source_t1_ato_ts_plus_24h",
        "first_source_t1_target_ts_plus_24h",
        "first_source_t1_target_ts_plus_offset",
    }

    resolved: list[dict[str, Any]] = []
    for raw_r in scenario_cfg["rounds"]:
        entry = dict(raw_r)
        if entry.get("cutoff_rule") in dynamic_rules:
            offset_h = float(
                entry.get("offset_hours_after_first_target", entry.get("offset_hours_after_first_ato", 24))
            )
            cutoff_ts = first_target_ts + timedelta(hours=offset_h)
            entry["cutoff"] = cutoff_ts.strftime("%Y-%m-%d %H:%M:%S")
        else:
            raw_cutoff = entry.get("cutoff")
            if raw_cutoff is None or pd.isna(pd.Timestamp(raw_cutoff)):
                raise ValueError(f"Fixed round '{entry.get('round_id')}' has invalid cutoff: {raw_cutoff!r}.")
            entry["cutoff"] = str(raw_cutoff)
        resolved.append(entry)

    resolved.sort(key=lambda r: int(r["round_index"]))
    cutoffs = [pd.Timestamp(r["cutoff"]) for r in resolved]
    assert cutoffs[0] == cutoffs[1] == cutoffs[2], "R1..R3 pre-emergence cutoffs must match T0 end."
    for i in range(2, len(cutoffs) - 1):
        assert cutoffs[i] < cutoffs[i + 1], f"Round cutoffs must increase strictly after R3: {cutoffs}"

    return resolved, first_target_ts.strftime("%Y-%m-%d %H:%M:%S")


def _summarize_bank_round(
    m_filt: pd.DataFrame,
    role: str,
    excluded_t0_ato: int,
    excluded_t1_unconfirmed_ato: int,
    target_pattern: str = EMERGING_TARGET_PATTERN,
    excluded_t1_unconfirmed_known: int = 0,
    excluded_co_tagged_known: int = 0,
    include_v2_fields: bool = False,
) -> dict[str, Any]:
    """
    Compute compact per-(round, bank) eligibility statistics and ordered transaction IDs.

    Use: Builds self-auditing manifest entries proving zero target leakage, zero unconfirmed `T1`
         fraud leakage (when `all_banks`), optional co-tag exclusion, and hard-negative retention.
    How it works: Sorts filtered metadata chronologically by `(timestamp, transaction_id)`, counts
                  genuine, known fraud, and confirmed emerging `target_pattern` rows, emits legacy
                  v1 schema by default and optional generic v2 fields (`confirmed_known_fraud_rows`,
                  `emerging_target_rows`, `excluded_t1_unconfirmed_known_rows`, `excluded_co_tagged_known_rows`)
                  when `include_v2_fields=True`.
    Concepts: Audit-ready federated round manifest accounting with v1 schema preservation.
    Places used: build_round_manifests_for_seed().
    Output: Before: filtered metadata DataFrame. After: structured manifest bank entry dict.
    """
    ordered = m_filt.sort_values(["timestamp", "transaction_id"], kind="mergesort").reset_index(drop=True)
    genuine_rows = int((ordered["label"] == 0).sum())
    fraud_df = ordered[ordered["label"] == 1]
    fraud_rows = int(len(fraud_df))
    target_rows = int((fraud_df["fraud_type"].fillna("") == target_pattern).sum())
    known_rows = int(fraud_rows - target_rows)
    pat_counts = {
        str(k): int(v)
        for k, v in fraud_df["fraud_type"].dropna().value_counts().sort_index().items()
    }
    out: dict[str, Any] = {
        "role": role,
        "total_rows": int(len(ordered)),
        "genuine_rows": genuine_rows,
        "fraud_rows": fraud_rows,
        "known_fraud_rows": known_rows,
        "emerging_ato_rows": target_rows,
        "excluded_t0_ato_rows": int(excluded_t0_ato),
        "excluded_t1_unconfirmed_ato_rows": int(excluded_t1_unconfirmed_ato),
        "prevalence": round(float(fraud_rows / max(len(ordered), 1)), 6),
        "min_timestamp": ordered["timestamp"].min().strftime("%Y-%m-%d %H:%M:%S") if len(ordered) else None,
        "max_timestamp": ordered["timestamp"].max().strftime("%Y-%m-%d %H:%M:%S") if len(ordered) else None,
        "patterns_present": pat_counts,
        "transaction_ids": ordered["transaction_id"].astype(str).tolist(),
    }
    if include_v2_fields:
        out.update({
            "confirmed_known_fraud_rows": known_rows,
            "emerging_target_rows": target_rows,
            "excluded_t0_target_rows": int(excluded_t0_ato),
            "excluded_t1_unconfirmed_target_rows": int(excluded_t1_unconfirmed_ato),
            "excluded_t1_unconfirmed_known_rows": int(excluded_t1_unconfirmed_known),
            "excluded_co_tagged_known_rows": int(excluded_co_tagged_known),
        })
    return out


def build_round_manifests_for_seed(
    v2_dir: str,
    scenario_cfg: dict[str, Any],
    round_schedule: Sequence[dict[str, Any]],
    seed_timeline: dict[str, Any],
) -> dict[str, Any]:
    """
    Construct the 8-round x 5-bank transaction manifest for one delayed-review simulation seed.

    Use: Defines exact eligible training `transaction_id` sets per bank and FL round without
         exposing `val`/`test` splits, unconfirmed `T1` target/known fraud, or `PENDING_POST_T1` rows.
    How it works:
        - Resolves `all_banks`, `source_banks`, `recipient_banks`, `confirmations_mode`, and
          `exclude_co_tagged_target_from_known`.
        - In `R1..R3`: includes `T0_JanFeb` excluding `target_pattern` (and co-tagged rows if enabled) at all banks.
        - In `R4..R8` (`source_only`): matches legacy behavior at recipients (excluding `target_pattern`
          and optional co-tagged rows) and gates source `T1` `target_pattern` rows by `confirmed_at <= cutoff <= t1_end`.
        - In `R4..R8` (`all_banks`): for EVERY bank `b` in `all_banks`, genuine rows (`label == 0`) up to
          `round_cutoff` remain included, while ANY `T1_MarApr` fraud (`label == 1`) is eligible in `r_idx >= 5`
          ONLY IF confirmed in bank `b`'s local feed with `confirmed_at <= round_cutoff <= t1_end` (and
          recipient target/co-tagged alerts remain quarantined); asserts zero unconfirmed `T1` fraud leaks.
    Concepts: Causal round-level training eligibility gating across single/multi-source and 5-bank feeds.
    Places used: build_emerging_scenario(), test_stage4_scenarios.
    Output: Before: round schedule + seed simulation events. After: manifest dictionary for `seed`.
    """
    banks, source_banks, recipient_banks = resolve_scenario_banks(scenario_cfg)
    source_set = set(source_banks)
    target_pattern = str(scenario_cfg["target_pattern"])
    t1_end_ts = pd.Timestamp(scenario_cfg["split_boundaries"]["t1_end"])
    seed = int(seed_timeline["seed"])
    confirmations_mode = str(scenario_cfg.get("confirmations_mode", "source_only"))
    exclude_co_tagged = bool(scenario_cfg.get("exclude_co_tagged_target_from_known", False))
    legacy_v1_schema = (
        confirmations_mode == "source_only"
        and "source_banks" not in scenario_cfg
        and "confirmations_mode" not in scenario_cfg
        and not exclude_co_tagged
    )

    bank_meta_map: dict[str, pd.DataFrame] = {
        b: load_bank_split(v2_dir, b, "train", include_test=False)[2]
        for b in banks
    }

    bank_feeds = seed_timeline.get("bank_feeds")
    confirmed_target_ts_by_bank: dict[str, dict[str, pd.Timestamp]] = {b: {} for b in banks}
    confirmed_known_ts_by_bank: dict[str, dict[str, pd.Timestamp]] = {b: {} for b in banks}

    if confirmations_mode == "all_banks":
        if not isinstance(bank_feeds, dict) or any(b not in bank_feeds for b in banks):
            raise ValueError("confirmations_mode='all_banks' requires seed_timeline['bank_feeds'] for every bank.")
        for b in banks:
            for ev in bank_feeds[b]["events"]:
                outcome = ev["review_outcome"]
                tid = str(ev["transaction_id"])
                c_ts = pd.Timestamp(ev["confirmed_at"])
                if outcome == "CONFIRMED_KNOWN_FRAUD":
                    confirmed_known_ts_by_bank[b][tid] = c_ts
                elif outcome in _EMERGING_OUTCOMES:
                    assert b in source_set, f"Recipient bank '{b}' feed leaked target confirmation '{tid}'!"
                    confirmed_target_ts_by_bank[b][tid] = c_ts
    elif isinstance(bank_feeds, dict) and all(sb in bank_feeds for sb in source_banks):
        for sb in source_banks:
            for ev in bank_feeds[sb]["events"]:
                if ev["review_outcome"] in _EMERGING_OUTCOMES:
                    confirmed_target_ts_by_bank[sb][str(ev["transaction_id"])] = pd.Timestamp(ev["confirmed_at"])
    else:
        for ev in seed_timeline["events"]:
            if ev["review_outcome"] in _EMERGING_OUTCOMES:
                bid = str(ev.get("bank_id", source_banks[0]))
                confirmed_target_ts_by_bank.setdefault(bid, {})[str(ev["transaction_id"])] = pd.Timestamp(
                    ev["confirmed_at"]
                )

    pending_post_t1 = set(
        seed_timeline.get(
            "pending_post_t1_target_transaction_ids",
            seed_timeline.get("pending_post_t1_ato_transaction_ids", []),
        )
    )
    rounds_out: dict[str, Any] = {}

    for r in round_schedule:
        rid = str(r["round_id"])
        r_idx = int(r["round_index"])
        cutoff_ts = pd.Timestamp(r["cutoff"])
        allow_src_target = bool(r.get("allow_source_confirmed_target", r.get("allow_source_confirmed_ato", r_idx >= 4)))

        banks_out: dict[str, Any] = {}
        for bank in banks:
            bm = bank_meta_map[bank]
            is_source = bank in source_set
            role = "source_bank" if is_source else "recipient_bank"

            is_target = (bm["fraud_type"].fillna("") == target_pattern).to_numpy(dtype=bool)
            is_co_tagged = _co_tagged_mask(bm, target_pattern, exclude_co_tagged)
            is_t0 = (bm["phase"] == "T0_JanFeb").to_numpy(dtype=bool)
            is_t1 = (bm["phase"] == "T1_MarApr").to_numpy(dtype=bool)
            is_genuine = (bm["label"] == 0).to_numpy(dtype=bool)
            is_fraud = (bm["label"] == 1).to_numpy(dtype=bool)

            if r_idx <= 3:
                in_window = is_t0 & (bm["timestamp"] <= cutoff_ts).to_numpy(dtype=bool)
                keep_mask = in_window & (~is_target) & (~is_co_tagged)
                excl_t0_target = int((in_window & is_target).sum())
                excl_t1_unconf_target = 0
                excl_t1_unconf_known = 0
                excl_co_tagged = int((in_window & is_co_tagged).sum())
                eligible_bank_target_ids: set[str] = set()
            else:
                in_window = (bm["timestamp"] <= cutoff_ts).to_numpy(dtype=bool)
                is_t0_target = in_window & is_t0 & is_target
                is_t1_target = in_window & is_t1 & is_target
                if is_source and allow_src_target:
                    eligible_bank_target_ids = {
                        tid
                        for tid, c_ts in confirmed_target_ts_by_bank[bank].items()
                        if (r_idx >= 5 or confirmations_mode == "source_only")
                        and c_ts <= cutoff_ts
                        and c_ts <= t1_end_ts
                    }
                else:
                    eligible_bank_target_ids = set()

                assert eligible_bank_target_ids.isdisjoint(pending_post_t1), "Pending post-T1 target leaked into manifest!"
                if r_idx <= 4:
                    assert len(eligible_bank_target_ids) == 0, f"Pre-confirmation round {rid} leaked target labels!"

                if confirmations_mode == "all_banks":
                    eligible_bank_known_ids = {
                        tid
                        for tid, c_ts in confirmed_known_ts_by_bank[bank].items()
                        if r_idx >= 5 and c_ts <= cutoff_ts and c_ts <= t1_end_ts
                    }
                    t0_keep = in_window & is_t0 & (~is_target) & (~is_co_tagged)
                    t1_gen_keep = in_window & is_t1 & is_genuine
                    known_co_ok = np.ones(len(bm), dtype=bool) if is_source else (~is_co_tagged)
                    t1_known_pool = in_window & is_t1 & is_fraud & (~is_target) & known_co_ok
                    t1_known_allowed = t1_known_pool & bm["transaction_id"].isin(eligible_bank_known_ids).to_numpy(dtype=bool)
                    t1_target_allowed = (
                        is_t1_target & bm["transaction_id"].isin(eligible_bank_target_ids).to_numpy(dtype=bool)
                        if (is_source and allow_src_target and r_idx >= 5)
                        else np.zeros(len(bm), dtype=bool)
                    )
                    keep_mask = t0_keep | t1_gen_keep | t1_known_allowed | t1_target_allowed
                    excl_t0_target = int(is_t0_target.sum())
                    excl_t1_unconf_target = int((is_t1_target & (~t1_target_allowed)).sum())
                    excl_t1_unconf_known = int((t1_known_pool & (~t1_known_allowed)).sum())
                    excl_co_tagged = int((in_window & is_co_tagged & (is_t0 if is_source else True)).sum())
                else:
                    t1_target_allowed = (
                        is_t1_target & bm["transaction_id"].isin(eligible_bank_target_ids).to_numpy(dtype=bool)
                        if (is_source and allow_src_target)
                        else np.zeros(len(bm), dtype=bool)
                    )
                    co_excl = in_window & is_co_tagged & (is_t0 if is_source else True)
                    keep_mask = (in_window & ((~is_target) | t1_target_allowed) & (~co_excl)).astype(bool)
                    excl_t0_target = int(is_t0_target.sum())
                    excl_t1_unconf_target = int((is_t1_target & (~t1_target_allowed)).sum())
                    excl_t1_unconf_known = 0
                    excl_co_tagged = int(co_excl.sum())

            m_filt = bm.loc[keep_mask].copy()
            assert int((m_filt["fraud_type"].fillna("") == target_pattern).sum()) == len(eligible_bank_target_ids)
            assert int(((m_filt["phase"] == "T0_JanFeb") & (m_filt["fraud_type"].fillna("") == target_pattern)).sum()) == 0
            if not is_source:
                assert int((m_filt["fraud_type"].fillna("") == target_pattern).sum()) == 0
            if exclude_co_tagged and (r_idx <= 3 or not is_source):
                assert not np.any(_co_tagged_mask(m_filt, target_pattern, True))
            if confirmations_mode == "all_banks" and r_idx >= 4:
                t1_fraud_filt = m_filt[(m_filt["phase"] == "T1_MarApr") & (m_filt["label"] == 1)]
                if r_idx == 4:
                    assert len(t1_fraud_filt) == 0, f"Unconfirmed T1 fraud leaked into R4 at {bank}!"
                else:
                    allowed_t1 = eligible_bank_known_ids | eligible_bank_target_ids
                    t1_tids = set(t1_fraud_filt["transaction_id"].astype(str))
                    assert t1_tids.issubset(allowed_t1), f"Unconfirmed T1 fraud leaked into {rid} at {bank}!"
                    for tid in t1_tids:
                        c_ts = confirmed_target_ts_by_bank[bank].get(tid) or confirmed_known_ts_by_bank[bank][tid]
                        assert c_ts <= cutoff_ts and c_ts <= t1_end_ts

            banks_out[bank] = _summarize_bank_round(
                m_filt=m_filt,
                role=role,
                excluded_t0_ato=excl_t0_target,
                excluded_t1_unconfirmed_ato=excl_t1_unconf_target,
                target_pattern=target_pattern,
                excluded_t1_unconfirmed_known=excl_t1_unconf_known,
                excluded_co_tagged_known=excl_co_tagged,
                include_v2_fields=not legacy_v1_schema,
            )

        rounds_out[rid] = {
            "round_id": rid,
            "round_index": r_idx,
            "stage": str(r["stage"]),
            "phase": str(r["phase"]),
            "cutoff": str(r["cutoff"]),
            "banks": banks_out,
        }

    manifest_out: dict[str, Any] = {
        "manifest_version": "1.0.0" if legacy_v1_schema else "2.0.0",
        "scenario_id": str(scenario_cfg["scenario_id"]),
        "dataset_version": str(scenario_cfg["dataset_version"]),
        "target_pattern": target_pattern,
        "source_bank": source_banks[0],
        "recipient_banks": list(recipient_banks),
        "seed": seed,
        "val_split_touched": False,
        "test_split_touched": False,
        "pending_post_t1_ato_transaction_ids": sorted(pending_post_t1),
        "rounds": rounds_out,
    }
    if not legacy_v1_schema:
        manifest_out["source_banks"] = list(source_banks)
        manifest_out["confirmations_mode"] = confirmations_mode
        manifest_out["exclude_co_tagged_target_from_known"] = exclude_co_tagged
        manifest_out["pending_post_t1_target_transaction_ids"] = sorted(pending_post_t1)
    return manifest_out


def _compute_feature_space_similarity(
    source_cont_scaled: np.ndarray,
    target_cont_scaled: np.ndarray,
) -> dict[str, float]:
    """
    Compute Euclidean distance and cosine similarity distributions between ATO groups.

    Use: Quantifies template independence between Axis T1 ATO events and held-out recipient
         ATO events in T0-standardized continuous feature space (zero raw record export).
    How it works: Normalizes row vectors for cosine dot products and computes pairwise L2 norms
                  using broadcasting across the 20 CONTINUOUS_FEATURE_COLUMNS.
    Concepts: Feature-space template diversity verification.
    Places used: run_independence_audit().
    Output: Before: two standardized (N, 20) arrays. After: min/mean L2 and mean/max cosine stats.
    """
    src_norm = source_cont_scaled / np.maximum(np.linalg.norm(source_cont_scaled, axis=1, keepdims=True), 1e-12)
    tgt_norm = target_cont_scaled / np.maximum(np.linalg.norm(target_cont_scaled, axis=1, keepdims=True), 1e-12)
    cos_mat = src_norm @ tgt_norm.T
    dist_mat = np.linalg.norm(source_cont_scaled[:, None, :] - target_cont_scaled[None, :, :], axis=2)
    return {
        "min_euclidean_distance": round(float(dist_mat.min()), 4),
        "mean_euclidean_distance": round(float(dist_mat.mean()), 4),
        "mean_cosine_similarity": round(float(cos_mat.mean()), 4),
        "max_cosine_similarity": round(float(cos_mat.max()), 4),
    }


def run_independence_audit(
    v2_dir: str,
    scenario_cfg: dict[str, Any],
    canonical_manifest: dict[str, Any],
    output_json: Optional[str] = None,
) -> dict[str, Any]:
    """
    Verify campaign/sender/pair independence, co-tag isolation, and hard-negative retention without test export.

    Use: Proves zero campaign, sender account, or sender-receiver pair overlap between source T1
         target cases and recipient Val_May / Test_Jun evaluation cases, audits co-tagged overlap
         exclusions (e.g., `fan_out|rapid_burst`), measures template diversity in T0-standardized
         feature space, and verifies legitimate hard-negative preservation across rounds.
    How it works:
        1. Fits T0-only federated CausalPreprocessor (excluding target and co-tagged rows if enabled).
        2. Pools T1_MarApr `target_pattern` metadata/features across ALL `source_banks` vs each
           recipient bank's `Val_May` and `Test_Jun` target rows (read-only metadata + continuous
           distances ONLY; NEVER tunes on test or exports test IDs/features/labels).
        3. Audits `co_tagged_known_rows` across `T0_JanFeb`, `T1_MarApr`, `Val_May`, and manifest rounds.
        4. Audits per-round genuine hard negatives (`label==0`, `is_new_beneficiary==1.0`, `zscore>=2.0`).
    Concepts: Multi-source leakage auditing, co-tagged overlap isolation, hard-negative preservation.
    Places used: build_emerging_scenario().
    Output: Before: dataset_v2 & canonical manifest. After: structured independence audit dict.
    """
    banks, source_banks, recipient_banks = resolve_scenario_banks(scenario_cfg)
    target_pattern = str(scenario_cfg["target_pattern"])
    exclude_co_tagged = bool(scenario_cfg.get("exclude_co_tagged_target_from_known", False))
    confirmations_mode = str(scenario_cfg.get("confirmations_mode", "source_only"))
    legacy_v1_schema = (
        confirmations_mode == "source_only"
        and "source_banks" not in scenario_cfg
        and "confirmations_mode" not in scenario_cfg
        and not exclude_co_tagged
    )
    n_cont = len(CONTINUOUS_FEATURE_COLUMNS)

    # T0-only scaler so no val/test statistics influence continuous feature distance computation
    _, _, t0_prep = _load_t0_known_training_data(
        v2_dir, banks, target_pattern, exclude_co_tagged=exclude_co_tagged
    )

    src_meta_parts: list[pd.DataFrame] = []
    src_cont_parts: list[np.ndarray] = []
    for sb in source_banks:
        sx, _, sm = load_bank_split(v2_dir, sb, "train", include_test=False)
        s_mask = ((sm["phase"] == "T1_MarApr") & (sm["fraud_type"].fillna("") == target_pattern)).to_numpy()
        if np.any(s_mask):
            src_meta_parts.append(sm.loc[s_mask].reset_index(drop=True))
            src_cont_parts.append(t0_prep.transform(sx.loc[s_mask].reset_index(drop=True), dtype=np.float64)[:, :n_cont])

    if src_meta_parts:
        src_ato_m = pd.concat(src_meta_parts, ignore_index=True)
        src_ato_cont = np.vstack(src_cont_parts)
    else:
        src_ato_m = pd.DataFrame(columns=["campaign_id", "sender_account_id", "receiver_account_id", "transaction_id"])
        src_ato_cont = np.empty((0, n_cont), dtype=np.float64)

    src_camps = set(src_ato_m["campaign_id"].dropna().astype(str))
    src_senders = set(src_ato_m["sender_account_id"].astype(str))
    src_pairs = set(zip(src_ato_m["sender_account_id"].astype(str), src_ato_m["receiver_account_id"].astype(str)))
    src_tids = set(src_ato_m["transaction_id"].astype(str))

    recipient_comparisons: dict[str, dict[str, Any]] = {}
    for rbank in recipient_banks:
        recipient_comparisons[rbank] = {}
        for split_name, phase_label, inc_test in [("val", "Val_May", False), ("test", "Test_Jun", True)]:
            # Read-only audit check against recipient evaluation target metadata/continuous distance ONLY
            rx, _, rm = load_bank_split(v2_dir, rbank, split_name, include_test=inc_test)
            r_mask = (rm["fraud_type"].fillna("") == target_pattern).to_numpy()
            r_m = rm.loc[r_mask].reset_index(drop=True)
            r_cont = t0_prep.transform(rx.loc[r_mask].reset_index(drop=True), dtype=np.float64)[:, :n_cont] if len(r_m) else np.empty((0, n_cont), dtype=np.float64)

            r_camps = set(r_m["campaign_id"].dropna().astype(str))
            r_senders = set(r_m["sender_account_id"].astype(str))
            r_pairs = set(zip(r_m["sender_account_id"].astype(str), r_m["receiver_account_id"].astype(str)))
            r_tids = set(r_m["transaction_id"].astype(str))

            camp_ov = len(src_camps & r_camps)
            snd_ov = len(src_senders & r_senders)
            pair_ov = len(src_pairs & r_pairs)
            tid_ov = len(src_tids & r_tids)
            assert camp_ov == 0 and snd_ov == 0 and pair_ov == 0 and tid_ov == 0, (
                f"Overlap detected between source T1 {target_pattern} and {rbank} {split_name}!"
            )

            if len(src_ato_cont) > 0 and len(r_cont) > 0:
                sim_stats: dict[str, Any] = _compute_feature_space_similarity(src_ato_cont, r_cont)
                assert sim_stats["min_euclidean_distance"] > 0.25 and sim_stats["mean_euclidean_distance"] > 2.0, (
                    f"Near-duplicate template detected at {rbank} {split_name}: min_euc={sim_stats['min_euclidean_distance']}"
                )
            else:
                sim_stats = {
                    "min_euclidean_distance": None,
                    "mean_euclidean_distance": None,
                    "mean_cosine_similarity": None,
                    "max_cosine_similarity": None,
                }
            entry_cmp: dict[str, Any] = {
                "recipient_ato_count": int(len(r_m)),
                "recipient_unique_campaigns": int(len(r_camps)),
                "overlapping_campaign_ids": camp_ov,
                "overlapping_sender_accounts": snd_ov,
                "overlapping_sender_receiver_pairs": pair_ov,
                "overlapping_transaction_ids": tid_ov,
                **sim_stats,
            }
            if not legacy_v1_schema:
                entry_cmp["recipient_target_count"] = int(len(r_m))
            recipient_comparisons[rbank][phase_label] = entry_cmp

    # Verify genuine hard-negative preservation and co-tagged isolation across every bank and round
    hard_neg_audit: dict[str, dict[str, Any]] = {}
    bank_train_cache = {b: load_bank_split(v2_dir, b, "train", include_test=False) for b in banks}
    for rid, r_entry in canonical_manifest["rounds"].items():
        hard_neg_audit[rid] = {}
        for bank in banks:
            bx, by, bm = bank_train_cache[bank]
            tids = set(r_entry["banks"][bank]["transaction_ids"])
            sel = bm["transaction_id"].isin(tids).to_numpy()
            bx_s = bx.loc[sel]
            by_s = by.loc[sel]
            gen_mask = (by_s["label"] == 0).to_numpy()
            n_gen = int(gen_mask.sum())
            assert n_gen > 0, f"No genuine rows preserved for {bank} in {rid}!"
            bx_gen = bx_s.loc[gen_mask]
            gen_scaled = t0_prep.transform(bx_gen, dtype=np.float32)
            z_idx = FEATURE_COLUMNS.index("amount_zscore_vs_sender_history")
            nb_idx = FEATURE_COLUMNS.index("is_new_beneficiary")
            n_new_ben_gen = int((bx_gen["is_new_beneficiary"] == 1.0).sum())
            n_high_z_gen = int((gen_scaled[:, z_idx] >= 2.0).sum())
            n_hard_combo_gen = int(((gen_scaled[:, z_idx] >= 2.0) & (gen_scaled[:, nb_idx] == 1.0)).sum())
            hard_neg_audit[rid][bank] = {
                "genuine_rows": n_gen,
                "genuine_new_beneficiary_rows": n_new_ben_gen,
                "genuine_high_zscore_rows": n_high_z_gen,
                "genuine_high_zscore_new_beneficiary_hard_negatives": n_hard_combo_gen,
            }

    audit: dict[str, Any] = {
        "audit_version": "1.0.0" if legacy_v1_schema else "2.0.0",
        "scenario_id": str(scenario_cfg["scenario_id"]),
        "audit_purpose": "read_only_independence_verification_zero_tuning_zero_test_export",
        "source_bank": source_banks[0],
        "source_t1_ato_count": int(len(src_ato_m)),
        "source_t1_unique_campaigns": int(len(src_camps)),
        "source_t1_unique_senders": int(len(src_senders)),
        "t0_scaler_basis": "T0_JanFeb_known_patterns_only",
        "recipient_independence_checks": recipient_comparisons,
        "all_zero_overlap_verified": True,
        "hard_negative_preservation_by_round": hard_neg_audit,
    }
    if not legacy_v1_schema:
        co_by_bank: dict[str, Any] = {}
        r1_r3_co_total = 0
        rec_r1_r8_co_total = 0
        src_set = set(source_banks)
        for bank in banks:
            _, _, bm_tr = bank_train_cache[bank]
            _, _, bm_va = load_bank_split(v2_dir, bank, "val", include_test=False)
            co_tr = _co_tagged_mask(bm_tr, target_pattern, True)
            co_va = _co_tagged_mask(bm_va, target_pattern, True)
            co_t0_n = int((co_tr & (bm_tr["phase"] == "T0_JanFeb").to_numpy(dtype=bool)).sum())
            co_t1_n = int((co_tr & (bm_tr["phase"] == "T1_MarApr").to_numpy(dtype=bool)).sum())
            co_va_n = int(co_va.sum())
            co_tids_tr = set(bm_tr.loc[co_tr, "transaction_id"].astype(str))
            r1_r3_leak = sum(
                len(set(canonical_manifest["rounds"][rid]["banks"][bank]["transaction_ids"]) & co_tids_tr)
                for rid in ("R1", "R2", "R3")
                if rid in canonical_manifest["rounds"]
            )
            r1_r8_leak = sum(
                len(set(canonical_manifest["rounds"][rid]["banks"][bank]["transaction_ids"]) & co_tids_tr)
                for rid in canonical_manifest["rounds"]
            )
            r1_r3_co_total += r1_r3_leak
            if bank not in src_set:
                rec_r1_r8_co_total += r1_r8_leak
            co_ftypes = sorted(set(bm_tr.loc[co_tr, "fraud_type"].dropna().astype(str)))
            co_by_bank[bank] = {
                "role": "source_bank" if bank in src_set else "recipient_bank",
                "t0_co_tagged_rows": co_t0_n,
                "t1_co_tagged_rows": co_t1_n,
                "val_co_tagged_rows": co_va_n,
                "co_tagged_fraud_types": co_ftypes,
                "manifest_r1_r3_co_tagged_present": int(r1_r3_leak),
                "manifest_r1_r8_co_tagged_present": int(r1_r8_leak),
            }
        if exclude_co_tagged:
            assert r1_r3_co_total == 0, "Co-tagged target rows leaked into R1..R3!"
            assert rec_r1_r8_co_total == 0, "Co-tagged target rows leaked into recipient R1..R8!"
        audit.update({
            "target_pattern": target_pattern,
            "source_banks": list(source_banks),
            "recipient_banks": list(recipient_banks),
            "source_t1_target_count": int(len(src_ato_m)),
            "exclude_co_tagged_target_from_known": exclude_co_tagged,
            "co_tagged_known_rows": {
                "enabled": exclude_co_tagged,
                "target_pattern": target_pattern,
                "r1_r3_leaked_rows": int(r1_r3_co_total),
                "recipient_r1_r8_leaked_rows": int(rec_r1_r8_co_total),
                "zero_co_tagged_leakage_verified": bool((r1_r3_co_total == 0 and rec_r1_r8_co_total == 0) if exclude_co_tagged else True),
                "by_bank": co_by_bank,
                "documentation": (
                    f"Rows with fraud_type != '{target_pattern}' carrying '{target_pattern}' in pattern_tags "
                    f"(e.g., fan_out|rapid_burst) are excluded from R1..R3 pre-emergence across all banks and "
                    f"R1..R8 at recipient silos when exclude_co_tagged_target_from_known=true to guarantee zero "
                    f"leaky supervision."
                ),
            },
        })

    if output_json is not None:
        _write_json(output_json, audit)
    return audit


def load_round_bank_split(
    manifest: Union[dict[str, Any], str, os.PathLike],
    v2_dir: str,
    bank_id: str,
    round_id: str,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Load one bank's round-specific training split strictly from dataset_v2 with test locked.

    Use: Primary round-filtered data accessor for Person 2 FL clients across Stage 4 rounds R1..R8.
    How it works: Resolves manifest dict (or JSON path / scenario dir), loads `bank_id`'s `train`
                  split via `load_bank_split(..., include_test=False)`, filters strictly by
                  `manifest["rounds"][round_id]["banks"][bank_id]["transaction_ids"]`, and validates
                  exact row count alignment.
    Concepts: Silo isolation, delayed-label round gating, strict `include_test=False` enforcement.
    Places used: load_round_bank_dataloader(), Person 2 Stage 4/5 FL training pipelines.
    Output: Before: manifest & (bank_id, round_id). After: aligned `(X_df, y_df, meta_df)`.
    """
    if isinstance(manifest, (str, os.PathLike)):
        m_path = os.fspath(manifest)
        if os.path.isdir(m_path):
            m_path = os.path.join(m_path, "round_manifests.json")
        manifest_dict = _read_json(m_path)
    elif isinstance(manifest, dict):
        manifest_dict = manifest
    else:
        raise TypeError("manifest must be a manifest dictionary or path to round_manifests.json.")

    rounds = manifest_dict.get("rounds", {})
    if round_id not in rounds:
        raise KeyError(f"Unknown round_id '{round_id}'; available: {sorted(rounds.keys())}")
    banks_map = rounds[round_id].get("banks", {})
    if bank_id not in banks_map:
        raise KeyError(f"Unknown bank_id '{bank_id}' in round '{round_id}'.")

    allowed_ids = set(banks_map[bank_id]["transaction_ids"])
    x_df, y_df, m_df = load_bank_split(v2_dir, bank_id, "train", include_test=False)

    mask = m_df["transaction_id"].isin(allowed_ids).to_numpy()
    x_filt = x_df.loc[mask].reset_index(drop=True)
    y_filt = y_df.loc[mask].reset_index(drop=True)
    m_filt = m_df.loc[mask].reset_index(drop=True)

    if len(x_filt) != len(allowed_ids):
        raise RuntimeError(
            f"Manifest row mismatch for ({bank_id}, {round_id}): expected {len(allowed_ids)}, got {len(x_filt)}."
        )
    return x_filt, y_filt, m_filt


def load_round_bank_dataloader(
    scenario_dir: Union[str, os.PathLike],
    v2_dir: str,
    bank_id: str,
    round_id: str,
    preprocessor: CausalPreprocessor,
    batch_size: int = 256,
    shuffle: bool = True,
    seed: int = 42,
    drop_last: bool = False,
    num_workers: int = 0,
) -> DataLoader:
    """
    Build a deterministic PyTorch DataLoader for one bank and one Stage 4 FL round.

    Use: Drop-in round-aware DataLoader for Person 2 Flower/CKKS clients in Stage 4-5.
    How it works: Resolves `round_manifests.json` inside `scenario_dir`, calls
                  `load_round_bank_split(..., include_test=False)` for `(bank_id, round_id)`,
                  standardizes features via `preprocessor.transform(..., dtype=np.float32)`,
                  wraps `(X, y)` in `BankTransactionDataset`, and returns a seeded `DataLoader`.
    Concepts: Contract-compliant `(B, 33)`/`(B, 1)` tensor batching with delayed-label gating.
    Places used: Person 2 Stage 4 FL simulation and Stage 4 unit verification.
    Output: Before: scenario_dir, bank_id, round_id, scaler. After: PyTorch `DataLoader`.
    """
    if not isinstance(preprocessor, CausalPreprocessor):
        raise TypeError("preprocessor must be a fitted CausalPreprocessor instance.")
    if int(batch_size) <= 0:
        raise ValueError(f"batch_size must be positive, got {batch_size}.")

    s_path = os.fspath(scenario_dir)
    manifest_path = s_path if s_path.endswith(".json") else os.path.join(s_path, "round_manifests.json")
    x_filt, y_filt, _ = load_round_bank_split(manifest_path, v2_dir, bank_id, round_id)

    x_scaled = preprocessor.transform(x_filt, dtype=np.float32)
    y_arr = y_filt["label"].to_numpy(dtype=np.float32)
    dataset = BankTransactionDataset(x_scaled, y_arr)

    generator = None
    if shuffle and seed is not None:
        generator = torch.Generator().manual_seed(int(seed))

    return DataLoader(
        dataset,
        batch_size=int(batch_size),
        shuffle=bool(shuffle),
        drop_last=bool(drop_last),
        num_workers=int(num_workers),
        generator=generator,
    )


def _select_even_indices(n_total: int, k: int) -> list[int]:
    """
    Pick up to `k` evenly spaced indices from a chronologically sorted subset of size `n_total`.

    Use: Samples representative replay rows across time without arbitrary cherry-picking.
    How it works: If `n_total <= k`, returns all indices; else uses `np.linspace(..., dtype=int)`.
    Concepts: Deterministic stratified temporal subsampling.
    Places used: build_person3_replay().
    Output: Before: pool length & target count. After: sorted unique list of integer indices.
    """
    if n_total <= 0 or k <= 0:
        return []
    if n_total <= k:
        return list(range(n_total))
    raw_idx = np.linspace(0, n_total - 1, num=k, dtype=int).tolist()
    seen: set[int] = set()
    out: list[int] = []
    for idx in raw_idx:
        while idx in seen and idx + 1 < n_total:
            idx += 1
        if idx not in seen:
            seen.add(idx)
            out.append(idx)
    return out


def _parse_post_r3_round_cutoffs(round_schedule: Sequence[dict[str, Any]]) -> list[tuple[str, pd.Timestamp]]:
    """
    Validate and parse resolved finite cutoffs for every round with `round_index >= 4`.

    Use: Prevents silent `None`/`NaT` comparison fallthrough (`occurred_at <= NaT == False`)
         when resolving arrival rounds or generating Person 3 replay metadata.
    How it works: Filters `round_schedule` to `round_index >= 4`, sorts by `round_index`,
                  rejects missing/null/empty/non-finite cutoffs with an actionable `ValueError`,
                  and returns ordered `(round_id, pd.Timestamp)` pairs.
    Concepts: Fail-fast temporal boundary validation on resolved Stage 4 schedules.
    Places used: _resolve_arrival_round(), build_person3_replay().
    Output: Before: round_schedule list of dicts. After: sorted `[(round_id, cutoff_ts), ...]`.
    """
    post_r3 = sorted(
        [x for x in round_schedule if int(x["round_index"]) >= 4],
        key=lambda x: int(x["round_index"]),
    )
    if not post_r3:
        raise ValueError("round_schedule must include at least one round with round_index >= 4.")

    parsed: list[tuple[str, pd.Timestamp]] = []
    for r in post_r3:
        rid = str(r.get("round_id", f"R{r.get('round_index')}"))
        raw_cutoff = r.get("cutoff")
        if raw_cutoff is None or (isinstance(raw_cutoff, str) and not raw_cutoff.strip()):
            raise ValueError(
                f"Round '{rid}' has unresolved cutoff ({raw_cutoff!r}); pass a resolved "
                "round_schedule.json / scenario_config.json (via resolve_round_schedule() or "
                "build_emerging_scenario()) rather than unresolved configs/emerging_scenario_v1.json."
            )
        try:
            cutoff_ts = pd.Timestamp(raw_cutoff)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Round '{rid}' has invalid cutoff timestamp ({raw_cutoff!r}).") from exc
        if pd.isna(cutoff_ts):
            raise ValueError(
                f"Round '{rid}' has non-finite/NaT cutoff ({raw_cutoff!r}); pass a resolved "
                "round_schedule.json / scenario_config.json."
            )
        parsed.append((rid, cutoff_ts))
    return parsed


def _resolve_arrival_round(occurred_at: pd.Timestamp, round_schedule: Sequence[dict[str, Any]]) -> str:
    """
    Map an unflagged genuine transaction arrival timestamp to its first eligible round >= R4.

    Use: Assigns exact round eligibility (`R4`..`R8`) for unflagged genuine Axis T1 replay items
         while rejecting unresolved round cutoffs and out-of-range timestamps.
    How it works: Validates finite `occurred_at` and resolved `round_index >= 4` cutoffs via
                  `_parse_post_r3_round_cutoffs`, returns the first `round_id` with
                  `occurred_at <= cutoff`, and raises `ValueError` if `occurred_at > max_cutoff`.
    Concepts: Chronological window membership with strict boundary enforcement.
    Places used: _append_axis_replay_items().
    Output: Before: occurrence timestamp & schedule. After: round_id string (`R4`..`R8`).
    """
    occ_ts = pd.Timestamp(occurred_at)
    if pd.isna(occ_ts):
        raise ValueError(f"occurred_at must be a finite timestamp, got {occurred_at!r}.")

    post_r3_cutoffs = _parse_post_r3_round_cutoffs(round_schedule)
    for rid, cutoff_ts in post_r3_cutoffs:
        if occ_ts <= cutoff_ts:
            return rid

    max_rid, max_cutoff = max(post_r3_cutoffs, key=lambda pair: pair[1])
    raise ValueError(
        f"occurred_at timestamp {occ_ts} is out of range (> max cutoff {max_cutoff} at round '{max_rid}')."
    )


def _append_axis_replay_items(
    rows_df: pd.DataFrame,
    category: str,
    workflow_step: str,
    note: str,
    ev_by_tid: dict[str, dict[str, Any]],
    ax_feat_by_tid: dict[str, pd.Series],
    round_schedule: Sequence[dict[str, Any]],
    chosen_tids: set[str],
    selected_items: list[dict[str, Any]],
) -> None:
    """
    Append selected Axis T1_MarApr replay items with canonical simulator demo_metadata.

    Use: Attaches precomputed bank-local features and delayed review timeline fields strictly
         under `demo_metadata` for Axis replay examples without duplicating loop logic.
    How it works: Iterates over `rows_df`, skips duplicates via `chosen_tids`, looks up any
                  matched simulator event in `ev_by_tid` (or fills exact arrival round for
                  unflagged genuine rows), and appends structured replay entries to `selected_items`.
    Concepts: Clean separation between scoring-time fields and offline demo/review metadata.
    Places used: build_person3_replay().
    Output: Before: selected_items list. After: selected_items extended with Axis replay records.
    """
    for row in rows_df.itertuples(index=False):
        tid = str(row.transaction_id)
        if tid in chosen_tids:
            continue
        chosen_tids.add(tid)
        ev = ev_by_tid.get(tid)
        occ_ts = pd.Timestamp(row.timestamp)
        occ_str = occ_ts.strftime("%Y-%m-%d %H:%M:%S")
        if ev is None:
            demo_meta = {
                "split": "train",
                "phase": "T1_MarApr",
                "ground_truth_label": int(row.label),
                "ground_truth_fraud_type": None if pd.isna(row.fraud_type) else str(row.fraud_type),
                "occurred_at": occ_str,
                "flagged_at": None,
                "confirmed_at": None,
                "review_outcome": "UNFLAGGED_GENUINE",
                "confirmation_channel": "NONE",
                "eligible_from_round": _resolve_arrival_round(occ_ts, round_schedule),
                "pre_emergence_score": None,
                "flagged_by_pre_emergence_model": False,
                "expected_workflow_step": workflow_step,
                "narrative_note": note,
            }
        else:
            demo_meta = {
                "split": "train",
                "phase": "T1_MarApr",
                "ground_truth_label": int(ev["ground_truth_label"]),
                "ground_truth_fraud_type": ev["ground_truth_fraud_type"],
                "occurred_at": ev["occurred_at"],
                "flagged_at": ev["flagged_at"],
                "confirmed_at": ev["confirmed_at"],
                "review_outcome": ev["review_outcome"],
                "confirmation_channel": ev["confirmation_channel"],
                "eligible_from_round": ev["eligible_from_round"],
                "pre_emergence_score": ev["pre_emergence_score"],
                "flagged_by_pre_emergence_model": bool(ev["flagged_by_model"]),
                "expected_workflow_step": workflow_step,
                "narrative_note": note,
            }
        selected_items.append({
            "transaction_id": tid,
            "timestamp": occ_str,
            "bank_id": str(row.bank_id),
            "event_category": category,
            "features_series": ax_feat_by_tid[tid],
            "demo_metadata": demo_meta,
        })


def build_person3_replay(
    v1_dir: str,
    v2_dir: str,
    scenario_cfg: dict[str, Any],
    canonical_timeline: dict[str, Any],
    output_json: str,
    output_csv: str,
) -> dict[str, Any]:
    """
    Export chronological Stage 4 scenario replay stream (`json` & `csv`) for Person 3 app demo.

    Use: Delivers realistic end-to-end demo payloads spanning source T1 emergence across one or
         more `source_banks`, false-alarm rejection, delayed triage/dispute confirmation, post-T1
         holdout, and Val_May cross-bank detection — strictly NEVER touching held-out Test_Jun.
    How it works:
        1. Pools `T1_MarApr` rows across `source_banks` and samples representative items across
           genuine, false positive rejected, known fraud, triage-confirmed target, dispute target,
           and `PENDING_POST_T1` categories (handling empty categories cleanly).
        2. Selects recipient Val_May events (genuine, known fraud, held-out emerging target) across
           `recipient_banks` via `load_bank_split(..., split='val', include_test=False)`.
        3. Joins exact 9-column ScoringTimeTransaction payloads from dataset_v1 `transactions.csv`
           and exact 33-feature vectors from dataset_v2 `*_features.parquet`.
        4. Places review timestamps, outcomes, round eligibility, and workflow steps strictly inside
           a `"demo_metadata"` sub-object, sorts chronologically, and saves `.json` and `.csv`.
    Concepts: Clean API contract separation (`ScoringTimeTransaction` vs `"demo_metadata"`).
    Places used: build_emerging_scenario(), test_stage4_scenarios.
    Output: Before: canonical timeline + dataset_v1/v2 splits. After: summary dict & replay files.
    """
    replay_cfg = scenario_cfg["replay_export"]
    src_counts = replay_cfg.get("source_t1_sample_counts", replay_cfg.get("axis_t1_sample_counts", {}))
    rec_counts = replay_cfg["recipient_val_sample_counts_per_bank"]
    _, source_banks, recipient_banks = resolve_scenario_banks(scenario_cfg)
    target_pattern = str(scenario_cfg["target_pattern"])
    use_legacy_cats = len(source_banks) == 1 and source_banks[0] == "Axis" and target_pattern == "possible_account_takeover"
    src_prefix = "axis_t1" if use_legacy_cats else "source_t1"
    tgt_slug = "ato" if target_pattern == "possible_account_takeover" else "target"

    src_t1_x_parts: list[pd.DataFrame] = []
    src_t1_m_parts: list[pd.DataFrame] = []
    for sb in source_banks:
        sx, _, sm = load_bank_split(v2_dir, sb, "train", include_test=False)
        t1_mask = (sm["phase"] == "T1_MarApr").to_numpy()
        if np.any(t1_mask):
            src_t1_x_parts.append(sx.loc[t1_mask].reset_index(drop=True))
            src_t1_m_parts.append(sm.loc[t1_mask].reset_index(drop=True))

    src_t1_x = pd.concat(src_t1_x_parts, ignore_index=True) if src_t1_x_parts else pd.DataFrame(columns=FEATURE_COLUMNS)
    src_t1_m = pd.concat(src_t1_m_parts, ignore_index=True) if src_t1_m_parts else pd.DataFrame(columns=["transaction_id", "timestamp", "bank_id", "label", "fraud_type"])
    src_feat_by_tid = {
        str(tid): src_t1_x.iloc[i]
        for i, tid in enumerate(src_t1_m["transaction_id"].astype(str))
    }

    src_events = list(canonical_timeline.get("events", []))
    if isinstance(canonical_timeline.get("bank_feeds"), dict):
        feed_events = [
            ev
            for sb in source_banks
            if sb in canonical_timeline["bank_feeds"]
            for ev in canonical_timeline["bank_feeds"][sb].get("events", [])
        ]
        if feed_events:
            src_events = feed_events
    ev_by_tid = {str(ev["transaction_id"]): ev for ev in src_events}
    src_t1_sorted = src_t1_m.sort_values(["timestamp", "transaction_id"], kind="mergesort").reset_index(drop=True)

    selected_items: list[dict[str, Any]] = []
    chosen_tids: set[str] = set()

    round_schedule = scenario_cfg["rounds"]
    _parse_post_r3_round_cutoffs(round_schedule)

    n_gen_req = int(src_counts.get("genuine_unflagged", 0))
    n_fp_req = int(src_counts.get("false_positive_rejected", 0))
    n_kf_req = int(src_counts.get("known_fraud", 0))
    n_tri_req = int(src_counts.get("confirmed_emerging_target_triage", src_counts.get("confirmed_emerging_ato_triage", 0)))
    n_disp_req = int(src_counts.get("confirmed_emerging_target_dispute", src_counts.get("confirmed_emerging_ato_dispute", 0)))
    n_pend_req = int(src_counts.get("pending_post_t1_target", src_counts.get("pending_post_t1_ato", 0)))

    # 1. Source T1 genuine unflagged
    unflagged_gen = src_t1_sorted[(src_t1_sorted["label"] == 0) & (~src_t1_sorted["transaction_id"].isin(ev_by_tid))]
    _append_axis_replay_items(
        unflagged_gen.iloc[_select_even_indices(len(unflagged_gen), n_gen_req)],
        category=f"{src_prefix}_genuine",
        workflow_step="1_score_normal_approve",
        note="Normal source T1 transaction cleared below pre-emergence threshold.",
        ev_by_tid=ev_by_tid,
        ax_feat_by_tid=src_feat_by_tid,
        round_schedule=round_schedule,
        chosen_tids=chosen_tids,
        selected_items=selected_items,
    )

    # 2. Source T1 false positive rejected
    fp_tids = [e["transaction_id"] for e in src_events if e["review_outcome"] == "FALSE_POSITIVE_REJECTED"]
    fp_df = src_t1_sorted[src_t1_sorted["transaction_id"].isin(fp_tids)]
    _append_axis_replay_items(
        fp_df.iloc[_select_even_indices(len(fp_df), n_fp_req)],
        category=f"{src_prefix}_false_positive_rejected",
        workflow_step="2_human_review_reject_false_positive",
        note="Legitimate source hard negative flagged at arrival and rejected by human analyst.",
        ev_by_tid=ev_by_tid,
        ax_feat_by_tid=src_feat_by_tid,
        round_schedule=round_schedule,
        chosen_tids=chosen_tids,
        selected_items=selected_items,
    )

    # 3. Source T1 known fraud
    kf_tids = [e["transaction_id"] for e in src_events if e["review_outcome"] == "CONFIRMED_KNOWN_FRAUD"]
    kf_df = src_t1_sorted[src_t1_sorted["transaction_id"].isin(kf_tids)]
    _append_axis_replay_items(
        kf_df.iloc[_select_even_indices(len(kf_df), n_kf_req)],
        category=f"{src_prefix}_known_fraud",
        workflow_step="2_confirm_known_fraud",
        note="Pre-existing known fraud pattern at source bank confirmed via triage or dispute.",
        ev_by_tid=ev_by_tid,
        ax_feat_by_tid=src_feat_by_tid,
        round_schedule=round_schedule,
        chosen_tids=chosen_tids,
        selected_items=selected_items,
    )

    # 4. Source T1 emerging target triage-confirmed
    tgt_triage_tids = [
        e["transaction_id"]
        for e in src_events
        if e["review_outcome"] in _EMERGING_OUTCOMES
        and e["flagged_by_model"]
        and e["eligible_from_round"] != "PENDING_POST_T1"
    ]
    tgt_triage_df = src_t1_sorted[src_t1_sorted["transaction_id"].isin(tgt_triage_tids)]
    _append_axis_replay_items(
        tgt_triage_df.iloc[_select_even_indices(len(tgt_triage_df), n_tri_req)],
        category=f"{src_prefix}_emerging_{tgt_slug}_triage",
        workflow_step=f"3_flag_and_confirm_emerging_{tgt_slug}_triage",
        note=f"Emerging {target_pattern} flagged at arrival and confirmed after triage SLA for next FL round.",
        ev_by_tid=ev_by_tid,
        ax_feat_by_tid=src_feat_by_tid,
        round_schedule=round_schedule,
        chosen_tids=chosen_tids,
        selected_items=selected_items,
    )

    # 5. Source T1 emerging target dispute-confirmed
    tgt_disp_tids = [
        e["transaction_id"]
        for e in src_events
        if e["review_outcome"] in _EMERGING_OUTCOMES
        and (not e["flagged_by_model"])
        and e["eligible_from_round"] != "PENDING_POST_T1"
    ]
    tgt_disp_df = src_t1_sorted[src_t1_sorted["transaction_id"].isin(tgt_disp_tids)]
    disp_indices = _select_even_indices(len(tgt_disp_df), n_disp_req)
    _append_axis_replay_items(
        tgt_disp_df.iloc[disp_indices],
        category=f"{src_prefix}_emerging_{tgt_slug}_dispute",
        workflow_step=f"3_customer_dispute_confirm_emerging_{tgt_slug}",
        note=f"Unflagged {target_pattern} surfaced via customer chargeback (168h lag) and released to eligible FL round.",
        ev_by_tid=ev_by_tid,
        ax_feat_by_tid=src_feat_by_tid,
        round_schedule=round_schedule,
        chosen_tids=chosen_tids,
        selected_items=selected_items,
    )

    # 6. Source T1 pending post-T1 target (confirmed after t1_end)
    pend_tids = list(
        canonical_timeline.get(
            "pending_post_t1_target_transaction_ids",
            canonical_timeline.get("pending_post_t1_ato_transaction_ids", []),
        )
    )
    pend_df = src_t1_sorted[src_t1_sorted["transaction_id"].isin(pend_tids)]
    _append_axis_replay_items(
        pend_df.iloc[_select_even_indices(len(pend_df), n_pend_req)],
        category=f"{src_prefix}_emerging_{tgt_slug}_pending_post_t1",
        workflow_step="4_pending_post_t1_excluded_from_train",
        note=f"Late-April {target_pattern} whose confirmation lands in May; held out of train R8 to prevent leakage.",
        ev_by_tid=ev_by_tid,
        ax_feat_by_tid=src_feat_by_tid,
        round_schedule=round_schedule,
        chosen_tids=chosen_tids,
        selected_items=selected_items,
    )

    # 7. Recipient banks Val_May (strictly split='val', include_test=False)
    n_rec_gen = int(rec_counts.get("genuine", 0))
    n_rec_kf = int(rec_counts.get("known_fraud", 0))
    n_rec_emg = int(rec_counts.get("emerging_target", rec_counts.get("emerging_ato", 0)))
    for rbank in recipient_banks:
        rx, _, rm = load_bank_split(v2_dir, rbank, "val", include_test=False)
        rm_sorted = rm.sort_values(["timestamp", "transaction_id"], kind="mergesort").reset_index(drop=True)
        r_feat_by_tid = {str(tid): rx.iloc[i] for i, tid in enumerate(rm["transaction_id"].astype(str))}

        subsets = [
            (
                rm_sorted[rm_sorted["label"] == 0],
                n_rec_gen,
                "recipient_val_genuine",
                "RECIPIENT_VAL_GENUINE",
                "5_recipient_val_genuine_control",
                f"Held-out May genuine transaction at recipient bank {rbank} (false-alert control).",
            ),
            (
                rm_sorted[(rm_sorted["label"] == 1) & (rm_sorted["fraud_type"].fillna("") != target_pattern)],
                n_rec_kf,
                "recipient_val_known_fraud",
                "RECIPIENT_VAL_KNOWN_FRAUD",
                "5_recipient_val_known_fraud_retention",
                f"Held-out May known fraud at recipient bank {rbank} (known-pattern retention check).",
            ),
            (
                rm_sorted[rm_sorted["fraud_type"].fillna("") == target_pattern],
                n_rec_emg,
                f"recipient_val_emerging_{tgt_slug}",
                f"RECIPIENT_VAL_EMERGING_{tgt_slug.upper()}",
                f"5_recipient_val_emerging_{tgt_slug}_transfer",
                f"Held-out May emerging {target_pattern} at zero-exposure recipient bank {rbank} (FL transfer evaluation).",
            ),
        ]

        for sub_df, target_n, cat, outcome, w_step, note in subsets:
            picks = sub_df.iloc[_select_even_indices(len(sub_df), target_n)]
            for row in picks.itertuples(index=False):
                tid = str(row.transaction_id)
                occ_str = pd.Timestamp(row.timestamp).strftime("%Y-%m-%d %H:%M:%S")
                selected_items.append({
                    "transaction_id": tid,
                    "timestamp": occ_str,
                    "bank_id": str(row.bank_id),
                    "event_category": cat,
                    "features_series": r_feat_by_tid[tid],
                    "demo_metadata": {
                        "split": "val",
                        "phase": "Val_May",
                        "ground_truth_label": int(row.label),
                        "ground_truth_fraud_type": None if pd.isna(row.fraud_type) else str(row.fraud_type),
                        "occurred_at": occ_str,
                        "flagged_at": None,
                        "confirmed_at": None,
                        "review_outcome": outcome,
                        "confirmation_channel": "HELD_OUT_VALIDATION",
                        "eligible_from_round": "VAL_MAY_EVAL",
                        "pre_emergence_score": None,
                        "flagged_by_pre_emergence_model": False,
                        "expected_workflow_step": w_step,
                        "narrative_note": note,
                    },
                })

    # Assert strictly zero Test_Jun rows
    assert all(item["demo_metadata"]["split"] in {"train", "val"} for item in selected_items)
    assert all(item["demo_metadata"]["phase"] in {"T1_MarApr", "Val_May"} for item in selected_items)

    # Sort chronologically by (timestamp, transaction_id)
    selected_items.sort(key=lambda it: (it["timestamp"], it["transaction_id"]))
    needed_tids = {it["transaction_id"] for it in selected_items}

    json_records: list[dict[str, Any]] = []
    csv_rows: list[dict[str, Any]] = []

    if needed_tids:
        v1_tx = pd.read_csv(os.path.join(v1_dir, "transactions.csv"))
        v1_sub = v1_tx[v1_tx["transaction_id"].isin(needed_tids)].set_index("transaction_id")
        if len(v1_sub) != len(needed_tids):
            raise RuntimeError("Some replay transaction_ids were not found in dataset_v1/transactions.csv.")

        for idx, item in enumerate(selected_items, start=1):
            tid = item["transaction_id"]
            raw = v1_sub.loc[tid]
            tx_payload = {
                "transaction_id": str(tid),
                "timestamp": str(raw["timestamp"]),
                "bank_id": str(raw["bank_id"]),
                "sender_account_id": str(raw["sender_account_id"]),
                "receiver_account_id": str(raw["receiver_account_id"]),
                "amount": float(raw["amount"]),
                "currency": str(raw["currency"]),
                "transaction_type": str(raw["transaction_type"]),
                "merchant_category": str(raw["merchant_category"]),
            }
            assert list(tx_payload.keys()) == SCORING_TIME_COLUMNS

            feat_series = item["features_series"]
            feat_dict = {col: float(feat_series[col]) for col in FEATURE_COLUMNS}
            feat_ordered = [feat_dict[col] for col in FEATURE_COLUMNS]
            dm = item["demo_metadata"]

            json_records.append({
                "replay_index": idx,
                "event_category": item["event_category"],
                "transaction": tx_payload,
                "bank_local_features_ordered": feat_ordered,
                "bank_local_features": feat_dict,
                "demo_metadata": dm,
            })

            csv_rows.append({
                "replay_index": idx,
                "event_category": item["event_category"],
                "transaction_id": tx_payload["transaction_id"],
                "timestamp": tx_payload["timestamp"],
                "bank_id": tx_payload["bank_id"],
                **feat_dict,
                "flagged_at": dm["flagged_at"],
                "confirmed_at": dm["confirmed_at"],
                "review_outcome": dm["review_outcome"],
                "eligible_from_round": dm["eligible_from_round"],
                "expected_workflow_step": dm["expected_workflow_step"],
            })

    _write_json(output_json, json_records)
    csv_parent = os.path.dirname(os.path.abspath(output_csv))
    if csv_parent:
        os.makedirs(csv_parent, exist_ok=True)
    csv_cols = [
        "replay_index",
        "event_category",
        "transaction_id",
        "timestamp",
        "bank_id",
        *FEATURE_COLUMNS,
        "flagged_at",
        "confirmed_at",
        "review_outcome",
        "eligible_from_round",
        "expected_workflow_step",
    ]
    pd.DataFrame(csv_rows, columns=csv_cols).to_csv(output_csv, index=False)

    cat_counts = pd.Series([r["event_category"] for r in json_records]).value_counts().to_dict() if json_records else {}
    return {
        "n_replay_events": len(json_records),
        "json_path": output_json,
        "csv_path": output_csv,
        "category_counts": {str(k): int(v) for k, v in cat_counts.items()},
        "test_split_touched": False,
    }


def _apply_scenario_overrides(
    scenario_cfg: dict[str, Any],
    source_banks_override: Optional[Union[str, Sequence[str]]] = None,
    target_pattern_override: Optional[str] = None,
    confirmations_mode_override: Optional[str] = None,
    scorer_scope_override: Optional[str] = None,
    scenario_id_override: Optional[str] = None,
    exclude_co_tagged_override: Optional[bool] = None,
) -> dict[str, Any]:
    """
    Apply optional programmatic or CLI scenario overrides without mutating the source config dict.

    Use: Supports `--source-banks`, `--target-pattern`, `--confirmations-mode`, `--scorer-scope`,
         `--scenario-id`, and co-tag exclusion overrides cleanly on any base scenario JSON.
    How it works: Deep-copies `scenario_cfg`, applies overrides in order, updates `source_banks`,
                  `source_bank`, `recipient_banks`, and `known_patterns` consistently.
    Concepts: Non-destructive config override resolution.
    Places used: build_emerging_scenario().
    Output: Before: base config & optional overrides. After: normalized overridden config copy.
    """
    cfg = json.loads(json.dumps(scenario_cfg))
    if scenario_id_override:
        cfg["scenario_id"] = str(scenario_id_override)
    if target_pattern_override:
        tp = str(target_pattern_override)
        cfg["target_pattern"] = tp
        cfg["known_patterns"] = [p for p in _CANONICAL_ALL_PATTERNS if p != tp]
    if source_banks_override is not None:
        all_banks = [str(b) for b in cfg.get("all_banks", ["Axis", "HDFC", "ICICI", "Kotak", "SBI"])]
        src_list = normalize_source_banks(source_banks_override, all_banks)
        cfg["source_banks"] = src_list
        cfg["source_bank"] = src_list[0]
        cfg["recipient_banks"] = [b for b in all_banks if b not in set(src_list)]
    if confirmations_mode_override is not None:
        cfg["confirmations_mode"] = str(confirmations_mode_override)
    if scorer_scope_override is not None:
        cfg["scorer_scope"] = str(scorer_scope_override)
    if exclude_co_tagged_override is not None:
        cfg["exclude_co_tagged_target_from_known"] = bool(exclude_co_tagged_override)
    return cfg


def build_emerging_scenario(
    scenario_cfg_path: str = DEFAULT_SCENARIO_CFG,
    v1_dir: str = DEFAULT_V1_DIR,
    v2_dir: str = DEFAULT_V2_DIR,
    timeline_json: Optional[str] = DEFAULT_TIMELINE_JSON,
    source_banks_override: Optional[Union[str, Sequence[str]]] = None,
    target_pattern_override: Optional[str] = None,
    confirmations_mode_override: Optional[str] = None,
    scorer_scope_override: Optional[str] = None,
    scenario_id_override: Optional[str] = None,
    replay_json_override: Optional[str] = None,
    replay_csv_override: Optional[str] = None,
    exclude_co_tagged_override: Optional[bool] = None,
    scenarios_root: Optional[str] = None,
) -> dict[str, Any]:
    """
    Execute the complete Stage 4 Phase 4.2 & 4.3 generation, audit, and handoff pipeline.

    Use: End-to-end builder generating scenario configs, 8-round manifests across seeds,
         optional 5-bank local delayed confirmation feeds, independence audit, and P3 replay.
    How it works:
        1. Loads base scenario JSON, applies optional CLI/API overrides, and resolves dynamic `R4`.
        2. Runs `run_multi_seed_review_simulation()` (exporting `<scenario_dir>/feeds/*.json` when
           `confirmations_mode == "all_banks"`) and writes timeline JSON.
        3. Builds and saves per-seed manifests (`round_manifests_seed_{s}.json`) plus canonical
           `round_manifests.json`, `scenario_config.json`, `round_schedule.json`, and
           `independence_audit.json`.
        4. Exports chronological Person 3 replay `.json` and `.csv` without touching `Test_Jun`.
    Concepts: Reproducible multi-seed Stage 4 experimental protocol and leakage isolation.
    Places used: CLI `python -m src.fraud_ml.scenarios.emerging`, test_stage4_scenarios.
    Output: Before: dataset_v2 & scenario config. After: summary dictionary & all generated files.
    """
    raw_cfg = _read_json(scenario_cfg_path)
    scenario_cfg = _apply_scenario_overrides(
        raw_cfg,
        source_banks_override=source_banks_override,
        target_pattern_override=target_pattern_override,
        confirmations_mode_override=confirmations_mode_override,
        scorer_scope_override=scorer_scope_override,
        scenario_id_override=scenario_id_override,
        exclude_co_tagged_override=exclude_co_tagged_override,
    )
    scenario_id = str(scenario_cfg["scenario_id"])
    all_banks, source_banks, recipient_banks = resolve_scenario_banks(scenario_cfg)
    target_pattern = str(scenario_cfg["target_pattern"])
    confirmations_mode = str(scenario_cfg.get("confirmations_mode", "source_only"))
    scorer_scope = str(
        scenario_cfg.get("scorer_scope", "bank_local" if confirmations_mode == "all_banks" else "federated_t0")
    )
    exclude_co_tagged = bool(scenario_cfg.get("exclude_co_tagged_target_from_known", False))
    legacy_v1_schema = (
        confirmations_mode == "source_only"
        and "source_banks" not in scenario_cfg
        and "confirmations_mode" not in scenario_cfg
        and not exclude_co_tagged
    )

    base_scenarios_dir = scenarios_root or os.path.join(v2_dir, "scenarios")
    scenario_dir = os.path.join(base_scenarios_dir, scenario_id)
    os.makedirs(scenario_dir, exist_ok=True)

    round_schedule, first_target_ts = resolve_round_schedule(v2_dir, scenario_cfg)

    resolved_cfg = dict(scenario_cfg)
    resolved_cfg["source_bank"] = source_banks[0]
    if not legacy_v1_schema:
        resolved_cfg["source_banks"] = list(source_banks)
        resolved_cfg["recipient_banks"] = list(recipient_banks)
        resolved_cfg["all_banks"] = list(all_banks)
        resolved_cfg["confirmations_mode"] = confirmations_mode
        resolved_cfg["scorer_scope"] = scorer_scope
        resolved_cfg["exclude_co_tagged_target_from_known"] = exclude_co_tagged
        resolved_cfg["resolved_first_source_t1_target_ts"] = first_target_ts
    resolved_cfg["resolved_first_source_t1_ato_ts"] = first_target_ts
    resolved_cfg["rounds"] = round_schedule
    _write_json(os.path.join(scenario_dir, "scenario_config.json"), resolved_cfg)

    eff_timeline_json = timeline_json
    if eff_timeline_json is None:
        eff_timeline_json = (
            DEFAULT_TIMELINE_JSON
            if scenario_id == "emerging_ato_v1"
            else os.path.join(_ROOT, "evaluation", "results", f"stage4_review_timeline_{scenario_id}.json")
        )

    feeds_dir = os.path.join(scenario_dir, "feeds") if confirmations_mode == "all_banks" else None
    timeline = run_multi_seed_review_simulation(
        v2_dir=v2_dir,
        scenario_cfg=scenario_cfg,
        round_schedule=round_schedule,
        output_json=eff_timeline_json,
        feeds_dir=feeds_dir,
    )

    canonical_seed = int(scenario_cfg["canonical_seed"])
    seeds = [int(s) for s in scenario_cfg["seeds"]]
    per_seed_manifests: dict[int, dict[str, Any]] = {}

    for seed in seeds:
        manifest = build_round_manifests_for_seed(
            v2_dir=v2_dir,
            scenario_cfg=scenario_cfg,
            round_schedule=round_schedule,
            seed_timeline=timeline["per_seed"][str(seed)],
        )
        per_seed_manifests[seed] = manifest
        _write_json(os.path.join(scenario_dir, f"round_manifests_seed_{seed}.json"), manifest)

    canonical_manifest = per_seed_manifests[canonical_seed]
    _write_json(os.path.join(scenario_dir, "round_manifests.json"), canonical_manifest)

    # Compact round_schedule.json summarizing counts without raw transaction ID lists
    schedule_summary: dict[str, Any] = {
        "scenario_id": scenario_id,
        "scenario_version": str(scenario_cfg["scenario_version"]),
        "target_pattern": target_pattern,
        "source_bank": source_banks[0],
        "recipient_banks": list(recipient_banks),
        "first_source_t1_ato_ts": first_target_ts,
        "canonical_seed": canonical_seed,
        "seeds": seeds,
        "val_split_touched": False,
        "test_split_touched": False,
        "rounds": [
            {
                "round_id": r["round_id"],
                "round_index": r["round_index"],
                "stage": r["stage"],
                "phase": r["phase"],
                "cutoff": r["cutoff"],
                "description": r.get("description", ""),
                "canonical_bank_counts": {
                    b: {
                        k: v
                        for k, v in canonical_manifest["rounds"][r["round_id"]]["banks"][b].items()
                        if k != "transaction_ids"
                    }
                    for b in all_banks
                },
            }
            for r in round_schedule
        ],
        "multi_seed_ato_release_summary": {
            str(s): timeline["per_seed"][str(s)]["ato_cumulative_eligible_per_round"]
            for s in seeds
        },
        "multi_seed_pending_post_t1_ato": {
            str(s): timeline["per_seed"][str(s)]["pending_post_t1_ato_count"]
            for s in seeds
        },
    }
    if not legacy_v1_schema:
        schedule_summary.update({
            "source_banks": list(source_banks),
            "confirmations_mode": confirmations_mode,
            "scorer_scope": scorer_scope,
            "exclude_co_tagged_target_from_known": exclude_co_tagged,
            "first_source_t1_target_ts": first_target_ts,
        })
    _write_json(os.path.join(scenario_dir, "round_schedule.json"), schedule_summary)

    audit = run_independence_audit(
        v2_dir=v2_dir,
        scenario_cfg=scenario_cfg,
        canonical_manifest=canonical_manifest,
        output_json=os.path.join(scenario_dir, "independence_audit.json"),
    )

    replay_cfg = scenario_cfg["replay_export"]
    replay_json = replay_json_override or os.path.join(_ROOT, replay_cfg["output_json"])
    replay_csv = replay_csv_override or os.path.join(_ROOT, replay_cfg["output_csv"])
    replay_summary = build_person3_replay(
        v1_dir=v1_dir,
        v2_dir=v2_dir,
        scenario_cfg=resolved_cfg,
        canonical_timeline=timeline["per_seed"][str(canonical_seed)],
        output_json=replay_json,
        output_csv=replay_csv,
    )

    return {
        "scenario_dir": scenario_dir,
        "feeds_dir": feeds_dir,
        "source_banks": list(source_banks),
        "recipient_banks": list(recipient_banks),
        "target_pattern": target_pattern,
        "confirmations_mode": confirmations_mode,
        "first_source_t1_target_ts": first_target_ts,
        "first_source_t1_ato_ts": first_target_ts,
        "round_schedule_path": os.path.join(scenario_dir, "round_schedule.json"),
        "canonical_manifest_path": os.path.join(scenario_dir, "round_manifests.json"),
        "independence_audit_path": os.path.join(scenario_dir, "independence_audit.json"),
        "timeline_json_path": eff_timeline_json,
        "replay_summary": replay_summary,
        "timeline_aggregate": timeline["multi_seed_aggregate"],
        "independence_all_zero_overlap": audit["all_zero_overlap_verified"],
    }


def main(argv: Optional[Sequence[str]] = None) -> None:
    """
    Parse CLI arguments and run Stage 4 Phase 4.2 & 4.3 scenario generation pipeline.

    Use: Canonical CLI entrypoint `python -m src.fraud_ml.scenarios.emerging`.
    How it works: Parses config/directory paths plus optional `--source-banks`, `--target-pattern`,
                  `--confirmations-mode`, `--scorer-scope`, `--scenario-id`, `--replay-json`, and
                  `--replay-csv` flags, invokes `build_emerging_scenario()`, and prints summary.
    Concepts: Reproducible Stage 4 artifact generation from command line.
    Places used: `__main__` entrypoint.
    Output: Before: CLI flags or defaults. After: generated Stage 4 files + summary stdout.
    """
    parser = argparse.ArgumentParser(description="FedShield Stage 4 emerging-fraud scenario builder")
    parser.add_argument("--scenario-cfg", default=DEFAULT_SCENARIO_CFG)
    parser.add_argument("--v1-dir", default=DEFAULT_V1_DIR)
    parser.add_argument("--v2-dir", default=DEFAULT_V2_DIR)
    parser.add_argument("--timeline-json", default=None)
    parser.add_argument("--source-banks", nargs="+", default=None)
    parser.add_argument("--target-pattern", default=None)
    parser.add_argument("--confirmations-mode", choices=["source_only", "all_banks"], default=None)
    parser.add_argument("--scorer-scope", choices=["bank_local", "federated_t0"], default=None)
    parser.add_argument("--scenario-id", default=None)
    parser.add_argument("--replay-json", default=None)
    parser.add_argument("--replay-csv", default=None)
    parser.add_argument("--exclude-co-tagged", dest="exclude_co_tagged", action="store_true", default=None)
    parser.add_argument("--no-exclude-co-tagged", dest="exclude_co_tagged", action="store_false")
    args = parser.parse_args(argv)

    src_override: Optional[Union[str, Sequence[str]]] = None
    if args.source_banks is not None:
        src_override = [tok.strip() for arg in args.source_banks for tok in arg.split(",") if tok.strip()]

    res = build_emerging_scenario(
        scenario_cfg_path=args.scenario_cfg,
        v1_dir=args.v1_dir,
        v2_dir=args.v2_dir,
        timeline_json=args.timeline_json,
        source_banks_override=src_override,
        target_pattern_override=args.target_pattern,
        confirmations_mode_override=args.confirmations_mode,
        scorer_scope_override=args.scorer_scope,
        scenario_id_override=args.scenario_id,
        replay_json_override=args.replay_json,
        replay_csv_override=args.replay_csv,
        exclude_co_tagged_override=args.exclude_co_tagged,
    )
    agg = res["timeline_aggregate"]
    print(f"[OK] Stage 4 emerging scenario built -> {res['scenario_dir']}")
    print(
        f"     Sources={res['source_banks']} | Target={res['target_pattern']} "
        f"| Mode={res['confirmations_mode']} | First T1 target={res['first_source_t1_target_ts']}"
    )
    print(
        f"     Multi-seed target cumulative (mean R4..R8): "
        f"{agg['mean_ato_cumulative_per_round']} | pending_post_t1={agg['mean_pending_post_t1_ato']}"
    )
    print(
        f"     Independence audit zero-overlap={res['independence_all_zero_overlap']} | "
        f"P3 replay events={res['replay_summary']['n_replay_events']}"
    )


if __name__ == "__main__":
    main()
