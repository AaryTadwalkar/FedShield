"""
live_eval.py — Reproducible streaming live-API evaluation and M1–M4 ablation runner.

What this file does:
    Loads Contract G warm-up history directly into SQLite (zero `/transactions/score` calls
    and zero mutations during warm-up), streams chronological `(timestamp, transaction_id)`
    evaluation-split transactions through authenticated `POST /transactions/score`, audits
    mutually exclusive accounting and dual coverage, verifies offline Parquet score parity,
    evaluates `M1`..`M4` ablations with explicit `PrivacyScope`, and writes JSON reports.

Overall design:
    - Isolates `M3` (`bank_local_alert_relay`) and optional `M4` (`centralized_graph_sim`) onto
      separate SQLite files so non-private centralized simulation never pollutes bank-local DBs.
    - When `M3` runs alongside `M1`/`M2` in-process without `--strict-separate-passes`, extracts
      `M1` (`model_alert`) and `M2` (`policy(fraud_risk_score, 0.0)`) directly from `M3`'s live
      HTTP `fraud_risk_score` outputs (since causal history queries `ORIGINATED` rows invariant
      to downstream policy/graph outcomes), while also supporting full separate HTTP passes.
    - Computes Tier 1 (AUPRC, ROC-AUC), Tier 2 (recall@FPR, macro/worst-bank, 6-pattern,
      known retention vs. emerging ATO transfer), Tier 3 (Contract I INR + latency + peak RSS).

Elements:
    _get_peak_rss_mb, _classify_422_subcategory, load_profile_split_rows
    load_warmup_history_into_db, compute_mode_metrics, verify_offline_parquet_parity
    run_live_evaluation, main

Final output:
    `evaluation/results/person3_live_eval_<profile>.json` + optional DB `experiment_runs` upsert.
"""

import argparse
import csv
import ctypes
from dataclasses import dataclass
from datetime import datetime
import json
from pathlib import Path
import sys
import tempfile
import time
from typing import Any, Callable, Optional, Sequence

import numpy as np
import pandas as pd
import requests
from sqlalchemy import delete

from backend.app.config import (
    PROJECT_ROOT,
    AppSettings,
    ProfileSpec,
    get_ablation_spec,
    get_settings,
)
from backend.app.main import create_app
from backend.app.services.decision_policy import DecisionPolicyService
from backend.app.services.model_registry import ModelRegistry
from db.database import create_session_factory, create_sqlite_engine, init_db
from db.seed import seed_accounts_for_profile
from evaluation.ingest_results import ingest_person3_live_eval
from shared.asgi_client import ASGITestClient
from shared.db_models import (
    Account,
    AccountHoldReason,
    CrossBankAlert,
    DecisionAction,
    FraudPrediction,
    ReviewerFeedback,
    Transaction,
)
from shared.schemas import (
    AblationMode,
    BankId,
    DecisionType,
    EvaluationAccountingSummary,
    LedgerEntryRole,
    PrivacyScope,
    ProfileId,
    TransactionStatus,
)
from src.fraud_ml.evaluation.metrics import evaluate_binary_predictions
from src.fraud_ml.features.feature_engineering import FEATURE_COLUMNS

DEFAULT_ABLATE_MODES: tuple[str, ...] = (
    AblationMode.M1_MODEL_ONLY.value,
    AblationMode.M2_POLICY_ONLY.value,
    AblationMode.M3_POLICY_BANK_LOCAL_GRAPH.value,
    AblationMode.M4_POLICY_CENTRALIZED_GRAPH_SIM.value,
)
BANK_NAMES: tuple[str, ...] = ("Axis", "HDFC", "ICICI", "Kotak", "SBI")
RECIPIENT_BANKS: tuple[str, ...] = ("HDFC", "ICICI", "Kotak", "SBI")
EMERGING_PATTERN_NAME = "possible_account_takeover"
SUBCATEGORY_KEYS: tuple[str, ...] = (
    "same_second_ambiguous",
    "same_second_order_conflict",
    "self_transfer",
    "unknown_account_or_vocab",
    "other_schema_invalid",
)


@dataclass
class _StreamRunOutput:
    """
    Internal container for one completed HTTP streaming pass over evaluation rows.

    Use: Carries per-transaction HTTP responses, accounting counters, latencies, and parity data.
    What this class contains: Accounting summary, latency stats, peak RSS, and scored row lists.
    Technologies used and why: Standard `@dataclass` avoiding untyped tuple proliferation.
    Key design and overall design: Aligns every scored index 1:1 with metadata and amount vectors.
    """

    ablation_mode: str
    privacy_scope: str
    graph_mode: str
    graph_weight: float
    accounting: EvaluationAccountingSummary
    latency_ms: dict[str, float]
    peak_rss_mb: float
    scored_rows: list[dict[str, Any]]
    meta_rows: list[dict[str, Any]]
    offline_parity: dict[str, Any]
    alerts_emitted_count: int


class _Win32ProcessMemoryCounters(ctypes.Structure):
    """
    Win32 `PROCESS_MEMORY_COUNTERS` ctypes struct for peak RSS inspection.

    Use: Reads `PeakWorkingSetSize` on Windows without external `psutil`.
    What this class contains: Standard Windows `psapi.GetProcessMemoryInfo` C fields.
    Technologies used and why: Stdlib `ctypes.Structure` keeps runtime dependencies minimal.
    Key design and overall design: Bound cleanly to `GetCurrentProcess()`.
    """

    _fields_ = [
        ("cb", ctypes.c_uint32),
        ("PageFaultCount", ctypes.c_uint32),
        ("PeakWorkingSetSize", ctypes.c_size_t),
        ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t),
        ("PeakPagefileUsage", ctypes.c_size_t),
    ]


def _get_peak_rss_mb() -> float:
    """
    Return current process peak working set (Windows) or max RSS (POSIX) in MiB.

    Use: Captures Section 6 memory efficiency telemetry without mandatory external psutil.
    How it works: Invokes Win32 `GetProcessMemoryInfo` via `ctypes` on Windows, or `resource`
                  on UNIX platforms, falling back to `0.0` only if OS headers fail.
    Concepts: Cross-platform lightweight OS resource accounting.
    Places used: `evaluation/live_eval.py`.
    Output: Before: live OS process. After: float megabytes (`PeakWorkingSetSize / 1024**2`).
    """
    if sys.platform == "win32":
        counters = _Win32ProcessMemoryCounters()
        counters.cb = ctypes.sizeof(_Win32ProcessMemoryCounters)
        k32 = ctypes.windll.kernel32
        k32.GetCurrentProcess.restype = ctypes.c_void_p
        k32.K32GetProcessMemoryInfo.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(_Win32ProcessMemoryCounters),
            ctypes.c_uint32,
        ]
        k32.K32GetProcessMemoryInfo.restype = ctypes.c_int
        proc = k32.GetCurrentProcess()
        if k32.K32GetProcessMemoryInfo(proc, ctypes.byref(counters), counters.cb):
            return round(float(counters.PeakWorkingSetSize) / (1024.0 * 1024.0), 2)
        return 0.0
    try:
        import resource

        usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        divisor = 1024.0 * 1024.0 if sys.platform == "darwin" else 1024.0
        return round(float(usage) / divisor, 2)
    except Exception:
        return 0.0


def _classify_422_subcategory(detail_text: str) -> str:
    """
    Map an HTTP 422 response detail string onto one frozen rejection subcategory key.

    Use: Preserves auditable rejection transparency inside `EvaluationAccountingSummary`.
    How it works: Matches explicit error prefixes emitted by `schemas.py` and `feature_history.py`.
    Concepts: Exhaustive mutually exclusive failure taxonomy.
    Places used: `_stream_transactions_pass()`.
    Output: Before: HTTP 422 body text. After: one key in `SUBCATEGORY_KEYS`.
    """
    for key in (
        "same_second_ambiguous",
        "same_second_order_conflict",
        "self_transfer",
        "unknown_account_or_vocab",
    ):
        if key in detail_text:
            return key
    return "other_schema_invalid"


def load_profile_split_rows(
    profile: ProfileSpec,
    max_rows: int = 0,
) -> tuple[list[dict[str, str]], list[dict[str, str]], dict[str, dict[str, Any]], int, int]:
    """
    Load warm-up rows, chronologically ordered eval rows, metadata lookup, and exclusion count.

    Use: Ensures evaluation uses exact profile boundaries and keeps labels strictly out of API calls.
    How it works: Reads `raw_dataset_dir/transactions.csv` & `evaluation_metadata.csv`, partitions
                  by `[warmup_start, warmup_end_exclusive)` and `[eval_start, eval_end_exclusive)`,
                  counts excluded rows `>= eval_end_exclusive`, and sorts by `(timestamp, tx_id)`.
    Concepts: Contract G non-scoring warmup separation + deterministic causality sorting.
    Places used: `run_live_evaluation()`, Stage 6 evaluation unit tests.
    Output: Before: `ProfileSpec` + cap. After: `(warmup_rows, eval_rows, meta_map, full_eval_cnt, excluded_cnt)`.
    """
    raw_dir = profile.resolve_path(profile.raw_dataset_dir)
    meta_by_tid: dict[str, dict[str, Any]] = {}
    with open(raw_dir / "evaluation_metadata.csv", "r", encoding="utf-8", newline="") as mfh:
        for mrow in csv.DictReader(mfh):
            meta_by_tid[mrow["transaction_id"]] = {
                "label": int(mrow["label"]),
                "fraud_type": str(mrow["fraud_type"]) if mrow.get("fraud_type") else "genuine",
                "pattern_tags": str(mrow.get("pattern_tags", "")),
                "campaign_id": str(mrow.get("campaign_id", "")),
            }

    warmup_rows: list[dict[str, str]] = []
    eval_rows: list[dict[str, str]] = []
    excluded_after_eval = 0

    with open(raw_dir / "transactions.csv", "r", encoding="utf-8", newline="") as tfh:
        for row in csv.DictReader(tfh):
            ts_str = row["timestamp"]
            if profile.warmup_start <= ts_str < profile.warmup_end_exclusive:
                warmup_rows.append(row)
            elif profile.eval_start <= ts_str < profile.eval_end_exclusive:
                eval_rows.append(row)
            elif ts_str >= profile.eval_end_exclusive:
                excluded_after_eval += 1

    warmup_rows.sort(key=lambda r: (r["timestamp"], r["transaction_id"]))
    eval_rows.sort(key=lambda r: (r["timestamp"], r["transaction_id"]))
    full_eval_count = len(eval_rows)
    if max_rows > 0:
        eval_rows = eval_rows[:max_rows]
    return warmup_rows, eval_rows, meta_by_tid, full_eval_count, excluded_after_eval


def load_warmup_history_into_db(
    db_url: str,
    profile: ProfileSpec,
    warmup_rows: list[dict[str, str]],
) -> int:
    """
    Reset transactional ledger tables and load Contract G warm-up rows directly into SQLite.

    Use: Populates prior bank-local `ORIGINATED` history without API calls, alerts, or balance edits.
    How it works: Initializes DDL, clears old operational rows (preserving `experiment_runs`),
                  re-seeds profile accounts (`seed_accounts_for_profile`), and bulk-inserts mapped
                  `Transaction` dicts in batches (`is_warmup=True`, `entry_role=ORIGINATED`).
    Concepts: Fast zero-prediction causal history priming.
    Places used: `run_live_evaluation()`, Stage 6 evaluation unit tests.
    Output: Before: DB URL + sorted warm-up list. After: count of inserted warm-up rows.
    """
    engine = create_sqlite_engine(db_url)
    try:
        init_db(engine)
        factory = create_session_factory(engine)
        with factory() as session:
            for model_cls in (
                ReviewerFeedback,
                DecisionAction,
                FraudPrediction,
                CrossBankAlert,
                AccountHoldReason,
                Transaction,
                Account,
            ):
                session.execute(delete(model_cls))
            session.commit()

            seed_accounts_for_profile(session, profile)
            mappings = [
                {
                    "transaction_id": r["transaction_id"],
                    "timestamp": datetime.fromisoformat(r["timestamp"]),
                    "origin_bank_id": r["bank_id"],
                    "ledger_bank_id": r["bank_id"],
                    "entry_role": LedgerEntryRole.ORIGINATED.value,
                    "sender_account_id": r["sender_account_id"],
                    "receiver_account_id": r["receiver_account_id"],
                    "amount": float(r["amount"]),
                    "currency": r["currency"],
                    "transaction_type": r["transaction_type"],
                    "merchant_category": r["merchant_category"],
                    "status": TransactionStatus.COMPLETED.value,
                    "request_payload_hash": None,
                    "is_warmup": True,
                    "profile_id": profile.profile_id.value,
                    "dataset_version": profile.dataset_version,
                    "expires_at": None,
                }
                for r in warmup_rows
            ]
            batch_size = 5000
            for idx in range(0, len(mappings), batch_size):
                session.bulk_insert_mappings(Transaction, mappings[idx : idx + batch_size])
            session.commit()
        return len(warmup_rows)
    finally:
        engine.dispose()


def verify_offline_parquet_parity(
    settings: AppSettings,
    scored_rows: list[dict[str, Any]],
    sample_limit: int = 100,
) -> dict[str, Any]:
    """
    Compare live API `fraud_risk_score` predictions against offline bank-local Parquet features.

    Use: Proves zero silent divergence between SQLite bank-local causal extraction and offline Parquet sets.
    How it works: Loads aligned `v2/banks/{bank}/{val,test}_{features,metadata}.parquet` per bank,
                  picks up to `sample_limit` scored rows balanced across banks, executes standalone
                  `ModelRegistry.score_features` on exact 33 `FEATURE_COLUMNS`, and computes max diff.
    Concepts: Cross-bank balanced live-vs-offline bank-local feature parity verification.
    Places used: `run_live_evaluation()`, Stage 6 parity tests.
    Output: Before: live response samples + profile settings. After: `{checked_count, max_abs_diff, passed}`.
    """
    if not scored_rows or sample_limit <= 0:
        return {"checked_count": 0, "max_abs_diff": 0.0, "passed": True}

    banks_dir = settings.profile.resolve_path(settings.profile.derived_dataset_dir) / "banks"
    split_prefix = (
        "val"
        if settings.profile.profile_id == ProfileId.FEDERATED_DEMO_DEV101
        else "test"
    )

    bank_frames: dict[str, tuple[pd.DataFrame, dict[str, int]]] = {}
    for bname in BANK_NAMES:
        feat_path = banks_dir / bname / f"{split_prefix}_features.parquet"
        meta_path = banks_dir / bname / f"{split_prefix}_metadata.parquet"
        if not feat_path.is_file() or not meta_path.is_file():
            return {"checked_count": 0, "max_abs_diff": 0.0, "passed": False, "error": f"Missing {feat_path}"}
        feat_df = pd.read_parquet(feat_path)
        meta_tids = pd.read_parquet(meta_path, columns=["transaction_id"])["transaction_id"].astype(str)
        bank_frames[bname] = (feat_df, {tid: idx for idx, tid in enumerate(meta_tids.tolist())})

    by_bank: dict[str, list[dict[str, Any]]] = {b: [] for b in BANK_NAMES}
    for item in scored_rows:
        bname = item["bank_id"]
        if bname in bank_frames and item["transaction_id"] in bank_frames[bname][1]:
            by_bank.setdefault(bname, []).append(item)

    per_bank_quota = max(1, sample_limit // len(BANK_NAMES))
    sampled: list[dict[str, Any]] = []
    for bname in BANK_NAMES:
        sampled.extend(by_bank.get(bname, [])[:per_bank_quota])
    if len(sampled) < sample_limit:
        seen = {s["transaction_id"] for s in sampled}
        for item in scored_rows:
            if len(sampled) >= sample_limit:
                break
            bname = item["bank_id"]
            if (
                item["transaction_id"] not in seen
                and bname in bank_frames
                and item["transaction_id"] in bank_frames[bname][1]
            ):
                sampled.append(item)
                seen.add(item["transaction_id"])

    registry = ModelRegistry(settings.profile, auto_load=True)
    max_diff = 0.0
    for item in sampled:
        bname = item["bank_id"]
        feat_df, tid_to_pos = bank_frames[bname]
        row_pos = tid_to_pos[item["transaction_id"]]
        feat_row = feat_df.iloc[row_pos]
        feat_dict = {col: float(feat_row[col]) for col in FEATURE_COLUMNS}
        off_out = registry.score_features(BankId(bname), feat_dict)
        diff = abs(float(item["fraud_risk_score"]) - float(off_out.fraud_risk_score))
        if diff > max_diff:
            max_diff = diff

    return {
        "checked_count": len(sampled),
        "max_abs_diff": float(max_diff),
        "tolerance": 1e-4,
        "passed": bool(max_diff <= 1e-4),
    }


def _dispatch_eval_rows(
    post_fn: Callable[[str, dict[str, str], dict[str, Any]], Any],
    eval_rows: list[dict[str, str]],
    meta_by_tid: dict[str, dict[str, Any]],
    key_for_bank: dict[str, str],
    *,
    checkpoint_fn: Optional[Callable[[int], None]] = None,
) -> tuple[dict[str, int], dict[str, int], list[float], list[dict[str, Any]], list[dict[str, Any]], int]:
    """
    Post every row in `eval_rows` via `post_fn` and accumulate mutually exclusive outcome metrics.

    Use: Separates HTTP submission loop cleanly from lifecycle management in `_stream_transactions_pass`.
    How it works: Authenticates per bank, tracks per-call milliseconds, invokes optional periodic
                  WAL checkpoint callback every 2,000 rows, partitions response status codes into
                  mutually exclusive buckets, and stores aligned scored responses and eval metadata.
    Concepts: Clean HTTP transport abstraction without nested closure clutter.
    Places used: `_stream_transactions_pass()`.
    Output: Before: transport callback + eval stream. After: `(counts, subcats, latencies, scored, meta, alerts)`.
    """
    counts = {
        "scored_unique": 0,
        "valid_idempotent_replay": 0,
        "rejected_auth_or_ownership": 0,
        "rejected_schema_or_contract": 0,
        "rejected_idempotency_conflict": 0,
        "errored_runtime": 0,
    }
    subcats: dict[str, int] = {k: 0 for k in SUBCATEGORY_KEYS}
    latencies: list[float] = []
    scored_rows: list[dict[str, Any]] = []
    meta_rows: list[dict[str, Any]] = []
    alerts_emitted = 0

    for idx_row, r in enumerate(eval_rows, start=1):
        payload = {
            "transaction_id": r["transaction_id"],
            "timestamp": r["timestamp"],
            "bank_id": r["bank_id"],
            "sender_account_id": r["sender_account_id"],
            "receiver_account_id": r["receiver_account_id"],
            "amount": float(r["amount"]),
            "currency": r["currency"],
            "transaction_type": r["transaction_type"],
            "merchant_category": r["merchant_category"],
        }
        headers = {"X-Bank-Api-Key": key_for_bank[r["bank_id"]]}
        t0 = time.perf_counter()
        try:
            resp = post_fn("/transactions/score", headers, payload)
        except Exception:
            latencies.append((time.perf_counter() - t0) * 1000.0)
            counts["errored_runtime"] += 1
            continue
        latencies.append((time.perf_counter() - t0) * 1000.0)

        sc = int(resp.status_code)
        if sc == 200:
            body = resp.json()
            if body.get("is_replay"):
                counts["valid_idempotent_replay"] += 1
            else:
                counts["scored_unique"] += 1
                alerts_emitted += len(body.get("cross_bank_alerts_emitted", []))
                mo = body["model_output"]
                scored_rows.append(
                    {
                        "transaction_id": r["transaction_id"],
                        "bank_id": r["bank_id"],
                        "amount": float(r["amount"]),
                        "fraud_risk_score": float(mo["fraud_risk_score"]),
                        "applied_threshold": float(mo["applied_threshold"]),
                        "model_alert": bool(mo["model_alert"]),
                        "graph_signal": float(body["graph_signal"]),
                        "risk_score": float(body["risk_score"]),
                        "decision": str(body["decision"]),
                        "privacy_scope": str(body["privacy_scope"]),
                    }
                )
                m_info = meta_by_tid[r["transaction_id"]]
                meta_rows.append(
                    {
                        "transaction_id": r["transaction_id"],
                        "bank_id": r["bank_id"],
                        "amount": float(r["amount"]),
                        "label": int(m_info["label"]),
                        "fraud_type": str(m_info["fraud_type"]),
                    }
                )
        elif sc in (401, 403):
            counts["rejected_auth_or_ownership"] += 1
        elif sc == 409:
            counts["rejected_idempotency_conflict"] += 1
        elif sc == 422:
            counts["rejected_schema_or_contract"] += 1
            subk = _classify_422_subcategory(resp.text)
            subcats[subk] = subcats.get(subk, 0) + 1
        else:
            counts["errored_runtime"] += 1

        if checkpoint_fn is not None and (idx_row % 2000 == 0):
            checkpoint_fn(idx_row)

    return counts, subcats, latencies, scored_rows, meta_rows, alerts_emitted


def _stream_transactions_pass(
    settings: AppSettings,
    eval_rows: list[dict[str, str]],
    meta_by_tid: dict[str, dict[str, Any]],
    warmup_rows: list[dict[str, str]],
    *,
    ablation_mode: AblationMode,
    base_url: Optional[str] = None,
    verify_offline_sample: int = 100,
) -> _StreamRunOutput:
    """
    Execute one chronological live `POST /transactions/score` stream for one ablation mode.

    Use: Drives HTTP scoring end-to-end (in-process `ASGITestClient` or HTTP `base_url`) with warm-up.
    How it works: Seeds warm-up history directly into `settings.sqlite_url`, opens client session,
                  posts raw TX payloads with per-bank `X-Bank-Api-Key`, records mutually exclusive
                  HTTP outcome buckets and latencies, builds validated `EvaluationAccountingSummary`,
                  and runs `verify_offline_parquet_parity()`.
    Concepts: Contract G warm-up isolation + chronological non-label streaming + accounting audit.
    Places used: `run_live_evaluation()`.
    Output: Before: configured `AppSettings` and eval rows. After: `_StreamRunOutput`.
    """
    if not base_url:
        load_warmup_history_into_db(settings.sqlite_url, settings.profile, warmup_rows)

    key_for_bank = {bank.value: key for key, bank in settings.bank_api_keys.items()}
    for bname, dkey in [
        ("Axis", "fedshield-dev-axis-key"),
        ("HDFC", "fedshield-dev-hdfc-key"),
        ("ICICI", "fedshield-dev-icici-key"),
        ("Kotak", "fedshield-dev-kotak-key"),
        ("SBI", "fedshield-dev-sbi-key"),
    ]:
        key_for_bank.setdefault(bname, dkey)

    if base_url:
        sess = requests.Session()
        try:
            clean_base = base_url.rstrip("/")
            counts, subcats, latencies, scored_rows, meta_rows, alerts_emitted = _dispatch_eval_rows(
                lambda path, hdr, js: sess.post(f"{clean_base}{path}", headers=hdr, json=js, timeout=30.0),
                eval_rows,
                meta_by_tid,
                key_for_bank,
            )
        finally:
            sess.close()
    else:
        app = create_app(settings=settings, auto_load_model=True)
        try:
            def _wal_checkpoint(_n: int) -> None:
                """
                Periodically truncate SQLite WAL during multi-thousand-row streams on Windows.

                Use: Keeps `-wal` bounded below a few MB so NTFS WAL index scans never degrade throughput.
                How it works: Runs `PRAGMA wal_checkpoint(TRUNCATE)` on a short SQLAlchemy connection.
                Concepts: Bounded WAL maintenance under sustained single-writer HTTP loads.
                Places used: `_stream_transactions_pass()`.
                Output: Before: growing `-wal` journal. After: checkpointed clean main DB file.
                """
                with app.state.engine.connect() as conn:
                    conn.exec_driver_sql("PRAGMA wal_checkpoint(TRUNCATE)")

            with ASGITestClient(app) as client:
                counts, subcats, latencies, scored_rows, meta_rows, alerts_emitted = _dispatch_eval_rows(
                    lambda path, hdr, js: client.post(path, headers=hdr, json=js),
                    eval_rows,
                    meta_by_tid,
                    key_for_bank,
                    checkpoint_fn=_wal_checkpoint,
                )
        finally:
            app.state.engine.dispose()

    total_rows = len(eval_rows)
    submitted = total_rows
    eligible_unique = max(0, total_rows - counts["valid_idempotent_replay"])
    unique_cov = float(counts["scored_unique"] / max(eligible_unique, 1)) if eligible_unique else 1.0
    op_cov = (
        float((counts["scored_unique"] + counts["valid_idempotent_replay"]) / max(submitted, 1))
        if submitted
        else 1.0
    )
    accounting = EvaluationAccountingSummary(
        total_dataset_rows=total_rows,
        skipped_pre_submit=0,
        submitted_to_api=submitted,
        scored_unique=counts["scored_unique"],
        valid_idempotent_replay=counts["valid_idempotent_replay"],
        rejected_auth_or_ownership=counts["rejected_auth_or_ownership"],
        rejected_schema_or_contract=counts["rejected_schema_or_contract"],
        rejected_idempotency_conflict=counts["rejected_idempotency_conflict"],
        errored_runtime=counts["errored_runtime"],
        rejection_subcategories={k: v for k, v in subcats.items() if v > 0},
        eligible_unique_submitted=eligible_unique,
        unique_scoring_coverage=unique_cov,
        operational_processing_coverage=op_cov,
    )

    lat_arr = np.asarray(latencies, dtype=np.float64) if latencies else np.asarray([0.0])
    latency_stats = {
        "count": int(len(latencies)),
        "median_ms": float(np.median(lat_arr)),
        "mean_ms": float(np.mean(lat_arr)),
        "p95_ms": float(np.percentile(lat_arr, 95)),
        "max_ms": float(np.max(lat_arr)),
    }
    parity = verify_offline_parquet_parity(settings, scored_rows, sample_limit=verify_offline_sample)
    return _StreamRunOutput(
        ablation_mode=ablation_mode.value,
        privacy_scope=settings.privacy_scope.value,
        graph_mode=settings.graph_mode.value,
        graph_weight=float(settings.graph_weight),
        accounting=accounting,
        latency_ms=latency_stats,
        peak_rss_mb=_get_peak_rss_mb(),
        scored_rows=scored_rows,
        meta_rows=meta_rows,
        offline_parity=parity,
        alerts_emitted_count=alerts_emitted,
    )


def _compute_binary_confusion_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, Any]:
    """
    Compute exact thresholded confusion counts, precision, recall, F1, and FPR for `y_pred`.

    Use: Handles bank-specific `M1` thresholds and policy `HOLD|BLOCK` decisions uniformly.
    How it works: Tallies TN, FP, FN, TP via NumPy boolean masks and derives rates safely.
    Concepts: Zero-division-guarded confusion evaluation.
    Places used: `compute_mode_metrics()`.
    Output: Before: binary vectors `y_true`, `y_pred`. After: metrics dict.
    """
    yt = y_true.astype(bool)
    yp = y_pred.astype(bool)
    tp = int(np.sum(yt & yp))
    fp = int(np.sum((~yt) & yp))
    fn = int(np.sum(yt & (~yp)))
    tn = int(np.sum((~yt) & (~yp)))
    prec = float(tp / max(tp + fp, 1)) if (tp + fp) > 0 else 0.0
    rec = float(tp / max(tp + fn, 1)) if (tp + fn) > 0 else 0.0
    f1_val = float(2.0 * tp / max(2 * tp + fp + fn, 1)) if (2 * tp + fp + fn) > 0 else 0.0
    fpr = float(fp / max(fp + tn, 1)) if (fp + tn) > 0 else 0.0
    return {
        "precision": prec,
        "recall": rec,
        "f1": f1_val,
        "fpr": fpr,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
    }


def compute_mode_metrics(
    mode: AblationMode,
    scored_rows: list[dict[str, Any]],
    meta_rows: list[dict[str, Any]],
    *,
    alerts_emitted_count: int = 0,
    privacy_scope_override: Optional[str] = None,
) -> dict[str, Any]:
    """
    Compute Tier 1, Tier 2, Tier 3, per-bank, and 6-pattern metrics for one ablation mode.

    Use: Produces uniform non-conflated comparisons across `M1`, `M2`, `M3`, and `M4`.
    How it works: Selects the mode's score (`fraud_risk_score` vs `risk_score`), action vector
                  (`model_alert` for `M1`; `HOLD|BLOCK` for `M2`–`M4`), calls Person 1's shared
                  `evaluate_binary_predictions()`, calculates per-bank/macro/worst metrics, known vs.
                  recipient-bank emerging ATO recall, and Contract I protected/friction INR totals.
    Concepts: Strict separation of calibrated ranking performance vs. policy/graph heuristics.
    Places used: `run_live_evaluation()`, Stage 6 evaluation unit tests.
    Output: Before: aligned live scores + eval metadata. After: structured ablation metrics dict.
    """
    spec = get_ablation_spec(mode)
    privacy_scope = privacy_scope_override or spec["privacy_scope"].value  # type: ignore[union-attr]
    if not scored_rows:
        return {
            "ablation_mode": mode.value,
            "privacy_scope": privacy_scope,
            "non_private_simulation": privacy_scope == PrivacyScope.NON_PRIVATE_CENTRALIZED_SIMULATION.value,
            "graph_mode": spec["graph_mode"].value,  # type: ignore[union-attr]
            "graph_weight": float(spec["graph_weight"]),  # type: ignore[arg-type]
            "overall": {},
            "per_bank": {},
            "per_pattern": {},
        }

    meta_df = pd.DataFrame(meta_rows)
    y_true = meta_df["label"].to_numpy(dtype=np.int64)
    amounts = meta_df["amount"].to_numpy(dtype=np.float64)
    banks = meta_df["bank_id"].to_numpy(dtype=str)
    fraud_types = meta_df["fraud_type"].to_numpy(dtype=str)

    if mode == AblationMode.M1_MODEL_ONLY:
        scores = np.asarray([float(r["fraud_risk_score"]) for r in scored_rows], dtype=np.float64)
        y_pred = np.asarray([bool(r["model_alert"]) for r in scored_rows], dtype=bool)
        decisions = np.asarray(
            [DecisionType.BLOCK.value if flag else DecisionType.APPROVE.value for flag in y_pred],
            dtype=str,
        )
        ref_thr = float(np.median([float(r["applied_threshold"]) for r in scored_rows]))
        thr_basis = "per_bank_calibrated_model_threshold"
    elif mode == AblationMode.M2_POLICY_ONLY:
        scores = np.asarray([float(r["fraud_risk_score"]) for r in scored_rows], dtype=np.float64)
        policy_svc = DecisionPolicyService(get_settings().policy)
        decisions = np.asarray(
            [policy_svc.evaluate_policy(float(sc), graph_signal=0.0, graph_weight=0.0).decision.value for sc in scores],
            dtype=str,
        )
        y_pred = np.isin(decisions, [DecisionType.HOLD.value, DecisionType.BLOCK.value])
        ref_thr = float(policy_svc.config.step_up_upper)
        thr_basis = "policy_hold_or_block_ge_0.70_no_graph"
    else:
        scores = np.asarray([float(r["risk_score"]) for r in scored_rows], dtype=np.float64)
        decisions = np.asarray([str(r["decision"]) for r in scored_rows], dtype=str)
        y_pred = np.isin(decisions, [DecisionType.HOLD.value, DecisionType.BLOCK.value])
        ref_thr = 0.70
        thr_basis = f"policy_hold_or_block_ge_0.70_with_{spec['graph_mode'].value}"  # type: ignore[union-attr]

    base_eval = evaluate_binary_predictions(
        y_true, scores, threshold=ref_thr, fpr_targets=(0.01, 0.02, 0.05)
    )
    conf = _compute_binary_confusion_metrics(y_true, y_pred)
    base_eval.update(conf)
    base_eval["threshold_basis"] = thr_basis

    decision_counts = {
        d.value: int(np.sum(decisions == d.value)) for d in DecisionType
    }
    any_friction_pred = decisions != DecisionType.APPROVE.value
    base_eval["decision_counts"] = decision_counts
    base_eval["any_friction_metrics"] = _compute_binary_confusion_metrics(y_true, any_friction_pred)

    # Tier 3 Contract I INR economic values
    is_fraud = y_true == 1
    is_gen = y_true == 0
    is_step_up = decisions == DecisionType.STEP_UP.value
    is_hold_or_block = np.isin(decisions, [DecisionType.HOLD.value, DecisionType.BLOCK.value])
    protected_inr = float(np.sum(amounts[is_fraud & y_pred]))
    step_up_fraud_inr = float(np.sum(amounts[is_fraud & is_step_up]))
    false_hold_block_inr = float(np.sum(amounts[is_gen & is_hold_or_block]))
    false_step_up_inr = float(np.sum(amounts[is_gen & is_step_up]))
    friction_inr = float(false_hold_block_inr + false_step_up_inr)
    base_eval["protected_amount_inr"] = protected_inr
    base_eval["step_up_caught_fraud_inr"] = step_up_fraud_inr
    base_eval["false_hold_or_block_inr"] = false_hold_block_inr
    base_eval["false_step_up_inr"] = false_step_up_inr
    base_eval["friction_amount_inr"] = friction_inr
    base_eval["alerts_emitted_count"] = int(alerts_emitted_count) if mode in (
        AblationMode.M3_POLICY_BANK_LOCAL_GRAPH,
        AblationMode.M4_POLICY_CENTRALIZED_GRAPH_SIM,
    ) else 0

    # Per-bank breakdown
    per_bank: dict[str, dict[str, Any]] = {}
    bank_recalls: list[float] = []
    bank_fprs: list[float] = []
    for bname in BANK_NAMES:
        bmask = banks == bname
        if not np.any(bmask):
            continue
        b_yt = y_true[bmask]
        b_sc = scores[bmask]
        b_yp = y_pred[bmask]
        b_eval = evaluate_binary_predictions(
            b_yt, b_sc, threshold=ref_thr, fpr_targets=(0.02,)
        )
        b_eval.update(_compute_binary_confusion_metrics(b_yt, b_yp))
        per_bank[bname] = {
            "n_samples": int(b_eval["n_samples"]),
            "n_positives": int(b_eval["n_positives"]),
            "average_precision": float(b_eval["average_precision"]),
            "roc_auc": float(b_eval["roc_auc"]),
            "precision": float(b_eval["precision"]),
            "recall": float(b_eval["recall"]),
            "f1": float(b_eval["f1"]),
            "fpr": float(b_eval["fpr"]),
            "tp": int(b_eval["tp"]),
            "fp": int(b_eval["fp"]),
            "fn": int(b_eval["fn"]),
            "tn": int(b_eval["tn"]),
        }
        if b_eval["n_positives"] > 0:
            bank_recalls.append(float(b_eval["recall"]))
        bank_fprs.append(float(b_eval["fpr"]))

    base_eval["macro_bank_recall"] = float(np.mean(bank_recalls)) if bank_recalls else 0.0
    base_eval["macro_bank_fpr"] = float(np.mean(bank_fprs)) if bank_fprs else 0.0
    base_eval["worst_bank_recall"] = float(np.min(bank_recalls)) if bank_recalls else 0.0
    base_eval["worst_bank_fpr"] = float(np.max(bank_fprs)) if bank_fprs else 0.0

    # Per-pattern 6-pattern breakdown using the mode's exact decision vector
    per_pattern: dict[str, dict[str, Any]] = {}
    for pat in sorted(set(fraud_types[is_fraud].tolist())):
        pmask = is_fraud & (fraud_types == pat)
        cnt = int(np.sum(pmask))
        hits = int(np.sum(pmask & y_pred))
        per_pattern[pat] = {
            "count": cnt,
            "detected": hits,
            "recall": float(hits / max(cnt, 1)),
            "mean_prob": float(np.mean(scores[pmask])) if cnt else 0.0,
        }

    known_mask = is_fraud & (fraud_types != EMERGING_PATTERN_NAME)
    known_cnt = int(np.sum(known_mask))
    known_hits = int(np.sum(known_mask & y_pred))
    recip_emg_mask = is_fraud & (fraud_types == EMERGING_PATTERN_NAME) & np.isin(banks, RECIPIENT_BANKS)
    recip_cnt = int(np.sum(recip_emg_mask))
    recip_hits = int(np.sum(recip_emg_mask & y_pred))
    all_emg_mask = is_fraud & (fraud_types == EMERGING_PATTERN_NAME)
    all_emg_cnt = int(np.sum(all_emg_mask))
    all_emg_hits = int(np.sum(all_emg_mask & y_pred))

    base_eval["known_pattern_retention_recall"] = float(known_hits / max(known_cnt, 1)) if known_cnt else 0.0
    base_eval["emerging_pattern_transfer_recall"] = float(recip_hits / max(recip_cnt, 1)) if recip_cnt else 0.0
    base_eval["all_banks_emerging_pattern_recall"] = float(all_emg_hits / max(all_emg_cnt, 1)) if all_emg_cnt else 0.0

    return {
        "ablation_mode": mode.value,
        "privacy_scope": privacy_scope,
        "non_private_simulation": privacy_scope == PrivacyScope.NON_PRIVATE_CENTRALIZED_SIMULATION.value,
        "graph_mode": spec["graph_mode"].value,  # type: ignore[union-attr]
        "graph_weight": float(spec["graph_weight"]),  # type: ignore[arg-type]
        "overall": base_eval,
        "per_bank": per_bank,
        "per_pattern": per_pattern,
    }


def _extract_mode_order(ablate_modes: Optional[Sequence[str]]) -> list[AblationMode]:
    """
    Parse requested ablation mode names into deduplicated `AblationMode` enums.

    Use: Validates CLI/API `--ablate-modes` flags cleanly.
    How it works: Converts strings to `AblationMode` preserving order while deduplicating.
    Concepts: Strict enum validation against frozen `M1`..`M4` matrix.
    Places used: `run_live_evaluation()`, CLI `main()`.
    Output: Before: string sequence or None. After: list of `AblationMode`.
    """
    raw_list = list(ablate_modes) if ablate_modes else list(DEFAULT_ABLATE_MODES)
    seen: set[AblationMode] = set()
    ordered: list[AblationMode] = []
    for item in raw_list:
        m = item if isinstance(item, AblationMode) else AblationMode(item)
        if m not in seen:
            ordered.append(m)
            seen.add(m)
    return ordered


def run_live_evaluation(
    profile_id: str | ProfileId = ProfileId.FEDERATED_DEMO_DEV101,
    *,
    ablate_modes: Optional[Sequence[str]] = None,
    max_rows: int = 0,
    output_path: Optional[Path] = None,
    db_path: Optional[str] = None,
    base_url: Optional[str] = None,
    strict_separate_passes: bool = False,
    verify_offline_sample: int = 100,
    persist_to_db: bool = True,
) -> dict[str, Any]:
    """
    Run end-to-end chronological live API evaluation and `M1`..`M4` ablation suite for one profile.

    Use: Primary Stage 6 live serving benchmark verifying parity, coverage, accuracy, and privacy.
    How it works: Splits CSV rows cleanly into warm-up and eval windows, streams live API requests
                  for `M3` (and `M1`/`M2` separately if requested, plus isolated temp-DB `M4`), verifies
                  offline Parquet score parity, writes JSON report, and ingests into `experiment_runs`.
    Concepts: Profile-isolated live evaluation with non-conflated `BANK_LOCAL` vs. `M4` simulation.
    Places used: CLI `python -m evaluation.live_eval`, Stage 6 tests.
    Output: Before: profile + mode flags. After: complete persisted evaluation JSON dictionary.
    """
    modes = _extract_mode_order(ablate_modes)
    base_settings = get_settings(profile_override=profile_id, db_path_override=db_path)
    profile = base_settings.profile

    warmup_rows, eval_rows, meta_by_tid, full_eval_cnt, excluded_cnt = load_profile_split_rows(
        profile, max_rows=max_rows
    )

    bank_local_stream: Optional[_StreamRunOutput] = None
    m4_stream: Optional[_StreamRunOutput] = None
    separate_streams: dict[AblationMode, _StreamRunOutput] = {}

    if base_url:
        primary_mode = (
            AblationMode.M3_POLICY_BANK_LOCAL_GRAPH
            if AblationMode.M3_POLICY_BANK_LOCAL_GRAPH in modes
            else modes[0]
        )
        bank_local_stream = _stream_transactions_pass(
            base_settings,
            eval_rows,
            meta_by_tid,
            warmup_rows,
            ablation_mode=primary_mode,
            base_url=base_url,
            verify_offline_sample=verify_offline_sample,
        )
        separate_streams[primary_mode] = bank_local_stream
    else:
        for mode in modes:
            if mode == AblationMode.M4_POLICY_CENTRALIZED_GRAPH_SIM:
                spec4 = get_ablation_spec(mode)
                with tempfile.TemporaryDirectory(prefix="fedshield_m4_") as tmp_dir:
                    m4_db = str(Path(tmp_dir) / f"m4_{profile.profile_id.value}.db")
                    m4_settings = get_settings(
                        profile_override=profile.profile_id,
                        graph_mode_override=spec4["graph_mode"],  # type: ignore[arg-type]
                        graph_weight_override=float(spec4["graph_weight"]),  # type: ignore[arg-type]
                        db_path_override=m4_db,
                    )
                    m4_stream = _stream_transactions_pass(
                        m4_settings,
                        eval_rows,
                        meta_by_tid,
                        warmup_rows,
                        ablation_mode=mode,
                        verify_offline_sample=verify_offline_sample,
                    )
                continue

            if (
                not strict_separate_passes
                and mode in (AblationMode.M1_MODEL_ONLY, AblationMode.M2_POLICY_ONLY)
                and AblationMode.M3_POLICY_BANK_LOCAL_GRAPH in modes
            ):
                continue

            spec = get_ablation_spec(mode)
            is_primary_m3 = mode == AblationMode.M3_POLICY_BANK_LOCAL_GRAPH
            target_db = db_path or profile.sqlite_db_path
            tmp_ctx = None if is_primary_m3 else tempfile.TemporaryDirectory(prefix=f"fedshield_{mode.value}_")
            try:
                run_db = target_db if tmp_ctx is None else str(Path(tmp_ctx.name) / "eval.db")
                mode_settings = get_settings(
                    profile_override=profile.profile_id,
                    graph_mode_override=spec["graph_mode"],  # type: ignore[arg-type]
                    graph_weight_override=float(spec["graph_weight"]),  # type: ignore[arg-type]
                    db_path_override=run_db,
                )
                out = _stream_transactions_pass(
                    mode_settings,
                    eval_rows,
                    meta_by_tid,
                    warmup_rows,
                    ablation_mode=mode,
                    verify_offline_sample=verify_offline_sample,
                )
                separate_streams[mode] = out
                if is_primary_m3 or bank_local_stream is None:
                    bank_local_stream = out
            finally:
                if tmp_ctx is not None:
                    tmp_ctx.cleanup()

    if bank_local_stream is None and m4_stream is not None:
        bank_local_stream = m4_stream
    assert bank_local_stream is not None

    ablations: dict[str, dict[str, Any]] = {}
    for mode in modes:
        if mode == AblationMode.M4_POLICY_CENTRALIZED_GRAPH_SIM and m4_stream is not None:
            ablations[mode.value] = compute_mode_metrics(
                mode,
                m4_stream.scored_rows,
                m4_stream.meta_rows,
                alerts_emitted_count=m4_stream.alerts_emitted_count,
                privacy_scope_override=m4_stream.privacy_scope,
            )
            ablations[mode.value]["accounting"] = m4_stream.accounting.model_dump()
            ablations[mode.value]["latency_ms"] = m4_stream.latency_ms
        else:
            src_stream = separate_streams.get(mode, bank_local_stream)
            ablations[mode.value] = compute_mode_metrics(
                mode,
                src_stream.scored_rows,
                src_stream.meta_rows,
                alerts_emitted_count=src_stream.alerts_emitted_count,
                privacy_scope_override=get_ablation_spec(mode)["privacy_scope"].value,  # type: ignore[union-attr]
            )

    out_file = output_path or (
        PROJECT_ROOT / "evaluation" / "results" / f"person3_live_eval_{profile.profile_id.value}.json"
    )
    out_file.parent.mkdir(parents=True, exist_ok=True)

    m4_summary = (
        {
            "included": True,
            "isolated_temp_db": True,
            "privacy_scope": PrivacyScope.NON_PRIVATE_CENTRALIZED_SIMULATION.value,
            "alerts_emitted_count": m4_stream.alerts_emitted_count,
            "latency_ms": m4_stream.latency_ms,
        }
        if m4_stream is not None
        else {"included": False}
    )

    report: dict[str, Any] = {
        "report_version": "person3_live_eval_v1",
        "generated_at_utc": datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S"),
        "profile_id": profile.profile_id.value,
        "model_version": profile.model_version,
        "dataset_version": profile.dataset_version,
        "calibration_split": profile.calibration_split,
        "evaluation_split": profile.evaluation_split,
        "threshold_set_id": profile.threshold_set_id,
        "decision_policy_version": base_settings.policy.decision_policy_version,
        "headline_benchmark_mode": AblationMode.M3_POLICY_BANK_LOCAL_GRAPH.value
        if AblationMode.M3_POLICY_BANK_LOCAL_GRAPH.value in ablations
        else modes[0].value,
        "excluded_splits": list(profile.excluded_splits),
        "warmup_rows_loaded": len(warmup_rows),
        "full_split_row_count": full_eval_cnt,
        "evaluated_row_count": len(eval_rows),
        "excluded_after_eval_rows": excluded_cnt,
        "partial_sample_run": bool(max_rows > 0 and max_rows < full_eval_cnt),
        "accounting": bank_local_stream.accounting.model_dump(),
        "latency_ms": bank_local_stream.latency_ms,
        "peak_rss_mb": bank_local_stream.peak_rss_mb,
        "offline_parity_check": bank_local_stream.offline_parity,
        "centralized_sim_metadata": m4_summary,
        "ablations": ablations,
    }
    out_file.write_text(json.dumps(report, indent=2), encoding="utf-8")

    if persist_to_db and not base_url and AblationMode.M3_POLICY_BANK_LOCAL_GRAPH in modes:
        engine = create_sqlite_engine(base_settings.sqlite_url)
        try:
            init_db(engine)
            factory = create_session_factory(engine)
            with factory() as session:
                ingest_person3_live_eval(session, out_file)
                session.commit()
        finally:
            engine.dispose()

    return report


def main(argv: Optional[Sequence[str]] = None) -> None:
    """
    CLI entry point for reproducible streaming evaluation across profiles and `M1`..`M4`.

    Use: Invoked via `python -m evaluation.live_eval --profile <profile_id> [--max-rows N]`.
    How it works: Parses CLI flags, invokes `run_live_evaluation()`, and prints compact summary.
    Concepts: Scriptable verification & artifact emission.
    Places used: Stage 6 full benchmark runs, operator verification.
    Output: Before: CLI flags. After: JSON report written + summary metrics printed.
    """
    parser = argparse.ArgumentParser(description="FedShield Person 3 Live API Evaluation Runner")
    parser.add_argument(
        "--profile",
        type=str,
        default=ProfileId.FEDERATED_DEMO_DEV101.value,
        choices=[p.value for p in ProfileId],
    )
    parser.add_argument("--ablate-modes", nargs="+", default=list(DEFAULT_ABLATE_MODES))
    parser.add_argument("--max-rows", type=int, default=0, help="0 = full evaluation split")
    parser.add_argument("--output", type=str, default=None)
    parser.add_argument("--db-path", type=str, default=None)
    parser.add_argument("--base-url", type=str, default=None)
    parser.add_argument("--strict-separate-passes", action="store_true")
    parser.add_argument("--verify-offline-sample", type=int, default=100)
    args = parser.parse_args(list(argv) if argv is not None else None)

    out_path = Path(args.output) if args.output else None
    report = run_live_evaluation(
        profile_id=args.profile,
        ablate_modes=args.ablate_modes,
        max_rows=args.max_rows,
        output_path=out_path,
        db_path=args.db_path,
        base_url=args.base_url,
        strict_separate_passes=args.strict_separate_passes,
        verify_offline_sample=args.verify_offline_sample,
    )
    acct = report["accounting"]
    headline_key = report["headline_benchmark_mode"]
    ov = report["ablations"].get(headline_key, {}).get("overall", {})
    print(
        f"[OK] Live eval complete profile={report['profile_id']} split={report['evaluation_split']} "
        f"rows={report['evaluated_row_count']}/{report['full_split_row_count']} "
        f"unique_cov={acct['unique_scoring_coverage']:.4f} "
        f"op_cov={acct['operational_processing_coverage']:.4f} "
        f"headline={headline_key} AP={ov.get('average_precision', 0.0):.4f} "
        f"median_ms={report['latency_ms']['median_ms']:.2f}"
    )


if __name__ == "__main__":
    main()
