"""
db_models.py — SQLAlchemy 2.0 ORM schema for FedShield bank-isolated persistence.

What this file does:
    Defines the relational SQLite schema for accounts, concurrent account hold reasons,
    bank-ledger transactions (`origin_bank_id` vs. `ledger_bank_id` + `entry_role`),
    separated ML predictions vs. policy decisions, cross-bank alert tokens with replay
    protection (`UNIQUE(alert_id, target_bank)`), reviewer feedback, and experiment logs.

Overall design:
    - Uses SQLAlchemy 2.0 `DeclarativeBase` + `Mapped` annotations for type safety.
    - Separates `origin_bank_id` from `ledger_bank_id` and `entry_role` so `FeatureHistoryRepo`
      filters cleanly to originating bank history without external credit contamination.
    - Enforces idempotency, composite time-ordered indexing (`ix_tx_history_lookup`), and
      non-conflated experiment provenance (`profile_id`, `dataset_version`, `evaluation_split`,
      `privacy_scope`, `ablation_mode`).

Elements:
    Base, utc_now_naive
    Account, AccountHoldReason, Transaction, FraudPrediction, DecisionAction,
    CrossBankAlert, ReviewerFeedback, ExperimentRun, ExperimentMetric

Final output:
    SQLAlchemy metadata tables materialized inside profile-specific SQLite databases.
"""

from datetime import datetime, timezone
from typing import Optional

from sqlalchemy import (
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


def utc_now_naive() -> datetime:
    """
    Return the current UTC timestamp stripped of tzinfo with whole-second consistency.

    Use: Provides uniform UTC naive default timestamps across SQLAlchemy columns.
    How it works: Calls `datetime.now(timezone.utc)` and removes `tzinfo`.
    Concepts: Canonical UTC naive datetime storage in SQLite.
    Places used: `shared/db_models.py` default factories and services.
    Output: Before: nothing. After: naive UTC `datetime`.
    """
    return datetime.now(timezone.utc).replace(tzinfo=None, microsecond=0)


class Base(DeclarativeBase):
    """
    SQLAlchemy 2.0 declarative ORM base class for all FedShield tables.

    Use: Anchors table metadata and DDL initialization across `db/` and services.
    What this class contains: Standard `DeclarativeBase` registry.
    Technologies used and why: SQLAlchemy 2.0 typed declarative mapping.
    Key design and overall design: Shared single metadata base per profile SQLite DB.
    """


class Account(Base):
    """
    Bank-owned customer account state including segment, balance, and hold status.

    Use: Stores account balances and effective restriction standing (`FROZEN > HELD > ACTIVE`).
    What this class contains: Account ID PK, owning `bank_id`, segment, balance, status, timestamps.
    Technologies used and why: SQLAlchemy ORM mapped to `accounts`.
    Key design and overall design: `bank_id` enforces strict bank ownership checks.
    """

    __tablename__ = "accounts"

    account_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    bank_id: Mapped[str] = mapped_column(String(16), index=True, nullable=False)
    customer_segment: Mapped[str] = mapped_column(String(32), nullable=False)
    balance: Mapped[float] = mapped_column(Float, nullable=False, default=100_000.0)
    status: Mapped[str] = mapped_column(String(16), nullable=False, default="ACTIVE", index=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, nullable=False, default=utc_now_naive)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime, nullable=False, default=utc_now_naive, onupdate=utc_now_naive
    )


class AccountHoldReason(Base):
    """
    Active or resolved restriction reason contributing to an account's status.

    Use: Prevents resolving one hold/alert from prematurely unlocking another active freeze/hold.
    What this class contains: Account FK, bank ID, reason type, target status, source reference.
    Technologies used and why: SQLAlchemy ORM with `UniqueConstraint` against duplicate stacking.
    Key design and overall design: Account status is recomputed solely as max precedence of active rows.
    """

    __tablename__ = "account_hold_reasons"
    __table_args__ = (
        UniqueConstraint("account_id", "reason_type", "source_ref", name="uq_hold_reason_ref"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    account_id: Mapped[str] = mapped_column(
        String(64), ForeignKey("accounts.account_id", ondelete="CASCADE"), index=True, nullable=False
    )
    bank_id: Mapped[str] = mapped_column(String(16), index=True, nullable=False)
    reason_type: Mapped[str] = mapped_column(String(32), nullable=False)
    target_status: Mapped[str] = mapped_column(String(16), nullable=False)
    source_ref: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    is_active: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True, index=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, nullable=False, default=utc_now_naive)
    resolved_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)
    resolved_by: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)


class Transaction(Base):
    """
    Persisted scoring-time transaction ledger partitioned by origin and silo ownership.

    Use: Serves both mock-bank settlement state and causal history for 33-feature extraction.
    What this class contains: Explicit `origin_bank_id`/`ledger_bank_id`/`entry_role`, TX attrs, idempotency hash.
    Technologies used and why: SQLAlchemy ORM with composite causal history lookup index.
    Key design and overall design: Separates originator debits (`ORIGINATED`) from settled inflows.
    """

    __tablename__ = "transactions"
    __table_args__ = (
        Index(
            "ix_tx_history_lookup",
            "ledger_bank_id",
            "origin_bank_id",
            "entry_role",
            "timestamp",
            "transaction_id",
        ),
        Index(
            "ix_tx_sender_history",
            "ledger_bank_id",
            "origin_bank_id",
            "entry_role",
            "sender_account_id",
            "timestamp",
            "transaction_id",
        ),
        Index(
            "ix_tx_receiver_history",
            "ledger_bank_id",
            "origin_bank_id",
            "entry_role",
            "receiver_account_id",
            "timestamp",
            "transaction_id",
        ),
        Index(
            "ix_tx_ledger_window",
            "ledger_bank_id",
            "timestamp",
            "transaction_id",
        ),
        Index(
            "ix_tx_status_expires",
            "status",
            "expires_at",
        ),
        Index(
            "ix_tx_role_ts",
            "entry_role",
            "timestamp",
        ),
    )

    transaction_id: Mapped[str] = mapped_column(String(80), primary_key=True)
    timestamp: Mapped[datetime] = mapped_column(DateTime, nullable=False, index=True)
    origin_bank_id: Mapped[str] = mapped_column(String(16), nullable=False, index=True)
    ledger_bank_id: Mapped[str] = mapped_column(String(16), nullable=False, index=True)
    entry_role: Mapped[str] = mapped_column(String(32), nullable=False, default="ORIGINATED", index=True)
    sender_account_id: Mapped[str] = mapped_column(
        String(64), ForeignKey("accounts.account_id"), nullable=False, index=True
    )
    receiver_account_id: Mapped[str] = mapped_column(
        String(64), ForeignKey("accounts.account_id"), nullable=False, index=True
    )
    amount: Mapped[float] = mapped_column(Float, nullable=False)
    currency: Mapped[str] = mapped_column(String(8), nullable=False, default="INR")
    transaction_type: Mapped[str] = mapped_column(String(24), nullable=False)
    merchant_category: Mapped[str] = mapped_column(String(32), nullable=False)
    status: Mapped[str] = mapped_column(String(32), nullable=False, index=True)
    request_payload_hash: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    is_warmup: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False, index=True)
    profile_id: Mapped[str] = mapped_column(String(48), nullable=False)
    dataset_version: Mapped[str] = mapped_column(String(48), nullable=False)
    expires_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, nullable=False, default=utc_now_naive)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime, nullable=False, default=utc_now_naive, onupdate=utc_now_naive
    )


class FraudPrediction(Base):
    """
    Audit record separating immutable model outputs from bounded graph and policy outputs.

    Use: Stores full scoring traceability including calibrated threshold, `graph_signal`, and snapshot.
    What this class contains: Model scores/thresholds, graph signal, operational score, version tags, features.
    Technologies used and why: SQLAlchemy ORM referencing `transactions` with 1:1 unique FK.
    Key design and overall design: Guarantees post-hoc auditability and offline parity inspection.
    """

    __tablename__ = "fraud_predictions"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    transaction_id: Mapped[str] = mapped_column(
        String(80),
        ForeignKey("transactions.transaction_id", ondelete="CASCADE"),
        unique=True,
        nullable=False,
    )
    profile_id: Mapped[str] = mapped_column(String(48), nullable=False)
    model_version: Mapped[str] = mapped_column(String(64), nullable=False)
    feature_schema_version: Mapped[str] = mapped_column(String(16), nullable=False)
    dataset_version: Mapped[str] = mapped_column(String(48), nullable=False)
    evaluation_split: Mapped[str] = mapped_column(String(48), nullable=False)
    scoring_bank: Mapped[str] = mapped_column(String(16), nullable=False)
    fraud_risk_score: Mapped[float] = mapped_column(Float, nullable=False)
    applied_threshold: Mapped[float] = mapped_column(Float, nullable=False)
    threshold_id: Mapped[str] = mapped_column(String(80), nullable=False)
    threshold_set_id: Mapped[str] = mapped_column(String(64), nullable=False)
    model_alert: Mapped[bool] = mapped_column(Boolean, nullable=False)
    graph_signal: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    risk_score: Mapped[float] = mapped_column(Float, nullable=False)
    decision_policy_version: Mapped[str] = mapped_column(String(32), nullable=False)
    graph_policy_version: Mapped[str] = mapped_column(String(32), nullable=False)
    privacy_scope: Mapped[str] = mapped_column(String(48), nullable=False)
    observed_indicators_json: Mapped[str] = mapped_column(Text, nullable=False, default="[]")
    feature_snapshot_json: Mapped[str] = mapped_column(Text, nullable=False, default="{}")
    created_at: Mapped[datetime] = mapped_column(DateTime, nullable=False, default=utc_now_naive)


class DecisionAction(Base):
    """
    Append-only log of policy actions, customer step-up outcomes, and analyst overrides.

    Use: Preserves chronological state transition history per transaction for audit and UI trace.
    What this class contains: Transaction FK, bank, decision band, risk level, resulting status, actor.
    Technologies used and why: SQLAlchemy ORM mapped to `decision_actions`.
    Key design and overall design: Decouples immutable action audit log from mutable TX status.
    """

    __tablename__ = "decision_actions"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    transaction_id: Mapped[str] = mapped_column(
        String(80), ForeignKey("transactions.transaction_id", ondelete="CASCADE"), index=True, nullable=False
    )
    bank_id: Mapped[str] = mapped_column(String(16), index=True, nullable=False)
    decision: Mapped[str] = mapped_column(String(16), nullable=False)
    risk_level: Mapped[str] = mapped_column(String(16), nullable=False)
    resulting_status: Mapped[str] = mapped_column(String(32), nullable=False)
    actor: Mapped[str] = mapped_column(String(32), nullable=False)
    note: Mapped[Optional[str]] = mapped_column(String(512), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, nullable=False, default=utc_now_naive)


class CrossBankAlert(Base):
    """
    Persisted HMAC-verified cross-bank alert token with unique replay protection.

    Use: Tracks active and resolved cross-bank alert messages addressed to `target_bank`.
    What this class contains: Alert ID, pattern, source/target bank, owned account JSON, TTL, floor bin, MAC.
    Technologies used and why: SQLAlchemy ORM enforcing `UniqueConstraint("alert_id", "target_bank")`.
    Key design and overall design: Stores neither originating TX IDs nor exact external amounts.
    """

    __tablename__ = "cross_bank_alerts"
    __table_args__ = (
        UniqueConstraint("alert_id", "target_bank", name="uq_alert_target_bank"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    alert_id: Mapped[str] = mapped_column(String(64), index=True, nullable=False)
    pattern_type: Mapped[str] = mapped_column(String(32), nullable=False)
    source_bank: Mapped[str] = mapped_column(String(16), index=True, nullable=False)
    target_bank: Mapped[str] = mapped_column(String(16), index=True, nullable=False)
    target_account_ids_json: Mapped[str] = mapped_column(Text, nullable=False)
    hop_index: Mapped[int] = mapped_column(Integer, nullable=False, default=1)
    issued_at: Mapped[datetime] = mapped_column(DateTime, nullable=False)
    expires_at: Mapped[datetime] = mapped_column(DateTime, nullable=False, index=True)
    alert_floor_inr: Mapped[int] = mapped_column(Integer, nullable=False)
    severity: Mapped[str] = mapped_column(String(16), nullable=False)
    correlation_token_id: Mapped[str] = mapped_column(String(128), nullable=False)
    token_mac: Mapped[str] = mapped_column(String(128), nullable=False)
    privacy_scope: Mapped[str] = mapped_column(String(48), nullable=False)
    status: Mapped[str] = mapped_column(String(32), nullable=False, default="ACTIVE", index=True)
    resolved_by: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    resolved_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)
    resolution_note: Mapped[Optional[str]] = mapped_column(String(512), nullable=True)


class ReviewerFeedback(Base):
    """
    Analyst or customer disposition record used strictly for operational audit (no online retraining).

    Use: Persists bank-isolated review confirmations without leaking into model weights.
    What this class contains: Transaction FK, bank, reviewer identity, disposition, notes, timestamp.
    Technologies used and why: SQLAlchemy ORM mapped to `reviewer_feedback`.
    Key design and overall design: Preserves operational audit trail cleanly.
    """

    __tablename__ = "reviewer_feedback"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    transaction_id: Mapped[str] = mapped_column(
        String(80), ForeignKey("transactions.transaction_id", ondelete="CASCADE"), index=True, nullable=False
    )
    bank_id: Mapped[str] = mapped_column(String(16), index=True, nullable=False)
    reviewer_id: Mapped[str] = mapped_column(String(64), nullable=False)
    disposition: Mapped[str] = mapped_column(String(32), nullable=False)
    notes: Mapped[Optional[str]] = mapped_column(String(512), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, nullable=False, default=utc_now_naive)


class ExperimentRun(Base):
    """
    Provenance record for ingested Person 1 / Person 2 benchmarks and live Person 3 evaluations.

    Use: Stores dataset, model, split, HE scheme, ablation, and privacy tags per experiment.
    What this class contains: Unique `run_id`, owner tag, versions, split, scope, serialized summary JSON.
    Technologies used and why: SQLAlchemy ORM mapped to `experiment_runs`.
    Key design and overall design: Prevents cross-population conflation across ingested runs.
    """

    __tablename__ = "experiment_runs"

    run_id: Mapped[str] = mapped_column(String(128), primary_key=True)
    source_person: Mapped[str] = mapped_column(String(16), nullable=False, index=True)
    profile_id: Mapped[str] = mapped_column(String(48), nullable=False, index=True)
    model_version: Mapped[str] = mapped_column(String(64), nullable=False)
    dataset_version: Mapped[str] = mapped_column(String(48), nullable=False)
    evaluation_split: Mapped[str] = mapped_column(String(48), nullable=False)
    he_scheme: Mapped[Optional[str]] = mapped_column(String(48), nullable=True)
    privacy_scope: Mapped[str] = mapped_column(String(48), nullable=False)
    ablation_mode: Mapped[Optional[str]] = mapped_column(String(48), nullable=True)
    summary_json: Mapped[str] = mapped_column(Text, nullable=False, default="{}")
    created_at: Mapped[datetime] = mapped_column(DateTime, nullable=False, default=utc_now_naive)


class ExperimentMetric(Base):
    """
    Normalized scalar metric entries linked to an `ExperimentRun`.

    Use: Enables structured SQLite querying by dashboard Research Lab and benchmark tests.
    What this class contains: Run FK, scope level (`OVERALL`/`BANK`/`PATTERN`/etc.), metric key/value.
    Technologies used and why: SQLAlchemy ORM mapped to `experiment_metrics`.
    Key design and overall design: Supports arbitrary per-bank, per-pattern, accounting, and latency metrics.
    """

    __tablename__ = "experiment_metrics"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    run_id: Mapped[str] = mapped_column(
        String(128), ForeignKey("experiment_runs.run_id", ondelete="CASCADE"), index=True, nullable=False
    )
    scope_type: Mapped[str] = mapped_column(String(24), nullable=False, index=True)
    scope_key: Mapped[str] = mapped_column(String(64), nullable=False)
    metric_name: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    metric_value: Mapped[float] = mapped_column(Float, nullable=False)
