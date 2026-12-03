"""
schemas.py — Frozen Pydantic v2 API, profile, and cross-bank alert contracts for FedShield.

What this file does:
    Defines canonical enums, strict input/output request/response models, separated
    ML-calibration vs. operational-policy schemas, hardened cross-bank alert token
    payloads, and evaluation accounting models shared across backend, evaluation,
    and dashboard layers.

Overall design:
    - Enforces Pydantic v2 `extra="forbid"` on untrusted inputs and alert tokens so
      callers cannot smuggle ground-truth labels, exact cross-bank rupee amounts, or
      raw originating `trigger_transaction_id` identifiers across bank boundaries.
    - Separates `ModelOutputBlock` (sigmoid ranking score + bank-bound threshold)
      from operational `DecisionType`, `RiskLevel`, `TransactionStatus`, and
      `AccountStatus` enums.
    - Embeds explicit error category codes (`fractional_second`, `self_transfer`,
      `unknown_account_or_vocab`) in validation errors for lossless evaluation
      accounting.

Elements:
    Enums: BankId, LedgerEntryRole, TransactionType, MerchantCategory, DecisionType,
           RiskLevel, TransactionStatus, AccountStatus, AlertPatternType, GraphMode,
           PrivacyScope, AblationMode, ProfileId
    Constants: ALERT_FLOOR_BINS_INR, ACCOUNT_PATTERNS
    Helpers: validate_account_id_format, normalize_utc_naive_timestamp,
             select_alert_floor_inr
    Models: RawTransactionIn, EngineeredFeaturesIn, ModelOutputBlock,
            TransactionDecisionOut, CrossBankAlertMessage, AuthorizeStepUpIn,
            ReviewActionIn, ResolveAlertIn, AccountOut, AlertOut, HealthOut,
            EvaluationAccountingSummary

Final output:
    Validated schema types imported by `backend/`, `evaluation/`, and `dashboard/`.
"""

from datetime import datetime, timezone
from enum import Enum
import math
import re
from typing import Any, Literal, Optional, Union

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from src.fraud_ml.features.feature_engineering import BINARY_FEATURE_COLUMNS, FEATURE_COLUMNS


class BankId(str, Enum):
    """
    Simulated participating bank identifiers in the FedShield federation.

    Use: Restricts bank identities across auth, DB ledger partitions, and APIs.
    What this class contains: The 5 canonical institutional bank enum members.
    Technologies used and why: `str, Enum` for clean JSON/SQLAlchemy serialization.
    Key design and overall design: Matches `transaction_schema_v1.json` BankId enum.
    """

    AXIS = "Axis"
    HDFC = "HDFC"
    ICICI = "ICICI"
    KOTAK = "Kotak"
    SBI = "SBI"


class LedgerEntryRole(str, Enum):
    """
    Distinguishes originator debit records from receiving-bank settled credit records.

    Use: Prevents ML feature history from mixing external inflows into originating silos.
    What this class contains: `ORIGINATED` and `RECEIVED_SETTLED_LOCAL` roles.
    Technologies used and why: Explicit `str, Enum` disambiguating `Transaction.bank_id`.
    Key design and overall design: Only `ORIGINATED` entries feed 33-feature extraction.
    """

    ORIGINATED = "ORIGINATED"
    RECEIVED_SETTLED_LOCAL = "RECEIVED_SETTLED_LOCAL"


class TransactionType(str, Enum):
    """
    Supported digital payment rail vocabulary defined in `transaction_schema_v1.json`.

    Use: Validates payment channel values identically to feature one-hot columns.
    What this class contains: Six payment rail enum values.
    Technologies used and why: `str, Enum` aligned with `TRANSACTION_TYPE_VOCAB`.
    Key design and overall design: Rejects out-of-vocabulary channel strings with HTTP 422.
    """

    UPI = "UPI"
    NEFT = "NEFT"
    RTGS = "RTGS"
    IMPS = "IMPS"
    CREDIT_CARD = "credit_card"
    DEBIT_CARD = "debit_card"


class MerchantCategory(str, Enum):
    """
    Supported transaction purpose / merchant category vocabulary.

    Use: Validates `merchant_category` across live scoring and fixture replays.
    What this class contains: Six merchant category enum values.
    Technologies used and why: `str, Enum` aligned with `MERCHANT_CATEGORY_VOCAB`.
    Key design and overall design: Rejects out-of-vocabulary categories with HTTP 422.
    """

    P2P_TRANSFER = "p2p_transfer"
    RETAIL_MERCHANT = "retail_merchant"
    UTILITIES_BILLS = "utilities_bills"
    ECOMMERCE = "ecommerce"
    TRAVEL_DINING = "travel_dining"
    CORPORATE_SETTLEMENT = "corporate_settlement"


class DecisionType(str, Enum):
    """
    Operational application policy actions mapped from `risk_score` bands.

    Use: Represents downstream action (`APPROVE`/`STEP_UP`/`HOLD`/`BLOCK`).
    What this class contains: Four policy action enum values.
    Technologies used and why: `str, Enum` separating app policy from binary `model_alert`.
    Key design and overall design: Proposed `0.40/0.70/0.90` demo policy outputs.
    """

    APPROVE = "APPROVE"
    STEP_UP = "STEP_UP"
    HOLD = "HOLD"
    BLOCK = "BLOCK"


class RiskLevel(str, Enum):
    """
    Ordinal severity buckets paired with operational policy decisions and alerts.

    Use: Standardizes risk severity reporting across API responses and alert tokens.
    What this class contains: `LOW`, `MEDIUM`, `HIGH`, and `CRITICAL` levels.
    Technologies used and why: `str, Enum` for UI badge consistency.
    Key design and overall design: Monotonic alignment with `DecisionType`.
    """

    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"
    CRITICAL = "CRITICAL"


class TransactionStatus(str, Enum):
    """
    Lifecycle states of a submitted transaction inside the mock-bank state machine.

    Use: Tracks settlement, step-up challenge pending, holds, rejections, and expiry.
    What this class contains: Six explicit transaction lifecycle states.
    Technologies used and why: `str, Enum` enforced in DB and state transitions.
    Key design and overall design: Isolates balance deduction to `COMPLETED` only.
    """

    COMPLETED = "COMPLETED"
    STEP_UP_PENDING = "STEP_UP_PENDING"
    HELD = "HELD"
    REJECTED = "REJECTED"
    REJECTED_INSUFFICIENT_FUNDS = "REJECTED_INSUFFICIENT_FUNDS"
    EXPIRED = "EXPIRED"


class AccountStatus(str, Enum):
    """
    Account restriction standing governed by concurrent `AccountHoldReason` rows.

    Use: Enforces `FROZEN > HELD > ACTIVE` precedence without premature downgrade.
    What this class contains: `ACTIVE`, `HELD`, and `FROZEN` account states.
    Technologies used and why: `str, Enum` matching DB status transitions.
    Key design and overall design: Recomputed solely from active unresolved hold reasons.
    """

    ACTIVE = "ACTIVE"
    HELD = "HELD"
    FROZEN = "FROZEN"


class AlertPatternType(str, Enum):
    """
    Graph/alert structural pattern types in bank-local relay or centralized simulation.

    Use: Distinguishes privacy-preserving local/relay patterns from pooled sim patterns.
    What this class contains: Bank-local, cross-bank relay, and simulation pattern names.
    Technologies used and why: `str, Enum` enforced inside `CrossBankAlertMessage`.
    Key design and overall design: Separates empirical local patterns from simulation labels.
    """

    CROSS_BANK_FAN_OUT = "CROSS_BANK_FAN_OUT"
    LOCAL_FAN_IN = "LOCAL_FAN_IN"
    MULE_CHAIN_HOP = "MULE_CHAIN_HOP"
    GLOBAL_FAN_IN_SIM = "GLOBAL_FAN_IN_SIM"
    MULE_CHAIN_SIM = "MULE_CHAIN_SIM"


class GraphMode(str, Enum):
    """
    Selectable graph analysis operating mode.

    Use: Controls whether graph scoring is disabled, bank-local relay, or non-private sim.
    What this class contains: `disabled`, `bank_local_alert_relay`, `centralized_graph_sim`.
    Technologies used and why: `str, Enum` prevents silent fallback into pooled simulation.
    Key design and overall design: Default is `bank_local_alert_relay`.
    """

    DISABLED = "disabled"
    BANK_LOCAL_ALERT_RELAY = "bank_local_alert_relay"
    CENTRALIZED_GRAPH_SIM = "centralized_graph_sim"


class PrivacyScope(str, Enum):
    """
    Explicit privacy boundary tag surfaced on every prediction, run, and UI screen.

    Use: Prevents non-private simulation benchmarks from being presented as private FL.
    What this class contains: `BANK_LOCAL` and `NON_PRIVATE_CENTRALIZED_SIMULATION`.
    Technologies used and why: `str, Enum` persisted to DB and JSON outputs.
    Key design and overall design: Paired 1:1 with graph/ablation mode selection.
    """

    BANK_LOCAL = "BANK_LOCAL"
    NON_PRIVATE_CENTRALIZED_SIMULATION = "NON_PRIVATE_CENTRALIZED_SIMULATION"


class AblationMode(str, Enum):
    """
    Frozen 4-mode ablation specification shared across backend, eval, and dashboard.

    Use: Eliminates mismatched ablation naming between API policy and live evaluation.
    What this class contains: `M1_MODEL_ONLY` through `M4_POLICY_CENTRALIZED_GRAPH_SIM`.
    Technologies used and why: `str, Enum` bound to fixed `(graph_mode, graph_weight)` pairs.
    Key design and overall design: Enforces apples-to-apples comparison relative to `M1`/`M2`.
    """

    M1_MODEL_ONLY = "M1_MODEL_ONLY"
    M2_POLICY_ONLY = "M2_POLICY_ONLY"
    M3_POLICY_BANK_LOCAL_GRAPH = "M3_POLICY_BANK_LOCAL_GRAPH"
    M4_POLICY_CENTRALIZED_GRAPH_SIM = "M4_POLICY_CENTRALIZED_GRAPH_SIM"


class ProfileId(str, Enum):
    """
    Isolated model/dataset profile identifiers.

    Use: Prevents mixing weights, scalers, thresholds, or splits across incompatible experiments.
    What this class contains: `federated_demo_dev101` and `person1_research_v1`.
    Technologies used and why: `str, Enum` resolved by `config.py` at startup.
    Key design and overall design: Binds separate SQLite files, calibration, and eval splits.
    """

    FEDERATED_DEMO_DEV101 = "federated_demo_dev101"
    PERSON1_RESEARCH_V1 = "person1_research_v1"


ALERT_FLOOR_BINS_INR: tuple[int, ...] = (
    10_000,
    25_000,
    50_000,
    100_000,
    250_000,
    500_000,
    1_000_000,
)

ACCOUNT_PATTERNS: dict[ProfileId, re.Pattern[str]] = {
    ProfileId.FEDERATED_DEMO_DEV101: re.compile(r"^DEV101_(SBI|HDFC|ICICI|AXIS|KOTAK)_[0-9]{6}$"),
    ProfileId.PERSON1_RESEARCH_V1: re.compile(r"^(SBI|HDFC|ICICI|AXIS|KOTAK)_[0-9]{6}$"),
}
_SYNTHETIC_ACCOUNT_RE = re.compile(r"^synthetic-[A-Za-z0-9_-]{1,48}$")
_TX_ID_RE = re.compile(r"^[A-Za-z0-9_-]{3,80}$")


def validate_account_id_format(
    account_id: str,
    profile_id: ProfileId,
    allow_synthetic_fixtures: bool = False,
) -> bool:
    """
    Check whether an account ID matches the active profile's structural format.

    Use: Enforces profile-specific account prefixes (`DEV101_*` vs `{BANK}_*`) at validation time.
    How it works: Matches `account_id` against `ACCOUNT_PATTERNS[profile_id]` and optionally
                  permits `synthetic-*` fixture IDs when explicitly enabled.
    Concepts: Profile isolation across incompatible population namespaces.
    Places used: `shared/schemas.py`, `backend/app/routers/transactions.py`, unit tests.
    Output: Before: raw string + profile ID. After: boolean indicating structural validity.
    """
    if not isinstance(account_id, str) or not account_id:
        return False
    if ACCOUNT_PATTERNS[profile_id].match(account_id):
        return True
    if allow_synthetic_fixtures and _SYNTHETIC_ACCOUNT_RE.match(account_id):
        return True
    return False


def normalize_utc_naive_timestamp(value: Union[str, datetime]) -> datetime:
    """
    Parse an ISO/SQL timestamp string or datetime into UTC tz-naive whole-second datetime.

    Use: Canonicalizes request timestamps and rejects non-whole-second precision consistently.
    How it works: Rejects bool/non-(str|datetime) values, parses strings with `fromisoformat`,
                  converts tz-aware inputs to UTC then strips tzinfo, and raises ValueError
                  tagged `fractional_second` when `microsecond != 0`.
    Concepts: Whole-second causality alignment across `feature_engineering.py` and `BankBoundInference`.
    Places used: `RawTransactionIn` validator, `backend/app/services/feature_history.py`, tests.
    Output: Before: string or datetime. After: UTC tz-naive `datetime` with `microsecond == 0`.
    """
    if isinstance(value, bool) or not isinstance(value, (str, datetime)):
        raise ValueError("other_schema_invalid: timestamp must be an ISO string or datetime.")
    if isinstance(value, str):
        raw = value.strip()
        if not raw:
            raise ValueError("other_schema_invalid: timestamp cannot be empty.")
        try:
            dt = datetime.fromisoformat(raw.replace("Z", "+00:00"))
        except ValueError as exc:
            raise ValueError(f"other_schema_invalid: invalid timestamp format '{value}'.") from exc
    else:
        dt = value
    if dt.tzinfo is not None:
        dt = dt.astimezone(timezone.utc).replace(tzinfo=None)
    if dt.microsecond != 0:
        raise ValueError("fractional_second: timestamps must have whole-second resolution only.")
    return dt


def select_alert_floor_inr(amount_inr: float) -> int:
    """
    Quantize a rupee amount to the largest discrete `ALERT_FLOOR_BINS_INR` lower bound <= amount.

    Use: Enables cross-bank mule pass-through checks without exposing exact rupee amounts.
    How it works: Rejects values `< 10_000` (minimum fan-out threshold) and returns the highest
                  bin floor `<= amount_inr` from `ALERT_FLOOR_BINS_INR`.
    Concepts: Coarse discrete quantization for cross-bank data minimization.
    Places used: `backend/app/services/graph_engine.py`, unit tests.
    Output: Before: positive float rupee sum/amount. After: discrete integer floor in `ALERT_FLOOR_BINS_INR`.
    """
    if not math.isfinite(amount_inr) or amount_inr < ALERT_FLOOR_BINS_INR[0]:
        raise ValueError(f"amount_inr must be finite and >= {ALERT_FLOOR_BINS_INR[0]}.")
    chosen = ALERT_FLOOR_BINS_INR[0]
    for floor_val in ALERT_FLOOR_BINS_INR:
        if amount_inr >= floor_val:
            chosen = floor_val
    return chosen


class RawTransactionIn(BaseModel):
    """
    Strict incoming transaction payload for `/transactions/score`.

    Use: Validates scoring-time inputs with zero label or evaluation metadata acceptance.
    What this class contains: Transaction identifiers, timestamp, bank, accounts, amount, rail, category.
    Technologies used and why: Pydantic v2 `BaseModel` with `extra="forbid"` for fail-closed validation.
    Key design and overall design: Emits explicit error cause tags for HTTP 422 accounting.
    """

    model_config = ConfigDict(extra="forbid")

    transaction_id: str
    timestamp: datetime
    bank_id: BankId
    sender_account_id: str
    receiver_account_id: str
    amount: float
    currency: Literal["INR"] = "INR"
    transaction_type: TransactionType
    merchant_category: MerchantCategory

    @field_validator("transaction_id")
    @classmethod
    def _validate_transaction_id(cls, val: str) -> str:
        """
        Ensure transaction_id matches safe non-empty ASCII identifier characters.

        Use: Prevents injection or empty key issues in SQLite and API paths.
        How it works: Strips whitespace and checks `_TX_ID_RE` pattern match.
        Concepts: Boundary identifier hygiene.
        Places used: `RawTransactionIn` model validation.
        Output: Before: raw string. After: validated string ID or ValueError.
        """
        cleaned = val.strip()
        if not _TX_ID_RE.match(cleaned):
            raise ValueError("other_schema_invalid: invalid transaction_id format.")
        return cleaned

    @field_validator("timestamp", mode="before")
    @classmethod
    def _validate_timestamp(cls, val: Any) -> datetime:
        """
        Parse and enforce whole-second UTC tz-naive timestamps.

        Use: Rejects fractional seconds before DB/history lookup with `fractional_second`.
        How it works: Delegates directly to `normalize_utc_naive_timestamp`.
        Concepts: Whole-second causality alignment.
        Places used: `RawTransactionIn` validation.
        Output: Before: raw timestamp input. After: normalized UTC tz-naive `datetime`.
        """
        return normalize_utc_naive_timestamp(val)

    @field_validator("amount", mode="before")
    @classmethod
    def _validate_amount(cls, val: Any) -> float:
        """
        Reject booleans, non-numeric values, non-finite floats, and amounts <= 0.

        Use: Guards against Python `isinstance(True, int)` coercion and NaN/Inf bypasses.
        How it works: Explicitly checks `bool`/`str`/`complex`, converts numeric scalars to
                      float, and verifies `math.isfinite(f)` and `f > 0.0`.
        Concepts: Strict real-numeric validation before model math.
        Places used: `RawTransactionIn` validation.
        Output: Before: arbitrary JSON numeric candidate. After: finite float > 0.0.
        """
        if isinstance(val, (bool, str, bytes, complex)) or not isinstance(val, (int, float)):
            raise ValueError("other_schema_invalid: amount must be a real number, not bool/str.")
        fval = float(val)
        if not math.isfinite(fval) or fval <= 0.0:
            raise ValueError("other_schema_invalid: amount must be finite and > 0.")
        return fval

    @model_validator(mode="after")
    def _check_accounts(self) -> "RawTransactionIn":
        """
        Reject empty account IDs and same-account self-transfers.

        Use: Enforces Contract self-transfer exclusion with unambiguous accounting tag.
        How it works: Verifies both IDs are non-empty strings and differ from each other.
        Concepts: Transfer graph self-loop prevention.
        Places used: `RawTransactionIn` validation.
        Output: Before: parsed fields. After: validated instance or `self_transfer` ValueError.
        """
        self.sender_account_id = self.sender_account_id.strip()
        self.receiver_account_id = self.receiver_account_id.strip()
        if not self.sender_account_id or not self.receiver_account_id:
            raise ValueError("other_schema_invalid: sender and receiver account IDs must be non-empty.")
        if self.sender_account_id == self.receiver_account_id:
            raise ValueError("self_transfer: sender_account_id and receiver_account_id must differ.")
        return self


class EngineeredFeaturesIn(BaseModel):
    """
    Validated 33-feature payload for `/transactions/score-features`.

    Use: Supports direct ML fixture regression scoring in exact `FEATURE_COLUMNS` order.
    What this class contains: Optional `transaction_id`, `bank_id`, and `features` dict/list.
    Technologies used and why: Pydantic v2 validating length, names, finite floats, and {0,1} binary flags.
    Key design and overall design: Canonicalizes ordered lists or dicts into one mapping.
    """

    model_config = ConfigDict(extra="forbid")

    transaction_id: Optional[str] = None
    bank_id: BankId
    features: dict[str, float]

    @field_validator("features", mode="before")
    @classmethod
    def _coerce_and_validate_features(cls, val: Any) -> dict[str, float]:
        """
        Validate exact 33-feature ordering, absence of booleans, finite values, and binary bits.

        Use: Guarantees feature-order and dtype parity matching `BankBoundInference`.
        How it works: Accepts either a 33-element list (bound to `FEATURE_COLUMNS`) or a dict
                      containing exact keys == `set(FEATURE_COLUMNS)`, rejects `bool` scalars,
                      verifies `math.isfinite`, and enforces binary `{0.0, 1.0}` on indicators.
        Concepts: Contract `feature_contract_v1` invariant enforcement.
        Places used: `EngineeredFeaturesIn` validation, Stage 3 router/registry.
        Output: Before: list or dict of numeric features. After: canonical dict in `FEATURE_COLUMNS` order.
        """
        if isinstance(val, (list, tuple)):
            if len(val) != len(FEATURE_COLUMNS):
                raise ValueError(f"Expected exactly {len(FEATURE_COLUMNS)} features, got {len(val)}.")
            mapping = {col: item for col, item in zip(FEATURE_COLUMNS, val)}
        elif isinstance(val, dict):
            if set(val.keys()) != set(FEATURE_COLUMNS):
                raise ValueError("Feature keys must match the exact 33 FEATURE_COLUMNS set.")
            mapping = {col: val[col] for col in FEATURE_COLUMNS}
        else:
            raise ValueError("features must be a 33-element list or named dict.")

        cleaned: dict[str, float] = {}
        binary_set = set(BINARY_FEATURE_COLUMNS)
        for col, raw_v in mapping.items():
            if isinstance(raw_v, (bool, str, bytes, complex)) or not isinstance(raw_v, (int, float)):
                raise ValueError(f"Feature '{col}' must be a finite real number, not bool/str.")
            fval = float(raw_v)
            if not math.isfinite(fval):
                raise ValueError(f"Feature '{col}' must be finite, got {fval}.")
            if col in binary_set and fval not in (0.0, 1.0):
                raise ValueError(f"Binary feature '{col}' must be 0 or 1, got {fval}.")
            cleaned[col] = fval
        return cleaned


class ModelOutputBlock(BaseModel):
    """
    Isolated model-calibration output block nested inside decision responses.

    Use: Keeps model ranking score and validation-calibrated threshold separate from app policy.
    What this class contains: Scoring bank, sigmoid score, bank threshold, binary alert, versions.
    Technologies used and why: Pydantic v2 sub-model enforcing non-conflation of model vs. policy.
    Key design and overall design: Always exposes active profile, dataset, split, and threshold IDs.
    """

    scoring_bank: BankId
    fraud_risk_score: float = Field(ge=0.0, le=1.0)
    applied_threshold: float = Field(ge=0.0, le=1.0)
    threshold_id: str
    threshold_set_id: str
    model_alert: bool
    model_version: str
    feature_schema_version: str
    profile_id: ProfileId
    dataset_version: str
    evaluation_split: str


class TransactionDecisionOut(BaseModel):
    """
    API response returned by `/transactions/score`.

    Use: Presents full model calibration + bounded graph signal + policy outcome + privacy scope.
    What this class contains: IDs, ledger role, replay flag, nested `ModelOutputBlock`, policy result.
    Technologies used and why: Pydantic v2 response contract with explicit `PrivacyScope`.
    Key design and overall design: Exposes both bank-local audit fields and alert IDs emitted.
    """

    transaction_id: str
    origin_bank_id: BankId
    ledger_bank_id: BankId
    entry_role: LedgerEntryRole
    is_replay: bool = False
    model_output: ModelOutputBlock
    graph_signal: float = Field(ge=0.0, le=1.0)
    risk_score: float = Field(ge=0.0, le=1.0)
    decision: DecisionType
    risk_level: RiskLevel
    transaction_status: TransactionStatus
    decision_policy_version: str
    graph_policy_version: str
    privacy_scope: PrivacyScope
    observed_indicators: list[str] = Field(default_factory=list)
    cross_bank_alerts_emitted: list[str] = Field(default_factory=list)
    timestamp: str


class CrossBankAlertMessage(BaseModel):
    """
    Minimized, HMAC-authenticated cross-bank alert token exchanged between banks.

    Use: Communicates precautionary fan-out/mule alerts without leaking raw TX rows or amounts.
    What this class contains: Alert metadata, owned `target_account_ids`, TTL, bucket floor, HMAC.
    Technologies used and why: `extra="forbid"` physically prevents smuggling `trigger_transaction_id`.
    Key design and overall design: Enforces strict `source != target`, `expires_at > issued_at`, discrete bin floor.
    """

    model_config = ConfigDict(extra="forbid")

    alert_id: str = Field(min_length=3, max_length=64)
    pattern_type: AlertPatternType
    source_bank: BankId
    target_bank: BankId
    target_account_ids: list[str] = Field(min_length=1)
    hop_index: int = Field(ge=1, le=3)
    issued_at: datetime
    expires_at: datetime
    alert_floor_inr: int
    severity: RiskLevel
    correlation_token_id: str = Field(min_length=8, max_length=128)
    token_mac: str = Field(min_length=16, max_length=128)

    @field_validator("alert_floor_inr")
    @classmethod
    def _validate_floor_bin(cls, val: int) -> int:
        """
        Require discrete bin membership in `ALERT_FLOOR_BINS_INR` to prevent exact amount leakage.

        Use: Enforces quantized lower-bound representation for cross-bank relay rule.
        How it works: Rejects any integer not in `ALERT_FLOOR_BINS_INR`.
        Concepts: Discrete bucket quantization privacy invariant.
        Places used: `CrossBankAlertMessage` validation.
        Output: Before: integer rupee floor. After: validated discrete bin integer.
        """
        if isinstance(val, bool) or val not in ALERT_FLOOR_BINS_INR:
            raise ValueError(f"alert_floor_inr must be one of {ALERT_FLOOR_BINS_INR}, got {val}.")
        return val

    @model_validator(mode="after")
    def _check_cross_bank_invariants(self) -> "CrossBankAlertMessage":
        """
        Verify cross-bank directional isolation and strictly positive TTL window.

        Use: Prevents self-addressed alert loops and already-expired alert tokens.
        How it works: Ensures `source_bank != target_bank` (for cross-bank patterns),
                      `expires_at > issued_at`, and non-empty `target_account_ids`.
        Concepts: Inter-bank alert boundary invariant enforcement.
        Places used: `CrossBankAlertMessage` validation.
        Output: Before: parsed message. After: verified instance or ValueError.
        """
        if self.pattern_type in (
            AlertPatternType.CROSS_BANK_FAN_OUT,
            AlertPatternType.MULE_CHAIN_HOP,
        ) and self.source_bank == self.target_bank:
            raise ValueError("Cross-bank alert token requires source_bank != target_bank.")
        if self.expires_at <= self.issued_at:
            raise ValueError("expires_at must be strictly greater than issued_at.")
        return self


class AuthorizeStepUpIn(BaseModel):
    """
    Request body for `POST /transactions/{transaction_id}/authorize`.

    Use: Captures customer step-up approval or denial during `STEP_UP_PENDING`.
    What this class contains: Boolean `approved` and optional operator/channel `note`.
    Technologies used and why: Pydantic v2 strict body model with `extra="forbid"`.
    Key design and overall design: Explicit boolean approval avoids string-parsing ambiguity.
    """

    model_config = ConfigDict(extra="forbid")

    approved: bool
    note: Optional[str] = Field(default=None, max_length=256)


class ReviewActionIn(BaseModel):
    """
    Request body for `POST /review/{transaction_id}/confirm-fraud` and `/mark-genuine`.

    Use: Logs authenticated analyst disposition for `HELD` transactions.
    What this class contains: Non-empty `reviewer_id` and optional `notes`.
    Technologies used and why: Pydantic v2 `extra="forbid"` audit contract.
    Key design and overall design: Feeds `ReviewerFeedback` table without online model mutation.
    """

    model_config = ConfigDict(extra="forbid")

    reviewer_id: str = Field(min_length=2, max_length=64)
    notes: Optional[str] = Field(default=None, max_length=512)


class ResolveAlertIn(BaseModel):
    """
    Request body for `POST /alerts/{alert_id}/resolve`.

    Use: Allows target bank to resolve a precautionary cross-bank hold owned by its accounts.
    What this class contains: Resolver ID, outcome confirmation flag, optional note.
    Technologies used and why: Pydantic v2 `extra="forbid"` body contract.
    Key design and overall design: Drives `AccountHoldReason` recomputation (`FROZEN > HELD > ACTIVE`).
    """

    model_config = ConfigDict(extra="forbid")

    resolved_by: str = Field(min_length=2, max_length=64)
    confirm_fraud: bool = False
    note: Optional[str] = Field(default=None, max_length=512)


class AccountOut(BaseModel):
    """
    Response model for bank-isolated `GET /accounts/{account_id}`.

    Use: Exposes account status, balance, segment, and unresolved hold reasons to owning bank only.
    What this class contains: Account attributes and active hold-reason list.
    Technologies used and why: Pydantic v2 response contract.
    Key design and overall design: Enforces zero cross-bank balance/hold exposure via auth gate.
    """

    account_id: str
    bank_id: BankId
    customer_segment: str
    balance: float
    status: AccountStatus
    active_hold_reasons: list[dict[str, Any]] = Field(default_factory=list)


class AlertOut(BaseModel):
    """
    Bank-scoped alert response returned by `GET /alerts`.

    Use: Surfaces only `target_account_ids` belonging to the authenticated calling bank.
    What this class contains: Alert identifiers, pattern, floor bucket, status, timestamps, privacy scope.
    Technologies used and why: Pydantic v2 response model enforcing cross-bank redaction.
    Key design and overall design: Excludes `trigger_transaction_id` and external accounts.
    """

    alert_id: str
    pattern_type: AlertPatternType
    source_bank: BankId
    target_bank: BankId
    target_account_ids: list[str]
    hop_index: int
    issued_at: str
    expires_at: str
    alert_floor_inr: int
    severity: RiskLevel
    correlation_token_id: str
    status: str
    privacy_scope: PrivacyScope


class HealthOut(BaseModel):
    """
    System health & active profile provenance exposed by `GET /health`.

    Use: Reports active profile, artifact versions, evaluation split, graph mode, and DB/model status.
    What this class contains: Active profile identifiers, policy versions, readiness booleans.
    Technologies used and why: Pydantic v2 response contract preventing unattributed runs.
    Key design and overall design: Exposes provenance on every health check.
    """

    status: Literal["ok", "degraded"]
    profile_id: ProfileId
    model_version: str
    dataset_version: str
    calibration_split: str
    evaluation_split: str
    threshold_set_id: str
    decision_policy_version: str
    graph_policy_version: str
    graph_mode: GraphMode
    privacy_scope: PrivacyScope
    db_ready: bool
    model_ready: bool


class EvaluationAccountingSummary(BaseModel):
    """
    Mutually exclusive transaction accounting and dual coverage report schema.

    Use: Guarantees zero silent drops in `live_eval.py` and displays rejection breakdowns clearly.
    What this class contains: Pre-submit skip counts, HTTP outcome counts, and dual coverage ratios.
    Technologies used and why: Pydantic v2 `@model_validator` verifies exact accounting identities.
    Key design and overall design: Separates unique detection coverage from replay-inclusive API coverage.
    """

    total_dataset_rows: int = Field(ge=0)
    skipped_pre_submit: int = Field(ge=0)
    submitted_to_api: int = Field(ge=0)
    scored_unique: int = Field(ge=0)
    valid_idempotent_replay: int = Field(ge=0)
    rejected_auth_or_ownership: int = Field(ge=0)
    rejected_schema_or_contract: int = Field(ge=0)
    rejected_idempotency_conflict: int = Field(ge=0)
    errored_runtime: int = Field(ge=0)
    rejection_subcategories: dict[str, int] = Field(default_factory=dict)
    eligible_unique_submitted: int = Field(ge=0)
    unique_scoring_coverage: float = Field(ge=0.0, le=1.0)
    operational_processing_coverage: float = Field(ge=0.0, le=1.0)

    @model_validator(mode="after")
    def _verify_accounting_identities(self) -> "EvaluationAccountingSummary":
        """
        Enforce exact mathematical identities across all mutually exclusive outcome buckets.

        Use: Prevents silently dropped rows or double-counted evaluation transactions.
        How it works: Asserts top-level sum, API outcome sum, and `eligible_unique_submitted` parity.
        Concepts: Conservation-of-count accounting invariant.
        Places used: `evaluation/live_eval.py`, `tests/unit/test_p3_schemas_and_config.py`.
        Output: Before: populated accounting object. After: verified summary or ValueError.
        """
        if self.total_dataset_rows != self.skipped_pre_submit + self.submitted_to_api:
            raise ValueError("Accounting mismatch: total_dataset_rows != skipped_pre_submit + submitted_to_api.")
        api_sum = (
            self.scored_unique
            + self.valid_idempotent_replay
            + self.rejected_auth_or_ownership
            + self.rejected_schema_or_contract
            + self.rejected_idempotency_conflict
            + self.errored_runtime
        )
        if self.submitted_to_api != api_sum:
            raise ValueError("Accounting mismatch: submitted_to_api != sum of mutually exclusive API outcomes.")
        expected_eligible = max(0, self.total_dataset_rows - self.skipped_pre_submit - self.valid_idempotent_replay)
        if self.eligible_unique_submitted != expected_eligible:
            raise ValueError("Accounting mismatch: eligible_unique_submitted disagrees with row totals.")
        return self
