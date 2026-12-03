"""
transactions.py — Authenticated transaction and engineered-feature scoring FastAPI router.

What this file does:
    Exposes `POST /transactions/score` (Milestone 1 E2E raw transaction -> bank ownership
    check -> 33-feature extraction -> CPU model -> separated decision policy -> persisted
    SQLite ledger/prediction/action -> API response) and `POST /transactions/score-features`
    (direct 33-feature regression parity scoring).

Overall design:
    - Enforces `require_bank_auth` on every call; verifies `payload.bank_id == auth.bank_id`
      and `sender_account.bank_id == auth.bank_id` before any feature computation.
    - Integrates idempotency checks (`200` replay vs. `409` conflict), fail-closed `503`
      when no verified model is active, and pluggable Stage 4/5 hooks (`feature_history_service`,
      `graph_engine`, `mock_bank_service`, `alert_service`) without duplicating scoring code.

Elements:
    router, compute_payload_hash, build_decision_response_from_db
    score_raw_transaction, score_engineered_features

Final output:
    FastAPI router mounted on main application handling transaction scoring routes.
"""

import hashlib
import json
from typing import Any, Optional

from fastapi import APIRouter, Depends, HTTPException, Query, Request, status
from sqlalchemy import desc, select
from sqlalchemy.orm import Session

from backend.app.auth import AuthContext, assert_bank_owns_resource, require_bank_auth
from backend.app.config import AppSettings
from backend.app.routers.system import get_db
from shared.db_models import (
    Account,
    DecisionAction,
    FraudPrediction,
    Transaction,
    utc_now_naive,
)
from shared.schemas import (
    AuthorizeStepUpIn,
    BankId,
    DecisionType,
    EngineeredFeaturesIn,
    LedgerEntryRole,
    ModelOutputBlock,
    PrivacyScope,
    ProfileId,
    RawTransactionIn,
    RiskLevel,
    TransactionDecisionOut,
    TransactionStatus,
)
from src.fraud_ml.features.feature_engineering import (
    FEATURE_COLUMNS,
    engineer_single_transaction,
)

router = APIRouter(prefix="/transactions", tags=["transactions"])


def compute_payload_hash(payload: RawTransactionIn) -> str:
    """
    Compute canonical SHA-256 hex digest of a validated `RawTransactionIn` payload.

    Use: Supports Contract H idempotent replay vs. `409` payload-mismatch conflict detection.
    How it works: Serializes canonical fields with sorted keys and fixed UTC formatting into SHA-256.
    Concepts: Canonical payload fingerprinting for HTTP idempotency.
    Places used: `score_raw_transaction`, `mock_bank.py`, Stage 3/4 tests.
    Output: Before: `RawTransactionIn`. After: 64-character SHA-256 hex string.
    """
    canonical = {
        "transaction_id": payload.transaction_id,
        "timestamp": payload.timestamp.strftime("%Y-%m-%d %H:%M:%S"),
        "bank_id": payload.bank_id.value,
        "sender_account_id": payload.sender_account_id,
        "receiver_account_id": payload.receiver_account_id,
        "amount": float(payload.amount),
        "currency": payload.currency,
        "transaction_type": payload.transaction_type.value,
        "merchant_category": payload.merchant_category.value,
    }
    encoded = json.dumps(canonical, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def build_decision_response_from_db(
    tx: Transaction,
    pred: FraudPrediction,
    latest_action: DecisionAction,
    *,
    is_replay: bool = False,
    cross_bank_alerts_emitted: Optional[list[str]] = None,
) -> TransactionDecisionOut:
    """
    Assemble a `TransactionDecisionOut` DTO from persisted SQLite ORM rows.

    Use: Shared response serializer for fresh transactions and idempotent cache hits.
    How it works: Reconstructs `ModelOutputBlock` and policy fields from `Transaction`,
                  `FraudPrediction`, and `DecisionAction`.
    Concepts: Single authoritative DB-to-API serialization mapping.
    Places used: `score_raw_transaction` (live & replay paths), `transactions` query routes.
    Output: Before: ORM row triplet. After: validated `TransactionDecisionOut` model.
    """
    return TransactionDecisionOut(
        transaction_id=tx.transaction_id,
        origin_bank_id=BankId(tx.origin_bank_id),
        ledger_bank_id=BankId(tx.ledger_bank_id),
        entry_role=LedgerEntryRole(tx.entry_role),
        is_replay=is_replay,
        model_output=ModelOutputBlock(
            scoring_bank=BankId(pred.scoring_bank),
            fraud_risk_score=float(pred.fraud_risk_score),
            applied_threshold=float(pred.applied_threshold),
            threshold_id=pred.threshold_id,
            threshold_set_id=pred.threshold_set_id,
            model_alert=bool(pred.model_alert),
            model_version=pred.model_version,
            feature_schema_version=pred.feature_schema_version,
            profile_id=ProfileId(pred.profile_id),
            dataset_version=pred.dataset_version,
            evaluation_split=pred.evaluation_split,
        ),
        graph_signal=float(pred.graph_signal),
        risk_score=float(pred.risk_score),
        decision=DecisionType(latest_action.decision),
        risk_level=RiskLevel(latest_action.risk_level),
        transaction_status=TransactionStatus(tx.status),
        decision_policy_version=pred.decision_policy_version,
        graph_policy_version=pred.graph_policy_version,
        privacy_scope=PrivacyScope(pred.privacy_scope),
        observed_indicators=list(json.loads(pred.observed_indicators_json)),
        cross_bank_alerts_emitted=list(cross_bank_alerts_emitted or []),
        timestamp=tx.timestamp.strftime("%Y-%m-%d %H:%M:%S"),
    )


def _extract_cold_start_features(payload: RawTransactionIn) -> dict[str, float]:
    """
    Extract cold-start 33 features when no causal history service is attached (Milestone 1).

    Use: Executes the verified `engineer_single_transaction` transform in Stage 3 standalone mode.
    How it works: Maps `RawTransactionIn` into a scoring dict and runs `engineer_single_transaction`.
    Concepts: Shared feature-contract reuse even before Stage 4 history persistence wires in.
    Places used: `score_raw_transaction` when `feature_history_service` is None.
    Output: Before: `RawTransactionIn`. After: ordered `dict[str, float]` of length 33.
    """
    tx_dict = {
        "transaction_id": payload.transaction_id,
        "timestamp": payload.timestamp.strftime("%Y-%m-%d %H:%M:%S"),
        "sender_account_id": payload.sender_account_id,
        "receiver_account_id": payload.receiver_account_id,
        "amount": float(payload.amount),
        "transaction_type": payload.transaction_type.value,
        "merchant_category": payload.merchant_category.value,
    }
    feat_df = engineer_single_transaction(tx_dict, prior_history_df=None)
    row = feat_df.iloc[0]
    return {col: float(row[col]) for col in FEATURE_COLUMNS}


@router.post("/score", response_model=TransactionDecisionOut)
def score_raw_transaction(
    payload: RawTransactionIn,
    request: Request,
    auth: AuthContext = Depends(require_bank_auth),
    db: Session = Depends(get_db),
) -> TransactionDecisionOut:
    """
    Score one authenticated bank transaction, apply policy/graph rules, and persist decision.

    Use: Core Milestone 1–5 transaction scoring and persistence endpoint.
    How it works: Verifies bank ownership (`403`), resolves model registry readiness (`503`),
                  checks idempotency (`200` replay / `409` conflict), validates DB accounts (`422`/`403`),
                  extracts 33 causal features, scores via `ModelRegistry`, evaluates graph & operational
                  policy, persists `Transaction`/`FraudPrediction`/`DecisionAction` (or `mock_bank`),
                  and returns `TransactionDecisionOut`.
    Concepts: Bank-authenticated end-to-end fraud decision orchestration.
    Places used: API clients, `replay_runner.py`, `live_eval.py`, E2E tests.
    Output: Before: `RawTransactionIn` + `X-Bank-Api-Key`. After: persisted `TransactionDecisionOut`.
    """
    settings: AppSettings = request.app.state.settings
    assert auth.bank_id is not None
    assert_bank_owns_resource(auth, payload.bank_id, resource_label="transaction.bank_id")

    registry = getattr(request.app.state, "model_registry", None)
    if registry is None or not registry.is_ready:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="No verified CPU model bundle is active.",
        )

    payload_hash = compute_payload_hash(payload)
    existing_tx = db.get(Transaction, payload.transaction_id)
    if existing_tx is not None:
        if existing_tx.is_warmup:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="duplicate_conflict_409: transaction_id collides with warmup record.",
            )
        assert_bank_owns_resource(auth, existing_tx.origin_bank_id, resource_label="existing_tx")
        if existing_tx.request_payload_hash != payload_hash:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="duplicate_conflict_409: conflicting payload for existing transaction_id.",
            )
        existing_pred = db.scalars(
            select(FraudPrediction).where(FraudPrediction.transaction_id == existing_tx.transaction_id)
        ).first()
        latest_act = db.scalars(
            select(DecisionAction)
            .where(DecisionAction.transaction_id == existing_tx.transaction_id)
            .order_by(desc(DecisionAction.id))
        ).first()
        if existing_pred is None or latest_act is None:
            raise HTTPException(status_code=500, detail="Corrupt existing prediction trace.")
        return build_decision_response_from_db(existing_tx, existing_pred, latest_act, is_replay=True)

    sender_acct = db.get(Account, payload.sender_account_id)
    receiver_acct = db.get(Account, payload.receiver_account_id)
    if sender_acct is None or receiver_acct is None:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="unknown_account_or_vocab: sender or receiver account does not exist in active profile.",
        )
    assert_bank_owns_resource(auth, sender_acct.bank_id, resource_label="sender_account")

    history_service = getattr(request.app.state, "feature_history_service", None)
    if history_service is not None:
        try:
            ordered_features = history_service.extract_features_for_tx(
                db=db,
                profile=settings.profile,
                auth_bank=auth.bank_id,
                payload=payload,
            )
        except ValueError as exc:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail=str(exc),
            ) from exc
    else:
        ordered_features = _extract_cold_start_features(payload)

    model_output = registry.score_features(auth.bank_id, ordered_features)

    graph_engine = getattr(request.app.state, "graph_engine", None)
    if graph_engine is not None:
        graph_res = graph_engine.evaluate_candidate(
            db=db,
            settings=settings,
            auth_bank=auth.bank_id,
            payload=payload,
            receiver_bank_id=BankId(receiver_acct.bank_id),
        )
        graph_signal = float(graph_res.graph_signal)
        observed_indicators = list(graph_res.observed_indicators)
        pending_tokens = list(graph_res.alert_tokens)
        alert_privacy_scope = graph_res.privacy_scope
    else:
        graph_signal = 0.0
        observed_indicators = []
        pending_tokens = []
        alert_privacy_scope = settings.privacy_scope

    policy_res = request.app.state.decision_policy.evaluate_policy(
        model_output.fraud_risk_score,
        graph_signal=graph_signal,
        graph_weight=settings.graph_weight if graph_engine is not None else 0.0,
    )

    mock_bank = getattr(request.app.state, "mock_bank_service", None)
    if mock_bank is not None:
        tx_row, pred_row, act_row = mock_bank.persist_scored_transaction(
            db=db,
            settings=settings,
            payload=payload,
            payload_hash=payload_hash,
            sender_acct=sender_acct,
            ordered_features=ordered_features,
            model_output=model_output,
            policy_res=policy_res,
            observed_indicators=observed_indicators,
        )
    else:
        now = utc_now_naive()
        final_status = policy_res.initial_transaction_status
        note_str: Optional[str] = None
        if final_status == TransactionStatus.COMPLETED:
            if sender_acct.balance >= payload.amount:
                sender_acct.balance = float(sender_acct.balance - payload.amount)
                sender_acct.updated_at = now
            else:
                final_status = TransactionStatus.REJECTED_INSUFFICIENT_FUNDS
                note_str = "Rejected due to insufficient sender balance."

        tx_row = Transaction(
            transaction_id=payload.transaction_id,
            timestamp=payload.timestamp,
            origin_bank_id=payload.bank_id.value,
            ledger_bank_id=payload.bank_id.value,
            entry_role=LedgerEntryRole.ORIGINATED.value,
            sender_account_id=payload.sender_account_id,
            receiver_account_id=payload.receiver_account_id,
            amount=float(payload.amount),
            currency=payload.currency,
            transaction_type=payload.transaction_type.value,
            merchant_category=payload.merchant_category.value,
            status=final_status.value,
            request_payload_hash=payload_hash,
            is_warmup=False,
            profile_id=settings.profile.profile_id.value,
            dataset_version=settings.profile.dataset_version,
            created_at=now,
            updated_at=now,
        )
        pred_row = FraudPrediction(
            transaction_id=payload.transaction_id,
            profile_id=settings.profile.profile_id.value,
            model_version=model_output.model_version,
            feature_schema_version=model_output.feature_schema_version,
            dataset_version=model_output.dataset_version,
            evaluation_split=model_output.evaluation_split,
            scoring_bank=model_output.scoring_bank.value,
            fraud_risk_score=float(model_output.fraud_risk_score),
            applied_threshold=float(model_output.applied_threshold),
            threshold_id=model_output.threshold_id,
            threshold_set_id=model_output.threshold_set_id,
            model_alert=bool(model_output.model_alert),
            graph_signal=float(policy_res.graph_signal),
            risk_score=float(policy_res.risk_score),
            decision_policy_version=policy_res.decision_policy_version,
            graph_policy_version=settings.graph_policy_version,
            privacy_scope=settings.privacy_scope.value,
            observed_indicators_json=json.dumps(observed_indicators),
            feature_snapshot_json=json.dumps(ordered_features),
            created_at=now,
        )
        act_row = DecisionAction(
            transaction_id=payload.transaction_id,
            bank_id=payload.bank_id.value,
            decision=policy_res.decision.value,
            risk_level=policy_res.risk_level.value,
            resulting_status=final_status.value,
            actor="POLICY_ENGINE",
            note=note_str,
            created_at=now,
        )
        db.add(tx_row)
        db.flush()
        db.add(pred_row)
        db.add(act_row)

    emitted_ids: list[str] = []
    alert_service = getattr(request.app.state, "alert_service", None)
    if alert_service is not None and pending_tokens:
        emitted_ids = alert_service.dispatch_alert_tokens(
            db=db,
            tokens=pending_tokens,
            privacy_scope=alert_privacy_scope,
        )

    db.commit()
    return build_decision_response_from_db(
        tx_row, pred_row, act_row, is_replay=False, cross_bank_alerts_emitted=emitted_ids
    )


@router.post("/score-features")
def score_engineered_features(
    payload: EngineeredFeaturesIn,
    request: Request,
    auth: AuthContext = Depends(require_bank_auth),
) -> dict[str, Any]:
    """
    Score a pre-computed 33-feature vector directly through the bank-bound CPU model.

    Use: Verifies exact numeric parity against Person 2 `fixtures.json` and Person 1 `stage6_regression_p3.json`.
    How it works: Authenticates bank caller, checks `payload.bank_id == auth.bank_id`, invokes
                  `ModelRegistry.score_features` and `DecisionPolicyService` (`graph_signal=0.0`).
    Concepts: Stateless feature-level CPU parity endpoint.
    Places used: Stage 3 parity tests, model validation scripts.
    Output: Before: `EngineeredFeaturesIn` + bank API key. After: structured score + policy JSON dict.
    """
    settings: AppSettings = request.app.state.settings
    assert auth.bank_id is not None
    assert_bank_owns_resource(auth, payload.bank_id, resource_label="features.bank_id")

    registry = getattr(request.app.state, "model_registry", None)
    if registry is None or not registry.is_ready:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="No verified CPU model bundle is active.",
        )

    model_output = registry.score_features(auth.bank_id, payload.features)
    policy_res = request.app.state.decision_policy.evaluate_policy(
        model_output.fraud_risk_score,
        graph_signal=0.0,
        graph_weight=0.0,
    )
    return {
        "transaction_id": payload.transaction_id,
        "status": "scored_engineered_features",
        "model_output": model_output.model_dump(mode="json"),
        "graph_signal": policy_res.graph_signal,
        "risk_score": policy_res.risk_score,
        "decision": policy_res.decision.value,
        "risk_level": policy_res.risk_level.value,
        "decision_policy_version": policy_res.decision_policy_version,
        "privacy_scope": settings.privacy_scope.value,
    }


@router.post("/{transaction_id}/authorize")
def authorize_step_up_route(
    transaction_id: str,
    payload: AuthorizeStepUpIn,
    request: Request,
    auth: AuthContext = Depends(require_bank_auth),
    db: Session = Depends(get_db),
) -> dict[str, str]:
    """
    Authorize or deny a bank's `STEP_UP_PENDING` transaction.

    Use: Resolves customer step-up authentication verification cleanly within owning bank.
    How it works: Authenticates caller via `require_bank_auth` and delegates to
                  `MockBankService.authorize_step_up()`.
    Concepts: Bank-isolated two-phase customer step-up settlement.
    Places used: Interactive simulator, replay runner, Stage 4/8 tests.
    Output: Before: `STEP_UP_PENDING` transaction. After: `{transaction_id, transaction_status, account_status}`.
    """
    assert auth.bank_id is not None
    return request.app.state.mock_bank_service.authorize_step_up(
        db=db,
        auth_bank=auth.bank_id,
        transaction_id=transaction_id,
        approved=payload.approved,
        note=payload.note,
    )


@router.get("")
def list_bank_transactions(
    request: Request,
    auth: AuthContext = Depends(require_bank_auth),
    db: Session = Depends(get_db),
    status_filter: Optional[TransactionStatus] = Query(default=None, alias="status"),
    include_warmup: bool = Query(default=False),
    limit: int = Query(default=50, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
) -> list[TransactionDecisionOut]:
    """
    List transactions strictly within the authenticated bank's originating silo.

    Use: Backs dashboard queue/overview views while blocking any cross-bank raw TX visibility.
    How it works: Triggers lazy timeout expiry for the calling bank, queries `Transaction`
                  filtered to `ledger_bank_id == origin_bank_id == auth_bank`, joins
                  `FraudPrediction` and latest `DecisionAction`, and serializes outputs.
    Concepts: Strictly scoped bank-local query with lazy SLA expiration.
    Places used: Dashboard Investigation/Overview views, Stage 4/7 tests.
    Output: Before: optional status/pagination query params. After: list of `TransactionDecisionOut`.
    """
    assert auth.bank_id is not None
    mock_bank = getattr(request.app.state, "mock_bank_service", None)
    if mock_bank is not None:
        if mock_bank.expire_stale_transactions(db, bank_id=auth.bank_id.value) > 0:
            db.commit()

    stmt = (
        select(Transaction)
        .where(
            Transaction.ledger_bank_id == auth.bank_id.value,
            Transaction.origin_bank_id == auth.bank_id.value,
        )
        .order_by(desc(Transaction.timestamp), desc(Transaction.transaction_id))
    )
    if not include_warmup:
        stmt = stmt.where(Transaction.is_warmup.is_(False))
    if status_filter is not None:
        stmt = stmt.where(Transaction.status == status_filter.value)
    tx_rows = db.scalars(stmt.offset(offset).limit(limit)).all()

    results: list[TransactionDecisionOut] = []
    for tx in tx_rows:
        pred = db.scalars(
            select(FraudPrediction).where(FraudPrediction.transaction_id == tx.transaction_id)
        ).first()
        act = db.scalars(
            select(DecisionAction)
            .where(DecisionAction.transaction_id == tx.transaction_id)
            .order_by(desc(DecisionAction.id))
        ).first()
        if pred is not None and act is not None:
            results.append(build_decision_response_from_db(tx, pred, act, is_replay=False))
    return results
