"""
mock_bank.py — Simulated bank ledger settlement, concurrent hold precedence, and review workflows.

What this file does:
    Manages mock-bank ledger state (`COMPLETED`, `STEP_UP_PENDING`, `HELD`, `REJECTED`,
    `REJECTED_INSUFFICIENT_FUNDS`, `EXPIRED`), enforces `FROZEN > HELD > ACTIVE` account hold
    precedence via `AccountHoldReason`, expires stale pending/held transactions lazily, and
    implements customer `STEP_UP` authorization and analyst review transitions.

Overall design:
    - Recomputes `Account.status` solely from active unresolved `AccountHoldReason` records so
      resolving one hold never prematurely unblocks another active hold or downgrades `FROZEN`.
    - Persists `Transaction` into bank-local history regardless of approve/hold/block outcome so
      causal features match offline `engineer_features`, while ledger balances mutate ONLY on
      `COMPLETED`.

Elements:
    MockBankService (recompute_account_status, add_hold_reason, resolve_hold_reasons,
                     expire_stale_transactions, persist_scored_transaction,
                     authorize_step_up, review_transaction)

Final output:
    Transactional state machine service attached to `app.state.mock_bank_service`.
"""

from datetime import datetime, timedelta
import json
from typing import Optional

from fastapi import HTTPException, status
from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.app.config import AppSettings
from backend.app.services.decision_policy import PolicyEvaluationResult
from shared.db_models import (
    Account,
    AccountHoldReason,
    DecisionAction,
    FraudPrediction,
    ReviewerFeedback,
    Transaction,
    utc_now_naive,
)
from shared.schemas import (
    AccountStatus,
    BankId,
    DecisionType,
    LedgerEntryRole,
    ModelOutputBlock,
    RawTransactionIn,
    RiskLevel,
    TransactionStatus,
)


class MockBankService:
    """
    Bank-isolated ledger settlement, hold-reason state machine, and review service.

    Use: Encapsulates all account balance and restriction transitions across routers and expiry checks.
    What this class contains: Hold precedence recomputation, scoring persistence, timeouts, review APIs.
    Technologies used and why: SQLAlchemy 2.0 ORM transactional state mutations.
    Key design and overall design: Guarantees `FROZEN > HELD > ACTIVE` and strict bank ownership.
    """

    def recompute_account_status(
        self,
        db: Session,
        account_id: str,
        *,
        now: Optional[datetime] = None,
    ) -> AccountStatus:
        """
        Recompute an account's status strictly from all active unresolved hold reasons.

        Use: Prevents resolving one alert/TX hold from clearing another hold or `FROZEN` status.
        How it works: Queries active `AccountHoldReason` rows (`is_active == True`), selects max
                      precedence (`FROZEN > HELD > ACTIVE`), updates `Account.status`, and returns it.
        Concepts: Monotonic set-derived account restriction precedence.
        Places used: `add_hold_reason`, `resolve_hold_reasons`, `alerts.py`.
        Output: Before: active hold reason rows. After: recomputed `AccountStatus`.
        """
        ts = now or utc_now_naive()
        acct = db.get(Account, account_id)
        if acct is None:
            raise ValueError(f"Unknown account_id in recompute_account_status: {account_id}")
        active_reasons = db.scalars(
            select(AccountHoldReason).where(
                AccountHoldReason.account_id == account_id,
                AccountHoldReason.is_active.is_(True),
            )
        ).all()
        if any(r.target_status == AccountStatus.FROZEN.value for r in active_reasons):
            new_status = AccountStatus.FROZEN
        elif active_reasons:
            new_status = AccountStatus.HELD
        else:
            new_status = AccountStatus.ACTIVE
        acct.status = new_status.value
        acct.updated_at = ts
        return new_status

    def add_hold_reason(
        self,
        db: Session,
        account: Account,
        *,
        reason_type: str,
        target_status: AccountStatus,
        source_ref: str,
        now: Optional[datetime] = None,
    ) -> AccountStatus:
        """
        Idempotently attach an active hold/freeze reason to `account` and recompute standing.

        Use: Applies `TRANSACTION_HOLD`, `CONFIRMED_FRAUD_FREEZE`, or `CROSS_BANK_ALERT`.
        How it works: Looks up existing `(account_id, reason_type, source_ref)` row, creates or
                      reactivates it, flushes, and delegates to `recompute_account_status()`.
        Concepts: Idempotent hold-reason ledger + precedence preservation.
        Places used: `persist_scored_transaction`, `review_transaction`, `alerts.py`.
        Output: Before: account state. After: updated `AccountStatus`.
        """
        ts = now or utc_now_naive()
        existing = db.scalars(
            select(AccountHoldReason).where(
                AccountHoldReason.account_id == account.account_id,
                AccountHoldReason.reason_type == reason_type,
                AccountHoldReason.source_ref == source_ref,
            )
        ).first()
        if existing is None:
            db.add(
                AccountHoldReason(
                    account_id=account.account_id,
                    bank_id=account.bank_id,
                    reason_type=reason_type,
                    target_status=target_status.value,
                    source_ref=source_ref,
                    is_active=True,
                    created_at=ts,
                )
            )
        else:
            existing.target_status = target_status.value
            existing.is_active = True
            existing.resolved_at = None
            existing.resolved_by = None
        db.flush()
        return self.recompute_account_status(db, account.account_id, now=ts)

    def resolve_hold_reasons(
        self,
        db: Session,
        account_id: str,
        *,
        source_ref: str,
        resolved_by: str,
        reason_type: Optional[str] = None,
        now: Optional[datetime] = None,
    ) -> AccountStatus:
        """
        Resolve active hold reasons tied to `source_ref` and recompute remaining account status.

        Use: Clears TX holds or alert holds safely without disturbing unrelated holds/freezes.
        How it works: Marks matching `is_active` rows False with `resolved_at`/`resolved_by`,
                      flushes, and calls `recompute_account_status()`.
        Concepts: Non-destructive restriction release preserving concurrent holds.
        Places used: `expire_stale_transactions`, `review_transaction`, `alerts.py`.
        Output: Before: active reason rows. After: recomputed `AccountStatus`.
        """
        ts = now or utc_now_naive()
        stmt = select(AccountHoldReason).where(
            AccountHoldReason.account_id == account_id,
            AccountHoldReason.source_ref == source_ref,
            AccountHoldReason.is_active.is_(True),
        )
        if reason_type is not None:
            stmt = stmt.where(AccountHoldReason.reason_type == reason_type)
        for row in db.scalars(stmt).all():
            row.is_active = False
            row.resolved_at = ts
            row.resolved_by = resolved_by
        db.flush()
        return self.recompute_account_status(db, account_id, now=ts)

    def expire_stale_transactions(
        self,
        db: Session,
        *,
        as_of_time: Optional[datetime] = None,
        bank_id: Optional[str] = None,
    ) -> int:
        """
        Lazily transition expired `STEP_UP_PENDING` (>60s) and `HELD` (>300s) transactions.

        Use: Avoids background cron complexity while guaranteeing deterministic TTL enforcement on read/action.
        How it works: Queries pending/held TXs with `expires_at <= ts`, sets `EXPIRED` or `REJECTED`,
                      releases `TRANSACTION_HOLD` for expired holds, and logs `TIMEOUT_REAPER` actions.
        Concepts: Lazy deadline evaluation at read and transition boundaries.
        Places used: `authorize_step_up`, `review_transaction`, `GET /accounts`, `GET /transactions`.
        Output: Before: possibly expired rows. After: count of expired transactions transitioned.
        """
        ts = as_of_time or utc_now_naive()
        stmt = select(Transaction).where(
            Transaction.status.in_(
                [TransactionStatus.STEP_UP_PENDING.value, TransactionStatus.HELD.value]
            ),
            Transaction.expires_at.is_not(None),
            Transaction.expires_at <= ts,
        )
        if bank_id is not None:
            stmt = stmt.where(Transaction.origin_bank_id == bank_id)

        expired_rows = db.scalars(stmt).all()
        count = 0
        for tx in expired_rows:
            if tx.status == TransactionStatus.STEP_UP_PENDING.value:
                tx.status = TransactionStatus.EXPIRED.value
                dec = DecisionType.STEP_UP.value
                rl = RiskLevel.MEDIUM.value
                note = "Step-up challenge expired after TTL."
            else:
                tx.status = TransactionStatus.REJECTED.value
                dec = DecisionType.HOLD.value
                rl = RiskLevel.HIGH.value
                note = "Transaction hold expired after TTL; transaction rejected."
                self.resolve_hold_reasons(
                    db,
                    tx.sender_account_id,
                    source_ref=tx.transaction_id,
                    resolved_by="TIMEOUT_REAPER",
                    reason_type="TRANSACTION_HOLD",
                    now=ts,
                )
            tx.updated_at = ts
            db.add(
                DecisionAction(
                    transaction_id=tx.transaction_id,
                    bank_id=tx.origin_bank_id,
                    decision=dec,
                    risk_level=rl,
                    resulting_status=tx.status,
                    actor="TIMEOUT_REAPER",
                    note=note,
                    created_at=ts,
                )
            )
            count += 1
        db.flush()
        return count

    def persist_scored_transaction(
        self,
        db: Session,
        settings: AppSettings,
        payload: RawTransactionIn,
        payload_hash: str,
        sender_acct: Account,
        ordered_features: dict[str, float],
        model_output: ModelOutputBlock,
        policy_res: PolicyEvaluationResult,
        observed_indicators: list[str],
        *,
        now: Optional[datetime] = None,
    ) -> tuple[Transaction, FraudPrediction, DecisionAction]:
        """
        Persist scored transaction, prediction snapshot, action log, and balance/hold effects.

        Use: Implements Stage 4 mock-bank settlement inside `POST /transactions/score`.
        How it works: Applies `FROZEN` guard and balance check on `APPROVE`, sets `expires_at` on
                      `STEP_UP`/`HOLD`, attaches `TRANSACTION_HOLD` on `HOLD`, and records TX in SQLite
                      history even when held or blocked.
        Concepts: Atomic settlement isolation (`COMPLETED`-only debit) + causal history logging.
        Places used: `transactions.py` (`POST /transactions/score`).
        Output: Before: scoring results + sender account. After: `(Transaction, FraudPrediction, DecisionAction)`.
        """
        ts = now or utc_now_naive()
        final_status = policy_res.initial_transaction_status
        expires_at: Optional[datetime] = None
        note: Optional[str] = None

        if policy_res.decision == DecisionType.APPROVE:
            if sender_acct.status == AccountStatus.FROZEN.value:
                final_status = TransactionStatus.REJECTED
                note = "Sender account is FROZEN; transfer rejected."
            elif sender_acct.balance >= payload.amount:
                sender_acct.balance = float(sender_acct.balance - payload.amount)
                sender_acct.updated_at = ts
                final_status = TransactionStatus.COMPLETED
            else:
                final_status = TransactionStatus.REJECTED_INSUFFICIENT_FUNDS
                note = "Rejected due to insufficient sender balance."
        elif policy_res.decision == DecisionType.STEP_UP:
            expires_at = ts + timedelta(seconds=settings.policy.step_up_ttl_seconds)
        elif policy_res.decision == DecisionType.HOLD:
            expires_at = ts + timedelta(seconds=settings.policy.hold_ttl_seconds)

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
            expires_at=expires_at,
            created_at=ts,
            updated_at=ts,
        )
        db.add(tx_row)
        db.flush()

        if policy_res.decision == DecisionType.HOLD:
            self.add_hold_reason(
                db,
                sender_acct,
                reason_type="TRANSACTION_HOLD",
                target_status=AccountStatus.HELD,
                source_ref=payload.transaction_id,
                now=ts,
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
            created_at=ts,
        )
        act_row = DecisionAction(
            transaction_id=payload.transaction_id,
            bank_id=payload.bank_id.value,
            decision=policy_res.decision.value,
            risk_level=policy_res.risk_level.value,
            resulting_status=final_status.value,
            actor="POLICY_ENGINE",
            note=note,
            created_at=ts,
        )
        db.add(pred_row)
        db.add(act_row)
        db.flush()
        return tx_row, pred_row, act_row

    def authorize_step_up(
        self,
        db: Session,
        auth_bank: BankId,
        transaction_id: str,
        *,
        approved: bool,
        note: Optional[str] = None,
        as_of_time: Optional[datetime] = None,
    ) -> dict[str, str]:
        """
        Process customer `STEP_UP` approval or denial with timeout and bank ownership enforcement.

        Use: Backs `POST /transactions/{transaction_id}/authorize`.
        How it works: Verifies ownership (`403`), runs lazy expiry first, checks status ==
                      `STEP_UP_PENDING` (`409` otherwise), settles balance if approved and affordable,
                      and logs `DecisionAction` + `ReviewerFeedback`.
        Concepts: Bank-isolated two-phase customer step-up transition.
        Places used: `transactions.py` (`POST /transactions/{id}/authorize`), Stage 4 tests.
        Output: Before: `STEP_UP_PENDING` transaction. After: updated status summary dict.
        """
        ts = as_of_time or utc_now_naive()
        tx = db.get(Transaction, transaction_id)
        if tx is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Transaction not found.")
        if tx.origin_bank_id != auth_bank.value:
            raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Cross-bank access denied.")

        self.expire_stale_transactions(db, as_of_time=ts, bank_id=auth_bank.value)
        db.refresh(tx)
        if tx.status != TransactionStatus.STEP_UP_PENDING.value:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=f"Transaction cannot be authorized from status '{tx.status}'.",
            )

        sender = db.get(Account, tx.sender_account_id)
        assert sender is not None
        if not approved:
            tx.status = TransactionStatus.REJECTED.value
            disposition = "STEP_UP_DENIED"
            action_dec = DecisionType.BLOCK.value
        elif sender.status == AccountStatus.FROZEN.value:
            tx.status = TransactionStatus.REJECTED.value
            disposition = "STEP_UP_AUTHORIZED_FROZEN_REJECTED"
            action_dec = DecisionType.BLOCK.value
        elif sender.balance >= tx.amount:
            sender.balance = float(sender.balance - tx.amount)
            sender.updated_at = ts
            tx.status = TransactionStatus.COMPLETED.value
            disposition = "STEP_UP_AUTHORIZED"
            action_dec = DecisionType.APPROVE.value
        else:
            tx.status = TransactionStatus.REJECTED_INSUFFICIENT_FUNDS.value
            disposition = "STEP_UP_AUTHORIZED_NSF"
            action_dec = DecisionType.BLOCK.value

        tx.updated_at = ts
        db.add(
            DecisionAction(
                transaction_id=tx.transaction_id,
                bank_id=tx.origin_bank_id,
                decision=action_dec,
                risk_level=RiskLevel.LOW.value if approved else RiskLevel.HIGH.value,
                resulting_status=tx.status,
                actor="CUSTOMER_STEP_UP",
                note=note,
                created_at=ts,
            )
        )
        db.add(
            ReviewerFeedback(
                transaction_id=tx.transaction_id,
                bank_id=tx.origin_bank_id,
                reviewer_id="customer_step_up",
                disposition=disposition,
                notes=note,
                created_at=ts,
            )
        )
        db.commit()
        return {
            "transaction_id": tx.transaction_id,
            "transaction_status": tx.status,
            "account_status": sender.status,
        }

    def review_transaction(
        self,
        db: Session,
        auth_bank: BankId,
        transaction_id: str,
        *,
        confirm_fraud: bool,
        reviewer_id: str,
        notes: Optional[str] = None,
        as_of_time: Optional[datetime] = None,
    ) -> dict[str, str]:
        """
        Execute analyst disposition (`confirm-fraud` or `mark-genuine`) on a `HELD` transaction.

        Use: Backs `/review/{transaction_id}/confirm-fraud` and `/mark-genuine`.
        How it works: Checks ownership (`403`), expires stale holds (`409` if no longer `HELD`),
                      resolves `TRANSACTION_HOLD`, either freezes sender (`CONFIRMED_FRAUD_FREEZE`)
                      and rejects TX, or settles genuine TX while preserving any concurrent holds/freezes.
        Concepts: Bank-isolated human review with `FROZEN > HELD > ACTIVE` preservation.
        Places used: `review.py`, Stage 4 tests.
        Output: Before: `HELD` transaction. After: `{transaction_id, transaction_status, account_status}`.
        """
        ts = as_of_time or utc_now_naive()
        tx = db.get(Transaction, transaction_id)
        if tx is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Transaction not found.")
        if tx.origin_bank_id != auth_bank.value:
            raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Cross-bank access denied.")

        self.expire_stale_transactions(db, as_of_time=ts, bank_id=auth_bank.value)
        db.refresh(tx)
        if tx.status != TransactionStatus.HELD.value:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=f"Transaction cannot be reviewed from status '{tx.status}'.",
            )

        sender = db.get(Account, tx.sender_account_id)
        assert sender is not None
        self.resolve_hold_reasons(
            db,
            sender.account_id,
            source_ref=tx.transaction_id,
            resolved_by=reviewer_id,
            reason_type="TRANSACTION_HOLD",
            now=ts,
        )

        if confirm_fraud:
            tx.status = TransactionStatus.REJECTED.value
            acct_status = self.add_hold_reason(
                db,
                sender,
                reason_type="CONFIRMED_FRAUD_FREEZE",
                target_status=AccountStatus.FROZEN,
                source_ref=tx.transaction_id,
                now=ts,
            )
            action_dec = DecisionType.BLOCK.value
            rl = RiskLevel.CRITICAL.value
            disp = "CONFIRMED_FRAUD"
        else:
            acct_status = self.recompute_account_status(db, sender.account_id, now=ts)
            if acct_status == AccountStatus.FROZEN:
                tx.status = TransactionStatus.REJECTED.value
            elif sender.balance >= tx.amount:
                sender.balance = float(sender.balance - tx.amount)
                sender.updated_at = ts
                tx.status = TransactionStatus.COMPLETED.value
            else:
                tx.status = TransactionStatus.REJECTED_INSUFFICIENT_FUNDS.value
            action_dec = DecisionType.APPROVE.value
            rl = RiskLevel.LOW.value
            disp = "MARKED_GENUINE"

        tx.updated_at = ts
        db.add(
            DecisionAction(
                transaction_id=tx.transaction_id,
                bank_id=tx.origin_bank_id,
                decision=action_dec,
                risk_level=rl,
                resulting_status=tx.status,
                actor="ANALYST",
                note=notes,
                created_at=ts,
            )
        )
        db.add(
            ReviewerFeedback(
                transaction_id=tx.transaction_id,
                bank_id=tx.origin_bank_id,
                reviewer_id=reviewer_id,
                disposition=disp,
                notes=notes,
                created_at=ts,
            )
        )
        db.commit()
        return {
            "transaction_id": tx.transaction_id,
            "transaction_status": tx.status,
            "account_status": acct_status.value,
        }
