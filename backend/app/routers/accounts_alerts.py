"""
accounts_alerts.py — Bank-isolated account standing and cross-bank alert FastAPI router.

What this file does:
    Exposes `GET /accounts/{account_id}`, bank-redacted `GET /alerts`, and
    `POST /alerts/{alert_id}/resolve` strictly isolated per authenticated calling bank.

Overall design:
    - Enforces `require_bank_auth` + `assert_bank_owns_resource` so balances, segments,
      hold reasons, and cross-bank alerts never expose another bank's customer data.
    - Delegates HMAC-verified alert listing, optional TTL expiry, and hold-reason
      recomputation (`FROZEN > HELD > ACTIVE`) to `AlertService`.

Elements:
    router, get_bank_account, list_bank_alerts, resolve_bank_alert

Final output:
    FastAPI router mounted at root handling `/accounts/*` and `/alerts/*`.
"""

from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Query, Request, status
from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.app.auth import AuthContext, assert_bank_owns_resource, require_bank_auth
from backend.app.routers.system import get_db
from shared.db_models import Account, AccountHoldReason
from shared.schemas import (
    AccountOut,
    AccountStatus,
    AlertOut,
    BankId,
    ResolveAlertIn,
    normalize_utc_naive_timestamp,
)

router = APIRouter(tags=["accounts-and-alerts"])


@router.get("/accounts/{account_id}", response_model=AccountOut)
def get_bank_account(
    account_id: str,
    request: Request,
    auth: AuthContext = Depends(require_bank_auth),
    db: Session = Depends(get_db),
) -> AccountOut:
    """
    Fetch balance, customer segment, standing, and unresolved holds for an owned account.

    Use: Allows authenticated banks and dashboard investigators to inspect owned account standing.
    How it works: Looks up `Account` (`404` if missing), enforces `assert_bank_owns_resource` (`403`
                  if cross-bank), runs lazy expiration if `MockBankService` is active, and lists
                  unresolved `AccountHoldReason` entries.
    Concepts: Strictly isolated per-bank account lookup + lazy restriction sync.
    Places used: Stage 4/5 tests, Dashboard Investigation & Alerts tabs.
    Output: Before: `account_id` + bank API key. After: `AccountOut` JSON or HTTP 403/404.
    """
    acct = db.get(Account, account_id)
    if acct is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Account not found.")
    assert_bank_owns_resource(auth, acct.bank_id, resource_label="account")

    mock_bank = getattr(request.app.state, "mock_bank_service", None)
    if mock_bank is not None:
        assert auth.bank_id is not None
        if mock_bank.expire_stale_transactions(db, bank_id=auth.bank_id.value) > 0:
            db.commit()
            db.refresh(acct)

    active_reasons = db.scalars(
        select(AccountHoldReason).where(
            AccountHoldReason.account_id == account_id,
            AccountHoldReason.is_active.is_(True),
        )
    ).all()
    reasons_out = [
        {
            "reason_type": r.reason_type,
            "target_status": r.target_status,
            "source_ref": r.source_ref,
            "created_at": r.created_at.strftime("%Y-%m-%d %H:%M:%S"),
        }
        for r in active_reasons
    ]
    return AccountOut(
        account_id=acct.account_id,
        bank_id=BankId(acct.bank_id),
        customer_segment=acct.customer_segment,
        balance=float(acct.balance),
        status=AccountStatus(acct.status),
        active_hold_reasons=reasons_out,
    )


@router.get("/alerts", response_model=list[AlertOut])
def list_bank_alerts(
    request: Request,
    auth: AuthContext = Depends(require_bank_auth),
    db: Session = Depends(get_db),
    status_filter: Optional[str] = Query(default=None, alias="status"),
    as_of_time: Optional[str] = Query(default=None),
) -> list[AlertOut]:
    """
    List cross-bank alerts addressed exclusively to the authenticated calling bank.

    Use: Surfaces bank-redacted alert tokens (`target_account_ids` owned by calling bank only).
    How it works: Optionally parses `as_of_time` to expire past-TTL alerts, then delegates to
                  `AlertService.list_alerts_for_bank()`.
    Concepts: Strictly scoped bank alert feed omitting unrelated cross-bank accounts.
    Places used: Stage 5/8 tests, Dashboard Alerts tab.
    Output: Before: optional status/time filters + bank API key. After: list of redacted `AlertOut`.
    """
    assert auth.bank_id is not None
    alert_service = getattr(request.app.state, "alert_service", None)
    if alert_service is None:
        return []
    parsed_ts = normalize_utc_naive_timestamp(as_of_time) if as_of_time else None
    return alert_service.list_alerts_for_bank(
        db=db,
        auth_bank=auth.bank_id,
        status_filter=status_filter,
        as_of_time=parsed_ts,
    )


@router.post("/alerts/{alert_id}/resolve")
def resolve_bank_alert(
    alert_id: str,
    payload: ResolveAlertIn,
    request: Request,
    auth: AuthContext = Depends(require_bank_auth),
    db: Session = Depends(get_db),
) -> dict[str, object]:
    """
    Resolve a precautionary cross-bank alert addressed to the authenticated target bank.

    Use: Releases `CROSS_BANK_ALERT` holds on false alarms or escalates to `FROZEN` on fraud.
    How it works: Delegates to `AlertService.resolve_alert()`, enforcing `target_bank == auth_bank`
                  (`403` otherwise) and preserving `FROZEN > HELD > ACTIVE` account precedence.
    Concepts: Precedence-safe bank-isolated alert resolution.
    Places used: Stage 5/8 tests, Dashboard Alerts tab.
    Output: Before: `ResolveAlertIn` + `alert_id`. After: resolution summary dict.
    """
    assert auth.bank_id is not None
    alert_service = getattr(request.app.state, "alert_service", None)
    if alert_service is None:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail="Alert service unavailable.")
    return alert_service.resolve_alert(
        db=db,
        auth_bank=auth.bank_id,
        alert_id=alert_id,
        resolved_by=payload.resolved_by,
        confirm_fraud=payload.confirm_fraud,
        note=payload.note,
    )
