"""
review.py — Bank-isolated analyst review disposition FastAPI router.

What this file does:
    Exposes `POST /review/{transaction_id}/confirm-fraud` and
    `POST /review/{transaction_id}/mark-genuine` for authenticated analysts acting within
    their owning bank silo.

Overall design:
    - Enforces `require_bank_auth` so a caller at Bank B can never confirm fraud or release
      holds belonging to Bank A (`403 Forbidden`).
    - Delegates atomic state transitions and `FROZEN > HELD > ACTIVE` hold-reason recomputation
      to `MockBankService`.

Elements:
    router, confirm_fraud_route, mark_genuine_route

Final output:
    FastAPI router handling bank-scoped human review actions.
"""

from fastapi import APIRouter, Depends, Request
from sqlalchemy.orm import Session

from backend.app.auth import AuthContext, require_bank_auth
from backend.app.routers.system import get_db
from shared.schemas import ReviewActionIn

router = APIRouter(prefix="/review", tags=["review"])


@router.post("/{transaction_id}/confirm-fraud")
def confirm_fraud_route(
    transaction_id: str,
    payload: ReviewActionIn,
    request: Request,
    auth: AuthContext = Depends(require_bank_auth),
    db: Session = Depends(get_db),
) -> dict[str, str]:
    """
    Confirm a held transaction as fraud, rejecting the TX and freezing the sender account.

    Use: Human-in-the-loop analyst fraud disposition endpoint.
    How it works: Authenticates bank identity and delegates to `MockBankService.review_transaction(..., confirm_fraud=True)`.
    Concepts: Precedence-preserving fraud freeze (`CONFIRMED_FRAUD_FREEZE`).
    Places used: Dashboard Investigation tab, replay runner, Stage 4/8 tests.
    Output: Before: `HELD` transaction. After: `{transaction_id, transaction_status, account_status}`.
    """
    assert auth.bank_id is not None
    return request.app.state.mock_bank_service.review_transaction(
        db=db,
        auth_bank=auth.bank_id,
        transaction_id=transaction_id,
        confirm_fraud=True,
        reviewer_id=payload.reviewer_id,
        notes=payload.notes,
    )


@router.post("/{transaction_id}/mark-genuine")
def mark_genuine_route(
    transaction_id: str,
    payload: ReviewActionIn,
    request: Request,
    auth: AuthContext = Depends(require_bank_auth),
    db: Session = Depends(get_db),
) -> dict[str, str]:
    """
    Release a transaction hold as genuine, settling if funds allow and preserving concurrent holds.

    Use: Human-in-the-loop analyst clearance endpoint.
    How it works: Authenticates bank identity and delegates to `MockBankService.review_transaction(..., confirm_fraud=False)`.
    Concepts: Safe hold resolution retaining independent `AccountHoldReason` rows.
    Places used: Dashboard Investigation tab, Stage 4/8 tests.
    Output: Before: `HELD` transaction. After: `{transaction_id, transaction_status, account_status}`.
    """
    assert auth.bank_id is not None
    return request.app.state.mock_bank_service.review_transaction(
        db=db,
        auth_bank=auth.bank_id,
        transaction_id=transaction_id,
        confirm_fraud=False,
        reviewer_id=payload.reviewer_id,
        notes=payload.notes,
    )
