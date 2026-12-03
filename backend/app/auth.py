"""
auth.py — Simulated bank API-key authentication and bank-isolation authorization guards.

What this file does:
    Resolves API caller identity strictly from server-side configured secret keys
    (`X-Bank-Api-Key` or `Authorization: Bearer <key>`) and enforces strict bank-level
    resource isolation (`401` unauthenticated, `403` bank-mismatch/spoofing).

Overall design:
    - Never trusts caller-supplied JSON `bank_id`; always derives `AuthContext.bank_id`
      server-side from authenticated credentials.
    - Separates `BANK` principals (`Axis`, `HDFC`, `ICICI`, `Kotak`, `SBI`) from `OPERATOR`
      principals (`/health`, `/models/*`) so an operator cannot spoof a bank transaction.

Elements:
    AuthContext
    resolve_auth_context, require_bank_auth, require_operator_auth, require_any_auth,
    assert_bank_owns_resource

Final output:
    FastAPI dependencies and helper guards protecting every API route.
"""

from dataclasses import dataclass
from typing import Literal, Optional, Union

from fastapi import Depends, Header, HTTPException, Request, status

from shared.schemas import BankId


@dataclass(frozen=True)
class AuthContext:
    """
    Authenticated principal resolved server-side from header credentials.

    Use: Carries verified role and owning bank across FastAPI route dependencies.
    What this class contains: `role` (`BANK` | `OPERATOR`), optional `bank_id`, label.
    Technologies used and why: Frozen `@dataclass` preventing in-request identity mutation.
    Key design and overall design: Server-verified alternative to untrusted JSON `bank_id`.
    """

    role: Literal["BANK", "OPERATOR"]
    bank_id: Optional[BankId]
    principal_name: str


def _extract_token(
    x_bank_api_key: Optional[str],
    authorization: Optional[str],
) -> Optional[str]:
    """
    Extract bearer or header API token cleanly from HTTP headers.

    Use: Supports both `X-Bank-Api-Key` and standard `Authorization: Bearer` clients.
    How it works: Prefers stripped `x_bank_api_key`, then parses case-insensitive `Bearer `.
    Concepts: Uniform HTTP token header extraction.
    Places used: `auth.resolve_auth_context()`.
    Output: Before: optional header strings. After: stripped token string or `None`.
    """
    if x_bank_api_key and x_bank_api_key.strip():
        return x_bank_api_key.strip()
    if authorization:
        parts = authorization.strip().split(None, 1)
        if len(parts) == 2 and parts[0].lower() == "bearer" and parts[1].strip():
            return parts[1].strip()
    return None


def resolve_auth_context(
    request: Request,
    x_bank_api_key: Optional[str] = Header(default=None, alias="X-Bank-Api-Key"),
    authorization: Optional[str] = Header(default=None, alias="Authorization"),
) -> AuthContext:
    """
    Validate request credentials against app settings and return an immutable `AuthContext`.

    Use: Core authentication FastAPI dependency enforcing `401 Unauthorized` on unknown keys.
    How it works: Extracts header token, matches against `settings.bank_api_keys` and
                  `settings.operator_api_key`, and raises HTTP 401 when missing or unmatched.
    Concepts: Server-side API-key principal lookup.
    Places used: `require_bank_auth`, `require_operator_auth`, `require_any_auth`.
    Output: Before: HTTP request headers. After: verified `AuthContext`.
    """
    token = _extract_token(x_bank_api_key, authorization)
    if not token:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing authentication credentials (X-Bank-Api-Key or Bearer token).",
        )
    settings = request.app.state.settings
    if token in settings.bank_api_keys:
        bank_id = settings.bank_api_keys[token]
        return AuthContext(role="BANK", bank_id=bank_id, principal_name=f"bank:{bank_id.value}")
    if token == settings.operator_api_key:
        return AuthContext(role="OPERATOR", bank_id=None, principal_name="operator:admin")
    raise HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Invalid API key.",
    )


def require_bank_auth(auth: AuthContext = Depends(resolve_auth_context)) -> AuthContext:
    """
    Restrict route access strictly to authenticated `BANK` principals (`403` for operator/other).

    Use: Ensures transaction scoring, account views, reviews, and alert routes bind to one bank.
    How it works: Checks `auth.role == "BANK"` and non-null `auth.bank_id`, else raises 403.
    Concepts: Role-based separation preventing operator spoofing on bank routes.
    Places used: `transactions.py`, `review.py`, `accounts_alerts.py`.
    Output: Before: resolved `AuthContext`. After: verified bank `AuthContext`.
    """
    if auth.role != "BANK" or auth.bank_id is None:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Bank-scoped API credentials are required for this endpoint.",
        )
    return auth


def require_operator_auth(auth: AuthContext = Depends(resolve_auth_context)) -> AuthContext:
    """
    Restrict route access strictly to authenticated `OPERATOR` principals.

    Use: Protects administrative model lifecycle routes (`/models/activate`, `/models/rollback`).
    How it works: Raises `403 Forbidden` whenever `auth.role != "OPERATOR"`.
    Concepts: Principle of least privilege between bank clients and node operators.
    Places used: `system.py` admin routes.
    Output: Before: resolved `AuthContext`. After: verified operator `AuthContext`.
    """
    if auth.role != "OPERATOR":
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Operator credentials are required for administrative actions.",
        )
    return auth


def require_any_auth(auth: AuthContext = Depends(resolve_auth_context)) -> AuthContext:
    """
    Allow any authenticated principal (`BANK` or `OPERATOR`) on read-only metadata routes.

    Use: Secures `/models/active` while permitting authenticated inspection by either role.
    How it works: Returns resolved `AuthContext` after 401 token check.
    Concepts: Authenticated metadata discovery.
    Places used: `system.py` `/models/active`.
    Output: Before: resolved `AuthContext`. After: `AuthContext`.
    """
    return auth


def assert_bank_owns_resource(
    auth: AuthContext,
    owner_bank: Union[BankId, str],
    resource_label: str = "resource",
) -> None:
    """
    Verify authenticated bank owns the targeted account, transaction, or alert (`403` otherwise).

    Use: Enforces zero cross-bank reads or payload `bank_id` spoofing across every service/router.
    How it works: Compares `auth.bank_id.value` against normalized `owner_bank` string and raises
                  `403 Forbidden` on mismatch.
    Concepts: Multi-tenant silo authorization guard.
    Places used: `transactions.py`, `review.py`, `accounts_alerts.py`, unit/integration tests.
    Output: Before: `AuthContext` + owner bank string. After: `None` or HTTP 403 exception.
    """
    expected = owner_bank.value if isinstance(owner_bank, BankId) else str(owner_bank)
    if auth.bank_id is None or auth.bank_id.value != expected:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=f"Bank '{auth.principal_name}' is not authorized to access {resource_label} owned by '{expected}'.",
        )
