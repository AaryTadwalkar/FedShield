"""
system.py — System health and DB session dependency FastAPI router.

What this file does:
    Exposes `GET /health` with full active profile, dataset/split/threshold provenance,
    graph privacy scope, DB readiness (`SELECT 1`), and model readiness, alongside the
    request-scoped SQLAlchemy session dependency `get_db`.

Overall design:
    - Keeps `/health` unauthenticated so local launchers/monitors can inspect active
      profile provenance and readiness before submitting bank traffic.
    - Guarantees zero cross-profile ambiguity by returning active model/dataset/split tags
      explicitly in `HealthOut`.

Elements:
    router, get_db, health_check

Final output:
    FastAPI router mounted at application root for system health probes.
"""

from pathlib import Path
from typing import Any, Iterator, Optional

from fastapi import APIRouter, Depends, HTTPException, Request, status
from pydantic import BaseModel, ConfigDict
from sqlalchemy import text
from sqlalchemy.orm import Session

from backend.app.auth import AuthContext, require_any_auth, require_operator_auth
from shared.schemas import HealthOut

router = APIRouter(tags=["system"])


class ActivateBundleIn(BaseModel):
    """
    Operator request payload to validate and activate a candidate CPU model bundle.

    Use: Supports `[Stretch]` runtime staged activation via `POST /models/activate`.
    What this class contains: Candidate `bundle_dir` path and optional SHA-256 index digest.
    Technologies used and why: Pydantic v2 `BaseModel` with `extra="forbid"`.
    Key design and overall design: Enforces explicit verification inputs on operator activation.
    """

    model_config = ConfigDict(extra="forbid")

    bundle_dir: str
    expected_sha256_index: Optional[str] = None


def get_db(request: Request) -> Iterator[Session]:
    """
    Yield a request-scoped SQLAlchemy `Session` backed by the app's SQLite session factory.

    Use: FastAPI `Depends(get_db)` provider ensuring sessions always close cleanly.
    How it works: Opens `request.app.state.session_factory()`, yields it, and closes in `finally`.
    Concepts: Per-request DB session lifecycle.
    Places used: `system.py`, Stage 3–5 routers.
    Output: Before: FastAPI `Request`. After: managed SQLAlchemy `Session` iterator.
    """
    session = request.app.state.session_factory()
    try:
        yield session
    finally:
        session.close()


@router.get("/health", response_model=HealthOut)
def health_check(
    request: Request,
    db: Session = Depends(get_db),
) -> HealthOut:
    """
    Report active profile provenance, privacy scope, SQLite DB readiness, and model readiness.

    Use: Lets callers, tests, and Streamlit verify active profile and backend availability.
    How it works: Runs `SELECT 1` on SQLite, reads `request.app.state.settings` and optional
                  `model_registry`, and returns structured `HealthOut`.
    Concepts: Profile-aware health introspection.
    Places used: Startup scripts, unit/integration tests, Streamlit dashboard banner.
    Output: Before: HTTP `GET /health`. After: `HealthOut` JSON response.
    """
    db_ready = False
    try:
        db.execute(text("SELECT 1"))
        db_ready = True
    except Exception:
        db_ready = False

    settings = request.app.state.settings
    registry = getattr(request.app.state, "model_registry", None)
    model_ready = bool(registry is not None and registry.is_ready)

    return HealthOut(
        status="ok" if db_ready else "degraded",
        profile_id=settings.profile.profile_id,
        model_version=settings.profile.model_version,
        dataset_version=settings.profile.dataset_version,
        calibration_split=settings.profile.calibration_split,
        evaluation_split=settings.profile.evaluation_split,
        threshold_set_id=settings.profile.threshold_set_id,
        decision_policy_version=settings.policy.decision_policy_version,
        graph_policy_version=settings.graph_policy_version,
        graph_mode=settings.graph_mode,
        privacy_scope=settings.privacy_scope,
        db_ready=db_ready,
        model_ready=model_ready,
    )


@router.get("/models/active")
def get_active_model(
    request: Request,
    _auth: AuthContext = Depends(require_any_auth),
) -> dict[str, Any]:
    """
    Return provenance and bank-bound threshold configuration of the active model bundle.

    Use: Allows authenticated banks and operators to verify active model and threshold versions.
    How it works: Reads `request.app.state.model_registry.active_metadata()`, returning `503` if unready.
    Concepts: Authenticated runtime provenance introspection.
    Places used: Stage 3 tests, dashboard status banner, operator checks.
    Output: Before: HTTP `GET /models/active`. After: active model metadata JSON.
    """
    registry = getattr(request.app.state, "model_registry", None)
    if registry is None or not registry.is_ready:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="No active model bundle loaded.",
        )
    return registry.active_metadata()


@router.post("/models/activate")
def activate_model_bundle(
    payload: ActivateBundleIn,
    request: Request,
    _auth: AuthContext = Depends(require_operator_auth),
) -> dict[str, Any]:
    """
    Verify and atomically swap a candidate CPU bundle into active serving (`[Stretch]`).

    Use: Allows operators to stage verified bundles without tearing down active state on failure.
    How it works: Calls `registry.activate_bundle(...)`; tampered or contract-mismatched bundles
                  return HTTP `422` while leaving the previous model active.
    Concepts: Fail-closed atomic bundle activation.
    Places used: `system.py` operator lifecycle route, Stage 3 integrity tests.
    Output: Before: `ActivateBundleIn`. After: updated active metadata JSON or HTTP 422/503.
    """
    registry = getattr(request.app.state, "model_registry", None)
    if registry is None:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail="Registry unavailable.")
    try:
        return registry.activate_bundle(
            Path(payload.bundle_dir),
            expected_sha256_index=payload.expected_sha256_index,
        )
    except (FileNotFoundError, ValueError, ImportError) as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f"Model bundle failed verification: {exc}",
        ) from exc


@router.post("/models/rollback")
def rollback_model_bundle(
    request: Request,
    _auth: AuthContext = Depends(require_operator_auth),
) -> dict[str, Any]:
    """
    Atomically revert active serving back to the prior verified model bundle (`[Stretch]`).

    Use: Restores previous known-good bundle immediately after an activation swap.
    How it works: Calls `registry.rollback()` under registry lock, returning `409` if unavailable.
    Concepts: Instant rollback safety.
    Places used: `system.py` operator route, Stage 3 integrity tests.
    Output: Before: HTTP POST `/models/rollback`. After: restored active metadata JSON.
    """
    registry = getattr(request.app.state, "model_registry", None)
    if registry is None:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail="Registry unavailable.")
    try:
        return registry.rollback()
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc
