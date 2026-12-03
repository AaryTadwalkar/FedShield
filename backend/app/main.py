"""
main.py — FastAPI application factory bootstrapping DB, auth config, and routers.

What this file does:
    Provides `create_app(settings=None)` to build a self-contained FedShield FastAPI
    instance configured for one isolated profile (`federated_demo_dev101` or
    `person1_research_v1`), initializing SQLite schema declaratively and exposing `app`
    for uvicorn startup.

Overall design:
    - Uses factory pattern (`create_app`) so unit/integration tests can isolate temp SQLite
      databases and toggle `federated_demo_dev101` vs. `person1_research_v1` cleanly.
    - Stores `settings`, `engine`, `session_factory`, and `model_registry` (wired in Stage 3)
      on `app.state`.

Elements:
    create_app(settings=None) -> FastAPI
    app (module-level default ASGI entrypoint)

Final output:
    Runnable FastAPI ASGI application (`uvicorn backend.app.main:app`).
"""

from contextlib import asynccontextmanager
from typing import AsyncIterator, Optional

from fastapi import FastAPI

from backend.app.config import AppSettings, get_settings
from backend.app.routers.accounts_alerts import router as accounts_alerts_router
from backend.app.routers.review import router as review_router
from backend.app.routers.system import router as system_router
from backend.app.routers.transactions import router as transactions_router
from backend.app.services.alerts import AlertService
from backend.app.services.decision_policy import DecisionPolicyService
from backend.app.services.feature_history import FeatureHistoryService
from backend.app.services.graph_engine import GraphEngineService
from backend.app.services.mock_bank import MockBankService
from backend.app.services.model_registry import ModelRegistry
from db.database import create_session_factory, create_sqlite_engine, init_db


def create_app(
    settings: Optional[AppSettings] = None,
    *,
    auto_load_model: bool = True,
) -> FastAPI:
    """
    Construct and configure a profile-isolated FedShield FastAPI application instance.

    Use: Entry factory for local uvicorn servers and FastAPI `TestClient` suites.
    How it works: Resolves `AppSettings`, initializes SQLite engine + schema, instantiates
                  all domain services (`ModelRegistry`, `DecisionPolicyService`,
                  `FeatureHistoryService`, `MockBankService`, `GraphEngineService`, `AlertService`),
                  binds lifespan disposal, and mounts routers.
    Concepts: Dependency-injected ASGI factory avoiding global mutable test leakage.
    Places used: `uvicorn backend.app.main:app`, evaluation scripts, unit/E2E tests.
    Output: Before: optional `AppSettings`. After: initialized `FastAPI` instance.
    """
    cfg = settings or get_settings()
    engine = create_sqlite_engine(cfg.sqlite_url)
    init_db(engine)
    session_factory = create_session_factory(engine)
    model_registry = ModelRegistry(cfg.profile, auto_load=auto_load_model)
    decision_policy = DecisionPolicyService(cfg.policy)
    feature_history_service = FeatureHistoryService()
    mock_bank_service = MockBankService()
    graph_engine = GraphEngineService()
    alert_service = AlertService(cfg, mock_bank_service)

    @asynccontextmanager
    async def _lifespan(_fastapi_app: FastAPI) -> AsyncIterator[None]:
        """
        Manage startup readiness checks and clean SQLite engine disposal on shutdown.

        Use: Ensures SQLite connection pools close deterministically when FastAPI exits.
        How it works: Yields during active app runtime and calls `engine.dispose()` in `finally`.
        Concepts: ASGI lifespan resource cleanup.
        Places used: Registered on `FastAPI(lifespan=...)` inside `create_app()`.
        Output: Before: running FastAPI app. After: disposed SQLAlchemy engine.
        """
        try:
            yield
        finally:
            engine.dispose()

    fastapi_app = FastAPI(
        title="FedShield Fraud Intelligence & Privacy-Preserving Decision API",
        version="1.0.0",
        lifespan=_lifespan,
    )
    fastapi_app.state.settings = cfg
    fastapi_app.state.engine = engine
    fastapi_app.state.session_factory = session_factory
    fastapi_app.state.model_registry = model_registry
    fastapi_app.state.decision_policy = decision_policy
    fastapi_app.state.feature_history_service = feature_history_service
    fastapi_app.state.mock_bank_service = mock_bank_service
    fastapi_app.state.graph_engine = graph_engine
    fastapi_app.state.alert_service = alert_service

    fastapi_app.include_router(system_router)
    fastapi_app.include_router(transactions_router)
    fastapi_app.include_router(review_router)
    fastapi_app.include_router(accounts_alerts_router)
    return fastapi_app


app = create_app()
