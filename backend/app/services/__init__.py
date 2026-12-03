"""
services — Core domain service modules for FedShield backend inference, policy, and alerts.

What this file does:
    Marks `backend/app/services/` as an importable Python package grouping CPU model
    registry, decision policy, causal feature history, mock-bank state, graph engine,
    and cross-bank alert orchestration.

Overall design:
    Separates pure domain services from FastAPI transport routers so offline scripts
    and unit tests can exercise deterministic logic cleanly.

Elements:
    Submodules: model_registry, decision_policy, feature_history, mock_bank,
                graph_engine, alerts

Final output:
    Importable `backend.app.services` package.
"""
