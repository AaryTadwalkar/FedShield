"""
queries.py — Pure DB, API, and artifact adapters backing the FedShield Streamlit UI.

What this file does:
    Provides unit-testable query helpers reading live FastAPI routes (`requests` HTTP or
    optional `ASGITestClient` in-process mode), profile-isolated SQLite read models, and
    Stage 1–6 artifact JSONs (`evaluation/results/`). Strictly preserves bank-silo
    boundaries and non-conflated Person 1 / Person 2 / Person 3 experiment tables.

Overall design:
    - Resolves active `ProfileSpec` from selected `profile_id` (`federated_demo_dev101` or
      `person1_research_v1`) cleanly so persistent provenance headers stay accurate even if
      the FastAPI server is offline.
    - Routes authenticated operations (`POST /transactions/score`, `/authorize`, `/review/*`,
      `/alerts`, `/alerts/*/resolve`, `/models/*`) strictly through HTTP/ASGI APIs with
      per-bank or operator keys—never bypassing API auth in SQL.
    - Separates Person 1 (`dataset_v2`), Person 2 (`DEV101/DEV102/EVAL999` + `bfv-signed-limb-v1`),
      and Person 3 live evaluation metrics explicitly across query helpers.

Elements:
    ApiTransport, get_profile_provenance, load_live_eval_artifact, load_replay_artifact
    fetch_overview_counts, fetch_recent_transactions, fetch_held_transactions
    fetch_bank_alerts, fetch_account_summary, build_alert_graph_figure_data
    fetch_research_runs, post_api_json, get_api_json

Final output:
    Clean typed dicts and lists rendered across the 5 modular views in `dashboard/views/`.
"""

import csv
import json
from pathlib import Path
from typing import Any, Optional

import networkx as nx
import pandas as pd
import requests
from sqlalchemy import desc, func, select

from backend.app.config import (
    DEFAULT_BANK_API_KEYS,
    DEFAULT_OPERATOR_API_KEY,
    PROJECT_ROOT,
    get_settings,
)
from db.database import create_session_factory, create_sqlite_engine, init_db
from shared.asgi_client import ASGITestClient
from shared.db_models import (
    Account,
    AccountHoldReason,
    CrossBankAlert,
    DecisionAction,
    ExperimentMetric,
    ExperimentRun,
    FraudPrediction,
    Transaction,
)
from shared.schemas import PrivacyScope, ProfileId, TransactionStatus

KEY_FOR_BANK: dict[str, str] = {bank.value: key for key, bank in DEFAULT_BANK_API_KEYS.items()}
ALL_BANKS_LABEL = "All Banks (Demo Mode)"
VALID_BANKS: tuple[str, ...] = ("Axis", "HDFC", "ICICI", "Kotak", "SBI")


def _api_key_for_bank(bank_name: str) -> str:
    """
    Resolve simulated per-bank API key for UI-initiated bank-scoped HTTP calls.

    Use: Maps selected bank dropdown value cleanly onto configured API credential.
    How it works: Looks up `KEY_FOR_BANK[bank_name]` or raises ValueError if invalid.
    Concepts: Authenticated identity lookup avoiding body-field spoofing.
    Places used: `queries.py`, Streamlit Simulator/Investigation/Alerts views.
    Output: Before: bank name string. After: per-bank secret key header value.
    """
    if bank_name not in KEY_FOR_BANK:
        raise ValueError(f"Unknown bank '{bank_name}'; expected one of {VALID_BANKS}.")
    return KEY_FOR_BANK[bank_name]


def _resolve_db_url(profile_id: str | ProfileId, db_path_override: Optional[str] = None) -> str:
    """
    Resolve SQLite URL for a selected profile or explicit override DB path.

    Use: Prevents querying the wrong profile's database file.
    How it works: Calls `get_settings(profile_override=profile_id, db_path_override=db_path_override)`.
    Concepts: Profile-scoped database binding.
    Places used: All SQLite read helpers in `dashboard/queries.py`.
    Output: Before: profile ID + optional DB override. After: `sqlite:///...` URL string.
    """
    return get_settings(profile_override=profile_id, db_path_override=db_path_override).sqlite_url


def get_api_json(
    path: str,
    *,
    base_url: Optional[str] = None,
    asgi_app: Any = None,
    headers: Optional[dict[str, str]] = None,
    params: Optional[dict[str, Any]] = None,
    timeout: float = 5.0,
) -> tuple[bool, int, Any]:
    """
    Execute a GET request against either live HTTP `base_url` or an in-process `asgi_app`.

    Use: Shared API read adapter supporting both deployed uvicorn servers and test clients.
    How it works: Prefers `asgi_app` when passed explicitly in tests, else uses `requests.get`,
                  catching transport failures gracefully so offline banners render cleanly.
    Concepts: Unified transport abstraction for UI and tests.
    Places used: `get_profile_provenance()`, `fetch_account_summary()`, Streamlit tabs.
    Output: Before: URL path + transport args. After: `(ok_bool, status_code, body_or_error)`.
    """
    hdr = headers or {}
    if asgi_app is not None:
        with ASGITestClient(asgi_app) as client:
            resp = client.get(path, headers=hdr, params=params)
        try:
            body = resp.json()
        except Exception:
            body = {"detail": resp.text}
        return resp.status_code < 400, int(resp.status_code), body

    target = f"{(base_url or 'http://127.0.0.1:8000').rstrip('/')}{path}"
    try:
        resp = requests.get(target, headers=hdr, params=params, timeout=timeout)
        try:
            body = resp.json()
        except Exception:
            body = {"detail": resp.text}
        return resp.status_code < 400, int(resp.status_code), body
    except requests.RequestException as exc:
        return False, 0, {"detail": f"API unreachable: {exc}"}


def post_api_json(
    path: str,
    json_body: Optional[dict[str, Any]] = None,
    *,
    bank_id: Optional[str] = None,
    use_operator_key: bool = False,
    base_url: Optional[str] = None,
    asgi_app: Any = None,
    timeout: float = 15.0,
) -> tuple[bool, int, Any]:
    """
    Execute an authenticated POST request via HTTP `base_url` or in-process `asgi_app`.

    Use: Drives live scoring, step-up authorization, review triage, alert resolve, and model swap.
    How it works: Attaches `X-Operator-Api-Key` or `X-Bank-Api-Key`, forwards payload to FastAPI,
                  and returns structured success boolean, HTTP status, and decoded JSON payload.
    Concepts: Strictly authenticated API mutation path from dashboard UI.
    Places used: Simulator, Investigation, Alerts, Research Lab model swap views.
    Output: Before: route + payload + role. After: `(ok_bool, status_code, body_or_error)`.
    """
    headers: dict[str, str] = {}
    if use_operator_key:
        headers["Authorization"] = f"Bearer {DEFAULT_OPERATOR_API_KEY}"
    elif bank_id is not None:
        headers["X-Bank-Api-Key"] = _api_key_for_bank(bank_id)

    if asgi_app is not None:
        with ASGITestClient(asgi_app) as client:
            resp = client.post(path, headers=headers, json=json_body)
        try:
            body = resp.json()
        except Exception:
            body = {"detail": resp.text}
        return resp.status_code < 400, int(resp.status_code), body

    target = f"{(base_url or 'http://127.0.0.1:8000').rstrip('/')}{path}"
    try:
        resp = requests.post(target, headers=headers, json=json_body, timeout=timeout)
        try:
            body = resp.json()
        except Exception:
            body = {"detail": resp.text}
        return resp.status_code < 400, int(resp.status_code), body
    except requests.RequestException as exc:
        return False, 0, {"detail": f"API unreachable: {exc}"}


def get_profile_provenance(
    profile_id: str | ProfileId,
    *,
    base_url: Optional[str] = None,
    asgi_app: Any = None,
) -> dict[str, Any]:
    """
    Build authoritative active provenance metadata for the persistent top dashboard banner.

    Use: Guarantees zero unattributed charts by always surfacing model/dataset/split/scope IDs.
    How it works: Queries `GET /health` when reachable (`live_api=True`), falling back to frozen
                  `AppSettings` metadata for `profile_id` when server is offline (`live_api=False`).
    Concepts: Live-provenance introspection with explicit offline disclosure.
    Places used: `dashboard/app.py` persistent banner + Stage 7 dashboard unit tests.
    Output: Before: profile selection + optional API target. After: complete provenance dict.
    """
    cfg = get_settings(profile_override=profile_id)
    prof = cfg.profile
    fallback = {
        "api_online": False,
        "status": "offline_read_only",
        "profile_id": prof.profile_id.value,
        "model_version": prof.model_version,
        "dataset_version": prof.dataset_version,
        "calibration_split": prof.calibration_split,
        "evaluation_split": prof.evaluation_split,
        "threshold_set_id": prof.threshold_set_id,
        "decision_policy_version": cfg.policy.decision_policy_version,
        "graph_policy_version": cfg.graph_policy_version,
        "graph_mode": cfg.graph_mode.value,
        "privacy_scope": cfg.privacy_scope.value,
        "db_ready": Path(prof.resolve_path(prof.sqlite_db_path)).is_file(),
        "model_ready": False,
    }
    if base_url or asgi_app is not None:
        ok, _sc, body = get_api_json("/health", base_url=base_url, asgi_app=asgi_app, timeout=1.5)
        if ok and isinstance(body, dict) and "profile_id" in body:
            if str(body["profile_id"]) == prof.profile_id.value:
                merged = dict(body)
                merged["api_online"] = True
                merged["api_mismatch_profile"] = None
                return merged
            fallback["api_mismatch_profile"] = str(body["profile_id"])
    fallback["api_mismatch_profile"] = fallback.get("api_mismatch_profile")
    return fallback


def load_live_eval_artifact(profile_id: str | ProfileId) -> Optional[dict[str, Any]]:
    """
    Load persisted `person3_live_eval_<profile>.json` report if present under `evaluation/results/`.

    Use: Feeds Overview M1–M4 ablations, accounting breakdown, and per-bank/pattern KPIs.
    How it works: Maps `profile_id` -> filename and parses UTF-8 JSON if found cleanly.
    Concepts: Profile-isolated JSON report loading.
    Places used: `dashboard/views/overview.py`, Stage 7 unit tests.
    Output: Before: profile ID. After: parsed dict or None if not yet generated.
    """
    pid = profile_id.value if isinstance(profile_id, ProfileId) else str(profile_id)
    path = PROJECT_ROOT / "evaluation" / "results" / f"person3_live_eval_{pid}.json"
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def load_replay_artifact(profile_id: str | ProfileId) -> Optional[dict[str, Any]]:
    """
    Load persisted `person3_replay_<profile>.json` trace if present under `evaluation/results/`.

    Use: Populates Simulator & Replay walkthrough tables cleanly without recomputing every render.
    How it works: Maps `profile_id` -> `person3_replay_<profile>.json` and decodes JSON.
    Concepts: Profile-scoped scenario artifact retrieval.
    Places used: `dashboard/views/simulator.py`.
    Output: Before: profile ID. After: parsed dict or None.
    """
    pid = profile_id.value if isinstance(profile_id, ProfileId) else str(profile_id)
    path = PROJECT_ROOT / "evaluation" / "results" / f"person3_replay_{pid}.json"
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def list_sample_accounts_for_bank(profile_id: str | ProfileId, bank_name: str, limit: int = 25) -> list[str]:
    """
    Read up to `limit` valid account IDs for `bank_name` from the active profile's `accounts.csv`.

    Use: Pre-populates Simulator dropdowns with guaranteed schema-valid account identifiers.
    How it works: Scans `raw_dataset_dir/accounts.csv` cleanly and collects matching `bank_id` rows.
    Concepts: Zero-hardcoding profile-specific account selection.
    Places used: `dashboard/views/simulator.py`.
    Output: Before: profile ID + bank name. After: list of account ID strings.
    """
    prof = get_settings(profile_override=profile_id).profile
    accts_csv = prof.resolve_path(prof.raw_dataset_dir) / "accounts.csv"
    if not accts_csv.is_file():
        return []
    out: list[str] = []
    with open(accts_csv, "r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            if row["bank_id"] == bank_name:
                out.append(row["account_id"])
                if len(out) >= limit:
                    break
    return out


def fetch_overview_counts(
    profile_id: str | ProfileId,
    *,
    bank_scope: str = ALL_BANKS_LABEL,
    db_path_override: Optional[str] = None,
) -> dict[str, int]:
    """
    Summarize live SQLite ledger counts (`eval_scored`, `warmup`, `held`, `step_up`, `active_alerts`).

    Use: Displays real-time operational DB counts alongside offline `live_eval` statistics.
    How it works: Opens read session on profile DB, filters cleanly by `bank_scope` when a
                  single bank silo is active, and aggregates row counts safely.
    Concepts: Strict bank-silo scoping across UI KPI summaries.
    Places used: `dashboard/views/overview.py`, Stage 7 unit tests.
    Output: Before: profile ID + bank filter. After: integer count dict.
    """
    db_url = _resolve_db_url(profile_id, db_path_override)
    engine = create_sqlite_engine(db_url)
    try:
        init_db(engine)
        with create_session_factory(engine)() as session:
            tx_filter = [Transaction.entry_role == "ORIGINATED"]
            alert_filter = [CrossBankAlert.status == "ACTIVE"]
            if bank_scope != ALL_BANKS_LABEL:
                tx_filter.append(Transaction.ledger_bank_id == bank_scope)
                alert_filter.append(CrossBankAlert.target_bank == bank_scope)

            eval_scored = int(
                session.scalar(
                    select(func.count(Transaction.transaction_id)).where(
                        *tx_filter, Transaction.is_warmup.is_(False)
                    )
                )
                or 0
            )
            warmup_loaded = int(
                session.scalar(
                    select(func.count(Transaction.transaction_id)).where(
                        *tx_filter, Transaction.is_warmup.is_(True)
                    )
                )
                or 0
            )
            held_tx = int(
                session.scalar(
                    select(func.count(Transaction.transaction_id)).where(
                        *tx_filter,
                        Transaction.is_warmup.is_(False),
                        Transaction.status == TransactionStatus.HELD.value,
                    )
                )
                or 0
            )
            step_up_tx = int(
                session.scalar(
                    select(func.count(Transaction.transaction_id)).where(
                        *tx_filter,
                        Transaction.is_warmup.is_(False),
                        Transaction.status == TransactionStatus.STEP_UP_PENDING.value,
                    )
                )
                or 0
            )
            active_alerts = int(
                session.scalar(select(func.count(CrossBankAlert.id)).where(*alert_filter)) or 0
            )
            return {
                "eval_scored": eval_scored,
                "warmup_loaded": warmup_loaded,
                "held_transactions": held_tx,
                "step_up_pending": step_up_tx,
                "active_alerts": active_alerts,
            }
    finally:
        engine.dispose()


def fetch_recent_transactions(
    profile_id: str | ProfileId,
    *,
    bank_scope: str = ALL_BANKS_LABEL,
    status_filter: Optional[str] = None,
    limit: int = 100,
    db_path_override: Optional[str] = None,
) -> list[dict[str, Any]]:
    """
    Fetch recent scored non-warmup transactions joined with predictions and latest decision action.

    Use: Backs Overview live feed and Investigation Review Queue (`status=HELD`).
    How it works: Queries `Transaction` (scoped strictly to `bank_scope` when single bank is chosen),
                  loads aligned `FraudPrediction` and latest `DecisionAction`, and emits flat rows.
    Concepts: Bank-isolated read projection preserving model-vs-policy separation.
    Places used: `dashboard/views/overview.py`, `dashboard/views/investigation.py`, Stage 7 tests.
    Output: Before: filter params. After: chronological descending list of transaction dicts.
    """
    db_url = _resolve_db_url(profile_id, db_path_override)
    engine = create_sqlite_engine(db_url)
    try:
        init_db(engine)
        with create_session_factory(engine)() as session:
            stmt = (
                select(Transaction)
                .where(
                    Transaction.entry_role == "ORIGINATED",
                    Transaction.is_warmup.is_(False),
                )
                .order_by(desc(Transaction.timestamp), desc(Transaction.transaction_id))
            )
            if bank_scope != ALL_BANKS_LABEL:
                stmt = stmt.where(
                    Transaction.ledger_bank_id == bank_scope,
                    Transaction.origin_bank_id == bank_scope,
                )
            if status_filter:
                stmt = stmt.where(Transaction.status == status_filter)
            rows = session.scalars(stmt.limit(limit)).all()

            out: list[dict[str, Any]] = []
            for tx in rows:
                pred = session.scalars(
                    select(FraudPrediction).where(FraudPrediction.transaction_id == tx.transaction_id)
                ).first()
                act = session.scalars(
                    select(DecisionAction)
                    .where(DecisionAction.transaction_id == tx.transaction_id)
                    .order_by(desc(DecisionAction.id))
                ).first()
                indicators = json.loads(pred.observed_indicators_json) if pred else []
                out.append(
                    {
                        "transaction_id": tx.transaction_id,
                        "timestamp": tx.timestamp.strftime("%Y-%m-%d %H:%M:%S"),
                        "origin_bank_id": tx.origin_bank_id,
                        "sender_account_id": tx.sender_account_id,
                        "receiver_account_id": tx.receiver_account_id,
                        "amount": float(tx.amount),
                        "transaction_type": tx.transaction_type,
                        "merchant_category": tx.merchant_category,
                        "status": tx.status,
                        "fraud_risk_score": float(pred.fraud_risk_score) if pred else None,
                        "applied_threshold": float(pred.applied_threshold) if pred else None,
                        "model_alert": bool(pred.model_alert) if pred else False,
                        "graph_signal": float(pred.graph_signal) if pred else 0.0,
                        "risk_score": float(pred.risk_score) if pred else None,
                        "decision": act.decision if act else None,
                        "risk_level": act.risk_level if act else None,
                        "privacy_scope": pred.privacy_scope if pred else "BANK_LOCAL",
                        "observed_indicators": indicators,
                    }
                )
            return out
    finally:
        engine.dispose()


def fetch_account_holds(
    profile_id: str | ProfileId,
    account_id: str,
    *,
    bank_scope: str,
    db_path_override: Optional[str] = None,
) -> Optional[dict[str, Any]]:
    """
    Inspect account balance, standing, and unresolved holds while enforcing bank ownership.

    Use: Supports Investigation analyst drilldown into an owned sender account.
    How it works: Queries `Account` + active `AccountHoldReason` rows; refuses foreign accounts
                  whenever `bank_scope != ALL_BANKS_LABEL` and `acct.bank_id != bank_scope`.
    Concepts: Zero cross-bank PII/balance disclosure inside single-bank views.
    Places used: `dashboard/views/investigation.py`, Stage 7 tests.
    Output: Before: account ID + caller bank scope. After: dict or None if hidden/absent.
    """
    db_url = _resolve_db_url(profile_id, db_path_override)
    engine = create_sqlite_engine(db_url)
    try:
        init_db(engine)
        with create_session_factory(engine)() as session:
            acct = session.get(Account, account_id)
            if acct is None:
                return None
            if bank_scope != ALL_BANKS_LABEL and acct.bank_id != bank_scope:
                return None
            holds = session.scalars(
                select(AccountHoldReason).where(
                    AccountHoldReason.account_id == account_id,
                    AccountHoldReason.is_active.is_(True),
                )
            ).all()
            return {
                "account_id": acct.account_id,
                "bank_id": acct.bank_id,
                "customer_segment": acct.customer_segment,
                "balance": float(acct.balance),
                "status": acct.status,
                "active_holds": [
                    {
                        "reason_type": h.reason_type,
                        "target_status": h.target_status,
                        "source_ref": h.source_ref,
                    }
                    for h in holds
                ],
            }
    finally:
        engine.dispose()


def fetch_bank_alerts(
    profile_id: str | ProfileId,
    *,
    bank_scope: str = ALL_BANKS_LABEL,
    status_filter: Optional[str] = None,
    limit: int = 200,
    db_path_override: Optional[str] = None,
) -> list[dict[str, Any]]:
    """
    Query persisted minimized `CrossBankAlert` tokens scoped cleanly by `bank_scope`.

    Use: Populates Cross-Bank Alerts table and NetworkX relay graph visualization.
    How it works: Reads `CrossBankAlert` filtering `target_bank == bank_scope` when in bank-silo
                  view (or all target banks in Demo mode), exposing only `target_account_ids` JSON.
    Concepts: Redacted inter-bank token query avoiding `trigger_transaction_id` disclosure.
    Places used: `dashboard/views/alerts_graph.py`, `build_alert_graph_data()`, Stage 7 tests.
    Output: Before: profile + bank filter. After: list of alert token metadata dicts.
    """
    db_url = _resolve_db_url(profile_id, db_path_override)
    engine = create_sqlite_engine(db_url)
    try:
        init_db(engine)
        with create_session_factory(engine)() as session:
            stmt = select(CrossBankAlert).order_by(desc(CrossBankAlert.issued_at), desc(CrossBankAlert.id))
            if bank_scope != ALL_BANKS_LABEL:
                stmt = stmt.where(CrossBankAlert.target_bank == bank_scope)
            if status_filter and status_filter != "ALL":
                stmt = stmt.where(CrossBankAlert.status == status_filter)
            rows = session.scalars(stmt.limit(limit)).all()
            return [
                {
                    "alert_id": a.alert_id,
                    "pattern_type": a.pattern_type,
                    "source_bank": a.source_bank,
                    "target_bank": a.target_bank,
                    "target_account_ids": json.loads(a.target_account_ids_json),
                    "hop_index": int(a.hop_index),
                    "alert_floor_inr": int(a.alert_floor_inr),
                    "severity": a.severity,
                    "status": a.status,
                    "issued_at": a.issued_at.strftime("%Y-%m-%d %H:%M:%S"),
                    "expires_at": a.expires_at.strftime("%Y-%m-%d %H:%M:%S"),
                    "correlation_token_id": a.correlation_token_id,
                    "privacy_scope": a.privacy_scope,
                }
                for a in rows
            ]
    finally:
        engine.dispose()


def build_alert_graph_data(alerts: list[dict[str, Any]]) -> dict[str, Any]:
    """
    Build NetworkX bank/alert-target graph representation strictly from redacted `CrossBankAlert` rows.

    Use: Visualizes cross-bank fan-out and multi-hop mule relays without querying raw external TXs.
    How it works: Constructs `nx.DiGraph` linking source banks to target banks/target account nodes,
                  attaching edge weights, hop indices, floor amounts, and `privacy_scope` tags.
    Concepts: Privacy-preserving topology projection (`Stretch` graph explorer data backend).
    Places used: `dashboard/views/alerts_graph.py`, Stage 7 unit tests.
    Output: Before: alert rows list. After: `{nodes, edges, has_centralized_sim}` dict.
    """
    g = nx.DiGraph()
    edges: list[dict[str, Any]] = []
    has_centralized_sim = False

    for al in alerts:
        src = f"BANK:{al['source_bank']}"
        dst_bank = f"BANK:{al['target_bank']}"
        if al.get("privacy_scope") == PrivacyScope.NON_PRIVATE_CENTRALIZED_SIMULATION.value:
            has_centralized_sim = True
        g.add_node(src, kind="bank", label=al["source_bank"])
        g.add_node(dst_bank, kind="bank", label=al["target_bank"])
        g.add_edge(src, dst_bank, alert_id=al["alert_id"], hop=al["hop_index"])
        edges.append(
            {
                "from": src,
                "to": dst_bank,
                "alert_id": al["alert_id"],
                "pattern_type": al["pattern_type"],
                "hop_index": al["hop_index"],
                "alert_floor_inr": al["alert_floor_inr"],
                "status": al["status"],
                "privacy_scope": al["privacy_scope"],
            }
        )
        for acct in al.get("target_account_ids", []):
            g.add_node(acct, kind="flagged_target_account", label=acct)
            g.add_edge(dst_bank, acct, alert_id=al["alert_id"], hop=al["hop_index"])
            edges.append(
                {
                    "from": dst_bank,
                    "to": acct,
                    "alert_id": al["alert_id"],
                    "pattern_type": al["pattern_type"],
                    "hop_index": al["hop_index"],
                    "alert_floor_inr": al["alert_floor_inr"],
                    "status": al["status"],
                    "privacy_scope": al["privacy_scope"],
                }
            )

    pos = nx.spring_layout(g, seed=42) if g.number_of_nodes() > 0 else {}
    nodes = [
        {
            "id": nid,
            "kind": g.nodes[nid].get("kind", "bank"),
            "label": g.nodes[nid].get("label", nid),
            "x": float(pos[nid][0]),
            "y": float(pos[nid][1]),
        }
        for nid in g.nodes()
    ]
    return {"nodes": nodes, "edges": edges, "has_centralized_sim": has_centralized_sim}


def fetch_research_runs(
    profile_id: str | ProfileId,
    *,
    db_path_override: Optional[str] = None,
) -> pd.DataFrame:
    """
    Query persisted Person 1, Person 2, and Person 3 benchmark runs with full provenance tags.

    Use: Supplies Tab 5 (`Research Lab`) non-conflated tables segmented by `source_person`/`split`.
    How it works: Joins `ExperimentRun` with key summary `ExperimentMetric` values (`OVERALL`,
                  `BANK`, `HE_OVERHEAD`) into a clean pandas DataFrame.
    Concepts: Multi-person evidence traceability without pooling incompatible splits.
    Places used: `dashboard/views/research_lab.py`, Stage 7 unit tests.
    Output: Before: profile DB binding. After: structured DataFrame of runs & key metrics.
    """
    db_url = _resolve_db_url(profile_id, db_path_override)
    engine = create_sqlite_engine(db_url)
    try:
        init_db(engine)
        with create_session_factory(engine)() as session:
            runs = session.scalars(select(ExperimentRun).order_by(ExperimentRun.source_person, ExperimentRun.run_id)).all()
            metrics = session.scalars(select(ExperimentMetric)).all()
            metric_map: dict[str, dict[str, float]] = {}
            for m in metrics:
                metric_map.setdefault(m.run_id, {})[f"{m.scope_type}:{m.scope_key}:{m.metric_name}"] = float(
                    m.metric_value
                )

            rows: list[dict[str, Any]] = []
            for r in runs:
                mm = metric_map.get(r.run_id, {})
                summary_obj = json.loads(r.summary_json)
                ap_val = next((v for k, v in mm.items() if k.endswith(":average_precision") or k.endswith(":recipient_ap")), None)
                rows.append(
                    {
                        "run_id": r.run_id,
                        "source_person": r.source_person,
                        "profile_id": r.profile_id,
                        "model_version": r.model_version,
                        "dataset_version": r.dataset_version,
                        "evaluation_split": r.evaluation_split,
                        "he_scheme": r.he_scheme,
                        "privacy_scope": r.privacy_scope,
                        "ablation_mode": r.ablation_mode,
                        "primary_ap": ap_val,
                        "metrics": mm,
                        "summary": summary_obj,
                    }
                )
            return pd.DataFrame(rows)
    finally:
        engine.dispose()
