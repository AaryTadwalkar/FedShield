"""
test_p3_graph_and_alerts.py — Stage 5 integration tests for graph engine & cross-bank alerts.

What this file does:
    Verifies zero cross-bank raw transaction queries under `bank_local_alert_relay` via
    SQLAlchemy cursor spies, cross-bank fan-out on leg 3 with bank-redacted `GET /alerts`,
    HMAC signature tamper rejection, 300s TTL expiration, `UNIQUE(alert_id, target_bank)`
    replay immunity, multi-hop `MULE_CHAIN_HOP` propagation using bucketed floor bounds
    without holding the victim, alert resolution precedence, non-private labeling of
    `centralized_graph_sim`, and AST/import hygiene.

Overall design:
    Drives `ASGITestClient` across multiple authenticated simulated banks (`Axis`, `HDFC`, `ICICI`)
    sharing one profile DB with bank-scoped query isolation.

Elements:
    TestBankLocalGraphAndPrivacySpy
    TestAlertSecurityReplayAndResolution
    TestMuleChainAndCentralizedSimulationLabeling
    TestStage5ASTAndImports

Final output:
    pytest verification report passing all Stage 5 acceptance criteria.
"""

import ast
from datetime import datetime, timedelta
import json
from pathlib import Path

import pytest
from sqlalchemy import event

from backend.app.config import get_settings
from backend.app.main import create_app
from shared.db_models import Account, CrossBankAlert
from shared.schemas import AccountStatus, CrossBankAlertMessage, GraphMode, PrivacyScope, ProfileId
from tests.asgi_client import ASGITestClient

_KEY_FOR_BANK = {
    "Axis": "fedshield-dev-axis-key",
    "HDFC": "fedshield-dev-hdfc-key",
    "ICICI": "fedshield-dev-icici-key",
    "Kotak": "fedshield-dev-kotak-key",
    "SBI": "fedshield-dev-sbi-key",
}


def _seed_multi_bank_accounts(app) -> None:
    """
    Populate a compact set of 5-bank `DEV101_*` test accounts with high balances.

    Use: Speeds up Stage 5 multi-bank graph and alert integration scenarios.
    How it works: Inserts Sender/Victim/Mule/Receiver accounts across Axis, HDFC, ICICI, Kotak, SBI.
    Concepts: Minimal deterministic multi-bank sandbox fixture.
    Places used: `test_p3_graph_and_alerts.py`.
    Output: Before: empty DB. After: seeded `accounts` committed in SQLite.
    """
    with app.state.session_factory() as session:
        session.add_all(
            [
                Account(account_id="DEV101_AXIS_000101", bank_id="Axis", customer_segment="affluent_corporate", balance=900_000.0, status="ACTIVE"),
                Account(account_id="DEV101_AXIS_000102", bank_id="Axis", customer_segment="retail_salaried", balance=200_000.0, status="ACTIVE"),
                Account(account_id="DEV101_HDFC_000201", bank_id="HDFC", customer_segment="micro_merchant", balance=200_000.0, status="ACTIVE"),
                Account(account_id="DEV101_ICICI_000301", bank_id="ICICI", customer_segment="casual_digital", balance=200_000.0, status="ACTIVE"),
                Account(account_id="DEV101_KOTAK_000401", bank_id="Kotak", customer_segment="retail_salaried", balance=200_000.0, status="ACTIVE"),
                Account(account_id="DEV101_SBI_000501", bank_id="SBI", customer_segment="affluent_corporate", balance=900_000.0, status="ACTIVE"),
            ]
        )
        session.commit()


class TestBankLocalGraphAndPrivacySpy:
    """
    Verify strict bank-local SQL isolation and 3rd-leg cross-bank fan-out alert emission.

    Use: Confirms raw transactions at foreign banks are never queried in `bank_local_alert_relay`.
    What this class contains: Multi-bank fan-out E2E test with SQL spy + redaction assertions.
    Technologies used and why: SQLAlchemy `"before_cursor_execute"` spy + `ASGITestClient`.
    Key design and overall design: Checks in-process pub/sub delivery and bank-specific redaction.
    """

    def test_cross_bank_fanout_trigger_redaction_and_sql_spy(self, tmp_path: Path) -> None:
        """
        Trigger fan-out on leg 3, verify zero cross-bank TX queries, pub/sub broadcast, and redaction.

        Use: Satisfies Stage 5 Must-Have cross-bank fan-out privacy and Contract N criteria.
        How it works: Submits 3 rapid outgoing transfers from `DEV101_AXIS_000101` (`HDFC`, `ICICI`, `Axis`),
                      captures every SQL query on `transactions`, verifies `CROSS_BANK_FAN_OUT` triggers
                      on leg 3, asserts `HDFC`/`ICICI` alert holds & pub/sub events, verifies `Axis`
                      external receiver is untouched, and checks cross-bank alert redaction.
        Concepts: Privacy-preserving local fan-out with minimized tokens (`alert_floor_inr`, `correlation_token_id`).
        Places used: Stage 5 Must-Have gate.
        Output: Before: 3 transactions at `Axis`. After: verified SQL spy, redacted alerts, and target holds.
        """
        settings = get_settings(
            profile_override=ProfileId.FEDERATED_DEMO_DEV101,
            graph_mode_override=GraphMode.BANK_LOCAL_ALERT_RELAY,
            db_path_override=str(tmp_path / "fanout.db"),
        )
        app = create_app(settings=settings, auto_load_model=True)
        _seed_multi_bank_accounts(app)
        sub_q = app.state.alert_service.subscribe_in_process()

        tx_queries: list[tuple[str, object]] = []

        def _spy_tx_sql(_conn, _cursor, statement: str, parameters, _ctx, _execmany) -> None:
            """Capture all SQL reads against `transactions`."""
            if "FROM transactions" in statement:
                tx_queries.append((statement, parameters))

        with ASGITestClient(app) as client:
            axis_hdr = {"X-Bank-Api-Key": _KEY_FOR_BANK["Axis"]}
            base_legs = [
                ("TX_FO_1", "2026-05-18 10:00:00", "DEV101_HDFC_000201", 30_000.0),
                ("TX_FO_2", "2026-05-18 10:01:00", "DEV101_ICICI_000301", 15_000.0),
                ("TX_FO_3", "2026-05-18 10:02:00", "DEV101_AXIS_000102", 5_000.0),
            ]
            event.listen(app.state.engine, "before_cursor_execute", _spy_tx_sql)
            try:
                resps = []
                for tid, ts, rcv, amt in base_legs:
                    r = client.post(
                        "/transactions/score",
                        headers=axis_hdr,
                        json={
                            "transaction_id": tid,
                            "timestamp": ts,
                            "bank_id": "Axis",
                            "sender_account_id": "DEV101_AXIS_000101",
                            "receiver_account_id": rcv,
                            "amount": amt,
                            "transaction_type": "UPI",
                            "merchant_category": "p2p_transfer",
                        },
                    )
                    assert r.status_code == 200, r.text
                    resps.append(r.json())
            finally:
                event.remove(app.state.engine, "before_cursor_execute", _spy_tx_sql)

            # Assert EVERY scan against transactions (beyond single-PK idempotency check) filters strictly by Axis silo!
            scan_queries = [
                (sql_txt, params)
                for sql_txt, params in tx_queries
                if "WHERE transactions.transaction_id = ?" not in sql_txt
            ]
            assert scan_queries
            for sql_txt, params in scan_queries:
                assert "ledger_bank_id" in sql_txt
                assert params[0] == "Axis"

            # Leg 1 & 2 -> no fan-out; Leg 3 -> CROSS_BANK_FAN_OUT + 2 separate external alerts (HDFC, ICICI)
            assert resps[0]["graph_signal"] == 0.0
            assert resps[1]["graph_signal"] == 0.0
            leg3 = resps[2]
            assert leg3["graph_signal"] >= 0.50
            assert any("CROSS_BANK_FAN_OUT" in ind for ind in leg3["observed_indicators"])
            assert len(leg3["cross_bank_alerts_emitted"]) == 2
            assert leg3["privacy_scope"] == "BANK_LOCAL"

            # Verify ephemeral in-process pub/sub delivered 2 minimized JSON messages without trigger_transaction_id
            broadcasted = [json.loads(sub_q.get_nowait()), json.loads(sub_q.get_nowait())]
            for raw_msg in broadcasted:
                assert "trigger_transaction_id" not in raw_msg
                assert "amount" not in raw_msg
                assert raw_msg["alert_floor_inr"] in {10_000, 25_000, 50_000, 100_000, 250_000, 500_000, 1_000_000}

            # Verify bank-scoped alert redaction & target-only HELD standing
            hdfc_alerts = client.get("/alerts", headers={"X-Bank-Api-Key": _KEY_FOR_BANK["HDFC"]}).json()
            icici_alerts = client.get("/alerts", headers={"X-Bank-Api-Key": _KEY_FOR_BANK["ICICI"]}).json()
            assert len(hdfc_alerts) == 1 and hdfc_alerts[0]["target_account_ids"] == ["DEV101_HDFC_000201"]
            assert hdfc_alerts[0]["alert_floor_inr"] == 25_000  # 30k quantized to 25k floor bin!
            assert len(icici_alerts) == 1 and icici_alerts[0]["target_account_ids"] == ["DEV101_ICICI_000301"]
            assert icici_alerts[0]["alert_floor_inr"] == 10_000  # 15k quantized to 10k floor bin!

            assert client.get("/accounts/DEV101_HDFC_000201", headers={"X-Bank-Api-Key": _KEY_FOR_BANK["HDFC"]}).json()["status"] == "HELD"
            assert client.get("/accounts/DEV101_ICICI_000301", headers={"X-Bank-Api-Key": _KEY_FOR_BANK["ICICI"]}).json()["status"] == "HELD"
            assert client.get("/accounts/DEV101_AXIS_000102", headers=axis_hdr).json()["status"] == "ACTIVE"


class TestAlertSecurityReplayAndResolution:
    """
    Verify MAC validation, 300s TTL expiration, `UNIQUE(alert_id, target_bank)` replay, and resolution.

    Use: Secures inter-bank alert tokens against forgery, stale reuse, and unauthorized resolves.
    What this class contains: Forged MAC test, expired token test, duplicate replay test, resolve 403/200.
    Technologies used and why: Direct `AlertService` unit calls + `ASGITestClient` resolution routes.
    Key design and overall design: Confirms `FROZEN` is never downgraded when alert holds expire/clear.
    """

    def test_mac_expiry_replay_and_resolution_precedence(self, tmp_path: Path) -> None:
        """
        Verify invalid MAC rejection, TTL expiry releasing holds, replay no-op, and 403 resolve guard.

        Use: Satisfies Issue 4 authentication, expiry, and replay-protection criteria.
        How it works: Emits one valid signed token via `GraphEngineService`, tests tampered MAC,
                      expired `as_of_time`, duplicate ingestion, false-positive resolve by owning bank,
                      wrong-bank `403`, and `FROZEN` preservation across expiry.
        Concepts: Authenticated idempotent alert lifecycle.
        Places used: Stage 5 security verification.
        Output: Before: signed token. After: verified security guards and recomputed account standing.
        """
        settings = get_settings(
            profile_override=ProfileId.FEDERATED_DEMO_DEV101,
            graph_mode_override=GraphMode.BANK_LOCAL_ALERT_RELAY,
            db_path_override=str(tmp_path / "alert_sec.db"),
        )
        app = create_app(settings=settings, auto_load_model=False)
        _seed_multi_bank_accounts(app)
        alert_svc = app.state.alert_service
        mock_bank = app.state.mock_bank_service

        t0 = datetime(2026, 5, 19, 9, 0, 0)
        from backend.app.services.graph_engine import compute_correlation_token_id, sign_cross_bank_alert_mac
        from shared.schemas import AlertPatternType, BankId, RiskLevel

        secret = settings.interbank_hmac_keys[BankId.AXIS]
        aid = "ALT-SEC-001"
        corr = compute_correlation_token_id(secret, BankId.AXIS, aid, "TX_TRIG_1")
        mac = sign_cross_bank_alert_mac(
            secret,
            {
                "alert_id": aid,
                "pattern_type": AlertPatternType.CROSS_BANK_FAN_OUT.value,
                "source_bank": "Axis",
                "target_bank": "HDFC",
                "target_account_ids": ["DEV101_HDFC_000201"],
                "hop_index": 1,
                "issued_at": t0.strftime("%Y-%m-%d %H:%M:%S"),
                "expires_at": (t0 + timedelta(seconds=300)).strftime("%Y-%m-%d %H:%M:%S"),
                "alert_floor_inr": 25_000,
                "correlation_token_id": corr,
            },
        )
        valid_tok = CrossBankAlertMessage(
            alert_id=aid,
            pattern_type=AlertPatternType.CROSS_BANK_FAN_OUT,
            source_bank=BankId.AXIS,
            target_bank=BankId.HDFC,
            target_account_ids=["DEV101_HDFC_000201"],
            hop_index=1,
            issued_at=t0,
            expires_at=t0 + timedelta(seconds=300),
            alert_floor_inr=25_000,
            severity=RiskLevel.HIGH,
            correlation_token_id=corr,
            token_mac=mac,
        )

        with app.state.session_factory() as session:
            # 1) Forged MAC fails closed
            bad_tok = valid_tok.model_copy(update={"token_mac": "f" * 64})
            with pytest.raises(ValueError, match="invalid_token_mac"):
                alert_svc.ingest_token(session, bad_tok, privacy_scope=PrivacyScope.BANK_LOCAL, as_of_time=t0)

            # 2) Expired arrival fails closed
            with pytest.raises(ValueError, match="expired_alert_token"):
                alert_svc.ingest_token(
                    session, valid_tok, privacy_scope=PrivacyScope.BANK_LOCAL, as_of_time=t0 + timedelta(seconds=301)
                )

            # 3) Valid ingestion + duplicate replay ignored idempotently
            first = alert_svc.ingest_token(session, valid_tok, privacy_scope=PrivacyScope.BANK_LOCAL, as_of_time=t0)
            second = alert_svc.ingest_token(session, valid_tok, privacy_scope=PrivacyScope.BANK_LOCAL, as_of_time=t0 + timedelta(seconds=30))
            session.commit()
            assert first["status"] == "persisted"
            assert second["status"] == "duplicate_replay_ignored"
            assert session.get(Account, "DEV101_HDFC_000201").status == "HELD"

            # 4) Expire overdue -> alert EXPIRED & account returns ACTIVE
            assert alert_svc.expire_overdue_alerts(session, target_bank=BankId.HDFC, as_of_time=t0 + timedelta(seconds=305)) == 1
            session.commit()
            assert session.get(Account, "DEV101_HDFC_000201").status == "ACTIVE"

            # 5) Re-ingest fresh alert ID, freeze same account independently, then resolve alert -> FROZEN preserved!
            aid2 = "ALT-SEC-002"
            corr2 = compute_correlation_token_id(secret, BankId.AXIS, aid2, "TX_TRIG_2")
            mac2 = sign_cross_bank_alert_mac(
                secret,
                {
                    "alert_id": aid2,
                    "pattern_type": AlertPatternType.CROSS_BANK_FAN_OUT.value,
                    "source_bank": "Axis",
                    "target_bank": "HDFC",
                    "target_account_ids": ["DEV101_HDFC_000201"],
                    "hop_index": 1,
                    "issued_at": t0.strftime("%Y-%m-%d %H:%M:%S"),
                    "expires_at": (t0 + timedelta(seconds=300)).strftime("%Y-%m-%d %H:%M:%S"),
                    "alert_floor_inr": 25_000,
                    "correlation_token_id": corr2,
                },
            )
            tok2 = valid_tok.model_copy(update={"alert_id": aid2, "correlation_token_id": corr2, "token_mac": mac2})
            alert_svc.ingest_token(session, tok2, privacy_scope=PrivacyScope.BANK_LOCAL, as_of_time=t0)
            mock_bank.add_hold_reason(
                session,
                session.get(Account, "DEV101_HDFC_000201"),
                reason_type="CONFIRMED_FRAUD_FREEZE",
                target_status=AccountStatus.FROZEN,
                source_ref="TX_FRAUD_X",
                now=t0,
            )
            session.commit()

        with ASGITestClient(app) as client:
            # Cross-bank resolve rejected with 403
            assert (
                client.post(
                    "/alerts/ALT-SEC-002/resolve",
                    headers={"X-Bank-Api-Key": _KEY_FOR_BANK["ICICI"]},
                    json={"resolved_by": "icici_ops", "confirm_fraud": False},
                ).status_code
                == 403
            )
            # Owning HDFC resolves false positive -> still FROZEN due to CONFIRMED_FRAUD_FREEZE!
            ok = client.post(
                "/alerts/ALT-SEC-002/resolve",
                headers={"X-Bank-Api-Key": _KEY_FOR_BANK["HDFC"]},
                json={"resolved_by": "hdfc_ops", "confirm_fraud": False},
            )
            assert ok.status_code == 200
            assert ok.json()["account_statuses"]["DEV101_HDFC_000201"] == "FROZEN"


class TestMuleChainAndCentralizedSimulationLabeling:
    """
    Verify decentralized multi-hop mule relay (`MULE_CHAIN_HOP`) and centralized simulation badging.

    Use: Proves bucketed `>= 0.80 * alert_floor_inr` relay works without cross-bank raw TX queries.
    What this class contains: Multi-hop relay test (`Axis -> HDFC -> ICICI`) + `M4` non-private label check.
    Technologies used and why: `ASGITestClient` driving multi-bank HTTP sequences.
    Key design and overall design: Protects Victim from cross-bank alert holds; labels centralized sim honestly.
    """

    def test_decentralized_mule_relay_and_centralized_sim_badge(self, tmp_path: Path) -> None:
        """
        Run a multi-hop relay (`Axis` fan-out -> `HDFC` mule drain -> `ICICI`) and verify `M4` scope tag.

        Use: Validates both Should-Have multi-hop relay and Stretch centralized simulation labeling.
        How it works: Emits fan-out alert onto `DEV101_HDFC_000201` (`alert_floor_inr=25000`), then
                      submits an `HDFC -> ICICI` transfer >= `0.80 * 25000` (`21,000`) within 300s,
                      asserting `MULE_CHAIN_HOP(hop=2)` holds `ICICI` while Victim `Axis` remains `ACTIVE`.
        Concepts: Decentralized bucket-threshold mule relay + explicit non-private simulation tag.
        Places used: Stage 5 Should-Have & Stretch verification.
        Output: Before: multi-bank transfer stream. After: verified hop=2 token and scope badges.
        """
        settings = get_settings(
            profile_override=ProfileId.FEDERATED_DEMO_DEV101,
            graph_mode_override=GraphMode.BANK_LOCAL_ALERT_RELAY,
            db_path_override=str(tmp_path / "mule_relay.db"),
        )
        app = create_app(settings=settings, auto_load_model=True)
        _seed_multi_bank_accounts(app)

        with ASGITestClient(app) as client:
            axis_hdr = {"X-Bank-Api-Key": _KEY_FOR_BANK["Axis"]}
            hdfc_hdr = {"X-Bank-Api-Key": _KEY_FOR_BANK["HDFC"]}
            icici_hdr = {"X-Bank-Api-Key": _KEY_FOR_BANK["ICICI"]}

            # Step 1: Axis fan-out puts 35k into HDFC mule (`alert_floor_inr = 25000`)
            for tid, ts, rcv, amt in [
                ("TX_M_1", "2026-05-20 11:00:00", "DEV101_HDFC_000201", 35_000.0),
                ("TX_M_2", "2026-05-20 11:00:30", "DEV101_KOTAK_000401", 10_000.0),
                ("TX_M_3", "2026-05-20 11:01:00", "DEV101_AXIS_000102", 5_000.0),
            ]:
                assert (
                    client.post(
                        "/transactions/score",
                        headers=axis_hdr,
                        json={
                            "transaction_id": tid,
                            "timestamp": ts,
                            "bank_id": "Axis",
                            "sender_account_id": "DEV101_AXIS_000101",
                            "receiver_account_id": rcv,
                            "amount": amt,
                            "transaction_type": "IMPS",
                            "merchant_category": "p2p_transfer",
                        },
                    ).status_code
                    == 200
                )

            # Step 2: Alerted HDFC mule transfers 21,000 (>= 0.80 * 25,000 = 20,000) within 300s to ICICI!
            hop_resp = client.post(
                "/transactions/score",
                headers=hdfc_hdr,
                json={
                    "transaction_id": "TX_M_HOP2",
                    "timestamp": "2026-05-20 11:03:00",
                    "bank_id": "HDFC",
                    "sender_account_id": "DEV101_HDFC_000201",
                    "receiver_account_id": "DEV101_ICICI_000301",
                    "amount": 21_000.0,
                    "transaction_type": "IMPS",
                    "merchant_category": "p2p_transfer",
                },
            )
            assert hop_resp.status_code == 200, hop_resp.text
            hop_body = hop_resp.json()
            assert hop_body["graph_signal"] >= 0.75
            assert any("MULE_CHAIN_HOP(hop=2" in ind for ind in hop_body["observed_indicators"])
            assert len(hop_body["cross_bank_alerts_emitted"]) == 1

            # Verify ICICI consolidator received hop=2 alert & hold while Axis victim stays clean ACTIVE!
            icici_alerts = client.get("/alerts", headers=icici_hdr).json()
            assert any(a["pattern_type"] == "MULE_CHAIN_HOP" and a["hop_index"] == 2 for a in icici_alerts)
            assert client.get("/accounts/DEV101_ICICI_000301", headers=icici_hdr).json()["status"] == "HELD"
            assert client.get("/accounts/DEV101_AXIS_000101", headers=axis_hdr).json()["status"] == "ACTIVE"

        # Verify Stretch `centralized_graph_sim` carries explicit NON_PRIVATE_CENTRALIZED_SIMULATION tag
        sim_settings = get_settings(
            profile_override=ProfileId.FEDERATED_DEMO_DEV101,
            graph_mode_override=GraphMode.CENTRALIZED_GRAPH_SIM,
            db_path_override=str(tmp_path / "sim_mode.db"),
        )
        sim_app = create_app(settings=sim_settings, auto_load_model=True)
        _seed_multi_bank_accounts(sim_app)
        with ASGITestClient(sim_app) as client:
            r_sim = client.post(
                "/transactions/score",
                headers={"X-Bank-Api-Key": _KEY_FOR_BANK["SBI"]},
                json={
                    "transaction_id": "TX_SIM_CHECK",
                    "timestamp": "2026-05-20 12:00:00",
                    "bank_id": "SBI",
                    "sender_account_id": "DEV101_SBI_000501",
                    "receiver_account_id": "DEV101_HDFC_000201",
                    "amount": 1500.0,
                    "transaction_type": "UPI",
                    "merchant_category": "p2p_transfer",
                },
            )
            assert r_sim.status_code == 200
            assert r_sim.json()["privacy_scope"] == PrivacyScope.NON_PRIVATE_CENTRALIZED_SIMULATION.value


class TestStage5ASTAndImports:
    """
    Verify docstring format, clean imports, and zero FL/HE runtime imports across Stage 5 modules.

    Use: Maintains repository static QA rules on Stage 5 graph and alert modules.
    What this class contains: AST walker over `graph_engine.py`, `alerts.py`, and `accounts_alerts.py`.
    Technologies used and why: Python `ast` module.
    Key design and overall design: Enforces 4-part module/class and 5-part function docstrings.
    """

    def test_stage5_ast_compliance(self) -> None:
        """
        Inspect Stage 5 service/router ASTs for docstrings, used imports, and zero `flwr`/`tenseal`.

        Use: Prevents subtle import regressions or missing docstrings.
        How it works: Parses Stage 5 files and verifies headers + name bindings.
        Concepts: Static AST contract verification.
        Places used: Stage 5 QA suite.
        Output: Before: Stage 5 source files. After: verified AST compliance.
        """
        root = Path(__file__).resolve().parents[2]
        targets = (
            root / "backend" / "app" / "services" / "graph_engine.py",
            root / "backend" / "app" / "services" / "alerts.py",
            root / "backend" / "app" / "routers" / "accounts_alerts.py",
        )
        req_mod = ("What this file does:", "Overall design:", "Elements:", "Final output:")
        req_cls = ("Use:", "What this class contains:", "Technologies used and why:", "Key design and overall design:")
        req_fn = ("Use:", "How it works:", "Concepts:", "Places used:", "Output:")

        for py_path in targets:
            tree = ast.parse(py_path.read_text(encoding="utf-8"))
            mod_doc = ast.get_docstring(tree)
            assert mod_doc and all(s in mod_doc for s in req_mod), f"Bad module doc in {py_path}"

            imports: list[str] = []
            used: set[str] = set()
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        top = alias.name.split(".")[0]
                        assert top not in {"flwr", "tenseal"}
                        imports.append(alias.asname or top)
                elif isinstance(node, ast.ImportFrom) and node.module:
                    top = node.module.split(".")[0]
                    assert top not in {"flwr", "tenseal"}
                    for alias in node.names:
                        imports.append(alias.asname or alias.name)
                elif isinstance(node, ast.Name):
                    used.add(node.id)
                elif isinstance(node, ast.ClassDef):
                    cdoc = ast.get_docstring(node)
                    assert cdoc and all(s in cdoc for s in req_cls), f"Bad class {node.name} in {py_path}"
                elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    fdoc = ast.get_docstring(node)
                    assert fdoc and all(s in fdoc for s in req_fn), f"Bad fn {node.name} in {py_path}"
            unused = [nm for nm in imports if nm not in used]
            assert not unused, f"Unused imports in {py_path}: {unused}"
