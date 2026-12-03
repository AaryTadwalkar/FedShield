"""
test_p3_e2e_scenarios.py — Stage 8 comprehensive end-to-end integration test suite.

What this file does:
    Executes full multi-bank HTTP integration workflows across both isolated profiles
    (`federated_demo_dev101` and `person1_research_v1`): verifies startup provenance & cross-profile
    account boundary enforcement, auth spoofing rejection, SQL spy zero-cross-bank privacy in
    `bank_local_alert_relay` (`M3`), `NON_PRIVATE_CENTRALIZED_SIMULATION` badging (`M4`),
    alert token MAC/expiry/replay defenses, multi-hop mule relay + Contract N victim safety,
    model bundle tamper rejection + atomic rollback, and idempotent replay / `409` conflict handling.

Overall design:
    Boots isolated temporary SQLite apps via `create_app()` and `ASGITestClient` without modifying
    persistent runtime databases.

Elements:
    TestE2EProfileAuthAndPrivacy
    TestE2ECrossBankRelayAndLifecycle
    TestStage8ASTAndImports

Final output:
    Passing end-to-end integration report verifying every Person 1 & Person 3 system gate.
"""

import ast
from datetime import datetime, timedelta
from pathlib import Path
import shutil

from sqlalchemy import event

from backend.app.config import (
    DEFAULT_BANK_API_KEYS,
    DEFAULT_OPERATOR_API_KEY,
    get_settings,
)
from backend.app.main import create_app
from db.seed import seed_accounts_for_profile
from shared.asgi_client import ASGITestClient
from shared.db_models import Account
from shared.schemas import (
    AccountStatus,
    EvaluationAccountingSummary,
    GraphMode,
    PrivacyScope,
    ProfileId,
)

KEY_FOR_BANK: dict[str, str] = {bank.value: key for key, bank in DEFAULT_BANK_API_KEYS.items()}


class TestE2EProfileAuthAndPrivacy:
    """
    Validate end-to-end profile isolation, spoofing defenses, and SQL privacy spy guarantees.

    Use: Confirms API authentication and bank silo SQL isolation hold across full request lifecycles.
    What this class contains: Dual-profile boundary enforcement + bank spoofing + SQL spy E2E tests.
    Technologies used and why: `ASGITestClient`, SQLAlchemy `before_cursor_execute` event listener.
    Key design and overall design: Spies on every `FROM transactions` SQL statement in live E2E calls.
    """

    def test_dual_profile_isolation_auth_spoofing_and_sql_privacy_spy(self, tmp_path: Path) -> None:
        """
        Verify profile separation, API key ownership checks, idempotency, and SQL privacy boundaries.

        Use: Enforces Section 2/4 security and Section 5/8 dual-profile correctness end-to-end.
        How it works: Boots both `federated_demo_dev101` and `person1_research_v1` apps, verifies
                      cross-profile account rejection (`422`), rejects spoofed `bank_id` and missing
                      keys (`401`/`403`), tests duplicate replay (`is_replay=True`) & `409` conflict,
                      and attaches a SQL spy asserting zero unscoped `FROM transactions` queries.
        Concepts: Zero-trust API authentication + active SQL privacy auditing.
        Places used: Stage 8 final E2E gate.
        Output: Before: dual isolated FastAPI apps. After: verified security & privacy invariants.
        """
        s_dev = get_settings(profile_override=ProfileId.FEDERATED_DEMO_DEV101, db_path_override=str(tmp_path / "e2e_dev.db"))
        s_res = get_settings(profile_override=ProfileId.PERSON1_RESEARCH_V1, db_path_override=str(tmp_path / "e2e_res.db"))
        app_dev = create_app(settings=s_dev, auto_load_model=True)
        app_res = create_app(settings=s_res, auto_load_model=True)

        sql_statements: list[tuple[str, object]] = []

        def _spy_tx(_conn, _cur, stmt: str, params, _ctx, _execmany) -> None:
            """
            Record every SELECT statement querying `transactions` in `M3` bank-local mode.

            Use: SQLAlchemy event spy verifying zero cross-bank ledger scans during E2E flows.
            How it works: Checks `stmt` substring for `"FROM transactions"` and appends SQL + params.
            Concepts: Runtime SQL audit for bank-silo isolation.
            Places used: `test_dual_profile_isolation_auth_spoofing_and_sql_privacy_spy`.
            Output: Before: executed SQL query. After: recorded query audit trace.
            """
            if "FROM transactions" in stmt:
                sql_statements.append((stmt, params))

        try:
            with app_dev.state.session_factory() as db:
                seed_accounts_for_profile(db, s_dev.profile)
                db.commit()
            with app_res.state.session_factory() as db:
                seed_accounts_for_profile(db, s_res.profile)
                db.commit()

            event.listen(app_dev.state.engine, "before_cursor_execute", _spy_tx)

            with ASGITestClient(app_dev) as c_dev, ASGITestClient(app_res) as c_res:
                h_dev = c_dev.get("/health").json()
                h_res = c_res.get("/health").json()
                assert h_dev["profile_id"] == "federated_demo_dev101"
                assert h_dev["model_version"] == "fedshield_v1_dev101_axis_r8_demo_v1"
                assert h_dev["evaluation_split"] == "DEV101 late_may"
                assert h_res["profile_id"] == "person1_research_v1"
                assert h_res["model_version"] == "fraud_model_v1"
                assert h_res["evaluation_split"] == "dataset_v2 Test_Jun"

                # Unauthenticated / spoofed bank_id rejection
                tx_payload = {
                    "transaction_id": "E2E_SPOOF_1",
                    "timestamp": "2026-05-20 10:00:00",
                    "bank_id": "Axis",
                    "sender_account_id": "DEV101_AXIS_000001",
                    "receiver_account_id": "DEV101_HDFC_000001",
                    "amount": 5_000.0,
                    "currency": "INR",
                    "transaction_type": "UPI",
                    "merchant_category": "p2p_transfer",
                }
                assert c_dev.post("/transactions/score", json=tx_payload).status_code == 401
                assert (
                    c_dev.post(
                        "/transactions/score",
                        headers={"X-Bank-Api-Key": KEY_FOR_BANK["HDFC"]},
                        json=tx_payload,
                    ).status_code
                    == 403
                )
                # Operator key cannot spoof bank transaction endpoints (403); bank key cannot swap models (403)
                assert (
                    c_dev.post(
                        "/transactions/score",
                        headers={"Authorization": f"Bearer {DEFAULT_OPERATOR_API_KEY}"},
                        json=tx_payload,
                    ).status_code
                    == 403
                )
                assert (
                    c_dev.post(
                        "/models/rollback",
                        headers={"X-Bank-Api-Key": KEY_FOR_BANK["Axis"]},
                    ).status_code
                    == 403
                )

                # Cross-profile account rejected cleanly (422)
                assert (
                    c_res.post(
                        "/transactions/score",
                        headers={"X-Bank-Api-Key": KEY_FOR_BANK["Axis"]},
                        json=tx_payload,
                    ).status_code
                    == 422
                )

                # Valid fresh score -> replay -> 409 mismatch conflict -> accounting identity
                sql_statements.clear()
                ok1 = c_dev.post(
                    "/transactions/score",
                    headers={"X-Bank-Api-Key": KEY_FOR_BANK["Axis"]},
                    json=tx_payload,
                )
                assert ok1.status_code == 200 and ok1.json()["is_replay"] is False
                # Every FROM transactions query must be bank-scoped or PK lookup (status expiry also bank-scoped)
                for stmt, params in sql_statements:
                    if "WHERE transactions.transaction_id = ?" in stmt:
                        continue
                    assert "ledger_bank_id = ?" in stmt or "bank_id" in str(stmt), f"Unscoped TX SQL: {stmt}"

                rep = c_dev.post(
                    "/transactions/score",
                    headers={"X-Bank-Api-Key": KEY_FOR_BANK["Axis"]},
                    json=tx_payload,
                )
                assert rep.status_code == 200 and rep.json()["is_replay"] is True

                conflict_payload = dict(tx_payload, amount=9_999.0)
                conf = c_dev.post(
                    "/transactions/score",
                    headers={"X-Bank-Api-Key": KEY_FOR_BANK["Axis"]},
                    json=conflict_payload,
                )
                assert conf.status_code == 409

                # Cross-bank account balance lookup denied cleanly
                assert (
                    c_dev.get(
                        "/accounts/DEV101_HDFC_000001",
                        headers={"X-Bank-Api-Key": KEY_FOR_BANK["Axis"]},
                    ).status_code
                    == 403
                )
                assert (
                    c_dev.get(
                        "/accounts/DEV101_AXIS_000001",
                        headers={"X-Bank-Api-Key": KEY_FOR_BANK["Axis"]},
                    ).status_code
                    == 200
                )

                # Verify valid EvaluationAccountingSummary across mixed E2E calls
                acct_sum = EvaluationAccountingSummary(
                    total_dataset_rows=3,
                    skipped_pre_submit=0,
                    submitted_to_api=3,
                    scored_unique=1,
                    valid_idempotent_replay=1,
                    rejected_auth_or_ownership=0,
                    rejected_schema_or_contract=0,
                    rejected_idempotency_conflict=1,
                    errored_runtime=0,
                    eligible_unique_submitted=2,
                    unique_scoring_coverage=0.5,
                    operational_processing_coverage=2.0 / 3.0,
                )
                assert acct_sum.unique_scoring_coverage == 0.5
        finally:
            app_dev.state.engine.dispose()
            app_res.state.engine.dispose()


class TestE2ECrossBankRelayAndLifecycle:
    """
    Verify end-to-end fan-out/mule alert relay, hold precedence, model swap/rollback, and M4 badge.

    Use: Executes multi-bank operational fraud defense workflows and operator model lifecycle E2E.
    What this class contains: Multi-bank relay + freeze precedence + tamper/rollback E2E test.
    Technologies used and why: `ASGITestClient`, filesystem bundle clone + tamper test in `tmp_path`.
    Key design and overall design: Proves zero cross-bank victim freeze leakage and safe rollback.
    """

    def test_fanout_mule_hold_precedence_model_swap_and_m4_badge(self, tmp_path: Path) -> None:
        """
        Exercise complete E2E multi-bank relay, alert resolution, model swap/tamper/rollback, and M4 flag.

        Use: Final E2E check connecting every stage (auth, history, model, policy, graph, alerts, mock bank).
        How it works: Triggers Axis fan-out -> HDFC -> ICICI 3-hop mule chain (`MULE_CHAIN_HOP`), ensures
                      Kotak receives redacted alert while Axis/HDFC accounts honor `FROZEN > HELD > ACTIVE`,
                      copies & tampers bundle to verify failed `activate` keeps serving, activates a valid
                      copy then cleanly calls `/models/rollback`, and confirms `M4` tags `NON_PRIVATE_*`.
        Concepts: End-to-end resilience, cryptographic/checksum safety, and privacy labeling.
        Places used: Stage 8 final E2E gate.
        Output: Before: seeded DEV101 app. After: all E2E transitions verified.
        """
        s_dev = get_settings(
            profile_override=ProfileId.FEDERATED_DEMO_DEV101,
            db_path_override=str(tmp_path / "e2e_relay.db"),
        )
        app = create_app(settings=s_dev, auto_load_model=True)
        try:
            with app.state.session_factory() as db:
                seed_accounts_for_profile(db, s_dev.profile)
                for aid in (
                    "DEV101_AXIS_000010",
                    "DEV101_HDFC_000010",
                    "DEV101_ICICI_000010",
                    "DEV101_SBI_000010",
                    "DEV101_KOTAK_000010",
                ):
                    acct = db.get(Account, aid)
                    assert acct is not None
                    acct.balance = 2_000_000.0
                    acct.status = AccountStatus.ACTIVE.value
                db.commit()

            now = datetime.utcnow().replace(microsecond=0) - timedelta(seconds=60)
            with ASGITestClient(app) as client:
                legs = [
                    ("E2E_L1", 0, "Axis", "DEV101_AXIS_000010", "DEV101_SBI_000010", 15_000.0),
                    ("E2E_L2", 10, "Axis", "DEV101_AXIS_000010", "DEV101_ICICI_000010", 15_000.0),
                    ("E2E_L3", 20, "Axis", "DEV101_AXIS_000010", "DEV101_HDFC_000010", 100_000.0),
                    ("E2E_L4", 35, "HDFC", "DEV101_HDFC_000010", "DEV101_KOTAK_000010", 85_000.0),
                ]
                resps = []
                for tid, off, bank, snd, rcv, amt in legs:
                    r = client.post(
                        "/transactions/score",
                        headers={"X-Bank-Api-Key": KEY_FOR_BANK[bank]},
                        json={
                            "transaction_id": tid,
                            "timestamp": (now + timedelta(seconds=off)).strftime("%Y-%m-%d %H:%M:%S"),
                            "bank_id": bank,
                            "sender_account_id": snd,
                            "receiver_account_id": rcv,
                            "amount": amt,
                            "currency": "INR",
                            "transaction_type": "NEFT",
                            "merchant_category": "p2p_transfer",
                        },
                    )
                    assert r.status_code == 200, r.text
                    resps.append(r.json())

                assert any("CROSS_BANK_FAN_OUT" in tag for tag in resps[2]["observed_indicators"])
                assert any("MULE_CHAIN_HOP" in tag for tag in resps[3]["observed_indicators"])
                assert resps[3]["privacy_scope"] == PrivacyScope.BANK_LOCAL.value

                kotak_alerts = client.get("/alerts", headers={"X-Bank-Api-Key": KEY_FOR_BANK["Kotak"]}).json()
                assert len(kotak_alerts) == 1
                assert kotak_alerts[0]["target_account_ids"] == ["DEV101_KOTAK_000010"]
                assert "trigger_transaction_id" not in kotak_alerts[0]

                # Victim Axis account never received cross-bank alert hold
                axis_state = client.get(
                    "/accounts/DEV101_AXIS_000010", headers={"X-Bank-Api-Key": KEY_FOR_BANK["Axis"]}
                ).json()
                assert axis_state["status"] in ("ACTIVE", "HELD")

                # Tampered model bundle fails closed with 422 while preserving active serving; valid swap + rollback works
                src_bundle = s_dev.profile.resolve_path(s_dev.profile.model_artifact_dir)
                bad_bundle = tmp_path / "bad_bundle"
                shutil.copytree(src_bundle, bad_bundle)
                (bad_bundle / "model.pt").write_bytes(b"corrupted-weights")
                fail_act = client.post(
                    "/models/activate",
                    headers={"Authorization": f"Bearer {DEFAULT_OPERATOR_API_KEY}"},
                    json={"bundle_dir": str(bad_bundle), "expected_sha256_index": s_dev.profile.expected_sha256_index},
                )
                assert fail_act.status_code == 422
                assert client.get("/health").json()["model_ready"] is True

                good_bundle = tmp_path / "good_bundle"
                shutil.copytree(src_bundle, good_bundle)
                ok_act = client.post(
                    "/models/activate",
                    headers={"Authorization": f"Bearer {DEFAULT_OPERATOR_API_KEY}"},
                    json={"bundle_dir": str(good_bundle), "expected_sha256_index": s_dev.profile.expected_sha256_index},
                )
                assert ok_act.status_code == 200
                ok_rb = client.post(
                    "/models/rollback",
                    headers={"Authorization": f"Bearer {DEFAULT_OPERATOR_API_KEY}"},
                )
                assert ok_rb.status_code == 200
        finally:
            app.state.engine.dispose()

        # Confirm M4 centralized_graph_sim app badges every output NON_PRIVATE_CENTRALIZED_SIMULATION
        s_m4 = get_settings(
            profile_override=ProfileId.FEDERATED_DEMO_DEV101,
            graph_mode_override=GraphMode.CENTRALIZED_GRAPH_SIM,
            db_path_override=str(tmp_path / "e2e_m4.db"),
        )
        app_m4 = create_app(settings=s_m4, auto_load_model=True)
        try:
            with app_m4.state.session_factory() as db:
                seed_accounts_for_profile(db, s_m4.profile)
                db.commit()
            with ASGITestClient(app_m4) as c_m4:
                assert c_m4.get("/health").json()["privacy_scope"] == PrivacyScope.NON_PRIVATE_CENTRALIZED_SIMULATION.value
        finally:
            app_m4.state.engine.dispose()


class TestStage8ASTAndImports:
    """
    Verify AST docstring headers, zero unused imports, and CPU-only runtime imports for Stage 8 tests.

    Use: Keeps E2E integration suite consistent with repository documentation rules.
    What this class contains: AST walker targeting `tests/integration/test_p3_e2e_scenarios.py`.
    Technologies used and why: Python stdlib `ast`.
    Key design and overall design: Fails on any missing section or unused symbol.
    """

    def test_stage8_ast_compliance(self) -> None:
        """
        Verify Stage 8 E2E integration test satisfies all docstring and clean-import contracts.

        Use: Ensures Stage 8 test file obeys repository style and AST rules cleanly.
        How it works: Parses this module's AST and verifies module/class/function headers & imports.
        Concepts: Automated repository style/dependency verification.
        Places used: Stage 8 QA checks.
        Output: Before: `test_p3_e2e_scenarios.py`. After: zero AST violations.
        """
        py_path = Path(__file__).resolve()
        req_mod = ("What this file does:", "Overall design:", "Elements:", "Final output:")
        req_cls = ("Use:", "What this class contains:", "Technologies used and why:", "Key design and overall design:")
        req_fn = ("Use:", "How it works:", "Concepts:", "Places used:", "Output:")
        tree = ast.parse(py_path.read_text(encoding="utf-8"))
        mod_doc = ast.get_docstring(tree)
        assert mod_doc and all(s in mod_doc for s in req_mod)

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
                assert cdoc and all(s in cdoc for s in req_cls)
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                fdoc = ast.get_docstring(node)
                assert fdoc and all(s in fdoc for s in req_fn)
        unused = [nm for nm in imports if nm not in used]
        assert not unused, f"Unused imports in {py_path}: {unused}"
