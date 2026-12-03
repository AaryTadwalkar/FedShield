"""
test_p3_dashboard_queries.py — Stage 7 dashboard query, provenance, isolation, and UI smoke tests.

What this file does:
    Validates `dashboard/queries.py` against live `ASGITestClient`-backed FastAPI apps and isolated
    SQLite databases: checks live vs. offline `get_profile_provenance`, strict per-bank query scoping
    in `fetch_overview_counts`, `fetch_recent_transactions`, `fetch_account_holds`, and
    `fetch_bank_alerts`, tests `build_alert_graph_data()` `NON_PRIVATE_CENTRALIZED_SIMULATION` badging,
    validates non-conflated `fetch_research_runs()`, smoke-renders `dashboard/app.py` via
    `streamlit.testing.v1.AppTest`, and verifies AST docstring & import cleanliness for Stage 7 files.

Overall design:
    Runs isolated against `tmp_path` SQLite files and in-memory ASGI FastAPI instances cleanly.

Elements:
    TestDashboardProvenanceAndIsolation
    TestDashboardResearchAndStreamlitSmoke
    TestStage7ASTAndImports

Final output:
    Passing pytest suite verifying all Stage 7 Streamlit dashboard gates.
"""

import ast
from datetime import datetime, timedelta
from pathlib import Path
import subprocess
import sys

from backend.app.config import get_settings
from backend.app.main import create_app
from dashboard.queries import (
    ALL_BANKS_LABEL,
    build_alert_graph_data,
    fetch_account_holds,
    fetch_bank_alerts,
    fetch_overview_counts,
    fetch_recent_transactions,
    fetch_research_runs,
    get_profile_provenance,
    list_sample_accounts_for_bank,
    post_api_json,
)
from db.seed import seed_accounts_for_profile
from evaluation.ingest_results import ingest_all_results
from shared.db_models import Account, CrossBankAlert
from shared.schemas import AlertPatternType, PrivacyScope, ProfileId, RiskLevel


class TestDashboardProvenanceAndIsolation:
    """
    Verify persistent provenance headers and strict single-bank isolation inside dashboard queries.

    Use: Guarantees zero cross-bank raw transaction/balance leaks in Streamlit UI queries.
    What this class contains: Provenance fallback vs live health checks, multi-bank DB queries,
                             foreign account blocking, and `M4` non-private graph warning detection.
    Technologies used and why: Pytest + isolated temp SQLite + `ASGITestClient` via `asgi_app`.
    Key design and overall design: Drives real FastAPI transactions then verifies UI query filters.
    """

    def test_provenance_banner_and_bank_scoped_queries(self, tmp_path: Path) -> None:
        """
        Verify provenance resolution and bank-isolated Overview/Investigation/Alerts query helpers.

        Use: Ensures Bank A cannot inspect Bank B's transactions, balances, or unrelated alerts.
        How it works: Boots `federated_demo_dev101` FastAPI app on temp SQLite, scores Axis & HDFC
                      transactions via `post_api_json(..., asgi_app=app)`, inserts one redacted alert
                      and one `M4` simulation alert, and checks every query filter.
        Concepts: Live-provenance accuracy + bank-silo projection enforcement.
        Places used: Stage 7 dashboard acceptance tests.
        Output: Before: seeded FastAPI + temp DB. After: verified query isolation & banner DTO.
        """
        db_file = str(tmp_path / "dash_test.db")
        settings = get_settings(profile_override=ProfileId.FEDERATED_DEMO_DEV101, db_path_override=db_file)
        app = create_app(settings=settings, auto_load_model=True)
        try:
            with app.state.session_factory() as db:
                seed_accounts_for_profile(db, settings.profile)
                db.commit()

            # Offline provenance metadata matches active profile cleanly
            off_prov = get_profile_provenance(ProfileId.FEDERATED_DEMO_DEV101)
            assert off_prov["api_online"] is False
            assert off_prov["profile_id"] == "federated_demo_dev101"
            assert off_prov["model_version"] == "fedshield_v1_dev101_axis_r8_demo_v1"
            assert off_prov["evaluation_split"] == "DEV101 late_may"
            assert off_prov["privacy_scope"] == "BANK_LOCAL"

            # Live provenance queries GET /health cleanly and guards mismatched profile selection
            live_prov = get_profile_provenance(ProfileId.FEDERATED_DEMO_DEV101, asgi_app=app)
            assert live_prov["api_online"] is True
            assert live_prov["model_ready"] is True
            assert live_prov["api_mismatch_profile"] is None
            assert live_prov["threshold_set_id"] == settings.profile.threshold_set_id

            mismatch_prov = get_profile_provenance(ProfileId.PERSON1_RESEARCH_V1, asgi_app=app)
            assert mismatch_prov["api_online"] is False
            assert mismatch_prov["profile_id"] == "person1_research_v1"
            assert mismatch_prov["api_mismatch_profile"] == "federated_demo_dev101"

            axis_accts = list_sample_accounts_for_bank(ProfileId.FEDERATED_DEMO_DEV101, "Axis", limit=3)
            hdfc_accts = list_sample_accounts_for_bank(ProfileId.FEDERATED_DEMO_DEV101, "HDFC", limit=3)
            assert len(axis_accts) == 3 and len(hdfc_accts) == 3

            with app.state.session_factory() as db:
                for aid in (*axis_accts, *hdfc_accts):
                    acct = db.get(Account, aid)
                    assert acct is not None
                    acct.balance = 500_000.0
                db.commit()

            t0 = datetime(2026, 5, 20, 12, 0, 0)
            ok1, c1, _b1 = post_api_json(
                "/transactions/score",
                {
                    "transaction_id": "DASH_TX_AXIS_1",
                    "timestamp": t0.strftime("%Y-%m-%d %H:%M:%S"),
                    "bank_id": "Axis",
                    "sender_account_id": axis_accts[0],
                    "receiver_account_id": hdfc_accts[0],
                    "amount": 15_000.0,
                    "currency": "INR",
                    "transaction_type": "IMPS",
                    "merchant_category": "p2p_transfer",
                },
                bank_id="Axis",
                asgi_app=app,
            )
            ok2, c2, _b2 = post_api_json(
                "/transactions/score",
                {
                    "transaction_id": "DASH_TX_HDFC_1",
                    "timestamp": (t0 + timedelta(seconds=10)).strftime("%Y-%m-%d %H:%M:%S"),
                    "bank_id": "HDFC",
                    "sender_account_id": hdfc_accts[1],
                    "receiver_account_id": axis_accts[1],
                    "amount": 9_000.0,
                    "currency": "INR",
                    "transaction_type": "UPI",
                    "merchant_category": "p2p_transfer",
                },
                bank_id="HDFC",
                asgi_app=app,
            )
            assert ok1 and c1 == 200
            assert ok2 and c2 == 200

            with app.state.session_factory() as db:
                db.add(
                    CrossBankAlert(
                        alert_id="ALT-DASH-PRIV",
                        pattern_type=AlertPatternType.CROSS_BANK_FAN_OUT.value,
                        source_bank="Axis",
                        target_bank="HDFC",
                        target_account_ids_json=f'["{hdfc_accts[0]}"]',
                        hop_index=1,
                        issued_at=t0,
                        expires_at=t0 + timedelta(seconds=300),
                        alert_floor_inr=10_000,
                        severity=RiskLevel.HIGH.value,
                        correlation_token_id="corr-dash-priv-0001",
                        token_mac="m" * 64,
                        status="ACTIVE",
                        privacy_scope=PrivacyScope.BANK_LOCAL.value,
                    )
                )
                db.add(
                    CrossBankAlert(
                        alert_id="ALT-DASH-SIM",
                        pattern_type=AlertPatternType.GLOBAL_FAN_IN_SIM.value,
                        source_bank="Axis",
                        target_bank="SBI",
                        target_account_ids_json='["DEV101_SBI_000001"]',
                        hop_index=1,
                        issued_at=t0,
                        expires_at=t0 + timedelta(seconds=300),
                        alert_floor_inr=25_000,
                        severity=RiskLevel.HIGH.value,
                        correlation_token_id="corr-dash-sim-0001",
                        token_mac="n" * 64,
                        status="ACTIVE",
                        privacy_scope=PrivacyScope.NON_PRIVATE_CENTRALIZED_SIMULATION.value,
                    )
                )
                db.commit()

            all_counts = fetch_overview_counts(
                ProfileId.FEDERATED_DEMO_DEV101, bank_scope=ALL_BANKS_LABEL, db_path_override=db_file
            )
            axis_counts = fetch_overview_counts(
                ProfileId.FEDERATED_DEMO_DEV101, bank_scope="Axis", db_path_override=db_file
            )
            assert all_counts["eval_scored"] == 2
            assert axis_counts["eval_scored"] == 1

            axis_tx = fetch_recent_transactions(
                ProfileId.FEDERATED_DEMO_DEV101, bank_scope="Axis", db_path_override=db_file
            )
            assert len(axis_tx) == 1 and axis_tx[0]["transaction_id"] == "DASH_TX_AXIS_1"

            # Foreign account balance lookup returns None when scoped to Axis
            assert (
                fetch_account_holds(
                    ProfileId.FEDERATED_DEMO_DEV101, hdfc_accts[0], bank_scope="Axis", db_path_override=db_file
                )
                is None
            )
            assert (
                fetch_account_holds(
                    ProfileId.FEDERATED_DEMO_DEV101, axis_accts[0], bank_scope="Axis", db_path_override=db_file
                )
                is not None
            )

            hdfc_alerts = fetch_bank_alerts(
                ProfileId.FEDERATED_DEMO_DEV101, bank_scope="HDFC", db_path_override=db_file
            )
            assert len(hdfc_alerts) == 1 and hdfc_alerts[0]["alert_id"] == "ALT-DASH-PRIV"
            assert "trigger_transaction_id" not in hdfc_alerts[0]

            all_alerts = fetch_bank_alerts(
                ProfileId.FEDERATED_DEMO_DEV101, bank_scope=ALL_BANKS_LABEL, db_path_override=db_file
            )
            g_priv = build_alert_graph_data(hdfc_alerts)
            g_all = build_alert_graph_data(all_alerts)
            assert g_priv["has_centralized_sim"] is False
            assert g_all["has_centralized_sim"] is True
        finally:
            app.state.engine.dispose()


class TestDashboardResearchAndStreamlitSmoke:
    """
    Verify non-conflated Research Lab queries and real Streamlit `AppTest` smoke execution.

    Use: Confirms Stage 7 Research Lab queries stay unmixed and `dashboard/app.py` renders cleanly.
    What this class contains: Ingested Person 1/2 query check + Streamlit `AppTest.from_file` test.
    Technologies used and why: `evaluation.ingest_results`, `streamlit.testing.v1.AppTest`.
    Key design and overall design: Exercises real Streamlit widget rendering headlessly.
    """

    def test_research_lab_queries_and_streamlit_app_smoke(self, tmp_path: Path) -> None:
        """
        Verify `fetch_research_runs()` non-conflation and headless `dashboard/app.py` rendering.

        Use: Catches import errors, widget crashes, or mixed dataset provenance at render time.
        How it works: Ingests Person 1 & Person 2 benchmarks into temp DB, validates separate source
                      filters, then executes `AppTest.from_file("dashboard/app.py").run()`.
        Concepts: Automated headless Streamlit UI smoke verification.
        Places used: Stage 7 acceptance gate.
        Output: Before: ingested evidence DB + app script. After: zero UI exceptions.
        """
        from db.database import create_session_factory, create_sqlite_engine, init_db

        db_file = str(tmp_path / "res_dash.db")
        eng = create_sqlite_engine(f"sqlite:///{db_file}")
        try:
            init_db(eng)
            with create_session_factory(eng)() as s:
                ingest_all_results(s)
                s.commit()
        finally:
            eng.dispose()

        df = fetch_research_runs(ProfileId.FEDERATED_DEMO_DEV101, db_path_override=db_file)
        assert not df.empty
        assert set(df["source_person"].unique()).issuperset({"PERSON1", "PERSON2"})
        p1_splits = set(df[df["source_person"] == "PERSON1"]["dataset_version"].unique())
        assert "dataset_v2" in p1_splits
        bfv_rows = df[df["run_id"] == "P2_BFV_SIGNED_LIMB_FORMAL_V1"]
        assert len(bfv_rows) == 1
        assert bfv_rows.iloc[0]["he_scheme"] == "BFV"
        assert bfv_rows.iloc[0]["model_version"] == "bfv-signed-limb-v1"

        from streamlit.testing.v1 import AppTest

        app_path = str(Path(__file__).resolve().parents[2] / "dashboard" / "app.py")
        at = AppTest.from_file(app_path, default_timeout=20)
        at.run()
        assert not at.exception
        assert len(at.tabs) == 5

        # Simulate `streamlit run dashboard/app.py` where sys.path[0] == dashboard/ (no repo root in sys.path)
        repo_root = str(Path(__file__).resolve().parents[2])
        probe = (
            "import sys; "
            f"root = {repo_root!r}; "
            "sys.path = [p for p in sys.path if p.rstrip(r'\\\\/').lower() != root.lower() and p != '']; "
            "sys.path.insert(0, root + r'\\dashboard'); "
            "from streamlit.testing.v1 import AppTest; "
            f"at = AppTest.from_file({app_path!r}, default_timeout=20); "
            "at.run(); "
            "assert not at.exception and len(at.tabs) == 5"
        )
        proc = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True, check=False)
        assert proc.returncode == 0, f"Isolated sys.path Streamlit failed: {proc.stderr}"


class TestStage7ASTAndImports:
    """
    Verify mandatory AST docstrings, zero unused imports, and CPU-only runtime imports for Stage 7.

    Use: Enforces code writing rules across all `dashboard/` modules and Stage 7 test files.
    What this class contains: AST walker scanning `dashboard/*.py`, `dashboard/views/*.py`, and tests.
    Technologies used and why: Python stdlib `ast` module.
    Key design and overall design: Zero tolerance for missing header keys or dead imports.
    """

    def test_stage7_ast_compliance(self) -> None:
        """
        Parse AST of all Stage 7 modules and confirm docstring & import rules pass cleanly.

        Use: Prevents undocumented UI views or accidental `flwr`/`tenseal` imports in frontend code.
        How it works: Walks every `.py` file under `dashboard/` plus `test_p3_dashboard_queries.py`.
        Concepts: Static AST contract verification.
        Places used: Stage 7 QA gate.
        Output: Before: Stage 7 Python files. After: zero AST violations.
        """
        root = Path(__file__).resolve().parents[2]
        targets = (
            root / "dashboard" / "__init__.py",
            root / "dashboard" / "queries.py",
            root / "dashboard" / "app.py",
            root / "dashboard" / "views" / "__init__.py",
            root / "dashboard" / "views" / "overview.py",
            root / "dashboard" / "views" / "simulator.py",
            root / "dashboard" / "views" / "investigation.py",
            root / "dashboard" / "views" / "alerts_graph.py",
            root / "dashboard" / "views" / "research_lab.py",
            root / "tests" / "unit" / "test_p3_dashboard_queries.py",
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
