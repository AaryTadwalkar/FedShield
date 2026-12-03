"""
test_p3_db_and_auth.py — Stage 2 unit tests for SQLite schema, seeding, /health, and bank auth.

What this file does:
    Verifies SQLAlchemy 2.0 ORM initialization with SQLite WAL + FK enforcement,
    idempotent profile-scoped account seeding (`20,000` DEV101 & `10,000` dataset_v1
    accounts), FastAPI `/health` provenance reporting, bank API-key auth/anti-spoofing,
    and static AST/import compliance across all Stage 2 files.

Overall design:
    Uses isolated temporary SQLite databases (`tmp_path`) and FastAPI `TestClient`
    with temporary test routes validating `require_bank_auth`, `require_operator_auth`,
    `require_any_auth`, and `assert_bank_owns_resource`.

Elements:
    TestSQLiteAndSeeding
    TestHealthAndAuthentication
    TestStage2ASTAndImports

Final output:
    pytest verification report for Stage 2 deliverables.
"""

import ast
from pathlib import Path
import subprocess
import sys

from fastapi import Depends
import pytest
from sqlalchemy import func, inspect, select, text

from tests.asgi_client import ASGITestClient

from backend.app.auth import (
    AuthContext,
    assert_bank_owns_resource,
    require_any_auth,
    require_bank_auth,
    require_operator_auth,
)
from backend.app.config import SEGMENT_DEFAULT_BALANCES, get_profile_spec, get_settings
from backend.app.main import create_app
from db.database import create_session_factory, create_sqlite_engine, init_db, session_scope
from db.seed import seed_accounts_for_profile
from shared.db_models import Account, AccountHoldReason, CrossBankAlert
from shared.schemas import AccountStatus, BankId, PrivacyScope, ProfileId


class TestSQLiteAndSeeding:
    """
    Verify SQLite DDL creation, pragma hardening, FK/unique constraints, and CSV seeding.

    Use: Confirms Stage 2 persistence initializes cleanly on CPU with zero external services.
    What this class contains: Schema, FK/unique constraint, and dual-profile seed tests.
    Technologies used and why: SQLAlchemy 2.0 + SQLite + pytest `tmp_path`.
    Key design and overall design: Exercises both `FEDERATED_DEMO_DEV101` and `PERSON1_RESEARCH_V1`.
    """

    def test_schema_pragmas_and_constraints(self, tmp_path: Path) -> None:
        """
        Confirm all 9 ORM tables materialize with WAL mode, FK checks, and alert uniqueness.

        Use: Guards against orphaned holds or duplicate cross-bank alert deliveries in SQLite.
        How it works: Initializes temp DB, inspects tables and pragmas, checks FK & unique errors.
        Concepts: Declarative DDL + relational integrity constraints.
        Places used: Stage 2 verification suite.
        Output: Before: empty `tmp_path`. After: verified 9-table schema and constraint guards.
        """
        db_url = f"sqlite:///{(tmp_path / 'schema_check.db').as_posix()}"
        engine = create_sqlite_engine(db_url)
        try:
            init_db(engine)
            insp = inspect(engine)
            expected_tables = {
                "accounts",
                "account_hold_reasons",
                "transactions",
                "fraud_predictions",
                "decision_actions",
                "cross_bank_alerts",
                "reviewer_feedback",
                "experiment_runs",
                "experiment_metrics",
            }
            assert expected_tables.issubset(set(insp.get_table_names()))

            factory = create_session_factory(engine)
            with session_scope(factory) as session:
                fk_on = session.execute(text("PRAGMA foreign_keys")).scalar()
                journal = str(session.execute(text("PRAGMA journal_mode")).scalar()).lower()
                assert fk_on == 1
                assert journal == "wal"

                # FK violation when referencing non-existent account
                session.add(
                    AccountHoldReason(
                        account_id="MISSING_ACCT",
                        bank_id="Axis",
                        reason_type="TRANSACTION_HOLD",
                        target_status="HELD",
                        source_ref="TXN_1",
                    )
                )
                with pytest.raises(Exception):
                    session.flush()
                session.rollback()

                # Alert replay unique guard on (alert_id, target_bank)
                from datetime import datetime, timedelta

                t0 = datetime(2026, 5, 16, 12, 0, 0)
                a1 = CrossBankAlert(
                    alert_id="ALT-UNIQ-1",
                    pattern_type="CROSS_BANK_FAN_OUT",
                    source_bank="Axis",
                    target_bank="HDFC",
                    target_account_ids_json='["DEV101_HDFC_000001"]',
                    hop_index=1,
                    issued_at=t0,
                    expires_at=t0 + timedelta(seconds=300),
                    alert_floor_inr=25_000,
                    severity="HIGH",
                    correlation_token_id="corr-0123456789",
                    token_mac="mac-0123456789abcdef",
                    privacy_scope=PrivacyScope.BANK_LOCAL.value,
                )
                a2 = CrossBankAlert(
                    alert_id="ALT-UNIQ-1",
                    pattern_type="CROSS_BANK_FAN_OUT",
                    source_bank="Axis",
                    target_bank="HDFC",
                    target_account_ids_json='["DEV101_HDFC_000001"]',
                    hop_index=1,
                    issued_at=t0,
                    expires_at=t0 + timedelta(seconds=300),
                    alert_floor_inr=25_000,
                    severity="HIGH",
                    correlation_token_id="corr-0123456789",
                    token_mac="mac-0123456789abcdef",
                    privacy_scope=PrivacyScope.BANK_LOCAL.value,
                )
                session.add_all([a1, a2])
                with pytest.raises(Exception):
                    session.flush()
                session.rollback()
        finally:
            engine.dispose()

    @pytest.mark.parametrize(
        ("profile_id", "expected_count", "expected_prefix"),
        [
            (ProfileId.FEDERATED_DEMO_DEV101, 20_000, "DEV101_"),
            (ProfileId.PERSON1_RESEARCH_V1, 10_000, ""),
        ],
    )
    def test_idempotent_account_seeding_per_profile(
        self,
        tmp_path: Path,
        profile_id: ProfileId,
        expected_count: int,
        expected_prefix: str,
    ) -> None:
        """
        Verify profile CSV seeding populates exact account totals and is idempotent on repeat.

        Use: Guarantees Profile A seeds 20,000 DEV101 accounts and Profile B seeds 10,000 accounts.
        How it works: Seeds temp DB twice, checking row count, prefix, balance, and skip count.
        Concepts: Profile-scoped idempotent bootstrapping.
        Places used: Stage 2 verification suite.
        Output: Before: empty DB. After: exact expected account rows with 0 second-pass inserts.
        """
        spec = get_profile_spec(profile_id)
        db_url = f"sqlite:///{(tmp_path / f'{profile_id.value}.db').as_posix()}"
        engine = create_sqlite_engine(db_url)
        try:
            init_db(engine)
            factory = create_session_factory(engine)
            with session_scope(factory) as session:
                res1 = seed_accounts_for_profile(session, spec)
                res2 = seed_accounts_for_profile(session, spec)
                count = session.scalar(select(func.count()).select_from(Account))
                sample = session.scalars(select(Account).limit(1)).first()

                assert res1 == {
                    "total_csv_accounts": expected_count,
                    "inserted": expected_count,
                    "existing_skipped": 0,
                }
                assert res2 == {
                    "total_csv_accounts": expected_count,
                    "inserted": 0,
                    "existing_skipped": expected_count,
                }
                assert count == expected_count
                assert sample is not None
                assert sample.status == AccountStatus.ACTIVE.value
                assert sample.balance == SEGMENT_DEFAULT_BALANCES[sample.customer_segment]
                if expected_prefix:
                    assert sample.account_id.startswith(expected_prefix)
                else:
                    assert not sample.account_id.startswith("DEV101_")
        finally:
            engine.dispose()

    def test_seed_cli_smoke(self, tmp_path: Path) -> None:
        """
        Verify `python -m db.seed --profile ... --db-path ...` succeeds cleanly via subprocess.

        Use: Proves documented CLI entrypoint works end-to-end on clean temp SQLite files.
        How it works: Executes `db.seed` CLI targeting a temp file under `tmp_path`.
        Concepts: CLI verification matching Section 6/Stage 2 commands.
        Places used: Stage 2 verification suite.
        Output: Before: nonexistent temp DB. After: populated SQLite file and zero exit code.
        """
        root = Path(__file__).resolve().parents[2]
        out_db = tmp_path / "cli_seed.db"
        proc = subprocess.run(
            [sys.executable, "-m", "db.seed", "--profile", "person1_research_v1", "--db-path", str(out_db)],
            cwd=str(root),
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, proc.stderr + proc.stdout
        assert "inserted': 10000" in proc.stdout or '"inserted": 10000' in proc.stdout


class TestHealthAndAuthentication:
    """
    Verify FastAPI `/health` provenance response and strict bank API-key authentication/isolation.

    Use: Confirms callers cannot spoof `bank_id`, missing/bad keys yield 401, and cross-bank fails 403.
    What this class contains: `/health` tests plus probe endpoints testing `require_*_auth` dependencies.
    Technologies used and why: FastAPI `TestClient` + temp SQLite app via `create_app()`.
    Key design and overall design: Mounts temporary test-only endpoints on `app` without mutating prod routers.
    """

    def test_health_and_auth_dependencies(self, tmp_path: Path) -> None:
        """
        Verify `/health` provenance, 401 rejection, role gates, Bearer auth, and bank ownership check.

        Use: Enforces Section 3.1 authentication and bank isolation invariants.
        How it works: Builds temp FastAPI app, registers test auth probe routes, and issues requests
                      using missing, invalid, HDFC, Axis, Bearer, and Operator credentials.
        Concepts: Server-side principal binding and cross-bank spoofing rejection.
        Places used: Stage 2 verification suite.
        Output: Before: HTTP probe calls. After: verified 200/401/403 status codes and provenance.
        """
        settings = get_settings(
            profile_override=ProfileId.FEDERATED_DEMO_DEV101,
            db_path_override=str(tmp_path / "auth_api.db"),
        )
        app = create_app(settings=settings, auto_load_model=False)

        @app.get("/_test/bank/{owner_bank}")
        def _probe_bank(
            owner_bank: str,
            auth: AuthContext = Depends(require_bank_auth),
        ) -> dict[str, str]:
            """Verify bank principal and check ownership against `owner_bank`."""
            assert_bank_owns_resource(auth, BankId(owner_bank), resource_label="test_tx")
            return {"authenticated_bank": auth.bank_id.value if auth.bank_id else ""}

        @app.get("/_test/operator")
        def _probe_operator(
            auth: AuthContext = Depends(require_operator_auth),
        ) -> dict[str, str]:
            """Verify operator-only role gate."""
            return {"role": auth.role}

        @app.get("/_test/any")
        def _probe_any(auth: AuthContext = Depends(require_any_auth)) -> dict[str, str]:
            """Verify shared BANK/OPERATOR authentication."""
            return {"principal": auth.principal_name}

        with ASGITestClient(app) as client:
            health = client.get("/health")
            assert health.status_code == 200
            hdata = health.json()
            assert hdata["status"] == "ok"
            assert hdata["profile_id"] == "federated_demo_dev101"
            assert hdata["evaluation_split"] == "DEV101 late_may"
            assert hdata["privacy_scope"] == "BANK_LOCAL"
            assert hdata["db_ready"] is True
            assert hdata["model_ready"] is False

            # Missing & bad keys -> 401
            assert client.get("/_test/bank/Axis").status_code == 401
            assert client.get("/_test/bank/Axis", headers={"X-Bank-Api-Key": "wrong"}).status_code == 401

            # Bank auth owns HDFC -> 200, cross-bank Axis spoof -> 403
            ok_hdfc = client.get(
                "/_test/bank/HDFC", headers={"X-Bank-Api-Key": "fedshield-dev-hdfc-key"}
            )
            assert ok_hdfc.status_code == 200
            assert ok_hdfc.json()["authenticated_bank"] == "HDFC"

            spoof_axis = client.get(
                "/_test/bank/Axis", headers={"Authorization": "Bearer fedshield-dev-hdfc-key"}
            )
            assert spoof_axis.status_code == 403

            # Operator cannot call bank-scoped route -> 403, but can call operator/any routes
            op_spoof = client.get(
                "/_test/bank/Axis", headers={"X-Bank-Api-Key": "fedshield-dev-operator-key"}
            )
            assert op_spoof.status_code == 403
            assert (
                client.get(
                    "/_test/operator", headers={"X-Bank-Api-Key": "fedshield-dev-operator-key"}
                ).status_code
                == 200
            )
            assert (
                client.get(
                    "/_test/operator", headers={"X-Bank-Api-Key": "fedshield-dev-hdfc-key"}
                ).status_code
                == 403
            )
            assert (
                client.get("/_test/any", headers={"X-Bank-Api-Key": "fedshield-dev-sbi-key"}).status_code
                == 200
            )


class TestStage2ASTAndImports:
    """
    Verify docstring format, zero unused imports, and zero `flwr`/`tenseal` imports across Stage 2 files.

    Use: Maintains repository static QA rules on every newly added DB, auth, and API skeleton module.
    What this class contains: AST walker checking `shared/db_models.py`, `db/*.py`, and `backend/app/*.py`.
    Technologies used and why: Python `ast` module.
    Key design and overall design: Enforces 4-part module/class and 5-part function docstrings.
    """

    def test_stage2_ast_compliance(self) -> None:
        """
        Inspect ASTs of all Stage 2 files for required docstrings, used imports, and CPU hygiene.

        Use: Prevents subtle import bloat or missing docstrings in core persistence/auth files.
        How it works: Parses 6 Stage 2 modules and validates docstring headers and `ast.Name` usage.
        Concepts: Automated static code-quality gate.
        Places used: Stage 2 QA suite.
        Output: Before: Stage 2 Python files. After: verified AST and import checks.
        """
        root = Path(__file__).resolve().parents[2]
        targets = (
            root / "shared" / "db_models.py",
            root / "db" / "database.py",
            root / "db" / "seed.py",
            root / "backend" / "app" / "auth.py",
            root / "backend" / "app" / "routers" / "system.py",
            root / "backend" / "app" / "main.py",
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
                    # Skip nested helper probe functions if local inside test; here targets are prod modules
                    fdoc = ast.get_docstring(node)
                    assert fdoc and all(s in fdoc for s in req_fn), f"Bad fn {node.name} in {py_path}"
            unused = [nm for nm in imports if nm not in used]
            assert not unused, f"Unused imports in {py_path}: {unused}"
