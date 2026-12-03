"""
test_p3_model_registry_and_milestone1.py — Stage 3 Milestone 1 & ModelRegistry verification suite.

What this file does:
    Verifies Milestone 1 end-to-end transaction scoring on both isolated profiles,
    1e-6 numerical parity against Person 2 `fixtures.json` (20 cases) and Person 1
    `stage6_regression_p3.json` (6 cases), bank-bound thresholds without pooled fallback,
    atomic activation/rollback + tamper rejection, fail-closed `503`, and absence of
    `flwr` / `tenseal` from `sys.modules`.

Overall design:
    Uses temp SQLite databases seeded directly from raw `v1` CSVs and temporary
    copied model directories in `tmp_path` to test SHA-256 tampering safely without
    altering any frozen repository deliverable.

Elements:
    TestFeatureParityAndBankThresholds
    TestMilestone1EndToEndFlow
    TestRegistryFailClosedActivationRollbackAndAST

Final output:
    pytest verification report passing the Milestone 1 Stage 3 gate.
"""

import ast
import json
from pathlib import Path
import shutil
import sys

import pytest
from sqlalchemy import select

from backend.app.config import get_settings
from backend.app.main import create_app
from db.seed import seed_accounts_for_profile
from shared.db_models import Account, DecisionAction, FraudPrediction, Transaction
from shared.schemas import ProfileId
from tests.asgi_client import ASGITestClient

_KEY_FOR_BANK = {
    "Axis": "fedshield-dev-axis-key",
    "HDFC": "fedshield-dev-hdfc-key",
    "ICICI": "fedshield-dev-icici-key",
    "Kotak": "fedshield-dev-kotak-key",
    "SBI": "fedshield-dev-sbi-key",
}


class TestFeatureParityAndBankThresholds:
    """
    Verify CPU inference parity and strict per-bank threshold enforcement on both profiles.

    Use: Confirms zero preprocessing/feature-ordering/threshold drift vs. frozen reference runs.
    What this class contains: 20-case DEV101 parity test and 6-case `fraud_model_v1` parity test.
    Technologies used and why: `ASGITestClient` driving `/transactions/score-features`.
    Key design and overall design: Exercises both `BankBoundInference` and Person 1 bank-bound adapter.
    """

    def test_dev101_fixtures_20_cases_parity(self, tmp_path: Path) -> None:
        """
        Match all 20 engineered cases in Person 2's `fixtures.json` within `1e-6` and exact alerts.

        Use: Proves Profile A CPU loading matches Person 2's Stage 5D verification numerically.
        How it works: Boots `federated_demo_dev101` FastAPI app, submits all 5 banks x 4 vectors
                      using bank-specific API keys, and asserts `fraud_risk_score` and `model_alert`.
        Concepts: Bank-bound CPU score and threshold parity.
        Places used: Stage 3 Milestone 1 verification.
        Output: Before: Person 2 fixture JSON. After: 20/20 matching scores & alerts.
        """
        settings = get_settings(
            profile_override=ProfileId.FEDERATED_DEMO_DEV101,
            db_path_override=str(tmp_path / "dev101_parity.db"),
        )
        fixtures = json.loads(
            settings.profile.resolve_path(settings.profile.fixtures_file).read_text(encoding="utf-8")
        )
        app = create_app(settings=settings, auto_load_model=True)

        total_cases = 0
        with ASGITestClient(app) as client:
            for bank_group in fixtures["cases"]:
                bank = bank_group["bank"]
                hdrs = {"X-Bank-Api-Key": _KEY_FOR_BANK[bank]}
                for idx, feat_dict in enumerate(bank_group["engineered"]):
                    resp = client.post(
                        "/transactions/score-features",
                        headers=hdrs,
                        json={
                            "transaction_id": f"FIX-{bank}-{idx}",
                            "bank_id": bank,
                            "features": feat_dict,
                        },
                    )
                    assert resp.status_code == 200, resp.text
                    body = resp.json()
                    mo = body["model_output"]
                    assert mo["scoring_bank"] == bank
                    assert mo["profile_id"] == "federated_demo_dev101"
                    assert mo["evaluation_split"] == "DEV101 late_may"
                    assert abs(mo["fraud_risk_score"] - bank_group["expected_scores"][idx]) <= 1e-6
                    assert mo["model_alert"] is bank_group["expected_alerts"][idx]
                    total_cases += 1
        assert total_cases == 20
        assert "flwr" not in sys.modules
        assert "tenseal" not in sys.modules

    def test_person1_regression_6_cases_parity_and_bank_thresholds(self, tmp_path: Path) -> None:
        """
        Match all 6 `stage6_regression_p3.json` feature vectors within `1e-6` with bank thresholds.

        Use: Proves Profile B reproduces `fraud_model_v1` CPU logits without using pooled threshold.
        How it works: Boots `person1_research_v1` app, submits the 6 cases across owning banks,
                      checks probability within `1e-6`, and asserts `applied_threshold` != pooled `0.634094...`.
        Concepts: Bank-bound threshold enforcement on Person 1 research package.
        Places used: Stage 3 Milestone 1 verification.
        Output: Before: `stage6_regression_p3.json`. After: 6/6 exact CPU probability matches.
        """
        settings = get_settings(
            profile_override=ProfileId.PERSON1_RESEARCH_V1,
            db_path_override=str(tmp_path / "p1_parity.db"),
        )
        reg = json.loads(
            settings.profile.resolve_path(settings.profile.fixtures_file).read_text(encoding="utf-8")
        )
        app = create_app(settings=settings, auto_load_model=True)
        pooled_threshold = 0.63409423828125

        with ASGITestClient(app) as client:
            for raw_case, feat_case in zip(reg["raw_transaction_cases"], reg["feature_vector_cases"], strict=True):
                case_id = raw_case["case_id"]
                bank = raw_case["tx_dict"]["bank_id"]
                exp = reg["expected_cpu_outputs"][case_id]
                resp = client.post(
                    "/transactions/score-features",
                    headers={"X-Bank-Api-Key": _KEY_FOR_BANK[bank]},
                    json={
                        "transaction_id": case_id,
                        "bank_id": bank,
                        "features": feat_case["features_dict"],
                    },
                )
                assert resp.status_code == 200, resp.text
                mo = resp.json()["model_output"]
                assert mo["profile_id"] == "person1_research_v1"
                assert mo["evaluation_split"] == "dataset_v2 Test_Jun"
                assert mo["threshold_id"] == f"fraud_model_v1-val_may-per_bank-v1:{bank}"
                assert abs(mo["applied_threshold"] - pooled_threshold) > 1e-3
                assert abs(mo["fraud_risk_score"] - exp["fraud_probability"]) <= 1e-6


class TestMilestone1EndToEndFlow:
    """
    Verify Milestone 1: auth -> bank ownership -> features -> CPU model -> policy -> DB -> API response.

    Use: Confirms persisted E2E scoring works across both profiles plus auth/idempotency checks.
    What this class contains: Full E2E tests on seeded accounts for Profile A and Profile B.
    Technologies used and why: `ASGITestClient` + SQLAlchemy ORM DB verification.
    Key design and overall design: Inspects actual committed `Transaction`, `FraudPrediction`, `DecisionAction`.
    """

    @pytest.mark.parametrize("profile_id", [ProfileId.FEDERATED_DEMO_DEV101, ProfileId.PERSON1_RESEARCH_V1])
    def test_milestone1_raw_transaction_flow_and_security(
        self, tmp_path: Path, profile_id: ProfileId
    ) -> None:
        """
        Execute one valid transaction end-to-end, verify DB persistence, replay, 409, and 403/422 guards.

        Use: Satisfies the primary Milestone 1 Gate across both isolated model/data profiles.
        How it works: Seeds profile accounts, queries real `Axis` sender and `HDFC` receiver IDs,
                      submits `POST /transactions/score`, checks persisted rows and balance, replays
                      cleanly (`200`, `is_replay=True`), probes hash conflict (`409`), spoofing (`403`),
                      and missing account (`422`).
        Concepts: Complete vertical slice from authenticated JSON payload to persisted SQLite ledger.
        Places used: Stage 3 Milestone 1 Gate.
        Output: Before: seeded SQLite DB. After: verified `Transaction`, `FraudPrediction`, `DecisionAction`.
        """
        settings = get_settings(
            profile_override=profile_id,
            db_path_override=str(tmp_path / f"m1_{profile_id.value}.db"),
        )
        app = create_app(settings=settings, auto_load_model=True)
        with app.state.session_factory() as session:
            seed_accounts_for_profile(session, settings.profile)
            session.commit()
            axis_sender = session.scalars(select(Account).where(Account.bank_id == "Axis").limit(1)).first()
            hdfc_receiver = session.scalars(select(Account).where(Account.bank_id == "HDFC").limit(1)).first()
            assert axis_sender is not None and hdfc_receiver is not None
            initial_balance = float(axis_sender.balance)
            sender_id = axis_sender.account_id
            receiver_id = hdfc_receiver.account_id

        tx_ts = "2026-05-16 10:15:00" if profile_id == ProfileId.FEDERATED_DEMO_DEV101 else "2026-06-02 10:15:00"
        payload = {
            "transaction_id": f"TXN_99000001_{profile_id.value[:4]}",
            "timestamp": tx_ts,
            "bank_id": "Axis",
            "sender_account_id": sender_id,
            "receiver_account_id": receiver_id,
            "amount": 1250.0,
            "currency": "INR",
            "transaction_type": "UPI",
            "merchant_category": "p2p_transfer",
        }

        with ASGITestClient(app) as client:
            # Bank spoofing: HDFC key claiming bank_id=Axis -> 403
            spoof = client.post(
                "/transactions/score",
                headers={"X-Bank-Api-Key": _KEY_FOR_BANK["HDFC"]},
                json=payload,
            )
            assert spoof.status_code == 403

            # Valid Milestone 1 request -> 200
            res = client.post(
                "/transactions/score",
                headers={"X-Bank-Api-Key": _KEY_FOR_BANK["Axis"]},
                json=payload,
            )
            assert res.status_code == 200, res.text
            body = res.json()
            assert body["origin_bank_id"] == "Axis"
            assert body["ledger_bank_id"] == "Axis"
            assert body["entry_role"] == "ORIGINATED"
            assert body["is_replay"] is False
            assert body["graph_signal"] == 0.0
            assert body["model_output"]["profile_id"] == profile_id.value
            assert body["privacy_scope"] == "BANK_LOCAL"

            # Verify DB persistence & conditional balance mutation
            with app.state.session_factory() as session:
                tx_row = session.get(Transaction, payload["transaction_id"])
                pred_row = session.scalars(
                    select(FraudPrediction).where(FraudPrediction.transaction_id == payload["transaction_id"])
                ).first()
                act_row = session.scalars(
                    select(DecisionAction).where(DecisionAction.transaction_id == payload["transaction_id"])
                ).first()
                acct_after = session.get(Account, sender_id)
                assert tx_row is not None and pred_row is not None and act_row is not None
                assert tx_row.origin_bank_id == "Axis" and tx_row.ledger_bank_id == "Axis"
                assert pred_row.model_version == settings.profile.model_version
                if body["transaction_status"] == "COMPLETED":
                    assert abs(acct_after.balance - (initial_balance - 1250.0)) < 1e-6

            # Identical replay -> 200 is_replay=True
            rep = client.post(
                "/transactions/score",
                headers={"X-Bank-Api-Key": _KEY_FOR_BANK["Axis"]},
                json=payload,
            )
            assert rep.status_code == 200
            assert rep.json()["is_replay"] is True

            # Mutated payload with same transaction_id -> 409 Conflict
            conflict = client.post(
                "/transactions/score",
                headers={"X-Bank-Api-Key": _KEY_FOR_BANK["Axis"]},
                json={**payload, "amount": 9999.0},
            )
            assert conflict.status_code == 409

            # Nonexistent account -> 422
            missing_acct = client.post(
                "/transactions/score",
                headers={"X-Bank-Api-Key": _KEY_FOR_BANK["Axis"]},
                json={**payload, "transaction_id": "TXN_MISSING_01", "sender_account_id": "AXIS_999999"},
            )
            assert missing_acct.status_code == 422


class TestRegistryFailClosedActivationRollbackAndAST:
    """
    Verify tampered bundle fail-closed rejection, rollback recovery, 503 unready state, and AST rules.

    Use: Confirms corrupt packages never take down active scoring and AST/zero-FL hygiene passes.
    What this class contains: Bundle tamper/rollback test, unready 503 test, Stage 3 AST compliance.
    Technologies used and why: Temp bundle copy via `shutil.copytree`, `ASGITestClient`, Python `ast`.
    Key design and overall design: Mutates only copied `tmp_path` artifacts, never repo artifacts.
    """

    def test_tamper_fail_closed_rollback_and_503(self, tmp_path: Path) -> None:
        """
        Verify bad bundle SHA rejects cleanly preserving live scoring, rollback swaps cleanly, unready -> 503.

        Use: Tests operational resilience of `ModelRegistry` activation/rollback endpoints.
        How it works: Copies Person 1 bundle to `tmp_path`, verifies clean activation + rollback,
                      then tampers `threshold_config.json` in copy and confirms `422` without breaking active route;
                      also tests `auto_load_model=False` returns `503`.
        Concepts: Copy-on-write staged validation + fail-closed unavailability.
        Places used: Stage 3 QA tests.
        Output: Before: copied bundle dirs. After: verified 422/200/409/503 responses.
        """
        # Unready app -> 503
        unready_settings = get_settings(
            profile_override=ProfileId.PERSON1_RESEARCH_V1,
            db_path_override=str(tmp_path / "unready.db"),
        )
        unready_app = create_app(settings=unready_settings, auto_load_model=False)
        with ASGITestClient(unready_app) as client:
            r503 = client.post(
                "/transactions/score-features",
                headers={"X-Bank-Api-Key": _KEY_FOR_BANK["Axis"]},
                json={"bank_id": "Axis", "features": [0.0] * 33},
            )
            assert r503.status_code == 503

        # Active app + staged copy activation/tamper/rollback
        ready_settings = get_settings(
            profile_override=ProfileId.PERSON1_RESEARCH_V1,
            db_path_override=str(tmp_path / "ready.db"),
        )
        ready_app = create_app(settings=ready_settings, auto_load_model=True)
        src_bundle = ready_settings.profile.resolve_path(ready_settings.profile.model_artifact_dir)
        good_copy = tmp_path / "good_copy"
        bad_copy = tmp_path / "bad_copy"
        shutil.copytree(src_bundle, good_copy)
        shutil.copytree(src_bundle, bad_copy)
        # Tamper file inside bad_copy without updating version_metadata.json
        (bad_copy / "threshold_config.json").write_text('{"corrupt": true}', encoding="utf-8")

        op_hdr = {"X-Bank-Api-Key": "fedshield-dev-operator-key"}
        axis_hdr = {"X-Bank-Api-Key": _KEY_FOR_BANK["Axis"]}

        with ASGITestClient(ready_app) as client:
            assert client.get("/models/active", headers=op_hdr).status_code == 200
            # No prior bundle -> rollback returns 409
            assert client.post("/models/rollback", headers=op_hdr).status_code == 409

            # Tampered bundle activation -> 422, active scoring still healthy!
            bad_act = client.post("/models/activate", headers=op_hdr, json={"bundle_dir": str(bad_copy)})
            assert bad_act.status_code == 422
            still_ok = client.post(
                "/transactions/score-features",
                headers=axis_hdr,
                json={"bank_id": "Axis", "features": [0.0] * 33},
            )
            assert still_ok.status_code == 200

            # Bank key rejected from /models/activate -> 403
            assert (
                client.post("/models/activate", headers=axis_hdr, json={"bundle_dir": str(good_copy)}).status_code
                == 403
            )

            # Good copy activates -> rollback succeeds
            ok_act = client.post("/models/activate", headers=op_hdr, json={"bundle_dir": str(good_copy)})
            assert ok_act.status_code == 200
            assert ok_act.json()["can_rollback"] is True
            assert client.post("/models/rollback", headers=op_hdr).status_code == 200

    def test_stage3_ast_and_zero_fl_tenseal_imports(self) -> None:
        """
        Verify Stage 3 service and router modules satisfy docstring/import/no-FL rules.

        Use: Preserves codebase AST quality rules across Stage 3 modules.
        How it works: Inspects `model_registry.py`, `decision_policy.py`, and `transactions.py`.
        Concepts: Static AST verification.
        Places used: Stage 3 QA tests.
        Output: Before: Stage 3 source files. After: verified AST & import assertions.
        """
        root = Path(__file__).resolve().parents[2]
        targets = (
            root / "backend" / "app" / "services" / "__init__.py",
            root / "backend" / "app" / "services" / "model_registry.py",
            root / "backend" / "app" / "services" / "decision_policy.py",
            root / "backend" / "app" / "routers" / "transactions.py",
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
