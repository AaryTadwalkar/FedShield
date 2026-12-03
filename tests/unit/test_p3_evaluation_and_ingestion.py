"""
test_p3_evaluation_and_ingestion.py — Stage 6 unit and integration verification suite.

What this file does:
    Validates Contract G zero-prediction warm-up DB loading, `EvaluationAccountingSummary`
    identities and dual coverage divergence, live-vs-offline Parquet parity across `M1`..`M4`,
    strict isolation of non-private `M4` simulation, idempotent ingestion of Person 1/2/3 results
    preserving BFV exact-proof and EVAL999 limits, emerging-ATO replay + Scenario A/B workflows,
    and full AST docstring/import compliance across all Stage 6 files.

Overall design:
    Executes against isolated `tmp_path` SQLite DBs and temporary JSON outputs using `ASGITestClient`
    so production/default profile DBs remain untouched during unit tests.

Elements:
    TestStage6WarmupAndLiveEval
    TestStage6IngestionAndReplay
    TestStage6ASTAndImports

Final output:
    Passing pytest suite verifying all Stage 6 acceptance gates before full-split eval runs.
"""

import ast
import json
from pathlib import Path

from sqlalchemy import func, select

from backend.app.config import get_settings
from db.database import create_session_factory, create_sqlite_engine, init_db
from db.seed import seed_accounts_for_profile
from evaluation.ingest_results import ingest_all_results, ingest_person3_live_eval
from evaluation.live_eval import (
    _dispatch_eval_rows,
    load_profile_split_rows,
    load_warmup_history_into_db,
    run_live_evaluation,
)
from evaluation.replay_runner import run_replay_suite
from shared.db_models import (
    Account,
    CrossBankAlert,
    DecisionAction,
    ExperimentMetric,
    ExperimentRun,
    FraudPrediction,
    Transaction,
)
from shared.schemas import (
    AblationMode,
    EvaluationAccountingSummary,
    PrivacyScope,
    ProfileId,
)


class TestStage6WarmupAndLiveEval:
    """
    Verify warm-up separation, live-eval parity, `M1`–`M4` ablations, and dual coverage math.

    Use: Guards Stage 6 `live_eval.py` mathematical, causal, and privacy invariants.
    What this class contains: Warm-up DB zero-mutation checks, 4-mode parity & isolation tests,
                             and rejection/replay dual-coverage divergence assertions.
    Technologies used and why: Pytest + isolated temp SQLite + `ASGITestClient`.
    Key design and overall design: Proves extracted `M1`/`M2` metrics equal separate HTTP passes.
    """

    def test_contract_g_warmup_loads_without_predictions_or_balance_drift(self, tmp_path: Path) -> None:
        """
        Confirm warm-up rows seed `ORIGINATED` history only with zero predictions, alerts, or balance changes.

        Use: Enforces Contract G separation between historical warm-up context and evaluation scoring.
        How it works: Seeds profile accounts in a clean baseline DB to snapshot balances, then loads
                      warm-up rows into target DB and verifies zero prediction/alert/jun rows exist.
        Concepts: Zero-side-effect historical priming prior to evaluation start.
        Places used: Stage 6 acceptance tests.
        Output: Before: DEV101 CSV split. After: verified warm-up-only DB state.
        """
        settings = get_settings(profile_override=ProfileId.FEDERATED_DEMO_DEV101)
        warmup_rows, eval_rows, _meta, full_eval_cnt, excluded_cnt = load_profile_split_rows(
            settings.profile, max_rows=50
        )
        assert full_eval_cnt == 21_453
        assert len(eval_rows) == 50
        assert excluded_cnt > 0
        assert all(settings.profile.warmup_start <= r["timestamp"] < settings.profile.warmup_end_exclusive for r in warmup_rows)
        assert all(settings.profile.eval_start <= r["timestamp"] < settings.profile.eval_end_exclusive for r in eval_rows)

        base_db = f"sqlite:///{tmp_path / 'seed_ref.db'}"
        ref_eng = create_sqlite_engine(base_db)
        init_db(ref_eng)
        with create_session_factory(ref_eng)() as s:
            seed_accounts_for_profile(s, settings.profile)
            s.commit()
            expected_sum = float(s.scalar(select(func.sum(Account.balance))) or 0.0)
        ref_eng.dispose()

        wu_db = f"sqlite:///{tmp_path / 'warmup.db'}"
        inserted = load_warmup_history_into_db(wu_db, settings.profile, warmup_rows)
        assert inserted == len(warmup_rows)

        wu_eng = create_sqlite_engine(wu_db)
        with create_session_factory(wu_eng)() as s:
            assert s.scalar(select(func.count(Transaction.transaction_id))) == inserted
            assert s.scalar(select(func.count(FraudPrediction.id))) == 0
            assert s.scalar(select(func.count(DecisionAction.id))) == 0
            assert s.scalar(select(func.count(CrossBankAlert.id))) == 0
            actual_sum = float(s.scalar(select(func.sum(Account.balance))) or 0.0)
            assert abs(actual_sum - expected_sum) <= 1e-6
            max_wu_ts = s.scalar(select(func.max(Transaction.timestamp)))
            assert max_wu_ts is not None and max_wu_ts.strftime("%Y-%m-%d %H:%M:%S") < settings.profile.eval_start
        wu_eng.dispose()

    def test_live_eval_m1_to_m4_parity_and_dual_coverage(self, tmp_path: Path) -> None:
        """
        Verify `M1`–`M4` live streaming, strict separate-pass equivalence, parity, and dual coverage.

        Use: Guarantees fast single-pass `M1`/`M2` extraction matches separate HTTP execution bit-for-bit,
             verifies offline Parquet diff `<= 1e-4`, and checks `M4` non-private isolation.
        How it works: Runs `run_live_evaluation(..., max_rows=35)` both with extracted `M1`/`M2` and
                      `strict_separate_passes=True` on `federated_demo_dev101`, compares numbers, and
                      exercises `_dispatch_eval_rows` on mixed fresh/replay/409/403/422 rows.
        Concepts: Reproducible ablation consistency + conservation-of-count accounting audit.
        Places used: Stage 6 acceptance tests.
        Output: Before: live HTTP eval slices. After: verified parity & accounting identities.
        """
        out_fast = tmp_path / "fast.json"
        rep_fast = run_live_evaluation(
            ProfileId.FEDERATED_DEMO_DEV101,
            ablate_modes=[
                AblationMode.M1_MODEL_ONLY.value,
                AblationMode.M2_POLICY_ONLY.value,
                AblationMode.M3_POLICY_BANK_LOCAL_GRAPH.value,
                AblationMode.M4_POLICY_CENTRALIZED_GRAPH_SIM.value,
            ],
            max_rows=35,
            output_path=out_fast,
            db_path=str(tmp_path / "m3_fast.db"),
            strict_separate_passes=False,
            verify_offline_sample=25,
            persist_to_db=False,
        )
        acct = EvaluationAccountingSummary.model_validate(rep_fast["accounting"])
        assert acct.total_dataset_rows == 35
        assert acct.scored_unique == 35
        assert acct.unique_scoring_coverage == 1.0
        assert acct.operational_processing_coverage == 1.0
        assert rep_fast["offline_parity_check"]["passed"] is True
        assert rep_fast["offline_parity_check"]["max_abs_diff"] <= 1e-4

        m3_blk = rep_fast["ablations"][AblationMode.M3_POLICY_BANK_LOCAL_GRAPH.value]
        m4_blk = rep_fast["ablations"][AblationMode.M4_POLICY_CENTRALIZED_GRAPH_SIM.value]
        assert m3_blk["privacy_scope"] == PrivacyScope.BANK_LOCAL.value
        assert m3_blk["non_private_simulation"] is False
        assert m4_blk["privacy_scope"] == PrivacyScope.NON_PRIVATE_CENTRALIZED_SIMULATION.value
        assert m4_blk["non_private_simulation"] is True

        # Ensure primary DB never stores M4 alerts or M4 runs
        eng_m3 = create_sqlite_engine(f"sqlite:///{tmp_path / 'm3_fast.db'}")
        with create_session_factory(eng_m3)() as s:
            sim_alerts = s.scalar(
                select(func.count(CrossBankAlert.id)).where(
                    CrossBankAlert.privacy_scope == PrivacyScope.NON_PRIVATE_CENTRALIZED_SIMULATION.value
                )
            )
            assert sim_alerts == 0
        eng_m3.dispose()

        # Verify strict separate HTTP passes for M1/M2 match M3 extraction exactly
        out_sep = tmp_path / "sep.json"
        rep_sep = run_live_evaluation(
            ProfileId.FEDERATED_DEMO_DEV101,
            ablate_modes=[
                AblationMode.M1_MODEL_ONLY.value,
                AblationMode.M2_POLICY_ONLY.value,
                AblationMode.M3_POLICY_BANK_LOCAL_GRAPH.value,
            ],
            max_rows=35,
            output_path=out_sep,
            db_path=str(tmp_path / "m3_sep.db"),
            strict_separate_passes=True,
            verify_offline_sample=25,
            persist_to_db=False,
        )
        for mkey in (
            AblationMode.M1_MODEL_ONLY.value,
            AblationMode.M2_POLICY_ONLY.value,
            AblationMode.M3_POLICY_BANK_LOCAL_GRAPH.value,
        ):
            ov_fast = rep_fast["ablations"][mkey]["overall"]
            ov_sep = rep_sep["ablations"][mkey]["overall"]
            assert abs(ov_fast["average_precision"] - ov_sep["average_precision"]) <= 1e-12
            assert ov_fast["tp"] == ov_sep["tp"]
            assert ov_fast["fp"] == ov_sep["fp"]
            assert abs(ov_fast["protected_amount_inr"] - ov_sep["protected_amount_inr"]) <= 1e-6

        # Test dual coverage divergence across synthetic HTTP outcomes in _dispatch_eval_rows
        class _FakeResp:
            """
            Minimal fake HTTP response stub for deterministic outcome bucket accounting.

            Use: Simulates mixed 200/replay/422/409/403 HTTP outcomes inside Stage 6 tests.
            What this class contains: HTTP status integer, JSON response dict, raw error string.
            Technologies used and why: Lightweight in-memory stub avoiding socket overhead.
            Key design and overall design: Mirrors `.status_code`, `.json()`, `.text` contract.
            """

            def __init__(self, sc: int, body_obj: dict | None = None, text_val: str = "") -> None:
                """
                Store simulated HTTP status code, JSON dict, and raw response body text.

                Use: Instantiates one synthetic HTTP outcome for dual-coverage verification.
                How it works: Binds integer status, dictionary payload, and string detail cleanly.
                Concepts: Controlled test double state initialization.
                Places used: `test_live_eval_m1_to_m4_parity_and_dual_coverage`.
                Output: Before: status/body args. After: initialized `_FakeResp` stub.
                """
                self.status_code = sc
                self._body = body_obj or {}
                self.text = text_val

            def json(self) -> dict:
                """
                Return simulated JSON response payload dict.

                Use: Implements `.json()` expected by `_dispatch_eval_rows()`.
                How it works: Returns stored dictionary reference directly.
                Concepts: HTTP JSON accessor parity.
                Places used: `_dispatch_eval_rows()` during dual-coverage unit testing.
                Output: Before: `_FakeResp` instance. After: parsed dict payload.
                """
                return self._body

        base_row = {
            "transaction_id": "T1",
            "timestamp": "2026-05-16 01:00:00",
            "bank_id": "Axis",
            "sender_account_id": "DEV101_AXIS_000001",
            "receiver_account_id": "DEV101_HDFC_000001",
            "amount": "1500.0",
            "currency": "INR",
            "transaction_type": "UPI",
            "merchant_category": "p2p_transfer",
        }
        fake_rows = [dict(base_row, transaction_id=f"T{i}") for i in range(5)]
        fake_meta = {f"T{i}": {"label": 0, "fraud_type": "genuine"} for i in range(5)}
        ok_body = {
            "is_replay": False,
            "graph_signal": 0.0,
            "risk_score": 0.1,
            "decision": "APPROVE",
            "privacy_scope": "BANK_LOCAL",
            "cross_bank_alerts_emitted": [],
            "model_output": {"fraud_risk_score": 0.1, "applied_threshold": 0.5, "model_alert": False},
        }
        seq = [
            _FakeResp(200, ok_body),
            _FakeResp(200, dict(ok_body, is_replay=True)),
            _FakeResp(422, text_val="same_second_ambiguous: equal ts"),
            _FakeResp(409, text_val="duplicate_conflict_409"),
            _FakeResp(403, text_val="ownership mismatch"),
        ]
        idx_box = [0]

        def _fake_post(_path: str, _hdr: dict[str, str], _js: dict) -> _FakeResp:
            """
            Pop next canned synthetic HTTP response cleanly in sequence.

            Use: Supplies deterministic mixed HTTP outcomes to `_dispatch_eval_rows`.
            How it works: Advances mutable index box and returns `seq[idx]`.
            Concepts: Stateful iterator stubbing HTTP transport calls.
            Places used: `test_live_eval_m1_to_m4_parity_and_dual_coverage`.
            Output: Before: path/headers/json. After: next `_FakeResp` test double.
            """
            r = seq[idx_box[0]]
            idx_box[0] += 1
            return r

        cnts, subcats, _lats, _sc, _mt, _al = _dispatch_eval_rows(
            _fake_post, fake_rows, fake_meta, {"Axis": "fedshield-dev-axis-key"}
        )
        assert cnts["scored_unique"] == 1
        assert cnts["valid_idempotent_replay"] == 1
        assert cnts["rejected_schema_or_contract"] == 1
        assert subcats["same_second_ambiguous"] == 1
        assert cnts["rejected_idempotency_conflict"] == 1
        assert cnts["rejected_auth_or_ownership"] == 1
        elig = 5 - 1
        assert abs((cnts["scored_unique"] / elig) - 0.25) <= 1e-12
        assert abs(((cnts["scored_unique"] + cnts["valid_idempotent_replay"]) / 5) - 0.40) <= 1e-12


class TestStage6IngestionAndReplay:
    """
    Validate experiment DB ingestion honesty, idempotency, and timeline/scenario replay.

    Use: Ensures dashboard queries see non-conflated Person 1/2/3 data and scenarios work end-to-end.
    What this class contains: Ingestion verification (`1,200,920` BFV words + idempotency) and replay test.
    Technologies used and why: SQLAlchemy assertions + `run_replay_suite`.
    Key design and overall design: Operates entirely inside `tmp_path` SQLite DBs.
    """

    def test_ingest_results_preserves_bfv_limits_and_is_idempotent(self, tmp_path: Path) -> None:
        """
        Verify `ingest_all_results` + `ingest_person3_live_eval` non-conflation and idempotency.

        Use: Confirms `bfv_exact_evidence_v1.json` compatibility warning and DEV101/Test_Jun boundaries.
        How it works: Generates a mini `person3_live_eval` JSON, ingests Person 1, Person 2, and
                      Person 3 twice into temp SQLite, and checks exact run/metric stability & values.
        Concepts: Reproducible non-conflated benchmark warehousing.
        Places used: Stage 6 & 7 verification gates.
        Output: Before: JSON & CSV evidence artifacts. After: verified `experiment_runs` & metrics.
        """
        live_json = tmp_path / "person3_live_eval_person1_research_v1.json"
        run_live_evaluation(
            ProfileId.PERSON1_RESEARCH_V1,
            ablate_modes=[
                AblationMode.M1_MODEL_ONLY.value,
                AblationMode.M3_POLICY_BANK_LOCAL_GRAPH.value,
            ],
            max_rows=20,
            output_path=live_json,
            db_path=str(tmp_path / "p1_mini.db"),
            verify_offline_sample=10,
            persist_to_db=False,
        )

        db_url = f"sqlite:///{tmp_path / 'ingest.db'}"
        eng = create_sqlite_engine(db_url)
        init_db(eng)
        sf = create_session_factory(eng)
        try:
            with sf() as s:
                res1 = ingest_all_results(s)
                p3_cnt1 = ingest_person3_live_eval(s, live_json)
                s.commit()
                runs1 = int(s.scalar(select(func.count(ExperimentRun.run_id))) or 0)
                metrics1 = int(s.scalar(select(func.count(ExperimentMetric.id))) or 0)

                assert res1["person1_runs"] == 8
                assert res1["person2_runs"] == 29
                assert p3_cnt1 == 2

                bfv_row = s.get(ExperimentRun, "P2_BFV_SIGNED_LIMB_FORMAL_V1")
                assert bfv_row is not None
                bfv_sum = json.loads(bfv_row.summary_json)
                assert bfv_sum["compatible_with_june_cli"] is False
                assert bfv_sum["formal_cumulative"]["trials"] == 35
                assert bfv_sum["formal_cumulative"]["rounds"] == 280
                assert bfv_sum["formal_cumulative"]["word_comparisons"] == 1_200_920
                bfv_words_metric = s.scalar(
                    select(ExperimentMetric.metric_value).where(
                        ExperimentMetric.run_id == "P2_BFV_SIGNED_LIMB_FORMAL_V1",
                        ExperimentMetric.scope_key == "formal_cumulative",
                        ExperimentMetric.metric_name == "word_comparisons",
                    )
                )
                assert bfv_words_metric == 1_200_920.0

            with sf() as s:
                res2 = ingest_all_results(s)
                p3_cnt2 = ingest_person3_live_eval(s, live_json)
                s.commit()
                runs2 = int(s.scalar(select(func.count(ExperimentRun.run_id))) or 0)
                metrics2 = int(s.scalar(select(func.count(ExperimentMetric.id))) or 0)
                assert res2 == res1
                assert p3_cnt2 == p3_cnt1
                assert runs2 == runs1
                assert metrics2 == metrics1
        finally:
            eng.dispose()

    def test_replay_runner_timeline_and_constructed_scenarios(self, tmp_path: Path) -> None:
        """
        Execute emerging-ATO timeline replay and cross-bank Scenario A & B through FastAPI routes.

        Use: Confirms `evaluation/replay_runner.py` drives timeline + fan-out + 3-hop mule flows.
        How it works: Runs `run_replay_suite(Person1, max_events=8)` to temp SQLite + JSON, asserting
                      all replay events score `200 OK`, fan-out alerts resolve cleanly, and mule hop 3 fires.
        Concepts: End-to-end replay & cross-bank alert demonstration.
        Places used: Stage 6 replay acceptance gate.
        Output: Before: replay manifest + empty temp DB. After: verified JSON trace report.
        """
        out_json = tmp_path / "replay_out.json"
        res = run_replay_suite(
            profile_id=ProfileId.PERSON1_RESEARCH_V1,
            max_events=8,
            db_path=str(tmp_path / "replay_test.db"),
            output_path=out_json,
        )
        assert out_json.is_file()
        assert res["timeline_replay"]["total_events"] == 8
        assert res["timeline_replay"]["scored_ok"] == 8

        sc_a = res["constructed_scenarios"]["scenario_a_fanout"]
        assert any("CROSS_BANK_FAN_OUT" in tag for tag in sc_a["trigger_indicators"])
        assert len(sc_a["alerts_emitted"]) == 3
        assert sc_a["resolved_status"] == "RESOLVED_FALSE_POSITIVE"

        sc_b = res["constructed_scenarios"]["scenario_b_mule_chain"]
        assert any("MULE_CHAIN_HOP" in tag for tag in sc_b["hop3_indicators"])
        assert sc_b["kotak_alerts_visible"] >= 1


class TestStage6ASTAndImports:
    """
    Verify mandatory AST docstrings, zero unused imports, and CPU-only runtime imports for Stage 6.

    Use: Enforces code writing rules across all newly authored Stage 6 deliverables.
    What this class contains: AST walker checking `asgi_client`, `ingest_results`, `live_eval`, `replay_runner`.
    Technologies used and why: Python stdlib `ast` module.
    Key design and overall design: Fails on any missing header, unused import, or `flwr`/`tenseal`.
    """

    def test_stage6_ast_compliance(self) -> None:
        """
        Verify Stage 6 modules satisfy 4-part module/class, 5-part function docstrings, and clean imports.

        Use: Keeps all Stage 6 codebase modules readable, self-documented, and CPU-clean.
        How it works: Parses AST of all 5 Stage 6 Python files and inspects docstrings & names.
        Concepts: Automated repository quality gate.
        Places used: Stage 6 QA checks.
        Output: Before: Stage 6 Python files. After: zero AST violations.
        """
        root = Path(__file__).resolve().parents[2]
        targets = (
            root / "shared" / "asgi_client.py",
            root / "evaluation" / "ingest_results.py",
            root / "evaluation" / "live_eval.py",
            root / "evaluation" / "replay_runner.py",
            root / "tests" / "unit" / "test_p3_evaluation_and_ingestion.py",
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
