"""
test_p3_history_policy_and_mock_bank.py — Stage 4 unit tests for causal history, policy, and mock bank.

What this file does:
    Verifies all 33 causal features extracted by `FeatureHistoryService` match offline
    `sample_features_p3.json` / `engineer_features` within `1e-12`, asserts zero future or
    cross-bank query leakage via SQLAlchemy cursor spies, validates profile-bound timestamp
    tie rules (`strict_lt` vs. `lex_ts_tid`), verifies `0.40/0.70/0.90` policy boundaries,
    and exercises balance settlement, timeouts, review dispositions, and all 5 concurrent
    `FROZEN > HELD > ACTIVE` hold-precedence scenarios.

Overall design:
    Uses temp SQLite DBs seeded per profile (`tmp_path`), SQLAlchemy `"before_cursor_execute"`
    listeners, deterministic `as_of_time` arguments, and `ASGITestClient` route checks.

Elements:
    TestCausalHistoryParityAndPrivacy
    TestPolicyMockBankTimeoutsAndConcurrency
    TestStage4ASTAndImports

Final output:
    pytest verification report passing all Stage 4 acceptance gates.
"""

import ast
import csv
from datetime import datetime, timedelta
import json
from pathlib import Path

import pytest
from sqlalchemy import event

from backend.app.config import DecisionPolicyConfig, get_settings
from backend.app.main import create_app
from backend.app.services.decision_policy import DecisionPolicyService
from backend.app.services.feature_history import FeatureHistoryService
from backend.app.services.mock_bank import MockBankService
from db.seed import seed_accounts_for_profile
from shared.db_models import Account, Transaction
from shared.schemas import (
    AccountStatus,
    BankId,
    DecisionType,
    LedgerEntryRole,
    ProfileId,
    RawTransactionIn,
    TransactionStatus,
)
from src.fraud_ml.features.feature_engineering import FEATURE_COLUMNS
from tests.asgi_client import ASGITestClient

_KEY_FOR_BANK = {
    "Axis": "fedshield-dev-axis-key",
    "HDFC": "fedshield-dev-hdfc-key",
    "ICICI": "fedshield-dev-icici-key",
    "Kotak": "fedshield-dev-kotak-key",
    "SBI": "fedshield-dev-sbi-key",
}


class TestCausalHistoryParityAndPrivacy:
    """
    Verify 33-feature causal extraction parity, SQL silo spy isolation, and timestamp tie rules.

    Use: Guarantees zero divergence between offline Parquet feature builders and live SQLite serving.
    What this class contains: `sample_features_p3.json` 33-feature parity test with future/foreign
                             injection + SQL spy, and DEV101/Research tie-rule enforcement tests.
    Technologies used and why: SQLAlchemy `"before_cursor_execute"` event hook + `FeatureHistoryService`.
    Key design and overall design: Proves both bank-local privacy and same-second leakage immunity.
    """

    def test_33_feature_parity_future_immunity_and_sql_spy(self, tmp_path: Path) -> None:
        """
        Reproduce all 33 features from `sample_features_p3.json` to `<= 1e-12` despite future/foreign rows.

        Use: Confirms Stage 4 per-feature privacy audit and zero future-row or foreign-ledger leakage.
        How it works: Seeds `person1_research_v1` accounts, bulk-inserts `Jan–Feb` `dataset_v1`
                      transactions up to a non-cold-start sample case (`sample_features_p3.json`),
                      injects both a future row (`ts + 60s`) and a foreign `RECEIVED_SETTLED_LOCAL` credit,
                      spies on SQL queries during extraction, and verifies all 33 features match `<= 1e-12`.
        Concepts: Train-serving feature parity + active SQL privacy boundary enforcement.
        Places used: Stage 4 verification suite.
        Output: Before: seeded history + adversarial rows. After: 33/33 exact matches (`<= 1e-12`).
        """
        settings = get_settings(
            profile_override=ProfileId.PERSON1_RESEARCH_V1,
            db_path_override=str(tmp_path / "parity33.db"),
        )
        app = create_app(settings=settings, auto_load_model=False)
        sample_path = (
            settings.profile.resolve_path(settings.profile.derived_dataset_dir)
            / "handoffs"
            / "sample_features_p3.json"
        )
        samples = json.loads(sample_path.read_text(encoding="utf-8"))
        replay_path = settings.profile.resolve_path(settings.profile.replay_file)
        replay_events = json.loads(replay_path.read_text(encoding="utf-8"))
        rich_replay = max(
            replay_events,
            key=lambda s: float(s["bank_local_features"]["sender_prior_tx_count"]),
        )
        fanout_sample = next(
            s for s in samples if float(s["bank_local_features"]["sender_prior_tx_count"]) >= 2.0
        )
        target_cases = [fanout_sample, rich_replay]
        max_target_ts = max(
            RawTransactionIn.model_validate(c["transaction"]).timestamp for c in target_cases
        )

        tx_csv = settings.profile.resolve_path(settings.profile.raw_dataset_dir) / "transactions.csv"
        captured_queries: list[tuple[str, object]] = []

        def _spy_sql(_conn, _cursor, statement: str, parameters, _context, _executemany) -> None:
            """Capture executed SQL SELECT queries against transactions."""
            if "FROM transactions" in statement:
                captured_queries.append((statement, parameters))

        with app.state.session_factory() as session:
            seed_accounts_for_profile(session, settings.profile)
            session.commit()

            # Load prior dataset_v1 rows for involved banks up to max_target_ts
            target_tids = {c["transaction"]["transaction_id"] for c in target_cases}
            target_banks = {c["transaction"]["bank_id"] for c in target_cases}
            prior_rows: list[Transaction] = []
            with open(tx_csv, "r", encoding="utf-8", newline="") as fh:
                for row in csv.DictReader(fh):
                    row_ts = datetime.fromisoformat(row["timestamp"])
                    if row["transaction_id"] in target_tids:
                        continue
                    if row["bank_id"] not in target_banks:
                        continue
                    if row_ts <= max_target_ts:
                        prior_rows.append(
                            Transaction(
                                transaction_id=row["transaction_id"],
                                timestamp=row_ts,
                                origin_bank_id=row["bank_id"],
                                ledger_bank_id=row["bank_id"],
                                entry_role=LedgerEntryRole.ORIGINATED.value,
                                sender_account_id=row["sender_account_id"],
                                receiver_account_id=row["receiver_account_id"],
                                amount=float(row["amount"]),
                                currency=row["currency"],
                                transaction_type=row["transaction_type"],
                                merchant_category=row["merchant_category"],
                                status=TransactionStatus.COMPLETED.value,
                                is_warmup=True,
                                profile_id=settings.profile.profile_id.value,
                                dataset_version=settings.profile.dataset_version,
                            )
                        )
            session.add_all(prior_rows)
            for idx_decoy, case_obj in enumerate(target_cases):
                target_tx = RawTransactionIn.model_validate(case_obj["transaction"])
                # Adversarial future decoy (+60s) on exact same sender & receiver
                session.add(
                    Transaction(
                        transaction_id=f"TXN_FUTURE_LEAK_DECOY_{idx_decoy}",
                        timestamp=target_tx.timestamp + timedelta(seconds=60),
                        origin_bank_id=target_tx.bank_id.value,
                        ledger_bank_id=target_tx.bank_id.value,
                        entry_role=LedgerEntryRole.ORIGINATED.value,
                        sender_account_id=target_tx.sender_account_id,
                        receiver_account_id=target_tx.receiver_account_id,
                        amount=999_999.0,
                        currency="INR",
                        transaction_type="NEFT",
                        merchant_category="p2p_transfer",
                        status=TransactionStatus.COMPLETED.value,
                        is_warmup=False,
                        profile_id=settings.profile.profile_id.value,
                        dataset_version=settings.profile.dataset_version,
                    )
                )
                # Adversarial external-origin local settled credit at receiver
                other_bank = "Axis" if target_tx.bank_id.value != "Axis" else "HDFC"
                other_sender = "AXIS_000001" if other_bank == "Axis" else "HDFC_000001"
                session.add(
                    Transaction(
                        transaction_id=f"TXN_FOREIGN_SETTLED_DECOY_{idx_decoy}",
                        timestamp=target_tx.timestamp - timedelta(seconds=10),
                        origin_bank_id=other_bank,
                        ledger_bank_id=target_tx.bank_id.value,
                        entry_role=LedgerEntryRole.RECEIVED_SETTLED_LOCAL.value,
                        sender_account_id=other_sender,
                        receiver_account_id=target_tx.receiver_account_id,
                        amount=55_000.0,
                        currency="INR",
                        transaction_type="UPI",
                        merchant_category="p2p_transfer",
                        status=TransactionStatus.COMPLETED.value,
                        is_warmup=False,
                        profile_id=settings.profile.profile_id.value,
                        dataset_version=settings.profile.dataset_version,
                    )
                )
            session.commit()

            event.listen(app.state.engine, "before_cursor_execute", _spy_sql)
            try:
                hist_svc = FeatureHistoryService()
                for case_obj in target_cases:
                    captured_queries.clear()
                    target_tx = RawTransactionIn.model_validate(case_obj["transaction"])
                    expected_map = case_obj["bank_local_features"]
                    computed = hist_svc.extract_features_for_tx(
                        session, settings.profile, target_tx.bank_id, target_tx
                    )
                    assert len(captured_queries) >= 1
                    for sql_str, params in captured_queries:
                        assert "ledger_bank_id" in sql_str and "origin_bank_id" in sql_str
                        assert "ORIGINATED" in str(params)
                        assert target_tx.bank_id.value in str(params)

                    assert list(computed.keys()) == FEATURE_COLUMNS
                    for feat_name in FEATURE_COLUMNS:
                        diff = abs(computed[feat_name] - float(expected_map[feat_name]))
                        assert diff <= 1e-12, (
                            f"Mismatch on '{feat_name}': {computed[feat_name]} vs {expected_map[feat_name]}"
                        )
            finally:
                event.remove(app.state.engine, "before_cursor_execute", _spy_sql)

    def test_timestamp_tie_rules_across_profiles(self, tmp_path: Path) -> None:
        """
        Verify strict `< ts` rejection on DEV101 and deterministic `(ts, tid)` ordering on Research v1.

        Use: Ensures Stage 4 enforces exact profile tie semantics without backward leakage.
        How it works: Submits two transactions sharing one second under both profiles via FastAPI.
        Concepts: Profile-isolated timestamp causality enforcement.
        Places used: Stage 4 verification suite.
        Output: Before: same-second transaction pairs. After: 422 on DEV101; ordered pass / 422 conflict on v1.
        """
        # Profile A: strict_lt rejects equal-second collision with 422 same_second_ambiguous
        dev_settings = get_settings(
            profile_override=ProfileId.FEDERATED_DEMO_DEV101,
            db_path_override=str(tmp_path / "tie_dev101.db"),
        )
        dev_app = create_app(settings=dev_settings, auto_load_model=True)
        with dev_app.state.session_factory() as session:
            seed_accounts_for_profile(session, dev_settings.profile)
            session.commit()
        tx_base = {
            "transaction_id": "TXN_TIE_A001",
            "timestamp": "2026-05-18 12:00:00",
            "bank_id": "Axis",
            "sender_account_id": "DEV101_AXIS_000001",
            "receiver_account_id": "DEV101_HDFC_000001",
            "amount": 500.0,
            "currency": "INR",
            "transaction_type": "UPI",
            "merchant_category": "p2p_transfer",
        }
        with ASGITestClient(dev_app) as client:
            r1 = client.post("/transactions/score", headers={"X-Bank-Api-Key": _KEY_FOR_BANK["Axis"]}, json=tx_base)
            assert r1.status_code == 200
            r2 = client.post(
                "/transactions/score",
                headers={"X-Bank-Api-Key": _KEY_FOR_BANK["Axis"]},
                json={**tx_base, "transaction_id": "TXN_TIE_A002"},
            )
            assert r2.status_code == 422
            assert "same_second_ambiguous" in r2.text

        # Profile B: lex_ts_tid accepts chronological IDs (001 -> 002) and rejects reverse (003 before 002? i.e., 000 after 002)
        res_settings = get_settings(
            profile_override=ProfileId.PERSON1_RESEARCH_V1,
            db_path_override=str(tmp_path / "tie_res.db"),
        )
        res_app = create_app(settings=res_settings, auto_load_model=True)
        with res_app.state.session_factory() as session:
            seed_accounts_for_profile(session, res_settings.profile)
            session.commit()
        tx_res = {
            "transaction_id": "TXN_TIE_1002",
            "timestamp": "2026-06-05 14:30:00",
            "bank_id": "SBI",
            "sender_account_id": "SBI_000001",
            "receiver_account_id": "HDFC_000001",
            "amount": 600.0,
            "currency": "INR",
            "transaction_type": "UPI",
            "merchant_category": "p2p_transfer",
        }
        with ASGITestClient(res_app) as client:
            assert (
                client.post(
                    "/transactions/score",
                    headers={"X-Bank-Api-Key": _KEY_FOR_BANK["SBI"]},
                    json=tx_res,
                ).status_code
                == 200
            )
            # Larger ID succeeds cleanly and includes TXN_TIE_1002 in causal count
            ok_next = client.post(
                "/transactions/score",
                headers={"X-Bank-Api-Key": _KEY_FOR_BANK["SBI"]},
                json={**tx_res, "transaction_id": "TXN_TIE_1005"},
            )
            assert ok_next.status_code == 200
            # Smaller ID arriving later at same second fails with same_second_order_conflict
            bad_rev = client.post(
                "/transactions/score",
                headers={"X-Bank-Api-Key": _KEY_FOR_BANK["SBI"]},
                json={**tx_res, "transaction_id": "TXN_TIE_1000"},
            )
            assert bad_rev.status_code == 422
            assert "same_second_order_conflict" in bad_rev.text


class TestPolicyMockBankTimeoutsAndConcurrency:
    """
    Verify decision policy bands, insufficient funds, TTL timeouts, bank isolation, and concurrent holds.

    Use: Exercises every Stage 4 MockBank state transition and `FROZEN > HELD > ACTIVE` invariant.
    What this class contains: Band boundary test, lifecycle/timeout test, 5 concurrent hold scenarios.
    Technologies used and why: `DecisionPolicyService`, `MockBankService`, and `ASGITestClient`.
    Key design and overall design: Uses explicit `as_of_time` arguments to verify timeouts deterministically.
    """

    def test_policy_band_boundaries(self) -> None:
        """
        Verify exact `0.40 / 0.70 / 0.90` decision band cutoffs and bounded `graph_signal` lift.

        Use: Guarantees consistent mapping between combined `risk_score` and action/status enums.
        How it works: Evaluates `0.3999`, `0.40`, `0.6999`, `0.70`, `0.8999`, `0.90`, `1.0`, plus graph clamp.
        Concepts: Operational policy boundary precision separated from model threshold.
        Places used: Stage 4 verification suite.
        Output: Before: scalar risk scores. After: verified `DecisionType` & `TransactionStatus`.
        """
        pol = DecisionPolicyService(DecisionPolicyConfig())
        assert pol.evaluate_policy(0.3999).decision == DecisionType.APPROVE
        assert pol.evaluate_policy(0.40).decision == DecisionType.STEP_UP
        assert pol.evaluate_policy(0.6999).decision == DecisionType.STEP_UP
        assert pol.evaluate_policy(0.70).decision == DecisionType.HOLD
        assert pol.evaluate_policy(0.8999).decision == DecisionType.HOLD
        assert pol.evaluate_policy(0.90).decision == DecisionType.BLOCK
        assert pol.evaluate_policy(1.0).decision == DecisionType.BLOCK

        lifted = pol.evaluate_policy(0.55, graph_signal=2.5, graph_weight=0.30)
        assert lifted.graph_signal == 1.0
        assert abs(lifted.risk_score - 0.85) < 1e-12
        assert lifted.decision == DecisionType.HOLD

    def test_step_up_hold_timeouts_nsf_and_cross_bank_403(self, tmp_path: Path) -> None:
        """
        Verify NSF handling, STEP_UP authorize/deny/expire, HOLD actions/expiry, and 403 cross-bank blocks.

        Use: Tests complete non-concurrent mock-bank transaction lifecycles via API & service.
        How it works: Creates minimal seeded accounts, drives `APPROVE` NSF rejection, `STEP_UP`
                      authorize & timeout expiry, `HOLD` confirm-fraud & expiry, and checks 403 barriers.
        Concepts: Bank-isolated transactional state machine with lazy SLA expiration.
        Places used: Stage 4 verification suite.
        Output: Before: seeded accounts & payloads. After: verified statuses, balances, and HTTP codes.
        """
        settings = get_settings(
            profile_override=ProfileId.PERSON1_RESEARCH_V1,
            db_path_override=str(tmp_path / "lifecycle.db"),
        )
        app = create_app(settings=settings, auto_load_model=True)
        with app.state.session_factory() as session:
            session.add_all(
                [
                    Account(account_id="AXIS_000010", bank_id="Axis", customer_segment="casual_digital", balance=5_000.0, status="ACTIVE"),
                    Account(account_id="HDFC_000010", bank_id="HDFC", customer_segment="casual_digital", balance=50_000.0, status="ACTIVE"),
                ]
            )
            session.commit()

        mb: MockBankService = app.state.mock_bank_service
        pol: DecisionPolicyService = app.state.decision_policy
        base_t = datetime(2026, 6, 10, 10, 0, 0)

        with app.state.session_factory() as session:
            acct = session.get(Account, "AXIS_000010")
            assert acct is not None

            # 1) NSF on APPROVE -> REJECTED_INSUFFICIENT_FUNDS, balance preserved
            p_nsf = RawTransactionIn.model_validate(
                {
                    "transaction_id": "TXN_NSF_01",
                    "timestamp": "2026-06-10 10:00:00",
                    "bank_id": "Axis",
                    "sender_account_id": "AXIS_000010",
                    "receiver_account_id": "HDFC_000010",
                    "amount": 10_000.0,
                    "transaction_type": "UPI",
                    "merchant_category": "p2p_transfer",
                }
            )
            from shared.schemas import ModelOutputBlock

            mo = ModelOutputBlock(
                scoring_bank=BankId.AXIS,
                fraud_risk_score=0.10,
                applied_threshold=0.68,
                threshold_id="t1",
                threshold_set_id="ts1",
                model_alert=False,
                model_version="fraud_model_v1",
                feature_schema_version="1.0.0",
                profile_id=ProfileId.PERSON1_RESEARCH_V1,
                dataset_version="dataset_v2",
                evaluation_split="dataset_v2 Test_Jun",
            )
            tx_nsf, _, _ = mb.persist_scored_transaction(
                session, settings, p_nsf, "h1", acct, {c: 0.0 for c in FEATURE_COLUMNS}, mo, pol.evaluate_policy(0.10), [], now=base_t
            )
            assert tx_nsf.status == TransactionStatus.REJECTED_INSUFFICIENT_FUNDS.value
            assert acct.balance == 5_000.0

            # 2) STEP_UP authorized -> deducts balance -> COMPLETED
            p_su_ok = RawTransactionIn.model_validate({**p_nsf.model_dump(), "transaction_id": "TXN_SU_OK", "amount": 1_200.0})
            tx_su_ok, _, _ = mb.persist_scored_transaction(
                session, settings, p_su_ok, "h2", acct, {c: 0.0 for c in FEATURE_COLUMNS}, mo, pol.evaluate_policy(0.50), [], now=base_t
            )
            assert tx_su_ok.status == TransactionStatus.STEP_UP_PENDING.value
            session.commit()
            res_ok = mb.authorize_step_up(session, BankId.AXIS, "TXN_SU_OK", approved=True, as_of_time=base_t + timedelta(seconds=30))
            assert res_ok["transaction_status"] == TransactionStatus.COMPLETED.value
            assert session.get(Account, "AXIS_000010").balance == 3_800.0

            # 3) STEP_UP deny & STEP_UP timeout (>60s -> EXPIRED)
            acct = session.get(Account, "AXIS_000010")
            p_su_deny = RawTransactionIn.model_validate({**p_nsf.model_dump(), "transaction_id": "TXN_SU_DENY", "amount": 500.0})
            mb.persist_scored_transaction(
                session, settings, p_su_deny, "h3", acct, {c: 0.0 for c in FEATURE_COLUMNS}, mo, pol.evaluate_policy(0.50), [], now=base_t
            )
            p_su_exp = RawTransactionIn.model_validate({**p_nsf.model_dump(), "transaction_id": "TXN_SU_EXP", "amount": 500.0})
            mb.persist_scored_transaction(
                session, settings, p_su_exp, "h4", acct, {c: 0.0 for c in FEATURE_COLUMNS}, mo, pol.evaluate_policy(0.50), [], now=base_t
            )
            session.commit()
            assert mb.authorize_step_up(session, BankId.AXIS, "TXN_SU_DENY", approved=False, as_of_time=base_t + timedelta(seconds=10))["transaction_status"] == TransactionStatus.REJECTED.value
            assert mb.expire_stale_transactions(session, as_of_time=base_t + timedelta(seconds=61), bank_id="Axis") == 1
            session.commit()
            assert session.get(Transaction, "TXN_SU_EXP").status == TransactionStatus.EXPIRED.value

            # 4) HOLD expiry (>300s -> REJECTED + clears hold)
            p_h_exp = RawTransactionIn.model_validate({**p_nsf.model_dump(), "transaction_id": "TXN_H_EXP", "amount": 500.0})
            mb.persist_scored_transaction(
                session, settings, p_h_exp, "h5", acct, {c: 0.0 for c in FEATURE_COLUMNS}, mo, pol.evaluate_policy(0.75), [], now=base_t
            )
            session.commit()
            assert session.get(Account, "AXIS_000010").status == AccountStatus.HELD.value
            assert mb.expire_stale_transactions(session, as_of_time=base_t + timedelta(seconds=301), bank_id="Axis") == 1
            session.commit()
            assert session.get(Transaction, "TXN_H_EXP").status == TransactionStatus.REJECTED.value
            assert session.get(Account, "AXIS_000010").status == AccountStatus.ACTIVE.value

        # Cross-bank 403 checks via HTTP routes
        with ASGITestClient(app) as client:
            hdfc_hdr = {"X-Bank-Api-Key": _KEY_FOR_BANK["HDFC"]}
            axis_hdr = {"X-Bank-Api-Key": _KEY_FOR_BANK["Axis"]}
            assert client.get("/accounts/AXIS_000010", headers=hdfc_hdr).status_code == 403
            assert client.get("/accounts/AXIS_000010", headers=axis_hdr).status_code == 200
            assert client.get("/transactions", headers=axis_hdr).status_code == 200
            assert client.post("/review/TXN_H_EXP/confirm-fraud", headers=hdfc_hdr, json={"reviewer_id": "analyst1"}).status_code == 403
            assert client.post("/transactions/TXN_SU_OK/authorize", headers=hdfc_hdr, json={"approved": True}).status_code == 403

    def test_five_concurrent_hold_precedence_scenarios(self, tmp_path: Path) -> None:
        """
        Verify all 5 concurrent `AccountHoldReason` precedence scenarios (`FROZEN > HELD > ACTIVE`).

        Use: Prevents premature unlocking of held/frozen accounts when one overlapping trigger clears.
        How it works: Exercises 1) dual TX holds, 2) TX hold + alert hold, 3) TX freeze + TX hold,
                      4) alert hold + TX freeze, and 5) frozen account blocking new APPROVE settlements.
        Concepts: Set-based restriction precedence without downgrade bugs.
        Places used: Stage 4 acceptance criteria verification.
        Output: Before: clean accounts. After: verified `FROZEN > HELD > ACTIVE` across all 5 cases.
        """
        settings = get_settings(
            profile_override=ProfileId.PERSON1_RESEARCH_V1,
            db_path_override=str(tmp_path / "holds5.db"),
        )
        app = create_app(settings=settings, auto_load_model=False)
        mb = app.state.mock_bank_service
        pol = app.state.decision_policy
        t0 = datetime(2026, 6, 12, 12, 0, 0)

        from shared.schemas import ModelOutputBlock

        mo = ModelOutputBlock(
            scoring_bank=BankId.AXIS,
            fraud_risk_score=0.75,
            applied_threshold=0.68,
            threshold_id="t",
            threshold_set_id="ts",
            model_alert=True,
            model_version="fraud_model_v1",
            feature_schema_version="1.0.0",
            profile_id=ProfileId.PERSON1_RESEARCH_V1,
            dataset_version="dataset_v2",
            evaluation_split="dataset_v2 Test_Jun",
        )

        with app.state.session_factory() as session:
            acct = Account(account_id="AXIS_000020", bank_id="Axis", customer_segment="affluent_corporate", balance=200_000.0, status="ACTIVE")
            recv = Account(account_id="HDFC_000020", bank_id="HDFC", customer_segment="casual_digital", balance=20_000.0, status="ACTIVE")
            session.add_all([acct, recv])
            session.commit()

            def _make_hold(tid: str, dec_score: float) -> Transaction:
                """Persist one scored TX for hold scenario testing."""
                p = RawTransactionIn.model_validate(
                    {
                        "transaction_id": tid,
                        "timestamp": "2026-06-12 12:00:00",
                        "bank_id": "Axis",
                        "sender_account_id": "AXIS_000020",
                        "receiver_account_id": "HDFC_000020",
                        "amount": 1_000.0,
                        "transaction_type": "UPI",
                        "merchant_category": "p2p_transfer",
                    }
                )
                tx, _, _ = mb.persist_scored_transaction(
                    session, settings, p, tid, acct, {c: 0.0 for c in FEATURE_COLUMNS}, mo, pol.evaluate_policy(dec_score), [], now=t0
                )
                return tx

            # Scenario 1: Two simultaneous TX holds -> resolve 1 -> still HELD; resolve 2 -> ACTIVE
            _make_hold("TX_H1", 0.75)
            _make_hold("TX_H2", 0.75)
            session.commit()
            assert mb.review_transaction(session, BankId.AXIS, "TX_H1", confirm_fraud=False, reviewer_id="rev1", as_of_time=t0)["account_status"] == "HELD"
            assert mb.review_transaction(session, BankId.AXIS, "TX_H2", confirm_fraud=False, reviewer_id="rev1", as_of_time=t0)["account_status"] == "ACTIVE"

            # Scenario 2: TX hold + CROSS_BANK_ALERT hold -> mark-genuine leaves account HELD
            _make_hold("TX_H3", 0.75)
            mb.add_hold_reason(session, acct, reason_type="CROSS_BANK_ALERT", target_status=AccountStatus.HELD, source_ref="ALT_99", now=t0)
            session.commit()
            assert mb.review_transaction(session, BankId.AXIS, "TX_H3", confirm_fraud=False, reviewer_id="rev1", as_of_time=t0)["account_status"] == "HELD"
            assert mb.resolve_hold_reasons(session, "AXIS_000020", source_ref="ALT_99", resolved_by="rev1", now=t0) == AccountStatus.ACTIVE
            session.commit()

            # Scenario 3: Confirm-fraud freezes account (`FROZEN`); resolving second TX hold never downgrades FROZEN
            _make_hold("TX_H4_FRAUD", 0.75)
            _make_hold("TX_H5_BENIGN", 0.75)
            session.commit()
            assert mb.review_transaction(session, BankId.AXIS, "TX_H4_FRAUD", confirm_fraud=True, reviewer_id="rev1", as_of_time=t0)["account_status"] == "FROZEN"
            res5 = mb.review_transaction(session, BankId.AXIS, "TX_H5_BENIGN", confirm_fraud=False, reviewer_id="rev1", as_of_time=t0)
            assert res5["account_status"] == "FROZEN"
            assert res5["transaction_status"] == TransactionStatus.REJECTED.value

            # Scenario 4: Adding and resolving CROSS_BANK_ALERT on FROZEN account still keeps FROZEN
            mb.add_hold_reason(session, acct, reason_type="CROSS_BANK_ALERT", target_status=AccountStatus.HELD, source_ref="ALT_100", now=t0)
            session.commit()
            assert mb.resolve_hold_reasons(session, "AXIS_000020", source_ref="ALT_100", resolved_by="rev1", now=t0) == AccountStatus.FROZEN
            session.commit()

            # Scenario 5: New APPROVE TX while FROZEN is REJECTED without debiting balance
            bal_before = float(session.get(Account, "AXIS_000020").balance)
            tx_blocked = _make_hold("TX_AFTER_FREEZE", 0.10)
            session.commit()
            assert tx_blocked.status == TransactionStatus.REJECTED.value
            assert session.get(Account, "AXIS_000020").balance == bal_before


class TestStage4ASTAndImports:
    """
    Verify AST docstring compliance and zero `flwr`/`tenseal` imports across Stage 4 modules.

    Use: Preserves automated static quality enforcement across all Stage 4 code.
    What this class contains: AST walker over `feature_history.py`, `mock_bank.py`, `review.py`, `accounts_alerts.py`.
    Technologies used and why: Python `ast` module.
    Key design and overall design: Enforces 4-part module/class and 5-part function docstrings.
    """

    def test_stage4_ast_compliance(self) -> None:
        """
        Inspect Stage 4 service and router modules for docstrings, clean imports, and zero FL deps.

        Use: Prevents missing docstrings, dead imports, or prohibited dependencies.
        How it works: Walks AST of all four newly added/edited Stage 4 modules.
        Concepts: Static AST contract verification.
        Places used: Stage 4 QA suite.
        Output: Before: Stage 4 Python files. After: verified AST compliance.
        """
        root = Path(__file__).resolve().parents[2]
        targets = (
            root / "backend" / "app" / "services" / "feature_history.py",
            root / "backend" / "app" / "services" / "mock_bank.py",
            root / "backend" / "app" / "routers" / "review.py",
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
