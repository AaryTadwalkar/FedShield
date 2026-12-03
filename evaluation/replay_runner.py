"""
replay_runner.py — Chronological emerging-ATO replay and multi-bank scenario runner.

What this file does:
    Replays profile handoff emerging-ATO timeline manifests (`emerging_ato_axis_allbanks_v2_replay.json`
    for `federated_demo_dev101` or `stage4_replay_p3.json` for `person1_research_v1`) through
    authenticated FastAPI endpoints (`POST /transactions/score`, `POST /transactions/{id}/authorize`,
    `POST /review/{id}/confirm-fraud`, `POST /review/{id}/mark-genuine`), and executes
    constructed multi-bank fan-out (`CROSS_BANK_FAN_OUT`) and 3-hop mule-chain (`MULE_CHAIN_HOP`)
    scenarios on isolated profile DB state.

Overall design:
    - Advances a chronological cursor through `raw_dataset_dir/transactions.csv` in lockstep with
      sorted replay events so no future history transaction is ever visible before an event scores.
    - Separates handoff timeline replay cleanly from constructed cross-bank graph scenarios via
      distinct `SCN_FAN_*` / `SCN_MULE_*` IDs and synthetic timestamps in a self-contained SQLite DB.

Elements:
    _replay_timeline_events, _run_fanout_and_mule_scenarios
    run_replay_suite, main

Final output:
    `evaluation/results/person3_replay_<profile>.json` + summary dict for dashboard & tests.
"""

import argparse
import csv
from datetime import datetime, timedelta
import json
from pathlib import Path
import tempfile
from typing import Any, Optional, Sequence

from sqlalchemy import delete

from backend.app.config import PROJECT_ROOT, AppSettings, ProfileSpec, get_settings
from backend.app.main import create_app
from db.seed import seed_accounts_for_profile
from shared.asgi_client import ASGITestClient
from shared.db_models import (
    Account,
    AccountHoldReason,
    CrossBankAlert,
    DecisionAction,
    FraudPrediction,
    ReviewerFeedback,
    Transaction,
)
from shared.schemas import LedgerEntryRole, ProfileId, TransactionStatus

KEY_FOR_BANK: dict[str, str] = {
    "Axis": "fedshield-dev-axis-key",
    "HDFC": "fedshield-dev-hdfc-key",
    "ICICI": "fedshield-dev-icici-key",
    "Kotak": "fedshield-dev-kotak-key",
    "SBI": "fedshield-dev-sbi-key",
}


def _select_bank_accounts(profile: ProfileSpec) -> dict[str, list[str]]:
    """
    Load at least 6 deterministic account IDs per bank from `raw_dataset_dir/accounts.csv`.

    Use: Provides genuine profile-valid account IDs for constructed fan-out and mule scenarios.
    How it works: Reads `accounts.csv`, groups `account_id` strings per bank sorted lexicographically.
    Concepts: Profile-scoped synthetic fixture construction without hardcoding IDs.
    Places used: `_run_fanout_and_mule_scenarios()`.
    Output: Before: `ProfileSpec`. After: mapping `{bank_name: [acct_0, ..., acct_5]}`.
    """
    raw_dir = profile.resolve_path(profile.raw_dataset_dir)
    per_bank: dict[str, list[str]] = {b: [] for b in KEY_FOR_BANK}
    with open(raw_dir / "accounts.csv", "r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            bid = row["bank_id"]
            if bid in per_bank and len(per_bank[bid]) < 8:
                per_bank[bid].append(row["account_id"])
    return per_bank


def _reset_and_seed_replay_db(app: Any, settings: AppSettings) -> None:
    """
    Reset operational SQLite tables cleanly and seed accounts for `settings.profile`.

    Use: Ensures repeatable idempotent replay runs without stale primary-key `409` collisions.
    How it works: Deletes operational rows in FK-safe order and invokes `seed_accounts_for_profile`.
    Concepts: Clean-room database initialization before chronological replay.
    Places used: `run_replay_suite()`.
    Output: Before: live FastAPI app state. After: cleanly seeded empty-transaction profile DB.
    """
    with app.state.session_factory() as session:
        for model_cls in (
            ReviewerFeedback,
            DecisionAction,
            FraudPrediction,
            CrossBankAlert,
            AccountHoldReason,
            Transaction,
            Account,
        ):
            session.execute(delete(model_cls))
        session.commit()
        seed_accounts_for_profile(session, settings.profile)
        session.commit()


def _commit_prior_history_chunk(
    app: Any,
    settings: AppSettings,
    chunk: list[dict[str, str]],
) -> int:
    """
    Insert a batch of strictly causal historical `ORIGINATED` rows directly as warm-up context.

    Use: Primes lockstep prior history up to the next chronological replay event without scoring calls.
    How it works: Maps raw CSV dicts to `Transaction` (`is_warmup=True`, `ORIGINATED`) in batches.
    Concepts: Causal lockstep history advancement preventing future leakage during sparse replay.
    Places used: `_replay_timeline_events()`.
    Output: Before: CSV rows strictly preceding next replay event. After: inserted row count.
    """
    if not chunk:
        return 0
    mappings = [
        {
            "transaction_id": r["transaction_id"],
            "timestamp": datetime.fromisoformat(r["timestamp"]),
            "origin_bank_id": r["bank_id"],
            "ledger_bank_id": r["bank_id"],
            "entry_role": LedgerEntryRole.ORIGINATED.value,
            "sender_account_id": r["sender_account_id"],
            "receiver_account_id": r["receiver_account_id"],
            "amount": float(r["amount"]),
            "currency": r["currency"],
            "transaction_type": r["transaction_type"],
            "merchant_category": r["merchant_category"],
            "status": TransactionStatus.COMPLETED.value,
            "request_payload_hash": None,
            "is_warmup": True,
            "profile_id": settings.profile.profile_id.value,
            "dataset_version": settings.profile.dataset_version,
            "expires_at": None,
        }
        for r in chunk
    ]
    with app.state.session_factory() as session:
        session.bulk_insert_mappings(Transaction, mappings)
        session.commit()
    return len(mappings)


def _replay_timeline_events(
    app: Any,
    client: ASGITestClient,
    settings: AppSettings,
    *,
    max_events: int = 0,
) -> dict[str, Any]:
    """
    Execute chronological emerging-ATO timeline replay over authenticated HTTP routes.

    Use: Exercises scoring and analyst/customer follow-ups across documented T1/Val episodes.
    How it works: Sorts replay events and raw CSV rows by `(timestamp, transaction_id)`, inserts
                  strictly prior CSV rows up to each event before posting `POST /transactions/score`,
                  then triggers `/authorize` (`STEP_UP_PENDING`) or `/review/*` (`HELD`) workflows.
    Concepts: Zero-leakage lockstep event replay + lifecycle state-machine walkthrough.
    Places used: `run_replay_suite()`.
    Output: Before: seeded app + client. After: structured replay trace summary dict.
    """
    profile = settings.profile
    replay_path = profile.resolve_path(profile.replay_file)
    events: list[dict[str, Any]] = json.loads(replay_path.read_text(encoding="utf-8"))
    events.sort(key=lambda e: (e["transaction"]["timestamp"], e["transaction"]["transaction_id"]))
    if max_events > 0:
        events = events[:max_events]

    replay_tids = {e["transaction"]["transaction_id"] for e in events}
    raw_dir = profile.resolve_path(profile.raw_dataset_dir)
    raw_rows: list[dict[str, str]] = []
    max_replay_ts = max(e["transaction"]["timestamp"] for e in events) if events else ""
    with open(raw_dir / "transactions.csv", "r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            if row["transaction_id"] not in replay_tids and row["timestamp"] <= max_replay_ts:
                raw_rows.append(row)
    raw_rows.sort(key=lambda r: (r["timestamp"], r["transaction_id"]))

    raw_idx = 0
    raw_len = len(raw_rows)
    warmup_loaded = 0
    scored_ok = 0
    workflow_actions = 0
    events_log: list[dict[str, Any]] = []

    for evt in events:
        tx = evt["transaction"]
        evt_ts = tx["timestamp"]
        evt_tid = tx["transaction_id"]
        bank = tx["bank_id"]

        chunk: list[dict[str, str]] = []
        while raw_idx < raw_len:
            cand = raw_rows[raw_idx]
            cand_ts = cand["timestamp"]
            if profile.timestamp_tie_mode == "strict_lt":
                is_prior = cand_ts < evt_ts
            else:
                is_prior = (cand_ts, cand["transaction_id"]) < (evt_ts, evt_tid)
            if not is_prior:
                break
            chunk.append(cand)
            raw_idx += 1
        warmup_loaded += _commit_prior_history_chunk(app, settings, chunk)

        resp = client.post(
            "/transactions/score",
            headers={"X-Bank-Api-Key": KEY_FOR_BANK[bank]},
            json={
                "transaction_id": evt_tid,
                "timestamp": evt_ts,
                "bank_id": bank,
                "sender_account_id": tx["sender_account_id"],
                "receiver_account_id": tx["receiver_account_id"],
                "amount": float(tx["amount"]),
                "currency": tx.get("currency", "INR"),
                "transaction_type": tx["transaction_type"],
                "merchant_category": tx["merchant_category"],
            },
        )
        followup: Optional[str] = None
        if resp.status_code == 200:
            scored_ok += 1
            body = resp.json()
            tx_status = body["transaction_status"]
            expected_step = str(evt.get("demo_metadata", {}).get("expected_workflow_step", ""))
            gt_label = int(evt.get("demo_metadata", {}).get("ground_truth_label", 0))

            if tx_status == TransactionStatus.STEP_UP_PENDING.value:
                auth_resp = client.post(
                    f"/transactions/{evt_tid}/authorize",
                    headers={"X-Bank-Api-Key": KEY_FOR_BANK[bank]},
                    json={"approved": gt_label == 0, "note": f"replay:{expected_step}"},
                )
                if auth_resp.status_code == 200:
                    followup = f"authorize->{auth_resp.json()['transaction_status']}"
                    workflow_actions += 1
            elif tx_status == TransactionStatus.HELD.value:
                if "reject_false_positive" in expected_step or gt_label == 0:
                    rev_resp = client.post(
                        f"/review/{evt_tid}/mark-genuine",
                        headers={"X-Bank-Api-Key": KEY_FOR_BANK[bank]},
                        json={"reviewer_id": "replay_analyst", "notes": expected_step},
                    )
                else:
                    rev_resp = client.post(
                        f"/review/{evt_tid}/confirm-fraud",
                        headers={"X-Bank-Api-Key": KEY_FOR_BANK[bank]},
                        json={"reviewer_id": "replay_analyst", "notes": expected_step},
                    )
                if rev_resp.status_code == 200:
                    followup = f"review->{rev_resp.json()['transaction_status']}"
                    workflow_actions += 1

            events_log.append(
                {
                    "replay_index": evt.get("replay_index"),
                    "transaction_id": evt_tid,
                    "event_category": evt.get("event_category"),
                    "http_status": 200,
                    "fraud_risk_score": body["model_output"]["fraud_risk_score"],
                    "decision": body["decision"],
                    "initial_status": tx_status,
                    "followup": followup,
                }
            )
        else:
            events_log.append(
                {
                    "replay_index": evt.get("replay_index"),
                    "transaction_id": evt_tid,
                    "event_category": evt.get("event_category"),
                    "http_status": resp.status_code,
                    "detail": resp.text,
                }
            )

    return {
        "total_events": len(events),
        "scored_ok": scored_ok,
        "warmup_history_primed": warmup_loaded,
        "workflow_followups_executed": workflow_actions,
        "events": events_log,
    }


def _run_fanout_and_mule_scenarios(
    app: Any,
    client: ASGITestClient,
    settings: AppSettings,
) -> dict[str, Any]:
    """
    Run constructed Scenario A (`CROSS_BANK_FAN_OUT`) and Scenario B (3-hop `MULE_CHAIN_HOP`).

    Use: Verifies cross-bank privacy-preserving alert generation, redaction, mule hold, and resolution.
    How it works: Picks genuine accounts per bank, tops up balances cleanly in SQLite so NSF never
                  blocks scenarios, sends Scenario A (Axis -> HDFC, ICICI, SBI) triggering alerts,
                  resolves one alert, then sends Scenario B (Axis -> HDFC -> ICICI -> Kotak at
                  >= 80% retained amount) verifying `MULE_CHAIN_HOP` + `target_hold` activation.
    Concepts: End-to-end decentralized alert-relay and multi-hop mule chain demonstration.
    Places used: `run_replay_suite()`, Stage 6 replay tests.
    Output: Before: seeded app + client. After: dict validating Scenario A and Scenario B states.
    """
    accts = _select_bank_accounts(settings.profile)
    base_ts = datetime.utcnow().replace(microsecond=0) - timedelta(seconds=120)

    # Ensure scenario accounts have ample balance cleanly for deterministic multi-hop chains
    with app.state.session_factory() as db:
        scenario_ids = [
            accts["Axis"][0],
            accts["Axis"][1],
            accts["HDFC"][0],
            accts["HDFC"][1],
            accts["ICICI"][0],
            accts["ICICI"][1],
            accts["ICICI"][2],
            accts["Kotak"][0],
            accts["SBI"][0],
            accts["SBI"][1],
        ]
        for aid in scenario_ids:
            acct = db.get(Account, aid)
            if acct is not None:
                acct.balance = max(float(acct.balance), 2_000_000.0)
                acct.status = "ACTIVE"
        db.commit()

    # Scenario A: Axis sender -> HDFC, ICICI, SBI within 60s totaling >= 10,000 INR
    fan_legs = [
        ("SCN_FAN_1", 0, "Axis", accts["Axis"][0], accts["HDFC"][0], 22_000.0),
        ("SCN_FAN_2", 20, "Axis", accts["Axis"][0], accts["ICICI"][0], 24_000.0),
        ("SCN_FAN_3", 40, "Axis", accts["Axis"][0], accts["SBI"][0], 26_000.0),
    ]
    fan_responses: list[dict[str, Any]] = []
    for tid, offset_s, bank, snd, rcv, amt in fan_legs:
        resp = client.post(
            "/transactions/score",
            headers={"X-Bank-Api-Key": KEY_FOR_BANK[bank]},
            json={
                "transaction_id": tid,
                "timestamp": (base_ts + timedelta(seconds=offset_s)).strftime("%Y-%m-%d %H:%M:%S"),
                "bank_id": bank,
                "sender_account_id": snd,
                "receiver_account_id": rcv,
                "amount": amt,
                "currency": "INR",
                "transaction_type": "IMPS",
                "merchant_category": "p2p_transfer",
            },
        )
        assert resp.status_code == 200, resp.text
        fan_responses.append(resp.json())

    hdfc_alerts = client.get("/alerts", headers={"X-Bank-Api-Key": KEY_FOR_BANK["HDFC"]}).json()
    resolved_alert_id = hdfc_alerts[0]["alert_id"] if hdfc_alerts else None
    resolve_status = None
    if resolved_alert_id:
        res_resp = client.post(
            f"/alerts/{resolved_alert_id}/resolve",
            headers={"X-Bank-Api-Key": KEY_FOR_BANK["HDFC"]},
            json={
                "resolved_by": "replay_hdfc_ops",
                "confirm_fraud": False,
                "note": "Scenario A cleared.",
            },
        )
        assert res_resp.status_code == 200, res_resp.text
        resolve_status = res_resp.json()["status"]

    # Scenario B: Axis fan-out seeds hop=1 alert at HDFC[1], chaining HDFC[1] -> ICICI[1] -> Kotak[0]
    mule_ts = base_ts + timedelta(seconds=60)
    mule_legs = [
        ("SCN_MULE_SEED1", 0, "Axis", accts["Axis"][1], accts["ICICI"][2], 12_000.0),
        ("SCN_MULE_SEED2", 5, "Axis", accts["Axis"][1], accts["SBI"][1], 12_000.0),
        ("SCN_MULE_1", 10, "Axis", accts["Axis"][1], accts["HDFC"][1], 100_000.0),
        ("SCN_MULE_2", 25, "HDFC", accts["HDFC"][1], accts["ICICI"][1], 88_000.0),
        ("SCN_MULE_3", 40, "ICICI", accts["ICICI"][1], accts["Kotak"][0], 82_000.0),
    ]
    mule_responses: list[dict[str, Any]] = []
    for tid, offset_s, bank, snd, rcv, amt in mule_legs:
        resp = client.post(
            "/transactions/score",
            headers={"X-Bank-Api-Key": KEY_FOR_BANK[bank]},
            json={
                "transaction_id": tid,
                "timestamp": (mule_ts + timedelta(seconds=offset_s)).strftime("%Y-%m-%d %H:%M:%S"),
                "bank_id": bank,
                "sender_account_id": snd,
                "receiver_account_id": rcv,
                "amount": amt,
                "currency": "INR",
                "transaction_type": "NEFT",
                "merchant_category": "p2p_transfer",
            },
        )
        assert resp.status_code == 200, resp.text
        mule_responses.append(resp.json())

    kotak_alerts = client.get("/alerts", headers={"X-Bank-Api-Key": KEY_FOR_BANK["Kotak"]}).json()
    icici_alerts = client.get("/alerts", headers={"X-Bank-Api-Key": KEY_FOR_BANK["ICICI"]}).json()

    return {
        "scenario_a_fanout": {
            "trigger_indicators": fan_responses[-1]["observed_indicators"],
            "alerts_emitted": fan_responses[-1]["cross_bank_alerts_emitted"],
            "hdfc_alerts_received": len(hdfc_alerts),
            "resolved_alert_id": resolved_alert_id,
            "resolved_status": resolve_status,
        },
        "scenario_b_mule_chain": {
            "hop1_indicators": mule_responses[2]["observed_indicators"],
            "hop2_indicators": mule_responses[3]["observed_indicators"],
            "hop3_indicators": mule_responses[4]["observed_indicators"],
            "hop3_alerts_emitted": mule_responses[4]["cross_bank_alerts_emitted"],
            "icici_alerts_visible": len(icici_alerts),
            "kotak_alerts_visible": len(kotak_alerts),
            "kotak_target_accounts": kotak_alerts[0]["target_account_ids"] if kotak_alerts else [],
        },
    }


def run_replay_suite(
    profile_id: str | ProfileId = ProfileId.FEDERATED_DEMO_DEV101,
    *,
    max_events: int = 0,
    db_path: Optional[str] = None,
    output_path: Optional[Path] = None,
) -> dict[str, Any]:
    """
    Execute emerging-ATO handoff replay plus cross-bank Scenario A & B end-to-end.

    Use: Should-Have verification runner driving real API routes over an isolated profile SQLite DB.
    How it works: Creates an isolated temp SQLite file unless `--db-path` is given, boots FastAPI
                  with `M3` (`bank_local_alert_relay`), runs timeline events then Scenarios A/B,
                  writes JSON output under `evaluation/results/`, and cleans up temp DB handles.
    Concepts: Reproducible operational demo & regression trace generation.
    Places used: CLI `python -m evaluation.replay_runner`, Stage 6 tests.
    Output: Before: profile selection & options. After: replay report JSON dictionary.
    """
    tmp_ctx = None
    if db_path is None:
        tmp_ctx = tempfile.TemporaryDirectory(prefix="fedshield_replay_")
        resolved_db = str(Path(tmp_ctx.name) / "replay.db")
    else:
        resolved_db = db_path

    settings = get_settings(profile_override=profile_id, db_path_override=resolved_db)
    app = create_app(settings=settings, auto_load_model=True)
    try:
        _reset_and_seed_replay_db(app, settings)
        with ASGITestClient(app) as client:
            timeline_res = _replay_timeline_events(app, client, settings, max_events=max_events)
            scenarios_res = _run_fanout_and_mule_scenarios(app, client, settings)
    finally:
        app.state.engine.dispose()
        if tmp_ctx is not None:
            tmp_ctx.cleanup()

    report = {
        "report_version": "person3_replay_v1",
        "generated_at_utc": datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S"),
        "profile_id": settings.profile.profile_id.value,
        "model_version": settings.profile.model_version,
        "dataset_version": settings.profile.dataset_version,
        "privacy_scope": settings.privacy_scope.value,
        "timeline_replay": timeline_res,
        "constructed_scenarios": scenarios_res,
    }
    out_file = output_path or (
        PROJECT_ROOT / "evaluation" / "results" / f"person3_replay_{settings.profile.profile_id.value}.json"
    )
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main(argv: Optional[Sequence[str]] = None) -> None:
    """
    CLI entry point for emerging-ATO timeline replay and cross-bank graph scenarios.

    Use: Invoked via `python -m evaluation.replay_runner --profile <profile_id>`.
    How it works: Parses CLI flags, invokes `run_replay_suite()`, and prints concise counts.
    Concepts: Interactive operational smoke and scenario verification CLI.
    Places used: Operator workflow, Stage 6 & 7 demo seeding.
    Output: Before: CLI flags. After: JSON trace saved + printed verification counts.
    """
    parser = argparse.ArgumentParser(description="FedShield Person 3 Replay & Scenario Runner")
    parser.add_argument(
        "--profile",
        type=str,
        default=ProfileId.FEDERATED_DEMO_DEV101.value,
        choices=[p.value for p in ProfileId],
    )
    parser.add_argument("--max-events", type=int, default=0)
    parser.add_argument("--db-path", type=str, default=None)
    parser.add_argument("--output", type=str, default=None)
    args = parser.parse_args(list(argv) if argv is not None else None)

    out_p = Path(args.output) if args.output else None
    res = run_replay_suite(
        profile_id=args.profile,
        max_events=args.max_events,
        db_path=args.db_path,
        output_path=out_p,
    )
    tr = res["timeline_replay"]
    sc_a = res["constructed_scenarios"]["scenario_a_fanout"]
    sc_b = res["constructed_scenarios"]["scenario_b_mule_chain"]
    print(
        f"[OK] Replay complete profile={res['profile_id']} "
        f"timeline_ok={tr['scored_ok']}/{tr['total_events']} "
        f"fanout_alerts={len(sc_a['alerts_emitted'])} mule_kotak_alerts={sc_b['kotak_alerts_visible']}"
    )


if __name__ == "__main__":
    main()
