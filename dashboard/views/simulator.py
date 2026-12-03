"""
simulator.py — Tab 2 (Simulator & Replay): Single TX scorer and emerging-ATO replay trace viewer.

What this file does:
    Lets the user submit authenticated `POST /transactions/score` test transactions using a selected
    bank's API key cleanly, trigger step-up customer authorization if returned `STEP_UP_PENDING`,
    and inspect chronological emerging-ATO replay + constructed Scenario A & B traces.

Overall design:
    Uses only legitimate profile-scoped `accounts.csv` samples (never inventing `DEV101_*`
    accounts inside `person1_research_v1` or vice versa) and dispatches via `post_api_json()`.

Elements:
    render_simulator_tab(profile_id, bank_scope, base_url, replay_report) -> None

Final output:
    Streamlit Tab 2 interactive transaction simulator and replay showcase.
"""

from datetime import datetime
from typing import Any, Optional
import uuid

import pandas as pd
import streamlit as st

from dashboard.queries import (
    ALL_BANKS_LABEL,
    VALID_BANKS,
    list_sample_accounts_for_bank,
    post_api_json,
)


def render_simulator_tab(
    profile_id: str,
    bank_scope: str,
    base_url: str,
    replay_report: Optional[dict[str, Any]],
) -> None:
    """
    Render live single-transaction scorer and emerging-ATO replay / cross-bank scenario viewer.

    Use: Supports interactive scoring demos, step-up challenges, and emerging-ATO replay inspection.
    How it works: Lets caller choose sending bank (`X-Bank-Api-Key`), valid sender & receiver
                  accounts for active profile, amount/type/category, submits to FastAPI `/score`,
                  and displays persisted `person3_replay_<profile>.json` timeline + scenarios.
    Concepts: Bank-authenticated API simulation + non-fabricated scenario playback.
    Places used: `dashboard/app.py` Tab 2.
    Output: Before: UI selection & optional replay JSON. After: rendered simulator & replay view.
    """
    st.subheader("Live Transaction Scorer & Scenario Replay")

    active_bank = VALID_BANKS[0] if bank_scope == ALL_BANKS_LABEL else bank_scope
    with st.form("sim_score_form"):
        col1, col2, col3 = st.columns(3)
        chosen_bank = col1.selectbox(
            "Originating Bank (API Key Identity)",
            options=list(VALID_BANKS) if bank_scope == ALL_BANKS_LABEL else [active_bank],
        )
        recv_bank = col2.selectbox("Receiver Bank", options=list(VALID_BANKS), index=1)
        amount = col3.number_input("Amount (INR)", min_value=10.0, max_value=5_000_000.0, value=25000.0, step=500.0)

        sender_opts = list_sample_accounts_for_bank(profile_id, chosen_bank, limit=30)
        recv_opts = list_sample_accounts_for_bank(profile_id, recv_bank, limit=30)

        c4, c5, c6, c7 = st.columns(4)
        sender_id = c4.selectbox("Sender Account", options=sender_opts or [f"{chosen_bank}_000001"])
        receiver_id = c5.selectbox(
            "Receiver Account",
            options=[r for r in (recv_opts or [f"{recv_bank}_000001"]) if r != sender_id],
        )
        tx_type = c6.selectbox("Transaction Type", options=["UPI", "IMPS", "NEFT", "RTGS", "credit_card", "debit_card"])
        mcat = c7.selectbox(
            "Merchant Category",
            options=[
                "p2p_transfer",
                "retail_merchant",
                "utilities_bills",
                "ecommerce",
                "travel_dining",
                "corporate_settlement",
            ],
        )
        submitted = st.form_submit_button("Score via FastAPI (/transactions/score)", type="primary")

    if submitted:
        tx_id = f"UI_SIM_{uuid.uuid4().hex[:10].upper()}"
        payload = {
            "transaction_id": tx_id,
            "timestamp": datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S"),
            "bank_id": chosen_bank,
            "sender_account_id": sender_id,
            "receiver_account_id": receiver_id,
            "amount": float(amount),
            "currency": "INR",
            "transaction_type": tx_type,
            "merchant_category": mcat,
        }
        ok, code, body = post_api_json(
            "/transactions/score",
            payload,
            bank_id=chosen_bank,
            base_url=base_url,
        )
        if ok:
            st.success(
                f"TX `{body['transaction_id']}` -> decision={body['decision']} "
                f"| status={body['transaction_status']} "
                f"| model_score={body['model_output']['fraud_risk_score']:.4f} "
                f"| graph_signal={body['graph_signal']:.2f} "
                f"| privacy_scope={body['privacy_scope']}"
            )
            st.session_state["last_sim_tx"] = body
        else:
            st.error(f"Scoring request failed (HTTP {code}): {body}")

    last_tx = st.session_state.get("last_sim_tx")
    if isinstance(last_tx, dict) and last_tx.get("transaction_status") == "STEP_UP_PENDING":
        st.warning(f"Transaction `{last_tx['transaction_id']}` awaits customer step-up authorization.")
        b_approve, b_deny = st.columns(2)
        if b_approve.button("Authorize Step-Up (Approve)"):
            ok_a, code_a, res_a = post_api_json(
                f"/transactions/{last_tx['transaction_id']}/authorize",
                {"approved": True, "note": "UI simulated customer approval"},
                bank_id=last_tx["origin_bank_id"],
                base_url=base_url,
            )
            if ok_a:
                st.success(f"Authorized -> {res_a}")
                st.session_state["last_sim_tx"] = None
            else:
                st.error(f"HTTP {code_a}: {res_a}")
        if b_deny.button("Deny Step-Up"):
            ok_d, code_d, res_d = post_api_json(
                f"/transactions/{last_tx['transaction_id']}/authorize",
                {"approved": False, "note": "UI simulated customer denial"},
                bank_id=last_tx["origin_bank_id"],
                base_url=base_url,
            )
            if ok_d:
                st.info(f"Denied -> {res_d}")
                st.session_state["last_sim_tx"] = None
            else:
                st.error(f"HTTP {code_d}: {res_d}")

    st.markdown("#### Emerging-ATO Timeline & Constructed Scenarios Replay")
    if replay_report is None:
        st.info(
            f"Run `python -m evaluation.replay_runner --profile {profile_id}` "
            "to inspect the emerging-ATO timeline replay and Scenario A/B traces."
        )
        return

    tr = replay_report.get("timeline_replay", {})
    sc = replay_report.get("constructed_scenarios", {})
    m1, m2, m3 = st.columns(3)
    m1.metric("Timeline Events Scored", f"{tr.get('scored_ok', 0)}/{tr.get('total_events', 0)}")
    m2.metric("Scenario A Alerts Emitted", f"{len(sc.get('scenario_a_fanout', {}).get('alerts_emitted', []))}")
    m3.metric("Scenario B Kotak Alerts", f"{sc.get('scenario_b_mule_chain', {}).get('kotak_alerts_visible', 0)}")

    events = tr.get("events", [])
    if events:
        st.dataframe(pd.DataFrame(events), width="stretch", hide_index=True)
