"""
investigation.py — Tab 3 (Investigation & Review Queue): Bank-isolated triage and hold inspection.

What this file does:
    Presents pending `HELD` transactions within the selected bank silo (or all banks in Demo mode),
    displays calibrated model score vs. policy combined risk score, graph indicators, and owned
    sender account status/hold reasons, and dispatches `Confirm Fraud` or `Mark Genuine` actions
    through authenticated FastAPI routes.

Overall design:
    Respects single-bank isolation cleanly (`fetch_account_holds` blocks foreign account queries)
    and refreshes view state after every analyst review mutation.

Elements:
    render_investigation_tab(profile_id, bank_scope, base_url) -> None

Final output:
    Streamlit Tab 3 analyst investigation and disposition interface.
"""

from typing import Any

import pandas as pd
import streamlit as st

from dashboard.queries import (
    ALL_BANKS_LABEL,
    fetch_account_holds,
    fetch_recent_transactions,
    post_api_json,
)


def render_investigation_tab(
    profile_id: str,
    bank_scope: str,
    base_url: str,
) -> None:
    """
    Render pending `HELD` transaction triage queue, sender account holds, and review actions.

    Use: Should-Have human-in-the-loop analyst workspace backed by FastAPI `/review/*`.
    How it works: Queries `status=HELD` transactions for `bank_scope`, displays score decomposition
                  plus `AccountHoldReason` list, and posts analyst review confirmations/clearances.
    Concepts: `FROZEN > HELD > ACTIVE` preservation and bank-owned analyst isolation.
    Places used: `dashboard/app.py` Tab 3.
    Output: Before: DB queue + UI context. After: rendered investigation panel + API actions.
    """
    st.subheader("Held Transaction Investigation & Review Queue")
    held_rows = fetch_recent_transactions(
        profile_id, bank_scope=bank_scope, status_filter="HELD", limit=100
    )

    if not held_rows:
        st.success("No `HELD` transactions currently pending analyst review in this scope.")
        return

    df_held = pd.DataFrame(held_rows)
    st.dataframe(
        df_held[
            [
                "transaction_id",
                "timestamp",
                "origin_bank_id",
                "sender_account_id",
                "receiver_account_id",
                "amount",
                "fraud_risk_score",
                "graph_signal",
                "risk_score",
                "decision",
            ]
        ],
        width="stretch",
        hide_index=True,
    )

    selected_tid = st.selectbox("Select HELD Transaction to Investigate", options=df_held["transaction_id"].tolist())
    row: dict[str, Any] = next(r for r in held_rows if r["transaction_id"] == selected_tid)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Originating Bank", row["origin_bank_id"])
    c2.metric("Model Score", f"{row['fraud_risk_score']:.4f}" if row["fraud_risk_score"] is not None else "N/A")
    c3.metric("Graph Signal", f"{row['graph_signal']:.2f}")
    c4.metric("Combined Risk", f"{row['risk_score']:.4f}" if row["risk_score"] is not None else "N/A")

    st.write("**Observed Indicators:**", row["observed_indicators"] or ["None"])

    acct_info = fetch_account_holds(
        profile_id,
        row["sender_account_id"],
        bank_scope=bank_scope if bank_scope != ALL_BANKS_LABEL else row["origin_bank_id"],
    )
    if acct_info is not None:
        st.markdown(
            f"**Sender Account:** `{acct_info['account_id']}` | Status: `{acct_info['status']}` "
            f"| Balance: `INR {acct_info['balance']:,.2f}` | Active Holds: `{acct_info['active_holds']}`"
        )

    reviewer_id = st.text_input("Analyst ID", value=f"{row['origin_bank_id'].lower()}_analyst_01")
    notes = st.text_input("Analyst Disposition Note", value="Reviewed behavioral & local graph trace.")

    b1, b2 = st.columns(2)
    if b1.button("Confirm Fraud (Reject TX & Freeze Account)", type="primary"):
        ok, sc, body = post_api_json(
            f"/review/{selected_tid}/confirm-fraud",
            {"reviewer_id": reviewer_id, "notes": notes},
            bank_id=row["origin_bank_id"],
            base_url=base_url,
        )
        if ok:
            st.error(f"Confirmed Fraud -> {body}")
        else:
            st.error(f"HTTP {sc}: {body}")

    if b2.button("Mark Genuine (Clear TX Hold & Settle if Active)"):
        ok, sc, body = post_api_json(
            f"/review/{selected_tid}/mark-genuine",
            {"reviewer_id": reviewer_id, "notes": notes},
            bank_id=row["origin_bank_id"],
            base_url=base_url,
        )
        if ok:
            st.success(f"Marked Genuine -> {body}")
        else:
            st.error(f"HTTP {sc}: {body}")
