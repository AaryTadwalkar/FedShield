"""
alerts_graph.py — Tab 4 (Cross-Bank Alerts & Graph): Redacted alerts, resolution, and Plotly graph.

What this file does:
    Renders bank-scoped `CrossBankAlert` tokens (bucketed `alert_floor_inr`, owned
    `target_account_ids`, opaque `correlation_token_id`, zero `trigger_transaction_id`),
    provides authenticated alert resolution (`POST /alerts/{id}/resolve`), and renders an
    interactive Plotly NetworkX topology colored by privacy scope (`BANK_LOCAL` vs.
    `NON_PRIVATE_CENTRALIZED_SIMULATION`).

Overall design:
    Uses `build_alert_graph_data()` strictly over redacted alert tokens rather than cross-bank
    raw transaction queries, preserving privacy isolation in both UI table and graph rendering.

Elements:
    render_alerts_graph_tab(profile_id, bank_scope, base_url) -> None

Final output:
    Streamlit Tab 4 cross-bank alert & relay graph explorer.
"""

from typing import Any

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from dashboard.queries import (
    ALL_BANKS_LABEL,
    build_alert_graph_data,
    fetch_bank_alerts,
    post_api_json,
)


def _render_plotly_alert_graph(graph_data: dict[str, Any]) -> go.Figure:
    """
    Build an interactive Plotly topology figure from `build_alert_graph_data()` nodes and edges.

    Use: Visualizes cross-bank fan-out and mule relay hops without external raw TX access.
    How it works: Maps edge coordinates and node positions into Plotly Scatter traces color-coded
                  by node type (Bank vs. Target Account) with clear edge hover summaries.
    Concepts: Privacy-scoped graph visualization (`Stretch` capability).
    Places used: `render_alerts_graph_tab()`.
    Output: Before: `{nodes, edges, has_centralized_sim}` dict. After: Plotly `go.Figure`.
    """
    node_pos = {n["id"]: (n["x"], n["y"]) for n in graph_data["nodes"]}
    edge_x: list[float | None] = []
    edge_y: list[float | None] = []
    for e in graph_data["edges"]:
        x0, y0 = node_pos[e["from"]]
        x1, y1 = node_pos[e["to"]]
        edge_x.extend([x0, x1, None])
        edge_y.extend([y0, y1, None])

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=edge_x,
            y=edge_y,
            mode="lines",
            line={"width": 1.6, "color": "#888888"},
            hoverinfo="none",
            name="Alert Links",
        )
    )

    for kind, color, size, title in (
        ("bank", "#1f77b4", 22, "Partner Bank"),
        ("flagged_target_account", "#d62728", 13, "Alerted Target Account"),
    ):
        subset = [n for n in graph_data["nodes"] if n["kind"] == kind]
        if subset:
            fig.add_trace(
                go.Scatter(
                    x=[n["x"] for n in subset],
                    y=[n["y"] for n in subset],
                    mode="markers+text",
                    text=[n["label"] for n in subset],
                    textposition="top center",
                    marker={"size": size, "color": color},
                    name=title,
                )
            )

    fig.update_layout(
        title="Cross-Bank Alert & Target Relay Graph (Redacted Token Topology)",
        showlegend=True,
        margin={"l": 10, "r": 10, "t": 40, "b": 10},
        xaxis={"showgrid": False, "zeroline": False, "showticklabels": False},
        yaxis={"showgrid": False, "zeroline": False, "showticklabels": False},
        height=420,
    )
    return fig


def render_alerts_graph_tab(
    profile_id: str,
    bank_scope: str,
    base_url: str,
) -> None:
    """
    Render bank-scoped Cross-Bank Alerts table, resolution controls, and topology graph.

    Use: Primary cross-bank visibility and target-bank hold remediation pane.
    How it works: Fetches redacted alerts via `fetch_bank_alerts`, warns prominently if any row
                  carries `NON_PRIVATE_CENTRALIZED_SIMULATION`, plots NetworkX graph via Plotly,
                  and submits target-bank `/alerts/{id}/resolve` actions.
    Concepts: Inter-bank alert minimization, redaction, and safe hold clearance.
    Places used: `dashboard/app.py` Tab 4.
    Output: Before: active profile & bank filter. After: rendered alerts UI and actions.
    """
    st.subheader("Cross-Bank Alerts & Decentralized Relay Graph")
    status_opt = st.selectbox("Alert Status Filter", options=["ALL", "ACTIVE", "RESOLVED_FALSE_POSITIVE", "RESOLVED_CONFIRMED_FRAUD", "EXPIRED"])
    alerts = fetch_bank_alerts(profile_id, bank_scope=bank_scope, status_filter=status_opt)

    if not alerts:
        st.info("No cross-bank alerts recorded in this profile/filter yet.")
        return

    graph_data = build_alert_graph_data(alerts)
    if graph_data["has_centralized_sim"]:
        st.warning(
            "NON_PRIVATE_CENTRALIZED_SIMULATION alerts present — centralized graph simulation "
            "edges must NEVER be presented as privacy-preserving federated computation."
        )
    else:
        st.caption(
            f"Scope: `BANK_LOCAL` | Showing {len(alerts)} minimized alert token(s) "
            "(`trigger_transaction_id` omitted; quantized `alert_floor_inr` only)."
        )

    st.plotly_chart(_render_plotly_alert_graph(graph_data), width="stretch")

    df_al = pd.DataFrame(alerts)
    df_al["target_account_ids"] = df_al["target_account_ids"].apply(lambda x: ", ".join(x))
    st.dataframe(
        df_al[
            [
                "alert_id",
                "pattern_type",
                "source_bank",
                "target_bank",
                "target_account_ids",
                "hop_index",
                "alert_floor_inr",
                "severity",
                "status",
                "privacy_scope",
                "issued_at",
                "expires_at",
            ]
        ],
        width="stretch",
        hide_index=True,
    )

    active_alerts = [a for a in alerts if a["status"] == "ACTIVE"]
    if active_alerts:
        st.markdown("#### Resolve Active Alert (Target Bank Only)")
        sel_aid = st.selectbox("Active Alert ID", options=[a["alert_id"] for a in active_alerts])
        chosen = next(a for a in active_alerts if a["alert_id"] == sel_aid)
        resolver = st.text_input("Resolver Operator ID", value=f"{chosen['target_bank'].lower()}_alerts_ops")
        res_note = st.text_input("Resolution Note", value="Verified with recipient branch.")
        col_fp, col_cf = st.columns(2)
        if col_fp.button("Resolve as False Positive"):
            ok, sc, body = post_api_json(
                f"/alerts/{sel_aid}/resolve",
                {"resolved_by": resolver, "confirm_fraud": False, "note": res_note},
                bank_id=bank_scope if bank_scope != ALL_BANKS_LABEL else chosen["target_bank"],
                base_url=base_url,
            )
            st.success(f"Resolved -> {body}") if ok else st.error(f"HTTP {sc}: {body}")
        if col_cf.button("Confirm Fraud & Escalate Frozen Hold"):
            ok, sc, body = post_api_json(
                f"/alerts/{sel_aid}/resolve",
                {"resolved_by": resolver, "confirm_fraud": True, "note": res_note},
                bank_id=bank_scope if bank_scope != ALL_BANKS_LABEL else chosen["target_bank"],
                base_url=base_url,
            )
            st.error(f"Escalated Fraud -> {body}") if ok else st.error(f"HTTP {sc}: {body}")
