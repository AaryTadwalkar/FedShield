"""
overview.py — Tab 1 (Overview): KPIs, M1–M4 ablations, accounting, and per-bank/pattern visuals.

What this file does:
    Renders the executive operational overview and evaluation scorecard for the active profile
    and bank filter: live DB transaction counts, `M1`–`M4` ablation table, mutually exclusive
    accounting + dual coverage (`unique_scoring_coverage`, `operational_processing_coverage`),
    per-bank Precision/Recall/FPR bar charts, 6-pattern recall breakdown, and latency/RSS telemetry.

Overall design:
    Separates live DB counters from offline `person3_live_eval_<profile>.json` statistics,
    badges `M4_POLICY_CENTRALIZED_GRAPH_SIM` explicitly as `NON_PRIVATE_CENTRALIZED_SIMULATION`,
    and keeps model ranking (`AUPRC`/`ROC-AUC`) distinct from `0.40/0.70/0.90` policy actions.

Elements:
    render_overview_tab(profile_id, bank_scope, live_report) -> None

Final output:
    Streamlit Tab 1 dashboard view with interactive Plotly charts.
"""

from typing import Any, Optional

import pandas as pd
import plotly.express as px
import streamlit as st

from dashboard.queries import fetch_overview_counts, fetch_recent_transactions


def render_overview_tab(
    profile_id: str,
    bank_scope: str,
    live_report: Optional[dict[str, Any]],
) -> None:
    """
    Render Overview KPI cards, `M1`–`M4` comparison, dual coverage, and per-bank/pattern plots.

    Use: Primary Must-Have observability pane summarizing model & policy behavior cleanly.
    How it works: Fetches bank-scoped DB counters (`fetch_overview_counts`), renders KPI row,
                  displays `live_report` ablations (`M1`..`M4`), renders Plotly charts for
                  per-bank FPR/recall and 6-pattern recall, and surfaces recent transactions.
    Concepts: Non-conflated evaluation + operational decision observability.
    Places used: `dashboard/app.py` Tab 1.
    Output: Before: active profile, bank scope, optional live JSON report. After: rendered Streamlit UI.
    """
    st.subheader("System & Live Evaluation Overview")
    counts = fetch_overview_counts(profile_id, bank_scope=bank_scope)

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Live Scored TXs", f"{counts['eval_scored']:,}")
    c2.metric("Warm-up History Rows", f"{counts['warmup_loaded']:,}")
    c3.metric("Held Queue", f"{counts['held_transactions']:,}")
    c4.metric("Step-Up Pending", f"{counts['step_up_pending']:,}")
    c5.metric("Active Cross-Bank Alerts", f"{counts['active_alerts']:,}")

    if live_report is None:
        st.info(
            f"No `evaluation/results/person3_live_eval_{profile_id}.json` artifact found yet. "
            "Run `python -m evaluation.live_eval --profile "
            f"{profile_id}` to populate full Tier 1–3 benchmarks and ablations."
        )
    else:
        acct = live_report["accounting"]
        lat = live_report["latency_ms"]
        parity = live_report["offline_parity_check"]

        st.markdown("#### Mutually Exclusive Accounting & Dual Coverage")
        a1, a2, a3, a4, a5 = st.columns(5)
        a1.metric("Unique Scoring Coverage", f"{acct['unique_scoring_coverage'] * 100:.2f}%")
        a2.metric("Operational Coverage", f"{acct['operational_processing_coverage'] * 100:.2f}%")
        a3.metric("Median Latency", f"{lat['median_ms']:.2f} ms")
        a4.metric("P95 Latency", f"{lat['p95_ms']:.2f} ms")
        a5.metric("Peak Process RSS", f"{live_report.get('peak_rss_mb', 0.0):.1f} MB")

        st.caption(
            f"Split `{live_report['evaluation_split']}` ({live_report['evaluated_row_count']:,} / "
            f"{live_report['full_split_row_count']:,} rows; excluded splits: "
            f"{', '.join(live_report.get('excluded_splits', [])) or 'None'}) | "
            f"Offline Parquet max diff = `{parity.get('max_abs_diff', 0.0):.2e}` "
            f"({'PASSED' if parity.get('passed') else 'CHECK'}) | "
            f"Scored unique = {acct['scored_unique']:,}, Replays = {acct['valid_idempotent_replay']:,}, "
            f"422 Rejections = {acct['rejected_schema_or_contract']:,} "
            f"({acct.get('rejection_subcategories', {})})"
        )

        st.markdown("#### Standardized M1–M4 Ablation Matrix")
        ab_rows: list[dict[str, Any]] = []
        for mode_name, mdata in live_report.get("ablations", {}).items():
            ov = mdata.get("overall", {})
            is_non_priv = bool(mdata.get("non_private_simulation"))
            badge = "NON-PRIVATE SIMULATION" if is_non_priv else "BANK-LOCAL PRIVATE"
            ab_rows.append(
                {
                    "Ablation Mode": mode_name,
                    "Privacy Tag": badge,
                    "AUPRC": round(float(ov.get("average_precision", 0.0)), 4),
                    "ROC-AUC": round(float(ov.get("roc_auc", 0.0)), 4),
                    "Recall": round(float(ov.get("recall", 0.0)), 4),
                    "FPR": round(float(ov.get("fpr", 0.0)), 4),
                    "Known Recall": round(float(ov.get("known_pattern_retention_recall", 0.0)), 4),
                    "Emerging ATO (Recip)": round(float(ov.get("emerging_pattern_transfer_recall", 0.0)), 4),
                    "Protected INR": round(float(ov.get("protected_amount_inr", 0.0)), 2),
                    "Friction INR": round(float(ov.get("friction_amount_inr", 0.0)), 2),
                }
            )
        if ab_rows:
            st.dataframe(pd.DataFrame(ab_rows), width="stretch", hide_index=True)

        headline_mode = live_report.get("headline_benchmark_mode", "M3_POLICY_BANK_LOCAL_GRAPH")
        hdata = live_report.get("ablations", {}).get(headline_mode, {})
        col_left, col_right = st.columns(2)
        with col_left:
            per_bank = hdata.get("per_bank", {})
            if per_bank:
                bdf = pd.DataFrame(
                    [
                        {
                            "Bank": b,
                            "Recall": float(v.get("recall", 0.0)),
                            "FPR": float(v.get("fpr", 0.0)),
                            "AUPRC": float(v.get("average_precision", 0.0)),
                        }
                        for b, v in per_bank.items()
                    ]
                )
                fig_b = px.bar(
                    bdf,
                    x="Bank",
                    y=["Recall", "AUPRC", "FPR"],
                    barmode="group",
                    title=f"Per-Bank Metrics ({headline_mode})",
                )
                st.plotly_chart(fig_b, width="stretch")

        with col_right:
            per_pat = hdata.get("per_pattern", {})
            if per_pat:
                pdf = pd.DataFrame(
                    [
                        {
                            "Pattern": pat,
                            "Recall": float(v.get("recall", 0.0)),
                            "Detected": int(v.get("detected", 0)),
                            "Total": int(v.get("count", 0)),
                        }
                        for pat, v in per_pat.items()
                    ]
                )
                fig_p = px.bar(
                    pdf,
                    x="Pattern",
                    y="Recall",
                    text="Detected",
                    title=f"6-Pattern Fraud Recall ({headline_mode})",
                )
                st.plotly_chart(fig_p, width="stretch")

    st.markdown("#### Recent Scored Transactions")
    recent = fetch_recent_transactions(profile_id, bank_scope=bank_scope, limit=25)
    if recent:
        st.dataframe(
            pd.DataFrame(recent)[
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
                    "status",
                ]
            ],
            width="stretch",
            hide_index=True,
        )
    else:
        st.caption("No scored non-warmup transactions recorded for the active selection yet.")
