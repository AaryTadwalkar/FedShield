"""
app.py — Multi-tab Streamlit entrypoint for FedShield Fraud Intelligence & Privacy Dashboard.

What this file does:
    Initializes page layout, renders sidebar profile selection (`federated_demo_dev101` vs.
    `person1_research_v1`), bank-silo filter (`All Banks (Demo Mode)` or single bank), and
    FastAPI base URL settings, renders a persistent top provenance & privacy banner on every screen,
    and mounts the 5 modular views (`Overview`, `Simulator & Replay`, `Investigation & Review Queue`,
    `Cross-Bank Alerts & Graph`, `Research Lab`).

Overall design:
    Read models pull strictly from the active profile's SQLite DB and persisted `evaluation/results/`
    JSON artifacts, while operational mutations delegate strictly to authenticated FastAPI endpoints.

Elements:
    _render_provenance_banner(prov) -> None
    main() -> None

Final output:
    Launchable Streamlit application (`streamlit run dashboard/app.py`).
"""

from pathlib import Path
import sys
from typing import Any

import streamlit as st

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from dashboard.queries import (
    ALL_BANKS_LABEL,
    VALID_BANKS,
    get_profile_provenance,
    load_live_eval_artifact,
    load_replay_artifact,
)
from dashboard.views.alerts_graph import render_alerts_graph_tab
from dashboard.views.investigation import render_investigation_tab
from dashboard.views.overview import render_overview_tab
from dashboard.views.research_lab import render_research_lab_tab
from dashboard.views.simulator import render_simulator_tab
from shared.schemas import PrivacyScope, ProfileId


def _render_provenance_banner(prov: dict[str, Any], bank_scope: str) -> None:
    """
    Render persistent active profile, model, dataset, split, threshold, and privacy banner.

    Use: Guarantees zero unattributed dashboard screenshots or conflated dataset displays.
    How it works: Renders high-contrast status bar distinguishing `api_online` vs `offline_read_only`
                  and explicit `BANK_LOCAL` vs `NON_PRIVATE_CENTRALIZED_SIMULATION` scope.
    Concepts: Persistent runtime provenance disclosure.
    Places used: `main()` before tab dispatch.
    Output: Before: provenance dictionary + bank scope string. After: rendered Streamlit header.
    """
    api_badge = "API ONLINE" if prov.get("api_online") else "READ-ONLY SQLITE + ARTIFACTS"
    priv_scope = str(prov.get("privacy_scope", "BANK_LOCAL"))
    banner_msg = (
        f"**Profile:** `{prov['profile_id']}` | "
        f"**Model:** `{prov['model_version']}` | "
        f"**Dataset:** `{prov['dataset_version']}` | "
        f"**Split:** `{prov['evaluation_split']}` | "
        f"**Calibrated Thresholds:** `{prov['threshold_set_id']}` | "
        f"**Policy:** `{prov['decision_policy_version']}` | "
        f"**Graph Mode:** `{prov['graph_mode']}` | "
        f"**Scope:** `{priv_scope}` | "
        f"**View:** `{bank_scope}` | "
        f"**Transport:** `{api_badge}`"
    )
    if priv_scope == PrivacyScope.NON_PRIVATE_CENTRALIZED_SIMULATION.value:
        st.error(banner_msg)
    elif prov.get("api_online"):
        st.success(banner_msg)
    else:
        st.info(banner_msg)
    mismatch = prov.get("api_mismatch_profile")
    if mismatch:
        st.warning(
            f"FastAPI server is serving `{mismatch}` while UI views `{prov['profile_id']}`. "
            f"Restart uvicorn with `FEDSHIELD_PROFILE={prov['profile_id']}` for live API writes on this profile."
        )


def main() -> None:
    """
    Configure and render the 5-tab FedShield Streamlit dashboard application.

    Use: Entrypoint executed by `streamlit run dashboard/app.py`.
    How it works: Configures wide layout, renders sidebar profile/bank/API selectors, pulls active
                  provenance and JSON report artifacts, draws top banner, and renders the 5 tabs.
    Concepts: Separation of isolated profile state and modular view components.
    Places used: `streamlit run dashboard/app.py`.
    Output: Before: browser request. After: interactive multi-tab Streamlit UI.
    """
    st.set_page_config(
        page_title="FedShield — Privacy-Preserving Cross-Bank Fraud Intelligence",
        layout="wide",
    )
    st.title("FedShield — Federated Cross-Bank Fraud Intelligence Platform")

    with st.sidebar:
        st.header("Runtime Profile & Isolation")
        profile_choice = st.selectbox(
            "Active Model / Dataset Profile",
            options=[
                ProfileId.FEDERATED_DEMO_DEV101.value,
                ProfileId.PERSON1_RESEARCH_V1.value,
            ],
            index=0,
        )
        bank_scope = st.selectbox(
            "Bank Silo View",
            options=[ALL_BANKS_LABEL, *VALID_BANKS],
            index=0,
        )
        base_url = st.text_input("FastAPI Base URL", value="http://127.0.0.1:8000")
        st.caption(
            "Default profile: `federated_demo_dev101` (`DEV101 late_may`). "
            "Switch explicitly to `person1_research_v1` for `dataset_v2 Test_Jun`."
        )

    prov = get_profile_provenance(profile_choice, base_url=base_url)
    _render_provenance_banner(prov, bank_scope)

    live_report = load_live_eval_artifact(profile_choice)
    replay_report = load_replay_artifact(profile_choice)

    tabs = st.tabs(
        [
            "1. Overview",
            "2. Simulator & Replay",
            "3. Investigation & Review Queue",
            "4. Cross-Bank Alerts & Graph",
            "5. Research Lab",
        ]
    )
    with tabs[0]:
        render_overview_tab(profile_choice, bank_scope, live_report)
    with tabs[1]:
        render_simulator_tab(profile_choice, bank_scope, base_url, replay_report)
    with tabs[2]:
        render_investigation_tab(profile_choice, bank_scope, base_url)
    with tabs[3]:
        render_alerts_graph_tab(profile_choice, bank_scope, base_url)
    with tabs[4]:
        render_research_lab_tab(profile_choice, base_url)


if __name__ == "__main__":
    main()
