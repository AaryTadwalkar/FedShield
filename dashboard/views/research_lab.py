"""
research_lab.py — Tab 5 (Research Lab): Non-conflated Person 1/2/3 evidence and model swap controls.

What this file does:
    Displays persisted experiment runs cleanly separated by `source_person`, `dataset_version`,
    `evaluation_split`, `he_scheme`, and `privacy_scope`—preserving Person 1 `dataset_v2`, Person 2
    `DEV101/DEV102/EVAL999` multi-population results, `P2_BFV_SIGNED_LIMB_FORMAL_V1` exact proof
    (`compatible_with_june_cli: false`, `35` trials, `280` rounds, `1,200,920` word comparisons),
    CKKS/EVAL999 negative results, and `[Stretch]` operator `/models/activate` & `/models/rollback`.

Overall design:
    Never pools incompatible populations or splits into one chart, always attaching honest limitation
    disclosures alongside HE/FL numbers.

Elements:
    render_research_lab_tab(profile_id, base_url) -> None

Final output:
    Streamlit Tab 5 non-conflated benchmark comparison & operator lifecycle UI.
"""

import streamlit as st

from dashboard.queries import fetch_research_runs, post_api_json


def render_research_lab_tab(profile_id: str, base_url: str) -> None:
    """
    Render non-conflated Person 1 / Person 2 / Person 3 evidence tables, limits, and model controls.

    Use: Communicates architectural findings, HE exactness proof, negative results, and model swap.
    How it works: Queries `experiment_runs` & `experiment_metrics` via `fetch_research_runs()`,
                  partitions cleanly into Person 1 (`dataset_v2`), Person 2 Cohort (`DEV101/102/999`),
                  Person 2 BFV Exact Proof, and Person 3 Live Runs, plus operator `/models/*` forms.
    Concepts: Strict cross-profile non-conflation and scientific limitation transparency.
    Places used: `dashboard/app.py` Tab 5.
    Output: Before: active profile + API target. After: rendered Research Lab tab.
    """
    st.subheader("Research Evidence Lab (Strictly Non-Conflated Profiles)")
    df = fetch_research_runs(profile_id)

    if df.empty:
        st.info(
            f"No ingested benchmark runs in profile `{profile_id}` DB yet. "
            f"Run `python -m evaluation.ingest_results --profile {profile_id}` to load Person 1, Person 2, and Person 3 evidence."
        )
    else:
        st.markdown("#### 1. Person 1 Offline Research (`dataset_v2 Val_May / Test_Jun`)")
        p1 = df[df["source_person"] == "PERSON1"]
        if not p1.empty:
            st.dataframe(
                p1[["run_id", "model_version", "dataset_version", "evaluation_split", "privacy_scope", "primary_ap"]],
                width="stretch",
                hide_index=True,
            )

        st.markdown("#### 2. Person 2 Multi-Population FL Benchmark (`DEV101 / DEV102 / EVAL999`) & Formal BFV")
        st.warning(
            "**Documented Research Limits (Preserved Verbatim):** "
            "(a) Plain `CKKS` linear regression diverged on ReLU networks; "
            "(b) Formal exact `bfv-signed-limb-v1` proof (`35` trials, `280` rounds, `1,200,920` word comparisons, `>=140` noise bits) "
            "has `compatible_with_june_cli: false` and operates under *in-process trusted noncolluding roles* "
            "(side-channel/count/boost triggers visible, no Byzantine/gradient-leakage defense); "
            "(c) Held-out `EVAL999` achieved only `6.46%` mean recipient ATO recall (`0` seed-42 detections; `0` mule detections)."
        )
        p2 = df[df["source_person"] == "PERSON2"]
        if not p2.empty:
            st.dataframe(
                p2[["run_id", "model_version", "dataset_version", "evaluation_split", "he_scheme", "privacy_scope", "primary_ap"]],
                width="stretch",
                hide_index=True,
            )

        st.markdown("#### 3. Person 3 Live API Serving Evaluation Runs")
        p3 = df[df["source_person"] == "PERSON3"]
        if not p3.empty:
            st.dataframe(
                p3[["run_id", "profile_id", "ablation_mode", "dataset_version", "evaluation_split", "privacy_scope", "primary_ap"]],
                width="stretch",
                hide_index=True,
            )
        else:
            st.caption("No Person 3 live evaluation runs ingested into this profile DB yet.")

    st.markdown("#### Operator Model Registry Controls (`[Stretch]` Atomic Hot-Swap & Rollback)")
    with st.form("operator_model_swap"):
        bundle_dir = st.text_input(
            "Candidate Model Bundle Directory",
            value="from person 2/fedshield_v1_dev101_axis_r8_demo_v1/fedshield_v1_dev101_axis_r8_demo_v1",
        )
        expected_sha = st.text_input("Optional SHA-256 Index Digest", value="")
        c_act, c_rb = st.columns(2)
        do_activate = c_act.form_submit_button("Verify & Activate Bundle (/models/activate)")
        do_rollback = c_rb.form_submit_button("Rollback Previous Bundle (/models/rollback)")

    if do_activate:
        ok, sc, body = post_api_json(
            "/models/activate",
            {
                "bundle_dir": bundle_dir,
                "expected_sha256_index": expected_sha.strip() or None,
            },
            use_operator_key=True,
            base_url=base_url,
        )
        st.success(f"Activated -> {body}") if ok else st.error(f"Activation failed (HTTP {sc}): {body}")

    if do_rollback:
        ok, sc, body = post_api_json(
            "/models/rollback",
            {},
            use_operator_key=True,
            base_url=base_url,
        )
        st.success(f"Rolled Back -> {body}") if ok else st.error(f"Rollback failed (HTTP {sc}): {body}")
