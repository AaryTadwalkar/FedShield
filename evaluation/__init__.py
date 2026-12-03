"""
evaluation — Live evaluation, emerging scenario replay, and research evidence ingestion package.

What this file does:
    Groups Person 1 research JSON results alongside Person 3 evaluation modules:
    - `evaluation/live_eval.py`: leakage-free warm-up + chronological scoring evaluation
    - `evaluation/replay_runner.py`: deterministic ATO + fan-out + mule replay workflows
    - `evaluation/ingest_results.py`: Person 1/2/3 experiment DB ingestion

Overall design:
    Strict provenance isolation separating DEV101 late_may, dataset_v2 Test_Jun,
    and EVAL999 outcomes without cross-population conflation.

Elements:
    Submodules: live_eval, replay_runner, ingest_results

Final output:
    Importable `evaluation` Python package.
"""
