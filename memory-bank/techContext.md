# Tech Context — FedShield

## Environment
- **OS:** Windows (`win32`), PowerShell shell (`.\.venv\Scripts\python.exe`, **Python `3.11.9`**), PyTorch installed as CPU wheel (`2.15.0+cpu`, `cuda_available: False`) for deterministic CPU training/inference parity.
- **Installed & Verified (`.venv`, Stages 1–6):** `numpy 2.4.6`, `pandas 3.0.5`, `scipy 1.17.1`, `pyarrow 25.0.1`, `Faker 40.38.0`, `jsonschema 4.26.0`, `scikit-learn 1.9.1`, `xgboost 3.2.0`, `joblib 1.6.0`, `torch 2.15.0+cpu`, `pytest 9.1.1`, `plotly 7.0.0` (plus app/DB utilities `fastapi`, `uvicorn`, `pydantic`, `SQLAlchemy`, `alembic`, `psycopg2-binary`, `redis`, `networkx`, `streamlit`).
- **Declared in `requirements.txt` for Person 2 (not installed in Person 1 `.venv`):** `flwr>=1.34`, `tenseal` (`no_flwr_tenseal_runtime_required: true` for all Person 1 code and CPU serving).

## Canonical Pipeline Commands (Stages 1–6)
- Stage 1 generation (`dataset_v1`): `.\.venv\Scripts\python.exe -m data.generators`
- Stage 2 features & validation (`dataset_v2`): `.\.venv\Scripts\python.exe -m src.fraud_ml.data.build_dataset_v2` & `-m src.fraud_ml.data.validate_v2`
- Stage 3 baselines & shared MLP (`MODEL_CONTRACT_v1`): `.\.venv\Scripts\python.exe -m src.fraud_ml.experiments.run_stage3_baselines` & `-m src.fraud_ml.experiments.run_stage3_mlp`
- Stage 4 emerging scenario & 3-seed protocol (`emerging_ato_v1`): `.\.venv\Scripts\python.exe -m src.fraud_ml.scenarios.emerging` & `-m src.fraud_ml.experiments.run_stage4_protocol` (`DEFAULT_SEEDS = (42, 43, 44)`)
- Stage 5 tuning & held-out `Test_Jun` evaluation: `.\.venv\Scripts\python.exe -m src.fraud_ml.experiments.run_stage5_tuning` & `-m src.fraud_ml.experiments.run_stage5_evaluation` (supports `--bfv-json`, `--he-json`, `--he-scheme`, and legacy `--ckks-json`)
- Stage 6 final CPU package export, 6/6 checks & manifest: `.\.venv\Scripts\python.exe -m src.fraud_ml.experiments.export_stage6_package` (supports `--bfv-ckpt`, `--he-ckpt`, `--he-scheme`, legacy `--ckks-ckpt`, & `--refresh-manifest-only`)
- Run full unit & contract test suite: `.\.venv\Scripts\python.exe -m pytest tests/unit/ -v`
- Known-pattern diagnostic (`Val_May` only): `.\.venv\Scripts\python.exe -m src.fraud_ml.experiments.investigate_known_pattern_limits`
- Research validation suite & Person 2 `deliverables/` builder: `.\.venv\Scripts\python.exe -m src.fraud_ml.experiments.build_research_suite` (`--skip-existing`, `--repackage-only`)
- Separately versioned `v2_47` dev builder & 10-point handoff exporter (`DEV101`/`DEV102` only): `.\.venv\Scripts\python.exe -m src.fraud_ml.experiments.build_v2_47_dev_bundle` & `-m src.fraud_ml.experiments.export_v2_47_handoff`
- Separately versioned `v2_47_rev2` causal fix & `deliverables_v2/` handoff builder (`DEV101`/`DEV102` only, no zip): `.\.venv\Scripts\python.exe -m src.fraud_ml.experiments.build_v2_47_rev2_handoff`

## Technical Constraints
- **Timezone & Subsecond Safety:** `v1`/`v2_47` normalize UTC via `_normalize_utc_naive` / `_to_utc_epoch_seconds` / `calendar.timegm`; `v2_47_rev2` operates natively in UTC nanoseconds (`_normalize_utc_naive` + `.dt.as_unit("ns").astype("int64")`) with strict `event_ns < decision_ns` and zero `transaction_id` chronology.
- **Strict Test Isolation & Sealed Quarantine:** Stages 1–4, Stage 5 tuning, and `investigate_known_pattern_limits.py` enforce `include_test=False`; held-out `Test_Jun` unlocks only for frozen-threshold evaluation. `eval_pop_seed_999_SEALED` (`untouched_final_evaluation`) is quarantined via `PermissionError` in `build_research_suite.py` and verified untouched by `sealed_evaluation_lock.json`.
- **Zero BatchNorm in FL Model:** `FedShieldMLP` excludes BatchNorm/LayerNorm (`buffers == []`, `4,289` float32 scalars) for safe FedAvg & CKKS flat-vector averaging.

## Person 3 CPU Runtime Commands (`DEC-016`)
- Seed profile DB & ingest Person 1/2/3 evidence: `.\.venv\Scripts\python.exe -m db.seed --profile <federated_demo_dev101|person1_research_v1>` and `-m evaluation.ingest_results --profile <profile_id>`
- FastAPI backend server: `.\.venv\Scripts\uvicorn.exe backend.app.main:app --host 127.0.0.1 --port 8000` (controlled by `FEDSHIELD_PROFILE`, `FEDSHIELD_GRAPH_MODE`)
- Live evaluation & replay: `.\.venv\Scripts\python.exe -m evaluation.live_eval --profile <profile_id>` and `-m evaluation.replay_runner --profile <profile_id>`
- Streamlit dashboard: `.\.venv\Scripts\streamlit.exe run dashboard/app.py`
- Full unit & E2E verification: `.\.venv\Scripts\python.exe -m pytest tests/unit/ tests/integration/ -v`
