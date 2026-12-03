# FedShield — Person 1 Technical & Reproducibility Guide (`PERSON1_README.md`)

**Owner:** Person 1 — Data Science & Fraud Detection  
**Project:** FedShield — Privacy-Preserving Collaborative Fraud Intelligence for Emerging Threats in Digital Payments  
**Plan Reference:** [`FedShield_Person1_Implementation_Plan.md`](FedShield_Person1_Implementation_Plan.md)  
**Verified Status:** Stages 1–6 **COMPLETE** (`104/104` unit & integration tests collected across `tests/unit/`); production CPU inference bundle [`models_export/fraud_model_v1/`](models_export/fraud_model_v1/) active (`6/6` integration checks `PASS`; [`models_export/provisional_mlp_v1/`](models_export/provisional_mlp_v1/) preserved as Stage 3 reference fallback).

> **Research Question:** *Can privacy-preserving collaborative learning improve detection of emerging fraud patterns at banks with no prior labelled exposure, while maintaining detection of known fraud and limiting false alerts?*

---

## 1. Overview & Team Ownership Boundary

FedShield models five heterogeneous Indian-payment-style simulated banks (`SBI`, `HDFC`, `ICICI`, `Axis`, `Kotak`) operating as isolated data silos across six behavioural fraud patterns (`abnormal_spending`, `rapid_burst`, `possible_account_takeover`, `fan_out`, `fan_in`, `possible_mule_network`).

### 1.1 Ownership Split

| Teammate | Scope & Responsibilities | Owned Directories & Primary Artifacts |
|---|---|---|
| **Person 1** *(Data Science & Fraud Detection — this guide)* | Synthetic multi-bank data generator, schema & label ontology, 33 causal features, federated sufficient-statistics scaler, chronological & bank-local splits, exposure matrix, classical baselines (`LR`, `RF`, `XGBoost`), shared buffer-free PyTorch `FedShieldMLP`, emerging-fraud protocol (`emerging_ato_v1`), delayed review simulator, `Val_May`-only tuning, multi-seed held-out `Test_Jun` evaluation, 7-group ablations, error analysis, pure-Python SVG figures, CPU inference service & export packaging | `data/generators/`, `data/schemas/`, `configs/`, `src/fraud_ml/`, `evaluation/results/`, `docs/`, `models_export/`, `tests/unit/` |
| **Person 2** *(Federated Learning & Privacy)* | Live Flower (`flwr>=1.34`) client/server orchestration, TenSEAL (`tenseal`) CKKS homomorphic encryption (`poly_modulus_degree=8192` 2-chunk or `16384` single-ciphertext packing for `4,289` parameters), encrypted `ckks_fedavg_after` evaluation (`--ckks-json`), ciphertext latency/overhead measurements, protected scalar weighting (`Proposal §05`), and prototype/pattern-aware FL extensions | Consumes `models_export/handoff_p2/`, `data/versions/dataset_v2/scenarios/emerging_ato_v1/`, `load_round_bank_dataloader`, and `run_stage5_evaluation --ckks-json` |
| **Person 3** *(CPU Application & Integration)* | FastAPI scoring endpoint, SQLite/PostgreSQL/Redis bank-local history & delayed review state machine, Streamlit/Plotly Research Lab & Investigation UI, local graph/rule explainer for multi-hop mule/fan-in patterns, and scenario replay | `backend/`, `db/`, `dashboard/`, `shared/`; consumes `FedShieldInferenceService`, `sample_p3_requests.json`, `sample_features_p3.json`, `stage4_replay_p3.json`, `stage6_regression_p3.json`, and `evaluation/results/` |

### 1.2 Zero-Leakage Contracts & Invariants

1. **Scoring-Time vs. Evaluation-Only File Separation (`DEC-003`):** [`data/versions/dataset_v1/transactions.csv`](data/versions/dataset_v1/transactions.csv) stores only the `9` scoring-time columns defined in [`data/schemas/transaction_schema_v1.json`](data/schemas/transaction_schema_v1.json); ground-truth `label`, `fraud_type`, `pattern_tags`, and `campaign_id` live separately in `evaluation_metadata.csv`.
2. **Strict Silo Partitioning & `bank_id` Exclusion (`DEC-005`):** Every row in `data/versions/dataset_v2/banks/{bank}/` computes rolling features strictly over `bank_id == bank` transactions. `bank_id` is excluded from the `33` model input features (`FEATURE_COLUMNS`) so FL clients learn transferable behavioural patterns rather than bank-specific fraud base rates (`Kotak 4.80%` vs. `SBI 0.77%` / `HDFC 0.90%`).
3. **Held-Out `Test_Jun` Quarantine (`DEC-007`):** [`load_bank_split`](src/fraud_ml/data/splits.py) and [`load_centralized_split`](src/fraud_ml/data/splits.py) raise `PermissionError` on `split == "test"` unless `include_test=True` is explicitly passed. Every Stage 3 baseline/MLP script, Stage 4 delayed review & protocol runner, and Stage 5 Phase 5.1 tuning script enforces `include_test=False` (audited automatically via AST inspection in [`tests/unit/test_stage5_evaluation.py`](tests/unit/test_stage5_evaluation.py)).
4. **Frozen Validation-Only Threshold Transfer (`DEC-008`, `DEC-010`):** Decision thresholds (`max_fpr=0.02`) are calibrated exclusively on `Val_May` via `select_threshold_for_max_fpr` and applied unchanged to `Test_Jun` (yielding honest `Test_Jun` drift measurement: `2.28% ± 0.08%` pooled FPR for `fedavg_tuned`).
5. **Honest Reference & CKKS Tagging:** Pooled baselines (`logistic_regression`, `random_forest`, `xgboost`, `centralized_source_confirmed_ref`, `centralized_pooled_ref`) are tagged `NON-PRIVATE POOLED REFERENCE`. Person 2's encrypted arm reports `PENDING_PERSON2_CKKS` until genuine `--ckks-json` outputs are supplied.

### 1.3 Contract & Handoff Index

| Contract / Handoff | Version | Machine Config | Human Specification / Handoff |
|---|---|---|---|
| Transaction & Metadata Schema | `1.0.0` | [`data/schemas/transaction_schema_v1.json`](data/schemas/transaction_schema_v1.json), [`configs/dataset_v1.json`](configs/dataset_v1.json) | [`docs/dataset_specification.md`](docs/dataset_specification.md), [`docs/data_dictionary.md`](docs/data_dictionary.md), [`docs/handoffs/stage1_handoff_p2_p3.md`](docs/handoffs/stage1_handoff_p2_p3.md) |
| Feature & Label Contracts | `1.0.0` | [`configs/feature_contract_v1.json`](configs/feature_contract_v1.json), [`configs/label_mapping_v1.json`](configs/label_mapping_v1.json), [`configs/bank_exposure_matrix_v1.json`](configs/bank_exposure_matrix_v1.json) | [`docs/feature_contract_v1.md`](docs/feature_contract_v1.md), [`docs/label_definitions.md`](docs/label_definitions.md), [`docs/handoffs/stage2_handoff_p2_p3.md`](docs/handoffs/stage2_handoff_p2_p3.md) |
| Shared PyTorch MLP Contract | `1.0.0` | [`configs/model_contract_v1.json`](configs/model_contract_v1.json) | [`docs/MODEL_CONTRACT_v1.md`](docs/MODEL_CONTRACT_v1.md), [`docs/handoffs/stage3_handoff_p2_p3.md`](docs/handoffs/stage3_handoff_p2_p3.md) |
| Emerging Scenario Protocol | `1.0.0` | [`configs/emerging_scenario_v1.json`](configs/emerging_scenario_v1.json) | [`docs/emerging_fraud_protocol.md`](docs/emerging_fraud_protocol.md), [`docs/handoffs/stage4_handoff_p2_p3.md`](docs/handoffs/stage4_handoff_p2_p3.md) |
| Stage 5 Frozen Config & Results | `1.0.0` | [`configs/stage5_final_config.json`](configs/stage5_final_config.json) | [`docs/stage5_evaluation_report.md`](docs/stage5_evaluation_report.md), [`docs/stage5_ablation_error_analysis.md`](docs/stage5_ablation_error_analysis.md), [`docs/handoffs/stage5_handoff_p2_p3.md`](docs/handoffs/stage5_handoff_p2_p3.md) |
| Stage 6 Final Bundle, Integration & Manifest | `1.0.0` | [`configs/artifact_manifest_v1.json`](configs/artifact_manifest_v1.json), [`data/versions/dataset_v2/handoffs/stage6_regression_p3.json`](data/versions/dataset_v2/handoffs/stage6_regression_p3.json) | [`docs/stage6_integration_validation.md`](docs/stage6_integration_validation.md), [`docs/PAPER_PERSON1_SECTIONS.md`](docs/PAPER_PERSON1_SECTIONS.md), [`docs/handoffs/stage6_final_handoff_p2_p3.md`](docs/handoffs/stage6_final_handoff_p2_p3.md) |

---

## 2. Environment & Exact Reproducible Setup

### 2.1 Verified Host & Python `.venv` Inventory

All Stage 1–6 runs and all `104/104` unit/integration tests were verified on Windows (`Windows-10-10.0.26300-SP0`, PowerShell) using the repository virtual environment at `.\.venv\Scripts\python.exe` (**Python `3.11.9`**).

- **CPU PyTorch Wheel:** `torch==2.15.0` (`2.15.0+cpu`, `torch.cuda.is_available() == False`) is intentionally installed so training, federated simulation, and Person 3's CPU inference service produce deterministic CPU parity without CUDA non-determinism.
- **Person 1 Verified `.venv` Packages (`importlib.metadata`):**
  - **Data, Schema & Storage:** `numpy==2.4.6`, `pandas==3.0.5`, `pyarrow==25.0.1`, `jsonschema==4.26.0`, `Faker==40.38.0` (plus transitive `scipy==1.17.1` installed via `scikit-learn`/`xgboost`)
  - **ML & CPU Deep Learning:** `torch==2.15.0` (`2.15.0+cpu`), `scikit-learn==1.9.1`, `xgboost==3.2.0`, `joblib==1.6.0`
  - **Testing:** `pytest==9.1.1`
  - **App / DB / Viz Utilities Present in `.venv`:** `plotly==7.0.0`, `fastapi==0.141.1`, `uvicorn==0.52.4`, `pydantic==2.13.5`, `SQLAlchemy==2.0.52`, `alembic==1.20.0`, `psycopg2-binary==2.9.13`, `redis==8.1.0`, `networkx==3.6.1`, `streamlit==1.63.0`
- **Declared in [`requirements.txt`](requirements.txt) for Person 2 (NOT Installed in Person 1's `.venv`):** `flwr>=1.34`, `tenseal`.

### 2.2 Why `requirements.txt` Lists Uninstalled Person 2 / Person 3 Dependencies

[`requirements.txt`](requirements.txt) is the unified monorepo manifest covering dependencies across all three team members (`numpy`, `pandas`, `faker`, `pyarrow`, `jsonschema`, `scikit-learn>=1.9.0`, `joblib`, `xgboost`, `torch`, `pytest`, plus Person 2 FL/CKKS and Person 3 backend/DB/UI packages):
- **Person 2 FL & Privacy:** `flwr>=1.34`, `tenseal`
- **Person 3 Backend, DB & Dashboard:** `fastapi`, `uvicorn`, `pydantic`, `sqlalchemy`, `alembic`, `psycopg2-binary`, `redis`, `networkx`, `streamlit`, `plotly`

Person 1's entire data generator, feature pipeline, baseline suite, pure-PyTorch FL simulation, pure-Python SVG plotter (zero `matplotlib`/`kaleido` dependency), and CPU [`FedShieldInferenceService`](src/fraud_ml/models/inference.py) run cleanly with **zero runtime dependency on `flwr` or `tenseal`**. Note that `scipy` is **not** pinned separately in [`requirements.txt`](requirements.txt) because `scikit-learn` and `xgboost` pull it in automatically as an optional/transitive dependency. Person 2 should install `flwr>=1.34` and `tenseal` in their FL/CKKS environment; Person 3 only needs CPU `torch`, `numpy`, `pandas`, and FastAPI/SQLite packages to load and serve the exported model.

### 2.3 Creating or Refreshing `.venv` on Windows (PowerShell)

```powershell
# 1. Create and activate Python 3.11 virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Install Person 1 CPU data/ML/test stack matching requirements.txt (no flwr/tenseal required)
#    Note: pyarrow and jsonschema are required for Parquet I/O and schema validation;
#    scipy is resolved automatically as a transitive dependency of scikit-learn / xgboost.
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install `
    numpy pandas faker pyarrow jsonschema `
    "scikit-learn>=1.9.0" joblib xgboost `
    torch pytest plotly

# Optional (Person 2 / Person 3 full monorepo install, including flwr & tenseal):
# .\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

---

## 3. End-to-End Pipeline Reproduction (Stages 1 through 6)

Run all commands from the repository root (`fraud-intel-framework`) using `.\.venv\Scripts\python.exe` (or with `.\.venv\Scripts\Activate.ps1` active).

### Stage 1 — Synthetic Dataset Generation (`dataset_v1`)

```powershell
.\.venv\Scripts\python.exe -m data.generators
```

- **CLI Flags ([`data/generators/__main__.py`](data/generators/__main__.py)):** `--config` (default `configs/dataset_v1.json`), `--seed` (optional int override; config default `42`), `--skip-profiling` (skip Stage 1 SVG generation), `--out-raw-dir`, `--out-version-dir`.
- **Inputs:** [`configs/dataset_v1.json`](configs/dataset_v1.json).
- **Outputs:**
  - `data/raw/synthetic_transactions.csv`, `data/raw/accounts.csv`, [`data/raw/GENERATION_NOTES.md`](data/raw/GENERATION_NOTES.md)
  - `data/versions/dataset_v1/` (`transactions.csv`, `evaluation_metadata.csv`, `accounts.csv`, `sample_dev_transactions.csv`, `sample_dev_metadata.csv`, `sample_p3_requests.json`, `generation_config_v1.json`, `manifest.json`)
  - [`docs/dataset_profiling_report.md`](docs/dataset_profiling_report.md) and 6 SVGs in `docs/plots/`
- **Verified Reference Output:** `104,924` rows (`103,544` genuine, `1,380` fraud, `1.3152%` prevalence; repeat-book `new_beneficiary_rate = 0.20` with Contract J preserving burst windows and spend shifts), Contract J overlap **`0.955212`** (amount) / **`0.955943`** (hour), `dataset_v1/transactions.csv` SHA-256 **`0303b4484eb03014ecba9bce89ce12ad48bc6bee4a9f3d763296e3bf16248818`**.

### Stage 2 — Causal Features, Splits & Leakage Validation (`dataset_v2`)

```powershell
.\.venv\Scripts\python.exe -m src.fraud_ml.data.build_dataset_v2
.\.venv\Scripts\python.exe -m src.fraud_ml.data.validate_v2
```

- **CLI Note:** Both `build_dataset_v2.py` and `validate_v2.py` expose zero-arg `main()` entrypoints bound to `data/versions/dataset_v1`, `data/versions/dataset_v2`, [`configs/label_mapping_v1.json`](configs/label_mapping_v1.json), and [`configs/bank_exposure_matrix_v1.json`](configs/bank_exposure_matrix_v1.json).
- **Outputs:**
  - `data/versions/dataset_v2/banks/{Axis,HDFC,ICICI,Kotak,SBI}/{train,val,test}_{features,labels,metadata}.parquet`
  - `data/versions/dataset_v2/centralized/{train,val,test}_{features,labels,metadata}.parquet` (`Train_Apr 64,124` / `Val_May 20,683` / `Test_Jun 20,117`)
  - `data/versions/dataset_v2/manifests/{split_manifest_v1.json,bank_exposure_matrix_v1.json}`, [`configs/bank_exposure_matrix_v1.json`](configs/bank_exposure_matrix_v1.json)
  - `data/versions/dataset_v2/handoffs/sample_features_p3.{csv,json}`, `data/versions/dataset_v2/manifest.json`
  - [`docs/dataset_validation_report.md`](docs/dataset_validation_report.md)
- **Verified Invariants:** `33` features (`20` continuous + `13` binary), `0.0` future-mutation delta, **`2.33e-10`** federated vs. pooled `CausalPreprocessor` delta, `0` cross-split campaign crossings, `0` cross-split fraud pairs, `1,380` tagged fraud rows (`303` multi-tag rows).

### Stage 3 — Classical Baselines & Shared MLP (`MODEL_CONTRACT_v1`)

```powershell
.\.venv\Scripts\python.exe -m src.fraud_ml.experiments.run_stage3_baselines
.\.venv\Scripts\python.exe -m src.fraud_ml.experiments.run_stage3_mlp
```

- **Verified CLI Flags:**
  - [`run_stage3_baselines.py`](src/fraud_ml/experiments/run_stage3_baselines.py): `--v2-dir`, `--output-json`, `--report-path`, `--seed` (`42`), `--max-fpr` (`0.02`).
  - [`run_stage3_mlp.py`](src/fraud_ml/experiments/run_stage3_mlp.py): `--v2-dir`, `--handoff-p2-dir`, `--ckpt-dir`, `--provisional-dir`, `--output-json`, `--seed` (`42`), `--epochs` (`15`), `--batch-size` (`256`), `--lr` (`1e-3`), `--weight-decay` (`1e-4`), `--dropout` (`0.15`), `--max-pos-weight` (`50.0`), `--max-fpr` (`0.02`).
- **Inputs:** `data/versions/dataset_v2/` (`train` `64,124` -> `val` `20,683` only; `include_test=False`).
- **Outputs:**
  - [`evaluation/results/stage3_baselines.json`](evaluation/results/stage3_baselines.json), [`docs/stage3_baseline_report.md`](docs/stage3_baseline_report.md) (centralized Val AP: `XGBoost 0.4663`, `RF 0.4522`, `LR 0.3930`)
  - [`evaluation/results/stage3_mlp_results.json`](evaluation/results/stage3_mlp_results.json) (centralized `(64, 32)` `FedShieldMLP`: Val AP `0.4571`, Val ROC-AUC `0.9444`, Recall@2%FPR `0.5370`; 5-bank local MLP mean AP `0.4409`)
  - `models_export/handoff_p2/{initial_mlp_v1.pt,mlp_config_v1.json,test_batch_v1.pt}`
  - `models_export/stage3_checkpoints/` (`centralized_mlp.pt`, `local_{Axis,HDFC,ICICI,Kotak,SBI}_mlp.pt`, plus `*_preprocessor.json`)
  - `models_export/provisional_mlp_v1/{model.pt,preprocessor.json,model_config.json,threshold_config.json}`

### Stage 4 — Emerging-Fraud Scenario & Delayed Review Protocol (`emerging_ato_v1`)

```powershell
.\.venv\Scripts\python.exe -m src.fraud_ml.scenarios.emerging
.\.venv\Scripts\python.exe -m src.fraud_ml.experiments.run_stage4_protocol
```

- **Seed & Runtime Nuance:** `run_stage4_protocol` defaults to **`DEFAULT_SEEDS = (42, 43, 44)`** (`--seeds` defaults to `[42, 43, 44]`, `125.79s` CPU across all 3 seeds), directly producing multi-seed `Val_May` dispersion without extra flags; pass `--seeds 42` if a faster single-seed run is needed.
- **Verified CLI Flags:**
  - [`emerging.py`](src/fraud_ml/scenarios/emerging.py): `--scenario-cfg` (`configs/emerging_scenario_v1.json`), `--v1-dir`, `--v2-dir`, `--timeline-json` (`evaluation/results/stage4_review_timeline_v1.json`).
  - [`run_stage4_protocol.py`](src/fraud_ml/experiments/run_stage4_protocol.py): `--v2-dir`, `--scenario-dir`, `--init-ckpt`, `--output-json`, `--seeds` (`[42, 43, 44]` via `DEFAULT_SEEDS`), `--fedavg-local-epochs` (`2`), `--ref-epochs` (`12`), `--batch-size` (`256`), `--lr` (`1e-3`), `--weight-decay` (`1e-4`), `--max-pos-weight` (`50.0`), `--max-fpr` (`0.02`), `--torch-threads` (`2`).
- **Inputs:** [`configs/emerging_scenario_v1.json`](configs/emerging_scenario_v1.json), `dataset_v1`, `dataset_v2`, `models_export/handoff_p2/initial_mlp_v1.pt`.
- **Outputs:**
  - `data/versions/dataset_v2/scenarios/emerging_ato_v1/{scenario_config.json,round_schedule.json,round_manifests.json,round_manifests_seed_{42,43,44}.json,independence_audit.json}` (`R4` cutoff `2026-03-04 11:09:14` = `+24h` after earliest `Axis` ATO `2026-03-03 11:09:14`; cumulative confirmed `Axis` ATO `0 / 4 / 21 / 34.33 / 46.0` across `R4..R8`)
  - `data/versions/dataset_v2/handoffs/stage4_replay_p3.{json,csv}` (**`41`** replay events: `25` `Axis T1_MarApr` + `16` recipient `Val_May`)
  - [`evaluation/results/stage4_review_timeline_v1.json`](evaluation/results/stage4_review_timeline_v1.json), [`evaluation/results/stage4_protocol_val_results.json`](evaluation/results/stage4_protocol_val_results.json)

### Stage 5 — Validation-Only Tuning & Held-Out `Test_Jun` Evaluation

```powershell
# Phase 5.1 — Validation-only tuning (Val_May ONLY; include_test=False; ~199.86s CPU)
.\.venv\Scripts\python.exe -m src.fraud_ml.experiments.run_stage5_tuning

# Phases 5.2–5.4 — Multi-seed (42, 43, 44) held-out Test_Jun eval, ablations, errors & 5 SVGs (~258.84s CPU)
.\.venv\Scripts\python.exe -m src.fraud_ml.experiments.run_stage5_evaluation

# Optional — Merge Person 2 Flower + TenSEAL CKKS Test_Jun outputs side-by-side:
# .\.venv\Scripts\python.exe -m src.fraud_ml.experiments.run_stage5_evaluation --ckks-json path\to\ckks_results.json
```

- **Verified CLI Flags:**
  - [`run_stage5_tuning.py`](src/fraud_ml/experiments/run_stage5_tuning.py): `--v2-dir`, `--scenario-dir`, `--init-ckpt`, `--tuning-log-json`, `--final-config-json`, `--seed` (`42`), `--max-fpr` (`0.02`), `--torch-threads` (`2`).
  - [`run_stage5_evaluation.py`](src/fraud_ml/experiments/run_stage5_evaluation.py): `--config-json` (`configs/stage5_final_config.json`), `--test-results-json`, `--ablations-json`, `--plots-dir`, `--ckks-json` (`None`), `--torch-threads` (`2`).
- **Outputs:**
  - [`evaluation/results/stage5_tuning_log.json`](evaluation/results/stage5_tuning_log.json), [`configs/stage5_final_config.json`](configs/stage5_final_config.json) (freezes **`source_boost8x_fedprox`**: `weighting_mode="source_boost"`, `source_boost_factor=8.0`, `fedprox_mu=0.01`, `lr=0.001`, `local_epochs=3`, `max_pos_weight=50.0`; plus `best_unboosted_fl` = `sample_fedprox_mu05`, `mlp_ep15_lr2e3_pw50`, `xgb_d4_lr005`, `lr_c0_1`, `rf_d12_n200`; explicitly flags Proposal §05 protected scalar weighting privacy note for confirmation-timed source boosting)
  - [`evaluation/results/stage5_test_results.json`](evaluation/results/stage5_test_results.json), [`evaluation/results/stage5_ablations_error_analysis.json`](evaluation/results/stage5_ablations_error_analysis.json)
  - 5 XML-validated SVGs in `docs/plots/stage5_*.svg`

### Stage 6 — Final CPU Inference Package Export & Checksum Verification

[`src/fraud_ml/experiments/export_stage6_package.py`](src/fraud_ml/experiments/export_stage6_package.py) exports the validated Stage 5 federated bundle (`source_boost8x_fedprox`, `seed=42`) into `models_export/fraud_model_v1/` (`7` files), generates `6` deterministic regression cases (`stage6_regression_p3.json`), runs all `6` CPU integration checks (`stage6_integration_checks.json` & [`docs/stage6_integration_validation.md`](docs/stage6_integration_validation.md)), and writes [`configs/artifact_manifest_v1.json`](configs/artifact_manifest_v1.json):

```powershell
# Stage 6 Phases 6.1-6.3 — Export models_export/fraud_model_v1/, run 6 integration checks, and write configs/artifact_manifest_v1.json
.\.venv\Scripts\python.exe -m src.fraud_ml.experiments.export_stage6_package

# Refresh configs/artifact_manifest_v1.json SHA-256 digests without retraining:
.\.venv\Scripts\python.exe -m src.fraud_ml.experiments.export_stage6_package --refresh-manifest-only

# Hot-swap with Person 2's validated TenSEAL CKKS global checkpoint without changing Person 3 code:
.\.venv\Scripts\python.exe -m src.fraud_ml.experiments.export_stage6_package --ckks-ckpt path\to\ckks_global_r8.pt
```

- **Complete Verified CLI Flags ([`export_stage6_package.py`](src/fraud_ml/experiments/export_stage6_package.py#L1991-L2010)):**
  - `--stage5-config` (default `configs/stage5_final_config.json`)
  - `--scenario-cfg` (default `configs/emerging_scenario_v1.json`)
  - `--feature-contract` (default `configs/feature_contract_v1.json`)
  - `--label-mapping` (default `configs/label_mapping_v1.json`)
  - `--model-contract` (default `configs/model_contract_v1.json`)
  - `--stage5-results` (default `evaluation/results/stage5_test_results.json`)
  - `--export-dir` (default `models_export/fraud_model_v1`)
  - `--regression-json` (default `data/versions/dataset_v2/handoffs/stage6_regression_p3.json`)
  - `--checks-json` (default `evaluation/results/stage6_integration_checks.json`)
  - `--report-md` (default `docs/stage6_integration_validation.md`)
  - `--manifest-json` (default `configs/artifact_manifest_v1.json`)
  - `--refresh-manifest-only` (flag; refreshes `artifact_manifest_v1.json` without retraining/re-exporting)
  - `--ckks-ckpt` (default `None`; optional Person 2 CKKS `FedShieldMLP` `.pt` checkpoint)
  - `--torch-threads` (default `2`)

### Verification & Checksum Audit Commands

Run the full automated unit and integration suite after any pipeline rebuild:

```powershell
.\.venv\Scripts\python.exe -m pytest tests/unit/ -v
```

*(Verified across all `6` unit & contract test modules: `test_dataset_generation.py`, `test_stage2_features_and_splits.py`, `test_stage3_models.py`, `test_stage4_scenarios.py`, `test_stage5_evaluation.py`, and [`tests/unit/test_stage6_exports.py`](tests/unit/test_stage6_exports.py) — **`104/104`** tests collected and verified across the post-audit suite; run `--refresh-manifest-only` after editing docs so `configs/artifact_manifest_v1.json` digests remain synchronized.)*

To verify dataset SHA-256 integrity (`dataset_v1/manifest.json` & `dataset_v2/manifest.json`) and Stage 6 artifact checksums ([`configs/artifact_manifest_v1.json`](configs/artifact_manifest_v1.json)) on CPU:

```python
import hashlib, json, os

def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()

for base_dir in ("data/versions/dataset_v1", "data/versions/dataset_v2"):
    with open(os.path.join(base_dir, "manifest.json"), "r", encoding="utf-8") as fh:
        manifest = json.load(fh)
    for rel_path, expected in manifest["checksums_sha256"].items():
        actual = sha256_file(os.path.join(base_dir, rel_path))
        assert actual == expected, f"Checksum mismatch for {base_dir}/{rel_path}"
    print(f"[OK] Verified {len(manifest['checksums_sha256'])} SHA-256 digests in {base_dir}")

with open("configs/artifact_manifest_v1.json", "r", encoding="utf-8") as fh:
    art_manifest = json.load(fh)
for entry in art_manifest["artifacts"]:
    assert sha256_file(entry["path"]) == entry["sha256"], f"Mismatch: {entry['path']}"
print(f"[OK] Verified {len(art_manifest['artifacts'])} SHA-256 digests in configs/artifact_manifest_v1.json")
```

---

## 4. CPU Inference Usage & Hot-Swap Guide for Person 2 / Person 3

[`FedShieldInferenceService`](src/fraud_ml/models/inference.py) loads a 4-file model package onto CPU (`map_location="cpu"`, `.eval()`, zero `flwr`/`tenseal` imports), validates the `33`-feature order against `FEATURE_COLUMNS`, and exposes unified raw-transaction, feature-level, and batch scoring methods.

### 4.1 Required Package Directory Structure

Every inference directory (`models_export/provisional_mlp_v1/` for Stage 3 fallback; `models_export/fraud_model_v1/` as the active Stage 6 production bundle) provides the 4 core files read by `FedShieldInferenceService`:
- `model.pt` — CPU `FedShieldMLP` checkpoint (`33 -> 64 -> 32 -> 1`, `4,289` parameters, `0` buffers; trained via `source_boost8x_fedprox`, `seed=42`)
- `preprocessor.json` — federated `R1` `CausalPreprocessor` (`mean_` and `scale_` over `20` continuous features from `n_samples=29,284`; `13` binary features untouched)
- `model_config.json` — architecture dims, `feature_contract_version`, ordered `feature_columns`, `model_version`, `provisional` flag
- `threshold_config.json` — `Val_May`-calibrated `max_fpr <= 0.02` pooled (**`0.63409423828125`**) and per-bank thresholds plus `decision_labels` (`{"positive": "FRAUD", "negative": "GENUINE"}`)

`models_export/fraud_model_v1/` additionally ships three co-versioned governance files:
- `feature_contract.json`, `label_mapping.json`, and `version_metadata.json` (provenance, runtime dep flags, and SHA-256 checksums of the 6 core files).

### 4.2 Python CPU Serving Example (Person 3 FastAPI Backend)

```python
import json
import pandas as pd
from src.fraud_ml.models.inference import FedShieldInferenceService

# 1. Load once at application startup on CPU
service = FedShieldInferenceService.from_package_dir("models_export/fraud_model_v1")

# 2. Score an incoming raw transaction alongside strictly prior bank-local history
#    Required keys in tx_dict (REQUIRED_INPUT_COLUMNS):
#      timestamp, sender_account_id, receiver_account_id, amount, transaction_type, merchant_category
#    Full ScoringTimeTransaction payloads also include transaction_id, bank_id, currency.
with open("data/versions/dataset_v2/handoffs/stage6_regression_p3.json", "r", encoding="utf-8") as fh:
    reg0 = json.load(fh)["raw_transaction_cases"][0]

tx_dict = reg0["tx_dict"]  # TXN_90000105_a1010005 (SBI, 2026-05-12 11:20:00, INR 1850.0, UPI)
prior_history_df = pd.DataFrame(reg0["prior_history_rows"])  # Or empty/None for cold-start defaults
tx_result = service.predict_transaction(tx_dict, prior_history_df=prior_history_df)

# 3. Or score precomputed 33-feature inputs (1-D array/list/tensor, 33-key dict, or DataFrame)
#    Single input -> dict; multi-row (N > 1) -> list[dict]
feat_result = service.predict_from_features([0.0] * 33)

# 4. Batch scoring (always returns list[dict], even for N == 1)
batch_results = service.predict_batch([[0.0] * 33, [1.0] * 33])
```

**Frozen Output Schema (verified against `reg_01_genuine_p2p_established` in `stage6_regression_p3.json`):**

```json
{
  "fraud_probability": 0.0680946558713913,
  "decision": "GENUINE",
  "threshold": 0.63409423828125,
  "model_version": "fraud_model_v1",
  "provisional": false
}
```

- **Fail-Safe Validation:** Missing fields, boolean `amount`, unknown types, wrong feature length (`!= 33`), empty batches, or `NaN`/`Inf` values raise `ValueError` deterministically—catch `ValueError` in FastAPI and return HTTP `400` / `422`.
- **Train-Serving Parity:** `predict_transaction()` filters `prior_history_df` to `timestamp <= tx_dict["timestamp"]` and calls `engineer_single_transaction()` directly, guaranteeing bit-identical feature computation to `dataset_v2`.

### 4.3 Hot-Swapping Person 2's CKKS Weights Without Changing Person 3 Code

Because `FedShieldInferenceService` decouples `model.pt` weights and `threshold_config.json` from application logic while preserving the frozen `FedShieldMLP (33 -> 64 -> 32 -> 1)` contract:
1. Person 2 trains `FedShieldMLP` via Flower + TenSEAL CKKS using `models_export/handoff_p2/initial_mlp_v1.pt` and `CausalPreprocessor.from_federated_stats`, aggregating client ciphertexts as a **weighted CKKS scalar sum** ($\sum_b w_b \cdot \operatorname{Enc}(\theta_b)$, supporting `source_boost8x_fedprox` or equal/sample weights—with protected scalar weighting recommended per `Proposal §05` when boost timing reflects source confirmation), and saves the decrypted global `R8` checkpoint as a standard `FedShieldMLP.save_checkpoint(...)` `.pt` file.
2. Re-export the Stage 6 bundle via `.\.venv\Scripts\python.exe -m src.fraud_ml.experiments.export_stage6_package --ckks-ckpt <person2_ckks_model.pt>`, which validates the `(33 -> 64 -> 32 -> 1)` state dict, recalibrates the operating threshold strictly on `Val_May` (`max_fpr=0.02`, zero `Test_Jun` threshold tuning), updates `model.pt`, `threshold_config.json`, `model_config.json`, and `configs/artifact_manifest_v1.json`, and flips `ckks_integration_status` to `VERIFIED_CKKS`.
3. Person 3 simply restarts or reloads `FedShieldInferenceService.from_package_dir("models_export/fraud_model_v1")` with **zero changes to FastAPI routes, Pydantic schemas, or feature code**.

---

## 5. Reproducing Tables, Reports & Figures

### 5.1 Script-to-Artifact Mapping

| Stage | Command | Generated JSON Results | Generated Plots / Reports |
|---|---|---|---|
| **Stage 1** | `.\.venv\Scripts\python.exe -m data.generators` | `data/versions/dataset_v1/manifest.json` | [`docs/dataset_profiling_report.md`](docs/dataset_profiling_report.md) + 6 SVGs (`bank_volume_and_fraud.svg`, `bank_amount_distributions.svg`, `bank_rail_mix.svg`, `overlap_distributions.svg`, `temporal_drift.svg`, `fraud_pattern_breakdown.svg`) |
| **Stage 2** | `.\.venv\Scripts\python.exe -m src.fraud_ml.data.validate_v2` | `data/versions/dataset_v2/manifests/*.json` | [`docs/dataset_validation_report.md`](docs/dataset_validation_report.md) |
| **Stage 3** | `.\.venv\Scripts\python.exe -m src.fraud_ml.experiments.run_stage3_baselines` | [`evaluation/results/stage3_baselines.json`](evaluation/results/stage3_baselines.json) | [`docs/stage3_baseline_report.md`](docs/stage3_baseline_report.md) |
| **Stage 3** | `.\.venv\Scripts\python.exe -m src.fraud_ml.experiments.run_stage3_mlp` | [`evaluation/results/stage3_mlp_results.json`](evaluation/results/stage3_mlp_results.json) | Referenced in [`docs/MODEL_CONTRACT_v1.md`](docs/MODEL_CONTRACT_v1.md) |
| **Stage 4** | `.\.venv\Scripts\python.exe -m src.fraud_ml.scenarios.emerging` & `run_stage4_protocol` | [`evaluation/results/stage4_review_timeline_v1.json`](evaluation/results/stage4_review_timeline_v1.json), [`evaluation/results/stage4_protocol_val_results.json`](evaluation/results/stage4_protocol_val_results.json) | Referenced in [`docs/emerging_fraud_protocol.md`](docs/emerging_fraud_protocol.md) (`41` replay events in `stage4_replay_p3.json`) |
| **Stage 5** | `.\.venv\Scripts\python.exe -m src.fraud_ml.experiments.run_stage5_tuning` | [`evaluation/results/stage5_tuning_log.json`](evaluation/results/stage5_tuning_log.json), [`configs/stage5_final_config.json`](configs/stage5_final_config.json) | Phase 5.1 selection tables in [`docs/stage5_evaluation_report.md`](docs/stage5_evaluation_report.md) & [`docs/PAPER_PERSON1_SECTIONS.md`](docs/PAPER_PERSON1_SECTIONS.md) |
| **Stage 5** | `.\.venv\Scripts\python.exe -m src.fraud_ml.experiments.run_stage5_evaluation` | [`evaluation/results/stage5_test_results.json`](evaluation/results/stage5_test_results.json), [`evaluation/results/stage5_ablations_error_analysis.json`](evaluation/results/stage5_ablations_error_analysis.json) | 5 SVGs (`stage5_model_comparison.svg`, `stage5_pr_curves.svg`, `stage5_round_adaptation.svg`, `stage5_per_bank_heatmap.svg`, `stage5_ablation_and_errors.svg`); analyzed in [`docs/PAPER_PERSON1_SECTIONS.md`](docs/PAPER_PERSON1_SECTIONS.md) |
| **Stage 6** | `.\.venv\Scripts\python.exe -m src.fraud_ml.experiments.export_stage6_package` | [`evaluation/results/stage6_integration_checks.json`](evaluation/results/stage6_integration_checks.json), [`data/versions/dataset_v2/handoffs/stage6_regression_p3.json`](data/versions/dataset_v2/handoffs/stage6_regression_p3.json), [`configs/artifact_manifest_v1.json`](configs/artifact_manifest_v1.json) | `models_export/fraud_model_v1/` (`7` files), [`docs/stage6_integration_validation.md`](docs/stage6_integration_validation.md), [`docs/PAPER_PERSON1_SECTIONS.md`](docs/PAPER_PERSON1_SECTIONS.md), [`docs/handoffs/stage6_final_handoff_p2_p3.md`](docs/handoffs/stage6_final_handoff_p2_p3.md) |

### 5.2 Re-Rendering the 5 Stage 5 SVGs Without Retraining

If [`evaluation/results/stage5_test_results.json`](evaluation/results/stage5_test_results.json) and [`evaluation/results/stage5_ablations_error_analysis.json`](evaluation/results/stage5_ablations_error_analysis.json) already exist on disk, regenerate all five `docs/plots/stage5_*.svg` files in under 1 second via [`src/fraud_ml/evaluation/stage5_plots.py`](src/fraud_ml/evaluation/stage5_plots.py):

```powershell
.\.venv\Scripts\python.exe -c "import json; from src.fraud_ml.evaluation.stage5_plots import generate_stage5_plots; tr=json.load(open('evaluation/results/stage5_test_results.json')); ab=json.load(open('evaluation/results/stage5_ablations_error_analysis.json')); print(generate_stage5_plots(tr, ab, plots_dir='docs/plots'))"
```

### 5.3 Verified Held-Out `Test_Jun` Key Metrics (`Val_May`-Frozen Thresholds)

Measured across **`20,117`** held-out `Test_Jun` rows (**`289`** fraud, **`86`** `possible_account_takeover`, **`1.4366%`** prevalence):

| Model Arm | Privacy Scope | Seeds | Pooled AP | ROC-AUC | Test FPR | `Axis` ATO Rec | Mean Recip. ATO Rec | Worst Recip. ATO | Mean Recip. Known Macro |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `logistic_regression` | `NON-PRIVATE POOLED REFERENCE` | 1 (`42`) | `0.4124` | `0.9373` | `0.0337` | `0.3846` | `0.3003` | `0.2727` | `0.5895` |
| `random_forest` | `NON-PRIVATE POOLED REFERENCE` | 1 (`42`) | **`0.4743`** | `0.9420` | `0.0158` | `0.3462` | `0.2378` | `0.1429` | `0.4836` |
| `xgboost` | `NON-PRIVATE POOLED REFERENCE` | 1 (`42`) | `0.4648` | **`0.9465`** | `0.0181` | `0.4615` | `0.2516` | `0.0000` | `0.5581` |
| `local_only_before` | `BANK-LOCAL SILO` | 3 (`42–44`) | `0.2367 ± 0.0159` | `0.8359` | `0.0224` | `0.0000` | `0.0465 ± 0.0342` | `0.0000` | `0.3730 ± 0.0127` |
| `fedavg_baseline` (`R8`) | `FEDERATED PLAINTEXT (STAGE 4)` | 3 (`42–44`) | `0.2540 ± 0.0082` | `0.8131` | `0.0185` | `0.0000` | `0.0227 ± 0.0000` | `0.0000` | `0.3548 ± 0.0035` |
| **`fedavg_tuned` (`R8`)** | **`FEDERATED PLAINTEXT (STAGE 5)`** | 3 (`42–44`) | **`0.2887 ± 0.0073`** | **`0.9094`** | `0.0228` | `0.3333` | **`0.1851 ± 0.0215`** | **`0.1082`** | `0.3652 ± 0.0012` |
| `centralized_source_confirmed_ref` | `NON-PRIVATE POOLED REFERENCE (R8)` | 3 (`42–44`) | `0.3434 ± 0.0165` | `0.9160` | `0.0197` | `0.3590` | `0.1596 ± 0.0111` | `0.0714` | `0.4084 ± 0.0058` |
| `centralized_pooled_ref` | `NON-PRIVATE POOLED REFERENCE (FULL)` | 3 (`42–44`) | `0.4101 ± 0.0297` | `0.9392` | `0.0219` | `0.3974` | `0.2124 ± 0.0551` | `0.0476` | `0.5657 ± 0.0094` |
| `ckks_fedavg_after` | `FEDERATED CKKS ENCRYPTED` | — | *`PENDING_PERSON2_CKKS`* | — | — | — | — | — | — |

> **Key `Test_Jun` Takeaway:** `fedavg_tuned` (`source_boost8x_fedprox`) lifts mean recipient emerging ATO recall **`8.15×`** over `fedavg_baseline` (`0.1851 ± 0.0215` vs. `0.0227 ± 0.0000`), achieves `3/3` seed adaptation (`R8`), eliminates worst-bank collapse (`0.1082 ± 0.0245` vs. `0.0000`), and raises pooled AP (`0.2887 ± 0.0073` vs. `0.2540 ± 0.0082`), while exhibiting `2.28% ± 0.08%` pooled FPR under `May -> Jun` drift (`Proposal §05` confirmation-timing privacy caveat documented in §7).

---

## 6. Storage & Git-Exclusion / Large Artifact Guidance

Per [`.gitignore`](.gitignore) and measured live workspace disk footprints:

| Category | Paths | Disk Footprint | Git Tracked? | Guidance |
|---|---|---:|---|---|
| **Code, Configs & Schemas** | `src/`, `data/generators/`, `data/schemas/`, `configs/`, `tests/`, `requirements.txt` | `configs/` `0.06 MB` (`64,611` B) | **Yes** | Keep all deterministic configs, contracts, and source code versioned in Git |
| **Docs & Vector SVGs** | `docs/*.md`, `docs/handoffs/*.md`, `docs/plots/*.svg`, `memory-bank/` | `docs/` `0.35 MB` (`370,487` B) | **Yes** | Pure-Python SVGs are lightweight text XML and stay tracked in Git |
| **Evaluation Summaries** | `evaluation/results/*.json` | `4.62 MB` (`4,841,130` B; `stage5_test_results.json` = `2.68 MB`) | **Yes** | Small/medium JSON audit records supporting paper tables and Research Lab UI |
| **Generated Raw CSVs** | `data/raw/*.csv` | `11.51 MB` (`12,065,564` B) | **No** (`.gitignore`) | Regenerate deterministically with `python -m data.generators` |
| **Versioned Data & Parquet** | `data/versions/dataset_v1/` & `dataset_v2/` | `82.44 MB` (`14.12 MB` + `68.32 MB`; `86,441,302` B) | **No** (`.gitignore`) | Regenerate via Stage 1 + 2 + 4 CLIs or distribute via shared release archive verified against `manifest.json` |
| **Binary Checkpoints & Exports** | `models_export/` (`handoff_p2/`, `provisional_mlp_v1/`, `stage3_checkpoints/`, `fraud_model_v1/`), `*.joblib`, `*.pkl` | `0.23 MB` (`242,350` B) | **No** (`.gitignore`) | Binary `.pt` artifacts stay outside Git; verify via Stage 6 [`configs/artifact_manifest_v1.json`](configs/artifact_manifest_v1.json) |
| **Local Environments & DBs** | `.venv/`, `__pycache__/`, `.pytest_cache/`, `.env`, `*.db`, `*.sqlite`, `postgres_data/`, `*.log` | — | **No** (`.gitignore`) | Never commit credentials, private keys, TenSEAL secret keys, or local DB snapshots |

---

## 7. Threats to Validity & Honest Limitations

1. **Synthetic Calibrated Simulator vs. Real Banking Logs:** `dataset_v1` (`104,924` rows, `1.3152%` fraud) and `dataset_v2` are generated from configurable simulation assumptions ([`configs/dataset_v1.json`](configs/dataset_v1.json), [`docs/dataset_specification.md`](docs/dataset_specification.md)), not proprietary NPCI/RBI or commercial bank transaction logs. Results have not yet been evaluated on a public external fraud benchmark.
2. **Non-IID Concentration, `Kotak` Dominance & Silo Disparities:** The 5 silos differ deliberately across volume (`SBI` `32,914` vs. `Kotak` `5,999`), median amounts (`SBI` INR `39,780.54` vs. `Kotak` INR `4,439.89`), and fraud prevalence (`SBI` `0.77%`, `HDFC` `0.90%` vs. `Kotak` `4.80%`). On `Test_Jun`, `Kotak` accounts for only **`6.12%`** of rows (`1,232/20,117`) yet **`23.18%`** of fraud (`67/289`, `5.44%` prevalence), **`32.56%`** (`28/86`) of all ATO events, and **`46.67%`** (`28/60`) of recipient ATO events. Leave-`Kotak`-out checks ([`evaluation/results/stage5_ablations_error_analysis.json`](evaluation/results/stage5_ablations_error_analysis.json)) show macro AP shifting `0.3228 -> 0.2846` across all 5 banks (`0.3373 -> 0.2912` across recipients) and recipient ATO recall shifting `0.1656 -> 0.1494`. Conversely, `local_only_before` averages `0.0465 ± 0.0342` recipient ATO recall (`HDFC 0.0952`, `ICICI 0.0909`, `Kotak 0.0000`, `SBI 0.0000`, `worst = 0.0000`), whereas `fedavg_tuned` eliminates worst-bank collapse (`0.1851 ± 0.0215` recipient mean, `0.1082 ± 0.0245` worst-bank floor; `ICICI 0.0909` ATO recall and `SBI 0.1524` AP on `seed=42`), underscoring why both macro means and worst-bank floors are reported.
3. **Plaintext PyTorch Simulation vs. Live Flower + TenSEAL CKKS & Confirmation-Timing Privacy:** Stage 4 and Stage 5 FL runs (`fedavg_baseline`, `fedavg_tuned` = `source_boost8x_fedprox`) are deterministic CPU PyTorch simulations; `ckks_fedavg_after` remains `PENDING_PERSON2_CKKS`. Live Flower client/server round latency, TenSEAL CKKS ciphertext expansion (`4,289` parameters require `2` chunks at `poly_modulus_degree=8192` or `1` ciphertext at `16384`), and homomorphic rescaling precision impact await Person 2's `--ckks-json` / `--ckks-ckpt` runs. Moreover, per `Proposal §05`, increasing `Axis`'s scalar weight from `0.20` (`R1..R4`) to `0.6667` (`R5..R8`) after source confirmations arrive reveals *which* bank confirmed emerging fraud and *when*, so production deployment under an honest-but-curious coordinator requires protected/oblivious scalar weighting.
4. **`Val_May` Threshold Freezing & `Test_Jun` Temporal Drift (`2.28%` Pooled FPR):** Calibrating thresholds strictly on `Val_May` (`max_fpr=0.02`) keeps `Test_Jun` micro bank-threshold FPR at `1.99%` (`HDFC 1.40%`, `ICICI 1.91%`), yet `May -> Jun` `+0.04` UPI drift and `1.10x` amount inflation push `fedavg_tuned` pooled FPR slightly above `2.0%` to **`2.28% ± 0.08%`** (`2.17% ± 0.03%` recipient mean, with `Kotak 3.00%`, `SBI 2.41%`, `Axis 2.17%` on `seed=42`). False positives span `168` `new_beneficiary_only` (`42.64%`), `14` `both_zscore_ge2_and_new_benef` (`3.55%`), `25` `high_zscore_only` (`6.35%`), and `187` `other_genuine` (`47.46%`)—demonstrating that longitudinal deployments require periodic validation threshold recalibration and analyst triage.
5. **Shallow MLP Capacity & Bank-Local Structural Blindness:** `FedShieldMLP` (`33 -> 64 -> 32 -> 1`, `4,289` parameters, zero `BatchNorm`/`LayerNorm`) trades single-split pooled AP (`0.2887 ± 0.0073` for `fedavg_tuned`, `0.4101 ± 0.0297` for `centralized_pooled_ref`) compared to non-private centralized `Random Forest` (`0.4743`) / `XGBoost` (`0.4648`) in order to support linear-additive CKKS aggregation without tree-split branching. Moreover, strictly bank-local single-row features cannot observe cross-bank multi-hop or multi-sender patterns (`fan_in` `100.00%` FN, `possible_mule_network` `100.00%` FN), requiring Person 3's local graph/rule engine while motivating Person 2's encrypted rare-pattern prototype FL extensions so transfer needs neither high-multiplier source boosting nor centralized pooling.
