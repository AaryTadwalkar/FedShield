# FedShield Stage 6 — Production Package Export & CPU Integration Validation

**Model Version:** `fraud_model_v1` (`provisional: false`)  
**Selected Stage 5 Config:** `source_boost8x_fedprox` (`seed=42`, `R1..R8`)  
**Dataset / Contracts:** `dataset_v2` / `feature_contract_v1` (`1.0.0`) / `MODEL_CONTRACT_v1` (`1.0.0`)  
**CKKS Integration Status:** `PENDING_PERSON2_CKKS` (`no_flwr_tenseal_runtime_required: true`)  
**Overall Integration Status:** **`PASS`** (`6/6` checks passed)  
**Check Results JSON:** [`evaluation/results/stage6_integration_checks.json`](../evaluation/results/stage6_integration_checks.json)  
**Person 3 Regression Fixtures:** [`data/versions/dataset_v2/handoffs/stage6_regression_p3.json`](../data/versions/dataset_v2/handoffs/stage6_regression_p3.json)

---

## 1. Phase 6.1 — Exported Inference Package (`models_export/fraud_model_v1/`)

All 7 artifacts were exported strictly without fitting or thresholding on held-out `Test_Jun` (`include_test=False` during `R1` federated `CausalPreprocessor` fitting, `R1..R8` training, and `Val_May` operating-point calibration).

| File | Purpose | SHA-256 Digest |
|---|---|---|
| [`model.pt`](../models_export/fraud_model_v1/model.pt) | Co-versioned Stage 6 runtime artifact | `e47d534316c3909fb937f8f0f47425e19195fffd3549497a987676c6b378a182` |
| [`model_config.json`](../models_export/fraud_model_v1/model_config.json) | Co-versioned Stage 6 runtime artifact | `15f2218dce15ff2d9afcba5fd56803d8dea59307fd889482402cea2f2a1724fc` |
| [`preprocessor.json`](../models_export/fraud_model_v1/preprocessor.json) | Co-versioned Stage 6 runtime artifact | `a54b1331e100dba455bc0362c8ccf1cf6049ce6f69229d1764ceb1d09171247b` |
| [`threshold_config.json`](../models_export/fraud_model_v1/threshold_config.json) | Co-versioned Stage 6 runtime artifact | `4ac13253dca16bef59b014a664dab5e3671f7e27fd163a63bdc23efecaf99028` |
| [`feature_contract.json`](../models_export/fraud_model_v1/feature_contract.json) | Co-versioned Stage 6 runtime artifact | `36402ff7cf977a888173ce8cbbf97fba6d5dfd077eddff35eeaf077a87c37df3` |
| [`label_mapping.json`](../models_export/fraud_model_v1/label_mapping.json) | Co-versioned Stage 6 runtime artifact | `39a385e0a6530ab074058662f36a879f10fa8db8ebb693193bb392797a0cbbee` |
| [`version_metadata.json`](../models_export/fraud_model_v1/version_metadata.json) | Export provenance & SHA-256 registry of the 6 core runtime files (self-hash excluded; tracked in [`configs/artifact_manifest_v1.json`](../configs/artifact_manifest_v1.json)) | `ae95400c4830a876bb40ae50d362a9f192f775b536f8a12e78ac84274582b684` |

### Frozen `Val_May` Operating Thresholds (`max_fpr <= 0.02`, `test_split_touched: false`)

- **Pooled `Val_May` Threshold:** `0.634094238281` (Val Recall `0.459144`, Val FPR `0.018849`, Val Precision `0.234592`, Val AP `0.372220`)

| Bank Scope | `Val_May` Threshold | Val Recall | Val FPR | Val Precision | Val AP | Val ATO Recall |
|---|---:|---:|---:|---:|---:|---:|
| `Axis` | `0.680509984493` | `0.292683` | `0.010836` | `0.363636` | `0.293966` | `0.238095` |
| `HDFC` | `0.687251448631` | `0.521739` | `0.012611` | `0.220183` | `0.418179` | `0.400000` |
| `ICICI` | `0.611567139626` | `0.538462` | `0.018786` | `0.309735` | `0.474781` | `0.368421` |
| `Kotak` | `0.686057150364` | `0.480769` | `0.007149` | `0.757576` | `0.569909` | `0.352941` |
| `SBI` | `0.668683826923` | `0.433962` | `0.016057` | `0.181102` | `0.263663` | `0.625000` |

---

## 2. Phase 6.2 — Six Integration Validation Checks (CPU-Only `FedShieldInferenceService`)

| # | Validation Check | Status | Key Measured Evidence |
|---:|---|---|---|
| 1 | Feature ordering parity | **PASS** | `n_features=33`, reordered DF/dict max diff `0.000e+00` |
| 2 | Scaling & missing-value parity | **PASS** | `n_samples=29284`, scaler diff `0.000e+00`, raw-tx vs feature-vec diff `0.000e+00`, cold-start verified |
| 3 | Score / array shape & output contract | **PASS** | 6 single shapes -> `dict`; 5 batch shapes -> `list[dict]`; `model_version=fraud_model_v1`, `provisional=false` |
| 4 | Threshold & pattern label consistency | **PASS** | Boundary flip verified (`< thr -> GENUINE`, `>= thr -> FRAUD`; live bisected `0.634094179` vs `0.634094238`) |
| 5 | CPU-only reference numerical parity | **PASS** | `flwr` imported=`False`, `tenseal` imported=`False`, direct CPU vs service diff `0.000e+00`, `Test_Jun` max diff `0.000e+00` |
| 6 | Graceful failure on invalid inputs | **PASS** | `9/9` invalid inputs raised expected `ValueError` / `FileNotFoundError` |

### 2.1 Stage 5 `Test_Jun` Reproduction Parity (`seed=42`, `fedavg_tuned`)

| Metric | Exported `fraud_model_v1` Service | Stage 5 `seed=42` Reference | Abs Diff |
|---|---:|---:|---:|
| `pooled_val_threshold` | `0.634094` | `0.634094` | `0.000e+00` |
| `pooled_ap` | `0.280314` | `0.280314` | `0.000e+00` |
| `pooled_roc_auc` | `0.910473` | `0.910473` | `0.000e+00` |
| `pooled_fpr` | `0.022493` | `0.022493` | `0.000e+00` |
| `pooled_precision` | `0.216169` | `0.216169` | `0.000e+00` |
| `pooled_recall` | `0.425606` | `0.425606` | `0.000e+00` |
| `pooled_f1` | `0.286713` | `0.286713` | `0.000e+00` |
| `pooled_emerging_recall` | `0.279070` | `0.279070` | `0.000e+00` |
| `source_emerging_recall` | `0.307692` | `0.307692` | `0.000e+00` |
| `mean_recipient_emerging_recall` | `0.165584` | `0.165584` | `0.000e+00` |
| `worst_recipient_emerging_recall` | `0.090909` | `0.090909` | `0.000e+00` |

### 2.2 Invalid Input Failure Verification (`Check 6`)

| Case | Expected Exception | Raised Exception | Captured Error Message |
|---|---|---|---|
| `missing_feature_column` | `ValueError` | `ValueError` | `Missing feature columns: ['amount']` |
| `wrong_1d_vector_length` | `ValueError` | `ValueError` | `Expected 33 features, got shape (10,).` |
| `nan_value` | `ValueError` | `ValueError` | `Feature matrix contains NaN or Inf values.` |
| `inf_value` | `ValueError` | `ValueError` | `Feature array contains NaN or Inf values.` |
| `non_numeric_feature_string` | `ValueError` | `ValueError` | `Feature 'amount' must be a finite real numeric scalar, got str.` |
| `bool_feature` | `ValueError` | `ValueError` | `Feature 'amount' must be a finite real numeric scalar, got bool.` |
| `missing_required_raw_tx_field` | `ValueError` | `ValueError` | `Missing required transaction fields: ['amount']` |
| `empty_batch` | `ValueError` | `ValueError` | `Input feature DataFrame cannot be empty.` |
| `missing_package_artifact` | `FileNotFoundError` | `FileNotFoundError` | `Missing inference artifact: <TEMP>\fedshield_missing_pkg_check\model.pt` |

---

## 3. Person 3 CPU Regression Fixtures (`stage6_regression_p3.json`)

| `case_id` | Bank | Amount (INR) | Expected `fraud_probability` | Expected `decision` |
|---|---|---:|---:|---|
| `reg_01_genuine_p2p_established` | `SBI` | `1850.00` | `0.068095` | `GENUINE` |
| `reg_02_genuine_retail_routine` | `HDFC` | `3420.50` | `0.063304` | `GENUINE` |
| `reg_03_genuine_salary_corporate` | `ICICI` | `48000.00` | `0.075408` | `GENUINE` |
| `reg_04_high_risk_velocity_burst` | `Kotak` | `85000.00` | `0.989263` | `FRAUD` |
| `reg_05_high_risk_ato_offpeak_probe_drain` | `Axis` | `94500.00` | `0.869053` | `FRAUD` |
| `reg_06_high_risk_rapid_fanout_new_beneficiaries` | `HDFC` | `78500.00` | `0.986728` | `FRAUD` |

### FastAPI Consumption Snippet (Person 3)

```python
from src.fraud_ml.models.inference import FedShieldInferenceService

svc = FedShieldInferenceService.from_package_dir("models_export/fraud_model_v1")
resp = svc.predict_transaction(tx_dict, prior_history_df=prior_history_df)
```

- **CKKS Hot-Swap Note (Person 2):** Pass `--ckks-ckpt <path_to_ckks_fedshield_mlp.pt>` to `python -m src.fraud_ml.experiments.export_stage6_package` to swap encrypted FL weights cleanly into `models_export/fraud_model_v1/` and flip `ckks_integration_status` to `VERIFIED_CKKS`.
