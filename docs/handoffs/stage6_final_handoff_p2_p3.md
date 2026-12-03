# FedShield Stage 6 Final Team Handoff (Person 1 -> Person 2 & Person 3)

**Date:** 2026-12-01 (post-system-audit verified)  
**Stage:** Stage 6 — Final Model Export, CPU Integration Validation, Reproducibility & Paper Sections  
**Production Model Version:** `fraud_model_v1` (`provisional: false`, `source_boost8x_fedprox`, `seed=42`, `R8`)  
**CKKS Integration Status:** `PENDING_PERSON2_CKKS` (`no_flwr_tenseal_runtime_required: true`)  
**Stage 6 Test Suite Status:** `104 passed` across `tests/unit/` (`12 passed` in `test_stage6_exports.py`; `6/6` integration checks `PASS`)

---

## 1. Handoff to Person 2 (Federated Learning & Privacy)

```text
Deliverable:   Stage 6 Final Package Exporter (`--ckks-ckpt` Hot-Swap), Checksum Manifest & Paper Methodology
Version:       fraud_model_v1 (model_contract v1.0.0 / emerging_ato_v1 v1.0.0 / artifact_manifest_v1 v1.0.0)
Location in repository:
  - Stage 6 Export & Hot-Swap CLI:  src/fraud_ml/experiments/export_stage6_package.py
  - Shared FL/Path Helper Kernel:   src/fraud_ml/experiments/fl_helpers.py
  - Exported Bundle Reference:      models_export/fraud_model_v1/ (7 files, 4,289 params, 0 buffers)
  - Stage 5 Result Hook (`--ckks-json`): src/fraud_ml/experiments/run_stage5_evaluation.py
  - Frozen Config & Init Weights:   configs/stage5_final_config.json, models_export/handoff_p2/initial_mlp_v1.pt
  - Reproducibility & Paper Docs:   PERSON1_README.md, docs/PAPER_PERSON1_SECTIONS.md
  - Artifact Checksum Registry:     configs/artifact_manifest_v1.json

How to run/use it:
  1. Run Flower + TenSEAL CKKS across seeds [42, 43, 44] matching `configs/stage5_final_config.json["fedavg_tuned"]`:
     - Winner (`source_boost8x_fedprox`): source_boost 8.0 on confirmed Axis rounds (0.6667 post-R5 Axis wt),
       FedProx mu = 0.01, lr = 0.001, local_epochs = 3, max_pos_weight = 50.0 (plus unboosted `sample_fedprox_mu05` check).
     - Save decrypted R8 global FedShieldMLP state via `FedShieldMLP.save_checkpoint(...)`.
  2. Merge live CKKS Test_Jun evaluation & overhead metrics into unified Stage 5 tables/SVGs:
       .\.venv\Scripts\python.exe -m src.fraud_ml.experiments.run_stage5_evaluation --ckks-json <ckks_results.json>
  3. Hot-swap your verified CKKS checkpoint cleanly into Person 3's serving bundle without touching API code:
       .\.venv\Scripts\python.exe -m src.fraud_ml.experiments.export_stage6_package --ckks-ckpt <ckks_global_r8.pt>
     This re-calibrates Val_May thresholds (max_fpr <= 0.02, zero Test_Jun leakage), flips
     `ckks_integration_status` to `VERIFIED_CKKS`, re-runs all 6 CPU checks, and refreshes `configs/artifact_manifest_v1.json`.

Expected input:
  Decrypted global R8 `FedShieldMLP` (`33 -> 64 -> 32 -> 1`, 4,289 params, 0 buffers) `.pt` checkpoint
  and validated CKKS Test_Jun JSON metrics (`--ckks-json`: `pooled_test`, `by_bank`, optional `per_seed` & `pr_curve`).

Expected output:
  Drop-in `models_export/fraud_model_v1/` with `ckks_integration_status = "VERIFIED_CKKS"`, updated
  `stage6_integration_checks.json` (`6/6 PASS`), updated `configs/artifact_manifest_v1.json`, and
  complete `ckks_fedavg_after` comparisons for `docs/PAPER_PERSON1_SECTIONS.md`.

Known limitations:
  - Current `fraud_model_v1/model.pt` exports the Stage 5 validated plaintext `source_boost8x_fedprox`
    global weights (`seed=42`, federated `R1` scaler over `n_samples=29,284`); CKKS ciphertext latency/byte overhead
    and rescaling noise await your Flower + TenSEAL benchmark (`PENDING_PERSON2_CKKS`).

What I need you to verify:
  1. Run `.\.venv\Scripts\python.exe -m src.fraud_ml.experiments.export_stage6_package --ckks-ckpt <ckpt.pt>`
     and confirm `stage6_integration_checks.json` remains `PASS` (`6/6`).
  2. Report genuine TenSEAL `N=8192` / `N=16384` latency, payload bytes, and Test_Jun metrics via `--ckks-json`.
```

---

## 2. Handoff to Person 3 (Application & Integration)

```text
Deliverable:   Production CPU Inference Bundle `models_export/fraud_model_v1/` & Validated FastAPI Contract
Version:       fraud_model_v1 (provisional: false, Val_May pooled threshold = 0.63409423828125)
Location in repository:
  - Inference Bundle (7 files):     models_export/fraud_model_v1/{model.pt, model_config.json,
                                    preprocessor.json, threshold_config.json, feature_contract.json,
                                    label_mapping.json, version_metadata.json}
  - CPU Service Entrypoint:         src/fraud_ml/models/inference.py (`FedShieldInferenceService`)
  - Regression Fixtures (6 cases):  data/versions/dataset_v2/handoffs/stage6_regression_p3.json
  - Integration Test Report:        docs/stage6_integration_validation.md
  - Integration Check JSON:         evaluation/results/stage6_integration_checks.json
  - Checksum & Setup Guides:        configs/artifact_manifest_v1.json, PERSON1_README.md

How to run/use it:
  1. Initialize once at FastAPI startup on CPU (zero `flwr` or `tenseal` runtime requirement):
       from src.fraud_ml.models.inference import FedShieldInferenceService
       svc = FedShieldInferenceService.from_package_dir("models_export/fraud_model_v1")
  2. Score live transactions with bank-local causal history:
       result = svc.predict_transaction(tx_dict, prior_history_df=prior_history_df)
     Catch `ValueError` (including float32 overflow, bool/complex types, NaN/Inf, missing fields) and map to HTTP 400 / 422.
  3. Assert CI/API startup parity against `stage6_regression_p3.json` (`max_parity_tolerance = 1e-6`,
     zero Test_Jun labels or hidden ground-truth keys in input payloads).
  4. Verify SHA-256 package/config digests against `configs/artifact_manifest_v1.json`.

Expected input / output:
  Input:  `ScoringTimeTransaction` raw dict (`transaction_schema_v1.json` v1.0.0) + prior bank history DataFrame,
          or 33-dimensional finite real numeric feature input matching `FEATURE_COLUMNS`.
  Output: `{"fraud_probability": float, "decision": "FRAUD"|"GENUINE", "threshold": 0.63409423828125,
           "model_version": "fraud_model_v1", "provisional": false}`.

Known limitations:
  - Pair ML scores with your local graph/rule explainer for cross-bank `fan_in` (`100.00%` FN) and
    multi-hop `possible_mule_network` (`100.00%` FN), plus alert triage on unseen-beneficiary transfers
    (`182/394 = 46.19%` of per-bank FPs) and longitudinal threshold monitoring under temporal drift.
  - Weights can be refreshed seamlessly via `--ckks-ckpt` once Person 2 finalizes TenSEAL training
    with zero changes to your FastAPI routes or schema.

What I need you to verify:
  1. Confirm FastAPI `/predict` passes all 6 fixtures in `stage6_regression_p3.json` within `1e-6`.
  2. Confirm `/health` exposes `model_version="fraud_model_v1"`, `provisional=false`, and startup
     checksum verification against `configs/artifact_manifest_v1.json`.
```

---

## 3. Stage 6 Completion Gate Checklist

- [x] **Phase 6.1:** Exported unified CPU package `models_export/fraud_model_v1/` (`model.pt`, `model_config.json`, `preprocessor.json`, `threshold_config.json`, `feature_contract.json`, `label_mapping.json`, `version_metadata.json`) from validated `source_boost8x_fedprox` (`seed=42`, federated `R1` `CausalPreprocessor` over `29,284` rows, frozen `Val_May <= 2%` FPR thresholds, `0.0` `Test_Jun` reproduction delta vs. Stage 5) with `--ckks-ckpt` hot-swap hook.
- [x] **Phase 6.2:** Signed off all `6/6` CPU integration checks (`stage6_integration_checks.json`, `docs/stage6_integration_validation.md`) and generated `6` schema-validated leakage-free Person 3 regression fixtures (`stage6_regression_p3.json`).
- [x] **Phase 6.3:** Documented complete environment, CLI pipeline, CPU inference usage, plot regeneration, `.gitignore`/storage layout, and SHA-256 manifest in `PERSON1_README.md` & `configs/artifact_manifest_v1.json`.
- [x] **Phase 6.4:** Authored publication-ready methodology, empirical results, ablation/error anatomy, and threats-to-validity sections in `docs/PAPER_PERSON1_SECTIONS.md` aligned with verified Stage 1–5 metrics and `FedShield_Revised_Project_Proposal.docx`.
- [x] **QA Gate:** Full post-audit automated Stage 1–6 test suite passing (`104 passed`, zero failures, zero skips).
