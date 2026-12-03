# Stage 6 — Deployment Export, CKKS Hot-Swap & Integration Architecture

```mermaid
flowchart LR
    S5["Stage 5 Winner - source_boost8x_fedprox (seed=42, R1..R8) + Federated R1 CausalPreprocessor"] --> VAL["Val_May Calibration (include_test=False, FPR <= 0.02, pooled + per-bank thresholds)"]
    P2["Person 2 Future Hook - --ckks-ckpt ckks_global_r8.pt (Flower + HE Encryption)"] -. Optional Hot-Swap .-> EXP
    VAL --> EXP["export_stage6_package.py (Zero flwr/tenseal Runtime)"]
    EXP --> PKG["models_export/fraud_model_v1/ (model.pt, preprocessor.json, model_config.json, threshold_config.json, feature_contract.json, label_mapping.json, version_metadata.json)"]
    PKG --> SVC["FedShieldInferenceService (CPU eval mode, train-serving parity)"]
    SVC --> CHK["6/6 CPU Integration Checks (stage6_integration_checks.json, stage6_integration_validation.md, stage6_regression_p3.json)"]
    CHK --> MAN["configs/artifact_manifest_v1.json (SHA-256 Registry) + PERSON1_README.md + PAPER_PERSON1_SECTIONS.md"]
    CHK --> P3["Person 3 FastAPI & Dashboard (/predict + Rule/Graph Explainer + Research Lab UI)"]
```

## Notes
- `export_stage6_package.py` guarantees zero `Test_Jun` participation in preprocessing, model training, threshold calibration, or Person 3 regression payloads (`test_split_touched: false`).
- Passing `--ckks-ckpt <path>` hot-swaps encrypted-trained global weights cleanly into `models_export/fraud_model_v1/` while recalculating `Val_May` thresholds, running all 6 CPU checks, and updating `configs/artifact_manifest_v1.json`.
