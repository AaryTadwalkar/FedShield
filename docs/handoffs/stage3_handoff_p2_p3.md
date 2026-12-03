# FedShield Stage 3 Team Handoff (Person 1 -> Person 2 & Person 3)

**Date:** 2026-11-30  
**Stage:** Stage 3 — Baseline Models and Shared PyTorch MLP  
**Model Contract Status:** Frozen (`MODEL_CONTRACT_v1` `v1.0.0`) for FL integration; Person 3 checkpoint marked **PROVISIONAL** until Stage 6.

---

## 1. Handoff to Person 2 (Federated Learning & Privacy)

```text
Deliverable:   Frozen Shared PyTorch MLP Contract, Initial Weights, DataLoaders & Test Batch
Version:       MODEL_CONTRACT_v1 (v1.0.0) / feature_contract_v1 (v1.0.0)
Location in repository:
  - Frozen contract docs:  docs/MODEL_CONTRACT_v1.md, configs/model_contract_v1.json
  - MLP implementation:    src/fraud_ml/models/mlp.py (FedShieldMLP)
  - Bank-local DataLoader: src/fraud_ml/data/torch_loaders.py (create_bank_dataloader, compute_pos_weight)
  - Initial weights:       models_export/handoff_p2/initial_mlp_v1.pt
  - MLP & training config: models_export/handoff_p2/mlp_config_v1.json
  - 32-sample test batch:  models_export/handoff_p2/test_batch_v1.pt
  - Local MLP benchmarks:  evaluation/results/stage3_mlp_results.json

How to run/use it:
  1. Instantiate identical clients on every bank by loading initial_mlp_v1.pt:
       model = FedShieldMLP.load_checkpoint("models_export/handoff_p2/initial_mlp_v1.pt", map_location="cpu")
  2. Build bank-local federated preprocessing without pooling raw records:
       stats = [CausalPreprocessor.compute_local_stats(load_bank_split(v2_dir, b, "train")[0]) for b in BANKS]
       prep = CausalPreprocessor.from_federated_stats(stats)
  3. Build bank-local batches & loss weights:
       loader = create_bank_dataloader(v2_dir, bank_id, "train", prep, batch_size=256, shuffle=True, seed=42)
       pos_w = compute_pos_weight(y_train, max_weight=50.0)
  4. Extract/restore flat parameter vectors for FedAvg and TenSEAL CKKS:
       vec = model.get_parameters_vector()    # np.float32, shape (4289,)
       model.set_parameters_vector(agg_vec)   # restores all 6 Linear weight/bias tensors

Expected input:
  X: torch.float32 (B, 33) preprocessed features; y: torch.float32 (B, 1) binary targets.

Expected output:
  Logits (B, 1) compatible with BCEWithLogitsLoss(pos_weight=...); initial test_batch_v1.pt loss = 0.728924.

Known limitations:
  - Parameter vector length is 4,289 (193 scalars over 4,096 slots in CKKS N=8192). Use either
    2 ciphertext chunks at N=8192 or single-ciphertext packing at N=16384.
  - Stage 4 delayed-label release schedule & round-by-round emerging-fraud protocol follow next.

What I need you to verify:
  1. Load initial_mlp_v1.pt + test_batch_v1.pt in your Flower client and confirm forward pass & gradient step match.
  2. Confirm get_parameters_vector() / set_parameters_vector() pack cleanly into your TenSEAL CKKS pipeline.
  3. Confirm bank-local 5-client FedAvg converges cleanly on dataset_v2 train/val splits.
```

---

## 2. Handoff to Person 3 (Application & Integration)

```text
Deliverable:   CPU Inference Service Interface & Provisional Development Checkpoint
Version:       provisional_mlp_v1 (PROVISIONAL until Stage 5/6 final FL model export)
Location in repository:
  - CPU Inference class:   src/fraud_ml/models/inference.py (FedShieldInferenceService)
  - Model package folder:  models_export/provisional_mlp_v1/
      * model.pt
      * preprocessor.json
      * model_config.json
      * threshold_config.json
  - Model contract spec:   docs/MODEL_CONTRACT_v1.md
  - Parity sample vectors: data/versions/dataset_v2/handoffs/sample_features_p3.json

How to run/use it:
  1. Load once at FastAPI startup (CPU-only, zero flwr/tenseal imports):
       from src.fraud_ml.models.inference import FedShieldInferenceService
       svc = FedShieldInferenceService("models_export/provisional_mlp_v1")
  2. Score an incoming transaction + strictly prior bank-local SQLite history DataFrame:
       res = svc.predict_transaction(tx_dict, prior_history_df=history_df)
     Or score precomputed 33-feature vector:
       res = svc.predict_from_features(features_33)

Expected input:
  ScoringTimeTransaction dict (transaction_schema_v1) + prior bank history DataFrame, OR finite 33-float vector.

Expected output:
  {
    "fraud_probability": float,  # in [0.0, 1.0]
    "decision": "FRAUD" | "GENUINE",
    "threshold": 0.6387622952461243,
    "model_version": "provisional_mlp_v1",
    "provisional": true
  }

Known limitations:
  - PROVISIONAL checkpoint uses centralized reference weights (NON-PRIVATE POOLED REFERENCE)
    for app development only; replace with Stage 6 validated federated global model before final demo.
  - Missing/NaN/non-finite inputs raise ValueError cleanly (return HTTP 400/422 in FastAPI).

What I need you to verify:
  1. Load models_export/provisional_mlp_v1 inside FastAPI on CPU and score all 20 sample_features_p3.json payloads.
  2. Confirm invalid/incomplete payloads trigger clean HTTP validation errors via ValueError handling.
  3. Confirm response schema matches your dashboard and simulated ledger integration.
```

---

## 3. Stage 3 Completion Gate Checklist

- [x] Baselines (Logistic Regression, Random Forest, XGBoost) train & evaluate reproducibly from `python -m src.fraud_ml.experiments.run_stage3_baselines` (`train` -> `val` only).
- [x] Compact shared PyTorch MLP (`FedShieldMLP`, `33 -> 64 -> 32 -> 1`, `4,289` params, `0` buffers) selected via validation AUPRC & FL compatibility (`run_stage3_mlp`).
- [x] All 5 bank-local MLP models (`SBI`, `HDFC`, `ICICI`, `Axis`, `Kotak`) + centralized non-private reference trained and saved.
- [x] State-dictionary compatibility, save/load CPU parity, and flat parameter vector round-trip verified (`66 passed` tests across Stages 1–3).
- [x] `MODEL_CONTRACT_v1.md`, `configs/model_contract_v1.json`, Person 2 `handoff_p2/`, and Person 3 `provisional_mlp_v1/` delivered.
