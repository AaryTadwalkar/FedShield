# Stage 3 Shared MLP, Baselines & Serving Contract

```mermaid
flowchart TD
    V2["dataset_v2 (train & val ONLY; test locked)"] --> BASE["run_stage3_baselines.py (LR, RF, XGBoost)"]
    V2 --> MLP_EXP["run_stage3_mlp.py"]
    BASE --> REP3["docs/stage3_baseline_report.md + stage3_baselines.json"]

    MLP_EXP --> CAND["Centralized Val Architecture Selection: (64,32) [4,289 params, AP=0.3570] vs (32,16) [AP=0.3474]"]
    CAND --> P2H["models_export/handoff_p2/: initial_mlp_v1.pt, mlp_config_v1.json, test_batch_v1.pt"]
    P2H --> LOCAL["5 Local-Only Bank MLPs (SBI, HDFC, ICICI, Axis, Kotak)"]
    CAND --> CENT["Centralized Reference MLP (NON-PRIVATE POOLED REFERENCE)"]
    CENT --> PROV["models_export/provisional_mlp_v1/ (CPU FedShieldInferenceService, thr=0.6028, provisional=True)"]
    LOCAL --> RES3["evaluation/results/stage3_mlp_results.json"]
    CENT --> RES3
    RES3 --> CONTRACT["docs/MODEL_CONTRACT_v1.md + configs/model_contract_v1.json"]
```
