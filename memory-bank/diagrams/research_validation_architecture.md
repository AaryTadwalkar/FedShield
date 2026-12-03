# Research Validation Multi-Population & Diagnostic Architecture (`DEC-013`)

```mermaid
flowchart TD
    V1["Frozen v1 Contracts (33 Features, FedShieldMLP 33->64->32->1, 37/37 SHA-256 Intact)"] --> SUITE["build_research_suite.py"]
    CFG["configs/dataset_research_v1.json (20k accounts, independent_fraud_senders=true)"] --> SUITE

    SUITE --> DEV1["development_populations/dev_pop_seed_101 (seed=101, 208,927 tx, 1,200 campaigns)"]
    SUITE --> DEV2["development_populations/dev_pop_seed_102 (seed=102, 208,899 tx, 1,202 campaigns)"]
    SUITE --> SEAL["sealed_final_evaluation/eval_pop_seed_999_SEALED (seed=999, 209,529 tx, 1,198 campaigns)"]

    DEV1 --> SC["3 Configurable all_banks Scenarios (Axis ATO, SBI+HDFC ATO, HDFC rapid_burst + feeds/)"]
    DEV2 --> SC
    SEAL --> LOCK["sealed_evaluation_lock.json (151 files hashed, untouched_by_tuning=true, model_evaluations_run=0)"]

    SC --> BENCH["benchmark_dev_scenarios (Val_May threshold -> Test_Jun, DEV101/DEV102 ONLY)"]
    DIAG["investigate_known_pattern_limits.py (Val_May ONLY on dataset_v2)"] --> REPORT["RESEARCH_VALIDATION_UPGRADE_REPORT.md + DIAGNOSTIC_KNOWN_PATTERN_PERFORMANCE.md"]
    BENCH --> BUNDLE["deliverables/ Bundle (v1_verified_frozen, development_populations, sealed_final_evaluation, configs, code_and_tests, reports, SHA256_ARTIFACT_INDEX.json)"]
    LOCK --> BUNDLE
    REPORT --> BUNDLE
```
