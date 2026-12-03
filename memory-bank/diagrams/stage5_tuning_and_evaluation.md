# Stage 5 Validation Tuning & Held-Out `Test_Jun` Pipeline

```mermaid
flowchart TD
    V2T["dataset_v2 (train + Val_May ONLY; include_test=False)"] --> TUNE["run_stage5_tuning.py (9 FL + 5 MLP + 7 Classical trials)"]
    TUNE --> LOG["evaluation/results/stage5_tuning_log.json (test_split_touched=false)"]
    TUNE --> CFG["configs/stage5_final_config.json (Winner: equal_client_fedprox, 1/K, mu=0.05, ep=4)"]
    CFG --> EVAL["run_stage5_evaluation.py (Seeds 42, 43, 44)"]
    VAL["Val_May -> select_threshold_for_max_fpr(max_fpr=0.02)"] -->|"Frozen Thresholds (No Test Tuning)"| TEST["Test_Jun (19,954 rows, 290 fraud, 96 ATO)"]
    EVAL --> VAL
    EVAL --> TEST
    TEST --> RES["stage5_test_results.json + PENDING_PERSON2_CKKS hook"]
    TEST --> ABL["stage5_ablations_error_analysis.json (7 groups + FP/FN + Kotak check)"]
    RES --> PLOTS["stage5_plots.py -> 5 XML SVGs in docs/plots/"]
    ABL --> PLOTS
    RES --> DOCS["docs/stage5_evaluation_report.md + stage5_ablation_error_analysis.md"]
    ABL --> DOCS
```
