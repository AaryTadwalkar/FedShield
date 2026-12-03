# Stage 2 Feature, Preprocessing & Split Architecture

```mermaid
flowchart TD
    V1TX["dataset_v1/transactions.csv (9 scoring cols)"] --> CENT["Centralized Scope: engineer_features(full_tx_df)"]
    V1TX --> PART["Partition strictly by bank_id (SBI, HDFC, ICICI, Axis, Kotak)"]
    V1META["dataset_v1/evaluation_metadata.csv + label_mapping_v1.json"] --> LBL["build_label_frame(): binary label + 6 y_pat_*"]

    PART --> BLOCAL["Bank-Local Scope: engineer_features(bank_tx_df)"]
    BLOCAL --> CSPLIT["Chronological Cutoffs (0 campaign crossings)"]
    CENT --> CSPLIT
    LBL --> CSPLIT

    CSPLIT --> TR["train (< 2026-05-01): T0_JanFeb + T1_MarApr"]
    CSPLIT --> VA["val (May 2026)"]
    CSPLIT --> TE["test (Jun 2026) — locked behind include_test=True"]

    TR --> PREP_F["CausalPreprocessor.compute_local_stats() -> from_federated_stats()"]
    TR --> PREP_C["CausalPreprocessor.fit(centralized_train)"]

    BLOCAL --> EXP["bank_exposure_matrix_v1.json (Source: Axis T1 ATO; Recipients: HDFC/ICICI/Kotak/SBI)"]
```
