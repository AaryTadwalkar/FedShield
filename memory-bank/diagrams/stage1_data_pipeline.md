# Stage 1 Architecture & Data Schema Diagrams

## 1. Stage 1 Generation & Validation Pipeline

```mermaid
flowchart TD
    CFG["configs/dataset_v1.json"] --> MAIN["data/generators/__main__.py"]
    MAIN --> PART["partition.py: generate_accounts() + generate_account_latents()"]
    PART --> ACCTS["accounts_df (10,000 accounts, 5 banks, 4 segments)"]
    PART --> LAT["In-memory account_latents (mu, tx_lambda)"]
    ACCTS --> GEN["genuine.py: base tx + bursts + legit fan-out/fan-in hard negatives"]
    LAT --> GEN
    ACCTS --> FRD["fraud_scenarios.py: 6 FedShield patterns + mule victims"]
    LAT --> FRD
    GEN --> MERGE["Combine genuine + victim + fraud rows"]
    FRD --> MERGE
    MERGE --> CAL["overlap.py: Contract J calibration (>=0.95 amount & hour)"]
    CAL --> SORT["Chronological sort + TXN_{8d}_{8hex} IDs"]
    SORT --> VAL["Quality, Contract B, fan_out/fan_in/mule verification"]
    VAL --> RAW["data/raw/ (synthetic_transactions.csv, accounts.csv, GENERATION_NOTES.md)"]
    VAL --> V1["data/versions/dataset_v1/ (transactions.csv, evaluation_metadata.csv, dev sample, P3 JSON, manifest.json)"]
    VAL --> PROF["profiling.py -> docs/dataset_profiling_report.md + docs/plots/*.svg"]
```

## 2. Scoring-Time vs Evaluation-Only Data Separation (`transaction_schema_v1.json`)

```mermaid
erDiagram
    ACCOUNTS {
        string account_id PK
        string bank_id
        string customer_segment
    }
    SCORING_TRANSACTIONS {
        string transaction_id PK
        string timestamp
        string bank_id
        string sender_account_id FK
        string receiver_account_id FK
        float amount
        string currency
        string transaction_type
        string merchant_category
    }
    EVALUATION_METADATA {
        string transaction_id PK
        int label
        string fraud_type
        string pattern_tags
        string campaign_id
    }
    ACCOUNTS ||--o{ SCORING_TRANSACTIONS : "sender / receiver"
    SCORING_TRANSACTIONS ||--|| EVALUATION_METADATA : "1-to-1 offline join"
```
