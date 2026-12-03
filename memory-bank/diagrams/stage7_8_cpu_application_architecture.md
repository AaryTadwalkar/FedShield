# Stage 7–8 Architecture: Person 3 Local CPU Application & Privacy Boundary

## System Component & Privacy-Boundary Flow

```mermaid
flowchart LR
    subgraph Clients["Authenticated Callers (API Keys / Bearer)"]
        B["Bank Client (Axis/HDFC/ICICI/Kotak/SBI)\nHeader: X-Bank-Api-Key"]
        OP["Operator Client\nHeader: Authorization Bearer"]
        UI["Streamlit 5-Tab UI (dashboard/app.py)"]
    end

    subgraph API["FastAPI CPU Application (backend/app/)"]
        AUTH["Auth Guard (auth.py)\nDerives bank_id server-side"]
        TX["Transactions Router\nPOST /score | /score-features | /authorize"]
        REV["Review & Alerts Routers\n/review/* | /alerts/* | /accounts/*"]
        SYS["System & Model Lifecycle\nGET /health | /models/active|activate|rollback"]
        FH["FeatureHistoryService\nSTRICT ledger_bank_id == origin_bank_id == auth_bank"]
        MR["ModelRegistry (torch 1-thread CPU)\nProfile A: DEV101 r8_demo_v1\nProfile B: fraud_model_v1"]
        DP["DecisionPolicyService (policy-v1.0.0)\nAPPROVE<0.40 | STEP_UP | HOLD | BLOCK>=0.90"]
        GE["GraphEngineService (300s NetworkX)"]
        MB["MockBankService\nFROZEN > HELD > ACTIVE Precedence"]
        AS["AlertService\nHMAC-SHA256 | 300s TTL | UNIQUE(alert_id, target_bank)"]
    end

    subgraph Storage["Isolated SQLite WAL Databases"]
        DB_DEV["db/fedshield_dev101.db\n(federated_demo_dev101)"]
        DB_RES["db/fedshield_research_v1.db\n(person1_research_v1)"]
        REDIS["Optional Redis Pub/Sub\n(In-process queue default)"]
    end

    B --> AUTH --> TX & REV
    OP --> AUTH --> SYS
    UI --> API
    TX --> FH --> DB_DEV & DB_RES
    TX --> MR --> DP --> MB --> DB_DEV & DB_RES
    TX --> GE --> AS
    AS -.->|"Minimized CrossBankAlertMessage\n(NO trigger_transaction_id, discrete alert_floor_inr)"| REDIS
    AS --> DB_DEV & DB_RES
```

## Graph Mode Isolation (`M1`–`M4` Ablations)

```mermaid
flowchart TD
    REQ["POST /transactions/score"] --> ML["Calibrated ML Ranking Score\nfraud_risk_score + per-bank threshold (M1)"]
    ML --> MODE{"Selected GraphMode"}
    MODE -->|"disabled, w=0.0"| M2["M2_POLICY_ONLY\nPrivacyScope: BANK_LOCAL"]
    MODE -->|"bank_local_alert_relay, w=0.30 (DEFAULT)"| M3["M3_POLICY_BANK_LOCAL_GRAPH\nLocal 300s edges + Incoming Alerts\nBucketed >=0.80*max(floor,inflow)\nPrivacyScope: BANK_LOCAL"]
    MODE -->|"centralized_graph_sim, w=0.30 (STRETCH OPT-IN)"| M4["M4_POLICY_CENTRALIZED_GRAPH_SIM\nIsolated Temp DB Only\nPools 300s Cross-Bank ORIGINATED Edges\nBadge: NON_PRIVATE_CENTRALIZED_SIMULATION"]
```
