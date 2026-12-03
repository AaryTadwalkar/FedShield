# Stage 4 Emerging-Fraud Protocol & Delayed Review Pipeline

```mermaid
flowchart TD
    V2["dataset_v2 train (Jan-Apr; test Jun LOCKED)"] --> T0["R1-R3 Pre-Emergence (T0_JanFeb, 0 ATO everywhere)"]
    T0 --> SCORER["CausalPreEmergenceScorer (FedShieldMLP T0 OOF + rule)"]
    V2 --> AXT1["Axis T1_MarApr Stream (3,384 tx: 43 ATO, 48 known, 3,293 genuine)"]
    SCORER --> SIM["DelayedReviewSimulator (Seeds 42, 43, 44)"]
    AXT1 --> SIM
    SIM -->|"Flagged: 48h Triage (<=25/day)"| CONF["Confirmed ATO + Reject FP"]
    SIM -->|"Unflagged: 168h Customer Dispute"| CONF
    SIM -->|"Confirmed > Apr 30"| PEND["PENDING_POST_T1 Holdout (2-3 ATO excluded)"]
    CONF --> MAN["round_manifests_seed_{42,43,44}.json (R4: 0 ATO -> R5..R8: 7..41 Axis ATO; 0 at recipients)"]
    MAN --> P2["Person 2: FedAvg & CKKS Protocol (load_round_bank_dataloader)"]
    MAN --> RUN4["run_stage4_protocol.py -> Val_May ONLY"]
    RUN4 --> EVAL["emerging_metrics.py + stage4_protocol_val_results.json"]
    SIM --> P3R["stage4_replay_p3.json & .csv (43 Axis T1 + Recipient Val_May events)"]
```
