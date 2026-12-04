# FedShield — Privacy-Preserving Collaborative Cross-Bank Fraud Intelligence

**Research Question:** *Can privacy-preserving collaborative learning improve detection of emerging fraud patterns at banks with no prior labelled exposure, while maintaining known-fraud detection and bounding false alerts?*

---

## Project Status Summary

| Component | Status | Scope & Notes |
|---|---|---|
| **Person 1 — Dataset, Features, FL Research & CPU Model Export (Stages 1–6)** | **Complete** | Reproducible `dataset_v1` (`104,924` TXs) & `dataset_v2` (`33` causal bank-local features), baselines, shared `FedShieldMLP (33->64->32->1)`, `emerging_ato_v1` protocol, `source_boost8x_fedprox` `fraud_model_v1` export, multi-population deliverables (`DEV101`, `DEV102`, quarantined `EVAL999`), candidate `deliverables_v2/` (`v2_47_rev2` awaiting optional post-eval freeze), paper draft Sections 1–10, and SHA-256 manifest. |
| **Person 2 — Federated Learning, HE & Stage 5D Artifacts** | **Archived / Integrated** | Delivered frozen Stage 5D CPU demo release (`fedshield_v1_dev101_axis_r8_demo_v1`) and research evidence bundle (`bfv-signed-limb-v1` formal exact proof across `35` trials / `280` rounds / `1,200,920` words; CKKS ReLU divergence diagnosis; `DEV101`/`DEV102`/`EVAL999` tables; `v2_47` Gate 9 stops). *Joint boundary:* `bfv_exact_evidence_v1.json` has `compatible_with_june_cli: false`, and live `flwr`/`tenseal` training runs outside the CPU `.venv`. |
| **Person 3 — CPU FastAPI Backend, Bank-Local Graph/Alerts, Live Eval & Streamlit UI (Stages 1–8)** | **Complete** | Dual profile isolation (`federated_demo_dev101` default + `person1_research_v1`), bank API-key authentication & anti-spoofing, 9-table composite-indexed WAL SQLite schema, causal bank-local feature history (`0.00e+00` Parquet parity), mock bank ledger (`FROZEN > HELD > ACTIVE`), HMAC/TTL/anti-replay cross-bank alert relay, live streaming eval + `M1`–`M4` ablations, replay runner, 5-tab Streamlit dashboard, and full unit/E2E tests (`183/183` passing). |

> **System Completeness:** Every CPU-runnable application component (Person 1 Stages 1–6 ML/data/paper deliverables + Person 2 frozen CPU demo & evidence integration + Person 3 Stages 1–8 backend, DB, graph/alert relay, live evaluation, replay, dashboard, and tests) is **complete and verified**. Only live GPU/distributed `flwr` + `tenseal` training/CLI harmonization (`compatible_with_june_cli: false`) and any future transition from frozen `v1` (`33` features) to `deliverables_v2/` (`v2_47_rev2`) remain outside this local CPU runtime.

---

## System Architecture & Privacy Boundaries

1. **Dual Isolated Runtime Profiles ([`backend/app/config.py`](backend/app/config.py)):**
   - **`federated_demo_dev101`** *(default)*: Person 2's SHA-256-pinned Stage 5D bundle (`fedshield_v1_dev101_axis_r8_demo_v1`, index digest `cdaa2affd041...`), warm-up `2026-01-01` to `< 2026-05-16` (`147,512` rows), evaluation split **`DEV101 late_may`** (`21,453` rows, `268` fraud), `39,962` excluded June rows (`>= 2026-06-01`), `DEV101_*` accounts (`20,000`), and `db/fedshield_dev101.db`.
   - **`person1_research_v1`**: Person 1's `models_export/fraud_model_v1` (`source_boost8x_fedprox`), warm-up `2026-01-01` to `< 2026-06-01` (`84,807` rows), evaluation split **`dataset_v2 Test_Jun`** (`20,117` rows, `289` fraud), `{BANK}_*` accounts (`10,000`), and `db/fedshield_research_v1.db`.
2. **Strict Bank-Silo Isolation & Ledger Separation ([`auth.py`](backend/app/auth.py), [`shared/db_models.py`](shared/db_models.py)):**
   - Bank identity is derived server-side from `X-Bank-Api-Key` / `Authorization: Bearer`; body `bank_id` mismatches fail closed (`403`).
   - `FeatureHistoryService` queries only `ledger_bank_id == origin_bank_id == auth_bank` and `entry_role == "ORIGINATED"` (zero cross-bank raw transaction visibility).
3. **Minimized Cross-Bank Alert Relay vs. Centralized Simulation ([`graph_engine.py`](backend/app/services/graph_engine.py), [`alerts.py`](backend/app/services/alerts.py)):**
   - **`M3_POLICY_BANK_LOCAL_GRAPH` (`PrivacyScope = BANK_LOCAL`, default):** Exchanges only HMAC-SHA256-signed, 300s-TTL, replay-protected (`UNIQUE(alert_id, target_bank)`) `CrossBankAlertMessage` tokens carrying quantized `alert_floor_inr` bins (`[10k, 25k, 50k, 100k, 250k, 500k, 1M]`), opaque `correlation_token_id`, and target-bank-owned `target_account_ids` — never `trigger_transaction_id` or raw external amounts.
   - **`M4_POLICY_CENTRALIZED_GRAPH_SIM` (`Stretch` opt-in):** Executes strictly inside isolated temporary DBs and is permanently badged **`NON_PRIVATE_CENTRALIZED_SIMULATION`**.

---

## Verified Empirical Results (Non-Conflated Across Splits)

> [!NOTE]
> Results below come from separate datasets, populations, and evaluation splits (`dataset_v2 Test_Jun`, `DEV101`/`DEV102`/`EVAL999 late_may`, and live `DEV101 late_may`). Never pool metrics across incompatible profiles.

### 1. Person 1 Offline Research Benchmark — `dataset_v2 Test_Jun` (`20,117` rows, `289` fraud, `86` ATO)

*(3-seed means ± std for DL/FL arms; validation-calibrated `Val_May max_fpr <= 0.02` thresholds; [`docs/PAPER_PERSON1_SECTIONS.md`](docs/PAPER_PERSON1_SECTIONS.md))*

| Arm | Privacy Scope | Pooled AUPRC | ROC-AUC | Test FPR | Source `Axis` ATO Rec | Mean Recip. ATO Rec | Worst Recip. ATO | Mean Recip. Known Macro |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `random_forest` (`seed=42`) | `NON-PRIVATE POOLED REF` | **`0.4743`** | `0.9420` | `0.0158` | `0.3462` | `0.2378` | `0.1429` | `0.4836` |
| `xgboost` (`seed=42`) | `NON-PRIVATE POOLED REF` | `0.4648` | **`0.9465`** | `0.0181` | `0.4615` | `0.2516` | `0.0000` | `0.5581` |
| `local_only_before` | `BANK-LOCAL SILO` | `0.2367 ± 0.0159` | `0.8359` | `0.0224` | `0.0000` | `0.0465 ± 0.0342` | `0.0000` | `0.3730` |
| `fedavg_baseline` (`R8`) | `FEDERATED PLAINTEXT` | `0.2540 ± 0.0082` | `0.8131` | `0.0185` | `0.0000` | `0.0227 ± 0.0000` | `0.0000` | `0.3548` |
| **`fedavg_tuned` (`source_boost8x_fedprox`)** | **`FEDERATED PLAINTEXT`** | **`0.2887 ± 0.0073`** | **`0.9094`** | `0.0228` | **`0.3333`** | **`0.1851 ± 0.0215`** | **`0.1082`** | `0.3652` |
| `centralized_source_confirmed_ref` | `NON-PRIVATE POOLED REF` | `0.3434 ± 0.0165` | `0.9160` | `0.0197` | `0.3590` | `0.1596 ± 0.0111` | `0.0714` | `0.4084` |

### 2. Person 2 HE Exactness Proof & Multi-Population Research Findings

- **CKKS ReLU Divergence (`person2_ckks_reconstruction.md`):** Approximate TenSEAL CKKS introduced binary64 `1-ULP` boundary shifts across `2,451` coordinates even at `2^24` gain, triggering an `SBI` ReLU switch at `R2` (`13 -> ... -> 13,376` gate disagreements by `R8`).
- **Exact Signed-Limb BFV (`bfv-signed-limb-v1`):** Achieved **100% bitwise parity** (`35` trials, `280` rounds, **`1,200,920` bitwise word comparisons** across Stage `4C` (seed 42) and Stage `4D` (seeds 43 and 44) on the shared historical May population, and Stage `5C` on `EVAL999`, `>= 140` noise bits), strictly under *trusted noncolluding in-process roles* (source/count/boost triggers remain observable; `compatible_with_june_cli: false`).
- **Held-Out `EVAL999` Negative Results Preserved Honestly:** `8x` boosted `FedProx` improved recipient emerging recall in all `9` scenario groups on `DEV101`/`DEV102`/`EVAL999`, yet on held-out `EVAL999` single-source **`Axis` ATO** yielded `6.46%` mean recipient recall (`0` detections on `seed=42`) and `possible_mule_network` recipient recall was `0`.

### 3. Person 3 Live API Streaming & `M1`–`M4` Ablation Results ([`docs/PERSON3_SYSTEM_REPORT.md`](docs/PERSON3_SYSTEM_REPORT.md))

#### A. Profile A — `federated_demo_dev101` (`DEV101 late_may`: `21,453` eval rows + `147,512` warm-up; `39,962` Jun excluded)

- **Coverage & Parity:** `unique_scoring_coverage = 1.0000`, `operational_processing_coverage = 1.0000`, `0` errors/rejections, **`0.0` max diff** vs. `v2/banks/{bank}/val_features.parquet` (`n=200`).
- **CPU Throughput & Footprint (`M3`):** `11.14 ms` median latency (`mean 12.38 ms`, `p95 22.61 ms`), `693.64 MB` peak RSS.

| Ablation Mode | Privacy Scope | AUPRC | ROC-AUC | Precision | Recall | FPR | TP / FP | Known Rec. | Emerging ATO (Recip.) | Protected INR | Friction INR |
|---|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|
| `M1_MODEL_ONLY` *(cal. bank thr.)* | `BANK_LOCAL` | `0.4018` | `0.9371` | `0.3068` | `0.5037` | `0.0144` | `135 / 305` | `0.6000` | `0.2037` | `11,943,208.29` | `50,911,738.88` |
| `M2_POLICY_ONLY` *(`w=0.0`, `0.40/0.70/0.90`)* | `BANK_LOCAL` | `0.4018` | `0.9371` | `0.1651` | `0.5410` | `0.0346` | `145 / 733` | `0.6308` | `0.2593` | `12,732,411.23` | `234,932,326.21` |
| **`M3_POLICY_BANK_LOCAL_GRAPH`** *(`156` alerts)* | **`BANK_LOCAL`** | **`0.4219`** | `0.9371` | `0.1651` | `0.5410` | `0.0346` | `145 / 733` | `0.6308` | `0.2593` | `12,732,411.23` | `234,932,326.21` |
| `M4_POLICY_CENTRALIZED_GRAPH_SIM` *(`14` alerts)* | `NON_PRIVATE_CENTRALIZED_SIMULATION` | `0.4174` | `0.9403` | `0.1716` | `0.5672` | `0.0346` | `152 / 734` | `0.6667` | `0.2593` | `12,897,597.07` | `234,932,326.21` |

#### B. Profile B — `person1_research_v1` (`dataset_v2 Test_Jun`: `20,117` eval rows + `84,807` warm-up)

- **Coverage & Parity:** `unique_scoring_coverage = 1.0000`, `operational_processing_coverage = 1.0000`, **`0.00e+00` max diff** vs. `v2/banks/{bank}/test_features.parquet` (`n=200` and all `20,117` rows), exact Stage 5 `M1` match (`116 TP / 394 FP`).
- **CPU Throughput & Footprint (`M3`):** `10.75 ms` median latency (`mean 11.05 ms`, `p95 12.65 ms`), `569.57 MB` peak RSS.

| Ablation Mode | Privacy Scope | AUPRC | ROC-AUC | Precision | Recall | FPR | TP / FP | Known Rec. | Emerging ATO (Recip.) | Protected INR | Friction INR |
|---|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|
| `M1_MODEL_ONLY` *(cal. bank thr.)* | `BANK_LOCAL` | `0.2803` | `0.9105` | `0.2275` | `0.4014` | `0.0199` | `116 / 394` | `0.4778` | `0.1833` | `4,543,458.99` | `20,897,136.65` |
| `M2_POLICY_ONLY` *(`w=0.0`, `0.40/0.70/0.90`)* | `BANK_LOCAL` | `0.2803` | `0.9105` | `0.2567` | `0.3979` | `0.0168` | `115 / 333` | `0.4778` | `0.1667` | `4,514,402.12` | `122,272,626.56` |
| `M3_POLICY_BANK_LOCAL_GRAPH` *(`136` alerts)* | `BANK_LOCAL` | `0.2655` | `0.9104` | `0.2567` | `0.3979` | `0.0168` | `115 / 333` | `0.4778` | `0.1667` | `4,514,402.12` | `122,293,265.28` |
| `M4_POLICY_CENTRALIZED_GRAPH_SIM` *(`21` alerts)* | `NON_PRIVATE_CENTRALIZED_SIMULATION` | **`0.2879`** | **`0.9173`** | **`0.2627`** | **`0.4118`** | `0.0168` | `119 / 334` | **`0.4975`** | `0.1667` | `4,588,962.48` | `122,300,426.29` |

- **Replay & Constructed Scenarios:** `federated_demo_dev101` scored **`40/40`** timeline events and triggered Scenario A `CROSS_BANK_FAN_OUT` (`3` alerts, resolved) + Scenario B 3-hop `MULE_CHAIN_HOP` targeting `DEV101_KOTAK_000730`; `person1_research_v1` scored **`41/41`** timeline events + Scenario A & B targeting `KOTAK_000111`.

---

## Person 2 research source and verified releases

The frozen canonical aggregation, BFV signed-limb implementation and final evaluation runner are in [Person 2 research source](research/person2/README.md). DEV101 and DEV102 were separate development populations. The archived EVAL999 results evaluate the frozen learning procedure on a new synthetic population. The CPU demonstration serves a fixed DEV101 checkpoint.

| Original ZIP filename | SHA-256 |
|---|---|
| `fedshield_v1_dev101_axis_r8_demo_v1.zip` | `2ffdd42f7dc7384c6058c83c1378a67dbd57b5b4c668b00830dac0a2b1a6692f` |
| `fedshield_person2_research_evidence_v1.zip` | `e14407c280af84b00ce75774674a846baf322c608f73e5bb999a1d85a17466aa` |

Git preserves the exact bytes of the checked-in release files. To check both manifests from a fresh checkout, run `python -m pytest tests/unit/test_p3_release_integrity.py`. Start the default profile as shown below and check `GET /health` for `model_ready: true` and `db_ready: true`. Account seeding, the Person 1 profile, and historical evaluation commands have separate handoff prerequisites.

## Complete Commands to Run the System

*(All commands use Windows PowerShell from the repository root with `.venv`; activate first or invoke `.\.venv\Scripts\...` directly.)*

### 1. Environment Activation

```powershell
.\.venv\Scripts\Activate.ps1
```

### 2. Initialize Databases & Ingest Benchmark Evidence (Person 1 + Person 2 + Person 3)

```powershell
# Default profile (federated_demo_dev101 -> db/fedshield_dev101.db)
.\.venv\Scripts\python.exe -m db.seed --profile federated_demo_dev101
.\.venv\Scripts\python.exe -m evaluation.ingest_results --profile federated_demo_dev101

# Research profile (person1_research_v1 -> db/fedshield_research_v1.db)
.\.venv\Scripts\python.exe -m db.seed --profile person1_research_v1
.\.venv\Scripts\python.exe -m evaluation.ingest_results --profile person1_research_v1
```

### 3. Run Live Streaming Evaluations & Emerging-ATO Scenario Replays

```powershell
# Full streaming API evaluation + M1-M4 ablations + dual coverage + bank-local Parquet parity
.\.venv\Scripts\python.exe -m evaluation.live_eval --profile federated_demo_dev101 --verify-offline-sample 200
.\.venv\Scripts\python.exe -m evaluation.live_eval --profile person1_research_v1 --verify-offline-sample 200

# Quick smoke evaluation (cap rows cleanly)
.\.venv\Scripts\python.exe -m evaluation.live_eval --profile federated_demo_dev101 --max-rows 200

# Emerging-ATO timeline replay + Scenario A (Fan-Out) & Scenario B (3-Hop Mule Chain)
.\.venv\Scripts\python.exe -m evaluation.replay_runner --profile federated_demo_dev101 --db-path "$env:TEMP\fedshield_replay_dev101.db"
.\.venv\Scripts\python.exe -m evaluation.replay_runner --profile person1_research_v1 --db-path "$env:TEMP\fedshield_replay_res.db"
```

### 4. Start the FastAPI Inference & Decision Backend (`Terminal 1`)

```powershell
# Default Bank-Local Profile (federated_demo_dev101, M3 PrivacyScope=BANK_LOCAL)
$env:FEDSHIELD_PROFILE = "federated_demo_dev101"
$env:FEDSHIELD_GRAPH_MODE = "bank_local_alert_relay"
.\.venv\Scripts\uvicorn.exe backend.app.main:app --host 127.0.0.1 --port 8000

# Optional: switch to Person 1 Research Profile
# $env:FEDSHIELD_PROFILE = "person1_research_v1"
# .\.venv\Scripts\uvicorn.exe backend.app.main:app --host 127.0.0.1 --port 8000
```

- **Simulated Bank API Keys (`X-Bank-Api-Key`):** `Axis` (`fedshield-dev-axis-key`), `HDFC` (`fedshield-dev-hdfc-key`), `ICICI` (`fedshield-dev-icici-key`), `Kotak` (`fedshield-dev-kotak-key`), `SBI` (`fedshield-dev-sbi-key`).
- **Operator Model Lifecycle Key (`Authorization: Bearer ...`):** `fedshield-dev-operator-key` (for `/models/activate`, `/models/rollback`).

**Example Authenticated PowerShell API Call (against running `uvicorn`):**

```powershell
# Health & active profile provenance
Invoke-RestMethod -Uri "http://127.0.0.1:8000/health"

# Score one Axis transaction (DEV101 profile)
$hdr = @{ "X-Bank-Api-Key" = "fedshield-dev-axis-key" }
$body = @{
    transaction_id = "DEMO_TX_001"
    timestamp = "2026-05-20 12:00:00"
    bank_id = "Axis"
    sender_account_id = "DEV101_AXIS_000001"
    receiver_account_id = "DEV101_HDFC_000001"
    amount = 15000.0
    currency = "INR"
    transaction_type = "IMPS"
    merchant_category = "p2p_transfer"
} | ConvertTo-Json
Invoke-RestMethod -Method Post -Uri "http://127.0.0.1:8000/transactions/score" -Headers $hdr -ContentType "application/json" -Body $body
```

### 5. Launch the 5-Tab Streamlit Dashboard (`Terminal 2`)

```powershell
.\.venv\Scripts\streamlit.exe run dashboard/app.py
```

### 6. Reproduce Person 1 Offline ML/Research Pipeline (Stages 1–6)

```powershell
.\.venv\Scripts\python.exe -m data.generators
.\.venv\Scripts\python.exe -m src.fraud_ml.data.build_dataset_v2
.\.venv\Scripts\python.exe -m src.fraud_ml.data.validate_v2
.\.venv\Scripts\python.exe -m src.fraud_ml.experiments.run_stage3_baselines
.\.venv\Scripts\python.exe -m src.fraud_ml.experiments.run_stage3_mlp
.\.venv\Scripts\python.exe -m src.fraud_ml.scenarios.emerging
.\.venv\Scripts\python.exe -m src.fraud_ml.experiments.run_stage4_protocol
.\.venv\Scripts\python.exe -m src.fraud_ml.experiments.run_stage5_tuning
.\.venv\Scripts\python.exe -m src.fraud_ml.experiments.run_stage5_evaluation
.\.venv\Scripts\python.exe -m src.fraud_ml.experiments.export_stage6_package
```

*(See [`PERSON1_README.md`](PERSON1_README.md) for `--bfv-json`, `--ckks-ckpt`, `--refresh-manifest-only`, and `deliverables/` / `deliverables_v2/` scripts.)*

### 7. Verification & Test Suites

```powershell
# Person 2 Stage 5D CPU release integrity & inference parity check
.\.venv\Scripts\python.exe "from person 2\fedshield_v1_dev101_axis_r8_demo_v1\fedshield_v1_dev101_axis_r8_demo_v1\verify_cpu_release.py" cdaa2affd0411c67cf0424000b5ca1492047ba5ba5101e5d25cac232d177ab62

# Full repository unit + end-to-end integration test suite (183 tests)
.\.venv\Scripts\python.exe -m pytest tests/unit/ tests/integration/ -v
```

---

## Key Documentation & Artifacts

| Area | Files | Description |
|---|---|---|
| **Person 3 System & Runbook** | [`docs/PERSON3_SYSTEM_REPORT.md`](docs/PERSON3_SYSTEM_REPORT.md), [`docs/RUNBOOK_PERSON3.md`](docs/RUNBOOK_PERSON3.md) | Full Stage 1–8 architecture, `M1`–`M4` results, privacy boundary audits, and operations manual |
| **Backend & DB** | `backend/app/`, `shared/`, `db/` | FastAPI routers, `ModelRegistry`, `FeatureHistoryService`, `MockBankService`, `GraphEngineService`, `AlertService`, SQLite WAL ORM |
| **Evaluation & UI** | `evaluation/`, `dashboard/` | `live_eval.py`, `replay_runner.py`, `ingest_results.py`, and 5-tab Streamlit application |
| **Research Paper & Plan** | [`docs/PAPER_PERSON1_SECTIONS.md`](docs/PAPER_PERSON1_SECTIONS.md), [`FedShield_Person1_Implementation_Plan.md`](FedShield_Person1_Implementation_Plan.md) | Research methodology, multi-seed results, Person 2 CKKS/BFV/EVAL999 findings, Person 3 live benchmarks, verified references |
| **Memory Bank & Diagrams** | `memory-bank/`, [`stage7_8_cpu_application_architecture.md`](memory-bank/diagrams/stage7_8_cpu_application_architecture.md) | Complete engineering decision log (`DEC-001`–`DEC-016`), system patterns, and Mermaid architecture diagrams |
