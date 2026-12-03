# FedShield Person 3 — Local CPU Operations & Evaluation Runbook

## 1. Environment & Profile Isolation

- **Python runtime:** `.venv\Scripts\python.exe` (Python 3.11, CPU-only PyTorch `torch.set_num_threads(1)`, zero runtime imports of `flwr` or `tenseal`).
- **Supported Runtime Profiles (`FEDSHIELD_PROFILE`):**
  1. `federated_demo_dev101` *(default)*
     - **Model:** `fedshield_v1_dev101_axis_r8_demo_v1`
     - **Dataset:** `deliverables/development_populations/dev_pop_seed_101/v1` + `v2` (`20,000` `DEV101_*` accounts)
     - **Warm-up Split:** `2026-01-01 00:00:00` to `< 2026-05-16 00:00:00`
     - **Evaluation Split:** `DEV101 late_may` (`2026-05-16 00:00:00` to `< 2026-06-01 00:00:00`, `21,453` rows)
     - **Excluded Split:** `DEV101 Jun >= 2026-06-01`
     - **SQLite File:** `db/fedshield_dev101.db`
  2. `person1_research_v1`
     - **Model:** `models_export/fraud_model_v1`
     - **Dataset:** `data/versions/dataset_v1` + `dataset_v2` (`10,000` accounts)
     - **Warm-up Split:** `2026-01-01 00:00:00` to `< 2026-06-01 00:00:00` (`84,807` rows)
     - **Evaluation Split:** `dataset_v2 Test_Jun` (`2026-06-01 00:00:00` to `< 2026-07-01 00:00:00`, `20,117` rows)
     - **SQLite File:** `db/fedshield_research_v1.db`

---

## 2. Database Initialization & Evidence Ingestion

Seed profile accounts cleanly (idempotent) and ingest Person 1 + Person 2 + Person 3 benchmark runs:

```powershell
# Default profile (federated_demo_dev101)
.\.venv\Scripts\python.exe -m db.seed --profile federated_demo_dev101
.\.venv\Scripts\python.exe -m evaluation.ingest_results --profile federated_demo_dev101

# Research profile (person1_research_v1)
.\.venv\Scripts\python.exe -m db.seed --profile person1_research_v1
.\.venv\Scripts\python.exe -m evaluation.ingest_results --profile person1_research_v1
```

---

## 3. Running the FastAPI Backend (`uvicorn`)

```powershell
# Default Bank-Local Alert Relay (M3, PrivacyScope=BANK_LOCAL)
$env:FEDSHIELD_PROFILE = "federated_demo_dev101"
$env:FEDSHIELD_GRAPH_MODE = "bank_local_alert_relay"
.\.venv\Scripts\uvicorn.exe backend.app.main:app --host 127.0.0.1 --port 8000
```

- **Simulated Bank API Keys (`X-Bank-Api-Key`):**
  - `Axis`: `fedshield-dev-axis-key`
  - `HDFC`: `fedshield-dev-hdfc-key`
  - `ICICI`: `fedshield-dev-icici-key`
  - `Kotak`: `fedshield-dev-kotak-key`
  - `SBI`: `fedshield-dev-sbi-key`
- **Operator Lifecycle Key (`Authorization: Bearer ...`):** `fedshield-dev-operator-key` (required for `POST /models/activate` and `POST /models/rollback`).

> [!WARNING]
> Setting `FEDSHIELD_GRAPH_MODE=centralized_graph_sim` (`M4`) pools 300s cross-bank `ORIGINATED` edges in memory for non-private benchmarking and MUST always display `PrivacyScope=NON_PRIVATE_CENTRALIZED_SIMULATION`.

---

## 4. Running Live Evaluations & Scenario Replays

```powershell
# Full streaming evaluation + M1-M4 ablations + dual coverage + offline Parquet parity
.\.venv\Scripts\python.exe -m evaluation.live_eval --profile federated_demo_dev101 --verify-offline-sample 200
.\.venv\Scripts\python.exe -m evaluation.live_eval --profile person1_research_v1 --verify-offline-sample 200

# Emerging-ATO timeline replay + constructed Fan-Out (Scenario A) & 3-Hop Mule Chain (Scenario B)
.\.venv\Scripts\python.exe -m evaluation.replay_runner --profile federated_demo_dev101
.\.venv\Scripts\python.exe -m evaluation.replay_runner --profile person1_research_v1
```

---

## 5. Launching the Streamlit Dashboard

```powershell
.\.venv\Scripts\streamlit.exe run dashboard/app.py
```

Select profile (`federated_demo_dev101` or `person1_research_v1`) and Bank Silo filter (`All Banks (Demo Mode)` or single bank) in the left sidebar. The persistent top banner displays active model version, dataset version, evaluation split, threshold set, policy version, graph mode, and privacy scope on every tab.

---

## 6. Verification Commands

```powershell
# Person 2 frozen CPU bundle standalone hash & score parity check
.\.venv\Scripts\python.exe "from person 2\fedshield_v1_dev101_axis_r8_demo_v1\fedshield_v1_dev101_axis_r8_demo_v1\verify_cpu_release.py" cdaa2affd0411c67cf0424000b5ca1492047ba5ba5101e5d25cac232d177ab62

# Full repository unit + integration suite (Person 1 + Person 3)
.\.venv\Scripts\python.exe -m pytest tests/unit/ tests/integration/ -v
```
