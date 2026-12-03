# FedShield Person 3 — Local CPU System, Evaluation & Privacy Report

## 1. Executive Summary & Architectural Separation

FedShield's Person 3 application delivers a CPU-only, multi-bank fraud detection and operational investigation stack (`FastAPI`, `SQLite` WAL, `SQLAlchemy` 2.0, `NetworkX`, `Streamlit`, and `Plotly`) importing **zero** distributed FL/HE runtime dependencies (`flwr`, `tenseal`). Every API endpoint, database ledger query, evaluation run, and dashboard view enforces two strict architectural boundaries:

1. **Strict Model/Data Profile Isolation (`backend/app/config.py`):**
   - **Profile A — Federated Demonstration Profile (`federated_demo_dev101`, default):** Uses Person 2's SHA-256-pinned Stage 5D release (`fedshield_v1_dev101_axis_r8_demo_v1`, `cdaa2affd041...`), warm-up context (`2026-01-01` to `< 2026-05-16`, `147,512` rows), evaluation split **`DEV101 late_may`** (`21,453` rows, `268` fraud), `39,962` excluded June rows (`>= 2026-06-01`), and SQLite database `db/fedshield_dev101.db`.
   - **Profile B — Person 1 Research Model Profile (`person1_research_v1`):** Uses `models_export/fraud_model_v1` (`source_boost8x_fedprox`, calibrated on `dataset_v2 Val_May`), warm-up context (`2026-01-01` to `< 2026-06-01`, `84,807` rows), evaluation split **`dataset_v2 Test_Jun`** (`20,117` rows, `289` fraud), and SQLite database `db/fedshield_research_v1.db`.
   - Incompatible model weights, bank thresholds, `DEV101_*` vs `{BANK}_*` account IDs, and metric tables are never mixed across profiles.

2. **Strict Privacy Boundary (`origin_bank_id` vs. `ledger_bank_id` vs. `PrivacyScope`):**
   - Bank callers authenticate server-side via `X-Bank-Api-Key` / `Authorization: Bearer` (`auth.py`); JSON `bank_id` is cross-checked (`403` on mismatch/spoofing).
   - `FeatureHistoryService` queries strictly `ledger_bank_id == origin_bank_id == auth_bank` and `entry_role == "ORIGINATED"`, enforcing profile-bound equal-second causality (`strict_lt` for `DEV101`, `(timestamp, transaction_id)` tie-break for `person1_research_v1`), achieving **`0.00e+00` (`max_abs_diff = 0.0`)** parity against offline bank-local Parquet features (`v2/banks/{bank}/`).
   - Inter-bank coordination (`GraphEngineService` default `bank_local_alert_relay`, `PrivacyScope = BANK_LOCAL`) exchanges only HMAC-SHA256-signed, 300s-TTL, replay-guarded (`UNIQUE(alert_id, target_bank)`), data-minimized `CrossBankAlertMessage` tokens carrying discrete quantized `alert_floor_inr` buckets (`[10k, 25k, 50k, 100k, 250k, 500k, 1M]`) and owned `target_account_ids`—with **zero** `trigger_transaction_id` or raw cross-bank amounts.
   - Non-private pooled 300s cross-bank analysis (`M4_POLICY_CENTRALIZED_GRAPH_SIM`) is quarantined behind explicit opt-in configuration, isolated temporary DBs, and permanent `NON_PRIVATE_CENTRALIZED_SIMULATION` badging.

---

## 2. Live API Streaming Evaluation Results (Full Splits)

Both profiles were evaluated end-to-end via chronological `POST /transactions/score` streaming (`evaluation/live_eval.py`) after Contract G direct SQLite warm-up priming (zero predictions, zero alerts, and zero balance mutations during warm-up).

### 2.1 Accounting, Dual Coverage, Latency & Parity

| Metric | `federated_demo_dev101` (`DEV101 late_may`) | `person1_research_v1` (`dataset_v2 Test_Jun`) |
|---|---:|---:|
| **Warm-up Rows Loaded (Direct SQLite)** | `147,512` | `84,807` |
| **Excluded Post-Eval Split Rows** | `39,962` (`DEV101 Jun >= 2026-06-01`) | `0` |
| **Total Eval Split Rows Submitted** | `21,453` (`268` fraud) | `20,117` (`289` fraud) |
| **`scored_unique` / `replays` / `401-403` / `409` / `422` / `5xx`** | `21,453 / 0 / 0 / 0 / 0 / 0` | `20,117 / 0 / 0 / 0 / 0 / 0` |
| **`unique_scoring_coverage`** | **`1.0000`** (`100.00%`) | **`1.0000`** (`100.00%`) |
| **`operational_processing_coverage`** | **`1.0000`** (`100.00%`) | **`1.0000`** (`100.00%`) |
| **Bank-Local Parquet Parity (`n=200`, `<= 1e-4`)** | **`0.0` max diff (`PASSED`)** | **`0.0` max diff (`PASSED`, `0.00e+00` across `20,117` rows)** |
| **API Median Latency (`M3`)** | **`11.14 ms`** (`mean 12.38 ms`, `p95 22.61 ms`) | **`10.75 ms`** (`mean 11.05 ms`, `p95 12.65 ms`) |
| **API Median Latency (`M4` Centralized Sim)** | `20.00 ms` (`p95 31.74 ms`) | `11.03 ms` (`p95 13.14 ms`) |
| **Peak Process RSS** | `693.64 MB` | `569.57 MB` |

---

### 2.2 Frozen `M1`–`M4` Ablation Comparison (`DEV101 late_may`)

> [!NOTE]
> Results in Section 2.2 and Section 2.3 come from different populations, models, and evaluation splits (`DEV101 late_may` vs. `dataset_v2 Test_Jun`) and must never be pooled or compared directly.

| Ablation Mode | Privacy Scope | AUPRC | ROC-AUC | Precision | Recall | FPR | TP / FP | Known Recall | Emerging ATO (Recip) | Protected INR | Friction INR |
|---|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|
| **`M1_MODEL_ONLY`** *(cal. bank thr.)* | `BANK_LOCAL` | `0.4018` | `0.9371` | `0.3068` | `0.5037` | `0.0144` | `135 / 305` | `0.6000` | `0.2037` | `11,943,208.29` | `50,911,738.88` |
| **`M2_POLICY_ONLY`** *(`w=0.0`, `0.40/0.70/0.90`)* | `BANK_LOCAL` | `0.4018` | `0.9371` | `0.1651` | `0.5410` | `0.0346` | `145 / 733` | `0.6308` | `0.2593` | `12,732,411.23` | `234,932,326.21` |
| **`M3_POLICY_BANK_LOCAL_GRAPH`** *(default, `156` alerts)* | `BANK_LOCAL` | **`0.4219`** | `0.9371` | `0.1651` | `0.5410` | `0.0346` | `145 / 733` | `0.6308` | `0.2593` | `12,732,411.23` | `234,932,326.21` |
| **`M4_POLICY_CENTRALIZED_GRAPH_SIM`** *(`14` alerts)* | `NON_PRIVATE_CENTRALIZED_SIMULATION` | `0.4174` | `0.9403` | `0.1716` | `0.5672` | `0.0346` | `152 / 734` | `0.6667` | `0.2593` | `12,897,597.07` | `234,932,326.21` |

- **Per-Bank Breakdown (`M3` on `DEV101 late_may`):** `Axis` (`AP 0.4351, R 0.5778, FPR 0.0277`), `HDFC` (`AP 0.5351, R 0.6129, FPR 0.0229`), `ICICI` (`AP 0.4853, R 0.5231, FPR 0.0330`), `Kotak` (`AP 0.5289, R 0.5000, FPR 0.0328`), `SBI` (`AP 0.2211, R 0.4808, FPR 0.0506`; `macro_bank_recall 0.5389`, `macro_bank_fpr 0.0334`).
- **6-Pattern Recall (`M1` -> `M3` -> `M4`):**
  - `rapid_burst` (`83`): `0.8072` -> `0.8072` -> `0.8072` (`67/83`)
  - `fan_out` (`28`): `0.7143` -> `0.7143` -> `0.7143` (`20/28`)
  - `abnormal_spending` (`62`): `0.3710` (`23/62`) -> `0.4516` (`28/62`) -> `0.4516`
  - `fan_in` (`13`): `0.4615` (`6/13`) -> `0.5385` (`7/13`) -> **`0.7692`** (`10/13` via `M4`)
  - `possible_account_takeover` (`73`): `0.2466` (`18/73`) -> `0.3014` (`22/73`) -> `0.3014`
  - `possible_mule_network` (`9`): `0.1111` (`1/9`) -> `0.1111` (`1/9`) -> **`0.5556`** (`5/9` via `M4`)

---

### 2.3 Frozen `M1`–`M4` Ablation Comparison (`dataset_v2 Test_Jun`)

| Ablation Mode | Privacy Scope | AUPRC | ROC-AUC | Precision | Recall | FPR | TP / FP | Known Recall | Emerging ATO (Recip) | Protected INR | Friction INR |
|---|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|
| **`M1_MODEL_ONLY`** *(cal. bank thr.)* | `BANK_LOCAL` | `0.2803` | `0.9105` | `0.2275` | `0.4014` | `0.0199` | `116 / 394` | `0.4778` | `0.1833` | `4,543,458.99` | `20,897,136.65` |
| **`M2_POLICY_ONLY`** *(`w=0.0`, `0.40/0.70/0.90`)* | `BANK_LOCAL` | `0.2803` | `0.9105` | `0.2567` | `0.3979` | `0.0168` | `115 / 333` | `0.4778` | `0.1667` | `4,514,402.12` | `122,272,626.56` |
| **`M3_POLICY_BANK_LOCAL_GRAPH`** *(default, `136` alerts)* | `BANK_LOCAL` | `0.2655` | `0.9104` | `0.2567` | `0.3979` | `0.0168` | `115 / 333` | `0.4778` | `0.1667` | `4,514,402.12` | `122,293,265.28` |
| **`M4_POLICY_CENTRALIZED_GRAPH_SIM`** *(`21` alerts)* | `NON_PRIVATE_CENTRALIZED_SIMULATION` | **`0.2879`** | **`0.9173`** | **`0.2627`** | **`0.4118`** | `0.0168` | `119 / 334` | **`0.4975`** | `0.1667` | `4,588,962.48` | `122,300,426.29` |

- **Stage 5 Reproduction:** `M1_MODEL_ONLY` reproduces Person 1's Stage 5 `Test_Jun` benchmark (`116 TP`, `394 FP`, `FPR = 0.0199`, `AP = 0.2803`) through the live FastAPI endpoint with **`0.00e+00`** numerical drift.
- **Honest `M3` vs `M4` Structural Comparison:** On `Test_Jun`, `M3` emits `136` local fan-out alerts, yet `fan_in` (`0/36`) and 3-hop `possible_mule_network` (`0/3`) fail to intersect bank-local 300s triggers, while the uncalibrated `0.30` additive graph weight creates slight score compression (`AP 0.2803 -> 0.2655`). In contrast, `M4` (non-private global graph pooling) boosts `possible_mule_network` recall to **`66.67%` (`2/3`)** and `fan_in` to `5.56%` (`2/36`), lifting overall AUPRC to `0.2879`.

---

## 3. Scenario Replay & Dashboard Verification

- **Timeline Replay & Constructed Graph Scenarios (`evaluation/replay_runner.py`):**
  - `federated_demo_dev101`: **`40/40`** emerging-ATO manifest events scored (`168,655` historical causal warm-up rows primed, `30` customer/analyst workflow actions executed), Scenario A triggered `CROSS_BANK_FAN_OUT(receivers=3,total_inr=72000)` (`3` alerts, HDFC resolved `RESOLVED_FALSE_POSITIVE`), and Scenario B triggered 3-hop `MULE_CHAIN_HOP(hop=3)` targeting `DEV101_KOTAK_000730` (`2` visible alerts at `Kotak`).
  - `person1_research_v1`: **`41/41`** handoff replay events scored (`83,414` warm-up rows primed, `24` workflow actions), Scenario A emitted `3` alerts, and Scenario B chained `MULE_CHAIN_HOP(hop=3)` targeting `KOTAK_000111`.
- **Ingested SQLite Evidence (`evaluation/ingest_results.py`):** Both `db/fedshield_dev101.db` and `db/fedshield_research_v1.db` contain `8` Person 1 runs, `29` Person 2 runs (preserving `P2_BFV_SIGNED_LIMB_FORMAL_V1`: `35` trials / `280` rounds / `1,200,920` words / `compatible_with_june_cli: false`, CKKS ReLU divergence, and `EVAL999` negative findings), and `4` Person 3 ablation runs.
- **Dashboard (`dashboard/app.py`):** Verified all 5 tabs (`Overview`, `Simulator & Replay`, `Investigation & Review Queue`, `Cross-Bank Alerts & Graph`, `Research Lab`), persistent provenance banner, bank-silo isolation, `streamlit.testing.v1.AppTest`, and headless `streamlit run dashboard/app.py` (`200 OK` on `/_stcore/health`).

---

## 4. Documented Limitations

1. **Operational Heuristic Bands & Friction Cost (`0.40/0.70/0.90`):** Policy bands are uncalibrated operational heuristics independent of `Val_May`/`May 1–15` ROC threshold calibration; triggering `STEP_UP` at `[0.40, 0.70)` substantially raises genuine challenge volume (`3,159` on `DEV101`, `2,567` on `Test_Jun`), requiring business-cost tuning prior to production use.
2. **Decentralized Multi-Hop Coverage Ceiling:** Under `BANK_LOCAL` rules, cross-bank mule chains (`possible_mule_network`) can trigger `MULE_CHAIN_HOP` alerts only if an upstream participating bank emits a fan-out/alert token on Hop 1 (`Scenario B`); isolated 1:1 chains with single low-value origins require `M4` cross-bank pooling (`NON_PRIVATE_CENTRALIZED_SIMULATION`) or future bank-local depositor settlement timestamps (`DEC-015`).
3. **Research Threat Boundaries Preserved Verbatim:** Live runtime inference executes pure CPU scoring without HE/FL; Person 2's offline formal BFV protocol (`bfv-signed-limb-v1`, `1,200,920` words exact) operates under trusted noncolluding in-process roles (source/count/boost triggers remain observable; no Byzantine/dropout/WAN-latency coverage), and held-out `EVAL999` single-source `Axis` ATO transfer remained weak (`6.46%` mean, `0` detections on `seed=42`).
