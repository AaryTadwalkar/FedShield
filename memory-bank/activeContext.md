# Active Context — FedShield (Person 1 & Person 3 CPU Application)

## Current Focus
**Stages 1–8 Person 3 CPU Application & Person 1 Paper Wrap-Up COMPLETE (`DEC-016`, 2026-12-03).** Delivered the full isolated FastAPI + SQLite (`WAL`) + Bank-Local Graph/Alert Relay + Live Evaluation + 5-Tab Streamlit application alongside completed Stage 1 Paper Sections 9–10 (`docs/PAPER_PERSON1_SECTIONS.md`), system report (`docs/PERSON3_SYSTEM_REPORT.md`), operations runbook (`docs/RUNBOOK_PERSON3.md`), architecture diagram (`memory-bank/diagrams/stage7_8_cpu_application_architecture.md`), and refreshed `configs/artifact_manifest_v1.json`.

## Latest Verified State (`DEC-016`)
1. **Isolated Runtime Profiles & Privacy Boundary:** Default `federated_demo_dev101` (`fedshield_v1_dev101_axis_r8_demo_v1`, `DEV101 late_may`) and selectable `person1_research_v1` (`models_export/fraud_model_v1`, `dataset_v2 Test_Jun`) run strictly on CPU (`0` `flwr`/`tenseal` imports) with server-side API-key authentication, `origin_bank_id`/`ledger_bank_id`/`entry_role` silo isolation, HMAC/TTL/anti-replay minimized `CrossBankAlertMessage`, `FROZEN > HELD > ACTIVE` hold precedence, and explicit `NON_PRIVATE_CENTRALIZED_SIMULATION` badging on `M4`.
2. **Full-Split Live Streaming & Replay Benchmarks (`evaluation/results/`):**
   - `federated_demo_dev101` (`21,453` eval + `147,512` warm-up; `39,962` Jun excluded): `1.0000` unique & operational coverage, `0.00e+00` Parquet parity diff (`n=200`), `11.14 ms` median latency, `693.64 MB` peak RSS, `M3` AP `0.4219` (`156` alerts), replay `40/40` + fan-out + 3-hop mule chain.
   - `person1_research_v1` (`20,117` eval + `84,807` warm-up): `1.0000` unique & operational coverage, `0.00e+00` Parquet parity diff (`n=200` and all `20,117` rows), `10.75 ms` median latency, `569.57 MB` peak RSS, exact Stage 5 `M1` reproduction (`116 TP / 394 FP`), replay `41/41` + fan-out + 3-hop mule chain.
3. **Ingested DBs & Streamlit UI (`dashboard/app.py`):** Populated `db/fedshield_dev101.db` & `db/fedshield_research_v1.db` (`8` Person 1 + `29` Person 2 + `4` Person 3 runs each) preserving `bfv-signed-limb-v1` (`35/280/1,200,920`, `compatible_with_june_cli: false`) and `EVAL999` limits cleanly without cross-profile conflation.

## Operational Constraints & Reminders
- Never commit or push in git (`never commit anything and push anything in fit`); `.db*` files stay gitignored.
- Frozen research directories (`models_export/fraud_model_v1/`, `from person 2/`, `eval_pop_seed_999_SEALED`) remain strictly read-only.
