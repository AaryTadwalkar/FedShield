# FedShield Stage 1 Team Handoff (Person 1 -> Person 2 & Person 3)

**Date:** 2026-11-30  
**Stage:** Stage 1 — Dataset Design and Generator (`dataset_v1`)  
**Schema Status:** Temporarily Frozen (`v1.0.0`) — notify all teammates before any modification (`FedShield_Person1_Implementation_Plan.md` §5 Change-Control Rule)

---

## 1. Handoff to Person 2 (Federated Learning & Privacy)

```text
Deliverable:   FedShield Multi-Bank Synthetic Dataset Pilot & Partitioned Bank Registry
Version:       dataset_v1 (generator v1.1.0, schema v1.0.0, seed 42)
Location in repository:
  - Config:              configs/dataset_v1.json
  - Schema:              data/schemas/transaction_schema_v1.json
  - Scoring-time CSV:    data/versions/dataset_v1/transactions.csv (104,924 rows)
  - Evaluation metadata: data/versions/dataset_v1/evaluation_metadata.csv (104,924 rows)
  - Account registry:    data/versions/dataset_v1/accounts.csv (10,000 accounts)
  - Dev sample (fast):   data/versions/dataset_v1/sample_dev_transactions.csv (2,240 rows)
  - Dev metadata:        data/versions/dataset_v1/sample_dev_metadata.csv (2,240 rows)
  - Manifest & hashes:   data/versions/dataset_v1/manifest.json
  - Dataset spec:        docs/dataset_specification.md
  - Profiling report:    docs/dataset_profiling_report.md

How to run/use it:
  1. Regenerate deterministically:
       python -m data.generators
  2. Partition locally by bank_id:
       Read data/versions/dataset_v1/transactions.csv and group by bank_id
       in {"SBI", "HDFC", "ICICI", "Axis", "Kotak"} (Contract B guarantees
       bank_id == accounts[sender_account_id].bank_id).
  3. Join evaluation_metadata.csv ONLY inside target/evaluation loaders
     (never expose label, fraud_type, pattern_tags, or campaign_id as features).
  4. Use sample_dev_transactions.csv + sample_dev_metadata.csv for quick
     local FedAvg client smoke tests before Stage 2 feature vectors arrive.

Expected input:
  CLI invocation with optional --config <path> --seed <int>.

Expected output:
  - transactions.csv (9 scoring-time columns, strictly sorted by timestamp)
  - evaluation_metadata.csv (5 columns aligned 1:1 on transaction_id)
  - accounts.csv (account_id, bank_id, customer_segment across 5 banks)
  - Transactions CSV SHA-256: 0303b4484eb03014ecba9bce89ce12ad48bc6bee4a9f3d763296e3bf16248818

Known limitations:
  - Feature vectors (Stage 2) and frozen MLP architecture (Stage 3) are not
    built yet; current pilot contains raw transaction fields only.
  - All 6 patterns exist across all 5 banks in dataset_v1; Stage 4 will apply
    the exposure mask holding out fan_in (or selected emerging pattern) from
    recipient banks' initial labelled training splits.
  - Distributions and bank market shares are synthetic simulation assumptions.

What I need you to verify:
  1. Confirm you can partition transactions.csv cleanly into 5 bank silos.
  2. Review data/schemas/transaction_schema_v1.json and bank IDs
     (["SBI", "HDFC", "ICICI", "Axis", "Kotak"]).
  3. Confirm sample_dev_transactions.csv works for preliminary client loader tests.
```

---

## 2. Handoff to Person 3 (Application & Integration)

```text
Deliverable:   FedShield Canonical Transaction Schema, Data Dictionary & Example Payloads
Version:       transaction_schema_v1 (v1.0.0) / dataset_v1 (v1.1.0)
Location in repository:
  - JSON Schema:         data/schemas/transaction_schema_v1.json
  - Data Dictionary:     docs/data_dictionary.md
  - 20 Example Payloads: data/versions/dataset_v1/sample_p3_requests.json
  - Account registry:    data/versions/dataset_v1/accounts.csv
  - Dev sample CSV:      data/versions/dataset_v1/sample_dev_transactions.csv (2,240 rows)
  - Dataset spec:        docs/dataset_specification.md

How to run/use it:
  1. Use data/schemas/transaction_schema_v1.json ($defs.ScoringTimeTransaction)
     to validate incoming FastAPI transaction scoring payloads and design SQLite tables.
  2. Use data/versions/dataset_v1/sample_p3_requests.json (20 schema-validated JSON
     examples covering genuine transfers and all 6 FedShield patterns) for
     mock API requests and simulator testing.
  3. Use sample_dev_transactions.csv + accounts.csv to seed a local SQLite history DB.

Expected input:
  ScoringTimeTransaction JSON payload with 9 fields:
    transaction_id, timestamp, bank_id, sender_account_id,
    receiver_account_id, amount, currency ("INR"),
    transaction_type, merchant_category.

Expected output:
  Schema-validated payloads matching ScoringTimeTransaction without any
  evaluation-only fields (label, fraud_type, pattern_tags, campaign_id).

Known limitations:
  - Feature extraction rules (Stage 2 feature_contract_v1.md) and provisional CPU
    MLP artifact (Stage 3/6) will be delivered in Weeks 3-4 and Week 8.
  - Do NOT invent independent rolling feature definitions in the API layer; wait for
    Stage 2 feature_contract_v1.md before implementing real-time feature lookup.

What I need you to verify:
  1. Confirm transaction_schema_v1.json and docs/data_dictionary.md fit your
     FastAPI Pydantic models and SQLite schema design.
  2. Confirm sample_p3_requests.json loads cleanly in your transaction simulator.
  3. Confirm bank IDs (SBI, HDFC, ICICI, Axis, Kotak) and payment rails
     (UPI, NEFT, RTGS, IMPS, credit_card, debit_card) match UI expectations.
```

---

## 3. Stage 1 Completion Gate Checklist

- [x] `docs/dataset_specification.md` written with scope, assumptions, 5 bank profiles, initial fraud exposure assumptions, and volume scaling plan.
- [x] `data/schemas/transaction_schema_v1.json` (`v1.0.0`) and `docs/data_dictionary.md` written and schema-validated via `jsonschema`.
- [x] Generator runs end-to-end from `python -m data.generators` (~10s).
- [x] Fixed-seed reproducibility verified via automated SHA-256 test (`test_dataset_generation.py`, `33 passed`).
- [x] All 6 FedShield behavioural patterns implemented (`abnormal_spending`, `rapid_burst`, `possible_account_takeover`, `fan_out`, `fan_in`, `possible_mule_network`) plus legitimate hard negatives.
- [x] Evaluation-only metadata (`evaluation_metadata.csv`) strictly separated from scoring-time transactions (`transactions.csv`).
- [x] Profiling report (`docs/dataset_profiling_report.md`) and 6 SVG plots (`docs/plots/*.svg`) generated from measured data.
- [x] Team handoffs packaged (`sample_dev_transactions.csv`, `sample_p3_requests.json`, `manifest.json`).
