# FedShield Data Dictionary (`dataset_v1` / `transaction_schema_v1`)

**Schema File:** `data/schemas/transaction_schema_v1.json` (`v1.0.0`)  
**Owner:** Person 1 — Data Science & Fraud Detection  
**Rule:** Only fields marked **Scoring-Time Available = Yes** and **Safe Model Input = Yes** (or causal aggregates derived strictly from earlier scoring-time transactions) may enter model features. Evaluation-only metadata is stored in a separate file (`evaluation_metadata.csv`) in `data/versions/dataset_v1/`.

---

## 1. Scoring-Time Transaction Fields (`dataset_v1/transactions.csv`)

These fields represent the transaction event as observed at authorization/scoring time. No ground-truth labels, scenario names, or future reviewer outcomes exist in this table.

| Field Name | Data Type | Unit / Format | Allowed Values / Constraints | Missing-Value Rule | Scoring-Time Available | Safe Model Input | Notes |
|---|---|---|---|---|---|---|---|
| `transaction_id` | `string` | `TXN_{8d}_{8hex}` | Unique, non-null, regex `^TXN_[0-9]{8}_[0-9a-f]{8}$` | Never null (hard fail) | Yes | **No** (ID only) | Primary key; join key to `evaluation_metadata.csv` in offline evaluation only |
| `timestamp` | `datetime` (str in CSV) | `YYYY-MM-DD HH:MM:SS` (tz-naive UTC) | Non-null, within `[2026-01-01 00:00:00, 2026-06-30 23:59:59]` | Never null (hard fail) | Yes | **No** (raw string excluded; derived cyclical/lookback features only) | Converted to UTC cyclical hour/dow and used for strict backward lookback ordering |
| `bank_id` | `string` | Enum | `SBI`, `HDFC`, `ICICI`, `Axis`, `Kotak` | Never null (hard fail) | Yes | **No** (silo partition key only per `DEC-005`) | Origin/sender bank (`== accounts[sender_account_id].bank_id`); defines FL silo partition and is excluded from the 33 ML features |
| `sender_account_id` | `string` | `{BANK}_{6d}` | Non-null, exists in `accounts.csv`, `!= receiver_account_id` | Never null (hard fail) | Yes | **No** (entity key only) | Used to index sender's past transaction history; raw string never fed to model |
| `receiver_account_id` | `string` | `{BANK}_{6d}` | Non-null, exists in `accounts.csv`, `!= sender_account_id` | Never null (hard fail) | Yes | **No** (entity key only) | Used to compute new-beneficiary & receiver fan-in counts; raw string never fed to model |
| `amount` | `float64` | `INR` (2 decimal places) | Strictly `> 0.00`, finite, non-null | Never null (hard fail) | Yes | **Yes** | Raw transfer amount & basis for sender historical z-score / rolling sums |
| `currency` | `string` | ISO-4217 code | Constant `"INR"` in `v1` | Never null (default `"INR"`) | Yes | **No** (constant) | Validates payload currency consistency at Person 3 API |
| `transaction_type` | `string` | Enum (payment rail/channel) | `UPI`, `NEFT`, `RTGS`, `IMPS`, `credit_card`, `debit_card` | Never null (hard fail) | Yes | **Yes** (encoded) | Represents payment channel/rail |
| `merchant_category` | `string` | Enum | `p2p_transfer`, `retail_merchant`, `utilities_bills`, `ecommerce`, `travel_dining`, `corporate_settlement` | Never null (hard fail) | Yes | **Yes** (encoded) | Coarse transaction purpose / merchant group assigned at initiation |

---

## 2. Evaluation-Only Metadata (`dataset_v1/evaluation_metadata.csv`)

> [!CAUTION]
> **STRICT PROHIBITION:** None of the fields in `evaluation_metadata.csv` (other than `transaction_id` as an offline join key) may EVER enter model feature vectors, preprocessing transformers, or live inference payloads.

| Field Name | Data Type | Format / Values | Missing-Value Rule | Scoring-Time Available | Safe Model Input | Purpose |
|---|---|---|---|---|---|---|
| `transaction_id` | `string` | `TXN_{8d}_{8hex}` | Never null; 1-to-1 with `transactions.csv` | N/A (key) | **No** | Offline alignment key |
| `label` | `int64` | `0` (genuine), `1` (fraudulent scenario event) | Never null | **No** | **No** (Target variable) | Binary ground truth used only for training targets & metric evaluation |
| `fraud_type` | `string / null` | `abnormal_spending`, `rapid_burst`, `possible_account_takeover`, `fan_out`, `fan_in`, `possible_mule_network`, or `null` | `null` / empty when `label == 0`; non-null enum when `label == 1` | **No** | **No** | Primary behavioural pattern category for per-pattern evaluation & exposure masking |
| `pattern_tags` | `string / null` | Pipe-separated pattern IDs (e.g. `possible_account_takeover\|abnormal_spending`) | `null` / empty when `label == 0`; always contains `fraud_type` when `label == 1` | **No** | **No** | Multi-label behavioural audit metadata |
| `campaign_id` | `string / null` | e.g. `CMP_FANIN_0012`, `CMP_ATO_0045` | `null` / empty when `label == 0`; non-null string when `label == 1` | **No** | **No** | Tracks campaign/template cluster to prevent cross-split leakage & simulate delayed confirmation |

---

## 3. Account Registry (`dataset_v1/accounts.csv`)

| Field Name | Data Type | Format / Values | Missing-Value Rule | Scoring-Time Available | Safe Model Input | Notes |
|---|---|---|---|---|---|---|
| `account_id` | `string` | `^(SBI\|HDFC\|ICICI\|AXIS\|KOTAK)_[0-9]{6}$` | Never null, unique | Yes | **No** (entity key) | Permanent pseudonymous account identifier |
| `bank_id` | `string` | `SBI`, `HDFC`, `ICICI`, `Axis`, `Kotak` | Never null | Yes | **No** (partition key only; matches txn `bank_id`) | Permanent owning bank (Contract B) |
| `customer_segment` | `string` | `retail_salaried`, `micro_merchant`, `affluent_corporate`, `casual_digital` | Never null | Yes (bank-known KYC tier) | Optional (Stage 2 check) | Coarse account tier; latent generator `mu`/`lambda` values are NEVER stored in `accounts.csv` |

---

## 4. Compatibility Note on `data/raw/synthetic_transactions.csv`

For automated contract verification (`tests/unit/test_dataset_generation.py`) and single-file convenience, `data/raw/synthetic_transactions.csv` preserves a combined developer view containing scoring-time fields plus `label`, `fraud_type`, `pattern_tags`, and `campaign_id`. All ML pipelines, Person 2 FL clients, and Person 3 APIs MUST consume the strictly separated `data/versions/dataset_v1/transactions.csv` and join `evaluation_metadata.csv` only inside label/evaluation loaders.
