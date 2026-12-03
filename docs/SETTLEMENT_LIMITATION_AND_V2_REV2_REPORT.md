# Settlement Availability Audit & `v2_47_rev2` Causal Fix Report

**Contract Version:** `2.1.0-candidate` (`v2_47_rev2`)  
**Preceding Versions Preserved:** `v1` (`1.0.0`, `33` features, frozen production baseline) & original `v2_47` (`2.0.0-candidate`, preserved unmodified)  
**Sealed Evaluation Policy:** `eval_pop_seed_999_SEALED` untouched (`0` model evaluations run, `151/151` SHA-256 lock intact, excluded from `deliverables_v2/`)

---

## 1. Direct Answer: Does the Simulator Provide Settlement/Posting Availability Timestamps?

**No.** Direct inspection of `data/schemas/transaction_schema_v1.json`, `data/generators/{__main__,config,genuine,fraud_scenarios,partition,overlap}.py`, and `deliverables/development_populations/dev_pop_seed_{101,102}/v1/transactions.csv` confirms that the simulator provides **only transaction initiation timestamps** and exposes **zero** settlement, clearing, posting, or funds-availability timestamps or settlement statuses.

- **Exact schema provided (`9` scoring columns):**
  `transaction_id`, `timestamp`, `bank_id`, `sender_account_id`, `receiver_account_id`, `amount`, `currency`, `transaction_type`, `merchant_category`
- **Timestamp semantics (`data/schemas/transaction_schema_v1.json`):**
  `timestamp` is `"Transaction initiation timestamp (tz-naive YYYY-MM-DD HH:MM:SS)"`. Every timestamp in `DEV101` and `DEV102` has 1-second resolution (`has_fractional_sec: 0`).
- **Missing settlement fields:** There are no `settled_at`, `posted_at`, `available_at`, clearing-lag, or `settlement_status` (`SETTLED`, `POSTED`, `PENDING`, `FAILED`, `REVERSED`) fields anywhere in the raw generator or partitioned CSVs.

---

## 2. Operational Limitation & Why Initiation-Time Fallback Is Invalid

In the original `v2_47` (`2.0.0-candidate`) handoff, `build_bank_depositor_inflow_ledger()` in [feature_engineering_v2.py](src/fraud_ml/features/feature_engineering_v2.py) populated the cross-bank depositor settled-inflow ledger using `timestamp` (initiation time) as a proxy for `available_at` (`settled_at`). That created **Counterexample 1** reported during Person 2's causal verification:

1. **Future settlement / premature availability leakage:** An incoming inter-bank credit (especially on batch/deferred rails or pending/held transfers) may be **initiated** before an outgoing transaction is scored (`init_ts < decision_ts`) while actually settling **after** scoring (`settled_at >= decision_ts`) or failing (`FAILED`/`REVERSED`). Reading initiation time as "settled inflow" exposes future settlement outcomes that do not exist at bank `B`'s decision time.
2. **Empirical simulator impact (`DEV101` & `DEV102`):** Across both development populations, all `40` `possible_mule_network` chains cross distinct banks with short victim-to-hop1 gaps spanning `31.0s–296.0s` (`DEV101`, rails: `IMPS: 9`, `UPI: 9`, `debit_card: 7`, `RTGS: 5`, `NEFT: 5`, `credit_card: 5`) and `33.0s–286.0s` (`DEV102`, rails: `UPI: 12`, `IMPS: 11`, `debit_card: 7`, `credit_card: 6`, `RTGS: 2`, `NEFT: 2`), with no simulated clearing delays or settlement ledger.
3. **Why post-hoc synthetic settlement delays were rejected:** Manufacturing synthetic clearing lags in feature engineering or altering the data generator would fabricate unavailable decision-time operational state and modify fraud-class separability—explicitly prohibited by the freeze and causality constraints.

---

## 3. Causal Fixes Implemented in `v2_47_rev2` (`2.1.0-candidate`)

To satisfy strict decision-time observability while preserving the existing `47`-feature interface (`FedShieldMLP(47 -> 64 -> 32 -> 1)`, `5,185` parameters, `0` buffers, BFV-compatible) without touching `v1`, original `v2_47`, or the generator:

### Fix 1 — Explicit Settlement Availability Contract & Strict Non-Fallback Policy
In [feature_engineering_v2_rev2.py](src/fraud_ml/features/feature_engineering_v2_rev2.py):
- `build_bank_depositor_inflow_ledger_rev2()` requires an explicit availability timestamp column (`settled_at`, `posted_at`, or `available_at`) and an explicit status column (`settlement_status` / `posting_status` / `status` in `{SETTLED, POSTED, CLEARED, COMPLETED, AVAILABLE}`).
- Only credits domiciled at the scoring bank (`receiver_home_bank == bank_id`) with valid confirmed status and strictly prior nanosecond availability (`availability_ns < decision_ns`) are eligible. Pending/failed/reversed/null-timestamp credits and external-bank credits are excluded (`external_non_depositor_ledger_perturbation_max_diff == 0.0`).
- **Missing vs. Empty Ledger Distinction:**
  - `on_missing_settlement_ledger="raise"` (default for strict single/batch inference): raises `ValueError` immediately if `inflow_df` is `None` or lacks settlement availability/status fields. No fallback to initiation `timestamp` is allowed.
  - `on_missing_settlement_ledger="unavailable_cold_start"` (used explicitly when materializing `DEV101`/`DEV102` simulator Parquets where settlement columns do not exist): records `inflow_ledger_status = "UNAVAILABLE_MISSING_SETTLEMENT_SCHEMA"` and emits cold-start unconfirmed defaults (`0.0`, `0.0`, `0.0`, `0.0`, `log1p(30 * 86400)`) across all 5 Group 2b columns (`sender_recent_inflow_count_10m`, `sender_recent_inflow_sum_10m`, `sender_recent_max_inflow_10m`, `outflow_to_last_inflow_ratio`, `log_seconds_since_last_inflow_to_sender`). Valid empty ledgers with the required schema record `CONFIRMED_EMPTY` and yield identical numeric cold-start defaults.

### Fix 2 — Full Nanosecond Precision & Non-ID Strict Chronology Across Batch & Online Paths
In [feature_engineering_v2_rev2.py](src/fraud_ml/features/feature_engineering_v2_rev2.py):
- `_normalize_utc_naive` + `int64` UTC nanosecond conversion (`as_unit("ns")`) preserves full microsecond/nanosecond precision across batch (`engineer_features_v2_47_rev2`) and online (`engineer_single_transaction_v2_47_rev2`) paths (`0.200s` vs `0.900s`, `1ns` deltas) without second-level truncation.
- **`transaction_id` is never used for chronological ordering or tie breaking.**
- **Consistent Strict `< decision_ns` Eligibility & Symmetric Tie Handling:**
  - Every stateful feature (sender history, receiver fan-in history, Group 1 velocity/robust-z features, and Group 2b settled inflows) conditions exclusively on events with timestamp strictly `< decision_ns`.
  - Equal-timestamp (`ts == decision_ns`) events are batched at the same nanosecond, scored without seeing simultaneous siblings, and committed **after** all transactions sharing that exact timestamp are scored (with deterministic symmetric aggregation: `mean` for simultaneous `prev_amt`, `max` for simultaneous `last_inflow_amt`), so batch and single-row online paths match identically (`max_diff == 0.0`) regardless of dataframe row order or `transaction_id` lexicographic ordering.
  - Note on simulator ties: `DEV101` (`12` same-second same-sender rows: `6` train, `6` val; `6` same-second same-receiver rows) and `DEV102` (`8` same-second same-sender rows: `4` train, `4` test; `8` same-second same-receiver rows) previously had deterministic tie order resolved by `transaction_id` in `v1`/`v2_47`; in `v2_47_rev2`, those equal-timestamp sibling transactions are mutually excluded at scoring time (`event_ns < decision_ns`), guaranteeing exact order-invariant batch/online parity.

---

## 4. Proposed Replacement Feature Definitions for Post-Audit Decision

Because Group 2b stays at constant cold-start defaults on simulator data (`DEV101`, `DEV102`, and unexecuted `EVAL999`), running Person 2's controlled `v2_47_rev2` development evaluation will cleanly measure the **true leak-free lift of Group 1 (`+9` strictly local features)** within the preserved `47`-feature / `5,185`-parameter architecture. Afterward, two clean options exist before final freeze:

| Option | Schema & Param Impact | Description & Causal Guarantee |
| :--- | :--- | :--- |
| **Option A (`v2_42` — Pruned Contract)** | `42` features (`29` continuous + `13` binary), `FedShieldMLP(42 -> 64 -> 32 -> 1)`, `4,865` params (`-320` first-layer weights), same BFV slot budget | Drop the 5 unobservable settlement-dependent Group 2b columns cleanly if production bank feeds will not supply `available_at` + `settlement_status` at inference time. Eliminates 5 dead standardized inputs. |
| **Option B (`v2_47_local` — Bank-Local Replacement)** | Preserves `47` features (`34` continuous + `13` binary), `5,185` params, identical Stage 5B BFV ciphertext layout (`82,976` slots) | Replace the 5 cross-bank settlement slots with 5 strictly bank-local `bank_id == B` depositor/outflow behavioral features derived purely from `timestamp < decision_ts` within bank `B`'s own ledger (zero cross-bank or settlement-state dependency)—e.g., (1) `sender_txn_count_10m_to_24h_ratio`, (2) `sender_amount_10m_to_24h_ratio`, (3) `sender_new_beneficiary_ratio_24h`, (4) `sender_receiver_repeat_ratio_prior`, and (5) `sender_distinct_tx_types_24h`. Only define/adopt if Option A underperforms and approved by Person 2/3. |

*Note: In strict compliance with the non-optimization constraint, neither Option A nor Option B has been tuned or materialized here. `v2_47_rev2` delivers the clean `47`-feature revision with fixed Counterexamples 1 & 2 for Person 2's controlled development comparison.*

---

## 5. Verification Coverage Summary

Run `.\.venv\Scripts\python.exe -m pytest tests/unit/test_v2_47_rev2_candidate.py -v` (or full `tests/unit/`) to verify:
1. Counterexample 1 reproduction (`v2_47` leaks `50.0` for init-before/settle-after; `v2_47_rev2` returns `0.0`, includes settled-before, excludes exact ties, `PENDING`/`FAILED`/null timestamps).
2. Counterexample 2 reproduction (subsecond `09:00:00.900` with smaller ID vs `09:00:00.200` with larger ID; `v2_47` disagreed batch=`50` vs online=`0`; `v2_47_rev2` matches batch/online identically at `atol=1e-12`).
3. Equal-timestamp mutual exclusion & row-order invariance across sender/receiver/inflow events and single-nanosecond deltas (`0.123456s`, `1ns`).
4. Missing-vs-empty ledger distinction (`raise` vs `unavailable_cold_start` vs `CONFIRMED_EMPTY`) & external-bank isolation (`0.0` perturbation drift).
5. Live `deliverables_v2/` SHA-256 verification, `DEV101` `HDFC` `Val_May` reconstruction (`atol=1e-12`), federated R1 scaler parity, `test_batch_v2_47_rev2.pt` BCE/AdamW parity (`atol=1e-6`), and `eval_pop_seed_999_SEALED` exclusion & lock integrity (`151/151`, `0` evals).
