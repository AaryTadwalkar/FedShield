# FedShield Feature Contract (`feature_contract_v1`)

**Version:** `1.0.0` (`configs/feature_contract_v1.json`)  
**Implementation:** [`src/fraud_ml/features/feature_engineering.py`](../src/fraud_ml/features/feature_engineering.py) (`engineer_features`, `engineer_single_transaction`)  
**Preprocessing:** [`src/fraud_ml/data/preprocessing.py`](../src/fraud_ml/data/preprocessing.py) (`CausalPreprocessor`)  
**Feature Count:** `33` (`20` continuous + `13` binary)

---

## 1. Strict Time-Safety & Privacy Rules

1. **Strictly Causal (Past-Only):** When scoring transaction `i` at timestamp `t_i`, rolling statistics and historical baselines consume ONLY transactions strictly earlier in the causal arrival sequence `(timestamp_j, transaction_id_j) < (timestamp_i, transaction_id_i)`. Row `i` itself and any future row `> i` are **never** read before feature emission.
2. **Zero Raw Cross-Bank Pooling in FL Arms:**
   - Bank-local feature tables (`data/versions/dataset_v2/banks/{bank}/`) call `engineer_features()` **strictly on that bank's local transactions (`bank_id == bank`)**.
   - Preprocessing scaling in federated training uses `CausalPreprocessor.from_federated_stats()` over per-bank aggregate `(count, sum, sum_sq)` summaries — never pooling raw customer rows.
3. **Excluded Fields (Never Model Inputs):**
   - Identifiers & keys: `transaction_id`, `sender_account_id`, `receiver_account_id`, `currency`
   - Silo partition key (`DEC-005`): `bank_id` (kept out of model inputs so the MLP learns generalizable behavioural patterns rather than memorizing bank-level prevalence differences)
   - Evaluation-only ground truth: `label`, `fraud_type`, `pattern_tags`, `campaign_id`, `receiver_bank_id`

---

## 2. Frozen Feature Order (`FEATURE_COLUMNS`, Indices `0–32`)

### Continuous Features (`0–19`, standardized by `CausalPreprocessor`)

| Index | Feature Name | Formula / Definition | Lookback Window | Required Prior History | Cold-Start / Missing-Value Rule | Scoring-Time Available |
|---:|---|---|---|---|---|---|
| 0 | `amount` | Raw transfer amount in INR | Current tx | None | Hard fail (`ValueError`) if `<=0` or null | Yes |
| 1 | `log_amount` | `ln(1 + amount)` | Current tx | None | Deterministic from `amount` | Yes |
| 2 | `hour_sin` | `sin(2*pi*hour/24)` | Current tx | None | Hard fail if `timestamp` invalid/null | Yes |
| 3 | `hour_cos` | `cos(2*pi*hour/24)` | Current tx | None | Hard fail if `timestamp` invalid/null | Yes |
| 4 | `dow_sin` | `sin(2*pi*dayofweek/7)` (`0=Mon..6=Sun`) | Current tx | None | Hard fail if `timestamp` invalid/null | Yes |
| 5 | `dow_cos` | `cos(2*pi*dayofweek/7)` | Current tx | None | Hard fail if `timestamp` invalid/null | Yes |
| 6 | `sender_prior_tx_count` | Count of strictly prior txs by `sender_account_id` | All prior | None | `0.0` on first tx | Yes |
| 7 | `amount_zscore_vs_sender_history` | `(amount - prior_mean) / max(prior_std, 1.0)` via Welford online variance, clipped to `[-10.0, 20.0]` | All prior | `>= 3` prior txs (and `std > 0`) | `0.0` if `< 3` prior txs or zero std | Yes |
| 8 | `amount_ratio_vs_sender_mean` | `amount / max(prior_mean, 1.0)` | All prior | `>= 1` prior tx | `1.0` if `0` prior txs | Yes |
| 9 | `seconds_since_prev_sender_txn` | `(ts_i - ts_prev_sender)` in seconds (`>= 0`) | Last sender tx | `>= 1` prior tx | Sentinel `2592000.0` (`30` days) if no prior tx | Yes |
| 10 | `log_seconds_since_prev_sender_txn` | `ln(1 + seconds_since_prev_sender_txn)` | Last sender tx | `>= 1` prior tx | `ln(1 + 2592000.0)` (`~14.768`) if no prior tx | Yes |
| 11 | `sender_txn_count_1h` | Prior txs by `sender_account_id` in `[t - 3600s, t]` | `1h` (`3600s`) | Within `1h` | `0.0` if none | Yes |
| 12 | `sender_txn_count_24h` | Prior txs by `sender_account_id` in `[t - 86400s, t]` | `24h` (`86400s`) | Within `24h` | `0.0` if none | Yes |
| 13 | `sender_amount_sum_1h` | Sum of prior `amount` by `sender_account_id` in `[t - 3600s, t]` | `1h` (`3600s`) | Within `1h` | `0.0` if none | Yes |
| 14 | `sender_amount_sum_24h` | Sum of prior `amount` by `sender_account_id` in `[t - 86400s, t]` | `24h` (`86400s`) | Within `24h` | `0.0` if none | Yes |
| 15 | `sender_distinct_receivers_1h` | Distinct `receiver_account_id` paid by sender in `[t - 3600s, t]` | `1h` (`3600s`) | Within `1h` | `0.0` if none | Yes |
| 16 | `sender_distinct_receivers_24h` | Distinct `receiver_account_id` paid by sender in `[t - 86400s, t]` | `24h` (`86400s`) | Within `24h` | `0.0` if none | Yes |
| 17 | `receiver_fan_in_count_1h` | Distinct `sender_account_id` paying `receiver_account_id` in `[t - 3600s, t]` | `1h` (`3600s`) | Within `1h` | `0.0` if none | Yes (bank-local scope) |
| 18 | `receiver_fan_in_count_24h` | Distinct `sender_account_id` paying `receiver_account_id` in `[t - 86400s, t]` | `24h` (`86400s`) | Within `24h` | `0.0` if none | Yes (bank-local scope) |
| 19 | `receiver_amount_sum_1h` | Sum of prior `amount` received by `receiver_account_id` in `[t - 3600s, t]` | `1h` (`3600s`) | Within `1h` | `0.0` if none | Yes (bank-local scope) |

### Binary Features (`20–32`, left unscaled `0.0 / 1.0`)

| Indices | Feature Name(s) | Definition | Cold-Start / Unknown Category Rule | Scoring-Time Available |
|---:|---|---|---|---|
| 20 | `is_new_beneficiary` | `1.0` if `(sender, receiver)` pair never seen in prior history, else `0.0` | `1.0` on first interaction | Yes |
| 21–26 | `tx_type_UPI`, `tx_type_NEFT`, `tx_type_RTGS`, `tx_type_IMPS`, `tx_type_credit_card`, `tx_type_debit_card` | One-hot encoding of `transaction_type` | Unknown value -> all `0.0` | Yes |
| 27–32 | `mcat_p2p_transfer`, `mcat_retail_merchant`, `mcat_utilities_bills`, `mcat_ecommerce`, `mcat_travel_dining`, `mcat_corporate_settlement` | One-hot encoding of `merchant_category` | Unknown value -> all `0.0` | Yes |

---

## 3. Inference Parity Guidance for Person 3 (CPU API)

- Call `engineer_single_transaction(tx_dict, prior_history_df)` directly so SQLite/Redis live scoring produces **exact bit-identical** values to training.
- **Required history lookback for live scoring:**
  - All prior transactions of `sender_account_id` (or precomputed running Welford summary `[n, mean, m2]` + last timestamp + seen-beneficiary set + last 24h sender events),
  - Last 24h incoming transactions to `receiver_account_id` visible in that bank's local store.
- **Scope note on `receiver_fan_in_*`:** In bank-local execution, `receiver_fan_in_*` captures inflows visible inside that bank's own history; cross-bank `fan_in` from external sending banks is visible only in the non-private centralized comparison.
