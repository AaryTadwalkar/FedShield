# Canonical Transaction Schema (Person 1 ↔ Person 3 contract)

This is the schema Person 3's eventual synthetic-data generator (and Person 2's
mock banking log) must produce so it stays compatible with Person 1's
preprocessing/feature/model pipeline without code changes. Two layers:

1. **Raw transaction log** — what Person 3 must produce.
2. **Derived feature matrix** — what Person 1's `feature_engineering.py`
   computes from layer 1. Person 3 does not need to produce these; documented
   here so the contract end-to-end is unambiguous.

## 1. Raw transaction log

One row per transaction. Column order does not matter; column names and types
do.

| Column | Type | Constraints | Notes |
|---|---|---|---|
| `transaction_id` | string | unique | any stable identifier |
| `timestamp` | datetime (tz-naive) | monotonic non-decreasing is NOT required per-file; the pipeline sorts | parsed via `pd.read_csv(..., parse_dates=["timestamp"])` |
| `sender_account_id` | string | non-null | must be stable across a simulated account's transaction history — velocity/recency features are computed per `sender_account_id` |
| `receiver_account_id` | string | non-null, `!= sender_account_id` | |
| `bank_id` | string | one of an open set (e.g. `SBI`, `HDFC`, `ICICI`, ...) | new banks can be added without code changes — encoded via `OneHotEncoder(handle_unknown="ignore")` |
| `amount` | float | `> 0` | in INR |
| `transaction_type` | string | one of an open set (e.g. `UPI_P2P`, `MERCHANT_PAYMENT`, `BILL_PAYMENT`, `IMPS`) | unseen categories at inference time are handled (`handle_unknown="ignore"`), but should be represented in training data to be learned |
| `label` | int | `0` (genuine) or `1` (fraud) | ground truth, training/evaluation only — **never** available at real inference time |

Optional, not consumed by the ML pipeline but useful for research analysis:
`fraud_type` (string, e.g. `mule_new_beneficiary`) — lets experiments break
down performance per fraud scenario.

### Hard requirements for the label to be meaningful

- `label` must not be derivable from a single feature via a **non-overlapping**
  value range (see [phase2_3_audit.md](phase2_3_audit.md) — this is exactly
  the realism gap found in the current Phase-2 placeholder generator for the
  `large_amount` and `unusual_hour` scenarios). Fraud and genuine amount/hour
  distributions should overlap so the task isn't trivially separable by a
  single threshold.
- Multi-row fraud "events" (a fan-out burst, a rapid-succession burst) must
  share one `sender_account_id` and fall within a realistic time window (the
  pipeline's velocity features assume this), but should NOT be the *only*
  distinguishing signal — some genuine accounts should occasionally exhibit
  legitimate rapid repeat payments (e.g., splitting a bill) so velocity alone
  isn't a perfect tell either.

## 2. Derived feature matrix (computed by Person 1, not required from Person 3)

Produced by `fraud_ml.features.feature_engineering.engineer_features(raw)` →
`fraud_ml.features.feature_engineering.FEATURE_COLUMNS`:

| Feature | Computed from | Causality |
|---|---|---|
| `amount` | raw | current txn only |
| `amount_zscore_vs_sender_history` | sender's own past amounts (needs ≥3 prior txns, else 0.0) | strictly past |
| `hour_sin`, `hour_cos` | `timestamp` | current txn only |
| `dow_sin`, `dow_cos` | `timestamp` | current txn only |
| `sender_txn_count_1h`, `sender_txn_count_24h` | sender's txns at-or-before current time | past + current |
| `seconds_since_prev_sender_txn` | sender's previous txn; sentinel `30*24*3600`s if none | strictly past |
| `is_new_beneficiary` | whether sender has paid this receiver before | strictly past |
| `receiver_fan_in_count_1h` | distinct senders paying this receiver in the prior hour | strictly past |
| `bank_id`, `transaction_type` | raw (one-hot encoded) | current txn only |

All of these are computable at real-time authorization: none depends on
information that only exists after the transaction is decided (see
[phase2_3_audit.md §3](phase2_3_audit.md) for the verification method and the
tests in `tests/test_feature_engineering.py` that pin this behavior).

## 3. Model-serving contract (unaffected by this audit)

```python
ModelService.score(transaction_features: dict[str, Any]) -> {
    "fraud_probability": float,
    "risk_score": float,
    "model_version": str,
}
```

`transaction_features` must supply all keys in `FEATURE_COLUMNS` — i.e.
whoever calls this at inference time (Person 2's API) is responsible for
running the same feature computation this pipeline defines, not just handing
over raw transaction fields.
