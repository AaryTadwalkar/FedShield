# FedShield Stage 2 — Dataset Validation Report (`dataset_v2`)

**Feature Contract:** `v1.0.0` (`33` features) | **Label Version:** `v1.0.0`

---

## 1. Leakage & Integrity Audit Summary

| Check | Outcome | Evidence |
|---|---|---|
| Feature column count & order | PASS | Exact `33` features (`20` continuous + `13` binary) across all centralized & bank splits |
| Evaluation-only / ID fields excluded | PASS | `0` forbidden columns (`label`, `fraud_type`, `pattern_tags`, `campaign_id`, `bank_id`, IDs) in `X` |
| Missing / NaN / Inf feature check | PASS | `0` missing or non-finite values across all `104,924` rows |
| Duplicate transaction IDs & 1:1 alignment | PASS | `0` duplicates; exact `transaction_id` alignment between features, labels, metadata |
| Temporal split separation | PASS | `max(train)=2026-04-30 23:53:49` < `min(val)=2026-05-01 00:41:52`; `max(val)=2026-05-31 23:55:05` < `min(test)=2026-06-01 00:35:46` |
| Future-mutation causality test | PASS | Max absolute feature delta on first `2,000` rows after mutating rows `>=2,000`: `0.0` |
| Federated scaler equivalence | PASS | Max difference between federated `(n, sum, sum_sq)` and pooled `CausalPreprocessor`: `2.33e-10` |
| Campaign boundary crossing check | PASS | `0` fraud campaigns cross `train`/`val`/`test` boundaries |
| Cross-split fraud actor-pair reuse | PASS | `0` repeated `(sender->receiver)` fraud pairs across splits |
| Multi-label pattern overlap & label completeness | PASS | `1,380` fraud rows all tagged (`0` tagged genuine); `303` multi-tag rows (`>1` tag) |

---

## 2. Class Prevalence Overall & Per Bank (`train` / `val` / `test`)

| Bank / Scope | Split | Total Rows | Fraud Rows | Prevalence |
|---|---|---:|---:|---:|
| **Centralized (Pooled)** | `train` | 64,124 | 834 | 1.3006% |
| **Centralized (Pooled)** | `val` | 20,683 | 257 | 1.2426% |
| **Centralized (Pooled)** | `test` | 20,117 | 289 | 1.4366% |
| `Axis` (Local) | `train` | 6,176 | 150 | 2.4288% |
| `Axis` (Local) | `val` | 1,979 | 41 | 2.0718% |
| `Axis` (Local) | `test` | 1,894 | 52 | 2.7455% |
| `HDFC` (Local) | `train` | 21,411 | 208 | 0.9715% |
| `HDFC` (Local) | `val` | 6,786 | 46 | 0.6779% |
| `HDFC` (Local) | `test` | 6,643 | 58 | 0.8731% |
| `ICICI` (Local) | `train` | 12,877 | 165 | 1.2814% |
| `ICICI` (Local) | `val` | 4,217 | 65 | 1.5414% |
| `ICICI` (Local) | `test` | 4,028 | 55 | 1.3654% |
| `Kotak` (Local) | `train` | 3,596 | 169 | 4.6997% |
| `Kotak` (Local) | `val` | 1,171 | 52 | 4.4406% |
| `Kotak` (Local) | `test` | 1,232 | 67 | 5.4383% |
| `SBI` (Local) | `train` | 20,064 | 142 | 0.7077% |
| `SBI` (Local) | `val` | 6,530 | 53 | 0.8116% |
| `SBI` (Local) | `test` | 6,320 | 57 | 0.9019% |

---

## 3. Multi-Label Pattern Coverage (`dataset_v2`)

| Pattern Tag Column | Total Positives |
|---|---:|
| `y_pat_abnormal_spending` | 549 |
| `y_pat_rapid_burst` | 475 |
| `y_pat_possible_account_takeover` | 391 |
| `y_pat_fan_out` | 91 |
| `y_pat_fan_in` | 132 |
| `y_pat_possible_mule_network` | 45 |
