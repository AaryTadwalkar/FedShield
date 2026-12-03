# FedShield Stage 1 — Dataset Profiling Report (`dataset_v1`)

**Generator Version:** `1.1.0` | **Seed:** `42` | **Total Rows:** `104,924` | **Fraud Prevalence:** `1.3152%`

---

## 1. Executive Summary

- **Total Transactions:** `104,924` (`103,544` genuine, `1,380` fraud across 6 patterns)
- **Accounts:** `10,000` across 5 simulated banks (`SBI`, `HDFC`, `ICICI`, `Axis`, `Kotak`)
- **Cross-bank Genuine Traffic:** `15.15%` of genuine rows cross bank boundaries
- **Contract J Amount Overlap:** `0.955212` (threshold `>= 0.95`)
- **Contract J Hour Overlap:** `0.955943` (threshold `>= 0.95`)
- **SHA-256 (`dataset_v1/transactions.csv`):** `0303b4484eb03014ecba9bce89ce12ad48bc6bee4a9f3d763296e3bf16248818`

---

## 2. Bank Scale & Non-IID Heterogeneity

![Bank Volume and Fraud](plots/bank_volume_and_fraud.svg)

| Bank | Accounts | Total TX | Fraud TX | Fraud % | Median INR | Mean INR | TX/Sender | Mean Hour |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| SBI | 3,500 | 32,914 | 252 | 0.77% | INR 39,780.54 | INR 92,883.22 | 9.40 | 12.94 |
| HDFC | 2,500 | 34,840 | 312 | 0.90% | INR 13,309.42 | INR 45,117.13 | 13.94 | 14.86 |
| ICICI | 2,000 | 21,122 | 285 | 1.35% | INR 7,901.91 | INR 23,628.89 | 10.56 | 14.90 |
| Axis | 1,200 | 10,049 | 243 | 2.42% | INR 6,013.82 | INR 15,680.53 | 8.37 | 13.83 |
| Kotak | 800 | 5,999 | 288 | 4.80% | INR 4,439.89 | INR 10,717.02 | 7.50 | 13.83 |

![Per-Bank INR Amount Distributions](plots/bank_amount_distributions.svg)

![Payment Rail Mix](plots/bank_rail_mix.svg)

---

## 3. Customer Segment Distribution

| Segment | Accounts | Share |
|---|---:|---:|
| `retail_salaried` | 4,023 | 40.23% |
| `micro_merchant` | 2,379 | 23.79% |
| `affluent_corporate` | 1,909 | 19.09% |
| `casual_digital` | 1,689 | 16.89% |

---

## 4. Genuine vs. Fraud Overlap (Anti-Shortcut Check)

![Contract J Overlap](plots/overlap_distributions.svg)

---

## 5. Temporal Drift (`Jan–Jun 2026`)

![Temporal Drift](plots/temporal_drift.svg)

| Period | Total TX | Fraud TX | UPI Fraction | Mean Amount (INR) |
|---|---:|---:|---:|---:|
| Jan-Feb | 29,382 | 391 | 0.2363 | INR 47,750.75 |
| Mar-Apr | 34,742 | 443 | 0.2789 | INR 51,023.41 |
| May-Jun | 40,800 | 546 | 0.3147 | INR 53,292.29 |

---

## 6. Six Working Behavioural Patterns

![Fraud Pattern Breakdown](plots/fraud_pattern_breakdown.svg)

| Pattern (`fraud_type`) | Rows | Share of Fraud |
|---|---:|---:|
| `possible_account_takeover` | 391 | 28.33% |
| `rapid_burst` | 384 | 27.83% |
| `abnormal_spending` | 337 | 24.42% |
| `fan_in` | 132 | 9.57% |
| `fan_out` | 91 | 6.59% |
| `possible_mule_network` | 45 | 3.26% |
