# FedShield Stage 3 Phase 3.1 - Classical Baseline Validation Report

**Dataset:** `dataset_v2` | **Feature Contract:** `v1.0.0` (`33` features) | **Seed:** `42`
**Splits Used:** `train` (fit preprocessor & models) -> `val` (operating threshold @ max FPR `2.0%` & evaluation) | **Test Split Touched:** `False`

> **Privacy Notice:** Centralized results pool raw records across all 5 banks and are flagged as **NON-PRIVATE POOLED REFERENCE**. Bank-local models fit `CausalPreprocessor`, imbalance weights, and estimators strictly on each bank's private `train` split.

---

## 1. Centralized Reference Validation Results (NON-PRIVATE POOLED REFERENCE)

Training rows: `64,124` (`834` fraud, `1.3006%`) | Validation rows: `20,683` (`257` fraud, `1.2426%`)

| Model | Val AP (AUPRC) | Val ROC-AUC | Recall@1%FPR | Recall@2%FPR | Recall@5%FPR | Precision@Op | Recall@Op | F1@Op | Actual FPR | Val Threshold | Fit (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 0.3930 | 0.9358 | 0.5019 | 0.5214 | 0.6031 | 0.2519 | 0.5214 | 0.3397 | 0.0195 | 0.7889 | 0.41 |
| Random Forest | 0.4522 | 0.9391 | 0.4864 | 0.5214 | 0.5914 | 0.2481 | 0.5214 | 0.3363 | 0.0199 | 0.5240 | 3.21 |
| XGBoost | 0.4663 | 0.9417 | 0.4942 | 0.5331 | 0.6109 | 0.2556 | 0.5331 | 0.3455 | 0.0195 | 0.6532 | 0.76 |

---

## 2. Local-Only Cross-Bank Summary (5 Private Silos)

| Model | Mean AP | Worst-Bank AP | Best-Bank AP | Mean ROC-AUC | Mean Recall@2.0%FPR | Worst-Bank Recall@2.0%FPR | Mean F1@Op |
|---|---:|---|---:|---:|---:|---|---:|
| Logistic Regression | 0.4206 (+/- 0.1187) | 0.2428 (`SBI`) | 0.5888 (`Kotak`) | 0.9297 | 0.4702 | 0.3171 (`Axis`) | 0.3756 |
| Random Forest | 0.3838 (+/- 0.1506) | 0.1836 (`Axis`) | 0.5581 (`Kotak`) | 0.9194 | 0.4181 | 0.2195 (`Axis`) | 0.3536 |
| XGBoost | 0.3594 (+/- 0.1521) | 0.1555 (`Axis`) | 0.5175 (`Kotak`) | 0.9164 | 0.4082 | 0.1951 (`Axis`) | 0.3030 |

---

## 3. Local-Only Per-Bank Validation Metrics

| Bank | Train / Val Fraud | Model | Val AP | Val ROC-AUC | Recall@2.0%FPR | Precision@Op | Recall@Op | F1@Op | Val FPR | Threshold |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `SBI` | 142 / 53 | Logistic Regression | 0.2428 | 0.9185 | 0.4151 | 0.1467 | 0.4151 | 0.2167 | 0.0198 | 0.9072 |
| `SBI` | 142 / 53 | Random Forest | 0.2434 | 0.9098 | 0.3208 | 0.1393 | 0.3208 | 0.1943 | 0.0162 | 0.4691 |
| `SBI` | 142 / 53 | XGBoost | 0.2049 | 0.8966 | 0.2830 | 0.1154 | 0.2830 | 0.1639 | 0.0178 | 0.6816 |
| `HDFC` | 208 / 46 | Logistic Regression | 0.4555 | 0.9483 | 0.5652 | 0.1688 | 0.5652 | 0.2600 | 0.0190 | 0.8420 |
| `HDFC` | 208 / 46 | Random Forest | 0.3987 | 0.9347 | 0.5000 | 0.3382 | 0.5000 | 0.4035 | 0.0067 | 0.4834 |
| `HDFC` | 208 / 46 | XGBoost | 0.4083 | 0.9399 | 0.5435 | 0.1582 | 0.5435 | 0.2451 | 0.0197 | 0.5047 |
| `ICICI` | 165 / 65 | Logistic Regression | 0.4753 | 0.9430 | 0.5538 | 0.3130 | 0.5538 | 0.4000 | 0.0190 | 0.8710 |
| `ICICI` | 165 / 65 | Random Forest | 0.5354 | 0.9491 | 0.5692 | 0.3274 | 0.5692 | 0.4157 | 0.0183 | 0.3946 |
| `ICICI` | 165 / 65 | XGBoost | 0.5107 | 0.9443 | 0.5385 | 0.2966 | 0.5385 | 0.3825 | 0.0200 | 0.5750 |
| `Axis` | 150 / 41 | Logistic Regression | 0.3408 | 0.9098 | 0.3171 | 0.4815 | 0.3171 | 0.3824 | 0.0072 | 0.9173 |
| `Axis` | 150 / 41 | Random Forest | 0.1836 | 0.8869 | 0.2195 | 0.2500 | 0.2195 | 0.2338 | 0.0139 | 0.5007 |
| `Axis` | 150 / 41 | XGBoost | 0.1555 | 0.8842 | 0.1951 | 0.2353 | 0.1951 | 0.2133 | 0.0134 | 0.7054 |
| `Kotak` | 169 / 52 | Logistic Regression | 0.5888 | 0.9292 | 0.5000 | 0.8125 | 0.5000 | 0.6190 | 0.0054 | 0.9133 |
| `Kotak` | 169 / 52 | Random Forest | 0.5581 | 0.9166 | 0.4808 | 0.5682 | 0.4808 | 0.5208 | 0.0170 | 0.4450 |
| `Kotak` | 169 / 52 | XGBoost | 0.5175 | 0.9171 | 0.4808 | 0.5435 | 0.4808 | 0.5102 | 0.0188 | 0.6778 |

---

## 4. Per-Pattern Validation Recall (`Centralized` @ `2.0% FPR` Operating Point)

| Fraud Pattern | Val Count | Logistic Regression | Random Forest | XGBoost |
|---|---:|---:|---:|---:|
| `abnormal_spending` | 73 | 0.3288 | 0.3973 | 0.4521 |
| `fan_in` | 14 | 0.8571 | 0.5714 | 0.7143 |
| `fan_out` | 16 | 0.8125 | 0.5625 | 0.6875 |
| `possible_account_takeover` | 75 | 0.3867 | 0.4400 | 0.4533 |
| `possible_mule_network` | 12 | 0.0000 | 0.0833 | 0.0000 |
| `rapid_burst` | 67 | 0.8358 | 0.8060 | 0.7313 |

---

## 5. Hyperparameters & Reproducibility

- **Logistic Regression:** `class_weight='balanced'`, `max_iter=1000`, `random_state=42`
- **Random Forest:** `n_estimators=200`, `max_depth=12`, `class_weight='balanced'`, `n_jobs=-1`, `random_state=42`
- **XGBoost:** `n_estimators=200`, `max_depth=5`, `learning_rate=0.05`, `scale_pos_weight=n_neg/n_pos` (train-only per scope; centralized=`75.89`), `eval_metric='aucpr'`, `random_state=42`

```powershell
.\.venv\Scripts\python.exe -m src.fraud_ml.experiments.run_stage3_baselines
```
