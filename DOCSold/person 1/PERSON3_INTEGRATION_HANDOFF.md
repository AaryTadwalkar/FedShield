# Person 3 Integration Handoff

**Author:** Person 1 (ML & Privacy layer)
**Date:** 2026-08-31
**Status:** All facts verified directly from `src/`, `models_export/`, `results/`, `configs/`, `docs/`. Nothing is inferred or fabricated.

---

## 1. Model Artifact

### Exact saved model paths

```
models_export/
  fraud_model.joblib           (6.1 MB)
  feature_transformer.joblib   (3.5 KB)
  metadata.joblib              (209 B)
```

All three files are required and must be loaded together via `ModelService.load()`.

### File format

All three files are **Python `joblib` binary format** (produced by `joblib.dump()`).

> **SCIKIT-LEARN VERSION WARNING (VERIFIED):** The artifacts were pickled with **scikit-learn 1.9.0**.
> Loading them in a different version environment (e.g. 1.7.2) produces `InconsistentVersionWarning`
> and may fail. The canonical environment requires scikit-learn >= 1.9.0.

### What is stored in each file

| File | Object type | Contents |
|---|---|---|
| `fraud_model.joblib` | `sklearn.ensemble.RandomForestClassifier` | 300-tree RF, `max_depth=12`, `class_weight="balanced"`, `random_state=42`. `n_features_in_=18` (13 engineered columns after OHE expansion = 11 numeric + 3 bank OHE + 4 type OHE). |
| `feature_transformer.joblib` | `sklearn.compose.ColumnTransformer` | Fitted on training partition of placeholder synthetic dataset. Numeric: median impute -> StandardScaler. Categorical: OneHotEncoder(handle_unknown="ignore"). |
| `metadata.joblib` | `dict` | `{'model_version': 'baseline-v0.1-random_forest', 'metrics': {'accuracy': 0.9967, 'precision': 0.9117, 'recall': 1.0, 'f1': 0.9538, 'roc_auc': 0.9999, 'confusion_matrix': [[9856, 34], [0, 351]]}}` |

> **IMPORTANT:** The metadata metrics are from the **placeholder synthetic dataset** — a generator artifact
> (disjoint fraud/genuine amount and hour ranges produce trivially separable classes). These are NOT
> research results. See Section 6 for canonical research numbers.

### Exact Python / library versions needed

```
numpy               (any recent)
pandas              (any recent)
scikit-learn        >= 1.9.0   # CRITICAL — artifacts pickled at 1.9.0
joblib              (ships with scikit-learn)
```

`flwr`, `tenseal`, `torch`, `xgboost`, `imbalanced-learn` are NOT needed for inference via ModelService.

### Exact loading code

```python
import sys
sys.path.insert(0, 'src')   # make src/ importable

from fraud_ml.models.model_interface import ModelService

# Loads all three .joblib files from models_export/ (auto-resolved from repo root)
service = ModelService.load()

# Or specify a custom directory:
from pathlib import Path
service = ModelService.load(model_dir=Path('/absolute/path/to/models_export'))
```

Source: `src/fraud_ml/models/model_interface.py`, lines 35-41.

### Exact inference code

```python
from fraud_ml.models.model_interface import ModelService

service = ModelService.load()

result = service.score(transaction_features)
# transaction_features: dict with exactly the FEATURE_COLUMNS keys (see Section 2)
# result -> {"fraud_probability": float, "risk_score": float, "model_version": str}
```

If any key in FEATURE_COLUMNS is missing, a `ValueError` is raised listing the missing keys.
Source: `src/fraud_ml/models/model_interface.py`, lines 43-56.

---

## 2. Input Feature Schema

### Exact ordered FEATURE_COLUMNS

Defined in `src/fraud_ml/features/feature_engineering.py`, line 97:

```python
FEATURE_COLUMNS = feature_columns()  # uses default FeatureSpec() — all families enabled
```

The default FeatureSpec (has_sender=True, has_receiver=True, has_bank=True,
has_transaction_type=True, has_intraday_time=True, velocity_windows={"1h":3600, "24h":86400})
produces this exact ordered list:

```python
[
    "amount",                            # 0  numeric
    "amount_zscore_vs_sender_history",   # 1  numeric
    "hour_sin",                          # 2  numeric
    "hour_cos",                          # 3  numeric
    "dow_sin",                           # 4  numeric
    "dow_cos",                           # 5  numeric
    "sender_txn_count_1h",               # 6  int count
    "sender_txn_count_24h",              # 7  int count
    "seconds_since_prev_sender_txn",     # 8  float seconds
    "is_new_beneficiary",                # 9  int 0 or 1
    "receiver_fan_in_count_1h",          # 10 int count
    "bank_id",                           # 11 str -> one-hot (3 learned values)
    "transaction_type",                  # 12 str -> one-hot (4 learned values)
]
```

13 pre-encoding columns expand to 18 post-OHE columns.
Verified: `fraud_model.joblib` has `n_features_in_=18`.

### Type of every feature (pre-encoding)

| Column | dtype | Notes |
|---|---|---|
| `amount` | float | INR, > 0 |
| `amount_zscore_vs_sender_history` | float | 0.0 if sender has < 3 prior transactions |
| `hour_sin` | float | sin(2pi*hour/24), range [-1, 1] |
| `hour_cos` | float | cos(2pi*hour/24), range [-1, 1] |
| `dow_sin` | float | sin(2pi*dayofweek/7), range [-1, 1] |
| `dow_cos` | float | cos(2pi*dayofweek/7), range [-1, 1] |
| `sender_txn_count_1h` | int | Count of sender's transactions in preceding 3600 s |
| `sender_txn_count_24h` | int | Count of sender's transactions in preceding 86400 s |
| `seconds_since_prev_sender_txn` | float | Seconds since prior txn; sentinel = 2,592,000 if no prior |
| `is_new_beneficiary` | int (0 or 1) | 1 if sender has never previously paid this receiver |
| `receiver_fan_in_count_1h` | int | Distinct senders to this receiver in preceding 1h (excl. current) |
| `bank_id` | str | Categorical; one-hot encoded |
| `transaction_type` | str | Categorical; one-hot encoded |

### Categorical features and encoding details

Two categorical columns: `bank_id`, `transaction_type`.

Encoder: `sklearn.preprocessing.OneHotEncoder(handle_unknown="ignore")`

**Exact categories in the fitted encoder (verified from `models_export/feature_transformer.joblib`):**

```python
bank_id:           ['HDFC', 'ICICI', 'SBI']
                   # -> 3 one-hot columns

transaction_type:  ['BILL_PAYMENT', 'IMPS', 'MERCHANT_PAYMENT', 'UPI_P2P']
                   # -> 4 one-hot columns
```

> **CRITICAL FOR PERSON 3:** These categories were fitted on the placeholder synthetic dataset only.
> If your dataset has different or additional bank names / transaction types, they are silently
> encoded as all-zeros (handle_unknown="ignore"). You MUST retrain the transformer on your dataset
> so the encoder learns your actual categories.

### Scaling / normalization method

Applied to all 11 numeric columns:

1. `SimpleImputer(strategy="median")` — median imputation, fitted on train partition only
2. `StandardScaler()` — zero-mean, unit-variance normalization, fitted on train partition only

Source: `src/fraud_ml/data/preprocessing.py`, `build_transformer()`, lines 35-57.

### Exact saved transformer artifact

- Path: `models_export/feature_transformer.joblib`
- Type: `sklearn.compose.ColumnTransformer`
- Internal structure: numeric pipeline (impute+scale) + categorical pipeline (OHE)
- Must be used via `transformer.transform(X)` at inference time, never re-fitted on test/inference data.

### How raw transaction data becomes model input

```
Person 3 raw CSV / DataFrame (canonical schema, see Section 4)
  |
  v  engineer_features(raw_df, spec=FeatureSpec())          [feature_engineering.py]
     Sorts by timestamp. Computes all 13 FEATURE_COLUMNS.
     Velocity/recency computed per sender_account_id (requires sender history).
  |
  v  temporal_train_test_split(features, test_size=0.2)     [preprocessing.py]
     Chronological 80/20 split — NOT random.
  |
  v  transformer.fit(X_train)   <- FIT ON TRAIN ONLY
     transformer.transform(X_test)
     Imputes + scales 11 numeric; one-hot encodes 2 categorical.
     13 cols -> 18 cols
  |
  v  model.predict_proba(X_transformed)[:, 1]
     -> fraud_probability in [0.0, 1.0]
```

At REAL-TIME inference (single transaction), the velocity and recency features require access
to the sender's historical transaction records. Person 3 / Person 2 must maintain a live
transaction store per `sender_account_id`.

---

## 3. Output Schema

### Exact return structure

```python
{
    "fraud_probability": float,   # [0.0, 1.0]
    "risk_score":        float,   # currently identical to fraud_probability
    "model_version":     str,     # e.g. "baseline-v0.1-random_forest"
}
```

Source: `src/fraud_ml/models/model_interface.py`, lines 50-56.

### fraud_probability — meaning and range

- Range: [0.0, 1.0]
- Meaning: `RandomForestClassifier.predict_proba(X)[0, 1]` — the RF's vote fraction for class 1 (fraud).
- Not post-hoc calibrated (no Platt or isotonic calibration applied).
- At threshold 0.5, corresponds to RF majority vote.

### risk_score — meaning and formula

- Range: [0.0, 1.0]
- Formula: `risk_score = fraud_probability` (exact identity, no transformation)
- Design intent (from code comment): kept as a separate field so Person 2's decision engine can
  apply non-ML adjustments (e.g. graph fan-out score) without changing the interface shape.
  Future versions may diverge from fraud_probability.

### model_version

- Current value (verified from `models_export/metadata.joblib`): `"baseline-v0.1-random_forest"`
- Format: `"{config.model_version}-{selected_model_name}"`
  where `model_version = "baseline-v0.1"` (from `configs/model_config.yaml` line 19)
  and selected model = whichever of LR/RF achieved higher training ROC-AUC.

### Real inference examples

> **IMPORTANT NOTE:** The current exported model was trained on the placeholder synthetic dataset
> with disjoint fraud/genuine ranges. These examples show the API contract. Exact numerical outputs
> below are NOT verified by live inference (sklearn version mismatch). Run yourself after installing
> scikit-learn==1.9.0. After you retrain on your own dataset, record actual output values as your
> integration test fixtures.

**Example 1 — Representative normal transaction**

```python
transaction_features = {
    "amount": 680.50,
    "amount_zscore_vs_sender_history": 0.0,   # no prior sender history
    "hour_sin": 0.9659,                        # 14:00
    "hour_cos": -0.2588,
    "dow_sin": 0.7818,                         # Tuesday
    "dow_cos": 0.6235,
    "sender_txn_count_1h": 1,
    "sender_txn_count_24h": 3,
    "seconds_since_prev_sender_txn": 2592000,  # sentinel (no prior transaction)
    "is_new_beneficiary": 1,
    "receiver_fan_in_count_1h": 0,
    "bank_id": "SBI",
    "transaction_type": "UPI_P2P",
}
result = service.score(transaction_features)
# Expected: low fraud_probability — NOT VERIFIED numerically
```

**Example 2 — High-risk pattern (large amount + unusual hour + rapid succession)**

```python
transaction_features = {
    "amount": 150000.0,
    "amount_zscore_vs_sender_history": 12.5,   # 12.5 SD above sender's history
    "hour_sin": 0.5,                            # approx 03:00
    "hour_cos": -0.866,
    "dow_sin": 0.2225,
    "dow_cos": 0.9749,
    "sender_txn_count_1h": 4,                   # rapid succession
    "sender_txn_count_24h": 6,
    "seconds_since_prev_sender_txn": 30.0,      # 30 seconds before
    "is_new_beneficiary": 1,
    "receiver_fan_in_count_1h": 3,
    "bank_id": "ICICI",
    "transaction_type": "UPI_P2P",
}
result = service.score(transaction_features)
# Expected: high fraud_probability — NOT VERIFIED numerically
```

**Example 3 — First-time sender**

```python
transaction_features = {
    "amount": 500.0,
    "amount_zscore_vs_sender_history": 0.0,   # no prior history
    "hour_sin": 0.0,                           # midnight
    "hour_cos": 1.0,
    "dow_sin": 0.0,
    "dow_cos": 1.0,
    "sender_txn_count_1h": 0,
    "sender_txn_count_24h": 0,
    "seconds_since_prev_sender_txn": 2592000,  # sentinel
    "is_new_beneficiary": 1,
    "receiver_fan_in_count_1h": 0,
    "bank_id": "HDFC",
    "transaction_type": "MERCHANT_PAYMENT",
}
result = service.score(transaction_features)
# Score driven largely by amount + bank/type one-hot signals — NOT VERIFIED numerically
```

---

## 4. Training Dataset Schema

### Raw transaction log (what Person 3 must produce)

Defined in `docs/transaction_schema.md` and `src/fraud_ml/adapters/base.py` (CANONICAL_COLUMNS):

| Column | Type | Constraints | Required? |
|---|---|---|---|
| `transaction_id` | str | unique | YES |
| `timestamp` | datetime64, tz-naive | any order; pipeline sorts | YES |
| `sender_account_id` | str | non-null; stable across account's history | YES |
| `receiver_account_id` | str | non-null; != sender_account_id | YES |
| `bank_id` | str | open set (SBI, HDFC, ICICI, ...) | YES |
| `amount` | float | > 0, in INR | YES |
| `transaction_type` | str | open set (UPI_P2P, MERCHANT_PAYMENT, BILL_PAYMENT, IMPS, ...) | YES |
| `label` | int | 0 or 1 | YES (training/evaluation only) |
| `fraud_type` | str | e.g. 'mule_new_beneficiary' | NO — not consumed by ML pipeline |

### Derived ML feature schema (computed by Person 1, NOT required from Person 3)

| Feature | Derived from raw columns | Notes |
|---|---|---|
| `amount` | `amount` | pass-through |
| `amount_zscore_vs_sender_history` | `sender_account_id`, `amount` | >= 3 prior txns required; else 0.0 |
| `hour_sin`, `hour_cos` | `timestamp.hour` | cyclical, period 24 |
| `dow_sin`, `dow_cos` | `timestamp.dayofweek` | cyclical, period 7 |
| `sender_txn_count_1h` | `sender_account_id`, `timestamp` | sliding window 3600 s |
| `sender_txn_count_24h` | `sender_account_id`, `timestamp` | sliding window 86400 s |
| `seconds_since_prev_sender_txn` | `sender_account_id`, `timestamp` | recency; sentinel 2,592,000 if first |
| `is_new_beneficiary` | `sender_account_id`, `receiver_account_id` | first-time sender-receiver pair flag |
| `receiver_fan_in_count_1h` | `receiver_account_id`, `sender_account_id`, `timestamp` | distinct senders, sliding 1h window |
| `bank_id` | `bank_id` | raw string -> one-hot encoded |
| `transaction_type` | `transaction_type` | raw string -> one-hot encoded |

### Mapping: Person 3's banking fields to required canonical columns

| Person 3 field | Maps to canonical column | Critical note |
|---|---|---|
| Any unique transaction identifier | `transaction_id` | string |
| Transaction datetime | `timestamp` | Parseable via `pd.read_csv(..., parse_dates=["timestamp"])` |
| Payer / sender account ID | `sender_account_id` | MUST be stable — same account uses same ID across all its transactions |
| Payee / receiver account ID | `receiver_account_id` | Same stability requirement |
| Sender's issuing bank | `bank_id` | New banks OK — silently zero-encoded until retrained |
| Payment method | `transaction_type` | New types OK — silently zero-encoded until retrained |
| INR transaction value | `amount` | float > 0 |
| Fraud ground truth | `label` | int 0 or 1 |

### Hard requirements for the label to be meaningful

From `docs/transaction_schema.md` and `docs/MASTER_RESEARCH_REPORT.md` Section 31:

1. Fraud and genuine **amount distributions must overlap >= 95%**. The placeholder generator fails this
   (disjoint ranges produce ROC-AUC 0.9999 — a generator artifact).
2. Fraud and genuine **hour-of-day distributions must overlap**.
3. Some legitimate accounts should exhibit occasional rapid repeat payments so velocity is not a perfect tell.
4. Multi-row fraud events (fan-out, rapid succession) must share one `sender_account_id` within realistic windows.
5. Fraud prevalence: target 0.1-1.5%.
6. Every `transaction_type` and `bank_id` value must contain some fraud instances.
7. Include temporal drift so chronological splits are non-trivial.

---

## 5. FL / HE Configuration

### Flower version

`flwr >= 1.34` (requirements.txt line 12).
All experiments use `flwr.server.strategy.FedAvg`, `FedProx`, and custom `WeightedFedAvg` subclass.

> NOTE: `flwr` is NOT currently installed in this machine's environment. 10 of 14 test files
> fail to collect. Install with `pip install "flwr>=1.34"` to run FL-dependent tests.

### Number of clients

5 simulated data silos (NOT banks).
Partition key: IEEE-CIS `ProductCD` field -> silos W, C, R, H, S.

| Silo | Train n | Train fraud | Fraud % | Share of all fraud |
|---|---:|---:|---:|---:|
| W | 346,001 | 7,159 | 2.07% | 43.13% |
| C | 56,410 | 6,391 | 11.33% | 38.50% |
| R | 32,203 | 1,169 | 3.63% | 7.04% |
| H | 29,691 | 1,377 | 4.64% | 8.30% |
| S | 8,127 | 503 | 6.19% | 3.03% |

Quantity skew: 42.6x. Label skew: 5.5x.

### Partitioning

By IEEE-CIS `ProductCD` column (a product-category field from one payment processor's e-commerce
data — NOT a bank partition). Alternative: hashed `card1` entity ID -> 5 balanced silos (control).

Source: `src/fraud_ml/federated/experiment.py`, line 59: `PARTITION_KEY = "ProductCD"`.

### Rounds

30. `DEFAULT_FL_CONFIG["num_rounds"] = 30`.

### Local epochs

2. `DEFAULT_FL_CONFIG["local_epochs"] = 2`.

### Learning rates

| Model | lr | Determined by |
|---|---|---|
| Linear (Phase 4 single-seed) | 0.05 | DEFAULT_FL_CONFIG |
| Linear (seed variance) | 0.01 | validation selection |
| MLP (seed variance, FedPer, Ditto) | 0.2 | validation selection |

### Batch size

512. `DEFAULT_FL_CONFIG["batch_size"] = 512`.

### L2 regularization

1e-4. `DEFAULT_FL_CONFIG["l2"] = 0.0001`.

### Aggregation strategy

| Phase | Strategy class | Notes |
|---|---|---|
| Phase 4 (FedAvg) | `flwr.server.strategy.FedAvg` | sample-count weighting |
| Phase 6 (FedProx) | `flwr.server.strategy.FedProx` | mu injected into client fit config |
| Reweighting | `fraud_ml.federated.strategy.WeightedFedAvg` | custom FedAvg subclass overriding `aggregate_fit` only |
| Phase 7 (FedPer) | `flwr.server.strategy.FedAvg` | only W1/b1 (256 params) aggregated; head never transmitted |
| Phase 8 (Ditto) | `flwr.server.strategy.FedAvg` | global model FedAvg; personalized model anchored locally |

### FedProx — configuration and selected mu

Source: `results/phase6_fedprox.json`, `docs/EXPERIMENT_STATUS.md`.

- Grid searched: {0, 0.01, 0.1, 0.5, 1, 2}
- Validation seeds: {11, 23, 37}
- Selected mu: 0.01 (beat plain FedAvg by < 1 seed-noise unit on validation)
- Stability constraint: lr * mu < 1 (at lr=0.2: mu < 5; at lr=0.05: mu < 20)
- Result: **NEGATIVE** — DeltaAUPRC = -0.0001, p=0.529, 5 wins / 5 losses
- **FedProx is NOT used in any final system configuration.**

### FedPer — configuration

Source: `src/fraud_ml/federated/mlp.py` (verified):

- Shared (aggregated): W1 (n_features x 16), b1 (16,) = 256 parameters
- Personal (local, never transmitted): W2 (16 x 1), b2 (1,) = 17 parameters
- SHARED_SLICE = slice(0, 2); PERSONAL_SLICE = slice(2, 4) in get_parameters() list
- Communication: 614,400 bytes over 30 rounds (6.2% lower than full MLP FedAvg)
- Result: **FAILS registered criterion.** Silo S AUPRC collapses from 0.1206 to 0.0456.

### Ditto — configuration

Source: `results/phase8_ditto.json` (verified):

- Lambda grid: {0.0, 0.1, 0.5, 1.0, 5.0, 20.0, 100.0}
- Validation seeds: {11, 23, 37}
- Selected lambda per silo: W=100, C=0, H=0, R=0, S=0.1
- Proximal formula (implicit/Ditto mode in mlp.py):
  `scale = 1/(1 + lr*lam); params = (params - lr*grad + lr*lam*anchor) * scale`
  Unconditionally stable for any lambda >= 0.
- Result: **FAILS registered criterion.** Silo S AUPRC = 0.0611 (down from 0.1206 under FedAvg).

### TenSEAL / CKKS — implementation status

**TenSEAL / CKKS is NOT IMPLEMENTED.**

Verification (all checked directly):
1. `src/fraud_ml/privacy/` contains only `__init__.py` with no code. No other Python files.
2. Zero imports of `tenseal` anywhere in the codebase.
3. `docs/EXPERIMENT_STATUS.md` line 25: Phase 9 status is `not implemented`.
4. `docs/ARCHITECTURE.md` lines 159-161: "`privacy/` — EMPTY — Reserved for CKKS/TenSEAL. No code yet."
5. `tenseal` is in `requirements.txt` line 15 but was never used.

### CKKS parameters present in code

**None.** No CKKS parameters (poly_modulus_degree, coeff_mod_bit_sizes, global_scale, etc.) exist
anywhere in this repository. The planned (not implemented) design is described in prose only in
`docs/MASTER_RESEARCH_REPORT.md` Section 30.

---

## 6. Performance — Canonical Completed Results

> **Primary metric: AUPRC.** ROC-AUC is dominated by the negative class at 0.13-3.5% prevalence.

### 6a. Centralized benchmarks — four public datasets

Source: `docs/RESULTS_SUMMARY.md`. Status: **COMPLETED / FROZEN**.
Seeds: 42 (single). Protocol: chronological 80/20 split, AUPRC-selected model.

| Dataset | Rows | Fraud % | Features | Model | Precision | Recall | F1 | ROC-AUC | AUPRC |
|---|---:|---:|---:|---|---:|---:|---:|---:|---:|
| Placeholder (fixture — DO NOT CITE) | 51,202 | 3.81 | 13 | RF | 0.9117 | 1.0000 | 0.9538 | 0.9999 | 0.9967 |
| BankSim | 594,643 | 1.21 | 9 | RF | 0.3920 | 0.8930 | 0.5448 | 0.9929 | **0.8270** |
| Credit Card | 284,807 | 0.17 | 33 | RF | 0.9661 | 0.7600 | 0.8507 | 0.9738 | **0.8172** |
| IEEE-CIS | 590,540 | 3.50 | 12 | RF | 0.1097 | 0.5428 | 0.1826 | 0.7656 | **0.1408** |
| PaySim (reference only — leakage excluded) | 6,362,620 | 0.13 | 6 | LR | 0.0107 | 0.7362 | 0.0210 | 0.8170 | 0.1031 |

### 6b. FedAvg — IEEE-CIS, ProductCD partition

Source: `results/phase4_fedavg.json`, `results/seed_variance_mlp.json`.
Status: **COMPLETED / FROZEN**. Dataset: IEEE-CIS. Partition: ProductCD.

Phase 4 single-seed (seed=42):

| Arm | AUPRC | Retention |
|---|---:|---:|
| Centralized linear | 0.0458 | 100% |
| FedAvg linear (ProductCD) | 0.0401 | 87.7% |
| Centralized linear (card1-hash balanced) | 0.0893 | 100% |
| FedAvg linear (card1-hash balanced) | 0.0875 | 98.0% |

10-seed means +/- SD (seed variance experiment):

| Arm | ProductCD AUPRC | card1-hash AUPRC |
|---|---|---|
| Centralized linear | 0.0455 +/- 0.0001 | 0.0889 +/- 0.0002 |
| FedAvg linear | 0.0394 +/- 0.0001 | 0.0868 +/- 0.0000 |
| Centralized MLP | 0.0712 +/- 0.0039 | 0.1299 +/- 0.0071 |
| FedAvg MLP | 0.0474 +/- 0.0012 | 0.1338 +/- 0.0096 |

### 6c. Per-silo AUPRC — personalization comparison

Source: `results/phase7_fedper.json`, `results/phase8_ditto.json`.
Status: **COMPLETED / FROZEN**. Dataset: IEEE-CIS. Model: MLP. Seeds: 10.

| Silo | Local-only | FedAvg | FedPer | Ditto (per-silo lambda) |
|---|---:|---:|---:|---:|
| C | 0.1926 | 0.1666 | 0.1852 | **0.1910** |
| H | 0.1778 | 0.1155 | 0.1480 | **0.1776** |
| R | 0.1667 | 0.1268 | 0.1373 | **0.1873** |
| S | 0.0414 | **0.1206** | 0.0456 | 0.0611 |
| W | 0.0396 | 0.0402 | 0.0404 | 0.0401 |

Pooled AUPRC retention: FedAvg 66.7% -> FedPer 77.4% -> Ditto 91.7%.
Both FedPer and Ditto FAIL the registered criterion (Silo S sacrificed in both).

### 6d. Concept shift validation

Source: `results/concept_shift_validation.json`.
Status: **COMPLETED / FROZEN**. Protocol: local-only vs FedAvg, 10 seeds, Bonferroni alpha=0.01.

| Silo | Local-only | FedAvg | Difference | p-value | W/L | Bonferroni significant? |
|---|---:|---:|---:|---:|---:|---|
| C | 0.1926 | 0.1666 | +0.0260 | 0.00004 | 10/0 | YES |
| H | 0.1778 | 0.1155 | +0.0622 | <0.00001 | 10/0 | YES |
| R | 0.1667 | 0.1268 | +0.0399 | 0.00506 | 8/2 | YES |
| S | 0.0414 | 0.1206 | -0.0792 | <0.00001 | 0/10 | YES |
| W | 0.0396 | 0.0402 | -0.0007 | 0.111 | 2/8 | no |

### 6e. Class imbalance — INCOMPLETE, DO NOT CITE

Source: `docs/EXPERIMENT_STATUS.md`. Status: **INCOMPLETE** (1 seed only, RF, Credit Card only).

| Treatment | AUPRC | Precision | Recall | FP | FN |
|---|---:|---:|---:|---:|---:|
| none | 0.7955 | 0.9808 | 0.6800 | 1 | 24 |
| class_weight (existing) | 0.8172 | 0.9661 | 0.7600 | 2 | 18 |
| smote @0.1 | 0.8194 | 0.9016 | 0.7333 | 6 | 20 |
| random_under @0.5 | 0.7956 | 0.2110 | 0.8667 | 243 | 10 |

These are smoke-test numbers only. Do not cite, do not report.

---

## 7. Known Limitations for Person 3 Integration

1. **Exported model was trained on placeholder data.** Retrain with `python -m fraud_ml.models.baseline`
   after providing your canonical CSV. The current exported model will not produce meaningful
   fraud probabilities on your Indian payments dataset.

2. **Scikit-learn version mismatch.** Artifacts pickled at scikit-learn 1.9.0; current environment
   is 1.7.2. Loading fails with `InconsistentVersionWarning`. Reproduce the training environment
   (scikit-learn >= 1.9.0) before loading.

3. **Random Forest cannot be federated.** The best centralized model (RF, AUPRC 0.8270 on BankSim)
   cannot be used in FedAvg (non-averageable parameters). FL experiments use logistic regression
   or MLP, which are weaker. Decide whether to export a centralized RF or a federated MLP/LR model.

4. **OneHotEncoder vocabulary is locked to placeholder data.** Only 3 banks and 4 transaction types
   are known. New values in your dataset are silently zero-encoded. Retraining registers new categories.

5. **Velocity and recency features require sender history at inference time.** `sender_txn_count_1h`,
   `seconds_since_prev_sender_txn`, `is_new_beneficiary`, and `amount_zscore_vs_sender_history`
   all need the sender's historical transaction records. A real-time integration (Person 2 / Person 3)
   must maintain a live transaction store per `sender_account_id`.

6. **The data-poor silo (S) problem is unresolved.** Both FedPer and Ditto sacrifice the smallest silo.
   If your bank partitions have a large size spread, this trade-off reappears by construction.
   This is a known open problem, not a tuning artifact.

7. **TenSEAL / CKKS is NOT implemented.** The `privacy/` module is empty. FL transmits plaintext
   parameter vectors. Model update confidentiality is not guaranteed.

8. **No differential privacy.** Raw transaction data never leaves clients (by construction), but
   parameter gradients can leak training data information. No DP mechanism is implemented.

9. **Preprocessing statistics are shared across silos.** The ColumnTransformer is fitted on the
   pooled training partition and shared with every client — a documented simplification.

10. **No mule fan-out / graph scenario in any public dataset.** None of the four evaluated public
    datasets contains cross-institution mule account chains. Person 3's generator is the first
    data source that can actually test this scenario.

11. **`flwr` is not installed in the current environment.** 10 of 14 tests fail at collection.
    Install `pip install "flwr>=1.34"` before running the full test suite.

12. **Placeholder AUPRC 0.9967 is a generator artifact.** Do not use Placeholder numbers as
    performance baselines. Use BankSim (AUPRC 0.8270) or Credit Card (0.8172) as reference.
