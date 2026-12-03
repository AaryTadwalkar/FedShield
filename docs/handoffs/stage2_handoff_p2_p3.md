# FedShield Stage 2 Team Handoff (Person 1 -> Person 2 & Person 3)

**Date:** 2026-11-30  
**Stage:** Stage 2 — Features, Fraud Labels & Validation (`dataset_v2`)  
**Contracts Frozen:** `feature_contract_v1` (`v1.0.0`), `label_mapping_v1` (`v1.0.0`), `split_manifest_v1` (`1.0.0`)

---

## 1. Handoff to Person 2 (Federated Learning & Privacy)

```text
Deliverable:   dataset_v2 Bank-Isolated Splits, Labels, Preprocessor & Exposure Matrix
Version:       dataset_v2 / feature_contract_v1 (v1.0.0, 33 features) / label_mapping_v1 (v1.0.0)
Location in repository:
  - Bank local parquet splits: data/versions/dataset_v2/banks/{SBI,HDFC,ICICI,Axis,Kotak}/
      * {train,val,test}_features.parquet   (exact 33 FEATURE_COLUMNS, unscaled)
      * {train,val,test}_labels.parquet     (transaction_id, label, y_pat_*)
      * {train,val,test}_metadata.parquet   (11 columns: transaction_id, timestamp, bank_id, sender_account_id, receiver_account_id, label, fraud_type, pattern_tags, campaign_id, split, phase)
  - Centralized reference:     data/versions/dataset_v2/centralized/{train,val,test}_*.parquet
  - Split manifest:            data/versions/dataset_v2/manifests/split_manifest_v1.json
  - Bank exposure matrix:      data/versions/dataset_v2/manifests/bank_exposure_matrix_v1.json
                               configs/bank_exposure_matrix_v1.json
  - Label ontology & mapping:  docs/label_definitions.md, configs/label_mapping_v1.json
  - Feature contract:          docs/feature_contract_v1.md, configs/feature_contract_v1.json
  - Validation audit report:   docs/dataset_validation_report.md
  - Loaders & preprocessor:    src/fraud_ml/data/splits.py (load_bank_split, load_centralized_split)
                               src/fraud_ml/data/preprocessing.py (CausalPreprocessor)

How to run/use it:
  1. Rebuild or verify dataset_v2:
       python -m src.fraud_ml.data.build_dataset_v2
       python -m src.fraud_ml.data.validate_v2
  2. Load local client data cleanly (held-out test is locked by default):
       X_tr, y_tr, m_tr = load_bank_split("data/versions/dataset_v2", bank_id, "train")
       X_va, y_va, m_va = load_bank_split("data/versions/dataset_v2", bank_id, "val")
  3. Compute privacy-preserving global scaling statistics without pooling raw rows:
       local_stats = [CausalPreprocessor.compute_local_stats(X_tr_bank) for ...]
       scaler = CausalPreprocessor.from_federated_stats(local_stats)
       X_scaled = scaler.transform(X_tr)   # exact (N, 33) float32 tensor
  4. Apply bank_exposure_matrix_v1.json for Stage 4 emerging-fraud rounds:
       - T0 (phase == "T0_JanFeb"): exclude "possible_account_takeover" at all 5 banks (98 rows).
       - T1 (phase == "T1_MarApr"): enable confirmed "possible_account_takeover" at Axis only
         (47 T1 rows total; 46 confirmed <= 2026-04-30 in Stage 4 R5..R8, 1 PENDING_POST_T1);
         keep zero labelled exposure at HDFC, ICICI, Kotak, SBI (85 recipient T1 rows excluded).
       - Val/Test (Val_May, Test_Jun): evaluate cross-bank transfer (Val_May: 8-19 per recipient
         [54 recipient / 75 total]; Test_Jun: 7-28 per recipient [60 recipient / 86 total]).

Expected input / output:
  - Input X: 33 ordered columns (FEATURE_COLUMNS). Note: bank_id is NOT a feature (DEC-005).
  - Target y: binary `label` (0/1) plus 6 optional `y_pat_*` multi-label columns.

Known limitations:
  - Because bank-local silos compute features strictly within bank_id == bank, cross-bank
    fan_in concentration from external sending banks is only visible in the centralized reference
    (documented honestly in feature_contract_v1.md).
  - Shared PyTorch MLP architecture (Stage 3 MODEL_CONTRACT_v1) is next.

What I need you to verify:
  1. Confirm load_bank_split() + CausalPreprocessor.from_federated_stats() load cleanly in your client pipeline.
  2. Confirm the 33-feature dimension and T0/T1 emerging exposure rules for possible_account_takeover.
```

---

## 2. Handoff to Person 3 (Application & Integration)

```text
Deliverable:   Inference Feature Contract, CPU Feature Function & 20 Parity Fixtures
Version:       feature_contract_v1 (v1.0.0)
Location in repository:
  - Feature contract spec:     docs/feature_contract_v1.md
  - Machine feature contract:  configs/feature_contract_v1.json
  - Python feature engine:     src/fraud_ml/features/feature_engineering.py
                               (engineer_features, engineer_single_transaction)
  - Scaler class:              src/fraud_ml/data/preprocessing.py (CausalPreprocessor)
  - 20 Sample Feature Vectors: data/versions/dataset_v2/handoffs/sample_features_p3.json
                               data/versions/dataset_v2/handoffs/sample_features_p3.csv

How to run/use it:
  1. Import and run exact causal features on CPU from your transaction history store:
       from src.fraud_ml.features import engineer_single_transaction, FEATURE_COLUMNS
       feats_df = engineer_single_transaction(incoming_tx_dict, prior_bank_history_df)
  2. Do NOT compute separate or approximate rolling feature formulas; call this shared function
     or replicate the exact formulas, cold-start defaults, and column order in configs/feature_contract_v1.json.
  3. Validate your feature assembly against sample_features_p3.json (contains both the raw payload
     and expected 33-element ordered feature vector).

Expected input / output:
  - Input: ScoringTimeTransaction payload + prior bank-local history DataFrame (timestamps <= tx timestamp).
  - Output: 1 x 33 float64 DataFrame in exact FEATURE_COLUMNS order with zero NaNs.

Known limitations:
  - Trained provisional PyTorch MLP checkpoint + threshold config will be delivered in Stage 3 (Week 4).

What I need you to verify:
  1. Confirm SQLite/Redis history lookups can supply sender prior stats (or full prior history) and
     24h receiver inflows in your bank-local simulator.
  2. Confirm sample_features_p3.json parses cleanly and matches your API schema types.
```

---

## 3. Verified `dataset_v2` Split Counts, Fraud Prevalence & `is_new_beneficiary` Summary

From [`split_manifest_v1.json`](../../data/versions/dataset_v2/manifests/split_manifest_v1.json), [`dataset_validation_report.md`](../dataset_validation_report.md), and live `dataset_v2` parquet files (`104,924` total rows: `103,544` genuine, `1,380` fraud = `1.3152%`):

| Scope | `train` (`< 2026-05-01`) Rows / Fraud (%) | `val` (`May 2026`) Rows / Fraud (%) | `test` (`Jun 2026`, Locked) Rows / Fraud (%) | `is_new_beneficiary` (All / Genuine / Fraud) |
|---|---:|---:|---:|---:|
| **Centralized (Pooled)** | 64,124 / 834 (`1.3006%`) | 20,683 / 257 (`1.2426%`) | 20,117 / 289 (`1.4366%`) | `0.3438` / `0.3363` / `0.9065` |
| `SBI` (Local) | 20,064 / 142 (`0.7077%`) | 6,530 / 53 (`0.8116%`) | 6,320 / 57 (`0.9019%`) | `0.3530` / `0.3485` / `0.9405` |
| `HDFC` (Local) | 21,411 / 208 (`0.9715%`) | 6,786 / 46 (`0.6779%`) | 6,643 / 58 (`0.8731%`) | `0.3131` / `0.3075` / `0.9359` |
| `ICICI` (Local) | 12,877 / 165 (`1.2814%`) | 4,217 / 65 (`1.5414%`) | 4,028 / 55 (`1.3654%`) | `0.3452` / `0.3373` / `0.9228` |
| `Axis` (Local) | 6,176 / 150 (`2.4288%`) | 1,979 / 41 (`2.0718%`) | 1,894 / 52 (`2.7455%`) | `0.3810` / `0.3694` / `0.8519` |
| `Kotak` (Local) | 3,596 / 169 (`4.6997%`) | 1,171 / 52 (`4.4406%`) | 1,232 / 67 (`5.4383%`) | `0.4042` / `0.3805` / `0.8750` |

*(Metadata schema invariant: all `18` `{train,val,test}_metadata.parquet` files share exact 11 columns `transaction_id`, `timestamp`, `bank_id`, `sender_account_id`, `receiver_account_id`, `label`, `fraud_type`, `pattern_tags`, `campaign_id`, `split`, `phase`; federated `CausalPreprocessor` parity delta `2.33e-10`.)*

---

## 4. Stage 2 Completion Gate Checklist

- [x] Every label has a clear definition ([`docs/label_definitions.md`](../label_definitions.md), [`configs/label_mapping_v1.json`](../../configs/label_mapping_v1.json)).
- [x] Features are time-safe and documented ([`docs/feature_contract_v1.md`](../feature_contract_v1.md), `0.0` future-mutation delta).
- [x] Exact model feature order is frozen and shared (`33` features in `FEATURE_COLUMNS` & [`configs/feature_contract_v1.json`](../../configs/feature_contract_v1.json)).
- [x] Chronological and bank-specific splits are reproducible ([`split_manifest_v1.json`](../../data/versions/dataset_v2/manifests/split_manifest_v1.json), `0` campaign crossings).
- [x] Held-out test split is programmatically locked (`include_test=False` guard in [`splits.py`](../../src/fraud_ml/data/splits.py)).
- [x] No evaluation-only field enters model feature matrices ([`validate_v2.py`](../../src/fraud_ml/data/validate_v2.py) verified `0` forbidden columns across `104,924` rows).
- [x] Bank exposure matrix created ([`configs/bank_exposure_matrix_v1.json`](../../configs/bank_exposure_matrix_v1.json), [`dataset_v2/manifests/bank_exposure_matrix_v1.json`](../../data/versions/dataset_v2/manifests/bank_exposure_matrix_v1.json)).
- [x] Validation report completed ([`docs/dataset_validation_report.md`](../dataset_validation_report.md)).
