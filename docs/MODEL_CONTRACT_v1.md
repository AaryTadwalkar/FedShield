# FedShield Federated & Inference Model Contract (`MODEL_CONTRACT_v1`)

**Version:** `1.0.0` ([`configs/model_contract_v1.json`](../configs/model_contract_v1.json))  
**Owner:** Person 1 — Data Science & Fraud Detection  
**Consumers:** Person 2 (Federated Learning & CKKS Privacy), Person 3 (CPU Application & Integration)  
**Stage 3 Reference Runs:** [`evaluation/results/stage3_baselines.json`](../evaluation/results/stage3_baselines.json), [`evaluation/results/stage3_mlp_results.json`](../evaluation/results/stage3_mlp_results.json), [`stage3_baseline_report.md`](stage3_baseline_report.md)

---

## 1. Exact Feature Order & Preprocessing

- **Feature Contract:** `feature_contract_v1` (`v1.0.0`) — exact **33 ordered features** (`FEATURE_COLUMNS` in [feature_engineering.py](../src/fraud_ml/features/feature_engineering.py) & [feature_contract_v1.json](../configs/feature_contract_v1.json)).
  - Indices `0–19`: 20 continuous causal features (`amount` .. `receiver_amount_sum_1h`)
  - Indices `20–32`: 13 binary indicators (`is_new_beneficiary`, 6 `tx_type_*`, 6 `mcat_*`)
  - **`bank_id` is excluded (`DEC-005`)** so clients do not memorize bank-level prevalence differences.
- **Preprocessing (`CausalPreprocessor`):**
  - Standardizes indices `0–19` (`(x - mean) / scale`, clamping `std < 1e-6 -> 1.0`) and leaves indices `20–32` unchanged as `0.0 / 1.0`.
  - **In local-only / centralized baselines:** fitted solely on each scope's `train` split.
  - **In Federated Learning (Person 2):** compute per-bank local stats via `CausalPreprocessor.compute_local_stats(X_bank_train)` and aggregate via `CausalPreprocessor.from_federated_stats(stats_list)` without pooling raw records.

---

## 2. Input / Output Tensor Shapes

| Tensor | Shape | Dtype | Semantics |
|---|---|---|---|
| Model input `X` | `(B, 33)` | `torch.float32` | Preprocessed feature batch in exact `FEATURE_COLUMNS` order |
| Training target `y` | `(B, 1)` | `torch.float32` | Binary ground truth (`0.0` genuine, `1.0` fraud) |
| Model output `logits` | `(B, 1)` | `torch.float32` | Unnormalized log-odds emitted by `FedShieldMLP.forward(X)` |
| Inference probabilities | `(B, 1)` | `torch.float32` | `torch.sigmoid(logits)` in `[0.0, 1.0]` |

---

## 3. Shared MLP Architecture & Selection Rationale

Implemented in [`src/fraud_ml/models/mlp.py`](../src/fraud_ml/models/mlp.py) (`FedShieldMLP`):

```text
Input(33)
  -> Linear(33, 64) -> ReLU -> Dropout(0.15)
  -> Linear(64, 32) -> ReLU -> Dropout(0.15)
  -> Linear(32, 1)  [logits]
```

- **Total scalar parameters:** **`4,289`** (`0` non-parameter buffers — **no `BatchNorm` / `LayerNorm`** so FedAvg and TenSEAL CKKS average all tensors linearly without divergent running statistics).
- **Candidate comparison (Centralized `Val_May`: `20,683` rows / `257` fraud, `seed=42`, `15` epochs):**
  - `(64, 32)` (`4,289` params, best epoch `12`, fit `21.915s`): **Val AP = `0.4571`** (`0.457088`), **Val ROC-AUC = `0.9444`** (`0.944354`), **Val Recall@2%FPR = `0.5370`** (`0.536965`, `138/257`, actual FPR `0.0178`, Val Threshold `0.6388`) -> **Selected**
  - `(32, 16)` (`1,633` params, best epoch `10`, fit `10.935s`): Val AP = `0.4329` (`0.432882`), Val ROC-AUC = `0.9393` (`0.939342`), Val Recall@2%FPR = `0.5331` (`0.533074`, Val Threshold `0.6626`)
- **CKKS Packing Note for Person 2:**
  - `get_parameters_vector()` / `set_parameters_vector()` pack/unpack all `4,289` scalars in canonical `state_dict` order as a `1-D np.float32` array (`~17.16 KB` plaintext).
  - At TenSEAL `poly_modulus_degree = 8192` (`4,096` slots), `4,289` parameters exceed 1 ciphertext by `193` scalars — split into **2 ciphertext chunks** (e.g., `4,096 + 193`) or pack layer-wise. At `poly_modulus_degree = 16384` (`8,192` slots), the full vector fits in **1 single ciphertext**.

---

## 4. State-Dictionary Format & Versioning

Every client and global checkpoint shares exact identical keys and shapes:

| Key | Shape | Dtype | Parameters |
|---|---|---|---:|
| `net.0.weight` | `(64, 33)` | `torch.float32` | 2,112 |
| `net.0.bias` | `(64,)` | `torch.float32` | 64 |
| `net.3.weight` | `(32, 64)` | `torch.float32` | 2,048 |
| `net.3.bias` | `(32,)` | `torch.float32` | 32 |
| `net.6.weight` | `(1, 32)` | `torch.float32` | 32 |
| `net.6.bias` | `(1,)` | `torch.float32` | 1 |

- **Checkpoint payload format (`torch.save` with `weights_only=True` compatibility):** `{"model_config": dict, "state_dict": dict, "extra_meta": dict}` (all tensors serialized on CPU).
- **Initial global checkpoint & Person 2 handoff artifacts:**
  - [`models_export/handoff_p2/initial_mlp_v1.pt`](../models_export/handoff_p2/initial_mlp_v1.pt) (`seed=42`, `checkpoint_roundtrip_max_diff = 0.0`, `vector_roundtrip_max_diff = 0.0`)
  - [`models_export/handoff_p2/mlp_config_v1.json`](../models_export/handoff_p2/mlp_config_v1.json)
  - [`models_export/handoff_p2/test_batch_v1.pt`](../models_export/handoff_p2/test_batch_v1.pt) (`32` train samples: `16` positive / `16` negative, `X` shape `(32, 33)`, `sample_logits_shape` `(32, 1)`, **`initial_bce_loss = 0.728924`** [`0.7289239168167114`])

---

## 5. Loss Function, Optimizer & Bank-Local Batch Construction

- **Loss:** `torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor([w]))` where `w = min(50.0, n_neg_train / max(n_pos_train, 1))` (`compute_pos_weight()` computed strictly from local or round training labels).
- **Optimizer assumptions:** `AdamW(lr=1e-3, weight_decay=1e-4)` (`batch_size=256`).
- **Bank-local DataLoader ([`src/fraud_ml/data/torch_loaders.py`](../src/fraud_ml/data/torch_loaders.py)):**
  - `create_bank_dataloader(v2_dir, bank_id, split, preprocessor, batch_size=256, shuffle=True, include_test=False, exclude_patterns=None, phases=None)`
  - Held-out `test` split raises `PermissionError` unless `include_test=True`.
  - Stage 4 emerging-pattern masking passes `exclude_patterns=["possible_account_takeover"]` and `phases=...`.

---

## 6. Threshold Selection & Stage 3 Validation Comparison

Operating thresholds are selected **strictly on `val` (`Val_May`)** under a fixed false-positive budget (`max_fpr=0.02`) using `select_threshold_for_max_fpr(y_val, y_prob_val, max_fpr=0.02)`.

### Centralized Reference (`NON-PRIVATE POOLED REFERENCE`, `Val_May`: `20,683` rows, `257` fraud)

| Model | Val AP (AUPRC) | Val ROC-AUC | Recall@1%FPR | Recall@2%FPR | Val Threshold |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 0.3930 | 0.9358 | 0.5019 | 0.5214 | 0.7889 |
| Random Forest | 0.4522 | 0.9391 | 0.4864 | 0.5214 | 0.5240 |
| XGBoost | **0.4663** | 0.9417 | 0.4942 | 0.5331 | 0.6532 |
| **FedShieldMLP `(64, 32)`** | 0.4571 | **0.9444** | **0.5058** | **0.5370** | 0.6388 |

### Local-Only Per-Bank Validation Summary (`5` Private Silos, `Val_May`, `seed=42`)

| Bank (`Val` Fraud) | LR Val AP | RF Val AP | XGB Val AP | **MLP Val AP** | **MLP ROC-AUC** | **MLP Recall@2%FPR** | **MLP Val FPR / Thr** |
|---|---:|---:|---:|---:|---:|---:|---:|
| `SBI` (`53`) | 0.2428 | 0.2434 | 0.2049 | **0.2851** | 0.8886 | **0.4151** | `0.0161` / `0.4911` |
| `HDFC` (`46`) | 0.4555 | 0.3987 | 0.4083 | **0.4654** | 0.9539 | 0.5435 | `0.0047` / `0.8154` |
| `ICICI` (`65`) | 0.4753 | **0.5354** | 0.5107 | 0.5187 | 0.9137 | **0.5692** | `0.0169` / `0.7423` |
| `Axis` (`41`) | **0.3408** | 0.1836 | 0.1555 | 0.3401 | 0.8694 | **0.3171** | `0.0186` / `0.7417` |
| `Kotak` (`52`) | 0.5888 | 0.5581 | 0.5175 | **0.5951** | 0.9277 | **0.5000** | `0.0107` / `0.7038` |
| **5-Bank Mean** | 0.4206 | 0.3838 | 0.3594 | **0.4409** (`±0.1139`) | 0.9107 (`±0.0295`) | 0.4690 (`±0.0922`) | Mean F1 `0.4056` |

*(Note: Classical 5-bank mean Recall@2%FPR in [`stage3_baseline_report.md`](stage3_baseline_report.md) is `0.4702` for LR, `0.4181` for RF, and `0.4082` for XGBoost; `FedShieldMLP` leads all classical baselines on 5-bank mean AP `0.4409` and mean F1 `0.4056`, and beats RF/XGBoost on mean Recall@2%FPR `0.4690`.)*

- **Provisional CPU package ([`models_export/provisional_mlp_v1/`](../models_export/provisional_mlp_v1/threshold_config.json)):** Marked `provisional=true` (uses centralized reference weights + `Val_May` threshold **`0.638762`** [`0.6387622952461243`], `val_recall = 0.5370`, `val_fpr = 0.0178`, `val_precision = 0.2754`) for Person 3 app integration until replaced by the final validated Stage 6 federated global package (`models_export/fraud_model_v1/`).
