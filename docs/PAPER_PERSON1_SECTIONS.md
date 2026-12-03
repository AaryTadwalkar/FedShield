# FedShield Paper Draft — Person 1 Methodology, Benchmark, and Empirical Sections

> **Document Scope:** Publication-ready methodology, synthetic benchmark engineering, causal feature specification, model selection, emerging-fraud propagation protocol, held-out evaluation, ablations, error anatomy, threats-to-validity, and integrated Person 2 federated HE & multi-population findings authored by **Person 1** (Data Science & Fraud Detection) and **Person 2** deliverables (`CKKS` reconstruction, `bfv-signed-limb-v1`, `DEV101/DEV102/EVAL999`, `v2`/`rev2` Gate 9 stops), aligned with `FedShield_Revised_Project_Proposal.docx` (§01–§07) and verified Stage 1–6 artifacts.
> **Live HE & System Integration Status:** Person 1's exported `models_export/fraud_model_v1/` retains its programmatic hook marker `PENDING_PERSON2_CKKS` (`--ckks-json` / `--ckks-ckpt`), while Person 2's completed HE findings (`CKKS` failure diagnosis + exact `bfv-signed-limb-v1` proofs) are integrated in **Section 9**. `[STAGE 8 PENDING: Person 3 live CPU application evaluation, latency, and architecture sections will be appended at Stage 8.]`

---

## 1. System Problem Formulation and Cross-Silo Threat/Privacy Motivation

### 1.1 Cross-Silo Emerging-Fraud Challenge

Digital payment networks process high-velocity retail, merchant, and corporate transfers across independent banking institutions. When an adversary introduces a previously unseen fraud modus operandi—such as an Account Takeover (ATO) campaign—at one institution (the *source bank*), other institutions (*recipient banks*) frequently possess zero locally confirmed labels for that emerging pattern. Training fraud classifiers strictly inside isolated institutional silos leaves recipient banks exposed until they independently suffer fraud losses, investigate disputes, and accumulate sufficient local labels. Conversely, pooling raw customer transaction ledgers across banks into a centralized data lake violates bank secrecy, customer privacy, and data-localization constraints (`FedShield_Revised_Project_Proposal.docx`, §01, §03).

FedShield investigates the central research question defined in the project specification:

> *Can privacy-preserving collaborative learning improve detection of emerging fraud patterns at banks with no prior labelled exposure, while maintaining detection of known fraud and limiting false alerts?*

Specifically, our framework models $K = 5$ heterogeneous simulated banking silos operating on Indian digital payment rails:

$$\mathcal{B} = \{\text{Axis},\ \text{HDFC},\ \text{ICICI},\ \text{Kotak},\ \text{SBI}\}$$

Each bank $b \in \mathcal{B}$ observes six behavioural fraud categories alongside legitimate lookalike commerce: `abnormal_spending`, `rapid_burst`, `possible_account_takeover`, `fan_out`, `fan_in`, and `possible_mule_network`. Following `FedShield_Revised_Project_Proposal.docx` (§02), labels represent *observable suspicious payment behaviour* rather than forensic proof of compromise or intent.

### 1.2 Formal Collaborative Learning Formulation

Every transaction $i$ originating at bank $b \in \mathcal{B}$ is mapped strictly from past bank-local scoring-time history (Section 3) to a fixed 33-dimensional feature vector $\mathbf{x}_i \in \mathbb{R}^{33}$ (`feature_contract_v1`, `v1.0.0`), paired with a binary target $y_i \in \{0, 1\}$ ($1$ = fraudulent scenario event, $0$ = genuine transaction or victim-initiated transfer) and an evaluation-only multi-label pattern vector $\mathbf{y}_{\text{pat}, i} \in \{0, 1\}^6$. Crucially, `bank_id` is excluded from $\mathbf{x}_i$ (`DEC-005`) so models learn transferable behavioural signals rather than memorizing institutional fraud prevalence differences.

Across chronological rounds $r \in \{R1, \dots, R8\}$, each bank $b$ maintains a private local dataset $\mathcal{D}_b^{(r)} = \{(\mathbf{x}_i, y_i)\}_{i=1}^{n_b^{(r)}}$ without sharing raw rows. Starting from a shared global weight vector $\theta_{\text{global}}^{(r-1)} \in \mathbb{R}^{d}$ ($d = 4,289$), bank $b$ updates local parameters $\theta_b^{(r)}$ by minimizing a cost-sensitive binary cross-entropy objective with optional FedProx proximal drift regularization (Li et al., MLSys 2020):

$$\min_{\theta_b} \ \mathcal{L}_b\big(\theta_b;\, \mathcal{D}_b^{(r)}\big) + \frac{\mu}{2} \left\| \theta_b - \theta_{\text{global}}^{(r-1)} \right\|_2^2$$

where $\mathcal{L}_b$ uses `BCEWithLogitsLoss` with positive-class weight $w_{\text{pos}, b}^{(r)} = \min\!\left(50.0,\, \frac{n_{\text{neg}, b}^{(r)}}{\max(n_{\text{pos}, b}^{(r)},\, 1)}\right)$ and $\mu \ge 0$ controls client drift. The coordinator aggregates bank updates linearly over normalized round weights $w_b^{(r)} \ge 0$ ($\sum_{b \in \mathcal{B}} w_b^{(r)} = 1$):

$$\theta_{\text{global}}^{(r)} = \sum_{b \in \mathcal{B}} w_b^{(r)}\, \theta_b^{(r)}$$

### 1.3 Privacy Boundaries and Person 1–2–3 System Interface

FedShield separates training-time privacy from live CPU scoring (`FedShield_Revised_Project_Proposal.docx`, §03):

1. **Threat Model & Permitted Disclosures:** The federated coordinator is modeled as honest-but-curious. Banks never exchange raw transactions, customer identifiers, or raw feature matrices. Federated feature standardization relies solely on per-bank sufficient statistics $(n_b, \sum \mathbf{x}_b, \sum \mathbf{x}_b^2)$ via `CausalPreprocessor.from_federated_stats(...)`.
2. **Person 1 $\rightarrow$ Person 2 FL/CKKS Contract (`MODEL_CONTRACT_v1`):** Person 1 provides isolated bank silos (`dataset_v2/banks/{bank}/`), round manifests (`round_manifests_seed_{seed}.json`), the shared buffer-free `FedShieldMLP` checkpoint (`models_export/handoff_p2/initial_mlp_v1.pt`), and a scalar-linear aggregation formulation $\sum_{b} w_b \cdot \operatorname{Enc}(\theta_b)$ directly compatible with Person 2's Flower + TenSEAL CKKS pipeline (McMahan et al., AISTATS 2017; Cheon et al., ASIACRYPT 2017; Benaissa et al., ICLR DPML / arXiv 2021). CKKS encryption protects model updates against coordinator inspection under the honest-but-curious model; it does not eliminate all inference or malicious-client threats (`Proposal §03`). Moreover, when scalar weights $w_b^{(r)}$ increase after source-bank confirmation (`source_boost8x_fedprox`, Section 6.2), protected scalar weighting or secure scheduling is required per `Proposal §05` because boost timing reflects source-bank confirmation status.
3. **Person 1 $\rightarrow$ Person 3 CPU Decision Engine Contract:** At inference time, each bank deploys the versioned global `FedShieldMLP` copy locally on CPU (`FedShieldInferenceService`), applying `Val_May`-calibrated `max_fpr <= 0.02` thresholds alongside local behavioural/graph explanations and human-in-the-loop review replay (`stage4_replay_p3.json`, `41` events). Centralized pooled baselines (`NON-PRIVATE POOLED REFERENCE`) are reported solely as non-private empirical upper bounds and are excluded from deployment claims.

---

## 2. Dataset Design, Schema, and Non-IID Split Architecture (`dataset_v1` and `dataset_v2`)

### 2.1 Synthetic Benchmark Design and Explicit Scope Disclaimer

All bank shares, customer counts, INR transaction magnitudes, temporal drifts, and fraud prevalences in `dataset_v1` (`configs/dataset_v1.json`, generator `v1.1.0`, `seed=42`) are **synthetic simulation assumptions** calibrated for reproducible federated learning research; they are **not** empirical Indian banking, NPCI, or RBI statistics (`docs/dataset_specification.md` §2; `Proposal §04`).

`dataset_v1` simulates **6 calendar months** (`2026-01-01 00:00:00` to `2026-06-30 23:59:59` UTC) across `10,000` accounts and **`104,924`** transactions (**`103,544`** genuine, **`1,380`** fraudulent, global prevalence **`1.3152%`**, falling within the configured `[0.1%, 1.5%]` target band). Accounts are partitioned across four customer segments with distinct latent spending and frequency offsets: `retail_salaried` (`4,023` accounts, `40.23%`), `micro_merchant` (`2,379`, `23.79%`), `affluent_corporate` (`1,909`, `19.09%`), and `casual_digital` (`1,689`, `16.89%`). Transactions span six digital payment rails (`UPI`, `NEFT`, `RTGS`, `IMPS`, `credit_card`, `debit_card`) and six merchant categories (`p2p_transfer`, `retail_merchant`, `utilities_bills`, `ecommerce`, `travel_dining`, `corporate_settlement`), with **`15.15%`** of genuine transfers crossing institutional boundaries (`docs/dataset_profiling_report.md`).

To prevent trivial linear separation or temporal shortcuts while preserving causal attack signatures, generator `v1.1.0` enforces:
- **Contract B (Strict Bank Ownership):** Every transaction is assigned strictly to the sender account's bank (`transaction.bank_id == accounts[sender_account_id].bank_id`); receiver bank identity is never exposed in scoring features.
- **Contract E (Scenario-Then-Label Causality):** Ground-truth labels (`label` $\in \{0, 1\}$) and `pattern_tags` originate exclusively from the generative event prior to transaction emission, never from post-hoc feature thresholding.
- **Contract J (Anti-Shortcut Distribution Overlap with Preserved Bursts & Spend Shifts):** Histogram intersection $\sum_k \min(P_{\text{fraud}, k},\, P_{\text{genuine}, k})$ (Swain & Ballard, IJCV 1991) achieves **`0.955212`** over 20 combined quantile amount bins and **`0.955943`** over 24 hourly bins (both exceeding the `>= 0.95` hard threshold). Crucially, post-audit calibration (`data/generators/__main__.py`) preserves **100% of burst timing windows, `abnormal_spending` positive log-scale spend shifts (`+0.50..+0.90` / `+0.20`), ATO `probe < drain` ordering, and structural network patterns**: hour calibration shifts only non-structural campaigns atomically inside their split phase, and amount matching adjusts only eligible excess rows (`rapid_burst`, single-tx non-elevated `ATO`).
- **Legitimate Hard Negatives & Repeat-Beneficiary Book (`new_beneficiary_rate = 0.20`):** Genuine traffic (`label=0`) explicitly incorporates `2%` large purchases (`2.0x–3.5x`), `4%` legitimate 3–6 transaction burst days, `5%` off-peak timing, `10` legitimate corporate/merchant fan-out disbursements, `12` legitimate popular-merchant fan-in clusters, victim-initiated outgoing legs (`Victim -> Mule A`) in multi-hop chains (`docs/label_definitions.md`), and a **chronological per-sender repeat-beneficiary book** (`genuine.py`): after an account's initial transfer, subsequent genuine payments sample an unseen beneficiary with `new_beneficiary_rate = 0.20` (`80%` repeat counterparties, yielding `33.63%` overall `is_new_beneficiary` across all `103,544` genuine rows including cold-start first transfers and lookalikes, vs. `26.54%` on subsequent genuine transfers).
- **Bi-Monthly Temporal Drift:** Traffic volume weight increases across `Jan-Feb` (`0.28`, `29,382` TX, `391` fraud, `0.2363` UPI share, mean `INR 47,750.75`), `Mar-Apr` (`0.33`, `34,742` TX, `443` fraud, `0.2789` UPI share, mean `INR 51,023.41`), and `May-Jun` (`0.39`, `40,800` TX, `546` fraud, `0.3147` UPI share, mean `INR 53,292.29`), reflecting `+0.04` UPI drift per period and `1.00 / 1.05 / 1.10` amount scaling.

### 2.2 Non-IID Bank Heterogeneity and Chronological Split Architecture

Table 1 summarizes the five heterogeneous bank silos across both `dataset_v1` profiling metrics and `dataset_v2` chronological splits (`configs/dataset_v1.json`, `docs/dataset_profiling_report.md`, `docs/dataset_validation_report.md`, `split_manifest_v1.json`).

**Table 1: Simulated Non-IID Bank Silo Profiles (`dataset_v1`) and Chronological `Train / Val / Test` Partitions (`dataset_v2`).**

| Bank | Accounts (Share) | Total TX (`v1`) | Fraud TX (`v1` Prev.) | Median / Mean INR | TX / Sender | Mean Hour | Primary Rails (`v1` Weights) | `Train_Apr` (`Jan–Apr`) TX / Fraud (Prev.) | `Val_May` (`May`) TX / Fraud (Prev.) | `Test_Jun` (`Jun`) TX / Fraud (Prev.) |
|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|
| **SBI** | 3,500 (35%) | 32,914 | 252 (0.77%) | 39,780.54 / 92,883.22 | 9.40 | 12.94 | NEFT (30%), RTGS (25%) | 20,064 / 142 (0.7077%) | 6,530 / 53 (0.8116%) | 6,320 / 57 (0.9019%) |
| **HDFC** | 2,500 (25%) | 34,840 | 312 (0.90%) | 13,309.42 / 45,117.13 | 13.94 | 14.86 | UPI (35%), Credit Card (25%) | 21,411 / 208 (0.9715%) | 6,786 / 46 (0.6779%) | 6,643 / 58 (0.8731%) |
| **ICICI** | 2,000 (20%) | 21,122 | 285 (1.35%) | 7,901.91 / 23,628.89 | 10.56 | 14.90 | Balanced (15–20% across 6) | 12,877 / 165 (1.2814%) | 4,217 / 65 (1.5414%) | 4,028 / 55 (1.3654%) |
| **Axis** | 1,200 (12%) | 10,049 | 243 (2.42%) | 6,013.82 / 15,680.53 | 8.37 | 13.83 | UPI (35%), Debit Card (30%) | 6,176 / 150 (2.4288%) | 1,979 / 41 (2.0718%) | 1,894 / 52 (2.7455%) |
| **Kotak** | 800 (8%) | 5,999 | 288 (4.80%) | 4,439.89 / 10,717.02 | 7.50 | 13.83 | IMPS (38%), UPI (30%) | 3,596 / 169 (4.6997%) | 1,171 / 52 (4.4406%) | 1,232 / 67 (5.4383%) |
| **Total / Pooled** | **10,000 (100%)** | **104,924** | **1,380 (1.3152%)** | — | — | — | 6 Digital Rails | **64,124 / 834 (1.3006%)** | **20,683 / 257 (1.2426%)** | **20,117 / 289 (1.4366%)** |

*(Note: `[FIG: docs/plots/bank_volume_and_fraud.svg]`, `[FIG: docs/plots/bank_amount_distributions.svg]`, `[FIG: docs/plots/bank_rail_mix.svg]`, `[FIG: docs/plots/overlap_distributions.svg]`, and `[FIG: docs/plots/temporal_drift.svg]` visualize Stage 1 scale heterogeneity, Contract J overlap, and bi-monthly UPI drift.)*

Table 2 reports the exact distribution across all six behavioural fraud categories (`docs/dataset_profiling_report.md`, `docs/dataset_validation_report.md`, `dataset_v2` centralized metadata/label Parquets).

**Table 2: Behavioural Fraud Pattern Inventory (`dataset_v1` Primary `fraud_type` and `dataset_v2` Multi-Label `y_pat_*` Split Breakdown).**

| Pattern (`fraud_type`) | Primary Rows (`v1`) | Share of Fraud | Multi-Label `y_pat_*` Rows (`v2`) | `Train_Apr` Primary (`T0` / `T1`) | `Val_May` Primary | `Test_Jun` Primary |
|---|---:|---:|---:|---:|---:|---:|
| `possible_account_takeover` | 391 | 28.33% | 391 | 230 (98 / 132) | 75 | 86 |
| `rapid_burst` | 384 | 27.83% | 475 | 246 (108 / 138) | 67 | 71 |
| `abnormal_spending` | 337 | 24.42% | 549 | 186 (98 / 88) | 73 | 78 |
| `fan_in` | 132 | 9.57% | 132 | 82 (42 / 40) | 14 | 36 |
| `fan_out` | 91 | 6.59% | 91 | 60 (30 / 30) | 16 | 15 |
| `possible_mule_network` | 45 | 3.26% | 45 | 30 (15 / 15) | 12 | 3 |
| **Total Fraud Rows** | **1,380** | **100.00%** | **303 multi-tag rows (`>1` tag)** | **834 (391 / 443)** | **257** | **289** |

`[FIG: docs/plots/fraud_pattern_breakdown.svg — Stage 1 Primary Fraud Pattern Counts Across the 1,380 Fraudulent Transactions]`

### 2.3 Schema Separation and Temporal Integrity Audit (`dataset_v2`)

`dataset_v1` separates scoring-time fields (`transactions.csv`, 9 columns, SHA-256 `0303b4484eb03014ecba9bce89ce12ad48bc6bee4a9f3d763296e3bf16248818`) from evaluation-only metadata (`evaluation_metadata.csv`: `transaction_id`, `label`, `fraud_type`, `pattern_tags`, `campaign_id`, aligned 1:1 on `transaction_id`). In `dataset_v2`, data is strictly partitioned by calendar boundaries (`DEC-007`):
- **`Train_Apr` (`< 2026-05-01 00:00:00`):** `64,124` rows (`min` `2026-01-01 01:44:51`, `max` `2026-04-30 23:53:49`), further divided into pre-emergence **`T0_JanFeb`** (`29,382` rows, `391` fraud) and emergence **`T1_MarApr`** (`34,742` rows, `443` fraud).
- **`Val_May` (`2026-05-01` to `< 2026-06-01`):** `20,683` rows (`min` `2026-05-01 00:41:52`, `max` `2026-05-31 23:55:05`).
- **`Test_Jun` (`>= 2026-06-01 00:00:00`):** `20,117` rows (`min` `2026-06-01 00:35:46`, `max` `2026-06-30 23:59:40`), programmatically quarantined behind `include_test=True` (`PermissionError` otherwise) across all Stages 2–4 and Stage 5 tuning (`DEC-007`, `DEC-010`).

Automated validation (`docs/dataset_validation_report.md`) verified: `0` missing or non-finite values across `104,924` rows, `0` duplicate transaction IDs, `0` fraud campaigns crossing split boundaries, `0` repeated `(sender -> receiver)` fraud actor pairs across splits, and `0.0` maximum feature delta on the first `2,000` rows when rows $\ge 2,000$ are mutated.

---

## 3. Leak-Free Causal Feature Engineering (`feature_contract_v1`, 33 Features)

### 3.1 Strictly Causal Arrival Pass and Silo Scoping

Features are engineered in `src/fraud_ml/features/feature_engineering.py` (`feature_contract_v1`, `v1.0.0`) via a single deterministic $O(N)$ pass sorted stably by `(timestamp, transaction_id)` using UTC POSIX epoch seconds. When processing transaction $i$ at timestamp $t_i$, all rolling windows, Welford online moments, last-seen timestamps, and seen-beneficiary sets reflect **strictly prior arrivals** satisfying $(t_j, \text{id}_j) < (t_i, \text{id}_i)$; row $i$ updates internal state only *after* its 33-dimensional feature vector is emitted. Both offline parquet builders (`engineer_features`) and online CPU serving (`engineer_single_transaction`) share this identical engine.

Crucially, `dataset_v2` computes bank-local feature tables (`dataset_v2/banks/{bank}/`) strictly over transactions originating at that bank (`bank_id == bank`), whereas centralized non-private tables (`dataset_v2/centralized/`) compute features over the pooled multi-bank ledger (`DEC-007`). Consequently, `receiver_fan_in_*` in private silos captures only same-bank inflows visible to bank $b$, isolating cross-bank structural limitations honestly rather than masking them through illegal raw pooling. All identifier and evaluation fields (`transaction_id`, `sender_account_id`, `receiver_account_id`, `bank_id`, `currency`, `label`, `fraud_type`, `pattern_tags`, `campaign_id`, `receiver_bank_id`) are strictly excluded (`DEC-005`).

### 3.2 Feature Specification (20 Continuous + 13 Binary)

Table 3 details all 33 ordered columns across the seven functional feature groups (`configs/feature_contract_v1.json`, `docs/feature_contract_v1.md`, `src/fraud_ml/experiments/run_stage5_evaluation.py`).

**Table 3: Frozen 33-Feature Specification (`feature_contract_v1`, `v1.0.0`).**

| Indices | Semantic Group (Stage 5 Ablation Key) | Feature Names | Exact Definition & Cold-Start Default |
|---:|---|---|---|
| `0–1` | `amount_scale` (`2` cols) | `amount`, `log_amount` | Raw INR transfer amount ($> 0$) and $\ln(1 + \text{amount})$. |
| `2–5` | `cyclical_time` (`4` cols) | `hour_sin`, `hour_cos`, `dow_sin`, `dow_cos` | $\sin/\cos\!\left(2\pi \cdot \text{hour}/24\right)$ and $\sin/\cos\!\left(2\pi \cdot \text{dow}/7\right)$, $\text{dow}\in\{0\dots 6\}$. |
| `6–10` | `sender_history_deviation` (`5` cols) | `sender_prior_tx_count`, `amount_zscore_vs_sender_history`, `amount_ratio_vs_sender_mean`, `seconds_since_prev_sender_txn`, `log_seconds_since_prev_sender_txn` | Prior sender count ($0.0$ cold-start); Welford online $z$-score $(\text{amt}-\bar{x}_{\text{prior}})/\max(s_{\text{prior}}, 1.0)$ if $n_{\text{prior}} \ge 3$ and $M_2 > 0$, clipped to $[-10.0, 20.0]$ ($0.0$ cold-start); ratio $\text{amt}/\max(\bar{x}_{\text{prior}}, 1.0)$ ($1.0$ cold-start); inter-tx gap $(t_i - t_{\text{prev}})$ with $30$-day sentinel `2,592,000.0` s (`~14.768` log) if cold-start. |
| `11–16` | `velocity_burst_windows` (`6` cols) | `sender_txn_count_1h`, `sender_txn_count_24h`, `sender_amount_sum_1h`, `sender_amount_sum_24h`, `sender_distinct_receivers_1h`, `sender_distinct_receivers_24h` | Reference-counted sliding deques over strictly prior sender arrivals in $[t_i - 3600\text{s}, t_i]$ (`1h`) and $[t_i - 86400\text{s}, t_i]$ (`24h`), defaulting to $0.0$. |
| `17–19` | `receiver_fan_in` (`3` cols) | `receiver_fan_in_count_1h`, `receiver_fan_in_count_24h`, `receiver_amount_sum_1h` | Distinct prior senders paying `receiver_account_id` in `1h` / `24h` and `1h` incoming amount sum (bank-local in silos), defaulting to $0.0$. |
| `20` | `beneficiary_novelty` (`1` col) | `is_new_beneficiary` | `1.0` if `(sender, receiver)` pair never seen in strictly prior history (`1.0` cold-start), else `0.0`. |
| `21–32` | `rail_and_category` (`12` cols) | `tx_type_{UPI, NEFT, RTGS, IMPS, credit_card, debit_card}`, `mcat_{p2p_transfer, retail_merchant, utilities_bills, ecommerce, travel_dining, corporate_settlement}` | Vocabulary-pinned one-hot indicators (`0.0` for unseen categories); left unscaled as `0.0 / 1.0`. |

### 3.3 Federated Sufficient-Statistics Standardization (`CausalPreprocessor`)

Indices `0–19` (continuous features) are standardized to zero mean and unit variance (`std < 1e-6` clamped to `1.0`), whereas binary indicators `20–32` remain unscaled. In local and centralized baselines, `CausalPreprocessor.fit(X_train)` uses only that scope's `train` split. In federated experiments, each bank $b$ computes local summary moments $(n_b, \mathbf{s}_b, \mathbf{q}_b) = \big(n_b,\, \sum_{i \in b}\mathbf{x}_i,\, \sum_{i \in b}\mathbf{x}_i^2\big)$ via `compute_local_stats`, and `from_federated_stats` recovers exact global scaling parameters without raw data exchange:

$$\boldsymbol{\mu}_{\text{fed}} = \frac{\sum_{b} \mathbf{s}_b}{\sum_{b} n_b}, \qquad \boldsymbol{\sigma}_{\text{fed}} = \sqrt{\max\!\left(\mathbf{0},\ \frac{\sum_b \mathbf{q}_b}{\sum_b n_b} - \boldsymbol{\mu}_{\text{fed}}^2\right)}$$

Stage 2 validation (`docs/dataset_validation_report.md`) confirmed numerical equivalence between federated statistics and pooled standardization to within `2.33e-10` maximum absolute difference.

---

## 4. Model Selection and CKKS-Compatible MLP Architecture (`FedShieldMLP`)

### 4.1 Architecture Design and CKKS Compatibility (`DEC-008`)

To support horizontal weight averaging under Flower FedAvg and TenSEAL CKKS homomorphic encryption (`MODEL_CONTRACT_v1`, `configs/model_contract_v1.json`), we freeze `FedShieldMLP` (`src/fraud_ml/models/mlp.py`):

$$\text{Input}(33) \rightarrow \text{Linear}(33, 64) \rightarrow \text{ReLU} \rightarrow \text{Dropout}(0.15) \rightarrow \text{Linear}(64, 32) \rightarrow \text{ReLU} \rightarrow \text{Dropout}(0.15) \rightarrow \text{Linear}(32, 1)$$

This network outputs raw logits of shape `(B, 1)` during training (`BCEWithLogitsLoss`, `pos_weight = min(50.0, n_neg / max(n_pos, 1))`, `AdamW(lr=0.001, weight_decay=0.0001)`, `batch_size=256`) and applies `torch.sigmoid` only at inference. Its `state_dict` contains strictly six `float32` tensors (`net.0.{weight,bias}`, `net.3.{weight,bias}`, `net.6.{weight,bias}`) totaling exactly **`4,289` scalar parameters** (`2,112 + 64 + 2,048 + 32 + 32 + 1`, `~17.16 KB` plaintext) and **`0` non-parameter buffers** (`buffers == []`).

Two architectural decisions govern CKKS and FL compatibility:
1. **Zero Normalization Buffers:** We intentionally omit `BatchNorm` and `LayerNorm` because running mean/variance buffers diverge across non-IID bank silos (`SBI 0.77%` / `HDFC 0.90%` vs. `Kotak 4.80%` fraud; `SBI` mean `INR 92.9k` vs. `Kotak` `INR 10.7k`) and are incompatible with simple additive ciphertext averaging.
2. **Compact Flat-Vector Packing (`4,289` Scalars):** `get_parameters_vector()` / `set_parameters_vector()` flatten all `4,289` parameters into a canonical 1-D vector. Under TenSEAL CKKS (Cheon et al., ASIACRYPT 2017; Benaissa et al., ICLR DPML / arXiv 2021), the entire model fits in **1 ciphertext** at `poly_modulus_degree = 16384` (`8,192` slots) or **2 ciphertext chunks** (`4,096 + 193` scalars) / layer-wise ciphertexts at `poly_modulus_degree = 8192` (`4,096` slots).

### 4.2 Neural Width Selection and Comparison Against Classical Baselines

On centralized `Val_May` (`20,683` rows, `257` positives, `seed=42`, 15 epochs, `evaluation/results/stage3_mlp_results.json`), the `(64, 32)` architecture (`4,289` params) outperformed a narrower `(32, 16)` candidate (`1,633` params) across every validation metric—**Val AP = `0.4571`** (`0.457088`, epoch `12`) vs. `0.4329` (`0.432882`, epoch `10`), **Val ROC-AUC = `0.9444`** (`0.944354`) vs. `0.9393` (`0.939342`), and **Val Recall@2%FPR = `0.5370`** (`0.536965`) vs. `0.5331` (`0.533074`)—and was therefore frozen as the Stage 3 neural contract.

We benchmark `FedShieldMLP` against three non-federated classical models (`Logistic Regression`, `Random Forest` (Breiman, Machine Learning 2001), and `XGBoost` (Chen & Guestrin, KDD 2016)):

- **Centralized Non-Private Upper Bound (`Val_May` Stage 3 / Stage 5):** When all `64,124` training rows are pooled non-privately (`stage3_baselines.json`, `stage3_mlp_results.json`), `XGBoost` achieves **`0.4663`** Val AP (`max_depth=5`, ROC-AUC `0.9417`; **`0.4749`** at `max_depth=4, lr=0.05` in Stage 5 tuning), closely followed by `FedShieldMLP` (**`0.4571`** Val AP, highest Stage 3 Val ROC-AUC **`0.9444`**), `Random Forest` (`0.4522` AP, `0.9391` ROC), and `Logistic Regression` (`0.3930` Stage 3 / `0.4014` `lr_c0_1` Stage 5).
- **Bank-Local Private Silos (`Val_May` Stage 3):** Conversely, when evaluated strictly inside each of the 5 private bank silos (`docs/stage3_baseline_report.md`, `stage3_mlp_results.json`), `FedShieldMLP` achieved the highest 5-bank mean Val AP (**`0.4409`** vs. `Logistic Regression` `0.4206`, `Random Forest` `0.3838`, `XGBoost` `0.3594`) and `0.4690` mean Recall@2%FPR (`SBI 0.4151`, `HDFC 0.5435`, `ICICI 0.5692`, `Axis 0.3171`, `Kotak 0.5000`; per-bank Val APs `0.2851`, `0.4654`, `0.5187`, `0.3401`, `0.5951`).

**Why Shallow MLP Trades Pooled AP for Federated Compatibility:** Non-differentiable axis-aligned tree ensembles (`Random Forest`, `XGBoost`) excel on pooled tabular interactions (`Amount` $\times$ `Velocity` thresholds), yielding higher centralized AP on held-out `Test_Jun` (`0.4743` for `Random Forest` and `0.4648` for `XGBoost` vs. `0.4101 ± 0.0297` for pooled `FedShieldMLP`). However, gradient-boosted decision trees cannot be aggregated across silos via simple linear ciphertext summation $\sum_b w_b \operatorname{Enc}(\theta_b)$ without specialized federated tree protocols. A shallow buffer-free MLP (`4,289` continuous weights) intentionally trades centralized pooled tabular sharpness for exact differentiability, FedProx regularization, and 1–2 ciphertext CKKS linear aggregation.

---

## 5. Emerging-Fraud Discovery and Cross-Silo Propagation Protocol (`emerging_ato_v1`)

### 5.1 Pattern Designation and Zero-Overlap Quarantine (`DEC-006`, `DEC-009`)

Although `configs/dataset_v1.json` initially noted `fan_in` as a candidate emerging pattern, Stage 2 empirical auditing (`DEC-006`, `docs/emerging_fraud_protocol.md`) designated **`possible_account_takeover`** emerging at **`Axis`** (source bank) with **`HDFC`, `ICICI`, `Kotak`, and `SBI`** as zero-exposure recipient banks for two rigorous reasons:
1. **100% Bank-Local Feature Computability:** Unlike `fan_in`—whose external sending banks are invisible inside isolated `bank_id == B` silos—`possible_account_takeover` manifests through sender-local timing, unseen beneficiary (`is_new_beneficiary`), spending deviation (`amount_zscore_vs_sender_history`), and probe velocity.
2. **Statistical Power Across All Silos:** `fan_in` yields sparse test rows per bank (`6–8`), whereas `possible_account_takeover` provides **`47`** `T1_MarApr` source events at `Axis`, **`75`** `Val_May` cases (`21` `Axis`; `10, 19, 17, 8` = `54` across recipients), and **`86`** `Test_Jun` cases (`26` `Axis`; `7, 11, 28, 14` = `60` across recipients; `bank_exposure_matrix_v1.json`).

Across all 8 federated training rounds (`R1..R8`), all **`98`** `T0_JanFeb` ATO labels across the 5 banks (`Axis 20, HDFC 28, ICICI 21, Kotak 23, SBI 6`) and all **`85`** `T1_MarApr` ATO labels at recipient banks (`HDFC 13, ICICI 22, Kotak 39, SBI 11`) are strictly masked out of training manifests, guaranteeing **zero labelled ATO exposure at recipient banks** (`0` recipient ATO labels in `R1..R8`).

### 5.2 Eight-Round Chronological Schedule and Delayed Review Simulator

The protocol (`configs/emerging_scenario_v1.json`, `round_schedule.json`, `evaluation/results/stage4_review_timeline_v1.json`) spans **8 cumulative time-ordered rounds** (`R1..R8`):
- **Pre-Emergence (`R1..R3`, cutoff `2026-02-28 23:59:59`):** Trains solely on `T0_JanFeb` known patterns (`2,791` `Axis` rows with `48` known positives; `26,493` recipient rows with `245` known positives; `0` ATO anywhere).
- **Emergence Observation & Confirmation Lag (`R4`, cutoff `2026-03-04 11:09:14`):** Dynamically set to `+24h` after the earliest `Axis` `T1_MarApr` ATO arrival (**`TXN_00030607_c764a96b` at `2026-03-03 11:09:14`**). Because investigator review enforces `review_delay_hours = 48.0`, **`0` ATO labels are released at `R4`** (`1` queued unconfirmed at `Axis`), capturing the real-world operational confirmation lag.
- **Incremental Confirmation Windows (`R5..R8`):** Cutoffs `2026-03-18`, `2026-04-02`, `2026-04-17`, and `2026-04-30 23:59:59` release an `Axis` ATO transaction into round training **iff** `confirmed_at <= round_cutoff`.

To model realistic label arrival (`src/fraud_ml/scenarios/review_simulator.py`), `CausalPreEmergenceScorer` trains a 5-fold `T0_JanFeb` known-pattern `FedShieldMLP` (`max_fpr <= 0.02`, zero `val`/`test` access) and flags incoming `Axis T1_MarApr` rows (`3,365` total: `3,283` genuine, `35` known fraud, `47` ATO) if `mlp_score >= thr_t0` OR the causal heuristic (`amount_zscore_vs_sender_history >= 2.0` AND `is_new_beneficiary == 1.0`) triggers. `DelayedReviewSimulator` resolves flagged alerts through capacity-limited **`HUMAN_TRIAGE_REVIEW`** (`48.0h + U[0, 6]h` jitter, queue cap `max_daily_reviews = 25/day`) and unflagged fraud through **`CUSTOMER_DISPUTE_CHARGEBACK`** (`168.0h + U[0, 12]h` jitter, `24.0h` dispute report lead). Across seeds `[42, 43, 44]` (`evaluation/results/stage4_review_timeline_v1.json`):
- **Flagged & Rejected:** `188.0` transactions flagged at arrival (`203 / 136 / 225` per seed); `166.33` resolved as `FALSE_POSITIVE_REJECTED` (`180 / 117 / 202`); peak daily triage load `9–10/day <= 25/day` (`0` overflow-delayed items across all 3 seeds).
- **ATO Confirmation Channels & Lag:** `4.67` ATO cases (`5 / 4 / 5`) confirmed via 48h triage and `42.33` (`42 / 43 / 42`) via 168h customer dispute, with mean ATO confirmation latency **`162.081` hours** (`min 48.687h`, `max 179.919h`).
- **Cumulative Release & `PENDING_POST_T1` Holdout:** Cumulative confirmed `Axis` ATO labels released across `R4 / R5 / R6 / R7 / R8` are `0 / 4 / 21 / 34 / 46` (`seeds 42, 43`) and `0 / 4 / 21 / 35 / 46` (`seed 44`; 3-seed mean **`0.0 / 4.0 / 21.0 / 34.33 / 46.0`**). One late-April confirmation falling after `2026-04-30 23:59:59` (`1` in every seed; `TXN_00063065_b5efa320` in `seed 42`) stays strictly quarantined as `PENDING_POST_T1`. By `R8` (`seed=42`, `round_schedule.json`), `Axis` holds `6,155` rows (`83` known + `46` ATO) while the four recipients hold `57,785` rows (`521` known + `0` ATO). Additionally, **`41`** chronological replay events (`25` `Axis T1_MarApr` + `16` recipient `Val_May`) are exported to `stage4_replay_p3.json` for Person 3's interactive reviewer simulator.

### 5.3 Campaign, Entity, and Feature-Space Independence Audit (`independence_audit.json`)

Read-only auditing over all `47` `Axis` `T1_MarApr` ATO events (`30` unique campaigns, `28` unique senders) against all recipient `Val_May` (`54` ATO) and `Test_Jun` (`60` ATO) sets verifies **`all_zero_overlap_verified = true`** (`0` shared `campaign_id`, `0` shared `sender_account_id`, `0` shared `(sender, receiver)` pairs, `0` shared `transaction_id`). In `T0`-standardized 20-dimensional continuous feature space, every recipient slice satisfies `min_euclidean_distance > 0.5`: `HDFC` (`Val 2.1296`, `Test 2.2728`), `ICICI` (`Val 1.7138`, `Test 1.4809`), `Kotak` (`Val 1.5308`, `Test 0.9893`), and `SBI` (`Val 1.6974`, `Test 2.6367`), ruling out duplicated templates. Simultaneously, genuine ATO-like hard negatives (`is_new_beneficiary == 1.0` and `zscore >= 2.0`) are preserved in every round, growing from `183` across the 5 banks in `R1` to **`749`** in `R8` (`Axis 62`, `HDFC 297`, `ICICI 148`, `Kotak 33`, `SBI 209`), alongside `15,677 -> 25,403` genuine unseen-beneficiary transfers.

---

## 6. Experimental Setup, Hyperparameter Tuning (`Val_May`), and Final Held-Out Evaluation (`Test_Jun`)

### 6.1 Leakage-Free Evaluation Protocol and Frozen Threshold Law

All model and hyperparameter selection (`src/fraud_ml/experiments/run_stage5_tuning.py`, `199.862s` CPU, `seed=42`) ran strictly with `include_test=False` on `Val_May` (`test_split_touched = false`). For every arm, bank, and round, the operating decision threshold was calibrated strictly on `Val_May` via `select_threshold_for_max_fpr(y_val, y_prob_val, max_fpr=0.02)` and **frozen unchanged** for single-pass out-of-sample evaluation on held-out `Test_Jun` (`20,117` rows, `289` positives, `86` ATO, `1.4366%` prevalence) across seeds `[42, 43, 44]` (`src/fraud_ml/experiments/run_stage5_evaluation.py`, `258.844s` CPU).

Federated candidates were ranked on `Val_May` (`R8`) by the pre-registered composite score:

$$S_{\text{val}} = 0.45\,\text{MeanRecipEmgRec} + 0.25\,\text{WorstRecipEmgRec} + 0.15\,\text{MeanRecipKnownMacro} + 0.15\,\text{MeanRecipAP}$$

subject to a strict **Tier-1 Guardrail**: (i) zero recipient bank exhibiting catastrophic known-pattern forgetting relative to `R4` (`known_macro_retention_delta >= -0.05` for every recipient bank in `{HDFC, ICICI, Kotak, SBI}`) and (ii) `mean_recipient_fpr <= 0.02`.

### 6.2 Phase 5.1 Validation-Only Tuning Results (`Val_May`, `seed=42`)

Table 4 reports all nine federated mitigation trials executed on `Val_May` (`evaluation/results/stage5_tuning_log.json`).

**Table 4: Phase 5.1 Federated Mitigation Sweep on `Val_May` (`seed=42`, `R8` Metrics, `include_test=False`).**

| Trial (`R1..R8`) | Weighting (`Axis` Wt) | `mu` | `lr` / `Ep` / `PW` | Gate Status | Val Comp. Score | Source `Axis` ATO Rec | Mean Recip. ATO Rec | Worst Recip. ATO Rec (Bank) | Mean Recip. Known Macro | Mean Recip. AP | Mean Recip. FPR | Forgetting Banks (`< -0.05`) |
|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| `baseline_fedavg` | `sample` (`0.0963`) | 0.00 | 1e-3 / 2 / 50 | `PASS` | 0.1210 | 0.0000 | 0.0132 | 0.0000 (`HDFC`) | 0.3842 | 0.3829 | 0.0112 | `[]` (`SBI -0.0429`) |
| `sample_fedavg_lr2e3_ep4` | `sample` (`0.0963`) | 0.00 | 2e-3 / 4 / 50 | `PASS` | 0.1279 | 0.0952 | 0.0279 | 0.0000 (`HDFC`) | 0.3779 | 0.3913 | 0.0078 | `[]` |
| `sample_fedprox_mu05` *(Best Unboosted)* | `sample` (`0.0963`) | 0.05 | 1e-3 / 4 / 50 | `PASS` | 0.1404 | 0.0476 | 0.0591 | 0.0000 (`HDFC`) | 0.3598 | 0.3991 | 0.0115 | `[]` (`SBI -0.0071`) |
| `equal_client_fedavg` | `equal` (`0.2000`) | 0.00 | 1e-3 / 3 / 50 | `MEAN_OK` | 0.1488 | 0.0000 | 0.0738 | 0.0000 (`HDFC`) | 0.3824 | 0.3882 | 0.0133 | `['SBI']` (`-0.0571`) |
| `equal_client_fedprox` | `equal` (`0.2000`) | 0.05 | 1e-3 / 4 / 50 | `MEAN_OK` | 0.1491 | 0.0000 | 0.0772 | 0.0000 (`HDFC`) | 0.3625 | 0.4000 | 0.0125 | `['Kotak']` (`-0.1000`) |
| `equal_client_pw75_ep4` | `equal` (`0.2000`) | 0.01 | 2e-3 / 4 / 75 | `MEAN_OK` | 0.1262 | 0.1429 | 0.0279 | 0.0000 (`HDFC`) | 0.3738 | 0.3841 | 0.0050 | `['Kotak']` (`-0.1400`) |
| `source_boost2x_fedprox` | `source_boost 2x` (`0.3333`) | 0.01 | 1e-3 / 3 / 50 | `MEAN_OK` | 0.1487 | 0.0000 | 0.0772 | 0.0000 (`HDFC`) | 0.3616 | 0.3978 | 0.0129 | `['SBI']` (`-0.0571`) |
| `source_boost4x_fedprox` | `source_boost 4x` (`0.5000`) | 0.01 | 1e-3 / 3 / 50 | `PASS` | 0.1450 | 0.0952 | 0.0625 | 0.0000 (`HDFC`) | 0.3691 | 0.4098 | 0.0078 | `[]` |
| **`source_boost8x_fedprox`** *(Winner)* | **`source_boost 8x` (`0.6667`)** | **0.01** | **1e-3 / 3 / 50** | **`PASS`** | **0.4049** | **0.2381** | **0.4366** | **0.3529 (`Kotak`)** | **0.3696** | **0.4316** | **0.0137** | **`[]`** (`SBI -0.0143`) |

Key validation-tuning findings (`configs/stage5_final_config.json`):
- **Tier-1 Winner (`fedavg_tuned` = `source_boost8x_fedprox`):** `source_boost8x_fedprox` (`weighting_mode="source_boost"`, `source_boost_factor=8.0`, assigning equal `0.20` weights in `R1..R4` and post-confirmation `Axis` weight `8/12 = 0.6667` vs. `0.0833` per recipient in `R5..R8`, `fedprox_mu=0.01`, `lr=0.001`, `local_epochs=3`, `max_pos_weight=50.0`) passed the strict Tier-1 per-bank zero-forgetting guardrail (`Val_May R4` known macro `0.3664` $\rightarrow$ `R8` `0.3696`, delta `+0.0032`, worst bank `SBI -0.0143`), elevated `Val_May` recipient ATO recall **33.2×** over `baseline_fedavg` (`0.4366` vs. `0.0132`), eliminated worst-bank collapse (`0.3529` at `Kotak` vs. `0.0000` at `HDFC`), and raised `Val_May` composite score from `0.1210` to **`0.4049`**.
- **Unboosted Contrast & Proposal §05 Weighting–Privacy Trade-Off:** Without confirmation-triggered boosting, **`sample_fedprox_mu05`** (`weighting_mode="sample"`, `fedprox_mu=0.05`, `lr=0.001`, `local_epochs=4`, `max_pos_weight=50.0`) was the strongest unboosted strict-`PASS` configuration (`composite = 0.1404`, `Val_May` recipient ATO recall `0.0591`, worst bank `0.0000` at `HDFC`), while equal-weight variants (`equal_client_fedavg`, `equal_client_fedprox`) improved mean ATO recall to `0.0738–0.0772` but tripped the `-0.05` strict per-bank guardrail at `SBI` (`-0.0571`) or `Kotak` (`-0.1000`). Although `source_boost8x_fedprox` remains 100% compatible with scalar-linear CKKS homomorphic summation $\sum_b w_b \operatorname{Enc}(\theta_b)$, activating the `8x` source multiplier after `Axis` confirms ATO labels creates an explicit **weighting–privacy trade-off per `Proposal §05`**: boost timing reveals *which* silo confirmed emerging fraud and *when*, meaning production deployments under an honest-but-curious coordinator require protected/oblivious scalar weighting or secure weight scheduling.
- **Non-Federated Reference Selection (`Val_May`):** Among 5 centralized `R8` MLP configs (`0.50*AP + 0.50*EmgRec`), **`mlp_ep15_lr2e3_pw50`** (`epochs=15, lr=0.002, max_pos_weight=50.0`) won (`score = 0.3521`, pooled Val AP `0.3842`, emerging recall `0.3200`). Among 7 classical configurations, **`xgb_d4_lr005`** (`n_estimators=200, max_depth=4, lr=0.05`, Val AP `0.4749`, ROC-AUC `0.9417`), **`lr_c0_1`** (`C=0.1`, Val AP `0.4014`), and **`rf_d12_n200`** (`n_estimators=200, max_depth=12`, Val AP `0.4522`) were frozen.

### 6.3 Held-Out `Test_Jun` Multi-Seed Comparison (`seeds = 42, 43, 44`)

Table 5 presents the frozen-threshold held-out `Test_Jun` benchmark (`20,117` rows, `289` fraud, `86` ATO) across all privacy scopes (`evaluation/results/stage5_test_results.json`).

**Table 5: Held-Out `Test_Jun` Multi-Seed Evaluation Under Frozen `Val_May` (`max_fpr <= 0.02`) Thresholds.**

| Arm | Privacy Scope | Seeds | Pooled `Test_Jun` AP | ROC-AUC | Op. F1 | Test FPR | Source `Axis` ATO Rec | Mean Recip. ATO Rec | Worst Recip. ATO | Mean Recip. Known Macro | Mean Recip. FPR |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `logistic_regression` | `NON-PRIVATE POOLED REFERENCE` | 1 (`42`) | `0.4124` | `0.9373` | `0.2923` | `0.0337` | `0.3846` | `0.3003` | `0.2727` | `0.5895` | `0.0234` |
| `random_forest` | `NON-PRIVATE POOLED REFERENCE` | 1 (`42`) | **`0.4743`** | `0.9420` | `0.4048` | `0.0158` | `0.3462` | `0.2378` | `0.1429` | `0.4836` | `0.0141` |
| `xgboost` | `NON-PRIVATE POOLED REFERENCE` | 1 (`42`) | `0.4648` | **`0.9465`** | **`0.4118`** | `0.0181` | `0.4615` | `0.2516` | `0.0000` | `0.5581` | `0.0093` |
| `local_only_before` | `BANK-LOCAL SILO (NO COLLABORATION)` | 3 (`42–44`) | `0.2367 ± 0.0159` | `0.8359 ± 0.0030` | `0.2406 ± 0.0044` | `0.0224 ± 0.0005` | `0.0000 ± 0.0000` | `0.0465 ± 0.0342` | `0.0000 ± 0.0000` | `0.3730 ± 0.0127` | `0.0198 ± 0.0023` |
| `fedavg_baseline` (`R8`) | `FEDERATED PLAINTEXT (STAGE 4 R8)` | 3 (`42–44`) | `0.2540 ± 0.0082` | `0.8131 ± 0.0018` | `0.2679 ± 0.0031` | `0.0185 ± 0.0011` | `0.0000 ± 0.0000` | `0.0227 ± 0.0000` | `0.0000 ± 0.0000` | `0.3548 ± 0.0035` | `0.0151 ± 0.0010` |
| **`fedavg_tuned` (`R8`)** | **`FEDERATED PLAINTEXT (STAGE 5 WINNER R8)`** | 3 (`42–44`) | **`0.2887 ± 0.0073`** | **`0.9094 ± 0.0009`** | `0.2834 ± 0.0057` | `0.0228 ± 0.0008` | `0.3333 ± 0.0181` | **`0.1851 ± 0.0215`** | **`0.1082 ± 0.0245`** | `0.3652 ± 0.0012` | `0.0217 ± 0.0003` |
| `centralized_source_confirmed_ref` | `NON-PRIVATE POOLED REFERENCE (R8 CONFIRMED)` | 3 (`42–44`) | `0.3434 ± 0.0165` | `0.9160 ± 0.0019` | `0.3287 ± 0.0057` | `0.0197 ± 0.0008` | `0.3590 ± 0.0790` | `0.1596 ± 0.0111` | `0.0714 ± 0.0000` | `0.4084 ± 0.0058` | `0.0136 ± 0.0005` |
| `centralized_pooled_ref` | `NON-PRIVATE POOLED REFERENCE (FULL TRAIN)` | 3 (`42–44`) | `0.4101 ± 0.0297` | `0.9392 ± 0.0006` | `0.3615 ± 0.0046` | `0.0219 ± 0.0007` | `0.3974 ± 0.0363` | `0.2124 ± 0.0551` | `0.0476 ± 0.0673` | `0.5657 ± 0.0094` | `0.0185 ± 0.0008` |
| `ckks_fedavg_after` | `FEDERATED CKKS ENCRYPTED` | — | *Parameter-gate failure (see Section 9.1; superseded by `bfv-signed-limb-v1` on `DEV101`/`EVAL999` in Section 9.2; `fraud_model_v1` export retains `PENDING_PERSON2_CKKS` marker)* | — | — | — | — | — | — | — | — |

`[FIG: docs/plots/stage5_model_comparison.svg — Stage 5 Test_Jun Model Comparison Across Overall AP, Known Macro Recall, Recipient Emerging Recall, and Test FPR]`

`[FIG: docs/plots/stage5_pr_curves.svg — Stage 5 Test_Jun Precision-Recall Curves Against the 1.4366% Random Baseline]`

Additional `Test_Jun` reference benchmarks (`stage5_test_results.json`):
- **Centralized Classical Fixed-FPR Oracle Curves (`1% / 2% / 5%` FPR):** `logistic_regression` achieves `0.5260 / 0.5433 / 0.6021` (at `Val_May` thr `0.7818`: Precision `0.1969`, Recall `0.5675`, FPR `0.0337`, TP=`164`, FP=`669`, FN=`125`, TN=`19,159`); `random_forest` achieves `0.4948 / 0.5536 / 0.6332` (at thr `0.5240`: Precision `0.3276`, Recall `0.5294`, FPR `0.0158`, TP=`153`, FP=`314`, FN=`136`, TN=`19,514`); `xgboost` achieves `0.5571 / 0.5813 / 0.6401` (at thr `0.6687`: Precision `0.3188`, Recall `0.5813`, FPR `0.0181`, TP=`168`, FP=`359`, FN=`121`, TN=`19,469`).
- **Bank-Local Classical Silos (5 full-`train` silos, `seed=42`, non-masked):** `logistic_regression` achieves mean recipient AP `0.3666`, mean recipient ATO recall `0.3271` (worst `0.2727` `ICICI`, `Axis` `0.3462`); `random_forest` `0.3933`, `0.1843` (`0.0000` `SBI`, `Axis` `0.3077`); `xgboost` `0.3534`, `0.1794` (`0.0000` `SBI`, `Axis` `0.2692`).
- **Source-Local Progression (`Axis R4` $\rightarrow$ `Axis R8`, 3-seed):** Training `Axis` locally on `R8` (`46` confirmed ATO rows) lifts `Axis` ATO recall from `0.0000 ± 0.0000` (`R4`) to `0.3077 ± 0.0314` (`R8`), a local gain of `+0.3077 ± 0.0314`.

### 6.4 Round-by-Round `R1..R8` Dynamics and Scientific Interpretation

Table 6 traces multi-seed `Test_Jun` evolution from `R1` to `R8` for `fedavg_baseline` versus `fedavg_tuned` (`source_boost8x_fedprox`).

**Table 6: Multi-Seed `R1..R8` Trajectory on Held-Out `Test_Jun` (`mean ± std` Across Seeds `42, 43, 44`).**

| Round | `fedavg_baseline` Recip. ATO Rec | `fedavg_baseline` Known Macro | `fedavg_baseline` Recip. AP | `fedavg_tuned` Recip. ATO Rec | `fedavg_tuned` Worst ATO | `fedavg_tuned` Known Macro | `fedavg_tuned` Recip. AP | `fedavg_tuned` `Axis` ATO |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `R1` (`T0`) | `0.0000 ± 0.0000` | `0.3214 ± 0.0014` | `0.2416` | `0.0000 ± 0.0000` | `0.0000` | `0.3155 ± 0.0028` | `0.2456` | `0.0000 ± 0.0000` |
| `R2` (`T0`) | `0.0179 ± 0.0000` | `0.3437 ± 0.0076` | `0.2386` | `0.0119 ± 0.0084` | `0.0000` | `0.3484 ± 0.0083` | `0.2448` | `0.0000 ± 0.0000` |
| `R3` (`T0`) | `0.0179 ± 0.0000` | `0.3662 ± 0.0067` | `0.2505` | `0.0179 ± 0.0000` | `0.0000` | `0.3654 ± 0.0079` | `0.2605` | `0.0000 ± 0.0000` |
| `R4` (Lag `0` ATO) | `0.0179 ± 0.0000` | `0.3709 ± 0.0000` | `0.2582` | `0.0119 ± 0.0084` | `0.0000` | `0.3709 ± 0.0000` | `0.2747` | `0.0000 ± 0.0000` |
| `R5` (`4` `Axis` ATO) | `0.0000 ± 0.0000` | `0.3625 ± 0.0017` | `0.2738` | `0.0060 ± 0.0084` | `0.0000` | `0.3701 ± 0.0012` | `0.2818` | `0.0000 ± 0.0000` |
| `R6` (`21` `Axis` ATO) | `0.0119 ± 0.0084` | `0.3622 ± 0.0068` | `0.2885` | `0.0179 ± 0.0000` | `0.0000` | `0.3546 ± 0.0152` | `0.2826` | `0.0000 ± 0.0000` |
| `R7` (`34–35` `Axis` ATO) | `0.0152 ± 0.0107` | `0.3598 ± 0.0099` | `0.3034` | `0.0179 ± 0.0146` | `0.0000` | `0.3506 ± 0.0039` | `0.3126` | `0.0385 ± 0.0544` |
| **`R8` (`46` ATO)** | **`0.0227 ± 0.0000`** | **`0.3548 ± 0.0035`** | **`0.3248`** | **`0.1851 ± 0.0215`** | **`0.1082`** | **`0.3652 ± 0.0012`** | **`0.3417`** | **`0.3333 ± 0.0181`** |

`[FIG: docs/plots/stage5_round_adaptation.svg — Stage 5 Round-by-Round Adaptation Dynamics (R1–R8) Comparing fedavg_baseline vs. fedavg_tuned]`

`[FIG: docs/plots/stage5_per_bank_heatmap.svg — Stage 5 Per-Bank and Per-Pattern Recall + Overall AP Heatmap on Test_Jun]`

Three empirical conclusions emerge cleanly from Tables 5–6:
1. **`8.15×` Recipient ATO Lift, `3/3` Adaptation, and Elimination of Worst-Bank Collapse vs. Baseline `FedAvg`:** Replacing sample-weighted `FedAvg` (`Axis` weight `9.63%`, `local_epochs=2`) with `source_boost8x_fedprox` (`Axis` weight `66.67%` post-confirmation, `FedProx mu=0.01`, `epochs=3`) raises 3-seed `Test_Jun` recipient emerging ATO recall **`8.15×`** from `0.0227 ± 0.0000` to **`0.1851 ± 0.0215`**, raises pooled `Test_Jun` AP from `0.2540 ± 0.0082` to **`0.2887 ± 0.0073`**, raises ROC-AUC from `0.8131` to **`0.9094 ± 0.0009`**, lifts worst-recipient ATO recall from `0.0000` to **`0.1082 ± 0.0245`**, lifts `Axis` ATO recall from `0.0000` to **`0.3333 ± 0.0181`**, achieves the `+0.05` adaptation target in **`3/3` seeds** (by `R8`, `3` post-release rounds / `4.0` total delay rounds vs. `0/3` for `fedavg_baseline`), and surpasses both `local_only_before` (`0.0465 ± 0.0342`) and even `centralized_source_confirmed_ref` (`0.1596 ± 0.0111`) on recipient ATO recall while retaining known patterns (`-0.0057 ± 0.0012` vs. `R4`).
2. **Honest Drift Generalization (`2.28%` Pooled FPR):** Under `May -> Jun` `+0.04` UPI drift and `1.10x` amount inflation, `Val_May`-frozen `max_fpr <= 0.02` thresholds generalize slightly above the `2.0%` calibration target for `fedavg_tuned` (**`2.28% ± 0.08%`** pooled FPR, `2.17% ± 0.03%` recipient mean FPR) and `centralized_pooled_ref` (`2.19%`), whereas `fedavg_baseline` (`1.85%`) and `centralized_source_confirmed_ref` (`1.97%`) stay just below `2.0%` (`logistic_regression` rises to `3.37%`). Periodic validation recalibration is therefore essential under non-stationary payment drift.
3. **Why Adaptation Waits Until `R8` & Proposal §05 Weighting–Privacy Trade-Off:** Because `4` unexposed recipient silos remain ATO-free across `R1..R8`, `source_boost8x_fedprox` stays near baseline (`0.0119–0.0179` recipient ATO recall) until `R8` (`46` confirmed `Axis` ATO rows), when `66.67%` source weighting drives cross-silo transfer to `0.1851`. However, `fedavg_tuned` still trails `centralized_source_confirmed_ref` on overall AP (`0.2887` vs. `0.3434`) and known macro recall (`0.3652` vs. `0.4084`), while confirmation-triggered `8x` source boosting reveals *which* bank confirmed emerging fraud and *when* (`Proposal §05`), motivating Person 2's encrypted/protected scalar weighting and rare-pattern prototype FL extensions (Tan et al., AAAI 2022).

---

## 7. Ablation Studies, Client Dominance, and Error Anatomy (`Test_Jun`)

### 7.1 Seven-Group Feature Ablations (`Test_Jun`, `seed=42`)

Table 7 evaluates all seven semantic feature groups under two protocols (`evaluation/results/stage5_ablations_error_analysis.json`): (A) **Clean Retraining** on `centralized_source_confirmed_ref` (`R8`, `epochs=12`, threshold re-calibrated on masked `Val_May`) and (B) **Inference-Time Zero-Masking Sensitivity** on the trained `fedavg_tuned` (`R8`, `source_boost8x_fedprox`) global model.

**Table 7: Seven-Group Feature Ablation on Held-Out `Test_Jun` (`seed=42`).**

| Ablated Group | # Cols | Clean Retrain (`R8` Cent.) AP ($\Delta$AP) | Clean Retrain Emg. ATO Rec ($\Delta$ATO) | Clean Retrain Known Macro ($\Delta$Known) | Clean Retrain Test FPR | `fedavg_tuned` Masking AP ($\Delta$AP) | `fedavg_tuned` Masking ATO Rec ($\Delta$ATO) | `fedavg_tuned` Masking Known ($\Delta$Known) | `fedavg_tuned` Masking FPR |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| *Full Model (Baseline)* | 33 | *0.3257 (—)* | *0.2791 (—)* | *0.4508 (—)* | *0.0206* | *0.2803 (—)* | *0.2791 (—)* | *0.3870 (—)* | *0.0225* |
| `beneficiary_novelty` | 1 | **0.2421 (`-0.0836`)** | 0.2791 (`0.0000`) | 0.4179 (`-0.0329`) | 0.0202 | 0.2370 (`-0.0433`) | 0.2907 (`+0.0116`) | 0.3816 (`-0.0054`) | 0.0204 |
| `receiver_fan_in` | 3 | 0.2863 (`-0.0394`) | 0.3140 (`+0.0349`) | **0.3897 (`-0.0611`)** | 0.0214 | 0.2554 (`-0.0249`) | 0.3256 (`+0.0465`) | 0.3816 (`-0.0054`) | **0.0256** |
| `velocity_burst_windows` | 6 | 0.2931 (`-0.0326`) | **0.2093 (`-0.0698`)** | 0.4365 (`-0.0143`) | 0.0203 | **0.2267 (`-0.0536`)** | **0.0000 (`-0.2791`)** | **0.3652 (`-0.0218`)** | 0.0174 |
| `sender_history_deviation` | 5 | 0.2972 (`-0.0285`) | 0.3023 (`+0.0233`) | 0.4637 (`+0.0129`) | **0.0234** | 0.2606 (`-0.0197`) | **0.0465 (`-0.2326`)** | 0.3734 (`-0.0136`) | 0.0239 |
| `cyclical_time` | 4 | 0.3082 (`-0.0175`) | 0.3256 (`+0.0465`) | 0.4337 (`-0.0171`) | 0.0182 | 0.2873 (`+0.0070`) | 0.2791 (`0.0000`) | 0.3844 (`-0.0026`) | 0.0227 |
| `amount_scale` | 2 | 0.3266 (`+0.0009`) | 0.2791 (`0.0000`) | 0.4286 (`-0.0222`) | 0.0182 | 0.2826 (`+0.0023`) | 0.2674 (`-0.0116`) | 0.3842 (`-0.0028`) | 0.0209 |
| `rail_and_category` | 12 | 0.3459 (`+0.0202`) | 0.3721 (`+0.0930`) | 0.5312 (`+0.0803`) | 0.0196 | 0.2709 (`-0.0094`) | 0.1279 (`-0.1512`) | 0.3921 (`+0.0051`) | 0.0235 |

Under clean retraining, **`beneficiary_novelty`** (`is_new_beneficiary`) produces the largest overall AP drop (**`-0.0836`**), followed by `receiver_fan_in` (`-0.0394`, `-0.0611` known macro), `velocity_burst_windows` (`-0.0326`, and the sharpest ATO recall loss **`-0.0698`**), and `sender_history_deviation` (`-0.0285`, pushing `Test_Jun` FPR to `0.0234`). Under inference zero-masking on the trained `fedavg_tuned` model, **`velocity_burst_windows`** (`-0.0536` AP, **`-0.2791`** ATO recall collapse to `0.0000`), **`sender_history_deviation`** (`-0.2326` ATO recall), and **`rail_and_category`** (`-0.1512` ATO recall) demonstrate which learned cues `source_boost8x_fedprox` actively uses at inference time, while `beneficiary_novelty` loses `-0.0433` AP. Notably, removing `rail_and_category` under clean centralized retraining improves pooled AP (`+0.0202`) and known macro (`+0.0803`), suggesting mild overfitting of centralized `R8` weights to `T1` rail/category drift. Complementing these feature ablations, Table 4 isolates FL hyperparameter sensitivity on `Val_May` across `fedprox_mu` (`0.0` vs. `0.01`/`0.05`), `weighting_mode` (`sample` vs. `equal` vs. `source_boost` `2x/4x/8x`), `local_epochs` (`2`–`4`), `lr` (`0.001`–`0.002`), and `max_pos_weight` (`50.0` vs. `75.0`).

### 7.2 Client Dominance Audit (`Kotak` Sensitivity) and Per-Bank Error Anatomy

Although `Kotak` contributes only **`6.12%`** of `Test_Jun` transactions (`1,232 / 20,117`), its elevated fraud prevalence (`5.44%`, `67 / 289` = **`23.18%`** of `Test_Jun` fraud, and `28 / 86` = **`32.56%`** of ATO cases; `28 / 60` = **`46.67%`** of recipient ATO cases) yields `AP = 0.4755` and `Precision = 0.4444` under `fedavg_tuned` (`seed=42`). Leave-`Kotak`-out auditing (`dominant_bank_check`) measures its macro effect:
- **All 5 Banks vs. Excluding `Kotak` (`4` large banks):** Macro AP shifts from `0.3228` to `0.2846` (`-0.0382`), emerging ATO recall from `0.1940` to `0.1889`, known macro recall from `0.3870` to `0.3891`, and macro FPR from `0.0218` to `0.0197`.
- **All 4 Recipients vs. Excluding `Kotak` (`3` large recipients):** Macro AP shifts from `0.3373` to `0.2912` (`-0.0461`), emerging ATO recall from `0.1656` to `0.1494` (`-0.0162`), and macro FPR from `0.0218` to `0.0191`.

Reporting macro means alongside **worst-bank** scores (`ICICI` `0.0909` ATO recall / `SBI` `0.1524` AP on `seed=42`) prevents small-bank prevalence skew from masking large-bank vulnerabilities.

Table 8 details per-bank confusion matrices, false negatives across all six patterns (known + unseen ATO), and hard-negative false-positive composition for `fedavg_tuned` (`seed=42`, `evaluation/results/stage5_ablations_error_analysis.json`).

**Table 8: Error Anatomy of `fedavg_tuned` (`R8`, `seed=42`) on Held-Out `Test_Jun` (`20,117` Rows, `289` Positives).**

| Bank (Per-Bank `Val_May` Thr) | Test Rows (Pos.) | `TP` / `FP` / `FN` / `TN` | `Test FPR` | Precision / Recall | Test AP | ATO Rec | Known Macro |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`Axis`** *(Source, `0.6805`)* | 1,894 (52) | 18 / 40 / 34 / 1,802 | `0.0217` | 0.3103 / 0.3462 | 0.2649 | 0.3077 | 0.4708 |
| **`HDFC`** (`0.6873`) | 6,643 (58) | 28 / 92 / 30 / 6,493 | `0.0140` | 0.2333 / 0.4828 | 0.3459 | 0.1429 | 0.3090 |
| **`ICICI`** (`0.6116`) | 4,028 (55) | 24 / 76 / 31 / 3,897 | `0.0191` | 0.2400 / 0.4364 | 0.3753 | **0.0909** | 0.3875 |
| **`Kotak`** (`0.6861`) | 1,232 (67) | 28 / 35 / 39 / 1,130 | `0.0300` | **0.4444** / 0.4179 | **0.4755** | 0.2143 | 0.3786 |
| **`SBI`** (`0.6687`) | 6,320 (57) | 18 / 151 / 39 / 6,112 | `0.0241` | 0.1065 / 0.3158 | 0.1524 | 0.2143 | 0.3892 |
| **Sum Across Silos** | **20,117 (289)** | **116 / 394 / 173 / 19,434** | (`0.0199` micro) | — / `0.4014` | — | — | — |

*(Note: Under the single pooled `Val_May` threshold `0.6341`, `fedavg_tuned` yields `TP=123`, `FP=446`, `FN=166`, `TN=19,382`, `FPR=0.0225`.)*

- **False Negatives by Behavioural Pattern (`total FN = 173` across bank thresholds):**
  - `rapid_burst` (`71` total): `57` detected, `14` missed (**`19.72%`** miss rate) — strongest tabular detection via `1h/24h` velocity windows.
  - `fan_out` (`15` total): `11` detected, `4` missed (**`26.67%`** miss rate) — captured via `sender_distinct_receivers_1h`.
  - `abnormal_spending` (`78` total): `29` detected, `49` missed (**`62.82%`** miss rate) — includes subtle `+0.20` mild-shift cases overlapping the `2%` legitimate large-purchase hard negatives.
  - `possible_account_takeover` (`86` total, unseen at recipients): `19` detected, `67` missed (**`77.91%`** miss rate) — primary remaining cross-bank gap despite `8.15×` lift over baseline `FedAvg`.
  - `fan_in` (`36` total): `0` detected, `36` missed (**`100.00%`** miss rate) — cross-bank inflows invisible to strictly bank-local `bank_id == B` histories (`DEC-006`).
  - `possible_mule_network` (`3` total): `0` detected, `3` missed (**`100.00%`** miss rate) — 3-hop cross-bank pass-through chains invisible to single-row sender features.
- **False Positives by Hard-Negative Profile (`total FP = 394` across bank thresholds):** **`168` (`42.64%`)** fall in `new_beneficiary_only` (`is_new_beneficiary == 1.0`, `zscore < 2.0`), **`14` (`3.55%`)** fall in `both_zscore_ge2_and_new_benef`, **`25` (`6.35%`)** fall in `high_zscore_only`, and **`187` (`47.46%`)** fall in `other_genuine`. Thus **`52.54%` (`207/394`)** of false alerts hit at least one engineered `new_beneficiary`/`high_zscore` hard-negative flag (`46.19%` involve unseen beneficiaries), while the remaining `47.46%` arise from legitimate bursts, high baseline amounts, and `May -> Jun` covariate drift. (Under the pooled threshold `0.6341`, the `446` FPs split into `211` `new_beneficiary_only`, `13` `both_zscore_ge2_and_new_benef`, `25` `high_zscore_only`, and `197` `other_genuine`.)
- **Known-vs.-Emerging Trade-Off (`R4` $\rightarrow$ `R8`):** Across 3 seeds, `fedavg_tuned` records a mean recipient known-macro delta of **`-0.0057 ± 0.0012`** (`min -0.0075`, `max -0.0049`), strictly inside the `-0.05` guardrail. On `seed=42`, **zero banks trigger forgetting** (`Axis 0.0000`, `HDFC +0.0139`, `ICICI 0.0000`, `SBI 0.0000`, and `Kotak -0.0333` from `1` of `6` `abnormal_spending` rows: `3/6 -> 2/6`), whereas `fedavg_baseline` exhibits localized forgetting at `HDFC` (`0.2951 -> 0.2118`, delta `-0.0833`). *(Methodological scope note: payment-rail and merchant-category impacts are quantified via the 12-feature `rail_and_category` ablation in Table 7; `stage5_ablations_error_analysis.json` does not emit separate per-channel or per-merchant-category FP/FN confusion counts.)*

`[FIG: docs/plots/stage5_ablation_and_errors.svg — Stage 5 Feature-Group Ablation Deltas and Test_Jun FN/FP Error Diagnostics (fedavg_tuned)]`

---

## 8. Threats to Validity, Honest Limitations, and Citation Verification Checklist

### 8.1 Threats to Validity and Honest Scope Boundaries

1. **Synthetic Data Calibration and Missing External Benchmark Validation (External Validity):** `dataset_v1` reflects synthetic simulation assumptions (`1.24–1.44%` split fraud prevalence, log-normal INR scales, `+0.04` UPI drift/period), not empirical RBI/NPCI banking logs. While `Proposal §04` recommends validating applicable pipeline components on a public fraud benchmark where feasible, no external real-world cross-benchmark experiment is included in Stages 1–6.
2. **Silo Feature Blindness for Cross-Bank Graph Topologies (Construct Validity):** Enforcing strict bank-local isolation (`bank_id == B`) causes cross-bank `fan_in` (`100.00%` FN under `fedavg_tuned`) and multi-hop `possible_mule_network` (`100.00%` FN) to evade single-row tabular MLPs. Even centralized `XGBoost` misses `100%` of `possible_mule_network` rows (`0/3`) without explicit graph-path features, confirming the necessity of Person 3's local graph/rule engine (`Proposal §02`).
3. **Single-Source Outbreak Skew and Small-Bank Amplification (Internal & Conclusion Validity):** `emerging_ato_v1` evaluates a single source bank (`Axis`) and target pattern (`possible_account_takeover`). Meanwhile, `Kotak` (`6.12%` of `Test_Jun` rows, `23.18%` of `Test_Jun` fraud, `46.67%` of recipient ATO cases) shifts 4-recipient macro AP by `+0.0461` (`0.3373` vs. `0.2912`); multi-source or rotating-outbreak protocols remain future work.
4. **Simulated Plaintext FL vs. Person 2 HE Experiments (`CKKS` Failure & `bfv-signed-limb-v1` Exactness):** Person 1's Stage 5–6 runs (`dataset_v2`) execute exact PyTorch synchronous multi-client aggregation (`source_boost8x_fedprox`, retaining the `PENDING_PERSON2_CKKS` bundle field). Person 2 subsequently evaluated live TenSEAL CKKS aggregation across fresh key draws, establishing why approximate CKKS rescaling noise breaks parameter-level ReLU gate continuity (Section 9.1), and proved exact bitwise recovery across `DEV101`/`DEV102`/`EVAL999` under `bfv-signed-limb-v1` (Section 9.2). As documented in `Proposal §05` and Person 2's threat model, `source_boost8x_fedprox` and the tested BFV protocol still expose source identity, sample counts, and confirmation boost timing under honest-but-curious in-process roles.
5. **Non-Stationary `May -> Jun` Threshold Drift (`2.28%` Pooled FPR):** Freezing `Val_May` (`<= 2.0%` FPR) thresholds keeps `Test_Jun` micro bank-threshold FPR at `1.99%` (`1.40%` `HDFC`, `1.91%` `ICICI`), yet multi-month covariate drift (`+0.04` UPI shift/period, `1.10` amount scale) pushes `fedavg_tuned` pooled FPR to **`2.28% ± 0.08%`** (`Kotak 3.00%`, `SBI 2.41%`, `Axis 2.17%` on `seed=42`), demonstrating the necessity of periodic validation recalibration in longitudinal deployments.
6. **Fairness Toward Prior Encrypted/GNN Systems:** In keeping with `FedShield_Revised_Project_Proposal.docx` (§05), we do **not** claim unproven empirical superiority over existing encrypted or graph-based inter-bank AML/fraud architectures (such as BIS Innovation Hub **Project Aurora** (BIS, 2023) and **Project Hertha** (BIS, 2025)) because FedShield's scope covers tabular federated classification + bank-local relay heuristics under synthetic data rather than cross-benchmark GNN AML evaluation.

---

## 9. Integrated Person 2 Research Findings (`CKKS` Failure, `bfv-signed-limb-v1`, Multi-Population Benchmarks & `v2` Gate 9 Stops)

> **Scope Isolation Rule:** All metrics in this section come directly from Person 2's frozen evidence archive (`from person 2/fedshield_person2_research_evidence_v1/`) and separate populations (`DEV101`, `DEV102`, `EVAL999`). They use `May 1–15` / `May 16–31` splits and must not be pooled with Section 6's `dataset_v2 Test_Jun` metrics.

### 9.1 Boosted CKKS Failure Diagnosis & ReLU Gate Divergence (`person2_ckks_reconstruction.md`)
Person 2 tested Tensor-packed TenSEAL CKKS (`4,096 + 194` slots at `poly_modulus_degree = 8192`, `60/40/60`-bit coefficient chain, scale `2^40`, encryption mean `34.4 ms`, aggregation `4.93 ms`, decryption `2.12 ms`, `~2.354 MB` ciphertext uplink/round at base gain) on the boosted source-confirmation pipeline:
- **Rounded Boundary Instability:** With `24` matched-input probes (`8 rounds x 3 keys`), base-gain CKKS matched plaintext bit-for-bit on only **`63.27%`** of coordinates (`worst = 61.79%`, max abs `2.98e-8`). Increasing CKKS gain to `2^24` lifted exact cast parity to `97.62%`, yet **`2,451`** coordinates still shifted `1 ULP` across floating-point rounding boundaries (`1,680` lying directly on binary64 boundaries).
- **Closed-Loop `ReLU` Discontinuity Amplification:** Across 4 archived independent fresh-key draws, **Draw 4** diverged from `R2` (`max error = 4.08665e-3` by `R8`). Causal replay isolated an initial `SBI` second-layer `ReLU` activation switch at `R2`, propagating downstream gate disagreements from **`13 -> 15 -> 63 -> 303 -> 615 -> 3,416 -> 13,376`** across `R2..R8` even under exact plaintext follow-on rounds — confirming **Decision C** that approximate CKKS cannot reliably pass a parameter-level equivalence gate for this `FedShieldMLP` trajectory.

### 9.2 Exact `bfv-signed-limb-v1` Aggregation & Protocol Limitations (`formal_bfv_summary.csv`, `bfv_exact_evidence_v1.json`)
To eliminate approximate rescaling drift, Person 2 formalized `canonical-rational-f32-v1` paired with multi-limb exact integer **BFV (`bfv-signed-limb-v1`)** over all five banks (`from person 2/fedshield_person2_research_evidence_v1/source/summaries/bfv_exact_evidence_v1.json`, `tables/formal_bfv_summary.csv`, `compatible_with_june_cli: false`):

| Formal BFV Campaign | Keys | Rounds | Bitwise Words Recovered | Mean Local Round (s) | Mean Serialized Bank Upload (MB) | Mean Modeled Routing (MB) |
|---|---:|---:|---:|---:|---:|---:|
| `4C` (`DEV101`) | 16 | 128 | 548,992 | 0.834 | 19.461 | 46.793 |
| `4D` (`DEV102`) | 16 | 128 | 548,992 | 0.951 | 19.461 | 46.793 |
| `5C` (`EVAL999`) | 3 | 24 | 102,936 | 1.377 | 19.461 | 46.792 |
| **Total Formal Proof** | **35** | **280** | **1,200,920** | — | — | — |

- **Honest Threat-Model & Deployment Limitations:** Signed-limb BFV achieved **100% bitwise exact parity (`1,200,920` words across `35` trajectories)**, but strictly under **full five-bank participation, honest declared weights/counts, and trusted noncolluding in-process roles**. The protocol does **NOT** hide source bank identity, local sample counts, or boost confirmation triggers (`[1, 8, 1, 1, 8]` / `[1, 8, 1, 1, 1]`), and does **NOT** validate organizational key custody, authenticated network transport, durable anti-replay storage, client dropout tolerance, measured WAN network latency, or defense against gradient/aggregate model leakage (`LIMITATIONS.md`). Runtime CPU inference runs zero FL or HE.

### 9.3 Multi-Population Generalization & Stage 5D Demo Boundaries (`DEV101`, `DEV102`, `EVAL999`)
Across 9 scenario groups (`DEV101`, `DEV102`, `EVAL999`, `late_may` scoring, `tables/PUBLICATION_TABLES.md`):
- **Development vs. Held-Out Generalization:** `8x` boosted `FedProx` lifted mean recipient emerging recall over sample `FedAvg` in all 9 tested groups (`DEV101 Axis ATO`: `1.85% -> 12.19%`, `AP = 0.4352`; `DEV102 Axis ATO`: `3.17% -> 26.20%`, `AP = 0.3645`; `DEV101/102 SBI/HDFC ATO`: `27.45% / 25.28%`; `HDFC rapid burst`: `77.40% / 73.91%`), passing macro FPR and `R4->R8` retention guardrails across all 9 boosted `EVAL999` arms (`8/9` positive directional gain).
- **Preserved Negative Outcomes (`EVAL999`):** On held-out `EVAL999`, single-source **`Axis` ATO** yielded weak recipient macro recall (**`6.46%` mean**, with **`0` detections on `seed 42`** across all arms), **`possible_mule_network` recipient recall was `0` across tested scopes**, and several individual-bank FPRs exceeded `2%` despite passing macro guardrails. Moreover, the released CPU bundle ([`fedshield_v1_dev101_axis_r8_demo_v1`](file:///c:/college/3rd%20YEAR_SEM-5/EDI/Project/fraud-intel-framework/from%20person%202/fedshield_v1_dev101_axis_r8_demo_v1/fedshield_v1_dev101_axis_r8_demo_v1/provenance.json)) is a pre-access `DEV101 seed=42` fit (`"independently_validated_fixed_checkpoint": false`), not an independently validated fixed checkpoint on `EVAL999`.

### 9.4 Feature Candidate Stops (`v2_47` and `v2_47_rev2` Gate 9 Findings)
Person 2 audited two 47-feature candidate extensions (`5,185` parameters, requiring `11` 8,192-slot ciphertexts across `82,976` slots under BFV) and rejected both (**Recommendation C**) before predictive training:
- **`v2_47` (`person2_stage5b_results.md`):** Failed **Gate 9 (causality & observability)** due to unposted initiation timestamps counting an unsettled pending credit (`50` inflow) and whole-second batch `lexsort` reordering (`09:00:00.900` vs. `09:00:00.200`: `50` batch vs. `0` online).
- **`v2_47_rev2` (`person2_stage5b2_results.md`):** Fixed both initial counterexamples across `337,571` train/May rows, yet still failed Gate 9 because the supplied depositor ledger applied post-decision `REVERSED` mutations retroactively (`50 -> 0`), allowed fallback masking missing ledgers as confirmed zero, and exhibited a `8.64267e-5` one-step AdamW BCE discrepancy (`0.6744943857` vs. `0.6745808125`) between pinned PyTorch `2.5.1+cpu` and archived `2.15.0+cpu`. Frozen `v1` (`33` features, whole-second causality) therefore remains canonical.

### 9.5 Live CPU System Evaluation (`evaluation/live_eval.py`, `docs/PERSON3_SYSTEM_REPORT.md`)
Person 3 implemented a strict bank-isolated CPU FastAPI + SQLite (`WAL`) serving, mock-bank settlement, HMAC-signed cross-bank alert relay, and Streamlit dashboard application supporting selectable, isolated execution across both `federated_demo_dev101` (`fedshield_v1_dev101_axis_r8_demo_v1` on `DEV101 late_may`, default) and `person1_research_v1` (`fraud_model_v1` on `dataset_v2 Test_Jun`), with zero runtime `flwr` or `tenseal` imports:

- **End-to-End Parity & Accounting Coverage:** Streaming all `21,453` rows of `DEV101 late_may` (plus `147,512` Contract G direct-loaded warm-up rows, excluding `39,962` June rows) and all `20,117` rows of `dataset_v2 Test_Jun` (plus `84,807` warm-up rows) achieved **`100.00%` (`1.0000`)** unique scoring and operational coverage, **`0.00e+00`** max probability difference against offline bank-local Parquet features (`200`-row balanced sample per profile and all `20,117` `Test_Jun` rows), and exact Stage 5 `Test_Jun` confusion reproduction (`116 TP`, `394 FP`, `AP = 0.2803`).
- **`M1`–`M4` Policy/Graph Ablation & CPU Latency Benchmarks:** On `DEV101 late_may`, bank-local graph relay (`M3_POLICY_BANK_LOCAL_GRAPH`, `PrivacyScope = BANK_LOCAL`, `156` alerts) lifted ranking AUPRC over model-only (`0.4018 -> 0.4219`, `54.10%` recall, INR `12.73M` protected at `11.14 ms` median / `22.61 ms` p95 latency, `693.64 MB` peak RSS), while exposing `0.40/0.70/0.90` uncalibrated policy friction (`3,159` `STEP_UP` challenges). On `dataset_v2 Test_Jun` (`10.75 ms` median / `12.65 ms` p95 latency, `569.57 MB` peak RSS), `M3` (`136` alerts) left silent cross-bank `fan_in` (`0/36`) and isolated 3-hop `possible_mule_network` (`0/3`) undetected with slight heuristic AP compression (`0.2803 -> 0.2655`), whereas isolated opt-in centralized simulation (`M4_POLICY_CENTRALIZED_GRAPH_SIM`, explicitly badged `NON_PRIVATE_CENTRALIZED_SIMULATION`) recovered `2/3` (`66.67%`) `Test_Jun` mule rows (`AP = 0.2879`) and `5/9` (`55.56%`) `DEV101` mule rows (`fan_in = 76.92%`)—quantifying empirically why decentralized inter-bank relay tokens plus future causal bank-local depositor feeds (`DEC-015`) remain essential without centralizing raw transactions.
- **Constructed Graph & Review Workflows:** Emerging-ATO timeline replay (`40/40` `DEV101`, `41/41` `Test_Jun` events), multi-bank `CROSS_BANK_FAN_OUT` alert generation/resolution, and 3-hop `MULE_CHAIN_HOP` (`>= 80%` quantized floor retention) passed all unit and end-to-end API authorization, SQL privacy-spy, tamper-rollback, and headless Streamlit checks.

---

## 10. Verified Bibliographic References

| Key | Verified Author(s), Work Title & Venue / Year | Usage in Paper |
|---|---|---|
| **McMahan et al. (2017)** | H. B. McMahan, E. Moore, D. Ramage, S. Hampson, and B. Agüera y Arcas, *"Communication-Efficient Learning of Deep Networks from Decentralized Data,"* Proceedings of the 20th International Conference on Artificial Intelligence and Statistics (**AISTATS**), pp. 1273–1282, 2017. | Baseline horizontal federated averaging (`FedAvg`). |
| **Li et al. (2020)** | T. Li, A. K. Sahu, M. Zaheer, M. Sanjabi, A. Talwalkar, and V. Smith, *"Federated Optimization in Heterogeneous Networks,"* Proceedings of Machine Learning and Systems (**MLSys**), pp. 429–450, 2020. | Proximal client drift regularization (`FedProx`). |
| **Tan et al. (2022)** | Y. Tan, G. Long, L. Liu, T. Zhou, Q. Lu, J. Jiang, and C. Zhang, *"FedProto: Federated Prototype Learning across Heterogeneous Clients,"* Proceedings of the 36th AAAI Conference on Artificial Intelligence (**AAAI-22**), pp. 8432–8440, 2022. | Heterogeneous federated representation / future work comparison. |
| **Cheon et al. (2017)** | J. H. Cheon, A. Kim, M. Kim, and Y. Song, *"Homomorphic Encryption for Arithmetic of Approximate Numbers,"* Advances in Cryptology — **ASIACRYPT 2017** (IACR ePrint 2016/421), 2017. | Approximate CKKS homomorphic encryption scheme & rescaling analysis. |
| **Benaissa et al. (2021)** | A. Benaissa, B. Retiat, B. C. Cebere, and A. E. Belfedhal, *"TenSEAL: A Library for Encrypted Tensor Operations Using Homomorphic Encryption,"* ICLR 2021 Workshop on Distributed and Private Machine Learning (**arXiv:2104.03152**), 2021. | TenSEAL CKKS & BFV implementation framework. |
| **Chen & Guestrin (2016)** | T. Chen and C. Guestrin, *"XGBoost: A Scalable Tree Boosting System,"* Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining (**KDD '16**), pp. 785–794, 2016. | Non-private tabular gradient-boosted baseline. |
| **Breiman (2001)** | L. Breiman, *"Random Forests,"* **Machine Learning**, Vol. 45, No. 1, pp. 5–32, 2001. | Non-private tabular ensemble baseline. |
| **Swain & Ballard (1991)** | M. J. Swain and D. H. Ballard, *"Color Indexing,"* **International Journal of Computer Vision**, Vol. 7, No. 1, pp. 11–32, 1991. | Histogram intersection overlap metric (Contract J). |
| **BIS Aurora (2023)** | Bank for International Settlements (**BIS Innovation Hub**), *"Project Aurora: the power of data, technology and collaboration to combat money laundering across institutions and borders,"* May 2023. | Cross-institution AML PETs / GNN scope comparison (`Proposal §05`). |
| **BIS Hertha (2025)** | Bank for International Settlements (**BIS Innovation Hub** & Bank of England), *"Project Hertha: identifying financial crime patterns in real-time retail payment systems,"* June 2025. | Real-time payment network analytics & data minimization comparison (`Proposal §05`). |
