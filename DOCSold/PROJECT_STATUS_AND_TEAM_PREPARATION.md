# Project Status & Team Preparation

> **Current estimated project completion: ~60%**
>
> *(Approximate project-management estimate across ML research, real-time backend, and system integration tracks)*
>
> **Completed:** Synthetic Indian payments dataset integration; causal 13-feature engineering contract; centralized baselines & threshold diagnostic on Indian payments; full 6-arm 10-seed class imbalance evaluation; FL benchmark research (FedAvg, FedProx, FedPer, Ditto); model serving interface contract (`ModelService`); presentation visual assets & 9-slide review mapping.
>
> **In progress:** Mid-semester review presentation preparation; team-wide viva alignment; initial privacy/homomorphic encryption planning.
>
> **Major remaining:** CKKS / TenSEAL homomorphic encrypted aggregation; federated learning execution on the 5-bank Indian payments dataset; real-time FastAPI transaction pipeline & live history store (Person 2); graph intelligence & mule ring detection (Person 2/3); cross-bank alert dispatching; end-to-end integrated demo.

---

## 1. Executive Summary

### 1.1 Project Goal
The objective of this project is to develop a **Privacy-Preserving Collaborative Fraud Intelligence Framework for Indian Digital Payment Systems**. 

The framework addresses a critical vulnerability in modern banking ecosystems: **cross-bank fraud dispersal and mule account chains** (UPI, IMPS, RTGS, Cards). While fraudsters rapidly route illicit funds across multiple banking institutions, individual banks operate as isolated data silos due to strict regulatory (RBI, DPDP Act 2023), commercial, and privacy boundaries. Our framework enables collaborative fraud intelligence through **Federated Learning (FL)** and **Homomorphic Encryption (CKKS)**, allowing institutions to collaboratively train robust fraud detection models and detect multi-institution mule patterns without centralizing raw customer transaction records.

### 1.2 Two Intentionally Separate Tracks
To maintain engineering rigor and prevent conflating offline research with real-time operational constraints, the project is structured into two decoupled tracks:

```
+---------------------------------------------------------------------------------------------------+
| TRACK A: ML / RESEARCH TRACK (Person 1)                                                           |
| Dataset Integration -> Feature Pipeline -> Centralized Baseline -> Diagnostic -> Imbalance Ablation|
|   -> Federated Learning (FedAvg/FedProx) -> Personalization (FedPer/Ditto) -> Privacy (CKKS)      |
+---------------------------------------------------------------------------------------------------+
                                                  |
                                                  v [ModelService Contract: models_export/]
+---------------------------------------------------------------------------------------------------+
| TRACK B: REAL-TIME / SYSTEM TRACK (Person 2 & Person 3)                                           |
| Incoming Txn -> Real-time Features -> Model Scoring -> Graph Intelligence -> Multi-Signal Decision |
|   -> Automated Bank Action (Hold/Step-up) -> Secure Cross-Bank Alert Router                      |
+---------------------------------------------------------------------------------------------------+
```

### 1.3 What Is Already Solid
1. **Dataset Integrity**: Approved synthetic Indian payments dataset (102,408 txns, 1.50% fraud prevalence across 5 banks and 6 payment methods) fully integrated via `IndianPaymentsAdapter`.
2. **Causal Preprocessing Contract**: Strict chronological 80/20 train/test split. Preprocessor and standardizer fitted exclusively on training data (0 leakage).
3. **Rigorous Centralized Baselines**: Full evaluation of Logistic Regression vs. Random Forest on Indian payments. Logistic Regression officially selected as winner via Average Precision (AUPRC = 0.201626 vs RF 0.164093).
4. **Threshold-Independent Diagnostic**: Mapped precision-recall and ROC operating points across the full threshold spectrum ([0.05, 0.90]) on the frozen test partition.
5. **Definitive Class Imbalance Study**: Completed 10-seed paired evaluation across all 6 arms (`none`, `class_weight`, `random_under`, `random_over`, `smote`, `smote_tomek`). Demonstrated that complex resampling (SMOTE / SMOTE-Tomek) offers zero AUPRC improvement over cost-sensitive weighting while inflating runtime by up to 160x.
6. **Empirical Heterogeneity Research**: Rigorous benchmark investigation of FedAvg, FedProx, FedPer, and Ditto. Discovered that non-IID performance degradation is driven by **concept shift** ($P(y|x)$ divergence), not client drift.
7. **Serving Contract & Assets**: `ModelService` interface cleanly specified; 4 publication-quality dark-navy technical diagrams generated for the review presentation.

### 1.4 Biggest Remaining Work
1. **Homomorphic Encryption (CKKS / TenSEAL)**: Implementing encrypted parameter tensor aggregation in `src/fraud_ml/privacy/` and benchmarking ciphertext computation/communication overhead.
2. **Federated Learning on Indian Payments**: Executing FedAvg / FedProx / personalization across the 5 simulated Indian bank silos (`Axis`, `HDFC`, `ICICI`, `Kotak`, `SBI`).
3. **Real-time Engine & Live Store (Person 2)**: FastAPI service and in-memory Redis/PostgreSQL velocity computation for sub-10ms scoring.
4. **Graph Intelligence & Alert Router (Person 2/3)**: NetworkX/Neo4j bipartite mule account cycle detection and cross-bank notification schema.
5. **End-to-End System Demo**: Live demonstration connecting a simulated fraud transaction to model scoring, graph flag, and cross-bank alert dispatch.

---

## 2. Overall Progress

| Area | Track | Status | Approx. Completion | Evidence / Source Files | Remaining Tasks |
|---|---|:---:|---:|---|---|
| **Synthetic Dataset Integration** | A / B | **COMPLETED** | 100% | `person3/synthetic_transactions.csv`, `src/fraud_ml/adapters/indian_payments_adapter.py` | Schema and data frozen. |
| **Feature Engineering Contract** | A / B | **COMPLETED** | 100% | `src/fraud_ml/features/feature_engineering.py` (13 features) | Contract frozen. |
| **Causal Preprocessing Pipeline** | A | **COMPLETED** | 100% | `src/fraud_ml/data/preprocessing.py`, `tests/test_preprocessing.py` | Pipeline frozen. |
| **Centralized Baseline (Person 3)** | A | **COMPLETED** | 100% | `results/person3_centralized_baseline.json`, `models_export/person3_candidate/` | Baseline frozen (LR winner). |
| **Threshold Diagnostic (Person 3)** | A | **COMPLETED** | 100% | `results/person3_baseline_threshold_diagnostic.json`, `.md` | Operating points documented. |
| **Class Imbalance 10-Seed Study** | A | **COMPLETED** | 100% | `results/person3_class_imbalance.json`, `src/fraud_ml/experiments/run_person3_imbalance.py` | 6 arms completed and analyzed. |
| **FL Algorithms (Benchmark)** | A | **COMPLETED** | 100% | `results/phase4_fedavg.json`, `phase6_fedprox.json`, `phase7_fedper.json`, `phase8_ditto.json` | Tested on IEEE-CIS benchmark. |
| **FL on Indian Payments Dataset** | A | **NOT STARTED** | 0% | Planned in `src/fraud_ml/experiments/` | Execute 5-bank silo partition runs. |
| **Privacy / CKKS Encryption** | A | **NOT STARTED** | 0% | `src/fraud_ml/privacy/__init__.py` (currently empty) | Implement TenSEAL CKKS aggregation & measure overhead. |
| **Consolidated Final FL/ML Comparison** | A | **PARTIAL** | 40% | `docs/MASTER_RESEARCH_REPORT.md` (benchmark complete) | Combine Indian payments FL + CKKS into final master table. |
| **Model Serving Contract** | B | **COMPLETED** | 100% | `src/fraud_ml/models/model_interface.py` (`ModelService`) | Interface frozen. |
| **Real-Time Backend & API** | B | **IN PROGRESS** | 20% | Planned FastAPI service in Person 2 workspace | Build real-time scoring endpoint & Redis store. |
| **Graph Intelligence Engine** | B | **NOT STARTED** | 10% | Architectural specification in `docs/ARCHITECTURE.md` | Implement mule account fan-in/fan-out graph analyzer. |
| **Cross-Bank Alert System** | B | **NOT STARTED** | 10% | Architecture and presentation diagrams | Implement cross-institution notification bus. |
| **End-to-End System Demo** | B | **NOT STARTED** | 15% | Presentation flow designed | Connect frontend/CLI to live API, graph, and alerts. |
| **Mid-Semester Presentation Assets** | A / B | **COMPLETED** | 100% | `docs/presentation_assets/` (4 SVG/PNG diagrams, index.html, README) | Assets ready for slide deck insertion. |
| **Final Project Report & Viva Prep** | All | **IN PROGRESS** | 50% | `docs/MASTER_RESEARCH_REPORT.md`, `docs/MASTER_PROJECT_STATUS.md` | Final slide deck & viva rehearsals. |

---

## 3. ML / Research Track (Track A)

The ML research track follows a strict, scientifically validated progression:

```
[Centralized Baseline] 
         │
         ▼
[Threshold Diagnostic] 
         │
         ▼
[Class Imbalance Ablation (10 Seeds)] 
         │
         ▼
[Federated Learning (FedAvg / FedProx)] 
         │
         ▼
[Personalization (FedPer / Ditto)] 
         │
         ▼
[Privacy Layer (CKKS / TenSEAL)] 
         │
         ▼
[Final Multi-Dimensional Benchmark]
```

### Stage 1: Centralized Baseline (Person 3 Dataset)
- **Status**: **COMPLETED & FROZEN**
- **What Was Done**: Trained Logistic Regression (`max_iter=1000`, `class_weight='balanced'`) and Random Forest (`n_estimators=300`, `max_depth=12`, `class_weight='balanced'`) on 81,926 training rows; evaluated on 20,482 held-out chronological test rows.
- **Key Results**:
  - **Logistic Regression**: AUPRC = `0.201626` | ROC-AUC = `0.747275` | Precision = `0.036726` | Recall = `0.610390` | F1 = `0.069283` | TP = 188, FP = 4,931
  - **Random Forest**: AUPRC = `0.164093` | ROC-AUC = `0.756196` | Precision = `0.110012` | Recall = `0.288961` | F1 = `0.159355` | TP = 89, FP = 720
  - **Verdict**: Under the pre-registered primary evaluation metric (AUPRC), **Logistic Regression outperforms Random Forest by +22.8%** and catches more than double the true fraud cases (188 vs 89). Logistic Regression was officially selected as the centralized baseline winner.
- **Files**: `results/person3_centralized_baseline.json`, `models_export/person3_candidate/`
- **What Remains**: Officially promote candidate artifacts to `models_export/` once authorized.

### Stage 2: Threshold Diagnostic (Person 3 Dataset)
- **Status**: **COMPLETED & FROZEN**
- **What Was Done**: Generated full PR and ROC curves across 18 distinct probability thresholds (`[0.05, 0.90]`) on the frozen test set without retraining.
- **Key Results**:
  - Target Recall 90%: Threshold = `0.2849`, Precision = `0.0194`
  - Target Recall 80%: Threshold = `0.3482`, Precision = `0.0229`
  - Target Recall 70%: Threshold = `0.4132`, Precision = `0.0281`
  - Target Recall 60%: Threshold = `0.5086`, Precision = `0.0375` (near default 0.50 threshold)
  - Target Recall 50%: Threshold = `0.6384`, Precision = `0.0542`
- **Key Finding**: Because `class_weight='balanced'` was used during training, the default threshold (0.50) achieves a balanced operational point (61.04% recall, 3.67% precision). For high-recall fraud screening, lowering threshold to 0.35 yields ~80% recall.
- **Files**: `results/person3_baseline_threshold_diagnostic.json`, `results/person3_baseline_threshold_diagnostic.md`
- **What Remains**: Done.

### Stage 3: Class Imbalance Ablation (Person 3 Dataset)
- **Status**: **COMPLETED & FROZEN**
- **What Was Done**: Evaluated 6 treatment arms across 10 evaluation seeds (`[42, 137, 271, 314, 419, 523, 628, 731, 842, 997]`) using paired statistical tests. Resampling ratios tuned via 3-seed validation within train partition.
- **Key Results (10-Seed Averages)**:
  - `none`: AUPRC = `0.203226 +/- 0.000000` | Precision = 91.18% | Recall = 10.06% | F1 = 0.1813
  - `class_weight`: AUPRC = `0.201626 +/- 0.000000` | Precision = 3.67% | Recall = 61.04% | F1 = 0.0693
  - `random_under` (ratio 0.1): AUPRC = `0.202945 +/- 0.000739` | Precision = 46.97% | Recall = 17.69% | F1 = 0.2568
  - `random_over` (ratio 1.0): AUPRC = `0.201379 +/- 0.000268` | Precision = 3.69% | Recall = 61.33% | F1 = 0.0695
  - `smote` (ratio 1.0): AUPRC = `0.198758 +/- 0.000321` | Precision = 3.71% | Recall = 61.46% | F1 = 0.0700
  - `smote_tomek` (ratio 1.0): AUPRC = `0.198733 +/- 0.000302` | Precision = 3.71% | Recall = 61.46% | F1 = 0.0700
- **Key Finding**: Synthetic oversampling (`SMOTE`, `SMOTE-Tomek`) statistically significantly degraded AUPRC relative to baseline ($p < 10^{-5}$) while exploding computation time by over 160x (SMOTE-Tomek: 226s vs `none`: 1.4s). Cost-sensitive weighting (`class_weight='balanced'`) provides the best operational recall without synthetic distortion.
- **Files**: `results/person3_class_imbalance.json`, `results/person3_class_imbalance.md`
- **What Remains**: Done.

### Stage 4: Federated Learning (FedAvg & FedProx)
- **Status**: **COMPLETED ON BENCHMARK; PENDING ON INDIAN DATASET**
- **What Was Done**: Implemented Flower federated clients and server strategies. Evaluated FedAvg and FedProx across 5 simulated non-IID silos over 30 communication rounds across 10 seeds.
- **Key Results (IEEE-CIS Benchmark)**:
  - **Balanced Partition (IID)**: FedAvg achieved **98.0% retention** of centralized AUPRC (0.0875 vs 0.0893). Collaboration is nearly free when silos are balanced!
  - **Heterogeneous Partition (Non-IID)**: FedAvg achieved **87.7% retention** (linear) and **65.2% retention** (MLP). Heterogeneity creates a real performance tax.
  - **FedProx ($\mu=0.01$)**: Client drift reduced by 14% to 63%, but produced **zero AUPRC improvement** ($\Delta\text{AUPRC} = -0.0001, p=0.529$).
- **Files**: `results/phase4_fedavg.json`, `results/phase6_fedprox.json`
- **What Remains**: Run FedAvg and FedProx using the 5-bank partition of `synthetic_transactions.csv` (`Axis`, `HDFC`, `ICICI`, `Kotak`, `SBI`).

### Stage 5: Personalization (FedPer & Ditto)
- **Status**: **COMPLETED ON BENCHMARK; PENDING ON INDIAN DATASET**
- **What Was Done**: Implemented FedPer (split-model: shared base feature extractor $W_1/b_1$, personalized local head $W_2/b_2$) and Ditto (bi-level regularized local objective $\min w_k + \frac{\lambda}{2} \|w_k - w^*\|^2$).
- **Key Results**:
  - Both methods improved overall pooled retention (FedPer: 77.4%, Ditto: 91.7%).
  - Both methods substantially improved data-rich silos (C, H, R).
  - **Both methods severely degraded the data-poor silo S** (FedPer: $\Delta\text{AUPRC} = -0.0750$ in 0/10 seeds; Ditto: $\Delta\text{AUPRC} = -0.0595$ in 0/10 seeds).
  - **Verdict**: Both methods failed the pre-registered decision criterion: *"No participating institution may be worse off than under global FedAvg."*
- **Files**: `results/phase7_fedper.json`, `results/phase8_ditto.json`, `results/gap_validation.json`
- **What Remains**: Run personalization ablation on the 5 Indian banks to determine if smaller banks (e.g., Kotak/Axis) suffer from local overfitting.

### Stage 6: Privacy Layer (CKKS / TenSEAL)
- **Status**: **NOT STARTED**
- **What Code Exists**: `src/fraud_ml/privacy/__init__.py` (empty module placeholder). `tenseal` is specified in dependencies.
- **Planned Execution**:
  1. Set up CKKS encryption context with polynomial modulus $N=8192$, scale $2^{40}$.
  2. Implement client-side gradient/parameter encryption.
  3. Implement server-side homomorphic addition: $\text{Enc}(\sum w_i) = \sum \text{Enc}(w_i)$.
  4. Measure encryption latency, aggregation latency, and bandwidth overhead vs plaintext communication baselines (plaintext linear: 38.4 KB; plaintext MLP: 655.2 KB over 30 rounds).
- **Files**: Target module `src/fraud_ml/privacy/`
- **What Remains**: Implement CKKS aggregator, run overhead benchmark, record results in `results/phase9_ckks.json`.

---

## 4. Real-Time / System Track (Track B)

Track B implements the operational transaction pipeline that simulates how a bank or consortium evaluates transactions in real-time.

```
Transaction Arrival
         │
         ▼
[1. Feature Extraction (13 Features)]
         │
         ▼
[2. Model Scoring (ModelService)] ──> [Raw Fraud Probability]
         │                                  │
         ▼                                  ▼
[3. Graph Intelligence Engine]     [Risk Scoring Combiner]
 (1h Fan-In / Multi-Hop Ring)               │
         │                                  │
         └───────────────┬──────────────────┘
                         ▼
             [4. Multi-Signal Decision]
                 ├── Legitimate  (Score < 0.35)  --> Approve
                 ├── Suspicious  (0.35 - 0.70)   --> Step-Up Auth / Alert
                 └── Fraudulent  (Score > 0.70)  --> Block & Hold
                         │
                         ▼
             [5. Cross-Bank Alert Router]
             (Anonymized Mule Account Warnings)
```

### Stage-by-Stage Implementation Status

| Pipeline Stage | Implementation Details | Status in Repo | Responsible | Next Step |
|---|---|:---:|:---:|---|
| **1. Feature Extraction** | Computes 13 features (`amount`, velocity, cyclical time, recency, fan-in) from incoming transaction payload. | **COMPLETED & TESTED** | Person 1 & 3 | Available in `src/fraud_ml/features/feature_engineering.py`. Person 2 needs live window buffer. |
| **2. Model Scoring** | `ModelService` loads candidate artifact, transforms features to 22 dimensions, outputs `fraud_probability` & `risk_score`. | **COMPLETED & TESTED** | Person 1 & 2 | Available in `src/fraud_ml/models/model_interface.py`. Sub-millisecond inference verified. |
| **3. Graph Intelligence** | Analyzes transaction graph for mule fan-out, rapid fund dispersion, and cyclic transfer rings across accounts. | **NOT IMPLEMENTED IN REPO** | Person 2 | Implement NetworkX/graph service checking receiver account fan-in degree and cyclic flow. |
| **4. Multi-Signal Decision** | Combines ML `fraud_probability` with Graph Mule Score and velocity rules into final tiered action (Pass/Step-up/Block). | **CONCEPTUAL / CONTRACT ONLY** | Person 2 | Build rule engine with configurable risk tiers (e.g. Risk > 0.70 = Block). |
| **5. Simulated Bank Action** | Simulates core banking response (e.g., transaction commit, OTP challenge, temporary account hold). | **NOT IMPLEMENTED IN REPO** | Person 2 | Mock banking actions in FastAPI response. |
| **6. Cross-Bank Alert Router** | Broadcasts privacy-preserving alert (hashed account token + risk indicator) to target recipient banks. | **NOT IMPLEMENTED IN REPO** | Person 2 & 3 | Build webhook or message queue simulator broadcasting mule warnings. |
| **7. End-to-End Demo** | Live interactive demonstration showcasing a simulated transaction triggering scoring, graph flag, and alert. | **NOT IMPLEMENTED** | All (Led by Person 2) | Build simple CLI or web dashboard script demonstrating full pipeline flow. |

---

## 5. Completed Experiments Summary

All numerical results below are extracted directly from committed repository JSON files.

### 1. Centralized Baseline (Person 3 Synthetic Dataset)
- **Source**: `results/person3_centralized_baseline.json`
- **Dataset Partition**: 102,408 total rows; Train = 81,926 (1,228 fraud, 1.4989%); Test = 20,482 (308 fraud, 1.5038%).
- **Evaluation**:

| Model | AUPRC (Primary) | ROC-AUC | Precision | Recall | F1 Score | TP | FP | FN | TN |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **Logistic Regression** | **0.201626** | 0.747275 | 3.67% | 61.04% | 0.0693 | 188 | 4,931 | 120 | 15,243 |
| **Random Forest** | 0.164093 | **0.756196** | 11.00% | 28.90% | 0.1594 | 89 | 720 | 219 | 19,454 |

*Note: Logistic Regression was selected because in fraud detection at 1.5% prevalence, AUPRC is the primary ranking metric. LR catches 188 fraud transactions vs. RF's 89.*

### 2. Threshold Diagnostic Analysis
- **Source**: `results/person3_baseline_threshold_diagnostic.json`
- **Target Recall Sweeps for Selected Logistic Regression Model**:

| Target Recall | Actual Recall | Precision | Threshold | Predicted Fraud | Caught Fraud (TP) |
|:---:|:---:|:---:|:---:|:---:|:---:|
| **90%** | 89.94% | 1.94% | 0.2849 | 14,299 | 277 / 308 |
| **80%** | 79.87% | 2.29% | 0.3482 | 10,765 | 246 / 308 |
| **70%** | 70.13% | 2.81% | 0.4132 | 7,684 | 216 / 308 |
| **60%** | 60.06% | 3.75% | 0.5086 | 4,930 | 185 / 308 |
| **50%** | 50.00% | 5.42% | 0.6384 | 2,840 | 154 / 308 |

### 3. Class Imbalance Experiment (10 Seeds Paired)
- **Source**: `results/person3_class_imbalance.json`
- **Seeds**: `42, 137, 271, 314, 419, 523, 628, 731, 842, 997`
- **Results**:

| Arm | Kind | Ratio | Mean AUPRC ($\pm$ std) | Mean ROC-AUC | Precision | Recall | F1 | Wall-Clock |
|---|---|:---:|:---:|:---:|:---:|:---:|:---:|---:|
| `none` | Baseline | None | **0.203226 $\pm$ 0.000** | 0.744761 | 91.18% | 10.06% | 0.1813 | 1.4s |
| `class_weight` | Cost-Sensitive | balanced | **0.201626 $\pm$ 0.000** | 0.747275 | 3.67% | 61.04% | 0.0693 | 1.4s |
| `random_under` | Resampler | 0.1 | **0.202945 $\pm$ 0.001** | 0.745233 | 46.97% | 17.69% | 0.2568 | 1.5s |
| `random_over` | Resampler | 1.0 | **0.201379 $\pm$ 0.000** | 0.747233 | 3.69% | 61.33% | 0.0695 | 3.4s |
| `smote` | Resampler | 1.0 | **0.198758 $\pm$ 0.000** | 0.749471 | 3.71% | 61.46% | 0.0700 | 50.4s |
| `smote_tomek` | Resampler | 1.0 | **0.198733 $\pm$ 0.000** | 0.749461 | 3.71% | 61.46% | 0.0700 | 226.3s |

*Key Takeaway: SMOTE and SMOTE-Tomek are statistically worse in AUPRC ($p < 10^{-5}$) and add over 160x compute latency.*

### 4. FedAvg Benchmark Experiments (Phase 4)
- **Source**: `results/phase4_fedavg.json`
- **Balanced Partition**: Centralized Linear AUPRC = `0.0893` vs FedAvg Linear = `0.0875` (**98.0% retention**).
- **Heterogeneous Partition (5 Silos)**: Centralized Linear AUPRC = `0.0458` vs FedAvg Linear = `0.0401` (**87.7% retention**).
- **Capacity Finding**: Linear model retains 86.7% in FL; MLP model drops to 65.2% retention. Model capacity increases vulnerability to non-IID client drift.

### 5. FedProx Heterogeneity Diagnostic (Phase 6)
- **Source**: `results/phase6_fedprox.json`
- **Result**: $\mu=0.01$ reduced client weight drift by 14% to 63%, but $\Delta\text{AUPRC} = -0.0001$ ($p=0.529$, 5 wins, 5 losses).
- **Verdict**: FedProx does not solve non-IID degradation in tabular fraud detection.

### 6. Personalization Experiments (Phases 7 & 8)
- **Source**: `results/phase7_fedper.json`, `results/phase8_ditto.json`
- **FedPer**: Pooled retention rose to 77.4%, but data-poor Silo S suffered $\Delta\text{AUPRC} = -0.0750$ (0 wins in 10 seeds).
- **Ditto**: Pooled retention rose to 91.7%, but data-poor Silo S suffered $\Delta\text{AUPRC} = -0.0595$ (0 wins in 10 seeds).
- **Verdict**: Both personalization schemes improve aggregate metrics by sacrificing data-poor participants.

---

## 6. Important Research Findings So Far

### Finding 1: The Non-IID Degradation is Caused by Concept Shift, Not Client Drift
- **Observed Result**: FedProx successfully suppressed client weight drift by up to 63%, yet yielded zero improvement in model ranking performance ($p=0.529$).
- **Interpretation**: Non-IID performance degradation in banking fraud is not caused by optimization trajectory divergence (client drift); it is caused by **concept shift** ($P(y|x)$ divergence between institutions). Different institutions have fundamentally different customer demographics and fraud mechanisms.
- **Unresolved Question**: Can cluster-based federated learning or domain adaptation align conditional distributions without exposing raw transaction features?

### Finding 2: Personalization Exhibits a Zero-Sum Dynamic Against Small Institutions
- **Observed Result**: In both FedPer and Ditto, personalization dramatically improved performance for data-rich institutions (C, H, R) but severely degraded the smallest institution S (0 wins out of 10 seeds).
- **Interpretation**: A data-poor institution cannot reliably fit local parameters (such as FedPer's local classifier head) or estimate optimal regularization hyperparameters ($\lambda$). Personalization acts as a regressive tax on the smallest participants.
- **Unresolved Question**: How will smaller Indian banks (e.g. Kotak or regional cooperative banks) behave when collaborating with large institutions (SBI, HDFC)?

### Finding 3: Resampling Techniques Fail in Real-World Tabular Fraud
- **Observed Result**: SMOTE and SMOTE-Tomek showed statistically significant degradation in AUPRC compared to simple cost-sensitive weighting, while taking up to 160x longer to execute.
- **Interpretation**: Synthetic interpolation in high-dimensional tabular feature spaces generates synthetic points in low-density or unphysical regions, confusing the decision boundary.
- **Unresolved Question**: Does cost-sensitive weighting maintain this dominance in deep federated architectures?

### Finding 4: AUPRC and ROC-AUC Severely Disagree at Low Prevalence
- **Observed Result**: Random Forest achieved higher ROC-AUC (0.7562 vs 0.7473), but Logistic Regression achieved much higher AUPRC (0.2016 vs 0.1641) and captured more than double the fraud instances.
- **Interpretation**: ROC-AUC is distorted by the vast majority of true negatives (genuine transactions). In fraud detection (1.5% prevalence), AUPRC must be the primary selection criterion.

---

## 7. What Is NOT Done Yet

### Critical (Must complete for project success)
1. **Homomorphic Encryption (CKKS) Implementation**:
   - Code in `src/fraud_ml/privacy/` must be written using TenSEAL.
   - Encrypted parameter addition and decryption must be validated.
   - Ciphertext expansion and latency overhead must be measured.
2. **Federated Learning on Indian Payments Dataset**:
   - Run FedAvg / FedProx using the 5 simulated banks (`Axis`, `HDFC`, `ICICI`, `Kotak`, `SBI`) in `synthetic_transactions.csv`.
3. **End-to-End System Demo**:
   - Wire a live script or API showing a transaction being scored, flagged by graph logic, and dispatching a cross-bank alert.

### Important (Required for high marks & strong defense)
1. **Real-Time Pipeline (Person 2)**:
   - FastAPI scoring endpoint and feature calculation store.
2. **Graph Intelligence Mule Detection (Person 2/3)**:
   - Bipartite graph builder tracking receiver account fan-in degree over 1-hour windows.
3. **Consolidated Research Master Table**:
   - Combine Centralized, FedAvg, FedProx, FedPer, Ditto, and CKKS metrics on the Indian payments dataset into a single publication-grade table.

### Final Polish (Before submission)
1. Slide deck formatting and rehearsal with all 3 teammates.
2. Viva question dry runs.
3. Code comments, formatting, and README finalization.

---

## 8. Team-Wise Preparation

### Person 1 — ML / Research (Vishal Arkalwar — Roll 62)
- **Already Solid**:
  - Centralized baseline training, validation, and model selection on Indian payments.
  - Threshold diagnostic curves and operating point trade-offs.
  - 10-seed class imbalance ablation across all 6 arms.
  - Complete FL benchmark theoretical foundation (FedAvg, FedProx, FedPer, Ditto, concept shift).
- **Still Needs to Finish**:
  - Implement TenSEAL CKKS homomorphic encryption in `src/fraud_ml/privacy/`.
  - Run 5-bank federated experiment on `synthetic_transactions.csv`.
  - Export final chosen federated model to `models_export/`.
- **Figures/Tables to Prepare**:
  - Class Imbalance Comparison Table (10-seed AUPRC, Recall, Wall-clock).
  - PR / ROC Curve Diagnostic Plot.
  - Privacy/CKKS Computation and Communication Overhead Chart.

### Person 2 — Backend / Real-Time Prevention (Avni Raich — Roll 63)
- **Completed / Available**:
  - Clean `ModelService` interface (`score(features) -> {fraud_probability, risk_score}`).
  - 13-feature input contract definition.
  - System architecture visual diagram (`docs/presentation_assets/2_system_architecture.png`).
- **Still Needs to Finish**:
  - FastAPI transaction ingestion service.
  - In-memory state store (Redis/dict) to compute rolling velocity features (`sender_txn_count_1h`, `seconds_since_prev_sender_txn`).
  - Graph intelligence logic for mule account fan-in detection.
  - Multi-signal decision thresholding (Pass / Challenge / Block).
  - End-to-end demo runner script.
- **Interfaces to Explain**:
  - `POST /v1/transaction/score` request/response schema.
  - Integration of ML `fraud_probability` with Graph Mule Score into `risk_score`.

### Person 3 — Data / Systems / Validation (Aary Tadwalkar — Roll 67)
- **Completed / Available**:
  - Approved synthetic Indian payments dataset (`person3/synthetic_transactions.csv`, 102,408 rows).
  - Verified 0 nulls, no future leakage, causal ordering.
  - Non-IID bank distributions and mule account fan-out scenarios embedded.
- **Still Needs to Finish**:
  - Bank partitioning script for FL training (`Axis`, `HDFC`, `ICICI`, `Kotak`, `SBI`).
  - Cross-bank alert messaging schema (anonymized token dispatch).
  - Integration testing verifying pipeline stability under missing/corrupted transaction inputs.
  - Assisting Person 2 with the end-to-end demonstration.
- **Items to Explain**:
  - Why the dataset is realistic for Indian UPI/banking.
  - How non-IID characteristics (quantity and label skew) were modeled across the 5 banks.
  - Validation checks performed to prove zero future data leakage.

---

## 9. Viva Examination Preparation Guide

### Person 1 Questions (ML & Research)

**Q1: Why did you use AUPRC as your primary metric instead of Accuracy or ROC-AUC?**
> *"In fraud detection, dataset prevalence is extremely low (1.50% in our dataset). Accuracy is misleading because a naive classifier predicting 100% genuine achieves 98.5% accuracy while catching zero fraud. ROC-AUC is overly optimistic because it includes True Negatives in its denominator, which masks thousands of false positives. AUPRC (Average Precision) focuses strictly on the minority class by evaluating the trade-off between Precision (positive predictive value) and Recall (detection rate)."*

**Q2: Why did you use a chronological split rather than standard K-fold cross validation?**
> *"Financial transactions possess temporal causality and concept drift. If you shuffle randomly, transactions from May appear in training while transactions from March appear in testing, allowing the model to peek into future beneficiary connections and fraud patterns. A chronological split (first 80% train, final 20% test) mirrors real-world deployment where models can only be trained on past data to predict future transactions."*

**Q3: Why did SMOTE fail to improve performance over cost-sensitive weighting?**
> *"Our 10-seed experiment proved SMOTE actually degraded AUPRC ($0.1988$ vs $0.2016$, $p < 10^{-5}$) while taking 50x longer. SMOTE creates synthetic samples by linear interpolation between minority points. In tabular fraud data with sparse, one-hot encoded categories and skewed financial features, this creates unphysical synthetic transactions in genuine data territory, diluting the decision boundary. Simple cost-sensitive loss weighting (`class_weight='balanced'`) adjusts the loss gradient without distorting the underlying distribution."*

**Q4: What is the difference between FedAvg and FedProx, and what did you find?**
> *"FedProx introduces a proximal regularization term $\frac{\mu}{2}\|w - w^t\|^2$ to local objectives to prevent local client models from drifting too far from the global model under non-IID data. In our experiments, FedProx reduced client drift by up to 63%, but yielded zero improvement in AUPRC ($p=0.529$). This proved that performance degradation in financial federated learning is caused by concept shift ($P(y|x)$ disparity), not optimization drift."*

**Q5: Why is Homomorphic Encryption (CKKS) needed if Federated Learning already keeps data local?**
> *"Federated learning shares model gradients or weights instead of raw data, but published research (e.g., gradient inversion attacks, DLG) proves that raw features can often be reconstructed from model updates. CKKS homomorphic encryption enables the central server to compute secure weighted parameter averaging directly on encrypted ciphertexts. The server never decrypts individual bank model updates."*

---

### Person 2 Questions (Backend & Real-Time Prevention)

**Q1: How does an incoming transaction get scored in real time?**
> *"When a transaction arrives, the service extracts 13 features using historical sender context (velocity and recency fetched from Redis). These features are passed to `ModelService`, which executes the frozen preprocessing transformations and invokes model inference, returning `fraud_probability`. The system then combines this ML probability with the Graph Intelligence mule risk score to yield the final `risk_score` within 10 milliseconds."*

**Q2: What is the role of Graph Intelligence in this framework?**
> *"Machine learning models evaluate transactions as isolated feature vectors. Fraud syndicates, however, operate distributed money mule networks—splitting stolen funds into multiple accounts within minutes (fan-out) and aggregating them into exit accounts (fan-in). Graph intelligence maintains a dynamic transaction graph to detect high fan-in degrees and multi-hop cyclic flows that tabular ML cannot see."*

**Q3: How does the system make a risk decision?**
> *"We use a tiered risk decision policy:
> 1. Score < 0.35: Legitimate transaction (auto-approved).
> 2. 0.35 to 0.70: Suspicious (triggers step-up authentication or delayed clearing).
> 3. Score > 0.70: High risk fraud (transaction blocked, account placed on hold, cross-bank alert dispatched)."*

**Q4: What is the ModelService contract and why is it framework-agnostic?**
> *"The `ModelService` class has zero dependencies on Flower, TenSEAL, FastAPI, or databases. It strictly loads the serialized model and transformer via joblib and provides a `score(dict) -> dict` interface. This clean separation ensures that backend changes do not disrupt ML research and vice versa."*

---

### Person 3 Questions (Data & Systems Validation)

**Q1: How was the synthetic Indian payment dataset generated and validated?**
> *"The dataset was engineered to replicate real Indian payment ecosystem patterns across 102,408 transactions from Jan to Jun 2026. It models 5 major Indian banks (SBI, HDFC, ICICI, Axis, Kotak) and 6 payment rails (UPI, IMPS, NEFT, RTGS, Credit Card, Debit Card). We validated 0 nulls, correct timestamp ordering, realistic 1.50% fraud prevalence, and ensured no target leakage (e.g., `fraud_type` is isolated as metadata only)."*

**Q2: What makes the dataset non-IID across banks?**
> *"In the real world, different banks cater to different customer demographics. In our dataset, banks have quantity skew (varying market shares) and label skew (different fraud rates across transaction types). Furthermore, beneficiary relationships and account transaction frequencies vary across banks, creating genuine concept shift across the simulated data silos."*

**Q3: How did you ensure there was zero data leakage in the pipeline?**
> *"First, we enforced a strict chronological split—no shuffling. Second, the ColumnTransformer (median imputers, standard scalers, one-hot encoders) was fitted exclusively on the 80% training partition and only applied via `.transform()` to the test partition. Third, windowed features like `sender_txn_count_1h` and `amount_zscore` look strictly backward in time."*

**Q4: How does cross-bank alerting work without leaking customer identity?**
> *"When a bank flags a high-risk transaction involving an external account, it generates a cross-bank alert. To preserve privacy under DPDP regulations, the alert contains irreversible cryptographic hashes of the entity identifiers (e.g., hashed account number / IFSC) alongside an alert risk severity indicator. Recipient banks query their internal ledger against the hash without exposing raw transaction histories across institutions."*

---

## 10. Final Work Plan

The recommended practical execution sequence for the remaining semester timeline:

```
[Week 1: CKKS Privacy Layer] ──> [Week 2: 5-Bank FL Experiments] ──> [Week 3: Real-Time & Graph Backend]
              │                                │                                    │
              ▼                                ▼                                    ▼
       (Person 1: TenSEAL)             (Person 1: 5-Bank FL)                (Person 2: FastAPI + Graph)
              │                                │                                    │
              └────────────────────────────────┼────────────────────────────────────┘
                                               │
                                               ▼
                               [Week 4: End-to-End System Integration]
                                   (All: Person 2 API + Person 3 Data)
                                               │
                                               ▼
                               [Week 5: Consolidated Master Results]
                                   (Freeze all metrics across FL + CKKS)
                                               │
                                               ▼
                               [Week 6: Final Paper, PPT & Viva Dry Run]
```

### Detailed Sequence
1. **Week 1 — Implement CKKS Homomorphic Encryption (Person 1)**:
   - Implement TenSEAL context and aggregation routines in `src/fraud_ml/privacy/`.
   - Measure encryption time, aggregation time, and ciphertext size overhead.
2. **Week 2 — Run 5-Bank FL Experiments on Indian Payments (Person 1 & 3)**:
   - Partition `synthetic_transactions.csv` across the 5 banks.
   - Run FedAvg and FedProx across 10 seeds; evaluate retention vs centralized baseline.
3. **Week 3 — Build Real-Time Pipeline & Graph Engine (Person 2)**:
   - Implement FastAPI transaction endpoint using `ModelService`.
   - Implement lightweight rolling graph buffer for mule account fan-in detection.
4. **Week 4 — Wire End-to-End Integration & Alerts (All)**:
   - Connect live transaction input -> feature extraction -> model inference -> graph check -> cross-bank alert dispatch.
5. **Week 5 — Freeze All Final Numbers & Master Report (All)**:
   - Generate consolidated benchmark comparison table.
   - Promote final model to `models_export/`.
6. **Week 6 — Final Deliverables & Viva Prep (All)**:
   - Final report, presentation deck, live demo recording, and mock viva questions.

---

## 11. Final Readiness Checklist

### ML & Research Track (Track A)
- [x] Dataset integrated and verified (`synthetic_transactions.csv`)
- [x] Preprocessing pipeline causal and leakage-free
- [x] 13-feature engineering contract frozen
- [x] Centralized baseline evaluated on Indian payments (LR winner: AUPRC = 0.2016)
- [x] Threshold diagnostic curves and operating points mapped
- [x] Class imbalance 10-seed paired experiment complete (all 6 arms)
- [x] FL benchmark algorithms complete (FedAvg, FedProx, FedPer, Ditto on benchmark)
- [ ] 5-bank federated learning executed on Indian payments dataset
- [ ] Homomorphic encryption (CKKS / TenSEAL) aggregation implemented
- [ ] Privacy encryption/computation overhead benchmarked
- [ ] Final multi-dimensional comparison table consolidated

### Real-Time & System Track (Track B)
- [x] Framework-agnostic `ModelService` serving interface implemented & tested
- [x] Model candidate artifacts exported to `models_export/person3_candidate/`
- [ ] Real-time FastAPI scoring service implemented (Person 2)
- [ ] Live rolling feature store (Redis/memory) for velocity features (Person 2)
- [ ] Graph intelligence mule account detection module implemented (Person 2/3)
- [ ] Multi-signal risk decision logic and banking action rules implemented (Person 2)
- [ ] Cross-bank alert messaging router implemented (Person 2/3)
- [ ] End-to-end interactive demonstration script working (All)

### Presentation & Defense Deliverables
- [x] Publication-quality dark-navy vector SVG & PNG diagrams generated (4 diagrams)
- [x] 9-slide presentation guide & slide mapping documented
- [x] Comprehensive viva question and answer preparation guide written
- [ ] Final 9-slide review PPT created
- [ ] Team viva rehearsal completed

---

## 12. Repository Evidence & Key Artifacts

The table below catalogs the primary files in this repository that provide concrete, verified proof of completed work:

| Component | File Path | What It Proves |
|---|---|---|
| **Synthetic Dataset** | [`person3/synthetic_transactions.csv`](file:///c:/Users/visha/OneDrive/Desktop/third%20year/sem%201/EDI/person3/synthetic_transactions.csv) | 102,408 real-format Indian payment transactions across 5 banks with zero nulls. |
| **Dataset Adapter** | [`src/fraud_ml/adapters/indian_payments_adapter.py`](file:///c:/Users/visha/OneDrive/Desktop/third%20year/sem%201/EDI/mywork/src/fraud_ml/adapters/indian_payments_adapter.py) | Verified adapter mapping raw Indian payment columns to canonical ML schema. |
| **Feature Contract** | [`src/fraud_ml/features/feature_engineering.py`](file:///c:/Users/visha/OneDrive/Desktop/third%20year/sem%201/EDI/mywork/src/fraud_ml/features/feature_engineering.py) | Frozen 13-feature causal feature engineering contract. |
| **Preprocessing** | [`src/fraud_ml/data/preprocessing.py`](file:///c:/Users/visha/OneDrive/Desktop/third%20year/sem%201/EDI/mywork/src/fraud_ml/data/preprocessing.py) | Strict chronological split and ColumnTransformer fitted exclusively on training data. |
| **Centralized Baseline Results** | [`results/person3_centralized_baseline.json`](file:///c:/Users/visha/OneDrive/Desktop/third%20year/sem%201/EDI/mywork/results/person3_centralized_baseline.json) | Complete metrics proving Logistic Regression won by AUPRC (0.201626 vs RF 0.164093). |
| **Baseline Model Artifacts** | [`models_export/person3_candidate/`](file:///c:/Users/visha/OneDrive/Desktop/third%20year/sem%201/EDI/mywork/models_export/person3_candidate/) | Serialized `fraud_model.joblib`, `feature_transformer.joblib`, and `metadata.joblib`. |
| **Threshold Diagnostic Results** | [`results/person3_baseline_threshold_diagnostic.json`](file:///c:/Users/visha/OneDrive/Desktop/third%20year/sem%201/EDI/mywork/results/person3_baseline_threshold_diagnostic.json) | Full precision-recall trade-off sweeps across 18 probability thresholds. |
| **Class Imbalance Results** | [`results/person3_class_imbalance.json`](file:///c:/Users/visha/OneDrive/Desktop/third%20year/sem%201/EDI/mywork/results/person3_class_imbalance.json) | Paired 10-seed evaluation across 6 arms proving SMOTE does not improve AUPRC. |
| **Model Serving Interface** | [`src/fraud_ml/models/model_interface.py`](file:///c:/Users/visha/OneDrive/Desktop/third%20year/sem%201/EDI/mywork/src/fraud_ml/models/model_interface.py) | Framework-agnostic `ModelService` contract consumed by real-time layer. |
| **Benchmark FL Results** | [`results/phase4_fedavg.json`](file:///c:/Users/visha/OneDrive/Desktop/third%20year/sem%201/EDI/mywork/results/phase4_fedavg.json), [`phase6_fedprox.json`](file:///c:/Users/visha/OneDrive/Desktop/third%20year/sem%201/EDI/mywork/results/phase6_fedprox.json) | Evidence of 98.0% IID retention, FedProx negative result, and non-IID concept shift. |
| **Personalization Results** | [`results/phase7_fedper.json`](file:///c:/Users/visha/OneDrive/Desktop/third%20year/sem%201/EDI/mywork/results/phase7_fedper.json), [`phase8_ditto.json`](file:///c:/Users/visha/OneDrive/Desktop/third%20year/sem%201/EDI/mywork/results/phase8_ditto.json) | Evidence proving personalization fails fairness criterion on data-poor silos. |
| **Presentation Assets** | [`docs/presentation_assets/`](file:///c:/Users/visha/OneDrive/Desktop/third%20year/sem%201/EDI/mywork/docs/presentation_assets/) | 4 SVG/PNG diagrams and slide guide for the mid-semester review presentation. |
