# Master Project Status

**Author:** Person 1 (ML & Privacy layer)
**Date:** 2026-08-31
**Status labels:** COMPLETED | FROZEN | IN PROGRESS | NOT STARTED | INCOMPLETE | DO NOT RERUN

---

## 1. Project Objective

Build a **Privacy-Preserving Collaborative Fraud Intelligence Framework for Indian Digital Payment
Systems** using Federated Learning and Homomorphic Encryption.

Person 1's layer: dataset auditing, feature engineering, centralized baselines, federated learning
research, heterogeneity investigation, and (planned) homomorphic encryption.

This is a **research simulation**. No real bank, UPI, NPCI, or RBI system is involved. Federated
clients are simulated data silos, not banks.

---

## 2. Final Research Scope

| Area | Status |
|---|---|
| Dataset audit (4 public datasets) | COMPLETED / FROZEN |
| Feature pipeline (leakage-free, causal) | COMPLETED / FROZEN |
| Centralized baselines (4 datasets) | COMPLETED / FROZEN |
| FedAvg baseline | COMPLETED / FROZEN |
| Model capacity (linear vs MLP) | COMPLETED / FROZEN |
| Seed variance (10 seeds) | COMPLETED / FROZEN |
| FedProx (negative result) | COMPLETED / FROZEN |
| Reweighted aggregation (negative) | COMPLETED / FROZEN |
| Concept shift validation | COMPLETED / FROZEN |
| FedPer personalization | COMPLETED / FROZEN |
| Ditto personalization | COMPLETED / FROZEN |
| Gap-separated validation (negative) | COMPLETED / FROZEN |
| Class imbalance | INCOMPLETE |
| CKKS / TenSEAL | NOT STARTED |
| Synthetic Indian dataset integration | NOT STARTED (Person 3) |
| Final integrated evaluation | NOT STARTED |

---

## 3. Architecture

```
raw dataset -> DatasetAdapter -> CanonicalFrame -> engineer_features
           -> chronological split -> ColumnTransformer (fit on TRAIN only)
           -> [centralized arm]  OR  [partition -> FraudClient -> Strategy]
           -> evaluation (AUPRC-first, 10 seeds, paired, per-silo + pooled)
           -> ModelService (Person 2's integration point, unchanged since Phase 3)
```

Module map:
- `src/fraud_ml/adapters/`    — dataset -> canonical schema, leakage columns dropped
- `src/fraud_ml/features/`    — capability-driven feature engineering (FeatureSpec)
- `src/fraud_ml/data/`        — chronological split, preprocessing pipeline
- `src/fraud_ml/models/`      — centralized baseline + ModelService contract
- `src/fraud_ml/federated/`   — Flower clients, strategies, FedPer/Ditto, partitioning
- `src/fraud_ml/imbalance/`   — class imbalance treatments (implemented, experiment incomplete)
- `src/fraud_ml/experiments/` — one runner per experiment
- `src/fraud_ml/privacy/`     — EMPTY (reserved for CKKS/TenSEAL)
- `configs/`                  — shared seed, test_size, baseline model settings
- `results/`                  — committed JSON traces (one per completed experiment)
- `docs/`                     — all phase reports and this status document
- `models_export/`            — exported model artifacts (3 .joblib files)
- `tests/`                    — 116 tests; 17/17 non-Flower tests pass; 10 fail due to missing `flwr`

---

## 4. Datasets

| Dataset | Rows | Fraud % | Role | Key finding |
|---|---:|---:|---|---|
| IEEE-CIS | 590,540 | 3.50 | Primary FL benchmark | Test labels never released; identity join causes 3.7x selection bias |
| Credit Card | 284,807 | 0.17 | Imbalance testbed | Cleanest; no entity IDs |
| BankSim | 594,643 | 1.21 | Behavioral secondary | `category` artifact: 3 zero-fraud levels, 85% of rows |
| PaySim | 6,362,620 | 0.13 | Reference only | `isFlaggedFraud` is direct leakage; AUPRC 0.9774 from one boolean |
| Placeholder synthetic | 51,202 | 3.81 | Regression fixture ONLY | Disjoint ranges — unusable as research benchmark |

Datasets were NOT merged. Each loaded, engineered, and evaluated independently.

---

## 5. Completed Phases

### Phase 1 — Repository initialization

Status: **COMPLETED**
Result: Empty repo at start.

### Phase 2 — Preprocessing + feature engineering

Status: **COMPLETED / FROZEN**
Dataset: Placeholder synthetic
Preprocessing: Chronological 80/20; median impute -> standard scale; one-hot
Features: 13 canonical (amount, amount z-score vs sender history, cyclical hour/dow,
          1h/24h velocity, recency, new-beneficiary, receiver fan-in, bank_id, transaction_type)
Two correctness fixes: amount_zscore catastrophic cancellation; non-stable sort
Tests: `test_feature_engineering.py`, `test_preprocessing.py` (17 tests, all passing)
Docs: `docs/phase2_3_audit.md`

### Phase 3 — Centralized baseline

Status: **COMPLETED / FROZEN**
Dataset: Placeholder synthetic
Model: RF selected by ROC-AUC (pre-AUPRC-primary era)
Exported to: `models_export/fraud_model.joblib`, `feature_transformer.joblib`, `metadata.joblib`
Metrics (generator artifact, not research result): P=0.9117, R=1.0000, F1=0.9538, ROC-AUC=0.9999
Tests: included in Phase 2 tests
Docs: `docs/phase2_3_audit.md`, `docs/centralized_benchmarks.md`

### Dataset audit + adapters

Status: **COMPLETED / FROZEN**
Datasets: IEEE-CIS, PaySim, Credit Card, BankSim (~1.98 GB)
Findings: Three near-deterministic artifacts found and excluded before any result was measured
Results:
  BankSim   AUPRC 0.8270  Precision 0.3920  Recall 0.8930  F1 0.5448  ROC-AUC 0.9929
  CreditCard AUPRC 0.8172  Precision 0.9661  Recall 0.7600  F1 0.8507  ROC-AUC 0.9738
  IEEE-CIS  AUPRC 0.1408  Precision 0.1097  Recall 0.5428  F1 0.1826  ROC-AUC 0.7656
  PaySim    AUPRC 0.1031  (reference only — direct leakage excluded)
Tests: `test_adapters.py` (6 tests, passing)
Docs: `docs/dataset_audit.md`, `docs/centralized_benchmarks.md`
DO NOT RERUN: datasets are 1.98 GB; benchmarks are frozen.

### Phase 4 — FedAvg

Status: **COMPLETED / FROZEN**
Dataset: IEEE-CIS, ProductCD partition -> 5 silos
Features: 12 canonical (transaction_type dropped — it is the partition key)
Model: Logistic regression
Config: 30 rounds x 2 local epochs, lr=0.05, batch=512, L2=1e-4, seed=42
Results:
  Centralized linear AUPRC 0.0458
  FedAvg linear (ProductCD) AUPRC 0.0401 — 87.7% retention
  Centralized linear (card1-hash) AUPRC 0.0893
  FedAvg linear (card1-hash) AUPRC 0.0875 — 98.0% retention
Tests: `test_federated.py` (10 tests — requires flwr)
Result file: `results/phase4_fedavg.json`
Docs: `docs/phase4_federated_learning.md`
DO NOT RERUN.

### Model capacity experiment

Status: **COMPLETED / FROZEN**
Model: Linear (16 params) vs MLP 15->16->1 (273 params)
lr: linear 0.01, MLP 0.2 (selected on validation from shared grid)
Results:
  Centralized MLP +57.5% AUPRC vs linear
  Federated MLP +18.4% AUPRC vs linear
  FL retention: 86.7% (linear) -> 65.2% (MLP) — capacity hurts FL retention
NOTE: Two claims from this report were later RETRACTED by seed variance. See seed variance section.
Result file: `results/capacity_linear_vs_mlp.json`
Docs: `docs/model_capacity_experiment.md`
DO NOT RERUN.

### Seed variance

Status: **COMPLETED / FROZEN**
Seeds: 42, 137, 271, 314, 419, 523, 628, 731, 842, 997
Results:
  Linear is effectively deterministic (SD 0.0001-0.0002)
  Capacity effects are 4.9-6.6x the noise floor — CONFIRMED REAL
  RETRACTED claim 1: balanced-partition "inversion" (FedAvg-MLP > centralized-MLP) — p=0.34
  RETRACTED claim 2: "matches the RF benchmark" — 10-seed mean 0.1338, RF 0.1408 just outside CI
Result file: `results/seed_variance_mlp.json`
Docs: `docs/seed_variance_mlp.md`
DO NOT RERUN.

### Phase 6 — FedProx

Status: **COMPLETED / FROZEN** | Result: **NEGATIVE**
mu selected: 0.01 (validation seeds {11,23,37}, grid {0, 0.01, 0.1, 0.5, 1, 2})
DeltaAUPRC: -0.0001, CI [-0.0006, +0.0003], p=0.529, 5 wins / 5 losses
Client drift fell 14-63% — mechanism works — but bought no AUPRC.
Harmful on control arm (-5.5 pp).
Result file: `results/phase6_fedprox.json`
Docs: `docs/phase6_fedprox.md`
DO NOT RERUN. Negative result is preserved as reported.

### Reweighted aggregation

Status: **COMPLETED / FROZEN** | Result: **NEGATIVE for AUPRC**
Schemes: sample_count, fraud_count, sqrt_product, capped_fraud_count
Best scheme (fraud_count): DeltaAUPRC -0.0006 (0/10 wins), but Recall +7.6 pp, Precision -0.2 pp
Interpretation: relocates decision boundary, does not improve ranking
Offered to Person 2 as a policy lever (zero communication cost)
Result file: `results/reweighted_aggregation.json`
Docs: `docs/reweighted_aggregation.md`
DO NOT RERUN.

### Concept shift validation

Status: **COMPLETED / FROZEN** | Result: **SUPPORTED**
Protocol: local-only vs FedAvg global, 10 seeds, Bonferroni alpha=0.01
All 5 silos tested: C/H/R/S significant (p < 0.01); W not significant
Data-volume confound ruled out: W has 6-12x more data than C/H/R yet performs worst on their slices
Result file: `results/concept_shift_validation.json`
Docs: `docs/concept_shift_validation.md`
DO NOT RERUN.

### Phase 7 — FedPer

Status: **COMPLETED / FROZEN** | Result: **FAILS REGISTERED CRITERION**
Shared: W1/b1 (256 params aggregated); Personal: W2/b2 (17 params local)
Results (10 seeds, vs FedAvg):
  C: +0.0186 (9/1)
  H: +0.0325 (10/0)
  R: +0.0105 inconclusive (5/5)
  S: -0.0750 (0/10) -- FAILS
  W: +0.0002 n.s. (7/3)
Pooled retention: 66.7% -> 77.4%
Diagnosis: the classifier head is exactly what a data-poor silo cannot afford to personalize.
Result file: `results/phase7_fedper.json`
Docs: `docs/phase7_fedper.md`
DO NOT RERUN.

### Phase 8 — Ditto

Status: **COMPLETED / FROZEN** | Result: **FAILS REGISTERED CRITERION**
Lambda selected per silo on validation (seeds {11,23,37}): W=100, C=0, H=0, R=0, S=0.1
Results (10 seeds, vs FedAvg):
  C: +0.0244 (10/0)
  H: +0.0620 (10/0)
  R: +0.0605 (10/0)
  S: -0.0595 (0/10) -- FAILS
  W: -0.0002 n.s. (4/6)
Pooled retention: 91.7% (best of any FL arm)
Test-only diagnostic: lambda~1 would serve all silos — NOT a validated configuration.
Result file: `results/phase8_ditto.json`
Docs: `docs/phase8_ditto.md`
DO NOT RERUN.

### Gap-separated validation

Status: **COMPLETED / FROZEN** | Result: **NEGATIVE**
Design: inner-train -> 30-day gap -> validation (gap fixed a priori from IEEE-CIS's own gap)
Result: Selected lambda=0.1 for S again. Criterion: 5 PASS, 1 FAIL.
Root cause: S's local model validates well in both windows but collapses on test.
The phenomenon does not occur inside the training period, so no within-training split can see it.
Result file: `results/gap_validation.json`
Docs: `docs/gap_validation.md`
DO NOT RERUN.

---

## 6. Incomplete Experiments

### Class imbalance

Status: **INCOMPLETE**
Code: `src/fraud_ml/imbalance/strategies.py` (implemented)
Tests: `test_imbalance.py` (14 tests — requires imbalanced-learn, not installed)
Full run command: `python -m fraud_ml.experiments.run_imbalance`
Expected output: `results/imbalance.json` — NOT YET PRODUCED
Smoke-test only (1 seed, RF, Credit Card):
  none 0.7955 / class_weight 0.8172 / smote@0.1 0.8194 / random_under@0.5 0.7956
Estimated time to complete: 1.5-2 hours
Requirements: imbalanced-learn must be installed (`pip install imbalanced-learn`)
DO NOT CITE smoke-test numbers.

---

## 7. Not Started Experiments

### Phase 9 — CKKS / TenSEAL

Status: **NOT STARTED**
`src/fraud_ml/privacy/` is empty. `tenseal` is in requirements.txt but unused.
Plaintext communication baselines already measured (denominators for overhead):
  FedAvg linear 16 params: 38,400 B over 30 rounds
  FedAvg MLP 273 params: 655,200 B over 30 rounds
  FedPer MLP 256 transmitted: 614,400 B over 30 rounds
DO NOT START without explicit instruction.

### Phase 10 — Synthetic Indian dataset integration

Status: **NOT STARTED** (Person 3's responsibility)
Contract: `docs/transaction_schema.md`
Design requirements from audit: `docs/dataset_audit.md`
Required: `docs/PERSON3_INTEGRATION_HANDOFF.md` (this handoff)

### Phase 11 — Final integrated evaluation + model export

Status: **NOT STARTED**
Note: `ModelService` exists and is tested; the final global-model export from a federated run
is not yet wired up (EXPERIMENT_STATUS.md footnote 1).

---

## 8. Frozen Results Summary

| Experiment | Key metric | Value | Status |
|---|---|---|---|
| BankSim centralized baseline | AUPRC | 0.8270 | FROZEN |
| Credit Card centralized baseline | AUPRC | 0.8172 | FROZEN |
| IEEE-CIS centralized baseline | AUPRC | 0.1408 | FROZEN |
| FedAvg linear (ProductCD, seed=42) | AUPRC | 0.0401 (87.7% retention) | FROZEN |
| FedAvg linear (card1-hash, seed=42) | AUPRC | 0.0875 (98.0% retention) | FROZEN |
| FedAvg linear 10-seed mean (ProductCD) | AUPRC | 0.0394 +/- 0.0001 | FROZEN |
| FedAvg MLP 10-seed mean (ProductCD) | AUPRC | 0.0474 +/- 0.0012 | FROZEN |
| FedProx vs FedAvg | DeltaAUPRC | -0.0001 p=0.529 | FROZEN — NEGATIVE |
| Reweighted aggregation (fraud_count) | DeltaAUPRC | -0.0006 | FROZEN — NEGATIVE |
| Concept shift (silo S) | Local-only vs FedAvg | -0.0792 p<0.00001 | FROZEN — SUPPORTED |
| FedPer pooled retention | AUPRC retention | 77.4% | FROZEN — FAILS CRITERION |
| Ditto pooled retention | AUPRC retention | 91.7% | FROZEN — FAILS CRITERION |
| Gap validation | Lambda selection for S | 0.1 (same as before) | FROZEN — NEGATIVE |

---

## 9. Failed Hypotheses

| Hypothesis | Experiment | Verdict |
|---|---|---|
| FedProx mitigates heterogeneity degradation | Phase 6 | REJECTED (p=0.529) |
| Sample-count weighting is the cause of the FedAvg gap | Reweighted aggregation | REJECTED for AUPRC |
| FedPer can recover heterogeneous silos without sacrificing S | Phase 7 | REJECTED (S: -0.0750, 0/10) |
| Ditto with per-silo lambda can serve all silo types | Phase 8 | REJECTED (S: -0.0595, 0/10) |
| A temporally distant validation window fixes lambda selection for S | Gap validation | REJECTED |
| Balanced-partition "inversion" (FedAvg-MLP > centralized-MLP) | Seed variance | RETRACTED (p=0.34) |
| FedAvg-MLP "matches the RF benchmark" | Seed variance | RETRACTED (RF outside 10-seed CI) |

---

## 10. Important Methodological Findings

1. **Federation is nearly free under balanced silos (98.0% retention, linear)** and costs 12-33% under severe heterogeneity.
2. **The cause of degradation is concept shift** — the silos do not share P(y|x) — NOT client drift or aggregation weighting.
3. **Personalization trades one participant against another.** No validated configuration serves both silo types.
4. **The participant most needing federation has the least trustworthy hyperparameter selection** — both stem from data scarcity.
5. **Reweighting moves the operating point without improving ranking** — useful for policy, not for model quality.
6. **Three near-deterministic dataset artifacts were found and excluded** before any result was measured.
7. **Two early claims were retracted** once seed variance was measured — single-seed MLP results are not reportable.
8. **AUPRC and ROC-AUC can disagree materially at low prevalence.** On Credit Card, LR wins ROC-AUC while producing 762x more false positives than RF.
9. **Chronological splits are essential** — random splits scatter fraud events across train/test and allow near-memorization.
10. **The placeholder synthetic generator is unrealistic** (disjoint amount/hour ranges). Its ROC-AUC 0.9999 is a regression fixture, not a benchmark.

---

## 11. Remaining Experiments

| Experiment | Priority | Estimated time | Blocker |
|---|---|---|---|
| Class imbalance full run | High | 1.5-2 h | `imbalanced-learn` not installed |
| CKKS/TenSEAL encrypted aggregation | High | unknown | No implementation yet |
| Synthetic Indian dataset integration | High | depends on Person 3 | Person 3 generator not ready |
| Final integrated evaluation | Low | depends on above | All three above |

---

## 12. Remaining Coding Work

| Item | File(s) | Priority |
|---|---|---|
| CKKS/TenSEAL implementation | `src/fraud_ml/privacy/` (currently empty) | High |
| Wire final federated global-model export through ModelService | `src/fraud_ml/models/baseline.py` or new script | Medium |
| Adapter for Person 3's synthetic Indian dataset | `src/fraud_ml/adapters/` (new adapter) | High |
| Class imbalance full run | `src/fraud_ml/experiments/run_imbalance.py` (exists) | High |
| Install flwr and imbalanced-learn in environment | `requirements.txt` (listed, not installed) | High |

---

## 13. Remaining Documentation

| Item | Status |
|---|---|
| Class imbalance report | NOT STARTED (full run not completed) |
| CKKS/TenSEAL overhead report | NOT STARTED |
| Synthetic Indian dataset integration report | NOT STARTED |
| Final integrated evaluation report | NOT STARTED |
| `docs/TOMORROW_HANDOFF.md` (referenced in README) | NOT VERIFIED — not present in docs/ at inspection time |

---

## 14. Person Responsibilities

### Person 1 (ML & Privacy layer — this repository)

**COMPLETED:**
- Preprocessing pipeline (leakage-free, causal, chronological)
- Feature engineering (13 canonical features, capability-driven via FeatureSpec)
- Dataset audit and adapters for 4 public datasets
- Centralized baselines on all 4 datasets
- FedAvg implementation and evaluation (30 rounds, 10 seeds)
- Model capacity experiment (linear vs MLP)
- Seed variance (10 seeds, paired statistics, two retractions)
- FedProx (negative result, documented and preserved)
- Reweighted aggregation (negative for AUPRC, preserved; recall shift offered to Person 2)
- Concept shift validation (supported, 10 seeds, Bonferroni)
- FedPer personalization (fails criterion, documented)
- Ditto personalization (fails criterion, documented)
- Gap-separated validation (negative, diagnosed)
- ModelService contract (unchanged since Phase 3)
- Full test suite (17/17 non-Flower tests passing)

**REMAINING:**
- Complete class imbalance experiment and write report (~1.5-2 h)
- Implement CKKS/TenSEAL encrypted aggregation and measure overhead
- Write synthetic Indian dataset adapter once Person 3's generator is ready
- Export final federated global model through ModelService
- Integrated evaluation with Person 2's prevention layer

### Person 2 (Real-time prevention layer)

**Integration point:** `ModelService.load().score(transaction_features)` returns
`{"fraud_probability": float, "risk_score": float, "model_version": str}`.
This interface has been stable since Phase 3 and has no dependency on Flower, TenSEAL, FastAPI, Redis, or PostgreSQL.

**Person 2's remaining work (not tracked in this repo):**
- FastAPI service consuming ModelService
- Redis/PostgreSQL transaction history store for real-time velocity feature computation
- Decision engine combining fraud_probability with non-ML signals
- End-to-end integration testing

**Relevant finding from this repo for Person 2:**
- Reweighted aggregation (fraud_count scheme) can shift recall +7.6 pp for -0.2 pp precision at zero communication cost — useful as a policy lever on the decision boundary.

### Person 3 (Data generation, dashboard, integration infrastructure)

**REQUIRED before Person 1 can complete remaining work:**
1. Generate synthetic Indian payments dataset satisfying `docs/transaction_schema.md` contract.
   Critical requirements: overlapping fraud/genuine distributions (>=95% amount overlap),
   stable `sender_account_id` across history, prevalence 0.1-1.5%, account-level fan-out scenario.
2. Provide the dataset as a CSV readable by `pd.read_csv(..., parse_dates=["timestamp"])`.
3. Coordinate on bank partition design: if your simulated banks have a large size spread,
   the personalization-vs-fairness trade-off documented in Phases 7-8 will reappear by construction.
   This is a deliberate design choice you should make explicitly, not discover late.

**Person 3's full integration responsibility:**
- See `docs/PERSON3_INTEGRATION_HANDOFF.md` (this handoff document's companion)
- Dashboard and end-to-end test infrastructure (not tracked in this repo)

---

## 15. Integration Dependencies

```
Person 3 dataset (canonical schema)
         |
         v
Person 1: retrain model + transformer on Person 3's dataset
Person 1: write Person 3 adapter (src/fraud_ml/adapters/)
Person 1: implement CKKS/TenSEAL (privacy/)
Person 1: export final federated global model
         |
         v
Person 2: consume ModelService contract (already stable)
Person 2: build real-time velocity/history store
Person 2: integrate fraud_probability into decision engine
         |
         v
Person 3: wire end-to-end (dashboard, database, integration tests)
Person 3: coordinate final evaluation scenario (mule fan-out)
```

Key blocking dependency: **Person 3's dataset** is required before Person 1 can retrain and
before Person 1 can complete the CKKS overhead measurement on a realistic model.

---

## 16. Exact Recommended Next Steps

**For Person 1:**
1. Install missing dependencies: `pip install "flwr>=1.34" imbalanced-learn`
2. Verify full test suite passes (should be 116/116 after installation).
3. Complete class imbalance experiment: `python -m fraud_ml.experiments.run_imbalance`
4. Wait for Person 3's synthetic dataset; write the adapter and retrain the model.
5. Implement CKKS/TenSEAL in `src/fraud_ml/privacy/` once the above is settled.

**For Person 3:**
1. Read `docs/PERSON3_INTEGRATION_HANDOFF.md` and `docs/transaction_schema.md` in full.
2. Produce the canonical synthetic dataset (satisfying all hard requirements in transaction_schema.md).
3. Place at `data/raw/synthetic_transactions.csv` (or any path, specify to Person 1).
4. Coordinate on bank partition size distribution before generating data.

**For Person 2:**
1. Use the stable `ModelService` contract — it has not changed since Phase 3.
2. Build the live sender history store (needed for velocity/recency feature computation at inference).
3. Read `docs/RESULTS_SUMMARY.md` Section 3 (reweighted aggregation recall shift) for the policy lever.

---

## 17. Test Suite Status (as of 2026-08-31)

**Environment:** Python 3.11, scikit-learn 1.7.2, no `flwr`, no `imbalanced-learn`

| Test file | Tests | Status | Blocker |
|---|---|---|---|
| `test_adapters.py` | 6 | PASSING | — |
| `test_feature_engineering.py` | 9 | PASSING | — |
| `test_preprocessing.py` | 2 | PASSING | — |
| `test_concept_shift.py` | 6 | COLLECTION ERROR | `flwr` not installed |
| `test_ditto.py` | 11 | COLLECTION ERROR | `flwr` not installed |
| `test_federated.py` | 10 | COLLECTION ERROR | `flwr` not installed |
| `test_fedper.py` | 12 | COLLECTION ERROR | `flwr` not installed |
| `test_fedprox.py` | 7 | COLLECTION ERROR | `flwr` not installed |
| `test_gap_validation.py` | 8 | COLLECTION ERROR | `flwr` not installed |
| `test_imbalance.py` | 14 | COLLECTION ERROR | `imbalanced-learn` not installed |
| `test_mlp.py` | 9 | COLLECTION ERROR | `flwr` not installed |
| `test_seed_variance.py` | 6 | COLLECTION ERROR | `flwr` not installed |
| `test_weighting.py` | 15 | COLLECTION ERROR | `flwr` not installed |

**Summary:** 17 of 17 runnable tests PASS. 99 tests require `flwr>=1.34` and 14 require `imbalanced-learn`.
Install both and the full suite of 116 tests should pass.

Run command (after installing dependencies):
```bash
$env:PYTHONPATH="src"
python -m pytest tests/ -q
```
