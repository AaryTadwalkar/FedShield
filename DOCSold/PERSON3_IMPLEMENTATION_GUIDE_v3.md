# Person 3 Implementation Guide (v3) — Data, Systems & Evaluation
### Privacy-Preserving Collaborative Fraud Intelligence Framework — Group 13

**v3 changelog:** v2's dataset architecture and three-tier evaluation split were sound, but five details
were left under-frozen: (1) the ≥95% overlap requirement didn't pin down which overlap statistic or
binning to use; (2) "genuine fan-out/mule scenario" was ambiguous wording — "genuine" is used elsewhere
in this doc to mean *non-fraudulent*, so an agent could misread this as "build the fan-out pattern using
non-fraud-labeled transactions," which is backwards; (3) `experiment_metrics.per_bank` should just be
`bank_id`, consistent with every other table; (4) Tier 2's confusion-matrix mapping from
APPROVE/STEP_UP/HOLD/BLOCK to a binary predicted-fraud label was never defined; (5) the history warm-up
procedure needed to explicitly rule out calling the scoring endpoint at all. All fixed below, and the
DB schema is updated to match Person 2 v3's revised state vocabulary exactly.

---

## 0. How to Use This Guide (Every Session)

Feed an agent, in order: this file → the three source docs in Section 2 → `PROGRESS_LOG.md` → only the
current phase's spec. One phase per session. At session end: run tests, update `PROGRESS_LOG.md`,
commit, **stop**.

**One exception:** P3-Phase 1 (the dataset generator) is urgent — three people are waiting on it.

**Read Section 4 (Frozen Contracts) before Phase 1.**

---

## 1. Ownership Statement (Frozen — Matches the Person 2 Guide Verbatim)

> **Person 1** owns ML/research execution, and the final integrated ML evaluation once your dataset
> lands and he retrains. **Person 2** owns real-time prevention. **Person 3 (you)** own data + systems
> + validation: synthetic dataset, database, dataset/test infrastructure, result ingestion,
> **live-system evaluation**, integration tests, dashboard, final system validation.

**This resolves a real contradiction** between the original scope/work-division docs (which list an
experiment runner and ablation studies as your deliverables) and reality (Person 1 already built and
ran that infrastructure himself across 14 completed phases). Duplicating it would waste time; your
evaluation contribution is real and different in kind.

### 1.1 Two Different Experiments (State This Explicitly in the Report/Viva)

**Person 1's research experiment** (centralized → FL → FedProx → SMOTE → HE → final model, measured
offline) and **the system experiment you and Person 2 run** (raw transaction → real-time features →
model → graph → decision → simulated banking action → cross-bank alert, measured live) test genuinely
different things. His offline evaluation cannot detect a bug in Person 2's real-time feature
reconstruction — only your live-system evaluation (Phase 7) can. Say this explicitly in the final
report; it's what makes your evaluation a real contribution rather than a rehash of his numbers.

---

## 2. Authoritative Source Documents

- `MASTER_PROJECT_STATUS.md` — §4 (datasets used), §7–10 (findings), §14–16 (expectations of you).
- `PERSON3_INTEGRATION_HANDOFF.md` — the model/feature contract in full detail.
- `transaction_schema.md` — the exact schema your dataset must satisfy.

---

## 3. Research Findings You Should Know

- **FedProx, FedPer, Ditto are documented negative/failing results** — frame the report/dashboard
  honestly ("we tested these and here's what we learned"), not as if they're deployed.
- **AUPRC, not ROC-AUC, is the primary metric.**
- **Chronological splits are essential** for any evaluation you run yourself.
- **Reweighted aggregation** trades +7.6pp recall for −0.2pp precision if deployed.
- **The bank-size personalization/fairness tension is a real finding**, not a bug — Person 1's own
  status doc states it "will reappear by construction" under uneven bank partitions (Contract A below).

---

## 4. Frozen Contracts (Read Before Generating Anything)

### Contract A — Exactly 5 Simulated Banks (Frozen Default — Team Can Adjust)

**SBI, HDFC, ICICI, Axis, Kotak.** Chosen at the upper end of the scope's 3–5 range so the cross-bank
alert demo (Bank A → B, C, D, E) has real range to demonstrate. One-line edit if your team prefers
otherwise — nothing else here depends on the specific names, only on a fixed, documented set.

**Deliberately uneven bank sizes, documented, not accidental:** don't split evenly and call it non-IID.
Use a moderate, realistic skew and document the exact ratio and rationale in `GENERATION_NOTES.md`.

### Contract B — Account-to-Bank Ownership (Frozen Invariant)

- Every `account_id` belongs to exactly one `bank_id`, for its entire history — never reassigned.
- `transaction.bank_id` must always equal the sender account's bank (verified: the handoff documents
  this field as *"Sender's issuing bank"* specifically).
- Emit an **`accounts` table/file** (account_id → bank_id) alongside the transaction log — Person 2's
  backend needs this to resolve the receiver's bank, since the schema itself only carries the sender's.

### Contract C — Cross-Bank Transactions Are Required, Not Incidental

Your genuine-transaction generator must include some cross-bank transfers (e.g. SBI account paying an
HDFC merchant) as ordinary behavior, not only inside fraud scenarios — otherwise Person 2's
receiver-bank-lookup logic never gets exercised outside fraud cases.

**Your fan-out fraud scenario must specifically span multiple banks:**
```
SBI Account A
    +--> HDFC Account B
    +--> ICICI Account C
    +--> Axis Account D
    +--> Kotak Account E
```
A same-bank fan-out is a strictly weaker test case — it gives Person 2's Redis cross-bank alerts nothing
to propagate.

**Also include a multi-hop mule chain**, distinct from simple fan-out:
```
Victim --> Mule A (different bank) --> Mule B (different bank again) --> Consolidator
```
Each hop within a short window of the previous, amount roughly conserved hop-to-hop (each hop retains
~80-90% of the incoming amount, as if a commission were skimmed) — matches Person 2's
`mule_chain_min_retention: 0.80` default exactly, so their detector has a genuine positive case to find.

### Contract D — Non-IID Must Cover Multiple Axes, Not Just Size

Vary **per bank**: transaction-type mix, amount distribution, activity frequency, fraud-scenario mix,
and temporal behavior — not just row count. Report the **measured** differences (not just the intended
design) per axis in `GENERATION_NOTES.md`, since intended and measured can diverge.

### Contract E — Scenario-Then-Label Generation (Frozen Implementation Rule)

**Do not label like this:** `label = 1 if amount > 100000 else 0` — a single-feature threshold is
trivially separable and reproduces exactly the defect Person 1 found in the placeholder generator.

**Instead:**
```
1. Generate a behavioral event (e.g. "this account develops a riskier pattern")
2. Assign a fraud scenario to the event (large-amount / odd-hour / rapid-succession /
   new-beneficiary / fan-out / mule-chain)
3. Probabilistically modify the account's behavior per the scenario (with realistic noise/variance,
   not deterministic rules)
4. Generate the actual transaction rows from that modified behavior
5. Label the resulting rows based on the underlying event, never a single observable feature
```
This is also what makes the ≥95% overlap requirement (Contract J) achievable by construction.

### Contract F — Live Evaluation Ground-Truth Protocol (Frozen)

- Keep `evaluation_manifest.csv` (`transaction_id, label`) entirely separate, held aside by you.
- Send Person 2's API only unlabeled fields (`transaction_id`, `timestamp`, `sender_account_id`,
  `receiver_account_id`, `bank_id`, `amount`, `transaction_type`).
- Collect `predictions.csv` (`transaction_id, fraud_probability, risk_score, decision`) from responses.
- Join the two files after the fact, for evaluation only — structurally impossible for a label to leak
  into the serving path.

### Contract G — Live Evaluation History Initialization (Frozen — Tightened)

```
1. Split your dataset chronologically into TRAIN / GAP / TEST periods, mirroring Person 1's own split
   boundary if possible (ask him — see open questions) so the two evaluations are comparable.
2. Replay the TRAIN + GAP period's transactions to populate Person 2's history store as a WARM-UP pass.
   During warm-up: do NOT call the scoring endpoint, do NOT update account balances, do NOT create
   fraud predictions, do NOT trigger decisions, do NOT publish Redis alerts, and do NOT record
   prevention outcomes. Only populate the ML feature-history state (and, if you're also testing graph
   behavior, the persistent graph store) required for inference — nothing else in the pipeline runs.
3. Only then begin scoring the TEST period, one transaction at a time, in chronological order, through
   the real `/transactions/score` endpoint.
4. After each TEST transaction is scored, history updates per Person 2's Contract K/B step 11 before
   the next one is scored.
5. Never preload any TEST-period transaction into history ahead of its own timestamp.
```
"Replay" means *populate state only* — it does not mean "send these through the full backend as if they
were live traffic." Getting this wrong (e.g. accidentally triggering decisions/balances/alerts during
warm-up) would corrupt every downstream evaluation number.

### Contract H — Three-Tier Evaluation Metrics (Frozen, With Binary Mapping)

| Tier | Computed from | Metrics |
|---|---|---|
| **Model quality (ranking)** | `fraud_probability` vs. `label` | AUPRC, ROC-AUC |
| **Threshold quality** | binary predicted-fraud vs. `label` (mapping below) | Confusion matrix, precision, recall, F1, FPR, FNR |
| **Prevention performance** | final `transaction_status` (Person 2's Contract C) vs. `label` | Fraud prevented vs. missed, false blocks/holds/step-ups, ₹ fraud prevented, ₹ legitimate value interrupted |

**Binary predicted-fraud mapping (frozen, required primary metric):**
```
APPROVE                -> predicted_fraud = 0
STEP_UP, HOLD, BLOCK   -> predicted_fraud = 1
```
Chosen because all three non-APPROVE decisions represent the system imposing friction on the customer
due to elevated risk — from a "did we correctly separate risky from safe" standpoint, any intervention
counts as flagging the transaction. **Optionally**, also report a stricter secondary breakdown
(`BLOCK -> 1`, everything else `-> 0`) to separately show how the system's highest-confidence action
performs — but the mapping above is the required, frozen primary Tier 2 metric; don't leave this to
agent discretion.

**Report all three tiers separately, broken down per `bank_id`.** A large gap between Tier 1 (live) and
Person 1's offline AUPRC on the same held-out data usually indicates a Person 2 feature-parity bug, not
a model problem — investigate before reporting a mismatch as a "finding."

### Contract I — "₹ Amount Protected" Formula (Frozen)

```
protected_amount = SUM(amount) WHERE transaction_status == REJECTED
                    AND the rejection originated from a fraud-related decision
                    (BLOCK, or STEP_UP -> denied/expired, or HOLD -> confirm-fraud/hold-timeout)
```
Explicitly excludes `REJECTED_INSUFFICIENT_FUNDS` — a balance failure isn't fraud prevention.

### Contract J — The ≥95% Overlap Requirement, Mathematically Frozen

Use the **Histogram Intersection / Overlap Coefficient**:
```
overlap = Σ min(P_fraud_bin, P_genuine_bin)
```
computed over bins built from the **combined** fraud+genuine distribution, so both classes share the
same bin edges.
- **Hour-of-day:** 24 bins (one per hour — already naturally discrete, no choice to make).
- **Amount:** **20 quantile bins computed from the combined fraud+genuine amount distribution** — not
  fixed-width INR bins. Amount is heavily right-skewed; fixed-width bins would collapse nearly all mass
  into the first bin or two and make the overlap score meaningless regardless of actual realism.
  Quantile bins guarantee roughly equal mass per bin and give a statistic that actually discriminates.
- **Requirement:** overlap ≥ 0.95, computed **separately** for `amount` and hour-of-day.

### Contract K — Reported Live-Evaluation Results Must Use the Retrained Model

Runs against the current **placeholder** model (Section 5) are for plumbing/wiring validation only —
confirming the pipeline runs end-to-end, not that its numbers mean anything. **Any Tier 1/2/3 result
that goes into the final report or dashboard must be tagged with a `model_version` that is not the
placeholder's**, and `experiment_runs.dataset_version`/`model_version` should make this unambiguous
(e.g. tag placeholder-model plumbing runs explicitly as `"placeholder"` so nobody later cites them as
findings by mistake).

---

## 5. THE URGENT DELIVERABLE: The Synthetic Indian Payments Dataset

### 5.1 Why this blocks everyone

Person 1 cannot retrain, cannot finalize the federated model, and cannot run the final integrated
evaluation without this. **This is Phase 1, starting immediately, in parallel with Phase 0's reading.**

### 5.2 Exact schema

| Column | Type | Constraints | Notes |
|---|---|---|---|
| `transaction_id` | string | unique | idempotency key downstream |
| `timestamp` | datetime (tz-naive) | need not be pre-sorted | `pd.read_csv(..., parse_dates=["timestamp"])` |
| `sender_account_id` | string | non-null, stable across history | one fixed `bank_id` for life (Contract B) |
| `receiver_account_id` | string | non-null, `!= sender_account_id` | |
| `bank_id` | string | one of your 5 frozen banks (Contract A) | **sender's** bank only (Contract B) |
| `amount` | float | `> 0` | INR |
| `transaction_type` | string | open set | |
| `label` | int | `0` or `1` | never available at real inference time |

Optional: `fraud_type` (e.g. `mule_chain`, `fan_out`, `rapid_succession`).

### 5.3 Hard requirements (six)

1. **Fraud and genuine distributions must overlap.** Target ≥95% per Contract J's exact formula.
   Achieved by construction if you follow Contract E's scenario-then-label pipeline.
2. **Multi-row fraud events share one `sender_account_id`** within a realistic window; velocity alone
   must **not** be a perfect tell — some genuine accounts should have occasional legitimate rapid
   activity too.
3. **Every `bank_id` and every `transaction_type` must have some fraud representation.**
4. **Fraud prevalence roughly 0.1%–1.5%** — calibrate against Section 6's references.
5. **Include a fraudulent fan-out/mule scenario, spanning multiple banks (Contract C).** No public
   dataset Person 1 audited contains this pattern — yours is the first data this system will ever see
   it in. *(Corrected wording: an earlier draft said "genuine fan-out/mule scenario," which reads
   backwards given "genuine" means non-fraudulent everywhere else in this document — the scenario
   itself is fraud, labeled `1`.)*
6. **Build in temporal drift** over the generation period.

*(Account-bank ownership, cross-bank transfers, and non-IID axes are covered separately in Contracts
A–D since they come from architecture needs, not Person 1's schema audit — kept as a distinct list
rather than inflating this one to eight.)*

### 5.4 Deterministic Reproducibility

`same seed + same generator_version + same config = identical rows`. Store all three in
`GENERATION_NOTES.md` on every generation or regeneration.

### 5.5 Delivery

- `data/raw/synthetic_transactions.csv` + `data/raw/accounts.csv` (Contract B) — tell Person 1 the
  actual paths used.
- Loadable via `pd.read_csv(path, parse_dates=["timestamp"])`.
- `GENERATION_NOTES.md`: generation parameters, seed, generator version, row counts, achieved
  prevalence, bank/type vocabulary, bank size ratios and rationale (Contract A), measured non-IID
  differences per axis (Contract D), and Contract J's overlap statistics.
- **Notify Person 1 the moment this is ready.** Log it prominently in `PROGRESS_LOG.md`.

---

## 6. Reference Datasets (Calibration Only — Not For Direct Retraining)

No public dataset satisfies the exact schema above. Two tiers for calibrating realism.

### 6.1 Tier 1 — Datasets Person 1 already audited (calibration only)

| Dataset | Link | Why it's useful |
|---|---|---|
| IEEE-CIS Fraud Detection | https://www.kaggle.com/competitions/ieee-fraud-detection/data | 590,540 txns, 3.5% fraud. Requires a free Kaggle account and accepting competition rules. |
| Credit Card Fraud Detection (ULB) | https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud | 284,807 txns, 0.172% fraud — extreme imbalance reference. |
| BankSim | https://www.kaggle.com/datasets/ealaxi/banksim1 | 594,643 txns, 1.21% fraud — a bank simulator, closest in spirit. |
| PaySim | https://www.kaggle.com/datasets/ealaxi/paysim1 | 6,362,620 txns, 0.13% fraud, `nameOrig`/`nameDest` fields — closest analogue to your ID design. Known pitfall: `oldbalance`/`newbalance` leak the label — don't reproduce that. |

### 6.2 Tier 2 — India/UPI-specific synthetic datasets (parameter reference only)

| Dataset | Link | What to borrow |
|---|---|---|
| UPI Payment Transactions India | https://www.kaggle.com/datasets/maulikgajera/upi-payment-transactions-india | 20,000 txns, 2,000 users/400 merchants, log-normal amounts capped near ₹1 lakh; multi-signal fraud labeling — a real example of Contract E's approach. |
| UPI Transactions 2024 Dataset | https://www.kaggle.com/datasets/skullagos5246/upi-transactions-2024-dataset | Merchant-category amount distributions, weekend effects. |
| UPI Fraud Detection Dataset | https://www.kaggle.com/datasets/omsshete/upi-fraud-detection-dataset | Device mismatch / repeated small amounts / irregular timing — a checklist of realistic fraud behaviors. |
| Fraud UPI Transaction details | https://www.kaggle.com/datasets/iamravi11/fraud-upi-transaction-details | Independent cross-check on UPI fraud labeling approaches. |

**Recommended approach:** build your own generator rather than reshape a download — your hard
requirements are far easier to guarantee when generating than retrofitting. Cite both tiers in your
methodology write-up.

---

## 7. Repository Structure

```
fraud-intel-framework/
├── src/fraud_ml/...
├── shared/
│   ├── schemas.py
│   └── db_models.py              # YOU author (sync point)
├── data/
│   ├── generators/
│   │   ├── genuine.py
│   │   ├── fraud_scenarios.py     # Contract E
│   │   └── partition.py           # Contracts A, B, D
│   ├── raw/
│   │   ├── synthetic_transactions.csv
│   │   ├── accounts.csv
│   │   └── GENERATION_NOTES.md
│   └── versions/
├── db/
├── evaluation/
│   ├── ingest_person1_results.py
│   ├── live_eval.py                # Contracts F, G, H
│   ├── evaluation_manifest.csv     # Contract F — never sent to the API
│   └── results/
├── dashboard/
├── tests/
├── PROGRESS_LOG.md
```

---

## 8. Environment Setup

`pandas`, `numpy`, `faker` (optional), `sqlalchemy`, `alembic`/`init.sql`, `pytest`, `streamlit`,
`plotly`/`matplotlib`. If repo access exists, also `scikit-learn>=1.9.0` to import Person 1's real
`engineer_features()` for self-validation. `flwr`/`tenseal`/`torch` not needed for your own work.
PostgreSQL via Docker for local dev.

---

## 9. Phased Plan

### P3-Phase 0 — Read Everything, Set Up
Read all three source docs; set up environment; confirm repo access if possible.
**Definition of Done:** You can restate all four Frozen Contracts A–D and all six hard requirements
(§5.3) from memory — six, not eight.

### P3-Phase 1 — The Synthetic Dataset Generator (URGENT)
- `data/generators/genuine.py`: normal transactions **including some cross-bank transfers** (Contract C).
- `data/generators/fraud_scenarios.py`: Contract E's pipeline for large-amount, unusual-hour,
  rapid-succession, new-beneficiary, **cross-bank fan-out**, and **multi-hop mule-chain** scenarios.
- `data/generators/partition.py`: Contract A's bank assignment with documented skew; Contract D's
  non-IID axes.
- **Self-validation:** Contract J's exact overlap formula (≥0.95 for both amount and hour), every
  bank/type has fraud, prevalence in range, cross-bank/mule scenarios structurally present and actually
  crossing bank boundaries, Contract B's invariant holds for every row, measured non-IID gaps per
  Contract D. Run through Person 1's real `engineer_features()` if repo access exists.
- Write `GENERATION_NOTES.md`.
**Definition of Done:** Files exist, pass all self-validation checks, Person 1 is notified — logged
prominently in `PROGRESS_LOG.md`.

### P3-Phase 2 — Shared Database Schema
Author `shared/db_models.py` exactly per Section 11. Cross-check against Person 2's `shared/schemas.py`
before finalizing — their v3 revised the transaction-status vocabulary, make sure yours matches exactly.
**Definition of Done:** Schema matches Section 11 exactly; marked ready in `PROGRESS_LOG.md`.

### P3-Phase 3 — Dataset Versioning
Version regenerations under `data/versions/v{N}/` with their own `GENERATION_NOTES.md`.

### P3-Phase 4 — PostgreSQL Setup & Migrations
Create all tables; seed `accounts` with correct bank ownership (Contract B).

### P3-Phase 5 — Testing Foundation
`tests/unit/test_dataset_generation.py` covering all six hard requirements plus Contracts A–D's
invariants, using Contract J's exact overlap formula (not an ad hoc approximation).

### P3-Phase 6 — Ingest Person 1's Evaluation Results
Inspect his actual `results/*.json` schema before writing ingestion code. Tag ingested runs with
dataset/model version per Contract K's convention.

### P3-Phase 7 — Live-System Evaluation (Your Core Research Contribution)
**Trigger:** Person 2's backend scoring transactions. **Reported results require the retrained model
(Contract K)** — a placeholder-model run is a plumbing check only, explicitly tagged as such, never
reported as a finding.
**Tasks:** Implement Contract F (label separation) and Contract G (tightened warm-up) exactly. Compute
all three Contract H tiers, using the frozen binary mapping, broken down per bank. Compare Tier 1
against Person 1's offline AUPRC on the same held-out data; investigate any large gap as a likely Person
2 feature-parity bug before reporting it as a finding.
**Definition of Done:** A written report covering all three tiers, per-bank breakdowns, an explicit
comparison against Person 1's offline numbers with any discrepancy attributed to a cause, and every
number traceable to a non-placeholder `model_version`.

### P3-Phase 8 — Testing Suite (Integration, E2E, Cross-Component Contracts)
API tests (incl. idempotency, insufficient-funds path). E2E tests for your cross-bank fan-out and
mule-chain scenarios, asserting Contract N's exact target-account outcomes. Explicit seam tests:
`dataset → engineer_features → 13 features` · `feature dict → ModelService → matches direct invocation`
· `API request → correct DB row` · `transactions → graph → cluster` · `cluster → alert → correct target
accounts (Contract N)` · `alert → account HELD` · full scenario end-to-end through the dashboard.

### P3-Phase 9 — Streamlit Dashboard
Tabs: **Model Performance** (AUPRC-led) · **Federated Learning** (if per-round logs exist — ask Person
1) · **Encryption** ("Pending" until Phase 12) · **Live Transactions** · **Decision Distribution**
(APPROVE/STEP_UP/HOLD/BLOCK counts, %, ₹, fraud/genuine breakdown where labeled) · **Prevention Stats**
(Contract I's formula, Contract H Tier 3) · **Cross-Bank Alerts** (timeline + graph viz).
**Definition of Done:** Reflects a transaction scored through Person 2's API within the same demo
session — not a static replay.

### P3-Phase 10 — Full System Integration & Validation
Full demo including cross-bank fan-out and mule-chain scenarios. Re-run Phase 8's suite as the final gate.

### P3-Phase 11 — Documentation Wrap-Up
Consolidate Phase 7's findings, dataset methodology, architecture, and runbook.

### P3-Phase 12 — Post-HE Integration
**Trigger:** Person 1 implements CKKS/TenSEAL. Ingest encryption/decryption/aggregation timing,
communication size, and AUPRC delta; update the Encryption tab; fold into the final report.

---

## 10. Sync Points

| You need from | What | Before you can |
|---|---|---|
| Person 1 | Retrained model confirmation | P3-Phase 7 (reportable results, Contract K) |
| Person 1 | Chronological split boundary | P3-Phase 7 (Contract G) |
| Person 1 | `results/*.json` schema/sample | P3-Phase 6 |
| Person 2 | `shared/schemas.py` field names, and their v3 state vocabulary | P3-Phase 2 |
| Person 2 | Backend scoring transactions | P3-Phase 7 |
| Person 2 | Redis alerts + cross-bank resolution working | P3-Phase 8 |
| **Person 1 needs from you** | Dataset + accounts file (Phase 1) | Everything downstream |
| **Person 2 needs from you** | `shared/db_models.py` (Phase 2) | Their Phase 7 |

---

## 11. Database Schema Reference (Frozen — Matches Person 2 v3 Exactly)

**`accounts`**: `account_id` (PK) · `bank_id` (NOT NULL, Contract B) · `balance` (NUMERIC, CHECK ≥ 0) ·
`status` (`ACTIVE|HELD|FROZEN`) · `created_at` · `updated_at`

**`transactions`**: `transaction_id` (PK, idempotency key) · `timestamp` · `sender_account_id` (FK) ·
`receiver_account_id` (FK) · `bank_id` (must equal sender's bank) · `amount` (CHECK > 0) ·
`transaction_type` · `label` (nullable) · `fraud_type` (nullable) · `status`
(`RECEIVED|SCORED|STEP_UP_PENDING|HELD|COMPLETED|REJECTED|REJECTED_INSUFFICIENT_FUNDS|EXPIRED` — note
`BLOCKED`/`APPROVED` are **not** valid values, per Person 2's Contract C) · `dataset_version` (nullable)
· `created_at` · CHECK `sender_account_id != receiver_account_id`

**`fraud_predictions`**: surrogate PK · `transaction_id` (FK, unique) · `fraud_probability` ·
`risk_score` · `graph_signal` (nullable) · `model_version` · `feature_schema_version` ·
`decision_policy_version` · `graph_policy_version` (nullable) · `feature_snapshot` (JSON) · `created_at`

**`decisions_actions`**: surrogate PK · `transaction_id` (FK) · `decision`
(`APPROVE|STEP_UP|HOLD|BLOCK`) · `action_taken` · `previous_account_status` · `new_account_status` ·
`authorization_result` (nullable) · `timestamp`

**`cross_bank_alerts`**: `alert_id` (PK) · `pattern_type` (`FAN_OUT|FAN_IN|MULE_CHAIN`) · `source_bank`
· `target_banks` (JSON array) · `involved_accounts` (JSON array, per Contract N's rules) · `severity` ·
`trigger_transaction_id` (FK) · `status` · `created_at`

**`reviewer_feedback`**: surrogate PK · `transaction_id` (FK) · `reviewer_decision` · `comment`
(nullable) · `created_at`

**`experiment_runs`**: `run_id` (PK) · `experiment_name` · `dataset_version` · `model_version`
(explicitly `"placeholder"` for plumbing-only runs, per Contract K) · `config` (JSON) · `status`
(`FROZEN|RUNNING|FAILED`) · `created_at`

**`experiment_metrics`**: surrogate PK · `run_id` (FK) · `metric_name` · `metric_value` · **`bank_id`**
(nullable — `NULL` for pooled, a specific bank for a per-bank breakdown; *corrected from `per_bank` in
an earlier draft, which read as if it held a boolean rather than a bank identifier*)

---

## 12. Open Questions to Raise With Person 1

- Do you log per-round FL metrics, or only final numbers per experiment?
- Can you share your `results/*.json` schema or a sample file?
- What's your exact chronological train/test split boundary (Contract G)?
- Does `engineer_features` treat every training row as history for subsequent rows regardless of that
  row's label? (Affects Person 2's Contract K.)
- Does the current transaction count toward its own `sender_txn_count_1h`/`24h` window? (Person 2's
  guide flags a direct contradiction between your two handoff documents on this point.)
- Preference on where we place `data/raw/synthetic_transactions.csv` and `accounts.csv`?
- Will `model_version` encode dataset version + technique in a way `experiment_runs` should anticipate?
