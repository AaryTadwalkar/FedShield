# Person 2 Implementation Guide (v3) — Real-Time Fraud Prevention & Backend
### Privacy-Preserving Collaborative Fraud Intelligence Framework — Group 13

**v3 changelog:** v2 froze most seams correctly but left five real gaps: (1) Phase 4's endpoint
description referenced graph analysis before Phase 8 builds it, with no stated interim behavior; (2) the
processing order didn't say whether the *current* transaction participates in graph detection, which
matters because without it the system can only ever catch a fan-out one transaction too late; (3) HOLD
had no defined resolution or timeout, unlike STEP_UP; (4) decision names, transaction status, and
account status were partially conflated (e.g. "BLOCKED" used as both a decision-adjacent word and a
transaction status); (5) Redis alert target-account selection was described conceptually but not frozen
per pattern type. All five are fixed below via updated/new contracts. Verified against the scope doc
directly: it explicitly pairs a blocked transaction with `Account = HELD/FROZEN`, which is what Contract
C's account-status rules are built around.

---

## 0. How to Use This Guide (Every Session)

Feed an agent, in order: this file → the three source docs in Section 2 → `PROGRESS_LOG.md` → only the
current phase's spec. One phase per session. At session end: run that phase's tests, append to
`PROGRESS_LOG.md`, commit, **stop**.

**Read Section 4 (Frozen Contracts) before Phase 0.** It answers exactly the questions an agent would
otherwise have to invent answers to mid-phase.

---

## 1. Ownership Statement (Frozen)

> **Person 1** owns ML/research execution: dataset adaptation, feature engineering, centralized models,
> FL (FedAvg — FedProx/FedPer/Ditto are tested and rejected), SMOTE/class-weight experiments, HE/CKKS,
> model selection, final global model, model export, and the final integrated ML evaluation.
> **Person 2 (you)** own real-time prevention: FastAPI, real-time feature computation, `ModelService`
> integration, risk scoring, decision engine, mock bank, NetworkX, Redis pub/sub, cross-bank alerts,
> human review API.
> **Person 3** owns data + systems + validation: synthetic dataset, database, dataset/test
> infrastructure, result ingestion, live-system evaluation, integration tests, dashboard, final
> system validation.

### 1.1 Two Different Experiments (State This Explicitly in the Report/Viva)

Worth making explicit rather than leaving implicit: **Person 1's research experiment** (centralized →
FL → FedProx → SMOTE → HE → final model, measured offline on held-out data) and **the system experiment
you and Person 3 run** (raw transaction → real-time features → model → graph → decision → simulated
banking action → cross-bank alert, measured live) are not the same experiment and don't test the same
thing. Person 1's offline evaluation cannot detect a bug in your real-time feature reconstruction — only
Person 3's live-system evaluation (their Phase 7) can. That's precisely why it's a genuine, non-redundant
contribution rather than a rehash of his numbers, and it's worth saying so plainly in the final report.

---

## 2. Your Role, Recapped

You own **the path a single transaction takes**. Integration point (stable):
```python
ModelService.load().score(transaction_features: dict) -> {
    "fraud_probability": float,
    "risk_score": float,
    "model_version": str,
}
```
**Hard rule: never import or inspect the model's internal estimator type anywhere in your code.** Use
only `ModelService.load()` / `.score()` — the final model type (RF today, possibly federated MLP/LR
later) is explicitly undecided.

---

## 3. Authoritative Source Documents

- `MASTER_PROJECT_STATUS.md` — Person 1's full status.
- `PERSON3_INTEGRATION_HANDOFF.md` — the model contract in full detail.
- `transaction_schema.md` — the raw transaction schema Person 3's dataset will use.

---

## 4. Frozen Contracts (Read Before Coding Anything)

### Contract A — Bank Ownership & Cross-Bank Resolution

`bank_id` in the transaction schema is verified (directly from the handoff: *"Sender's issuing bank"*)
to be **the sender's bank only** — there is no receiver-bank field, and none should be added to the ML
feature vector.
- **The `accounts` table (Person 3's schema) is the single source of truth for bank ownership.**
- **Invariant:** every `account_id` belongs to exactly one `bank_id`, for its entire lifetime.
- **Invariant:** `transaction.bank_id` must always equal `accounts[sender_account_id].bank_id`. Reject
  on ingest if they disagree.
- **Derive the receiver's bank at the backend layer only:**
  ```python
  receiver_bank_id = accounts_repo.get(receiver_account_id).bank_id
  ```

### Contract B — Transaction Processing Order (Causality, Frozen — Revised)

```
1. Receive raw transaction
2. Validate (schema + Contract A's bank_id invariant)
3. Read existing ML feature history for sender_account_id and receiver_account_id
   (the CURRENT transaction is NOT yet in the ML feature history store at this point)
4. Compute the 13 features from history + the current transaction's own fields (§5.4 for exact rules)
5. ModelService.score() -> fraud_probability
6. Graph analysis -> graph_signal:
     - the CURRENT transaction IS included as a temporary candidate edge in the graph for this
       detection step only — this is what lets the system catch a fan-out on its 3rd/4th leg in real
       time, rather than one transaction too late. It is NOT yet committed to the persistent graph.
     - UNTIL P2-Phase 8 is built, this step is a no-op: graph_signal = 0.0 (see Contract F's sequencing
       note). Phases 4-7 must still call this step and use its (stubbed) return value — don't skip the
       call site, just stub the implementation, so Phase 8 is a drop-in replacement.
7. risk_score = adjust(fraud_probability, graph_signal) (Contract G)
     - until Phase 8: risk_score = fraud_probability exactly, since graph_signal = 0.0
8. decision_engine.decide(risk_score) -> decision (Contract E)
9. Execute simulated action against the mock bank (Contract C, Contract I, Contract M)
10. Persist transaction + prediction + decision (Contract J for what to log)
11. Update the ML feature history store (Contract K: every scored transaction counts, regardless of
    decision) AND separately commit the current transaction to the PERSISTENT graph store (also
    regardless of decision — even a blocked fan-out attempt is meaningful signal for a continuing
    pattern from the same accounts)
12. Publish cross-bank alert if Contract F/N flagged a cross-bank cluster
```

### Contract C — Three Separate State Vocabularies (Frozen — Corrects a Conflation in v2)

v2 used decision-shaped words (`APPROVED`, `BLOCKED`) as transient transaction statuses, which blurred
three genuinely different things. Freeze them as three enums, never used interchangeably:

**Decision** (Contract E's output — a verdict, not a state): `APPROVE | STEP_UP | HOLD | BLOCK`

**Transaction status** (per-transaction lifecycle — a transaction only occupies a status it actually
waits in; `APPROVE` and `BLOCK` resolve synchronously and never need a transient status of their own):
```
RECEIVED -> SCORED -> then, deterministically from the decision:

decision=APPROVE -> [balance check, Contract I] -> COMPLETED | REJECTED_INSUFFICIENT_FUNDS
                     (resolves immediately — APPROVE never sits in an intermediate status)

decision=BLOCK   -> REJECTED
                     (resolves immediately — "BLOCKED" is not a transaction_status value)

decision=STEP_UP -> STEP_UP_PENDING -> POST /transactions/{id}/authorize (Contract L)
                       |-- approved --> [balance check] --> COMPLETED | REJECTED_INSUFFICIENT_FUNDS
                       |-- denied   --> REJECTED
                       \-- timeout  --> EXPIRED --> REJECTED

decision=HOLD    -> HELD -> reviewer action or timeout (Contract M)
                       |-- mark-genuine --> [balance check] --> COMPLETED | REJECTED_INSUFFICIENT_FUNDS
                       |-- confirm-fraud --> REJECTED
                       \-- hold timeout --> REJECTED
```
Valid `transaction_status` values: `RECEIVED, SCORED, STEP_UP_PENDING, HELD, COMPLETED, REJECTED,
REJECTED_INSUFFICIENT_FUNDS, EXPIRED`. Note `BLOCKED` and `APPROVED` are **not** in this list.

**Account status** (per-account current standing — independent of any single transaction; verified
against the scope doc, which explicitly pairs a blocked transaction with `Account = HELD/FROZEN`):
```
decision=BLOCK  -> sender account -> FROZEN (persistent; no auto-unfreeze is built — reactivating a
                    frozen account would need a human admin action, out of scope)
decision=HOLD   -> sender account -> HELD for the duration; reverts to ACTIVE when the hold resolves
                    via mark-genuine or hold-timeout; escalates to FROZEN on confirm-fraud
decision=STEP_UP -> account status unaffected (stays ACTIVE) regardless of outcome — a failed step-up
                    authenticates one transaction, it doesn't by itself indict the account
cross-bank alert (Contract N) -> target accounts -> HELD (precautionary, not FROZEN — an alert is a
                    signal to investigate, not a confirmed block)
```
This is what makes `decision=HOLD`, `transaction_status=HELD`, and `account_status=HELD` all correct
simultaneously without being the same field.

Account status precedence and concurrent holds (Frozen):

## An account can have multiple independent reasons for being HELD, including:
1. a transaction-level HOLD, and
2. a cross-bank alert.

Account status follows this precedence:

    FROZEN > HELD > ACTIVE

FROZEN is terminal for the purposes of this system and always takes precedence.

An account may transition from HELD to ACTIVE only when ALL outstanding
reasons requiring the account to remain HELD have been resolved.

Resolving one HOLD must never clear another independent HOLD or cross-bank
alert.

Therefore:
- resolving a transaction-level HOLD does NOT automatically set the account
  to ACTIVE if another transaction-level HOLD or active cross-bank alert remains.
- resolving/removing a cross-bank alert hold does NOT automatically set the
  account to ACTIVE if another HOLD remains.
- the account becomes ACTIVE only when there are no outstanding HOLD reasons
  and the account is not FROZEN.

### Contract D — Decision Response Schema (Frozen)

```python
class TransactionDecisionOut(BaseModel):
    transaction_id: str
    fraud_probability: float
    risk_score: float
    model_version: str
    risk_level: Literal["LOW", "MEDIUM", "HIGH", "CRITICAL"]
    decision: Literal["APPROVE", "STEP_UP", "HOLD", "BLOCK"]
    transaction_status: str   # Contract C's transaction_status vocabulary
```
```json
{
  "transaction_id": "TX123", "fraud_probability": 0.94, "risk_score": 0.94,
  "model_version": "baseline-v0.1-random_forest", "risk_level": "CRITICAL",
  "decision": "BLOCK", "transaction_status": "REJECTED"
}
```

### Contract E — Decision Thresholds (Frozen)
```
0.00 <= risk_score < 0.40  -> APPROVE / risk_level LOW
0.40 <= risk_score < 0.70  -> STEP_UP / risk_level MEDIUM
0.70 <= risk_score < 0.90  -> HOLD    / risk_level HIGH
0.90 <= risk_score <= 1.00 -> BLOCK   / risk_level CRITICAL
```
These exact boundaries are owned by backend config, not the scope doc's rounded prose. Table-driven
tests must cover every boundary (0.39/0.40/0.69/0.70/0.89/0.90/1.0).

### Contract F — Graph Algorithm Parameters (Frozen Defaults)

**Sequencing note (resolves v2's Phase 4/Phase 8 ambiguity):** Contracts F, G, and N assume the graph
layer (P2-Phase 8) exists. Until then, Contract B's steps 6-7 are no-ops as stated there. Phases 4-7
implement Contract B's full 12-step order with steps 6-7 stubbed — do not pull graph work forward into
those phases, and do not remove the call sites.

```yaml
graph_analysis:
  window_seconds: 300
  min_fanout_receivers: 3
  min_fanin_senders: 3
  amount_sum_tolerance: 0.10
  min_cluster_amount: 10000    # INR
  mule_chain_max_hops: 3
  mule_chain_min_retention: 0.80   # each hop retains >=80% of incoming amount
  graph_weight: 0.3
  hold_timeout_seconds: 300        # see Contract M
```
- **Fan-out:** same `sender_account_id`, ≥ `min_fanout_receivers` distinct receivers, within
  `window_seconds` **including the current candidate transaction (Contract B, step 6)**, total ≥
  `min_cluster_amount`.
- **Fan-in / mule consolidation:** same `receiver_account_id`, ≥ `min_fanin_senders` distinct senders,
  within `window_seconds`, including the current candidate transaction.
- **Cross-bank fan-out:** a fan-out cluster where resolved receiver banks (Contract A) include at least
  one bank different from the sender's.
- **Mule chain:** a directed path victim → intermediary → ... → consolidator, up to
  `mule_chain_max_hops`, each hop within `window_seconds` of the previous, each hop retaining ≥
  `mule_chain_min_retention` of the incoming amount.

### Contract G — Risk Score Adjustment Formula (Frozen)
```python
def adjust_risk(fraud_probability: float, graph_signal: float, graph_weight: float = 0.3) -> float:
    return min(1.0, fraud_probability + graph_weight * graph_signal)
```
`fraud_probability` is always logged unmodified alongside `risk_score`.

### Contract H — Idempotency (Frozen)

`transaction_id` is the idempotency key. Same ID + identical body → return the stored result, don't
reprocess. Same ID + conflicting body → 409.

### Contract I — Balance Handling (Frozen)

Fraud decisioning and balance sufficiency are independent, in this order:
1. Run Contract B to get a `decision`.
2. Only if the transaction reaches an approval point (`APPROVE`, or `STEP_UP`/`HOLD` later resolved
   favorably — Contract C), check `balance >= amount`. Sufficient → deduct, `COMPLETED`. Insufficient →
   `REJECTED_INSUFFICIENT_FUNDS`, a status **distinct** from any fraud-related rejection (don't count
   it toward Person 3's "₹ amount protected").
3. `BLOCK`, and any `HOLD`/`STEP_UP` that resolves unfavorably, never reach the balance check.

### Contract J — Fields to Log on Every Prediction (Frozen)

`fraud_probability`, `risk_score`, `model_version`, `dataset_version`, `feature_schema_version`
(bump when you change feature computation), `decision_policy_version` (bump when Contract E's
thresholds change), `graph_policy_version` (bump when Contract F's parameters change).

### Contract K — Blocked-Transaction History (OPEN — Recommended Default, Confirm With Person 1)

Recommended default: **every transaction that reaches Step 5 of Contract B updates ML feature history,
regardless of the eventual decision** — because Person 1's batch `engineer_features` almost certainly
treats every training row as history for subsequent rows regardless of its own label, and silently
excluding live-blocked attempts would create train/serve skew on exactly your highest-risk transactions.
Balance/ledger state (Contract I) is separate and only reflects executed money movement. **Ask Person 1
directly** whether `engineer_features` special-cases fraud-labeled rows — his answer settles this.

### Contract L — Step-Up Authentication (Frozen, Mock Only)

`POST /transactions/{id}/authorize` accepts `{"approved": true|false}` — a mock decision, not real
OTP/2FA. `true` → balance check (Contract I); `false` → `DENIED` → `REJECTED`. Configurable timeout
(e.g. 60s in a demo context) after which an un-actioned `STEP_UP_PENDING` transaction → `EXPIRED` →
`REJECTED` automatically.

### Contract M — HOLD Resolution (Frozen — Undefined in v2)

```yaml
hold_timeout_seconds: 300   # demo-appropriate default, not modeling a real bank's review SLA
```
- `POST /review/{transaction_id}/mark-genuine`
  → HELD → balance check (Contract I)
  → COMPLETED | REJECTED_INSUFFICIENT_FUNDS
  → resolve this transaction's HOLD reason
  → account status is recomputed using Contract C's account-status precedence
    rule; it becomes ACTIVE only if no other outstanding HOLD reason exists.

- `POST /review/{transaction_id}/confirm-fraud`
  → HELD → REJECTED
  → account status → FROZEN
  → FROZEN takes precedence over all HELD/ACTIVE states.

- No reviewer action within hold_timeout_seconds
  → HELD → REJECTED
  → resolve this transaction's HOLD reason
  → account status is recomputed using Contract C's account-status precedence
    rule; it becomes ACTIVE only if no other outstanding HOLD reason exists.

### Contract N — Cross-Bank Alert Target Accounts (Frozen — Undefined in v2)

- **Cross-bank fan-out:** target accounts = every receiver account in the flagged cluster whose
  resolved bank (Contract A) differs from the sender's bank. Apply account status `HELD` to each.
- **Fan-in / mule consolidation:** target account = the single consolidating receiver account only —
  the distinguishing new information a fan-in alert carries is about the *receiver*, not the senders,
  who are each already subject to their own transaction-level decisions.
- **Mule chain:** target accounts = every downstream intermediary and consolidator account in the
  detected path, **explicitly excluding the original victim account** — the victim is not part of the
  fraud and must never be held as a side effect of detecting it.

-Cross-bank alert holds are independent HOLD reasons.

Applying a cross-bank alert must not overwrite FROZEN status.

Removing/resolving a cross-bank alert must not automatically set the account
to ACTIVE. Account status must be recomputed using Contract C's concurrent
hold rule: FROZEN > HELD > ACTIVE, with ACTIVE permitted only when no other
outstanding HOLD reason remains.
---

## 5. The ModelService Contract (Verified Facts)

### 5.1 Model artifact
```
models_export/
  fraud_model.joblib           (RandomForestClassifier, n_estimators=300, max_depth=12,
                                 class_weight="balanced", random_state=42, n_features_in_=18)
  feature_transformer.joblib   (ColumnTransformer — impute+scale numeric, one-hot categorical)
  metadata.joblib               ({'model_version': ..., 'metrics': {...}})
```
**Required: scikit-learn >= 1.9.0.** For your backend's **runtime container**, you don't need `flwr`,
`tenseal`, `torch`, `xgboost`, or `imbalanced-learn` — keep that image to `numpy`, `pandas`,
`scikit-learn>=1.9.0`, `joblib`, plus your web stack. A shared dev environment with everything installed
is fine too; the point is your service's own dependency declaration shouldn't list packages it never
imports.

```python
import sys; sys.path.insert(0, 'src')
from fraud_ml.models.model_interface import ModelService
service = ModelService.load()
result = service.score(transaction_features)
```
Missing feature key → `ValueError` listing what's missing; §5.4's feature computation must always
supply all 13.

### 5.2 Exact input — FEATURE_COLUMNS

| # | Feature | Type | Definition |
|---|---|---|---|
| 0 | `amount` | float | INR, > 0, pass-through |
| 1 | `amount_zscore_vs_sender_history` | float | z-score vs sender's own **past** amounts; 0.0 if < 3 prior transactions |
| 2 | `hour_sin` | float | `sin(2π·hour/24)` |
| 3 | `hour_cos` | float | `cos(2π·hour/24)` |
| 4 | `dow_sin` | float | `sin(2π·dayofweek/7)` |
| 5 | `dow_cos` | float | `cos(2π·dayofweek/7)` |
| 6 | `sender_txn_count_1h` | int | see §5.4 — causality resolved there |
| 7 | `sender_txn_count_24h` | int | same resolution |
| 8 | `seconds_since_prev_sender_txn` | float | strictly prior; sentinel = 2,592,000 if none |
| 9 | `is_new_beneficiary` | int (0/1) | strictly past |
| 10 | `receiver_fan_in_count_1h` | int | distinct senders, preceding 1h, **excluding current** (verified consistent across both source docs) |
| 11 | `bank_id` | str → one-hot | fitted: `HDFC`, `ICICI`, `SBI` — sender's bank (Contract A) |
| 12 | `transaction_type` | str → one-hot | fitted: `BILL_PAYMENT`, `IMPS`, `MERCHANT_PAYMENT`, `UPI_P2P` |

13 pre-encoding → 18 post-OHE columns. `OneHotEncoder(handle_unknown="ignore")`.

### 5.3 The `risk_score` hook

`risk_score = fraud_probability` today, kept separate specifically so Contract G's adjustment can apply
without changing the interface shape.

### 5.4 The `sender_txn_count_1h`/`24h` Causality Contradiction (Verified)

The handoff says *"Count of sender's transactions in **preceding** 3600s"* (strictly-prior reading);
`transaction_schema.md` explicitly labels the same features' causality as **"past + current."** These
two source documents disagree with each other. **Frozen resolution:**
```python
sender_txn_count_1h = count_prior_transactions(sender_account_id, window=3600) + 1
sender_txn_count_24h = count_prior_transactions(sender_account_id, window=86400) + 1
```
Chosen because `transaction_schema.md` has a dedicated causality column for exactly this purpose, and
"past + current" is the sensible reading for pre-authorization (the current transaction's own existence
is already known at decision time — counting it isn't a future-information leak). **Flag to Person 1
for confirmation** (Section 12) — a one-line change (`+ 1` or not) either way, since Contract B isolates
this into one clearly-bounded step. All other features' causality is verified consistent between both
documents.

### 5.5 Reference examples (numerically unverified)
```python
{
    "amount": 680.50, "amount_zscore_vs_sender_history": 0.0,
    "hour_sin": 0.9659, "hour_cos": -0.2588, "dow_sin": 0.7818, "dow_cos": 0.6235,
    "sender_txn_count_1h": 1, "sender_txn_count_24h": 3,
    "seconds_since_prev_sender_txn": 2592000, "is_new_beneficiary": 1,
    "receiver_fan_in_count_1h": 0, "bank_id": "SBI", "transaction_type": "UPI_P2P",
}
{
    "amount": 150000.0, "amount_zscore_vs_sender_history": 12.5,
    "hour_sin": 0.5, "hour_cos": -0.866, "dow_sin": 0.2225, "dow_cos": 0.9749,
    "sender_txn_count_1h": 4, "sender_txn_count_24h": 6,
    "seconds_since_prev_sender_txn": 30.0, "is_new_beneficiary": 1,
    "receiver_fan_in_count_1h": 3, "bank_id": "ICICI", "transaction_type": "UPI_P2P",
}
```
Use for P2-Phase 0's smoke test only — don't use to sanity-check §5.4's `+1` resolution, since these
examples predate it.

---

## 6. Timeline Awareness & Research Findings

| Item | Status |
|---|---|
| `ModelService` interface shape | STABLE |
| Currently exported model | Placeholder-trained — predictions meaningless; test wiring, not quality |
| `bank_id`/`transaction_type` vocab | Locked to placeholder categories until retrain |
| Final model type | OPEN — Contract at §2 makes this a non-issue for you structurally |
| Homomorphic encryption | NOT IMPLEMENTED |
| Reweighted aggregation | If deployed: recall +7.6pp, precision −0.2pp — thresholds live in config for this reason |

**FedProx, FedPer, and Ditto are documented negative/failing results** — don't build demo narrative
around FedProx being active. **AUPRC, not ROC-AUC, is Person 1's primary metric.** A preliminary smoke
test found `class_weight` improved AUPRC (0.7955 → 0.8172) and SMOTE further (0.8194) — if deployed,
expect a similar recall-favoring shift to the reweighting finding above.

---

## 7. Repository Structure

```
fraud-intel-framework/
├── src/fraud_ml/...
├── shared/
│   ├── schemas.py
│   └── db_models.py             # Person 3 authors, you import (Phase 7 sync point)
├── backend/
│   ├── app/
│   │   ├── main.py
│   │   ├── feature_service.py    # Contract B, §5.4
│   │   ├── model_service_client.py
│   │   ├── decision_engine.py    # Contract E
│   │   ├── mock_bank.py          # Contract C, I, M
│   │   ├── graph_analysis.py     # Contract F, N
│   │   ├── alerts.py             # Redis pub/sub, Contract N
│   │   └── routers/
│   └── tests/
├── PROGRESS_LOG.md
```

---

## 8. Phased Plan

### P2-Phase 0 — Verify the Contract Yourself
Run `ModelService.load()` / `.score()` on §5.5's examples; record actual output in `PROGRESS_LOG.md`.

### P2-Phase 1 — FastAPI Skeleton
`GET /health`; test scaffold.

### P2-Phase 2 — Schemas & Model Service Client
`RawTransactionIn`, internal `ScoreOut`, `TransactionDecisionOut` (Contract D). Loader wrapper tested
against §5.5's examples.

### P2-Phase 3 — Real-Time Feature Computation Service
Implement Contract B's steps 3-4 exactly, including §5.4's `+1` resolution as a single named
config-toggle constant. Redis sorted sets for the 1h/24h windows. Parity-test against Person 1's actual
`engineer_features()` if repo access exists.

### P2-Phase 4 — Decision & Action Engine
`decide(risk_score) -> Decision` per Contract E, config-driven, boundary-tested.


### P2-Phase 5 — Scoring Endpoint (Stubbed Graph)
**Goal:** Wire Contract B's full 12-step order end-to-end, with steps 6-7 stubbed per Contract F's
sequencing note (`graph_signal = 0.0`, `risk_score = fraud_probability`).
**Tasks:**
- `POST /transactions/score`: `RawTransactionIn` → `TransactionDecisionOut` (Contract D), calling the
  Phase-5 decision engine inline (the response contract requires the decision).
- Apply Contract H (idempotency).
- Log per Contract J.
- 422 on invalid input (incl. Contract A mismatch); 503 if model not loaded; 409 on conflicting replay.
**Definition of Done:** Endpoint tested with valid transactions, unrecognized categories, malformed
input, duplicate `transaction_id` (same and conflicting), and a `bank_id` mismatch — and the graph
call-site exists and returns the stub, not a missing step.



### P2-Phase 6 — Mock Banking System
Full state machine (Contract C) and balance handling (Contract I). `POST /transactions/{id}/authorize`
per Contract L. Integration tests walk every branch to its terminal state, including both rejection
flavors.
- Implement concurrent account HOLD handling according to Contract C:
  track independent HOLD reasons so that resolving one HOLD cannot clear
  another. Enforce FROZEN > HELD > ACTIVE precedence.

  **definition of dome:** - Integration tests cover concurrent holds:
  (a) two simultaneous transaction-level HOLDs;
  (b) transaction HOLD + cross-bank alert HOLD;
  (c) resolving one HOLD while another remains;
  (d) FROZEN account receiving/retaining a HOLD;
  (e) account returning to ACTIVE only after all HOLD reasons are resolved.
### P2-Phase 7 — Persistence (Sync Point: Person 3's `shared/db_models.py`)
Replace in-memory storage with SQLAlchemy against the shared schema (Section 11). Persist every
transaction, prediction (with Contract J's fields), decision, and action.

### P2-Phase 8 — NetworkX Graph Analysis (Replaces Phase 4's Stub)
**Goal:** Remove Contract B step 6-7's stub; wire real graph analysis and Contract G.
**Tasks:** Implement fan-out, fan-in, cross-bank fan-out, and (as a follow-up once those are solid)
mule-chain detection exactly per Contract F. Include the current transaction as a candidate edge per
Contract B step 6. Wire `adjust_risk()`; confirm `decision_engine` now consumes the real `risk_score`.
**Definition of Done:** A constructed cross-bank fan-out scenario is flagged and elevates the decision
at the moment the flagging transaction itself arrives (not one transaction later); a normal transaction
is unaffected; `fraud_probability`/`risk_score` both logged, diverging only on flagged transactions.

### P2-Phase 9 — Redis Pub/Sub Cross-Bank Alerts
Publish per Contract N's target-account rules exactly, for each pattern type. Persist to
`cross_bank_alerts`.
**Definition of Done:** Running Phase 8's cross-bank fan-out and a mule-chain scenario each result in
exactly the accounts Contract N specifies being held — no more, no fewer. while preserving any
pre-existing transaction-level HOLDs and FROZEN states..

-- Applying an alert HOLD must use the shared account-status precedence rule
  from Contract C. It must not downgrade FROZEN → HELD or clear an existing
  HOLD reason.
- Alert resolution/removal must recompute account status rather than blindly
  setting ACTIVE.
### P2-Phase 10 — Human Review Endpoints
`POST /review/{transaction_id}/confirm-fraud`, `.../mark-genuine` per Contract M exactly, including the
`hold_timeout_seconds` auto-resolution. Lower priority than the core pipeline, but in-scope. **Do not
build any retraining loop off this feedback** — out of scope, leakage risk.

### P2-Phase 11 — Retrain Checkpoint & Recalibration
Swap model artifact; re-run Phase-0 checks; recalibrate Contract E thresholds if Person 3's live
evaluation suggests it.

---

## 9. Sync Points With Person 3

| You need from Person 3 | Before you can | Their phase |
|---|---|---|
| `shared/db_models.py` (incl. `accounts` for Contract A) | P2-Phase 7 | Their Phase 2 |
| Seeded, bank-tagged `accounts` table | P2-Phase 6/7 testing | Their Phase 2/4 |
| Confirmation dataset delivered to Person 1 | P2-Phase 11 | Their Phase 1 |
| Live-system false positive/negative report | Phase 11 recalibration | Their Phase 7 |

---

## 10. API Endpoint Reference

| Method & Path | Phase | Purpose |
|---|---|---|
| `GET /health` | 1 | Liveness + model/DB status |
| `POST /transactions/score` | 4/5/8 | Full Contract B pipeline (Contract D response) |
| `POST /transactions/{id}/authorize` | 6 | Confirm/deny STEP_UP (Contract L) |
| `GET /accounts/{id}` | 6/7 | Account status |
| `GET /alerts` | 9 | Recent cross-bank alerts |
| `POST /review/{transaction_id}/confirm-fraud` | 10 | Contract M |
| `POST /review/{transaction_id}/mark-genuine` | 10 | Contract M |

---

## 11. Database Schema Reference (Person 3 authors, Phase 2 — Frozen Column List)

**`accounts`**: `account_id` (PK) · `bank_id` (NOT NULL, Contract A) · `balance` (NUMERIC, CHECK ≥ 0) ·
`status` (`ACTIVE|HELD|FROZEN`, Contract C) · `created_at` · `updated_at`

**`transactions`**: `transaction_id` (PK, idempotency key) · `timestamp` · `sender_account_id` (FK) ·
`receiver_account_id` (FK) · `bank_id` (must equal sender's bank) · `amount` (CHECK > 0) ·
`transaction_type` · `label` (nullable, never populated by the live API) · `fraud_type` (nullable) ·
`status` (`RECEIVED|SCORED|STEP_UP_PENDING|HELD|COMPLETED|REJECTED|REJECTED_INSUFFICIENT_FUNDS|EXPIRED`
— Contract C; note `BLOCKED`/`APPROVED` are **not** valid values here) · `dataset_version` (nullable) ·
`created_at` · CHECK `sender_account_id != receiver_account_id`

**`fraud_predictions`**: surrogate PK · `transaction_id` (FK, unique) · `fraud_probability` ·
`risk_score` · `graph_signal` (nullable) · `model_version` · `feature_schema_version` ·
`decision_policy_version` · `graph_policy_version` (nullable) · `feature_snapshot` (JSON) · `created_at`

**`decisions_actions`**: surrogate PK · `transaction_id` (FK) · `decision`
(`APPROVE|STEP_UP|HOLD|BLOCK`) · `action_taken` · `previous_account_status` · `new_account_status` ·
`authorization_result` (nullable) · `timestamp`

**`cross_bank_alerts`**: `alert_id` (PK) · `pattern_type` (`FAN_OUT|FAN_IN|MULE_CHAIN`) · `source_bank`
· `target_banks` (JSON array) · `involved_accounts` (JSON array — per Contract N's exact rules per
pattern type) · `severity` · `trigger_transaction_id` (FK) · `status` · `created_at`

**`reviewer_feedback`**: surrogate PK · `transaction_id` (FK) · `reviewer_decision` · `comment`
(nullable) · `created_at`

---

## 12. Open Questions to Raise With Person 1

- Does `engineer_features` treat every training row as history for subsequent rows regardless of that
  row's own label? (Determines whether Contract K's default is correct.)
- For `sender_txn_count_1h`/`24h`: does the current transaction count toward its own window? We've
  defaulted to yes (§5.4) — please confirm or correct.
- Centralized RF or federated MLP/LR export? Given FedProx/FedPer/Ditto are rejected, a federated
  export would most likely be plain FedAvg.
- Can you regenerate §5.5's examples with verified numeric outputs once retrained?
- Timeline on CKKS/TenSEAL?
- Will the final model use `class_weight` or SMOTE?
- Can `metadata.joblib` include the `dataset_version` it was trained on?

---

## 13. Known Limitations

1. Currently exported model is placeholder-trained.
2. scikit-learn version mismatch will break loading if not on ≥1.9.0.
3. RF cannot be federated — final model type undecided; §2's hard rule makes this a non-issue for you.
4. OHE vocabulary locked to placeholder categories until retrain.
5. Velocity/recency/fan-in features require a live history store — your Phase 3.
6. No homomorphic encryption in the loop yet.
7. Person 1's own test-suite summary has an internal inconsistency (116 total vs. 17+99+14=130) — run
   the suite yourself and record actual results rather than assuming any specific count.
