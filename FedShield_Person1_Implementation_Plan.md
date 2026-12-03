# FedShield --- Person 1 Implementation Plan

**Owner:** Person 1 --- GPU / Data Science and Fraud Detection\
**Planning window:** 1 December 2026 -- 8 February 2027 (10 weeks;
adjust to the actual submission deadline)\
**Estimated effort:** 20--26 substantial AI-assisted prompts, plus
normal coding, review, and debugging.

## Your overall mission

Build the data and fraud-detection foundation of FedShield. Person 2
needs your stable dataset, bank partitions, feature definitions, and
shared MLP architecture for federated learning. Person 3 needs your
feature contract, preprocessing rules, sample transactions, and exported
CPU-compatible model for application integration.

The research question your work supports is:

> Can privacy-preserving collaborative learning improve detection of
> emerging fraud patterns at banks with no prior labelled exposure,
> while maintaining detection of known fraud and limiting false alerts?

Your responsibility is to make the experiments credible: prevent
leakage, preserve class imbalance, isolate test data, make the pipeline
reproducible, and report limitations honestly.

## The six stages

1.  Dataset design and generator
2.  Features, fraud labels and validation
3.  Baseline models and MLP
4.  Emerging fraud scenarios
5.  Model tuning and evaluation
6.  Model exports and documentation

The stages are ordered by deliverables but should overlap where useful.
Start designing emerging-fraud scenarios while the baseline model is
being built.

## Team interfaces and shared rules

  -----------------------------------------------------------------------
  Teammate                What they need from you When
  ----------------------- ----------------------- -----------------------
  **Person 2 ---          Schema; bank IDs and    Schema Week 1; sample
  Federated learning and  partitions; split       data Week 2; Dataset V2
  privacy**               manifests; feature list Week 3; model contract
                          and exact order;        Week 4; emerging-fraud
                          preprocessing; labels;  scenarios Week 5
                          bank exposure matrix;   
                          fixed MLP architecture; 
                          local data loaders;     
                          evaluation data and     
                          metric definitions      

  **Person 3 ---          Data dictionary; valid  Schema/sample records
  Application and         sample transactions;    Weeks 1--2; feature
  integration**           feature-computation     contract Week 3;
                          rules; prediction input inference contract Week
                          contract; feature       4; final model Week 8
                          order; preprocessing    
                          artifact; expected      
                          outputs; CPU inference  
                          model; example          
                          predictions and         
                          thresholds              
  -----------------------------------------------------------------------

Shared rules:

-   Maintain one canonical transaction schema and feature list.
-   Document each feature's type, definition, unit, missing-value rule,
    and availability time.
-   Only use information available at transaction-scoring time. No
    future transactions, future labels, or future reviewer decisions.
-   Keep target labels, campaign/scenario identifiers, and
    evaluation-only metadata out of model inputs.
-   Use the same feature order, preprocessing, and MLP architecture for
    every bank's FedAvg client.
-   Version datasets, feature contracts, preprocessing, and model
    architecture.
-   Keep simulated bank transaction records local in federated
    experiments; share only what the experiment explicitly permits.
-   Do not silently change a shared schema or model dimension. Notify
    both teammates and version the contract.

Suggested repository areas you own:

``` text
FedShield/
├── dataset/
│   ├── generator/
│   ├── schemas/
│   ├── documentation/
│   └── versions/
├── ml/
│   ├── preprocessing/
│   ├── features/
│   ├── models/
│   └── evaluation/
├── experiments/
│   ├── centralized/
│   ├── local_bank/
│   └── emerging_fraud/
├── results/
└── docs/
```

------------------------------------------------------------------------

# Stage 1 --- Dataset design and generator

**Timing:** Weeks 1--2 (1--14 December 2026)\
**Estimated prompts:** 5--6

## Aim

Design and implement a reproducible synthetic multi-bank transaction
dataset representing normal customer behaviour, heterogeneous banks,
class imbalance, and different fraud exposure histories. It must support
an experiment testing whether knowledge learned at one bank helps
another bank detect an emerging pattern.

## Goals

-   A written dataset specification and canonical schema.
-   A configurable generator for 3--5 simulated banks.
-   Different customer, transaction, and fraud distributions across
    banks.
-   Fixed-seed reproducibility and saved configuration files.
-   A pilot dataset Persons 2 and 3 can use while you continue improving
    the generator.

## Phases

### Phase 1.1 --- Define research scenarios and dataset requirements

1.  Specify what the dataset must support: cross-bank transfer,
    emerging-pattern detection, known-fraud retention, and false-alert
    control.
2.  Define 3--5 simulated banks with meaningfully different customer and
    transaction profiles.
3.  Decide which fraud patterns each bank has labelled exposure to at
    the start.
4.  Define a time range and transaction volume. Start with a pilot;
    scale toward the provisional 100,000--500,000 range only if
    generation and evaluation remain practical.
5.  Document synthetic assumptions rather than presenting them as real
    banking facts.

**Deliverable:** `dataset_specification.md` with scope, assumptions,
bank profiles, target volume, and intended experiments.

### Phase 1.2 --- Freeze the transaction schema

Define the minimum transaction fields. Candidate fields:

-   `transaction_id`
-   `bank_id`
-   `customer_id` or bank-local pseudonymous account ID
-   `timestamp`
-   `amount`
-   `currency`
-   `sender_account_id`
-   `receiver_account_id`
-   `channel`
-   `merchant_category` or transaction type, if applicable
-   Evaluation-only ground-truth metadata, stored separately from model
    features

Do not assume every field should become a model feature. Document
whether each field is available at scoring time and safe to expose to
the model.

**Deliverable:** versioned schema (for example
`transaction_schema_v1.json`) and data dictionary.

**Handoff to Person 2:** schema, data types, bank-ID convention, and a
small sample dataset for bank clients and data loaders.

**Handoff to Person 3:** schema, field definitions, and 10--20 example
transactions for mock API requests, simulator, and database design.

### Phase 1.3 --- Generate normal transactions and bank heterogeneity

1.  Create customer/account profiles with different normal spending
    ranges and activity patterns.
2.  Generate timestamps, amounts, recipients, channels, and transaction
    frequencies.
3.  Make bank populations heterogeneous; do not make each bank a random
    copy of the same distribution.
4.  Vary normal behaviour across customers, time, and banks.
5.  Inspect distributions using summary statistics and plots.

**Deliverable:** normal-transaction generator and profiling report.

### Phase 1.4 --- Add configurable fraud-pattern generation

Implement configurable mechanisms for the six working behavioural
patterns:

1.  Abnormal spending.
2.  Rapid transaction burst / velocity.
3.  Possible account-takeover indicators represented through
    combinations of behavioural changes.
4.  Fan-out: one account sending to many recipients.
5.  Fan-in: many accounts paying one recipient.
6.  Possible mule-network indicators.

Do not make a pattern identifiable from one trivial field. Include
variation and legitimate hard negatives. Keep generator ground truth as
evaluation metadata; finalize label definitions in Stage 2.

**Deliverable:** fraud scenario generators and configuration files.

### Phase 1.5 --- Reproducibility and quality checks

1.  Add fixed seeds and save generation configurations.
2.  Verify that the same seed/configuration reproduces the same dataset.
3.  Check missing values, duplicate IDs, invalid timestamps, impossible
    amounts, and broken account references.
4.  Make fraud prevalence configurable and preserve class imbalance.
5.  Save a small development sample and a larger versioned dataset.

**Deliverable:** reproducible generator, data-quality checks, and
`dataset_v1` pilot.

## Stage 1 completion gate

-   Persons 2 and 3 review the schema.
-   The generator runs end-to-end from a documented command.
-   The sample dataset is reproducible.
-   Bank profiles and initial fraud exposure assumptions are documented.
-   Evaluation-only metadata is separate from model inputs.

## Team handoff after Stage 1

**Person 2:** schema, sample data, bank IDs, preliminary bank
distributions, generator instructions. They can implement bank clients
and test FedAvg with sample data.

**Person 3:** schema, data dictionary, example records, sample bank IDs.
They can build transaction simulation, request validation, and database
tables without waiting for the final model.

**Both:** announce and temporarily freeze the schema version. Version
and communicate later changes.

------------------------------------------------------------------------

# Stage 2 --- Features, fraud labels and validation

**Timing:** Weeks 2--3 (8--21 December 2026)\
**Estimated prompts:** 3--4

## Aim

Turn generated transactions into a trustworthy ML dataset. Define labels
consistently, build features available at scoring time, and create
leakage-resistant chronological and bank-specific splits.

## Goals

-   Documented fraud-label ontology.
-   Feature pipeline with fixed feature names and order.
-   Separate model features, target labels, and evaluation-only
    metadata.
-   Chronological train/validation/test splits.
-   Bank-specific partitions and exposure matrix.
-   Validation report covering class balance, labels, missingness, and
    leakage checks.

## Phases

### Phase 2.1 --- Define the label ontology

For each of the six patterns, specify:

-   What qualifies as a positive example.
-   What evidence the synthetic generator uses for ground truth.
-   Whether patterns can overlap.
-   How ambiguous examples are handled.
-   Whether the task is binary fraud detection, multi-label pattern
    tagging, or both.

Do not claim that a behavioural signal proves a real-world criminal
explanation. Unusual device or spending behaviour may indicate possible
account takeover, but the model should not claim to know how an account
was compromised.

**Deliverable:** `label_definitions.md` and versioned label mapping.

### Phase 2.2 --- Build time-safe behavioural features

Candidate features:

-   Transaction amount relative to the account's historical baseline.
-   Transaction count over recent time windows.
-   Amount totals over recent time windows.
-   New-beneficiary indicator based only on prior history.
-   Time since the previous transaction.
-   Number of distinct recipients in a recent window.
-   Number of distinct senders to a recipient in a recent window.
-   Local account activity/relationship summaries, if computable without
    future information.

For each feature, document its lookback window, formula, required
history, missing-value behaviour, and availability at inference time.

**Critical:** rolling features must use only transactions earlier than
the scored transaction. Do not use future events, final fraud labels,
campaign IDs, or reviewer outcomes as input features.

**Deliverable:** feature pipeline, `feature_contract_v1.md`, and ordered
feature list.

### Phase 2.3 --- Create bank-specific and chronological splits

1.  Split data by time into training, validation, and held-out test
    periods.
2.  Keep the held-out test set unavailable to training and
    model-selection code.
3.  Preserve each bank's local partition for federated experiments.
4.  Define each bank's labelled fraud-pattern exposure during initial
    training.
5.  Keep emerging-pattern test examples independent from training
    examples; prevent campaign/template leakage.
6.  Save split manifests so all experiments use the same partitions.

**Deliverable:** versioned split manifests and bank exposure matrix.

### Phase 2.4 --- Validate dataset quality and leakage

Check:

-   Class prevalence overall and per bank.
-   Pattern overlap and missing labels.
-   Missing or invalid feature values.
-   Duplicate transactions and inconsistent identifiers.
-   Temporal ordering and rolling-feature correctness.
-   Train/validation/test separation.
-   Evaluation-only fields entering model features.
-   Near-duplicate campaign/template patterns across splits.

**Deliverable:** `dataset_validation_report.md` and clean `dataset_v2`.

## Stage 2 completion gate

-   Every label has a clear definition.
-   Features are time-safe and documented.
-   Exact model feature order is frozen and shared.
-   Chronological and bank-specific splits are reproducible.
-   No evaluation-only field is in the feature matrix.
-   Persons 2 and 3 confirm they can consume the contract.

## Team handoff after Stage 2

**Person 2:** training data per bank, validation data, held-out test
manifests, feature names/order, preprocessing, label mapping, and bank
exposure matrix. This enables local training and federated data loaders.

**Person 3:** inference-time feature definitions, feature order,
missing-value rules, lookback requirements, and sample transactions with
computed features. This enables application-side feature construction.

**Coordination warning:** Person 3 must not independently invent a
different version of a feature. If the app cannot compute a feature from
available history, agree on a practical replacement and version the
contract.

------------------------------------------------------------------------

# Stage 3 --- Baseline models and MLP

**Timing:** Weeks 3--4 (15--28 December 2026)\
**Estimated prompts:** 4--5

## Aim

Establish credible fraud-detection baselines and select one compact MLP
architecture that every bank can train locally and Person 2 can
aggregate using FedAvg.

## Goals

-   Simple baseline results.
-   Local-only model results for individual banks.
-   Centralized reference model, clearly identified as non-private.
-   Stable MLP architecture compatible with federated training.
-   Reproducible preprocessing and training pipeline.
-   Written model contract for Persons 2 and 3.

## Phases

### Phase 3.1 --- Establish simple baselines

Start with:

-   Logistic Regression as an interpretable baseline.
-   Random Forest as a non-linear tree baseline.
-   XGBoost or another gradient-boosted tree model if feasible.

Use the same approved splits. Apply class-imbalance handling only within
training data. Record settings and validation metrics.

**Deliverable:** baseline scripts and initial comparison report.

### Phase 3.2 --- Implement the shared MLP

1.  Build a compact PyTorch MLP suitable for the dataset and available
    GPUs.
2.  Define input dimension, hidden layers, activations,
    dropout/regularization, output shape, and loss.
3.  Keep architecture and parameter naming identical across banks.
4.  Make training accept bank-local data without changing model
    structure.
5.  Verify consistent state-dictionary save/load.

Choose the architecture based on validation results and FL
compatibility, not merely a high training score.

**Deliverable:** MLP code/configuration and tests for save/load and
parameter compatibility.

### Phase 3.3 --- Train local and centralized references

Train:

-   One local model per bank using that bank's training data.
-   One centralized reference using permitted combined training data.
-   The shared MLP under the same feature contract.

The centralized model is a comparison baseline, not a privacy-preserving
deployment method.

**Deliverable:** checkpoints, training logs, and validation metrics.

### Phase 3.4 --- Freeze the federated model contract

Document:

-   Exact feature order and preprocessing.
-   Input/output tensor shapes.
-   MLP architecture and configuration.
-   Loss function and optimizer assumptions.
-   State-dictionary format.
-   Bank-local batch construction.
-   Model versioning.
-   Threshold selection using validation data.

**Deliverable:** `MODEL_CONTRACT_v1.md` and versioned initial MLP
checkpoint.

## Stage 3 completion gate

-   Baselines train and evaluate from documented commands.
-   Local models work for every bank.
-   MLP architecture is identical across clients.
-   Save/load and parameter-shape checks pass.
-   Feature order and preprocessing are frozen for first FL integration.

## Team handoff after Stage 3

**Person 2:** MLP code/configuration, initialization, state-dictionary
example, loss definition, feature order, preprocessing, bank-local data
loaders, and a small test batch. They should be able to run local
training and FedAvg without guessing your architecture.

**Person 3:** inference interface, input feature order, preprocessing
requirements, output interpretation, and example input/output. Provide a
development checkpoint marked provisional until Stage 6.

**Milestone:** by the end of Week 4, the team should have an end-to-end
transaction prediction path using a provisional model, even if encrypted
FL is not ready.

------------------------------------------------------------------------

# Stage 4 --- Emerging fraud scenarios

**Timing:** Weeks 5--7 (29 December 2026 -- 18 January 2027)\
**Estimated prompts:** 3--4

## Aim

Create a controlled experiment where a new fraud pattern appears at one
bank, is confirmed through simulated review, and is evaluated at other
banks that had no prior labelled exposure to it. This supplies the
central research experiment for FedShield.

## Goals

-   Documented emerging-fraud scenario.
-   Bank-by-bank exposure matrix.
-   Separate initial-training, emerging-event, and held-out evaluation
    data.
-   Delayed-label or simulated-review mechanism.
-   Reproducible scenario configurations across seeds.
-   Experiment protocol Person 2 can execute using local and federated
    training.

## Phases

### Phase 4.1 --- Design the emerging-pattern experiment

Choose one pattern or carefully defined combination as the emerging
pattern. Define:

-   Which bank encounters it first.
-   Which banks have no prior labelled exposure.
-   When the pattern appears.
-   How first examples are detected and confirmed.
-   Which examples become eligible for a later training round.
-   Which independent examples remain held out for evaluation.

Recipient banks' initial training data must not contain labelled
examples of the target emerging pattern.

**Deliverable:** `emerging_fraud_protocol.md` and bank exposure matrix.

### Phase 4.2 --- Generate independent emerging examples

1.  Generate the first campaign/pattern at the source bank.
2.  Generate separate examples at recipient banks.
3.  Ensure held-out recipient examples are not duplicates or trivial
    variations of source examples.
4.  Keep campaign/scenario IDs for analysis only, never as model inputs.
5.  Preserve normal transactions and hard negatives around the emerging
    event.

**Deliverable:** emerging-scenario datasets and configurations.

### Phase 4.3 --- Simulate confirmation and delayed labels

1.  A transaction or group is flagged as suspicious.
2.  A simulated reviewer confirms or rejects it using ground-truth
    scenario metadata.
3.  Confirmed examples become eligible for a future training round, not
    retroactively available before confirmation.
4.  Record when labels become available.

Do not let the model use the eventual reviewer decision when scoring the
original transaction.

**Deliverable:** review/label-release simulation and event timeline.

### Phase 4.4 --- Define the evaluation protocol with Person 2

Agree comparisons such as:

-   Recipient bank local-only model before collaboration.
-   Recipient bank model after federated update.
-   Source bank model before/after the event, where useful.
-   Centralized reference, clearly marked non-private.
-   Plain FedAvg and encrypted FedAvg under equivalent conditions.

Define emerging-pattern recall, cross-bank transfer gain, adaptation
delay, and impact on previously known patterns.

**Deliverable:** shared experiment protocol, fixed data manifests, and
metric definitions/scripts.

## Stage 4 completion gate

-   Target pattern is absent from recipient banks' initial labelled
    training data.
-   Source and recipient test examples are independent.
-   Delayed labels are released only after simulated review.
-   Campaign IDs and future information are excluded from features.
-   Person 2 can run the experiment using your configurations and
    manifests.

## Team handoff after Stage 4

**Person 2:** scenario configuration, bank exposure matrix, source-bank
training/update examples, recipient-bank evaluation sets/manifests,
label-release timeline, and comparison protocol. Clarify which data is
allowed in each FL round.

**Person 3:** small scenario replay dataset, event sequence, example
suspicious transactions, and expected reviewer-confirmation workflow for
the app demo.

**Ownership boundary:** Person 2 owns the FL algorithm and encrypted
aggregation. You own data validity, scenario design, split isolation,
and evaluation definitions. Collaborate on interpreting results.

------------------------------------------------------------------------

# Stage 5 --- Model tuning and evaluation

**Timing:** Weeks 8--9 (19 January -- 1 February 2027)\
**Estimated prompts:** 3--4

## Aim

Select final model settings using validation data and evaluate the
complete experiment on held-out data. Determine whether models detect
fraud usefully, whether collaboration transfers emerging-pattern
knowledge, and whether gains create unacceptable false alerts or
forgetting.

## Goals

-   Final settings selected without using test data.
-   Multi-seed results where practical.
-   Overall and per-bank metrics.
-   Per-pattern and emerging-pattern results.
-   False-positive-budget comparisons.
-   Known-pattern retention analysis.
-   Paper-ready tables and plots.

## Phases

### Phase 5.1 --- Tune using validation data only

Tune practical parameters:

-   Learning rate, batch size, epochs, and regularization.
-   Class weights or sampling strategy, if justified.
-   Decision thresholds.
-   Feature/model configuration, if changes are still permitted.

Do not select settings using held-out test results. Record tuning
decisions and validation criteria.

**Deliverable:** final configuration files and tuning log.

### Phase 5.2 --- Run the comparison matrix

Coordinate results for:

-   Logistic Regression.
-   Tree-based baseline, if retained.
-   Local-only MLP per bank.
-   Centralized MLP reference.
-   FedAvg MLP.
-   CKKS-protected FedAvg, evaluated by Person 2.
-   Any proposed extension only if literature review and implementation
    justify it.

Keep splits, architecture, and conditions consistent wherever
comparisons require it.

**Deliverable:** consolidated experiment table and logs.

### Phase 5.3 --- Report metrics beyond accuracy

Prioritize:

-   Average Precision.
-   Recall at a fixed false-positive rate.
-   Precision and recall per fraud pattern.
-   Macro F1 where appropriate.
-   Emerging-pattern recall at recipient banks.
-   Cross-bank transfer gain versus local-only models.
-   Adaptation delay after confirmation.
-   Previously known pattern performance after collaboration.
-   Worst-bank performance and variation across banks.
-   Confusion matrices and precision-recall curves.

Use a clearly stated false-positive budget or operating point. Avoid
choosing thresholds differently across methods in a way that makes
comparisons unfair.

Person 2 reports encryption runtime, communication overhead, and privacy
implementation details. Combine those with your model-performance
analysis.

**Deliverable:** metrics tables, plots, per-bank analysis, and results
narrative.

### Phase 5.4 --- Robustness, ablations, and error analysis

1.  Repeat key experiments with multiple seeds where feasible.
2.  Inspect false positives and false negatives by pattern and bank.
3.  Check whether one bank or easy scenario dominates the average.
4.  Evaluate removing/changing important feature groups.
5.  Check whether collaboration improves emerging fraud but harms
    known-fraud detection.
6.  Record negative or inconclusive results honestly.

**Deliverable:** ablation/error-analysis report and final evaluation
package.

## Stage 5 completion gate

-   Test data has not been used for tuning.
-   Results are reproducible from saved configurations and manifests.
-   Metrics include false-alert behaviour and per-pattern performance.
-   Local-only and federated comparisons use consistent conditions.
-   Paper claims match measured results, including negative findings.

## Team handoff after Stage 5

**Person 2:** final data manifests, metric implementations,
per-bank/per-pattern tables, and data-quality issues. Obtain final FL
model versions, aggregation logs, and encryption overhead results from
Person 2 for combined analysis.

**Person 3:** selected model version, threshold/operating point, pattern
labels, supported explanations, and regression test set for app
validation.

**Whole team:** paper-ready tables/plots, key findings, and limitations.
Do not claim real-world banking effectiveness from synthetic experiments
alone.

------------------------------------------------------------------------

# Stage 6 --- Model exports and documentation

**Timing:** Weeks 8--10 (19 January -- 8 February 2027)\
**Estimated prompts:** 2--3

## Aim

Package the final model and data-science pipeline so Person 3 can run
inference, Person 2 can reproduce federated training, and the paper/demo
can be audited.

## Goals

-   Versioned model checkpoints and inference artifacts.
-   Versioned preprocessing and feature-contract artifacts.
-   Clean CPU inference path.
-   Reproducibility guide for dataset generation and training.
-   Final data-science documentation and paper contribution.
-   Handoff checklist accepted by Persons 2 and 3.

## Phases

### Phase 6.1 --- Export the final inference package

Export together:

-   Final selected model weights.
-   Model architecture/configuration.
-   Preprocessing object or exact preprocessing parameters.
-   Ordered feature list.
-   Threshold/operating-point configuration.
-   Label and pattern mapping.
-   Model and dataset version metadata.

Test loading and prediction on CPU even if training used a GPU.

**Deliverable:** versioned inference package, e.g. `fraud_model_v1/`.

### Phase 6.2 --- Validate the integration contract

With Person 3, verify:

1.  The application constructs features in the same order as training.
2.  Missing-value handling and scaling match training.
3.  The model returns the expected score and output shape.
4.  Thresholds and pattern labels are interpreted consistently.
5.  CPU predictions match reference predictions within agreed numerical
    tolerance.
6.  Invalid/incomplete inputs fail safely and clearly.

**Deliverable:** integration test results and signed-off model/API
contract.

### Phase 6.3 --- Document reproducibility

Document:

-   Environment and dependency installation.
-   Dataset generation from seed/configuration.
-   Rebuilding features and splits.
-   Training baselines and MLP.
-   Running evaluation.
-   Loading the inference model.
-   Reproducing key plots/tables.
-   Dataset limitations and threats to validity.

Do not commit private keys, credentials, or unnecessarily large raw
datasets/checkpoints to the source repository. Agree artifact storage
with the team.

**Deliverable:** `PERSON1_README.md`, experiment commands, environment
file, and artifact manifest.

### Phase 6.4 --- Complete your paper contribution

Prepare:

-   Dataset design and synthetic generation methodology.
-   Fraud labels and feature engineering.
-   Baseline and MLP methodology.
-   Emerging-fraud scenario design.
-   Model evaluation and error analysis.
-   Synthetic-data limitations and threats to validity.

Review the complete paper to ensure dataset, model, and result
descriptions agree with Persons 2 and 3.

**Deliverable:** paper-ready sections, figures, tables, and checked
references.

## Stage 6 completion gate

-   Person 3 can load and use the final CPU inference artifact.
-   Person 2 can reproduce the agreed local-training setup.
-   Model, preprocessing, and feature order are versioned together.
-   Key experiments can be rerun from documented commands.
-   Final paper claims are supported by saved results.

## Team handoff after Stage 6

**Person 2:** final dataset release, split manifests, feature contract,
model architecture/configuration, training/evaluation scripts, and
reproducibility instructions.

**Person 3:** final CPU inference artifact, preprocessing, feature
order, thresholds, pattern mapping, sample requests/responses, and
regression tests.

**Both:** artifact manifest, version numbers, known limitations, and
short handoff/demo walkthrough.

------------------------------------------------------------------------

## 3. Ten-week execution calendar

Stages overlap deliberately so teammates are not blocked waiting for
every stage to finish.

  --------------------------------------------------------------------------------
  Week              Dates             Your main work         Required handoff /
                                                             milestone
  ----------------- ----------------- ---------------------- ---------------------
  **1**             1--7 Dec          Research scenarios;    Schema draft and
                                      bank profiles; schema; sample records to
                                      inspect old data/code  Persons 2 and 3

  **2**             8--14 Dec         Normal transaction     Dataset pilot and
                                      generator; initial     generator
                                      fraud generators;      instructions to
                                      reproducibility        Person 2; mock
                                                             transactions to
                                                             Person 3

  **3**             15--21 Dec        Labels/features;       Dataset V2, feature
                                      chronological splits;  contract, bank
                                      validation; first      partitions and
                                      baselines              exposure matrix

  **4**             22--28 Dec        MLP; local/centralized Model
                                      baselines; freeze      contract/checkpoint
                                      architecture           to Person 2;
                                                             inference contract to
                                                             Person 3

  **5**             29 Dec--4 Jan     Emerging-fraud         Scenario
                                      scenarios;             configuration and
                                      source/recipient bank  manifests to Person
                                      cases; delayed labels  2; replay examples to
                                                             Person 3

  **6**             5--11 Jan         Rare-pattern           Frozen feature/model
                                      behaviour; model error contract; resolve
                                      checks; support MLP    data issues before
                                      experiments            encrypted FL
                                                             evaluation

  **7**             12--18 Jan        Emerging-fraud test    Complete
                                      protocol; cross-bank   emerging-fraud
                                      evaluation             dataset and
                                      coordination           evaluation protocol

  **8**             19--25 Jan        Validation tuning;     Candidate final model
                                      initial final          and regression data
                                      evaluation; candidate  to Person 3
                                      inference export       

  **9**             26 Jan--1 Feb     Multi-seed evaluation; Final results package
                                      per-bank/per-pattern   and paper-ready
                                      metrics;               tables
                                      plots/ablations        

  **10**            2--8 Feb          Final exports,         Final model/data
                                      documentation, paper   artifacts and
                                      sections, demo/viva    complete Person 1
                                                             handoff
  --------------------------------------------------------------------------------

------------------------------------------------------------------------

## 4. Personal completion checklist

*(Status synced post-Stage 6 complete system audit: `[x]` = verified complete & tested by Person 1; `[ ]` = external teammate milestone awaiting Person 2 / Person 3 acceptance.)*

### Stage 1 --- Dataset design and generator

-   [x] Dataset specification approved.
-   [x] Transaction schema and data dictionary versioned.
-   [x] 3--5 bank profiles configured.
-   [x] Normal transaction generator implemented.
-   [x] Six fraud-pattern generators implemented or explicitly scoped.
-   [x] Fixed-seed reproducibility verified.
-   [x] Pilot dataset shared with Persons 2 and 3.

### Stage 2 --- Features, fraud labels and validation

-   [x] Label ontology documented.
-   [x] Feature definitions and lookback windows documented.
-   [x] Feature pipeline is time-safe.
-   [x] Target labels/evaluation metadata excluded from features.
-   [x] Chronological splits and bank partitions created.
-   [x] Bank exposure matrix created.
-   [x] Dataset validation report completed.
-   [x] Feature contract approved by Persons 2 and 3.

### Stage 3 --- Baseline models and MLP

-   [x] Logistic Regression baseline trained.
-   [x] Tree-based baseline trained, if feasible.
-   [x] Local-only bank models trained.
-   [x] Centralized reference trained.
-   [x] Shared MLP implemented and tested.
-   [x] MLP state-dictionary compatibility verified.
-   [x] Model contract delivered to Person 2.
-   [x] Provisional inference contract delivered to Person 3.

### Stage 4 --- Emerging fraud scenarios

-   [x] Emerging-pattern protocol documented.
-   [x] Recipient banks have no initial labelled exposure to target
    pattern.
-   [x] Source and recipient examples are independent.
-   [x] Delayed-label simulation implemented.
-   [x] Scenario IDs excluded from model inputs.
-   [x] Person 2 can run the experiment.
-   [x] Person 3 has scenario replay examples.

### Stage 5 --- Model tuning and evaluation

-   [x] Settings and thresholds selected using validation data only.
-   [x] Held-out test set untouched during tuning.
-   [x] Average Precision reported.
-   [x] Recall at fixed false-positive rate reported.
-   [x] Per-bank and per-pattern results reported.
-   [x] Emerging-pattern transfer gain measured.
-   [x] Known-pattern retention/forgetting checked.
-   [x] Multiple seeds and error analysis completed where feasible.
-   [x] Final tables, plots, and limitations prepared.

### Stage 6 --- Model exports and documentation

-   [x] Final model and preprocessing exported together.
-   [x] CPU inference tested.
-   [x] Feature order and threshold configuration versioned.
-   [x] Person 3 integration tests pass *(Person 1 CPU `FedShieldInferenceService` 6/6 checks & regression fixtures pass; Person 3 FastAPI/SQLite/Graph/Alerts/Dashboard/Live-Eval/E2E suites verified cleanly via `pytest tests/unit/ tests/integration/ -v`)*.
-   [x] Person 2 can reproduce local-training setup.
-   [x] Dataset/model reproduction instructions completed.
-   [x] Paper sections and figures delivered *(updated with Stage 8 Person 3 live benchmarks & Person 2 BFV/CKKS/EVAL999 findings in `docs/PAPER_PERSON1_SECTIONS.md` and `docs/PERSON3_SYSTEM_REPORT.md`)*.
-   [ ] Final handoff accepted by both teammates *(Person 1 + Person 3 CPU deliverables complete; Person 2 offline formal `bfv-signed-limb-v1` proof has `compatible_with_june_cli=false` and live Flower/TenSEAL remains excluded from CPU `.venv`)*.

------------------------------------------------------------------------

## 5. Coordination protocol

### Weekly meeting

Hold one 45-minute team meeting:

1.  10 minutes --- each person reports completed work and evidence.
2.  10 minutes --- demonstrate working code or results.
3.  10 minutes --- review upcoming handoffs and dependencies.
4.  10 minutes --- resolve blockers and contract changes.
5.  5 minutes --- confirm owners and deadlines.

### Daily asynchronous update

Post:

``` text
Completed:
Working on:
Blocked by:
Next:
Handoff required:
```

### Handoff message template

Whenever you give a deliverable to Person 2 or Person 3, include:

``` text
Deliverable:
Version:
Location in repository:
How to run/use it:
Expected input:
Expected output:
Known limitations:
What I need you to verify:
```

### Change-control rule

If you change a schema field, feature definition/order, label meaning,
data split, or MLP architecture:

1.  Explain why the change is necessary.
2.  Update the versioned contract.
3.  Notify affected teammates before merging.
4.  Provide a migration note or compatibility adapter.
5.  Rerun relevant tests.

------------------------------------------------------------------------

## 6. Risks and mitigation

  -----------------------------------------------------------------------
  Risk                    Why it matters          Mitigation
  ----------------------- ----------------------- -----------------------
  Synthetic data is too   Inflated metrics weaken Add variation, hard
  easy                    the research            negatives,
                                                  heterogeneous banks,
                                                  and independent test
                                                  scenarios

  Data leakage            Model may learn future  Time-safe features,
                          information or scenario strict split manifests,
                          IDs                     leakage tests

  Late schema changes     Person 2's loaders and  Freeze and version
                          Person 3's API can      contracts early
                          break                   

  Very rare fraud classes Accuracy may look high  Report Average
                          while fraud recall is   Precision and recall at
                          poor                    fixed false-positive
                                                  rates

  Emerging examples are   Transfer results may be Separate
  duplicates              artificially inflated   campaigns/templates
                                                  across training and
                                                  held-out evaluation

  MLP changes after FL    Parameters may no       Freeze architecture
  integration             longer aggregate        before main FL
                                                  experiments

  Test data used for      Final results become    Use validation data for
  tuning                  biased                  model selection

  Model cannot run in the Integration is blocked  Test CPU inference and
  app                                             export preprocessing
                                                  early

  Too many model variants Time is wasted on       Keep Logistic
                          unfinished comparisons  Regression, one tree
                                                  baseline, and one
                                                  shared MLP as the core
                                                  set
  -----------------------------------------------------------------------

------------------------------------------------------------------------

## 7. Scope-control decisions

-   Treat the six patterns as the working dataset taxonomy, but
    prioritize patterns needed for the emerging-fraud experiment.
-   Keep graph-based modelling optional; do not let it delay the tabular
    pipeline.
-   Avoid adding many deep-learning architectures. One stable
    federated-compatible MLP is more useful than several incompatible
    models.
-   Do not claim the synthetic dataset represents actual Indian banking
    fraud.
-   Do not claim a new aggregation algorithm unless Person 2's
    literature review establishes a defensible gap and experiments
    support it.
-   Never use test results to select features, thresholds, or
    hyperparameters.
-   Prefer a complete reproducible experiment over a large collection of
    unfinished features.

## 8. Final definition of success for Person 1

Your work is complete when another teammate can, without relying on
undocumented explanations from you:

1.  Generate the same multi-bank dataset from a saved configuration and
    seed.
2.  Rebuild the same time-safe features and bank-specific splits.
3.  Train the agreed local MLP with the exact architecture Person 2 uses
    for federated learning.
4.  Reproduce the emerging-fraud experiment using the documented
    exposure matrix and label-release timeline.
5.  Reproduce reported metrics and plots.
6.  Load the final model on CPU with the exact preprocessing and feature
    order used during training.

**Your most important contribution is not simply a model with a high
score. It is a reliable experimental foundation that lets the team test
the FedShield research question without data leakage, inconsistent
features, or irreproducible results.**
