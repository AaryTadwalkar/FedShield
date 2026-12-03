# FedShield — Person 2 Implementation Plan

**Owner:** Person 2 — GPU / Federated Learning & Privacy  
**Status:** Proposed v1.0, pending team agreement  
**Reference:** Person 1 handoff at commit `279a65978da233212f22bbafa968fef1c93d6fdc` as recorded by Codex; supplied ZIP inspected selectively.  
**Planning window:** Align with Person 1's 1 December 2026–8 February 2027 plan; actual submission date unconfirmed.  
**Effort:** 15–20 substantial Codex prompts, including the initial investigation; additional corrections only when needed.

## Mission and research question

Build collaborative training, improve transfer of rare emerging fraud knowledge across simulated banks, implement encrypted aggregation, and release a validated CPU-compatible global model. Do not duplicate Person 1's dataset generation or centralized tuning, or Person 3's application.

**Research question:** Can a controlled, rare-pattern-aware federated learning intervention improve detection at banks with no direct labelled exposure to an emerging pattern, compared with ordinary FedAvg, without materially increasing false alerts or forgetting known fraud, and what overhead does encrypted aggregation introduce?

The selling point is collective adaptation under unequal fraud exposure and delayed labels. This is a research hypothesis, not a demonstrated result or verified novel algorithm. A focused literature comparison must precede claims of originality.

## Starting evidence and constraints

- Dataset V2: 105,077 transactions, 1,362 fraud labels, five bank silos, six primary fraud patterns. January–April training, May validation, June final holdout.
- Model contract v1: 33 inputs, 64 and 32 hidden units, binary logit, 4,289 parameters; AdamW, learning rate 0.001, weight decay 0.0001, batch size 256, two local epochs per round, local positive weight capped at 50.
- Recorded pooled MLP AP 0.3570; recall 0.4924 at validation FPR cap 0.02. XGBoost pooled AP 0.4036. These are not independently reproduced.
- Seed 42 mean recipient emerging recall: local-only before 0.1656; FedAvg R4 0.0227; R8 0.0192; source-confirmed pooled reference 0.2928. Three-seed FedAvg R8 0.0256 ± 0.0091. Axis local recall improves from 3/26 to 11/26; global R8 catches 0/26 at Axis. Do not present these as successful transfer.
- Axis has roughly 9.7% sample weight; dilution is a hypothesis, not an isolated causal finding. May contains only 71 ATO rows across all banks, including 26 Axis rows.
- Model is binary, not a six-class classifier. Per-pattern recall is evaluated using held-out labels. Person 3 can display evidence-based multi-pattern indicators; do not present them as model-predicted fraud categories. Any learned multi-label head requires separately agreed scope and versioned contract.
- Source: Person 1 progress log, `docs/handoffs/stage4_handoff_p2_p3.md`, `src/fraud_ml/experiments/run_stage4_protocol.py`, recorded results and Codex investigation. The archive lacks generated data/weights/manifests; no independent training or tests executed in this review.

## Shared rules

One canonical model and feature contract; no silent schema changes. Preserve `mywork` and the separate Person 1 checkout. Use a new branch or separate Person 2 repository based on the agreed upstream snapshot, not a destructive merge. Never commit large data, private keys or unsafe serialized artifacts. Record hashes, package versions, seeds, and commands. Keep June unavailable to development and choose all methods/policies before final evaluation. No leaked labels, future history, campaign IDs or evaluation-only metadata in inputs. Keep simulation controller and evaluation oracle separate from client and coordinator roles. Run deterministic CPU reference first; use GPU only where useful. GPU and CPU runs need not be bitwise identical; define tolerance and investigate discrepancies. Track one progress log and decision log, not redundant documents. Use checkpoints after each stage. Report failures and negative results without concealing them.

## Stage 1 — Handoff and reproducibility (2 prompts after audit)

**Aim:** Establish one reproducible foundation before changing learning algorithms.

### Phases
1. Request frozen Dataset V1/V2, hashes, per-bank parquet partitions and manifests, initial checkpoint, parity batch, scenario schedules, seed-specific round manifests, and exact dependency/environment information. Verify reference transaction SHA-256 `c95366e510e021cc3e0905af902c84a9e7c6c8ec5cf21ad6d2a044ecfe81a24e`. Keep June isolated. Use verified regeneration if original artifacts cannot be obtained; if not identical, establish a new version and baseline explicitly.
2. Create safe working branch/repository, environment lock, test harness and artifact registry. Verify feature order, shape, finite values, round-trip parameter serialization and 32-sample fixture loss (recorded 0.709063). Check exact R4=0 and seed-42 R5–R8 eligible ATO counts 7/16/31/41. Audit primary vs secondary ATO labels and history exposure. Record optimizer and seed semantics from reference runner.

**Gate:** Correct hashes or documented new version, verified round memberships, fixture parity within predeclared tolerance, clean tests, no test-set model evaluation. Until data arrives, implement only synthetic-fixture interfaces.

**Handoff:** Confirm stable contract with Person 1 and inform Person 3 of version and provisional status.

## Stage 2 — Plaintext Flower and causal controls (3 prompts)

**Aim:** Reproduce the existing result and explain the failure before optimizing it.

### Phases
1. Build five logical bank clients and coordinator using a supported pinned Flower API. Match reference initialization, R1 common scaler, manifest-based loaders, optimizer reset, local weights, sample counts, seeds and round schedule. Compare parameters and predictions with the pure PyTorch reference; use deterministic CPU parity then GPU experiments if needed. In-process execution is a simulation, not institutional isolation.
2. Reproduce three seeds (42/43/44), per-bank AP, recall at 2% FPR, per-pattern recall, recipient macro/worst outcomes, payload sizes and latency. Investigate deviations rather than forcing historical values.
3. Add matched R8 withheld-source control: identical ordinary training records, schedule, initialization, policy and optimizer configuration, excluding confirmed source ATO only. Document unavoidable sample count/class-weight differences and run a matched-update-budget sensitivity control to separate exposure from optimization effort. Compare sample-weighted versus uniform aggregation and a small predeclared diagnostic source-weight sweep; oracle source-aware weighting is diagnostic, not a deployable private method. Freeze evaluation rules and research selection criteria before tuning alternatives.

**Gate:** Reference parity or explained discrepancies; positive/negative transfer measured under matched conditions, not R4→R8 alone; known-pattern and per-bank metrics recorded. Thresholds chosen on chronological calibration data disjoint from selection evaluation where feasible; retain original May FPR-cap metric only for historical comparability. If May is too small, use predeclared campaign-disjoint or temporal calibration folds and disclose uncertainty.

## Stage 3 — Improve detection and emerging transfer (4–5 prompts)

**Aim:** Develop one justified improvement rather than another broad FL algorithm survey.

### Phases
1. Coordinate with Person 1's Stage 5 tuning. Inspect training convergence, class-weight effects, feature scaling, label counts, per-pattern errors, source update norms and recipient degradation. Check whether improved centralized and local baselines raise the attainable performance. Freeze any revised architecture as a new contract and rerun all comparison arms.
2. Test a small training/aggregation diagnostic grid (e.g. local epochs and learning rate, uniform weighting, bounded weighting). Keep validation budget equal and record all attempts. Consider FedProx only if drift evidence warrants it.
3. Candidate method: bounded rare-pattern-aware collaboration, using only locally confirmed examples and a predeclared weighting or update mechanism. Start with simple weighting and avoid publishing source-bank rare-event counts; if needed use encrypted weighted numerators and denominators. Compare against uniform and sample-weighted FedAvg, not just weak FedAvg. If weighting fails, consider one limited alternative such as class-prototype transfer, subject to related-work check and privacy analysis. Prototype transfer is optional and introduces additional disclosure risks; it is not automatically novel. No algorithm name or novelty claim until evaluated.
4. Run paired comparisons on seeds 42–44; expand promising method to additional independent generator seeds and one alternative source bank/pattern if feasible. Use campaign-level confidence intervals or resampling, not independent-transaction assumptions. Record AP, recall at fixed FPR, per-pattern counts, worst-bank performance, known-pattern forgetting, adaptation rounds, and false-alert counts. Include a no-exposure control for the chosen method itself.
5. Select using validation-only evidence. If nothing improves robustly, stop at the bounded search budget, investigate with Person 1, and report negative evidence. Do not change the generator merely to inflate scores.

**Gate / provisional targets:** Improvement versus both FedAvg and matched no-exposure control; aim to exceed independent local models and close the gap to source-confirmed pooled reference. Initial stretch target: mean recipient emerging recall >=0.30 at actual FPR <=0.02, then stretch to 0.50 if data supports it. Aim for at least +0.05 absolute recipient recall over strongest eligible federated baseline, known-pattern recall degradation <=0.03 absolute and no material worst-bank degradation; examine campaign-level uncertainty before claiming success. Jointly approve targets before sweeps; these are engineering targets, not guaranteed publication thresholds. Track overall AP and stricter FPR operating points (0.5%, 1%) as secondary outcomes. Final selection must not use June.

## Stage 4 — CKKS encrypted aggregation (3–4 prompts)

**Aim:** Demonstrate privacy-protected aggregation with numerical fidelity to the selected plaintext policy.

### Phases
1. Define threat model: honest-but-curious coordinator, trusted non-colluding decryption authority, authenticated simulated clients, authorized aggregate only. Coordinator receives public context and ciphertexts, never secret key. Authority must not receive individual updates. Document limitations (collusion, malicious parties, small cohorts, global-model leakage, metadata leakage; no DP claim). Keep key material out of logs and Git. Address R1 scaler moments via aggregate-only disclosure or explicitly qualify privacy claim.
2. Implement deterministic weighted-vector fixture; compare two chunks at N=8192 with one at N=16384 using appropriate library-supported secure parameters, not capacity alone. Preweight on client when appropriate; aggregate encrypted numerator and, where required, denominator. Verify chunk/order, finite values, normalization, failure handling and public-only context. Decrypt only approved aggregate. Check actual environment compatibility before selecting parameters. No improvised cryptographic security claims.
3. Integrate encrypted strategy with Flower. Reproduce vanilla FedAvg and selected improved method using identical seeds, manifests and weights with corresponding plaintext comparators. Instrument serialization, setup, encryption, aggregation, decryption, bytes uplink/downlink, CPU/GPU time and memory; distinguish estimated from measured network costs.
4. Verify numerical fidelity: propose relative L2 parameter error <=1e-4 on deterministic fixture, probability and decision agreement checks, no material predictive degradation; set actual tolerance after numerical design and document threshold-near disagreements. Compare end-to-end round traces without expecting exact bitwise agreement. Test rejection of incomplete/incorrect shape/version updates and specify dropout policy (full participation acceptable for scope).

**Gate:** Reproducible encrypted aggregate matching plaintext within agreed tolerance, explicit trust assumptions, no individual decryption path for coordinator, measured overhead and same-schedule predictive comparison. If selected method is incompatible with linear encrypted aggregation, simplify or document plaintext-only research arm rather than falsely claiming it is encrypted.

## Stage 5 — Final evaluation and CPU release (2 prompts)

**Aim:** Produce a defensible final model and a stable inference package.

### Phases
1. Freeze method, hyperparameters, seeds, model/scaler hashes, and global or bank-specific threshold policy before unlocking June. Coordinate one joint final evaluation with Person 1. Evaluate local, pooled, plain FedAvg, improved method and encrypted equivalents; report event counts and uncertainty. Report actual FPR and recall, not a threshold retrospectively optimized on June. Measure simulated prevention with explicit costs and avoid claiming real monetary savings. No tuning on June; a new independent holdout is necessary for subsequent selection.
2. Export `model.pt`, `preprocessor.json`, `model_config.json`, `threshold_config.json`, version and hash manifest, CPU parity fixtures and release notes. Include bank-specific threshold mapping only if agreed with Person 3. Verify CPU inference matches scoring-time causal features and final global model predictions. Send provisional package early for integration, release validated final package after gate. Person 3 must not need GPU, training data or decryption key. Offline replay metadata must never be passed as model input.

**Gate:** One frozen test evaluation, honest complete results, CPU parity, documented fallback and no secret/training artifact dependency. Final model selection based on declared criteria, not demo appearance.

## Stage 6 — Research and handoff (1–2 prompts)

**Aim:** Deliver reproducible evidence, not just a functioning codebase.

Prepare consolidated tables, per-pattern and per-bank plots, paired controls, ablation results, uncertainty, encrypted overhead, and reproducibility commands. Literature review: compare emerging-pattern transfer, class-aware/prototype FL, continual FL, privacy aggregation and fraud-specific evaluation; identify exactly what is new, if anything. Distinguish synthetic findings from real-world claims. Document limits of small rare-event samples, synthetic generator, single source, simulation trust assumptions and imperfect performance. Coordinate paper figures and live replay with Person 1/3. Show actual before/after predictions with model versions and evaluation denominators. Archive unsuccessful experiments. Tag release; provide setup instructions and concise viva explanations.

**Gate:** Reproducible run record, complete handoff, paper-ready figures and limitations, integration tests passed, no unsupported privacy or novelty claims.

## Team responsibilities and dependencies

| Owner | Primary deliverables |
|---|---|
| Person 1 (GPU) | Frozen artifacts; centralized/local tuning; data and feature audits; optional independent generator populations; shared contract approval; joint test evaluation |
| Person 2 (GPU) | Flower clients, reference reproduction, matched controls, learning intervention, CKKS, privacy measurements, global model release, research analysis |
| Person 3 (CPU) | FastAPI/SQLite/dashboard/replay, evidence-based pattern flags, decision policy integration, CPU parity and application testing; no training |

## Calendar and scope control

Indicative sequence within existing ten-week window, not a deadline promise: weeks 1–2 handoff/parity; weeks 2–3 baseline and controls; weeks 3–5 improvement; weeks 4–6 CKKS fixtures/implementation (can overlap); weeks 7–8 freeze/evaluate/release; weeks 9–10 paper and integration. Person 3 starts provisional CPU work in parallel. Do not add Redis, GNNs, full threshold cryptography, autonomous continual learning, six separate classifiers, or broad algorithm sweeps without team approval.

## Prompt budget and workflow

Initial investigation already done (1). Stage 1: 2; Stage 2: 3; Stage 3: 4–5; Stage 4: 3–4; Stage 5: 2; Stage 6: 1–2. Total including investigation: 16–19, with one optional plan review giving about 17–20. Each prompt bundles implementation, tests, debugging, results, progress update and checkpoint. Model choice before every prompt: strongest available coding model for complex FL/CKKS (High reasoning or equivalent), Medium for routine setup/documentation. Actual available model labels depend on Codex UI. Use independent strategic review at each gate, not every minor edit.

## First action

Obtain the artifact bundle and establish Stage 1 workspace safely. Do not start full training until parity and manifest checks pass. Keep `PERSON2_IMPLEMENTATION_PLAN.md`, `PROGRESS_LOG.md`, `DECISION_LOG.md`, and `AGENTS.md` as the minimum living documentation; generate experiment results and final handoff as needed.

## Person 2 checkpoint — 1 December 2026

Approved working direction. Stage 1 Phase 1 workspace established on person2/stage1. The original phase descriptions above are preserved. The current assignment brings environment and harness setup forward. Frozen handoff reconciliation, the full exposure audit and numerical reproduction remain open. See PROGRESS_LOG.md for commands and evidence.

## Stage 1 Phase 2 completion

Reference updated to Person 1 commit 827a261898cec38a339cc0e5c8d8bea8a9dc96e3. The frozen development handoff, CPU fixture and exact round membership passed. Person 1 already selected source_boost8x_fedprox on May and used June for a frozen evaluation. Treat that method as an existing comparator and predeclare the matched withheld-source control before Stage 2. See the progress and decision logs. Stage 2 requires approval.

## Stage 2 checkpoint

Plaintext Flower parity passed against the same-environment reference and the planned three-seed matched control completed. See the progress log for the archived-environment discrepancy and observed effects. Stage 3 requires approval. Prioritize an update-budget sensitivity control and independent campaign evaluation before choosing a research intervention.

## Stage 3 Phase 1 checkpoint

Seed 42 step sensitivity retained the exposure gain. The bounded identity-independent adaptive weighting and focal ablation both missed the transfer gate. No candidate advanced. See DECISION_LOG.md for the derivation, disclosure assumptions and independent-population protocol. Subsequent methods, final evaluation and CKKS require approval.

## Stage 3 Phase 2 checkpoint

The bounded seed-42 factorial diagnostic, difficulty weighting and independent replay test completed. Retain the 8x comparator. Neither candidate advanced. Independent population preparation and CKKS require approval. See DECISION_LOG.md for the Person 1 handoff request.

## Stage 4 Phase 1 checkpoint

Addition-only CKKS arithmetic, public context separation, Flower integration and seed-42 pilot passed the frozen thresholds and fidelity gates. No additional seeds or final selection were started. See the progress log for timing and commands, and the decision log for the protocol boundary.

## Stage 4 extended verification checkpoint

Fresh-key sample FedAvg passed seed 42. Boosted closed-loop reproducibility remains open under the original parameter gate, despite identical May decisions. Matched-input aggregation passed all rounds. Preserve the failed runs and diagnose training feedback before scaling verification or beginning final evaluation.

## Stage 4D checkpoint

Approval b55e9cc. All prospective revision margins and canonical comparator gates passed on both training seeds. Signed-limb BFV returned exact canonical aggregates in all 16 fresh-key trials and 128 rounds. See docs/person2_stage4d_results.md for detailed gates, traces and limitations. Await separately authorized final evaluation. Legacy CKKS verification is still unresolved.

## Stage 4E complete and Stage 5 readiness

The owner accepted Stage 4D and concluded encryption research. [Research freeze and results v1](docs/person2_stage4e_research_freeze_v1.md) records the verified version and evidence boundary. The [independent-population evaluation draft](docs/person2_stage5_evaluation_plan_v1.md) records the missing Person 1 deliverables and prospective approval gates. The [Person 3 CPU draft](docs/person3_cpu_integration_draft_v1.md) covers package contents, bank-bound thresholds and release validation. Stage 5 experiments remain pending the independent handoff and explicit authorization. June stays quarantined. Final model selection, release and application integration remain pending.

## Stage 5A complete within the approved policy

The Person 1 bundle supplied DEV101/DEV102, versioned local feeds and manifests, and external seal metadata for 999. [Design v1](docs/person2_stage5a_development_v1.md) was committed at `461f6bb` before training. [Results](docs/person2_stage5a_results.md) cover 42 completed plaintext runs, 12 blocked multi-source arms and the one exact BFV probe. Recommendation B. Separately authorize any bounded v2 comparison or multi-source policy extension. Stage 5B, final selection and access to 999 remain gated.

## Stage 5B closeout

The approved [comparison and multi-source extension](docs/person2_stage5b_development_v1.md) was frozen at `0dcd7cf`. The v1 matrix is complete (54/54). A single v1 denominator-19 BFV probe passed exactly. The v2_47 CPU model and scaler reproduced, but credit availability and event ordering fail the mandatory observability gate. [Stage 5B results](docs/person2_stage5b_results.md) record all untested gates. The [conditional CPU contract](docs/person3_cpu_v2_47_conditional_v1.md) lists what must change for any future corrected release. Recommendation C. Retain v1 for development. Final evaluation and deployment need separate authorization.

## Stage 5B.2 closeout

The [rev2 design](docs/person2_stage5b2_development_v1.md) was frozen at `c184106` with the existing selection rules. Verified development artifacts, the five disabled-input constants and the original counterexample fixes. The supplied online interface still accepts varying settlement state in its fallback mode, and its status filtering can change historical scores using a later reversal. The pinned CPU one-step fixture also missed tolerance. No rev2 learning arm or BFV experiment started. [Stage 5B.2 results](docs/person2_stage5b2_results.md) recommend retaining frozen v1. No alternative feature cycle or final evaluation was started.

## Stage 5C complete

Selected frozen v1 and committed the full method at `aca1bea` before opening EVAL999. Completed one campaign with 27 plaintext arms and three eight-round BFV verification runs. Mean transfer was positive in all scenarios, with weak Axis ATO absolute recall and bank-level trade-offs. Keep the evidence and qualify claims as in [the final results](docs/person2_stage5c_final_results.md). The preselected DEV101 checkpoint and thresholds are staged and checked. Wait for separate authorization to follow the [Stage 5D release plan](docs/person3_stage5d_cpu_release_plan_v1.md).

## Stage 5D release handoff complete

Packaged the original staged DEV101 Axis seed-42 boosted R8 model, its exact scaler and the five bank thresholds in `models_export/fedshield_v1_dev101_axis_r8_demo_v1.zip`. See the [release record](docs/person2_stage5d_release_record_v1.md), [Person 3 guide](docs/person3_stage5d_integration_v1.md) and [Person 1 research handoff](docs/person1_stage5d_research_handoff_v1.md). Recommendation B. Application integration requires authenticated sender bank identity, qualified features, and separation of model alerts from application policies. No further model development or deployment started.
