# Decisions — 2026-12-01

- Independent local clone with separate objects and Git index, branch person2/stage1, no push remote. Upstream AaryTadwalkar/FedShield at 279a65978da233212f22bbafa968fef1c93d6fdc. Existing lab and handoff checkouts remain independently usable.
- Inherit upstream source and tests directly. Compare with the old lab for weighting, per-client diagnostics and seed methodology. The new MLP, scaler, feature order, bank partitions and round loaders are authoritative.
- Use a dedicated Windows CPython 3.11 CPU reference environment. GPU timing and crypto performance are separate later experiments.
- Registry is independently supplied JSON mapping repository-relative forward-slash paths to lowercase SHA-256. Local measurements cannot authenticate a missing original. Contract hashes refer to the pinned Windows checkout bytes. June parquet is excluded even from the development inventory.
- CPU initial fixture tolerance is absolute 1e-6 against rounded 0.709063. Use eval mode, unweighted BCE, 16 positive plus 16 negative examples. Synthetic fixtures only test the harness.

## Phase 2 reference update

- Pin 827a261 on a local reference branch and import relevant source/configuration as a Person 2 checkpoint. Keep all earlier commits and quarantine June results.
- Validate archive bytes against publisher manifests. Accept Git LF normalization for tracked contract files only. CPU fixture tolerance remains 1e-6 against the new six-decimal reference 0.728924. Delay verification accounts for three-decimal hour rounding and whole-second timestamp formatting.
- Treat the Stage 5 source-boost result as an existing validation comparator. It uses oracle source identity and a confirmation indicator. The same-budget withheld-source control remains open.

## Stage 2 experiment design

- Run five Flower clients in process. This is a deterministic arithmetic and orchestration test. The driver can see all simulated data and plaintext updates.
- Freeze the exposed manifest weight schedule for both control arms. Use exposed per-bank thresholds calibrated on May 1-15 and apply them to both arms over May 16-31. The ordinary FedAvg arm uses the same calibration protocol. Full-May per-arm calibration is reported separately for historical comparison.
- Remove confirmed Axis target rows only. Recompute reference class weights from eligible local labels and record differences in total examples and optimizer steps. Small denominators, differing FPR, and exposure-induced training-budget differences limit causal generalization. The same dataset is shared across seeds.

## Stage 3 Phase 1 design and decision

- Adaptive rule uses bank-local binary labels and local ID deltas. For new rows D and previous eligible rows P, excess E = positives(D) - |D| times prevalence(P). Raw weight is 1 + 3 clip(E/16,0,1), with unit weight for empty history. Prior prevalence adjusts for ordinary bank differences, the 16-row scale damps small changes, and the cap limits dominance. Equal aggregation follows when all weights are one. These constants were fixed for the pilot.
- The local eligible-positive delta is a proxy for newly available fraud evidence. The imported simulator models explicit review releases at Axis and ordinary known labels are available on the manifest schedule. A five-bank confirmation feed is required to validate deployment behavior. The adaptive computation uses neither bank identity as an input nor target type, review outcome subtype, future rows or May labels.
- Client contribution is (weight times float64 model vector, weight). Sum each component and divide once. The plaintext driver can see labels, contributions and individual weights. Aggregate-only decryption could conceal individual weights and vectors subject to key custody, side-channel and small-cohort limitations.
- Focal gamma 1 is a single ablation with the same adaptive weights, proximal loss and positive weighting. It emphasizes hard examples. Seed 42 failed the emerging-recall gate for both variants, so neither advanced.
- The step sensitivity pair shares the withheld positive-class weight and batch cap at every Axis round. The random batch cap leaves a difference in processed examples and stochastic batch order. Frozen thresholds and weights come from the original exposed comparator for both arms.

## Independent population protocol, design only

Coordinate with Person 1 to generate independent populations with frozen generator revisions and hashes. Predeclare development and untouched evaluation seeds, rotate the source among banks with different size/prevalence, and vary review and dispute delays around 48/168 hours. Ask Person 1 to support one alternate pattern such as rapid burst if enough independent campaigns exist, using the same eligibility and label availability rules. Extend the review simulator to emit binary confirmation events for every bank, keep campaign and oracle subtype metadata in the evaluator, and verify source/recipient campaign, actor-pair and timestamp isolation before training.

Freeze method, comparator settings, split boundaries, calibration rule, FPR budget and acceptance criteria before opening the independent evaluation partitions. Generate distinct early calibration and late evaluation campaigns. Report macro and worst-bank recall and AP, false positives, known-pattern changes, and both campaign detection and transaction recall. Estimate paired uncertainty by resampling campaigns within banks and reporting variation across independent populations. Treat generator seeds as independent units and repeat optimizer seeds within population. The existing June partition remains outside this phase.

## Stage 3 Phase 2 predeclared settings

Use a two-by-two diagnostic with 4x and 8x oracle weighting, with and without mu .01, at three epochs and otherwise identical settings. Introduce one candidate and one replay ablation, for five new configurations. Incoming-model positive BCE is softplus(-logit). Let excess be the positive part of mean new-positive loss minus mean prior-positive loss. Weight is 1 + 7 min(1, excess times n/(n+8) divided by .35), with weight 1 for empty groups. The shrinkage tempers small groups and the cap matches the largest comparator raw weight. Score before training. Replay replaces at most one sixteenth of each batch and one extra pass over eligible new positives per client epoch. Keep ordinary update steps and class weights fixed. Skip replay in R1. Compare replay in isolation under fixed 8x. Use the exposed 8x early-May thresholds as the common policy. Advance if macro and pooled FPR stay within 2%, emerging recall improves or is within 5 points with at least .01 AP or 3 points known recall improvement, known recall loses at most 3 points, AP loses at most .01, and worst-recipient loss is at most 5 points under calibrated policy. Review common-threshold tradeoffs before advancing.

## Stage 3 Phase 2 decision

Retain the existing 8x source-boosted FedProx comparator. Difficulty weighting failed to transfer at the operating policy. Replay deserves recording as a small FPR and Axis-recall improvement but did not meet the predeclared advancement rule. Keep all comparisons as development evidence on one generated population.

Minimum Person 1 coordination request: parameterize scenario source and target, expose local binary confirmation event IDs and timestamps for all five banks, and apply a common availability gate to every training label. Retain campaign IDs and fraud subtype in evaluator-only metadata. Generate versioned populations from predeclared independent seeds, vary delay parameters, and increase the count of independent campaigns per bank instead of merely adding rows to each campaign. Try rapid burst as an alternate target after verifying campaign support. Supply separate independent development and sealed final populations, hash manifests and campaign-disjoint calibration/evaluation partitions. Freeze scoring, uncertainty and model-selection rules before opening the final population. No request was sent externally.

## Stage 4 Phase 1 predeclared gates and roles

Use CKKS addition only with coefficient bits 60/40/60 and scale 2^40. Compare N=8192 and 16384 under the same arithmetic. Prefer lower setup and encryption time if both pass. No rotation or multiplication keys are distributed. Pack the denominator as the last slot of the ordered logical vector. Synthetic gates are maximum absolute error 1e-6 and relative L2 1e-4. End-to-end gates per round are maximum parameter error 1e-5, relative parameter L2 1e-4, probability maximum error 1e-4 and at most 0.1% May decisions differing under plaintext early-May calibrated thresholds.

The bank client encrypts weighted updates and weights. The coordinator receives the full roster and ciphertexts, and produces one aggregate. The decryption service receives only the aggregate through this protocol and releases the normalized vector. The trusted controller selects policy, creates round inputs and shares the global model. This protocol uses an honest-but-curious coordinator and trusted noncolluding authority. In-process role separation does not enforce process isolation, authenticated identity, ciphertext authenticity or proof of correct aggregation. Aggregate authorization is an internal guard, not a cryptographic capability. Arbitrary chosen-ciphertext queries and collusion are outside scope.

## Stage 4 Phase 1 selection and limitations

Use N=8192 with logical chunks 4096 and 194 for a 4,289-value vector and one denominator. The 160-bit coefficient chain is below the SEAL TC128 limits of 218 bits at 8192 and 438 at 16384. This is a parameter rationale under SEAL defaults, not a security audit. Weighted updates are multiplied before encryption, and decryption divides by the summed encrypted weight. The ciphertext path transports byte-array tensors through Flower and bypasses ordinary plaintext FedAvg aggregation. Full participation is required.

For sample FedAvg the bank derives its count locally and the encrypted FitRes count is a transport placeholder. The controller still sees manifests and partition sizes in the simulation. Source-boost weights are policy inputs derived from the known Axis identity and confirmation-presence flag. This metadata and shared R1 scaling statistics are outside the encrypted update boundary. No secret key leaves the authority role in the protocol or is stored by the experiment. A shared process does not protect against introspection, collusion, malicious clients, adaptive decryption queries or global-model inference. Application exports contain no encryption key material. Independent-population work and genuine bank-local confirmation feeds remain pending Person 1 coordination.

## Stage 4 extended fidelity diagnostic

A fresh key at the original encoding failed the absolute parameter gate for seed 42 boosted R2 (5.48e-5 versus 1e-5), despite zero May decision disagreements. Sample FedAvg passed. Preserve phase2_seed42.json as the failed trace. Apply the same 2^16 encoding gain to both locally weighted numerators and weights to reduce relative approximation error for fractional weights. It cancels on division, preserves the objective, and leaves CKKS parameters and gates fixed. Each encoded coordinate is capped at 1e9 times 2^16, with five clients and a 100-bit data modulus at scale 2^40. This margin is for this fixed roster and coefficient chain.

With gain 2^16, seed 42 boosted reached R8 but missed the parameter gate at 1.0303e-5 with zero decision disagreements. Preserve that trace. Test one final encoding-only adjustment to gain 2^24. Under the scoped five-client bound, each encoded coordinate is at most 1e9 times 2^24 before summation. The approximate aggregate magnitude stays below 2^57, leaving headroom within the roughly 60 bits above the scale. Tolerances remain fixed.

The final 2^24 gain also missed the existing parameter gate. Keep original encoding as default and expose both gains only for reproducing diagnostics. Matching round inputs reduced maximum parameter divergence to 2.98e-8. This supports feedback sensitivity in the training path, without isolating a specific optimizer operation. Do not substitute matched-input evidence for closed-loop parity. Keep the extended gate open and defer further seeds.

## Stage 4 Phase 3 predeclared diagnostic procedure

Seed 42 only. Preserve the archived four draws. Audit float32 reconstruction on the same local vectors along the frozen plaintext trajectory. Use three exploratory fresh keys each for normalized weights at default gain, normalized weights at the existing 2^24 gain, and unnormalized policy integers at 2^24. The last variant cancels the same scalar exactly in real arithmetic and is diagnostic. Separately compute correctly rounded exact integer-weighted rational aggregates in plaintext, then follow that alternative trajectory to detect changes from the frozen binary64 product and sum implementation. Replay the worst archived draw from its saved R2 global input with plaintext feedback, to isolate propagation without drawing favorable keys. Its subsequent ciphertexts and individual vectors were not retained.

Only a correction supported by these diagnostics that preserves the frozen plaintext semantics may enter verification. Freeze that correction first, then require eight consecutive independent fresh keys to pass every round at unchanged gates: absolute parameter error 1e-5, relative L2 1e-4, probability error 1e-4 and at most 0.1% differing late-May decisions under the original thresholds. Record every draw and do not tune on this batch. Matched-input diagnostics do not count toward the eight. Skip verification and further seeds if no eligible correction is established.

To measure follow-on activation and training sensitivity, add matched-input probes at preselected R1->R2 and R7->R8 for each of three fresh exploratory keys per arithmetic variant. Execute all nine draws and both probe rounds without selection or early stopping. Keep the original reconstruction audit results as a separate trace. The added probes remain diagnostic, not the eight-key verification batch.

## Stage 4 Phase 3 decision

Retain the frozen comparator and production path. Better encoding reduced CKKS arithmetic error but did not resolve rounding-boundary instability. Raw integer normalization and correctly rounded rational aggregation are equivalent real-valued policies that can change the frozen finite-precision trajectory. Decision C requires approval before switching protocols or defining a new baseline. The feasibility report ranks alternatives. The diagnostic does not authorize a final holdout or deployment.

## Stage 4B feasibility and gate boundaries

Keep the legacy Flower float64 arithmetic and CKKS paths frozen. The original CKKS gate remains unresolved. Create canonical-rational-f32-v1 as an isolated seed-42 development oracle and bfv-exact-prototype-v1 as a synthetic experiment only. Use universal binary32 lattice units, exact raw positive integer client weights bounded by uint32, a fixed five-client roster and one correctly rounded quotient. Evaluate both requested arms with each model's early-May threshold policy plus a common legacy-threshold sensitivity. Stage 3's improvement targets were for learning interventions. No predictive equivalence margins were approved for replacing the arithmetic baseline. Any proposed baseline acceptance margin applies only to a future approval and evaluation, never retroactively to these traces. The new proposed secure arithmetic gate is exact numerator and denominator recovery and bitwise equality to canonical float32 after every round.

## Stage 4C decision

Retain signed-limb BFV as the verified isolated research path and CRT as an optimization candidate. The final custodian requires the independently recomputed aggregate attestation and a second signature from the pinned model recipient, both bound to the frozen round and ciphertext digest. Local authorization is not organizational isolation or malicious-client protection. No predictive equivalence margin was approved retroactively. Review independent-population predictive gates and the deployment trust model before further work.

## Stage 4D approval

The project owner approved the frozen arithmetic revision margins AP -0.005, emerging recall -0.02, known recall -0.02, worst-recipient recall -0.02 and FPR +0.001, evaluated as fractions per seed and arm. The approved comparator gates are boosted R8 mean recipient FPR <= 0.02, each recipient's boosted R8 known macro recall minus own boosted R4 >= -0.05, and strictly higher canonical boosted R8 macro emerging recall than canonical sample FedAvg. No AP or worst-bank improvement floor is added. These are prospective engineering rules on repeated training seeds evaluated on a shared population. Legacy CKKS remains unresolved.

## Stage 4D decision

All owner-approved gates passed. The canonical baseline and signed-limb BFV are eligible for separately authorized final evaluation. Preserve seed 42 as exploratory and 43/44 as verification training seeds on the shared May population. Record the observed Kotak known-recall and SBI AP regressions without treating them as new acceptance floors. Freeze BFV arithmetic and continue to disclose in-process role assumptions and unresolved historical CKKS parity. No final holdout access is authorized by this checkpoint.

## Stage 4E decision

Freeze `canonical-rational-f32-v1`, `bfv-signed-limb-v1`, their pinned configuration, full-roster authorization and exact parity gates, plus sample FedAvg and the existing 8× FedProx comparator. End encryption experiments at the verified configuration and retain both CKKS implementation and negative results. The Stage 4D acceptance decision concerns baseline revision and shared-May predictive checks. No new independent-population acceptance margins were adopted. Request versioned independent development and separately sealed final population artifacts and approve the final analysis plan before release. Person 3 can review the CPU interface now. A bank-bound threshold adapter and a holdout-independent packaging path are implementation requirements for future approval. The existing Stage 6 bundle is preserved.

## Stage 5A decision

Keep the v1 architecture and single-source raw 8× policy frozen. ATO transfer persisted on both independent generated populations with smaller effects than the historical shared May result, while rapid-burst transfer was strong with limited campaign support. Per-bank known recall/AP and actual false-positive differences warrant a bounded v2 development comparison if separately approved. The compact diagnostic 47-feature proposal would require ledger availability validation, a new model/feature contract and 11 signed-limb batches. The proposed independent-source activation schedule is a distinct unapproved policy. Base sample runs exclude both designated source banks from the recipient metrics. No Stage 5B, v2 selection or access to 999 authorized.

## Stage 5B decision

The owner approved `source-boost8x-per-source-confirmation-v1` for development. The full v1 development matrix is now complete. Preserve the unchanged single-source rule, canonical arithmetic and signed-limb width. The v2_47 candidate numerical fixture passes, and the supplied credit view lacks the decision-time settlement and order required by gate 9. Halt candidate adoption and leave its comparative predictive and secure claims untested. Retain v1 as the development candidate. A corrected contract needs posted/available timestamps and guaranteed observable order, reconciled batch/online processing and regenerated development-only artifacts before any renewed comparison. Preserve the original handoffs and leave population 999 sealed.

## Stage 5B.2 decision

Retain v1. Rev2's materialized disabled columns and nanosecond feature order were reproduced. The supplied runtime fallback can enable latent ledger fields when a schema-valid ledger appears, and the enabled path accepts a later reversal as the earlier transaction state. The pinned optimizer probe also failed its unchanged tolerance. Record the failed prerequisite instead of evaluating the predictive criteria on an invalid candidate. Preserve v1 and both rejected handoffs, with no new feature work, deployment or access to the sealed population.

## Stage 5C decision

Freeze v1 and its learning and cryptographic contracts. The complete EVAL999 independent synthetic learning-procedure campaign supports positive mean gains with qualified detection and bank-level claims. Recommend B. Do not ship an EVAL999-trained model. Use the predetermined DEV101 Axis seed-42 canonical boosted R8 fit for any separately authorized academic demo, with bank-bound calibration. Preserve the original lock, post-access record, frozen settings and all outcomes. The demonstration checkpoint has no independent fixed-model validation from this procedure.

## Stage 5D release decision

Release the Stage 5C development fit for academic handoff with exact bank-bound thresholds and no universal fallback. Provide separately qualified engineered scoring and raw scoring with authenticated sender ownership and strict pre-decision whole-second history. Reject ambiguous equal-time use at the serving boundary while preserving frozen feature semantics. Distinguish model alerts from policy actions. Report compatibility work before application integration and preserve the final learning-procedure and cryptographic limits. Recommendation B.
