# Stage 4D independent training-seed verification plan v1

**Execution status: explicitly approved by the project owner.** This approval and every rule below were recorded before any seed-43 or seed-44 Stage 4D trajectory. Historical seed-42 findings remain exploratory and outside the new predictive acceptance decision.

## Frozen reference and inputs

- Person 2 code baseline is 0233bd9. Person 1 reference is 827a261898cec38a339cc0e5c8d8bea8a9dc96e3. Keep legacy-f64-v0 and legacy-ckks-v0 intact. The legacy CKKS numerical gate remains unresolved.
- Canonical oracle canonical-rational-f32-v1 and secure bfv-signed-limb-v1. Model/feature contracts v1.0.0, 33 inputs and 4,289 float32 words. BFV N=8192, plaintext modulus 16,760,833, coefficient bit sizes 43/43/44/44/44, 16 signed base-2^20 limbs per value and nine fixed batches. Keep TC128, the fixed five-bank roster, independent verification, pinned recipient and one-time release. Runtime is pinned by requirements-person2-win311.lock. Use CPU, one PyTorch thread, deterministic algorithms and existing participant/round seed derivation.
- Sample FedAvg uses eligible row counts, two local epochs, FedProx mu 0. The selected comparator uses the frozen 8x Axis confirmation-gated weighting, three local epochs, FedProx mu .01. Both use AdamW, lr .001, batch size 256, weight decay .0001, local positive-weight cap 50, the existing checkpoint, R1 common scaler, optimizer reset and eligibility for R1–R8.
- Dataset V2 and emerging_ato_v1 use the previously verified registry. Publisher hashes shipped with the archive. The registry and selected SHA-256 identifiers follow. Hash the 46 registered development files before training. Preserve the exact bank order Axis, HDFC, ICICI, Kotak and SBI. Recipient metrics cover the four banks outside Axis.
- Fit training on eligible January–April manifest slices only. Calibrate each arm and round per bank on May 1–15 at the existing 2% FPR cap, then score May 16–31 at those thresholds. Use the legacy arm thresholds as a separately reported shared-threshold sensitivity for its corresponding canonical arm. The own-policy late-May estimates are primary for predictive gates. Secure parity uses fixed canonical early-May thresholds and scores across the shared May scope. June and the final holdout are outside the workflow.

| Artifact | SHA-256 |
|---|---|
| configs/stage5_final_config.json | 853165baa7db5033cf47736c08645e72f22b72bfaa47410bf7b101f98ca36286 |
| configs/model_contract_v1.json | dcb1cb1f09df184592bc4f7b8a470f21d17dc73440d85beff1726719077e65e3 |
| configs/feature_contract_v1.json | 1a40eb40cdbbcca22d898065f30b18a90f7898248d0e7d73012d00870d294698 |
| data/versions/person2_sha256_827a261.json | cfbbef8b46951d845d75514d9874db2e6696df3a398e4483354a845b94c25e56 |
| emerging_ato_v1/round_manifests_seed_43.json | 15376f656dd7884b9a4cdf87a21b570d2dfff48b72328db6583af2b69dee157d |
| emerging_ato_v1/round_manifests_seed_44.json | d6970213a77c6ccb41798f16a428da400e14d50693bccf3da60151abfa9b4f68 |
| models_export/handoff_p2/initial_mlp_v1.pt | eafa333df133f97155905de4828ca4e405cb1d94b595a7a6a7a2876af462d0c9 |
| requirements-person2-win311.lock | 4ba12c262d307db604ac68a2b8a011dc34c0aca5d3b32938e4b70df766d919ce |
| secure_bfv_v1.py | ab718ea5995ac9cee7924c9dc58681982ed98ff931ba815cd0975a57b9363913 |
| canonical_aggregation_v1.py | c8d20a478368eab0a0229d97ea03d6d002b35d3f5f4a2c66a3097a1ef4b32b6d |
| Stage 4C recipient-authenticated protocol.json | 8afced144d6fe3240570fa9fac096368f0902a9da067d80ae9f54ad83955fe60 |
| Stage 4C recipient-authenticated summary.json | 7a77f44eb28e0944b77e33e9f904a31cec889e5a70f7c75612b0a41b7652379d |

## Predictive decision rules

### Recovered comparator requirements

The selected 8x source_boost8x_fedprox row in stage5_final_config.json records **strict_per_bank_and_fpr_pass**. The strict rule implemented in run_stage5_tuning.py and emerging_metrics.py is R8 mean recipient FPR at most .02 and each recipient's R8 known-pattern macro recall at least its own boosted R4 known-pattern macro recall minus .05. Evaluate those two guardrails separately for each canonical boosted seed on the required late-May split. The historical guardrails used full May and rounded edge comparisons to 12 decimals. Stage 4D uses the requested split and unrounded metric comparisons, and will disclose any boundary decision that would differ under the historical edge rounding.

Report R8 boosted-minus-sample contrasts for AP, macro/pooled/worst emerging recall, known recall and FPR. The plan's research gate calls for improvement versus FedAvg and the matched no-exposure control. The project owner approved **strictly positive R8 macro recipient emerging-recall gain over canonical sample FedAvg** as the third mandatory comparator gate for each seed. The prior matched no-exposure control remains separate evidence and is outside the new run matrix. No historical numerical AP-gain floor or worst-bank gain floor was recovered for this retained comparator.

Stage 5's composite score ranked candidates rather than imposing an acceptance minimum. Its mean-only fallback was not the gate the selected comparator passed. Stage 3's 30%/50% recall and +5-point improvement targets are aspirational. Its numerical advancement rules for novelty-aware weighting and replay applied to those experimental alternatives, and do not supersede the historical comparator guardrails. Report those goals only as context.

### Approved baseline-revision gates

For **each seed and each learning arm separately**, calculate R8 canonical minus legacy under each arm's own early-May-calibrated policy. Use raw values in fractions without display rounding. All five must pass. Shared-threshold results are diagnostic. Report individual failures and exact deltas.

| Metric | Required canonical minus legacy |
|---|---:|
| Macro recipient AP | >= -0.005 |
| Macro recipient emerging recall | >= -0.02 |
| Macro recipient known-pattern recall | >= -0.02 |
| Worst-recipient emerging recall | >= -0.02 |
| Macro recipient FPR | <= +0.001 |

The FPR revision margin is additional to the absolute boosted .02 guardrail. The known-pattern revision margin compares arithmetic paths at R8. The .05 historical guardrail compares each boosted recipient with its own R4. All five margins were approved unchanged as prospective engineering non-inferiority margins. They do not establish population equivalence and did not apply to seed 42. No conflict is required by these comparisons because they have different references and apply jointly. Pooled FPR and pooled emerging recall are required descriptive metrics. The legacy comparator selection used macro FPR for its gate.

## Execution and exact secure acceptance

1. After explicit approval is committed, run legacy and canonical plaintext sample and boosted arms for both seeds, eight rounds each. Preserve per-bank and per-pattern counts, thresholds, AP, score errors, parameter differences, decision disagreements, R4 and R8 guardrails and actual confirmation timing. Store late-May macro and pooled rates from the validated confusion counts as appropriate. Never tune against these results. Report predictive failures rather than dropping a seed.
2. Run **four fresh BFV contexts per seed/arm**, ordered seed 43 sample, seed 43 boosted, seed 44 sample and seed 44 boosted. Compare all 128 rounds with the corresponding isolated canonical control, with no key regeneration for favorable draws. In each round require exact authorized denominator and numerator digest, all 4,289 model words bitwise identical, zero absolute parameter and probability error, zero decision disagreement, verified aggregate and recipient authorization, one-time release and no capacity/reconstruction failures. Preserve partial traces and stop on a secure protocol failure. Numerator digest checks represent equality to canonically serialized integer numerators under the stated hash assumption.
3. Run and report the focused suite and legacy plaintext pilot. For every BFV key record actual serialized bytes, independent verifier and custodian timings, total runtime and process memory where measurable. Report modeled wire routing separately from in-process measurements. Preserve existing noncolluding trusted roles and the requirement for production isolation and durable replay protection.
4. Summarize individual seeds. Label 42 exploratory and 43/44 independent training seeds, not independent test populations. Record descriptive mean, sample SD (ddof=1), range, individual bank consistency and paired comparator differences. The same May population is reused. Encryption draws do not add predictive replicates. No significance or population equivalence claim can follow from these data.

Commit only code, plans and compact reports. Keep raw traces in a new ignored data/versions/person2_stage4d directory. Preserve all prior runs.
