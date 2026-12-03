# Stage 5B development specification v1

Approved in the Stage 5B request. Person 1 disclosed candidate development results before this specification. Person 2 freezes the following rules before executing any new comparison training. Population 999 remains sealed. Use DEV101 and DEV102 train/May only. Verify provenance, exact alignment with v1, causality and numerical fixtures before v2 training. Stop v2 if any input requires unavailable information or permits leakage.

## Multi-source comparator extension

`source-boost8x-per-source-confirmation-v1` extends the learning policy for designated SBI and HDFC. Each bank starts at 1 and switches to 8 at and after its own first eligible confirmed primary ATO example in the exposed schedule. All other banks weigh 1. The withheld control uses the exact exposed schedule and excludes primary and secondary target examples at both sources while keeping causal transaction history. Recipients are Axis, ICICI and Kotak. Use the same existing initialization, eight rounds, optimizer, seed derivation, per-bank threshold calibration and campaign bootstrap described in the Stage 5A plan. Reuse historical v1 FedAvg and other arms. No override or editing of the Stage 5A traces. Run only missing v1 arms for population 101/102 and seeds 42/43/44.

The possible denominators are 5/12/19, within the five-positive-uint32 exact arithmetic bound. With two active sources, each contributes 8/19 and together they contribute 16/19. The frozen BFV protocol still signs and verifies the exact five-bank roster and declared weights for each schedule slot. It releases the exact authorized aggregate to the designated authenticated recipient once. It trusts the controller's schedule and honest encoding and exposes weights and thus source activation metadata. Arithmetic compatibility gives no proof that source reports, training or review labels are true. Run one v1 denominator-19 compatibility probe on DEV101 multi-source seed 42 R8 updates, using a new key and one authorization slot, distinct from Stage 5A’s denominator-12 observation.

## V2 comparison and selection

If the gates in the opening paragraph pass, evaluate v2 on both populations, all three scenarios, seeds 42/43/44, and sample, boosted and matched-withheld arms. Begin with the three DEV101 Axis/42 arms, then complete the remaining compatible groups. Use the candidate’s pinned seed-42 initial checkpoint for all training seeds, subject to handoff confirmation. Training-seed variation changes local randomness and review manifests. Use each scenario/seed's eligible R1 bank-local moments for its feature-specific scaler, keeping the common scaler across arms. Maintain the frozen model hidden layers and optimizer policy. Extra input weights, initialization tensor geometry and scaler differ; paired differences cannot be attributed solely to individual features. Independently calibrate each arm/model/bank on May 1–15 at the existing 2% empirical cap and preserve those thresholds for May 16–31. Use Stage 5A metric definitions and campaign bootstrap, reporting all per-bank and per-seed deterioration. Compare Person 1's evidence only after reconciling population, sample, training settings, initialization, score split, thresholds and aggregation definitions.

| Gate | Required level and criterion |
|---|---|
| 1 AP | Equal-weight mean of six boosted group differences ≥ .01 |
| 2 known recall | Equal-weight mean of six boosted group differences ≥ .05 |
| 3 emerging recall | Every boosted group mean difference ≥ −.05 |
| 4 worst eligible recipient emerging recall | Every boosted group mean difference ≥ −.05 |
| 5 macro recipient FPR | Every boosted v2 run ≤ .02 |
| 6 macro recipient FPR change | Every boosted group mean difference ≤ +.003 |
| 7 exposed versus withheld emerging recall | Every v2 group mean strictly > 0 |
| 8 known retention | Each boosted seed and recipient R8 macro known recall ≥ own R4 minus .05 |
| 9 causal feature contract | Every required input available in the bank at decision time with no identified leakage |
| 10 secure/CPU compatibility | Exact canonical/BFV recovery, scores and authorization and validated CPU feature/inference contract |

Average seeds within each population/scenario before evaluating group or equal-group gates. Apply the groups and banks defined by the Stage 5A eligibility rules; use unrounded values. V2 BFV is conditional on causality, contract and predictive suitability, with one representative eight-round full trajectory per arm, fresh keys, both-source-active on the boosted case, no security parameter changes, and no CRT. No predictive or BFV trial if its prerequisite fails. Document gates without observations as untested. No tuning or final deployment is authorized.
