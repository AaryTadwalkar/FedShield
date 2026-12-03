# Stage 4D verification results

The project owner approved the predictive gates in commit **b55e9cc**, before either trajectory. Stage 4D used the versioned plan with its original artifact pins, architecture, weights, optimizer and BFV backend. Each model used its own May 1–15 bank thresholds for the primary May 16–31 evaluation. The historical CKKS closed-loop failure remains unresolved. [Verification plan](person2_stage4d_verification_v1.md)

## Legacy and canonical plaintext at R8

Reported metrics are equal within each seed and arm at the full precision emitted by the evaluator. Table values are for both arithmetic paths. Parameter and probability differences are maxima across all eight rounds. Disagreements are late-May decisions summed across rounds and banks. Both own-policy and shared-legacy-threshold comparisons recorded zero disagreements.

| Seed | Arm | AP | Macro / pooled ATO recall | Worst ATO recall | Known recall | Macro / pooled FPR | Parameter / probability max error |
|---|---|---:|---:|---:|---:|---:|---:|
| 43 | Sample | .3407104038 | 0 / 0 | 0 | .3059096908 | .0114679633 / .0091636823 | 0 / 0 |
| 43 | 8× boost | .3810087922 | .4839285714 / .3636363636 | .2500000000 | .3015346908 | .0121406983 / .0140088477 | 7.45058e-8 / 2.98023e-7 |
| 44 | Sample | .3409835537 | 0 / 0 | 0 | .2907173831 | .0081159760 / .0090583526 | 0 / 0 |
| 44 | 8× boost | .3723149478 | .5151785714 / .4090909091 | .2857142857 | .3052111614 | .0127058788 / .0144301664 | 8.82894e-7 / 2.38419e-7 |

All **20/20** predictive revision checks passed. The five canonical-minus-legacy deltas were exactly zero for each of the four seed/arm combinations in the table.

| Revision gate | Required | 43 sample | 43 boost | 44 sample | 44 boost |
|---|---:|---:|---:|---:|---:|
| AP delta | >= -.005 | 0 pass | 0 pass | 0 pass | 0 pass |
| Emerging recall delta | >= -.02 | 0 pass | 0 pass | 0 pass | 0 pass |
| Known recall delta | >= -.02 | 0 pass | 0 pass | 0 pass | 0 pass |
| Worst recall delta | >= -.02 | 0 pass | 0 pass | 0 pass | 0 pass |
| Macro FPR delta | <= +.001 | 0 pass | 0 pass | 0 pass | 0 pass |

## Canonical boosted comparator versus canonical sample

Both seeds passed all three gates, including each of the four retention subchecks. The following are unrounded gate observations where practical.

| Comparator gate | Required | Seed 43 | Seed 44 |
|---|---:|---:|---:|
| Boosted R8 macro FPR | <= .02 | .012140698307194657 pass | .012705878798880441 pass |
| HDFC known recall, boosted R8 minus own R4 | >= -.05 | 0 pass | 0 pass |
| ICICI known recall, boosted R8 minus own R4 | >= -.05 | .05882352941176469 pass | .07352941176470587 pass |
| Kotak known recall, boosted R8 minus own R4 | >= -.05 | 0 pass | 0 pass |
| SBI known recall, boosted R8 minus own R4 | >= -.05 | .0625 pass | .0625 pass |
| R8 macro ATO recall gain over sample | > 0 | .48392857142857143 pass | .5151785714285715 pass |

Seed 43 absolute AP gain was .04029839 (+11.83% relative), worst-recipient recall gain .25, pooled emerging recall gain .36363636, known recall delta -.004375 and macro/pooled FPR increase .00067274/.00484517. Seed 44 AP gain was .03133139 (+9.19% relative), worst-recipient recall gain .28571429, pooled emerging recall gain .40909091, known recall delta +.01449378 and macro/pooled FPR increase .00458990/.00537181. The seed-43 known-recall loss against the sample comparator and the R4 guardrail address different comparisons. No AP or worst-bank improvement floor was imposed.

| Bank | 43 ATO detections sample → boosted | 44 ATO detections sample → boosted | 43 FPs sample → boosted | 44 FPs sample → boosted |
|---|---:|---:|---:|---:|
| Axis | 0→1 / 10 | 0→2 / 10 | 3→11 | 3→19 |
| HDFC | 0→2 / 5 | 0→2 / 5 | 8→47 | 9→47 |
| ICICI | 0→2 / 8 | 0→3 / 8 | 38→28 | 39→34 |
| Kotak | 0→2 / 7 | 0→2 / 7 | 9→3 | 0→3 |
| SBI | 0→2 / 2 | 0→2 / 2 | 32→55 | 38→53 |

There was no observed per-bank emerging recall loss. On seed 43 Kotak known-pattern macro recall fell from .42 to .34 versus sample. On seed 44 SBI AP fell from about .25974 to .23566 versus sample. HDFC and SBI false positives rose on both seeds, while ICICI false positives fell. The boosted arms had no recipient ATO detections until R8. Source confirmations at R4–R8 were 0/4/21/34/46 and 0/4/21/35/46. Timing and the cumulative ordinary training set differed together across rounds. These runs do not isolate the impact of the one confirmation difference at R7.

## Descriptive three-seed results

Seed 42 is exploratory development evidence. Seeds 43 and 44 vary training and review randomness while scoring the same May population. Entries show mean ± sample SD (ddof=1), with min–max in brackets. Neither the three seeds nor BFV key draws provide independent evaluation populations. The table is descriptive and supports no significance or population-equivalence inference.

| Canonical metric | Sample FedAvg | 8× boosted FedProx |
|---|---:|---:|
| AP | .34411 ± .00565 [.34071–.35064] | .37466 ± .00557 [.37064–.38101] |
| Macro ATO recall | 0 ± 0 [0–0] | .50476 ± .01804 [.48393–.51518] |
| Pooled ATO recall | 0 ± 0 [0–0] | .39394 ± .02624 [.36364–.40909] |
| Worst recipient ATO recall | 0 ± 0 [0–0] | .27381 ± .02062 [.25000–.28571] |
| Known recall | .29001 ± .01626 [.27341–.30591] | .30276 ± .00212 [.30153–.30521] |
| Macro FPR | .00891 ± .00227 [.00714–.01147] | .01277 ± .00066 [.01214–.01345] |
| Pooled FPR | .00867 ± .00076 [.00779–.00916] | .01461 ± .00070 [.01401–.01538] |

Seed-42 sample and boosted respectively had AP .3506375957/.3706420688, macro ATO recall 0/.5151785714, worst recall 0/.2857142857, known recall .2734096908/.3015346908 and macro FPR .0071387577/.0134484743. The structured summary includes seed-specific AP and recall gains and their paired descriptive aggregates. Recipients consistently gained ATO recall but the sample count is especially small at SBI with two ATO rows.

Paired three-seed boosted-minus-sample mean ± sample SD was .03054 ± .01017 for AP, .50476 ± .01804 for macro emerging recall, .39394 ± .02624 for pooled emerging recall, .27381 ± .02062 for worst recall, .01275 ± .01632 for known recall, .00386 ± .00289 for macro FPR and .00593 ± .00145 for pooled FPR. The machine-readable summary records the paired minima/maxima.

## Exact BFV closed-loop verification

**16/16 trials and 128/128 rounds passed.** Each seeded arm ran four fresh signed-limb contexts. Context IDs were unique across both seeds. Every round matched the canonical numerator digest and exact denominator, reconstructed all 4,289 float32 words bitwise, and produced zero maximum parameter error, zero May score error and zero late-May decision disagreement. Independent recomputation, custodian attestation verification and designated recipient authentication succeeded. Each round also explicitly retried the authorized release and confirmed rejection. The minimum remaining aggregate noise budget was 140 bits. Predictive metrics in the BFV paths were identical to the canonical arms above.

| Key draw | 43 sample, seconds / min noise bits | 43 boost | 44 sample | 44 boost |
|---:|---:|---:|---:|---:|
| 1 | 8.353 / 141 | 11.450 / 141 | 7.845 / 141 | 10.162 / 141 |
| 2 | 9.796 / 141 | 10.353 / 141 | 7.802 / 141 | 10.208 / 141 |
| 3 | 7.461 / 141 | 10.001 / 141 | 8.288 / 141 | 10.080 / 141 |
| 4 | 9.258 / 141 | 10.089 / 141 | 8.405 / 141 | 10.058 / 140 |

## Operational overhead and regression

The combined plaintext runs took 75.42 seconds. The two secure verification commands took **179.06 seconds**, including reference regeneration, all trials and scoring. Mean setup was 1.679 s with 3.794 MB of public context distribution to seven roles. Mean total round time including May evaluation was .9515 s. Peak process working set was 924.25 MB including the training environment and all in-process roles.

| Mean per-round step | Time |
|---|---:|
| Local training, five banks | 393.3 ms |
| Packing / encryption and serialization / signing | 45.2 / 246.8 / 10.3 ms |
| Coordinator authentication / sum | 10.4 / 47.4 ms |
| Verifier authentication / independent recomputation | 10.4 / 46.9 ms |
| Custodian authorization / decrypt with noise check / integer reconstruction | 2.1 / 27.8 / 20.5 ms |
| Train through release, including replay rejection check | 863.9 ms |

Measured serialized bank ciphertexts averaged **19.461 MB per round**. Each aggregate serialized to about 3.892 MB. The modeled routing adds another 19.461 MB for independently delivered bank submissions to the verifier, 3.892 MB for the proposed aggregate, 3.892 MB for authority transfer and .08642 MB for model fanout. Total **46.793 MB per round**, excluding framing. These are serialized sizes, with no measured network transfer or latency.

**57 focused tests passed** and the legacy seed-42 plaintext pilot again gave exact parameters and scores in both arms. Canonical and signed-limb modules, cryptographic configuration, model contracts and lockfile remain byte-for-byte pinned. Role separation is an in-process research boundary. It assumes noncolluding trusted parties. The coordinator has no BFV secret or plaintext update through the implemented interface. Aggregate-only release remains contingent on trusted verification and custody. The study claims neither malicious-client security, threshold decryption, deployment isolation nor population equivalence.

## Outcome and artifacts

**Recommendation A.** All approved predictive and secure numerical gates passed separately on each verification seed. The result supports a separately authorized final evaluation, subject to the shared May population limitation and independent-population planning. No Stage 4E, final holdout evaluation, June partition read, CKKS experiment or application integration was started.

The ignored artifact directory data/versions/person2_stage4d contains plaintext_seed43.json, plaintext_seed44.json (all per-round, per-bank and per-pattern counts, probabilities errors and thresholds), bfv_seed43 and bfv_seed44 with all unique trial traces, verification_summary.json and legacy_plaintext_regression.json.

```powershell
.venv/Scripts/python evaluate_canonical_v1.py --seed 43 --output data/versions/person2_stage4d/plaintext_seed43.json
.venv/Scripts/python verify_secure_bfv_v1.py --seed 43 --reference data/versions/person2_stage4d/plaintext_seed43.json --output data/versions/person2_stage4d/bfv_seed43
.venv/Scripts/python summarize_stage4d.py data/versions/person2_stage4d --output data/versions/person2_stage4d/verification_summary.json
```

Use seed 44 for the corresponding second pair of commands. Choose a new run directory when reproducing to preserve prior traces.
