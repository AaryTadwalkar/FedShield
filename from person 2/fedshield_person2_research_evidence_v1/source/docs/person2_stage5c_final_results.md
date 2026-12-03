# Stage 5C final research report

Candidate **frozen v1**, feature/model contract `1.0.0`, 33→64→32→1 and 4,289 trainable float32 parameters. Stage 5C protocol and fixed demonstration selection were committed at `aca1bea9fd6083128f5e55da798e8289f217439d` before structured access. The 54 novel-population development runs were reused as comparators. The two v2 candidates had no valid Person 2 predictive runs and were rejected for causal/operational reasons. The original CKKS negative result remains preserved. [Precommitted methodology](person2_stage5c_final_evaluation_v1.md)

## Sealed access and evaluation boundary

Verified all **151** opaque hashes with the pinned outer archive and original lock before opening a structured payload. Verified EVAL999, seed 999, and the publisher's prior zero-evaluation, zero-calibration and untouched-by-tuning declarations. These hashes lack independent authentication. Structured access started at **20:30:14 IST on 2 December 2026**, recorded separately in `data/versions/person2_stage5c/access_opened.json`. The original lock and archive are preserved. EVAL999 is now opened for research. June content was hashed opaquely as required for seal integrity and was never scored or parsed. Verified all 360 bank-round memberships and the expected contracts. Jan–Apr contained 127,640 rows, early May 20,167 and late May 21,624. There was no campaign ID overlap between the calibration and scoring periods. Separate account, train/May transaction and train/May campaign identifier checks found zero overlap with DEV101 or DEV102. This is one new synthetic population from shared generator mechanisms. Training seeds and crypto keys are repeated settings, not new populations.

EVAL999 results describe the frozen learning procedure fitted on EVAL999 January–April and calibrated on its early May segment, with late May held out from both. They are not validation of the separate demonstration checkpoint. Neither the original threshold policy nor the deployment candidate changed in response to these outcomes.

## Completed plaintext matrix and guardrails

Completed **27/27 runs and 216/216 plaintext rounds** with one campaign and no retries. Values below are means across the three paired training/review seeds within each scenario. AP is macro binary average precision. Recipient summaries exclude all scenario sources, and macro/worst target recall excludes banks with zero target events.

| Scenario | Arm | Macro emerging | Pooled emerging | Worst | AP | Known macro | Macro FPR | Pooled FPR |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Axis ATO | FedAvg | .00641 | .00585 | 0 | .29450 | .30493 | .01716 | .01609 |
| Axis ATO | 8× | .06460 | .07018 | .02222 | .31332 | .30801 | .01498 | .01420 |
| Axis ATO | Withheld | .00417 | .00585 | 0 | .29915 | .31131 | .01691 | .01604 |
| SBI/HDFC ATO | FedAvg | .15113 | .16000 | .07692 | .42059 | .35806 | .01609 | .01491 |
| SBI/HDFC ATO | 8× | .29098 | .29333 | .23077 | .42846 | .34753 | .01475 | .01451 |
| SBI/HDFC ATO | Withheld | .00556 | .00667 | 0 | .37881 | .36155 | .01971 | .01866 |
| HDFC rapid burst | FedAvg | .35574 | .35802 | .32598 | .24601 | .16357 | .01088 | .01195 |
| HDFC rapid burst | 8× | .58584 | .58642 | .45098 | .27504 | .16104 | .01446 | .01438 |
| HDFC rapid burst | Withheld | .19705 | .19753 | .17647 | .21111 | .16327 | .00874 | .01061 |

| Scenario | Seed | FedAvg / 8× / withheld macro emerging | 8× emerging TP / target | 8× FP / genuine | 8× source TP / target |
|---|---:|---|---:|---:|---|
| Axis ATO | 42 | 0 / 0 / 0 | 0/57 | 255/19,348 | Axis 0/17 |
| Axis ATO | 43 | .01923 / .12041 / .01250 | 7/57 | 302/19,348 | Axis 3/17 |
| Axis ATO | 44 | 0 / .07340 / 0 | 5/57 | 267/19,348 | Axis 2/17 |
| SBI/HDFC ATO | 42 | .13152 / .27790 / 0 | 14/50 | 93/7,467 | SBI 0/15, HDFC 3/9 |
| SBI/HDFC ATO | 43 | .17074 / .29751 / 0 | 15/50 | 105/7,467 | SBI 6/15, HDFC 3/9 |
| SBI/HDFC ATO | 44 | .15113 / .29751 / .01667 | 15/50 | 127/7,467 | SBI 0/15, HDFC 3/9 |
| HDFC rapid burst | 42 | .34880 / .68417 / .20565 | 37/54 | 191/14,165 | HDFC 17/22 |
| HDFC rapid burst | 43 | .36963 / .55690 / .18482 | 30/54 | 203/14,165 | HDFC 12/22 |
| HDFC rapid burst | 44 | .34880 / .51646 / .20069 | 28/54 | 217/14,165 | HDFC 13/22 |

Boosted macro FPR met the historical 2% limit in **9/9** runs (maximum 1.843%). Per-bank known recall retention met the −5-point R4-to-R8 guardrail in **33/33** checks (worst change −1.14 points). No rounding boundary disagreement. Directional emerging gain over FedAvg passed **8/9**, with Axis seed 42 tied at zero. Historical macro controls allow bank-level burden to differ. Boosted SBI reached 2.31% and 2.24% FPR on Axis ATO seeds 42 and 44; Kotak reached 2.13% in Axis ATO seed 43 and multi-source seed 44. Rapid burst bought emerging recall at higher FPR than both comparators and slightly lower mean known recall. SBI rapid-burst seed 44 lost .03660 AP versus sample and .05169 versus withheld, and had no target events. In multi-source seed 43, Axis known recall was 7.14 points below withheld despite higher emerging recall. Across all arms and seeds, pooled recipient mule-network detections were zero with 14, 9 and 12 eligible events respectively across the scenario scopes. These counts can overlap across scenarios. Per-bank and per-pattern metrics, both paired bank contrasts, event/campaign denominators and FP counts are in the trace and consolidated summary.

## Transfer, uncertainty and generalization

Average gains in recipient macro emerging recall versus FedAvg and matched withheld respectively were **+5.82/+6.04 points** for Axis ATO, **+13.98/+28.54** for SBI/HDFC ATO and **+23.01/+38.88** for HDFC rapid burst. Within each matched pair the aggregation schedule and source optimizer steps were identical. Exposed sources processed 426 more presentations in Axis, 237–258 more per SBI/HDFC source and 276–300 more in rapid burst. Axis source class weights differed in two rounds per seed. Leave those effects in the exposure contrast. The FedAvg contrast also bundles the different local epochs, proximal loss and weighting policy.

| Scenario | Recipient target campaigns | Boost minus withheld 95% macro interval, seed 42 / 43 / 44 (points) |
|---|---:|---|
| Axis ATO | 38 | [0, 0] / [1.68, 19.48] / [1.79, 13.13] |
| SBI/HDFC ATO | 34 | [17.67, 35.89] / [20.79, 37.04] / [19.02, 35.68] |
| HDFC rapid burst | 10 | No intervals under the precommitted rule; SBI had zero target campaigns |

The degenerate Axis seed-42 interval reflects zero detections in both arms. FedAvg and pooled contrast intervals are preserved in the summary. These intervals are conditional on fitted models, operating points and the observed campaigns. They provide no estimate of population-level uncertainty. The boosted macro emerging sample SD across the three training seeds was 6.07, 1.13 and 8.75 percentage points for Axis ATO, multi-source ATO and rapid burst respectively.

| Boosted scenario | EVAL999 macro emerging | DEV101 | DEV102 | EVAL999 minus DEV101 / DEV102 (points) |
|---|---:|---:|---:|---:|
| Axis ATO | 6.46% | 12.19% | 26.20% | −5.73 / −19.74 |
| SBI/HDFC ATO | 29.10% | 27.45% | 25.28% | +1.64 / +3.82 |
| HDFC rapid burst | 58.58% | 77.40% | 73.91% | −18.81 / −15.32 |

Historical shared-May boosted Axis ATO macro recall was 50.48%, a gap of 44.02 points relative to EVAL999. It used narrower source-only review and one evaluation population across training seeds. Boosted AP and known recall fell from both DEV populations in every scenario. Data generation variation, differences in event support and changed review semantics limit causal explanations for the gaps. The evidence supports mean exposure-dependent gains in these simulated scenarios, qualified by the zero-gain Axis seed and limited rapid-burst campaign support. It partially supports operational utility. All boosted macro FPR and known-retention guardrails passed, but absolute ATO recall, bank FPR excursions and missed mule-network events restrict claims.

## Bounded exact BFV verification

All **three** preselected seed-42 fresh-key trajectories passed all **24/24** secure rounds and **102,936** bitwise word comparisons. Every integer digest, denominator, parameter and May score matched; decision disagreements were zero. Authentication, authorized release and rejection of repeat release passed each round. The single-source boost used denominators 5 in R1–R4 then 12 in R5–R8. Multi-source both activated at R5, yielding 5 then 19. Sample FedAvg denominators were 58,514 in R1–R3, then 60,601 / 78,664 / 95,637 / 112,613 / 127,219. This adds bounded exactness on EVAL999 alongside the separate historical 32-key campaign and two development probes. Minimum remaining noise budget 140 bits.

Mean serialized bank uploads were **19.461 MB/round**, summed aggregate **3.892 MB**, modeled routing **46.792 MB/round**, plus about **3.794 MB** context broadcast per fresh key. Local secure rounds averaged **1.377 s** including the independently trained client updates, encryption, recomputation, release and scoring; total **33.05 s** plus **5.25 s** fresh-key setup. Summed evaluation-group runtime was **274.11 s**, including the secure trials and separate from pre-access hashing, input audit and release verification. This supports exact secure aggregate compatibility in the tested in-process scope. No measured network latency or security equivalence to a banking deployment follows.

## Release boundary and limitations

The independently preselected **DEV101 Axis ATO seed 42 boosted R8** development fit was reconstructed and matched all eight archived development metrics, thresholds and fit statistics. Its CPU weights-only reopen was bitwise exact. The staged checkpoint, scaler and all five thresholds were hashed and smoke-tested for 40 finite CPU scores. Stage 5D still needs explicit bank threshold binding in the serving path, package validation, activation and rollback tests. It can package the staged assets without the June-dependent exporter. No service code or final deployment changed. [Academic CPU release plan](person3_stage5d_cpu_release_plan_v1.md)

Source identities and eligible target confirmation triggers are scenario-known. Public raw weights reveal activation/count metadata. Secure authorization and replay protection were tested in-process, with trusted and noncolluding custodian and verifier, a fixed full roster, and honest submitted vectors. No deployed organizational key isolation, durable anti-replay, authenticated network transport or dropout behavior was tested. Timings are local and communication is modeled from serialized bytes. Model updates and aggregates can leak information outside these assumptions. No differential privacy, production-grade security or real-world banking effectiveness is established. Rare patterns and bank-specific event counts limit uncertainty; synthetic campaigns and known-pattern estimates cannot be treated as representative banking outcomes.

Focused regression suite **44 passed** in 14.54 s, with five dependency deprecation warnings. Separate integrity checks covered all authorized member hashes, bank contract shape/label alignment, disjoint chronology, exact memberships, identification overlap and all release asset hashes. Structured results and per-round traces are retained in `data/versions/person2_stage5c/`, and development-only assets in `data/versions/person2_stage5c_dev_release/`.

**Recommendation B.** The final evaluation is complete. Qualify claims about absolute ATO detection, per-bank false-positive burden and under-supported patterns before separately authorizing the academic CPU release.
