# Stage 5A independent development verification

Design frozen at `461f6bb` before Person 2 training. `stage5a_handoff.py` verified 295 allowlisted archive entries, including the supplied generator/test source, the six scenario definitions and schedules, all 18 round manifests and 90 feeds, train/May parquet inputs, frozen artifacts and external final seal. The feature contract, model contract, initial weights and parity fixture additionally matched the earlier Person 2 registry. Index SHA-256 `15b921252905761257d653fe05f145b0a5b01890a0858f61b8f2af9ee8a3f5ef`. This is archive-level integrity with a cross-check to earlier v1 pins. No independent signature or authenticated reference channel was supplied. The lock declares zero model evaluations and threshold calibrations, with 151 sealed file entries. Stage 5A opened only the outside notice and lock metadata for population 999. The required `START_HERE_PERSON2.md` includes a benchmark preview next to a reference to June tables. It was incidentally visible at handoff review. No June score file was opened and the preview was excluded from Stage 5A metrics, training and decisions.

## Populations and training eligibility

101 has 20,000 accounts, 208,927 transactions and 1,200 campaigns. 102 has 20,000 accounts, 208,899 transactions and 1,202 campaigns. Generator 1.1.0 configs specify seeds 101/102, tags DEV101/DEV102 and `independent_fraud_senders=true`. The source snapshots are indexed by file digest. A separately authenticated source revision or deterministic regeneration was outside this audit. The generators share synthetic mechanisms and fraud archetypes. All three pairwise development/historical comparisons had zero account, transaction and campaign ID intersections and zero matching exact transaction signatures after canonicalizing the account prefixes. IDs alone would be weak evidence because of namespacing. The sealed comparison is a publisher assertion; Stage 5A did not cross-join sealed identities.

All 20 bank/train-or-May parquet triplets matched the ordered 33-feature contract and aligned V1 labels, campaign metadata and bank scope. Recomputing the features from January–May bank-local transaction history produced exact float32 equality, and dropping May preserved every train feature. No train/May campaign overlapped. Across 720 bank-round combinations, the independent reconstruction matched the exact ordered manifest memberships using occurrence, review and confirmation timestamps and the feed's declared forward eligibility. R1–R3 used the January–February prefix with the target withheld. R4 exposes arrived T1 genuine rows only. R5 onward gates T1 fraud on local confirmation and excludes post-April pending confirmations. Primary target labels never entered recipients' training. ATO had no secondary-target exposure. Rapid burst also excluded secondary co-tags in recipients and retained eight confirmed source `fan_out` co-tags by R8 in each population/seed; the withheld source control removed both primary targets and these co-tags. Source labels are simulated, and the control preserves causal history while changing its supervised sample.

| Scenario ID | Sources | Recipients | Stage 5A eligibility |
|---|---|---|---|
| `emerging_ato_axis_allbanks_v2` | Axis | HDFC, ICICI, Kotak, SBI | All three arms |
| `emerging_ato_sbi_hdfc_allbanks_v2` | SBI, HDFC | Axis, ICICI, Kotak | Sample only. Boosted and withheld need a source-policy decision. |
| `emerging_rapid_burst_hdfc_allbanks_v2` | HDFC | Axis, ICICI, Kotak, SBI | All three arms using the same single-source trigger equation |

The proposed multi-source predetermined weights are 1 until the source's first eligible primary confirmation, then 8 for that source only, with activation evaluated separately per source each round. Denominators are 5, 12 or 19. They and the maximum corresponding scaled float32 numerators fit the frozen five-bank integer domain. This is mathematical compatibility. A versioned learning decision and review of signed policy authorization are needed before either blocked arm or its secure check.

The pilot (101/Axis/42) finished in 27.74 s, including one signed-limb BFV probe of its R8 updates. The probe took 2.11 s including setup, recovered exact numerator digest and denominator 12 with weight vector `[8,1,1,1,1]`, all 4,289 model words and May scores bitwise, authorized the designated recipient and rejected a replay. It retained 141 noise bits and serialized 19,459,764 bank upload bytes. This was a single aggregate using the existing one-slot authorization schedule, with the slot bound to the pilot R8 inputs. It provides local protocol compatibility evidence.

## Candidate 47-feature model review

The handoff contains diagnostics and sandbox implementation, with a proposed coordinated contract. No released v2 feature/model contract, fitted preprocessing bundle or loadable v2 checkpoint was identified. The compact candidate keeps the two hidden layers and adds the following 14 values from `compute_candidate_features()` in `investigate_known_pattern_limits.py`.

| Feature(s) | Definition and decision-time inputs |
|---|---|
| `sender_txn_count_10m`, `sender_distinct_receivers_10m`, `sender_amount_sum_10m` | Count, number of distinct receivers and amount sum for the sender's prior outgoing 10-minute window. |
| `amount_log_zscore_sender`, `amount_vs_sender_median_ratio`, `amount_mad_zscore_sender` | Current `log1p(amount)` normalized by prior sender log-mean/sample SD (SD floor .05, clipped to [-10,20]); current amount divided by inverse-log median (floor 1, cap 100); current log amount minus prior log median divided by scaled MAD (1.4826, floor .15 and same clipping). Explicit low-count and cold-start defaults. |
| `amount_ratio_vs_prev_sender_tx`, `sender_hour_abs_diff_from_mean`, `sender_pair_prior_count` | Amount divided by previous outgoing amount (floor 1, cap 100); circular hour distance to prior mean as a fraction of a full day; prior outgoing count for the current sender/receiver pair. |
| `sender_recent_inflow_count_10m`, `sender_recent_inflow_sum_10m`, `sender_recent_max_inflow_10m` | Count/sum/max of prior settled credits to the current sender, using the bank's own depositor ledger. Empty window gives zeros. |
| `outflow_to_last_inflow_ratio`, `log_seconds_since_last_inflow_to_sender` | Amount divided by last credit amount (floor 1 and cap 5, zero if >30 minutes or absent), and `log1p` of elapsed seconds with a 30-day cap/default. |

The sender-only group can be computed at the transaction decision from local outgoing history and the live request. Long-running statistics and pair counts need consistent prefix and retention rules, and exact median/MAD work can dominate CPU feature latency on high-activity accounts. The depositor-credit features require a versioned account-ownership mapping and the actual posted/available timestamp, visible inside the scoring bank, including external credits to its depositors. The sandbox approximates this using historical transaction timestamps and `(timestamp, transaction_id)` order. An ordering that only exists after the fact, settlement latency, corrections, duplicates or pooled rail events can turn apparent causality into lookahead. Future validation should use event availability, deterministic online/offline parity, sparse/absent credit semantics, and no generator labels or subtype attributes as predictors. Optional rail fan-in signals have a distinct observability assumption and are outside the compact Group 1 + depositor-credit candidate.

The architecture would be 47→64→32→1 and 5,185 parameters (+896). Signed-limb arithmetic bounds are unchanged for five uint32-weight clients, but `(5,185 + 1) × 16 = 82,976` slots require **11** BFV ciphertexts rather than 9. The existing fixed-frame implementation and v1 identifier do not cover that layout. A v2 would require a coordinated contract, new scaler and initialization, retraining, threshold calibration, feature/inference tests and separate secure compatibility verification. CPU matrix operations remain small. Bank-ledger history and rolling-feature cost require measurement. Person 1's historical May diagnostics support investigating the compact feature expansion (centralized AP .4287→.5075, pooled FL R8 .3722→.4005). These are development diagnostics with synthetic observability, and a bounded development-only comparison would need separate approval before final selection.

## Reproduction

From the Person 2 checkout in the pinned virtual environment, run `python stage5a_handoff.py ../deliverables/deliverables data/versions/stage5a_handoff.json`, then `python stage5a_evaluate.py ../deliverables/deliverables data/versions/person2_stage5a --pilot` and the same evaluator without `--pilot` for the remaining compatible groups. Commands create fresh output files or continue with completed groups unchanged. Keep existing trace files intact. Structured files record timestamps' effects through the round membership replay, bank-specific operating points, per-round metrics, counts and fit budgets, paired bootstrap results, elapsed time, and the separate BFV probe. Neither program loads final-population rows or June scores.

Focused verification returned 27 passed, including new split/campaign guards, historical canonical arithmetic and handoff checks, Stage 3 regression tests, and CPU checkpoint round-trip. Both stored legacy R1 plaintext pilot arms had zero parameter and prediction errors. The separate legacy Stage 4 scenario module could not collect in the pinned Person 2 environment because `jsonschema` is absent. The archive's virtual environment references its publisher's Windows username and could not launch here. The separate new membership replay completed, and the strengthened audit reproduced the same output digest. No packages were installed.

## R8 outcomes

Completed 42/54 plaintext runs in 18 groups. The summed measured group runtime was 320.49 seconds including setup, scoring and the probe, excluding command startup, archive audit and the interrupted pre-probe attempt. Twelve multi-source boosted/withheld runs were blocked as specified. Every completed run passed all eight rounds. Trace cross-checks confirmed weights, recipient target exclusion, matched boosted/withheld schedules and calibration FPR at every recorded bank and round.

### Macro emerging recall by training seed

| Population / scenario | Seed | FedAvg | 8× FedProx | Withheld | Boosted pooled detections |
|---|---:|---:|---:|---:|---:|
| 101 / Axis ATO | 42 | 0.00% | 16.50% | 2.78% | 11/54 |
| 101 / Axis ATO | 43 | 2.78% | 10.03% | 2.78% | 6/54 |
| 101 / Axis ATO | 44 | 2.78% | 10.03% | 2.78% | 6/54 |
| 101 / SBI/HDFC ATO | 42 | 24.04% | — | — | — |
| 101 / SBI/HDFC ATO | 43 | 29.87% | — | — | — |
| 101 / SBI/HDFC ATO | 44 | 15.51% | — | — | — |
| 101 / HDFC rapid burst | 42 | 62.81% | 77.81% | 23.44% | 38/48 |
| 101 / HDFC rapid burst | 43 | 58.75% | 76.56% | 24.69% | 37/48 |
| 101 / HDFC rapid burst | 44 | 58.44% | 77.81% | 18.44% | 38/48 |
| 102 / Axis ATO | 42 | 3.97% | 26.39% | 0.00% | 16/55 |
| 102 / Axis ATO | 43 | 2.78% | 24.72% | 2.78% | 15/55 |
| 102 / Axis ATO | 44 | 2.78% | 27.50% | 2.78% | 16/55 |
| 102 / SBI/HDFC ATO | 42 | 13.37% | — | — | — |
| 102 / SBI/HDFC ATO | 43 | 14.65% | — | — | — |
| 102 / SBI/HDFC ATO | 44 | 22.60% | — | — | — |
| 102 / HDFC rapid burst | 42 | 38.05% | 71.89% | 19.02% | 18/26 |
| 102 / HDFC rapid burst | 43 | 41.08% | 71.89% | 19.02% | 18/26 |
| 102 / HDFC rapid burst | 44 | 41.08% | 77.95% | 19.02% | 20/26 |

### Seed means and event denominators

AP is the bank macro of binary AP. The last column gives the late-May recipient denominator for pooled recall and FPR in every training seed in that row. A bank with zero target events is outside macro and worst recall. DEV102 SBI had zero rapid-burst targets.

| Population / scenario | Arm | Macro target | Pooled target | AP | Known macro | Worst target | Macro FPR | Pooled FPR | Target / genuine n |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 101 / Axis ATO | FedAvg | 0.01852 | 0.01235 | 0.40219 | 0.39443 | 0.00000 | 0.01041 | 0.01044 | 54 / 19165 |
| 101 / Axis ATO | 8× | 0.12189 | 0.14198 | 0.43516 | 0.41380 | 0.00000 | 0.01274 | 0.01351 | 54 / 19165 |
| 101 / Axis ATO | Withheld | 0.02778 | 0.01852 | 0.40269 | 0.40577 | 0.00000 | 0.01138 | 0.01082 | 54 / 19165 |
| 101 / SBI/HDFC ATO | FedAvg | 0.23140 | 0.22840 | 0.45874 | 0.40608 | 0.18421 | 0.01144 | 0.01092 | 54 / 7418 |
| 101 / HDFC rapid burst | FedAvg | 0.60000 | 0.60417 | 0.37131 | 0.23730 | 0.47917 | 0.01182 | 0.01178 | 48 / 14038 |
| 101 / HDFC rapid burst | 8× | 0.77396 | 0.78472 | 0.41429 | 0.24417 | 0.75000 | 0.01385 | 0.01420 | 48 / 14038 |
| 101 / HDFC rapid burst | Withheld | 0.22188 | 0.23611 | 0.25781 | 0.25712 | 0.12500 | 0.01391 | 0.01399 | 48 / 14038 |
| 102 / Axis ATO | FedAvg | 0.03175 | 0.02424 | 0.33461 | 0.33660 | 0.00000 | 0.01249 | 0.01019 | 55 / 18915 |
| 102 / Axis ATO | 8× | 0.26204 | 0.28485 | 0.36450 | 0.35826 | 0.10000 | 0.01434 | 0.01202 | 55 / 18915 |
| 102 / Axis ATO | Withheld | 0.01852 | 0.01212 | 0.33783 | 0.34276 | 0.00000 | 0.01324 | 0.00948 | 55 / 18915 |
| 102 / SBI/HDFC ATO | FedAvg | 0.16874 | 0.17742 | 0.43033 | 0.45730 | 0.06410 | 0.01623 | 0.01447 | 62 / 7420 |
| 102 / HDFC rapid burst | FedAvg | 0.40067 | 0.41026 | 0.30539 | 0.23943 | 0.33333 | 0.01204 | 0.01137 | 26 / 13955 |
| 102 / HDFC rapid burst | 8× | 0.73906 | 0.71795 | 0.35276 | 0.24960 | 0.60606 | 0.01374 | 0.01469 | 26 / 13955 |
| 102 / HDFC rapid burst | Withheld | 0.19024 | 0.19231 | 0.27177 | 0.24248 | 0.16667 | 0.01073 | 0.01190 | 26 / 13955 |

### Paired effects and trade-offs

| Population / scenario | Mean gain vs FedAvg | Mean gain vs withheld | Source mean recall, FedAvg / boosted / withheld |
|---|---:|---:|---:|
| 101 / Axis ATO | +10.34 pp | +9.41 pp | 5.26% / 31.58% / 1.75% |
| 102 / Axis ATO | +23.03 pp | +24.35 pp | 2.56% / 26.92% / 0.00% |
| 101 / HDFC rapid burst | +17.40 pp | +55.21 pp | 63.81% / 82.86% / 28.57% |
| 102 / HDFC rapid burst | +33.84 pp | +54.88 pp | 40.23% / 80.46% / 17.24% |

The 12 boosted–withheld pairs matched source step counts (738/750 on Axis for DEV101/102 and 2,559/2,514 on HDFC). The exposed source processed 459–651 more presentations including repeats, and the class weight differed in one round each for DEV102 Axis seeds 42 and 43. Delayed label and batch composition changes remain part of the exposure contrast. The direct FedAvg comparison also changes aggregation, epochs and proximal loss. The historical boosted ATO macro recall was 50.48% on shared May; both new Axis ATO population means are lower. Differences also include generator scale and delayed-known-fraud protocol. Rapid burst is a different target with different campaign support.

Boosted ATO worsened known recall versus FedAvg by 10.00 points at SBI in DEV101/43 and 6.25 points at ICICI in DEV102/43. For DEV102 rapid burst, SBI AP fell .0694 and .0447 in seeds 42 and 43, with 21 and 26 extra false positives. DEV101/42 rapid burst added 61 SBI false positives while SBI AP fell .0555 and target recall rose 25 points. DEV101 rapid burst also had slightly lower mean known recall than its withheld control. No recipient with eligible target events lost emerging recall versus FedAvg in the single-source runs. Maximum realized boosted recipient macro FPR was 1.73% (DEV102 rapid burst / 44); bank-level variations remain in the traces.

### Campaign-aware uncertainty

Axis ATO supported the paired cluster bootstrap on 36/37 recipient campaigns in populations 101/102. Below are 95% percentile intervals for boosted-minus-withheld macro recall in **percentage points**. The paired boost-minus-FedAvg and pooled intervals, bank counts and valid draw counts are in the structured traces.

| Population | Seed 42 | Seed 43 | Seed 44 |
|---|---:|---:|---:|
| 101 | [7.69, 18.71] | [1.56, 12.56] | [1.47, 12.83] |
| 102 | [16.70, 35.67] | [13.60, 30.18] | [15.59, 33.18] |

Rapid burst had 11 recipient target campaigns in DEV101 (only one at SBI) and five in DEV102, below the preregistered support rule. Its gains remain descriptive. Bootstrap intervals condition on fixed fitted models and the measured May population, and the seeds share campaigns within each population. ATO interval evidence does not imply generalization to other generators or real banking populations.

**Recommendation B.** Frozen v1 retained useful transfer across these two generated development populations. The smaller Axis ATO gains, weak worst-bank recall in DEV101 and known-pattern trade-offs make a bounded, separately authorized v2 comparison worthwhile before final selection. Keep 999 sealed. The proposed multi-source learning policy remains a separate decision.
