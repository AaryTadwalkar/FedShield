# Publication tables

Rates are percentages except AP. Three training seeds per row; values are descriptive.

| Population / scenario | FedAvg / boosted / withheld macro target recall | Boosted AP | Boosted macro FPR |
|---|---:|---:|---:|
| 101 / Axis ATO | 1.85% / 12.19% / 2.78% | 0.4352 | 1.27% |
| 101 / SBI/HDFC ATO | 23.14% / 27.45% / 2.61% | 0.4748 | 0.89% |
| 101 / HDFC rapid burst | 60.00% / 77.40% / 22.19% | 0.4143 | 1.39% |
| 102 / Axis ATO | 3.17% / 26.20% / 1.85% | 0.3645 | 1.43% |
| 102 / SBI/HDFC ATO | 16.87% / 25.28% / 1.28% | 0.4505 | 1.36% |
| 102 / HDFC rapid burst | 40.07% / 73.91% / 19.02% | 0.3528 | 1.37% |
| 999 / Axis ATO | 0.64% / 6.46% / 0.42% | 0.3133 | 1.50% |
| 999 / SBI/HDFC ATO | 15.11% / 29.10% / 0.56% | 0.4285 | 1.48% |
| 999 / HDFC rapid burst | 35.57% / 58.58% / 19.71% | 0.2750 | 1.45% |

## Historical shared-May canonical evaluation

Seed 42 is exploratory. Seeds 43 and 44 repeat training and review on the same May evaluation population.

| Arm | Recipient AP (mean ± sample SD) | Macro ATO recall | Pooled ATO recall | Worst ATO recall | Known recall | Macro FPR |
|---|---:|---:|---:|---:|---:|---:|
| Sample FedAvg | 0.3441 ± 0.0057 | 0.00% ± 0.00 pp | 0.00% ± 0.00 pp | 0.00% ± 0.00 pp | 29.00% ± 1.63 pp | 0.89% ± 0.23 pp |
| 8× boosted FedProx | 0.3747 ± 0.0056 | 50.48% ± 1.80 pp | 39.39% ± 2.62 pp | 27.38% ± 2.06 pp | 30.28% ± 0.21 pp | 1.28% ± 0.07 pp |

## Exact secure aggregation

| Formal BFV campaign | Keys | Rounds | Bitwise words | Mean local round (s) | Mean serialized bank MB | Mean modeled routing MB |
|---|---:|---:|---:|---:|---:|---:|
| 4C | 16 | 128 | 548,992 | 0.834 | 19.461 | 46.793 |
| 4D | 16 | 128 | 548,992 | 0.951 | 19.461 | 46.793 |
| 5C | 3 | 24 | 102,936 | 1.377 | 19.461 | 46.792 |

Formal BFV total: **35 trajectories, 280 rounds, 1,200,920 bitwise words**. Per-round authorization fields are blank when the 4C traces did not log those booleans explicitly. Network latency was unmeasured.

Use `matrix_runs.csv` for exact arm rows, `cohort_summary.csv` for descriptive sample SD (ddof=1), and `bank_r8.csv` / `pattern_r8.csv` for event denominators. `campaign_intervals.csv` republishes predeclared conditional intervals from existing results; it does not bootstrap from transaction records.

EVAL999 Axis seed 42 recorded zero detections in all arms. Recipient mule-network detection was zero across the preserved scopes. Do not add scenario denominators into an independent population count.
