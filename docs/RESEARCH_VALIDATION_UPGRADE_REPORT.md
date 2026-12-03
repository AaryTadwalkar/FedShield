# FedShield Research Validation Upgrade Report

## 1. Frozen v1 Compatibility Guarantee
- Verified frozen `v1` config, model handoff (`models_export/handoff_p2/` & `fraud_model_v1/`), and dataset artifacts intact: **39 / 39** SHA-256 checksum matches (`all_intact=True`).

## 2. Independent Development & Sealed Evaluation Populations
- Cross-population `account_id`, `transaction_id`, and `campaign_id` overlap across `dataset_v1 (seed=42)`, `dev_pop_seed_101`, `dev_pop_seed_102`, and `eval_pop_seed_999_SEALED`: **0 overlaps across all pairs** (`zero_overlap_verified=True`).
- Sealed final evaluation population `eval_pop_seed_999_SEALED` lock verified: `untouched_by_tuning=True`, `model_evaluations_run=0`, `151` SHA-256 digests recorded.

| Population | Seed | Role | Accounts | Transactions | Fraud Count (Rate) | Total Campaigns | Contract J |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| `dataset_v1_seed_42` | `42` | `research` | 10000 | 104924 | 1380 (1.32%) | 629 | 0.9552 |
| `dev_pop_seed_101` | `101` | `development` | 20000 | 208927 | 2707 (1.30%) | 1200 | 0.9544 |
| `dev_pop_seed_102` | `102` | `development` | 20000 | 208899 | 2745 (1.31%) | 1202 | 0.9555 |
| `eval_pop_seed_999_SEALED` | `999` | `untouched_final_evaluation` | 20000 | 209529 | 2699 (1.29%) | 1198 | 0.9533 |

## 3. Development Benchmark Across Configurable Scenarios (Held-Out `Test_Jun`, Mean ± Std)
Strict development-only run (`eval_pop_seed_999_SEALED` untouched). Thresholds calibrated per bank strictly on `Val_May` (`max_fpr=0.02`) and transferred unchanged to `Test_Jun`.

| Dev Population | Scenario ID | Target Pattern | Source Bank(s) | Arm | Recipient Emerging Recall | Recipient Transfer Gain (`R8-R4`) | Recipient Emerging AP | Recipient Known Macro Recall | Recipient Overall AP | Recipient FPR |
| --- | --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `dev_pop_seed_101` | `emerging_ato_axis_allbanks_v2` | `possible_account_takeover` | `Axis` | `fedavg_baseline` | 0.0208 ± 0.0208 | +0.0000 | 0.0127 | 0.3492 | 0.3144 | 0.0127 |
| `dev_pop_seed_101` | `emerging_ato_axis_allbanks_v2` | `possible_account_takeover` | `Axis` | `source_boost8x_fedprox` | 0.0859 ± 0.0230 | +0.0651 | 0.0219 | 0.3330 | 0.3113 | 0.0132 |
| `dev_pop_seed_101` | `emerging_ato_axis_allbanks_v2` | `possible_account_takeover` | `Axis` | `centralized_r8_ref` | 0.1300 ± 0.0585 | N/A | 0.0303 | 0.3428 | 0.3347 | 0.0118 |
| `dev_pop_seed_101` | `emerging_ato_sbi_hdfc_allbanks_v2` | `possible_account_takeover` | `SBI+HDFC` | `fedavg_baseline` | 0.0891 ± 0.0610 | +0.0565 | 0.0470 | 0.3733 | 0.3943 | 0.0151 |
| `dev_pop_seed_101` | `emerging_ato_sbi_hdfc_allbanks_v2` | `possible_account_takeover` | `SBI+HDFC` | `source_boost8x_fedprox` | 0.2506 ± 0.0079 | +0.2156 | 0.0785 | 0.3678 | 0.4233 | 0.0144 |
| `dev_pop_seed_101` | `emerging_ato_sbi_hdfc_allbanks_v2` | `possible_account_takeover` | `SBI+HDFC` | `centralized_r8_ref` | 0.2360 ± 0.0481 | N/A | 0.0907 | 0.3657 | 0.4129 | 0.0123 |
| `dev_pop_seed_101` | `emerging_rapid_burst_hdfc_allbanks_v2` | `rapid_burst` | `HDFC` | `fedavg_baseline` | 0.6573 ± 0.1160 | +0.0510 | 0.2231 | 0.2305 | 0.2971 | 0.0147 |
| `dev_pop_seed_101` | `emerging_rapid_burst_hdfc_allbanks_v2` | `rapid_burst` | `HDFC` | `source_boost8x_fedprox` | 0.7900 ± 0.0508 | +0.5598 | 0.3353 | 0.2240 | 0.3163 | 0.0142 |
| `dev_pop_seed_101` | `emerging_rapid_burst_hdfc_allbanks_v2` | `rapid_burst` | `HDFC` | `centralized_r8_ref` | 0.8204 ± 0.0117 | N/A | 0.3621 | 0.2415 | 0.3477 | 0.0136 |
| `dev_pop_seed_102` | `emerging_ato_axis_allbanks_v2` | `possible_account_takeover` | `Axis` | `fedavg_baseline` | 0.0303 ± 0.0031 | +0.0206 | 0.0164 | 0.3874 | 0.3218 | 0.0152 |
| `dev_pop_seed_102` | `emerging_ato_axis_allbanks_v2` | `possible_account_takeover` | `Axis` | `source_boost8x_fedprox` | 0.2528 ± 0.0449 | +0.2431 | 0.0482 | 0.3966 | 0.3434 | 0.0163 |
| `dev_pop_seed_102` | `emerging_ato_axis_allbanks_v2` | `possible_account_takeover` | `Axis` | `centralized_r8_ref` | 0.2271 ± 0.0155 | N/A | 0.0666 | 0.3834 | 0.3578 | 0.0120 |
| `dev_pop_seed_102` | `emerging_ato_sbi_hdfc_allbanks_v2` | `possible_account_takeover` | `SBI+HDFC` | `fedavg_baseline` | 0.2604 ± 0.1143 | +0.2476 | 0.0721 | 0.4124 | 0.4051 | 0.0175 |
| `dev_pop_seed_102` | `emerging_ato_sbi_hdfc_allbanks_v2` | `possible_account_takeover` | `SBI+HDFC` | `source_boost8x_fedprox` | 0.3666 ± 0.0287 | +0.3538 | 0.1044 | 0.4069 | 0.4297 | 0.0195 |
| `dev_pop_seed_102` | `emerging_ato_sbi_hdfc_allbanks_v2` | `possible_account_takeover` | `SBI+HDFC` | `centralized_r8_ref` | 0.2550 ± 0.1415 | N/A | 0.0827 | 0.4173 | 0.4191 | 0.0156 |
| `dev_pop_seed_102` | `emerging_rapid_burst_hdfc_allbanks_v2` | `rapid_burst` | `HDFC` | `fedavg_baseline` | 0.3262 ± 0.0154 | -0.0149 | 0.1367 | 0.2916 | 0.3018 | 0.0161 |
| `dev_pop_seed_102` | `emerging_rapid_burst_hdfc_allbanks_v2` | `rapid_burst` | `HDFC` | `source_boost8x_fedprox` | 0.4956 ± 0.0471 | +0.3038 | 0.2512 | 0.3174 | 0.3446 | 0.0137 |
| `dev_pop_seed_102` | `emerging_rapid_burst_hdfc_allbanks_v2` | `rapid_burst` | `HDFC` | `centralized_r8_ref` | 0.5266 ± 0.0345 | N/A | 0.2866 | 0.3114 | 0.3651 | 0.0134 |

## 4. Known-Pattern Recall & Average Precision Investigation Summary (`Val_May` Diagnostic)
- Primary bottleneck classification: **`FEATURE_OBSERVABILITY_AND_BAYES_OVERLAP_DOMINATE_CAPACITY`**
- Centralized `v1` (`33` features) `FedShieldMLP (64,32)` AP = `0.4287`; max capacity/loss (`mlp_64_32_focal`) AP = `0.4570` (`+0.0284`); best tree AP = `0.4663`.
- Causal `v2` candidate features (`+Group1 +Group2` behavioral + depositor-credit inflows) with `(64,32)` lift Centralized AP to `0.5075` (`+0.0789`) and FL `R8` pooled AP from `0.3722` to `0.4005` (`+0.0283`, or `0.4341` at `128,64`).
- Non-breaking stance: **33-feature `v1` & `FedShieldMLP (33->64->32->1)` remain frozen** while Person 2 builds CKKS encryption; candidate `v2` options require joint coordination.
