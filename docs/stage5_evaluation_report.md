# FedShield Stage 5 — Final Model Tuning & Held-Out `Test_Jun` Evaluation Report

**Config Version:** `1.0.0` ([`configs/stage5_final_config.json`](../configs/stage5_final_config.json))  
**Dataset & Feature Contract:** `dataset_v2` / `feature_contract_v1` (`v1.0.0`, `33` causal features, `bank_id` excluded via `DEC-005`)  
**Shared Model Contract:** `FedShieldMLP(33 -> 64 -> 32 -> 1, dropout=0.15)` (`4,289` params, `0` buffers via `DEC-008`)  
**Emerging Scenario:** `emerging_ato_v1` (`possible_account_takeover` at `Axis` -> recipients `HDFC`, `ICICI`, `Kotak`, `SBI` via `DEC-009`)  
**Held-Out Evaluation Set:** `Test_Jun` (`Jun 2026`, `20,117` rows, `289` fraud, `86` ATO, `1.4366%` prevalence)

> [!IMPORTANT]
> **Strict Non-Leakage & Threshold Freezing Guarantee:**  
> All Phase 5.1 tuning ran strictly with `include_test=False` on `Val_May` (`test_split_touched: false`). Every decision threshold (`max_fpr <= 0.02`) was calibrated exclusively on `Val_May` and transferred unchanged to held-out `Test_Jun`. Pooled/centralized models are tagged **`NON-PRIVATE POOLED REFERENCE`** (excluded from any privacy-preserving deployment claim). Person 2's Flower + TenSEAL CKKS arm remains **`PENDING_PERSON2_CKKS`** via `--ckks-json` (`person2_alias: recipient_ckks_after`) without fabricated encryption numbers.

---

## 1. Phase 5.1 — Validation-Only Tuning Summary (`Val_May`, `seed=42`)

Executed by [`src/fraud_ml/experiments/run_stage5_tuning.py`](../src/fraud_ml/experiments/run_stage5_tuning.py) (`199.862s` CPU, `test_split_touched = false`) -> [`evaluation/results/stage5_tuning_log.json`](../evaluation/results/stage5_tuning_log.json).

### 1.1 Federated Mitigation Sweep (`9` FL Trials, `R1..R8` from `initial_mlp_v1.pt`)

Pre-registered selection formula:
$$\text{Val Composite Score} = 0.45 \cdot \text{MeanRecipEmgRec} + 0.25 \cdot \text{WorstRecipEmgRec} + 0.15 \cdot \text{MeanRecipKnownMacro} + 0.15 \cdot \text{MeanRecipAP}$$
subject to the strict Tier-1 guardrail (`all 4 recipient known_macro_retention_delta >= -0.05` vs `R4` AND `mean_recipient_fpr <= 0.02`, falling back to mean retention `>= -0.05` only if no candidate passes strictly).

| Trial | Hyperparameters (`wt`, `ep`, `mu`, `lr`, `pw`) | `Axis` `R8` Wt | Strict Gate | Val Comp. Score | Recip. Mean ATO Rec | Worst Recip. ATO Rec | Recip. ATO AP | Gain vs `R4` | Known Macro | Mean Recip. AP | Val FPR | Forgetting Banks (`< -0.05`) |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `baseline_fedavg` | `sample`, `ep=2`, `mu=0.00`, `1e-3`, `50` | 0.0963 | `PASS` | 0.1210 | 0.0132 | 0.0000 (`HDFC`) | 0.0111 | -0.0163 | 0.3842 | 0.3829 | 0.0112 | `[]` (`SBI`: -0.0429) |
| `sample_fedavg_lr2e3_ep4` | `sample`, `ep=4`, `mu=0.00`, `2e-3`, `50` | 0.0963 | `PASS` | 0.1279 | 0.0279 | 0.0000 (`HDFC`) | 0.0190 | -0.0147 | 0.3779 | 0.3913 | 0.0078 | `[]` (`ICICI`: -0.0179) |
| **`sample_fedprox_mu05`** (*Best Unboosted*) | `sample`, `ep=4`, `mu=0.05`, `1e-3`, `50` | 0.0963 | **`PASS`** | **0.1404** | **0.0591** | 0.0000 (`HDFC`) | 0.0160 | -0.0015 | 0.3598 | 0.3991 | 0.0115 | `[]` (`SBI`: -0.0071) |
| `equal_client_fedavg` | `equal`, `ep=3`, `mu=0.00`, `1e-3`, `50` | 0.2000 | `MEAN_OK` | 0.1488 | 0.0738 | 0.0000 (`HDFC`) | 0.0152 | +0.0591 | 0.3824 | 0.3882 | 0.0133 | `['SBI']` (-0.0571) |
| `equal_client_fedprox` | `equal`, `ep=4`, `mu=0.05`, `1e-3`, `50` | 0.2000 | `MEAN_OK` | 0.1491 | 0.0772 | 0.0000 (`HDFC`) | 0.0173 | +0.0625 | 0.3625 | 0.4000 | 0.0125 | `['Kotak']` (-0.1000) |
| `equal_client_pw75_ep4` | `equal`, `ep=4`, `mu=0.01`, `2e-3`, `75` | 0.2000 | `MEAN_OK` | 0.1262 | 0.0279 | 0.0000 (`HDFC`) | 0.0221 | -0.0313 | 0.3738 | 0.3841 | 0.0050 | `['Kotak']` (-0.1400) |
| `source_boost2x_fedprox` | `boost=2x`, `ep=3`, `mu=0.01`, `1e-3`, `50` | 0.3333 | `MEAN_OK` | 0.1487 | 0.0772 | 0.0000 (`HDFC`) | 0.0181 | +0.0625 | 0.3616 | 0.3978 | 0.0129 | `['SBI']` (-0.0571) |
| `source_boost4x_fedprox` | `boost=4x`, `ep=3`, `mu=0.01`, `1e-3`, `50` | 0.5000 | `PASS` | 0.1450 | 0.0625 | 0.0000 (`HDFC`) | 0.0308 | +0.0478 | 0.3691 | 0.4098 | 0.0078 | `[]` (`SBI`: -0.0071) |
| **`source_boost8x_fedprox`** (**Tier-1 Winner**) | `boost=8x`, `ep=3`, `mu=0.01`, `1e-3`, `50` | **0.6667** | **`PASS`** | **0.4049** | **0.4366** | **0.3529 (`Kotak`)** | **0.0633** | **+0.4219** | **0.3696** | **0.4316** | **0.0137** | **`[]`** (`SBI`: -0.0143) |

- **Why `source_boost8x_fedprox` Cleanly Passed Tier-1 Selection (`fedavg_tuned`):** On the clean `dataset_v2` splits, unboosted `sample` (`9.63%` `Axis` weight) and `equal` (`20%` `Axis` weight) averaging drown `Axis`'s `4 -> 21 -> 34 -> 46` confirmed ATO rows (`R5..R8`) beneath `80%–90.4%` zero-ATO recipient updates, leaving `worst_recipient_emerging_recall = 0.0000` (`HDFC`) across all unboosted runs—while `equal_client_fedavg`, `equal_client_fedprox`, `equal_client_pw75_ep4`, and `source_boost2x_fedprox` fail the strict per-bank forgetting gate (`SBI` `-0.0571` or `Kotak` `-0.1000` / `-0.1400`). By activating `source_boost=8.0` after `Axis` confirms emerging ATO (`w_Axis: 0.2000 -> 0.6667`, `0.0833` per recipient in `R5..R8`) alongside mild proximal regularization (`fedprox_mu=0.01`, `lr=0.001`, `local_epochs=3`, `max_pos_weight=50.0`), **`source_boost8x_fedprox`** achieves **zero forgetting banks** (`SBI -0.0143`, `HDFC 0.0000`, `Kotak 0.0000`, `ICICI +0.0271`), lifts `Val Composite Score` to **`0.4049`** (`0.4366` mean recipient ATO recall, `0.3529` worst-recipient floor at `Kotak`, `0.2381` source `Axis` ATO recall), and cuts across all 4 recipients (`HDFC 0.4000`, `ICICI 0.3684`, `Kotak 0.3529`, `SBI 0.6250`).
- **Explicit Best Unboosted FL & Proposal Section 05 Privacy Trade-Off:** The best pure unboosted FL configuration without confirmation-triggered reweighting is **`sample_fedprox_mu05`** (`best_unboosted_fl`, `strict_per_bank_and_fpr_pass`, `Val Composite Score = 0.1404`, `Mean Recip. ATO Recall = 0.0591`, `Worst = 0.0000`, `Known Macro = 0.3598`, `Mean Recip. AP = 0.3991`, `Val FPR = 0.0115`). Note the **`Proposal §05` privacy trade-off**: although `source_boost8x_fedprox` uses a 100% scalar-linear CKKS-compatible weighted sum $\sum_i w_i \cdot \text{Enc}(\theta_i)$, transitioning `Axis`'s boost weight at `R5` exposes confirmation timing to the aggregation coordinator unless protected via secure/oblivious weighting.

### 1.2 Reference MLP (`5` Trials) & Classical Baseline Checks (`7` Trials) on `Val_May`

- **Centralized `R8` Source-Confirmed MLP Sweep** (`0.50 * pooled_val_ap + 0.50 * pooled_val_emerging_recall`, `fpr <= 0.02`):

| Trial | Hyperparameters (`epochs`, `lr`, `max_pos_weight`) | Selection Score | Pooled `Val_May` AP | Pooled ROC-AUC | Pooled ATO Rec | Pooled FPR | Mean Recip. ATO Rec | Worst Recip. ATO |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `mlp_ep12_lr1e3_pw50` | `ep=12`, `lr=1e-3`, `pw=50` | 0.3415 | 0.3896 | 0.9301 | 0.2933 | 0.0172 | 0.3018 | 0.2500 |
| `mlp_ep10_lr1e3_pw25` | `ep=10`, `lr=1e-3`, `pw=25` | 0.3488 | 0.3909 | 0.9305 | 0.3067 | 0.0192 | 0.3165 | 0.2500 |
| `mlp_ep15_lr1e3_pw50` | `ep=15`, `lr=1e-3`, `pw=50` | 0.3387 | 0.3841 | 0.9296 | 0.2933 | 0.0197 | 0.2706 | 0.1250 |
| **`mlp_ep15_lr2e3_pw50`** (**Selected**) | `ep=15`, `lr=2e-3`, `pw=50` | **0.3521** | 0.3842 | 0.9268 | **0.3200** | 0.0194 | 0.2887 | 0.2105 |
| `mlp_ep20_lr2e3_pw25` | `ep=20`, `lr=2e-3`, `pw=25` | 0.3046 | 0.3826 | 0.9242 | 0.2267 | 0.0198 | 0.2246 | 0.0000 |

  - Selected `mlp_ep15_lr2e3_pw50` achieves `Val_May` `Mean Recip. AP = 0.4272`, `Mean Recip. Known Macro = 0.4107` (and `Axis R8` local diagnostic `AP = 0.2557`, `ATO Rec = 0.1905`, `FPR = 0.0041`).

- **Centralized Classical Baseline Checks (`7` Trials, `Val_May`, `fpr <= 0.02`):**

| Family | Trial | Hyperparameters | FPR Gate (`<= 0.02`) | `Val_May` AP | ROC-AUC | Op. F1 | Val FPR | ATO Rec | Known Macro |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| `xgboost` | `xgb_d5_lr005` | `n=200`, `depth=5`, `lr=0.05` | `PASS` | 0.4663 | 0.9417 | 0.3455 | 0.0195 | 0.4533 | 0.5170 |
| **`xgboost`** | **`xgb_d4_lr005`** (**Selected**) | `n=200`, `depth=4`, `lr=0.05` | **`PASS`** | **0.4749** | **0.9417** | **0.3456** | **0.0193** | **0.4267** | **0.5192** |
| `xgboost` | `xgb_d4_lr010` | `n=200`, `depth=4`, `lr=0.10` | `PASS` | 0.4663 | 0.9437 | 0.3636 | 0.0169 | 0.4000 | 0.5195 |
| `xgboost` | `xgb_d5_lr010` | `n=200`, `depth=5`, `lr=0.10` | `PASS` | 0.4506 | 0.9416 | 0.3277 | 0.0191 | 0.3733 | 0.4950 |
| `logistic_regression` | `lr_c1_0` | `C=1.0`, `balanced`, `max_iter=1000` | `PASS` | 0.3930 | 0.9358 | 0.3397 | 0.0195 | 0.3867 | 0.5668 |
| **`logistic_regression`** | **`lr_c0_1`** (**Selected**) | `C=0.1`, `balanced`, `max_iter=1000` | **`PASS`** | **0.4014** | **0.9358** | **0.3380** | **0.0197** | **0.3867** | **0.5668** |
| **`random_forest`** | **`rf_d12_n200`** (**Selected**) | `n=200`, `depth=12`, `balanced` | **`PASS`** | **0.4522** | **0.9391** | **0.3363** | **0.0199** | **0.4400** | **0.4841** |

---

## 2. Phase 5.2–5.3 — Held-Out `Test_Jun` Multi-Seed Comparison (`seeds = 42, 43, 44`)

Executed by [`src/fraud_ml/experiments/run_stage5_evaluation.py`](../src/fraud_ml/experiments/run_stage5_evaluation.py) (`258.844s` CPU) -> [`evaluation/results/stage5_test_results.json`](../evaluation/results/stage5_test_results.json).

![Stage 5 Model Comparison](plots/stage5_model_comparison.svg)

*Figure 1 — Held-out `Test_Jun` model comparison (`stage5_model_comparison.svg`): `fedavg_tuned` (`source_boost8x_fedprox`, `FEDERATED` badge) lifts 3-seed Overall AP to `0.289±0.007`, Known Macro Recall to `0.365±0.001`, and Recipient Emerging ATO Recall to `0.185±0.022` (over 8× `fedavg_baseline`'s `0.023` and surpassing `centralized_source_confirmed_ref`'s `0.160±0.011`), while May->June distribution drift nudges frozen `Val_May` pooled FPR to `2.28%` (`2.17%` mean recipient FPR).*

| Arm | Privacy Scope | Seeds | Pooled `Test_Jun` AP | ROC-AUC | Op. F1 | Test FPR | Source `Axis` ATO Rec | Mean Recip. ATO Rec | Worst Recip. ATO | Mean Recip. Known Macro | Mean Recip. AP | Mean Recip. FPR |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `logistic_regression` | `NON-PRIVATE POOLED REFERENCE` | 1 (`42`) | `0.4124` | `0.9373` | `0.2923` | `0.0337` | `0.3846` | `0.3003` | `0.2727` | **`0.5895`** | `0.4583` | `0.0234` |
| `random_forest` | `NON-PRIVATE POOLED REFERENCE` | 1 (`42`) | **`0.4743`** | `0.9420` | `0.4048` | **`0.0158`** | `0.3462` | `0.2378` | `0.1429` | `0.4836` | `0.4770` | `0.0141` |
| `xgboost` | `NON-PRIVATE POOLED REFERENCE` | 1 (`42`) | `0.4648` | **`0.9465`** | **`0.4118`** | `0.0181` | **`0.4615`** | `0.2516` | `0.0000` | `0.5581` | **`0.4957`** | **`0.0093`** |
| `local_only_before` | `BANK-LOCAL SILO (NO COLLABORATION)` | 3 (`42-44`) | `0.2367 ± 0.0159` | `0.8359 ± 0.0030` | `0.2406 ± 0.0044` | `0.0224 ± 0.0005` | `0.0000 ± 0.0000` | `0.0465 ± 0.0342` | `0.0000 ± 0.0000` | `0.3730 ± 0.0127` | `0.3096 ± 0.0078` | `0.0198 ± 0.0023` |
| `fedavg_baseline` (`R8`) | `FEDERATED PLAINTEXT (STAGE 4 R8)` | 3 (`42-44`) | `0.2540 ± 0.0082` | `0.8131 ± 0.0018` | `0.2679 ± 0.0031` | `0.0185 ± 0.0011` | `0.0000 ± 0.0000` | `0.0227 ± 0.0000` | `0.0000 ± 0.0000` | `0.3548 ± 0.0035` | `0.3248 ± 0.0040` | `0.0151 ± 0.0010` |
| **`fedavg_tuned` (`R8`)** | **`FEDERATED PLAINTEXT (STAGE 5 WINNER R8)`** | 3 (`42-44`) | **`0.2887 ± 0.0073`** | **`0.9094 ± 0.0009`** | **`0.2834 ± 0.0057`** | `0.0228 ± 0.0008` | **`0.3333 ± 0.0181`** | **`0.1851 ± 0.0215`** | **`0.1082 ± 0.0245`** | **`0.3652 ± 0.0012`** | **`0.3417 ± 0.0060`** | `0.0217 ± 0.0003` |
| `centralized_source_confirmed_ref` | `NON-PRIVATE POOLED REFERENCE (R8 CONFIRMED)` | 3 (`42-44`) | `0.3434 ± 0.0165` | `0.9160 ± 0.0019` | `0.3287 ± 0.0057` | `0.0197 ± 0.0008` | `0.3590 ± 0.0790` | `0.1596 ± 0.0111` | `0.0714 ± 0.0000` | `0.4084 ± 0.0058` | `0.4073 ± 0.0059` | `0.0136 ± 0.0005` |
| `centralized_pooled_ref` | `NON-PRIVATE POOLED REFERENCE (FULL TRAIN)` | 3 (`42-44`) | `0.4101 ± 0.0297` | `0.9392 ± 0.0006` | `0.3615 ± 0.0046` | `0.0219 ± 0.0007` | `0.3974 ± 0.0363` | `0.2124 ± 0.0551` | `0.0476 ± 0.0673` | `0.5657 ± 0.0094` | `0.4612 ± 0.0110` | `0.0185 ± 0.0008` |
| `ckks_fedavg_after` | `FEDERATED CKKS ENCRYPTED` | — | *`PENDING_PERSON2_CKKS`* | — | — | — | — | — | — | — | — | — |

- **3-Seed Transfer & Adaptation Summary (`multi_seed_transfer_summary`):** `fedavg_tuned` achieves **`+0.1732 ± 0.0202`** recipient ATO gain vs `R4` (`+0.1672 ± 0.0215` vs `R3`, `+0.1385 ± 0.0205` vs `local_only_before`), retains known patterns within **`-0.0057 ± 0.0012`** vs `R4`, and achieves `>= +0.05` adaptation on **`3/3` seeds** (`adaptation_delay_total_rounds = 4.0`, i.e., `3` post-release rounds from `R5` to `R8`). `fedavg_baseline` records `0/3` adaptation (`+0.0049` vs `R4`, `-0.0238 ± 0.0342` vs `local_only_before`, known delta `-0.0161 ± 0.0035`).

### 2.1 Classical Oracle Fixed-FPR Curves, 5-Bank Local Silos & `Axis` Local Progression (`Test_Jun`, `seed=42`)

- **Centralized Fixed-FPR Oracle Curves (`1% / 2% / 5%` FPR on `Test_Jun`):**

| Model | Oracle Recall @ `1%` / `2%` / `5%` FPR | Frozen `Val_May` Thr | Pooled `Test_Jun` Prec | Pooled `Test_Jun` Rec | Pooled `Test_Jun` FPR | Confusion (`TP / FP / FN / TN`) |
|---|---:|---:|---:|---:|---:|---|
| `logistic_regression` (`lr_c0_1`) | `0.5260 / 0.5433 / 0.6021` | `0.781802` | `0.1969` | `0.5675` | `0.0337` | `164 / 669 / 125 / 19,159` |
| `random_forest` (`rf_d12_n200`) | `0.4948 / 0.5536 / 0.6332` | `0.524013` | **`0.3276`** | `0.5294` | **`0.0158`** | `153 / 314 / 136 / 19,514` |
| `xgboost` (`xgb_d4_lr005`) | **`0.5571 / 0.5813 / 0.6401`** | `0.668670` | `0.3188` | **`0.5813`** | `0.0181` | **`168 / 359 / 121 / 19,469`** |

- **Bank-Local Classical Baselines (`local_bank_summary`, 5 private full `train` silos):**
  - `logistic_regression`: mean all-bank AP `0.3571`, mean recipient AP `0.3666`, recipient ATO recall `0.3271` (worst `0.2727` `ICICI`), `Axis` ATO `0.3462`, recipient known macro `0.4502`, mean recipient FPR `0.0292` (May->June drift pushes all 4 recipients above 2%: `HDFC 0.0328`, `ICICI 0.0269`, `Kotak 0.0223`, `SBI 0.0348`).
  - `random_forest`: mean all-bank AP `0.3840`, mean recipient AP `0.3933`, recipient ATO recall `0.1843` (worst `0.0000` `SBI`), `Axis` ATO `0.3077`, recipient known macro `0.4057`, mean recipient FPR `0.0156`.
  - `xgboost`: mean all-bank AP `0.3513`, mean recipient AP `0.3534`, recipient ATO recall `0.1794` (worst `0.0000` `SBI`), `Axis` ATO `0.2692`, recipient known macro `0.3434`, mean recipient FPR `0.0167`.
- **`Axis` Local Progression (`R4 -> R8`, 3-seed `source_local_progression_summary`):** Training `Axis` alone from `R4` (`0` ATO) to `R8` (`46` confirmed `Axis` ATO) lifts `Axis` ATO recall **`0.0000 ± 0.0000` -> `0.3077 ± 0.0314`** (`+0.3077 ± 0.0314`; `0.2692` / `0.3077` / `0.3462` across seeds `42/43/44`; canonical `seed=42` `Axis` local `R4 -> R8` emerging AP `0.0123 -> 0.1726`, overall AP `0.1424 -> 0.2914`).

---

## 3. Precision-Recall Curves & Round-by-Round `R1..R8` Adaptation (`Test_Jun`)

![Stage 5 Precision-Recall Curves](plots/stage5_pr_curves.svg)

*Figure 2 — Canonical `seed=42` `Test_Jun` Precision-Recall curves (`stage5_pr_curves.svg`): `fedavg_tuned` (`AP 0.2803`) improves over both `local_only_before` (`AP 0.2311`) and `fedavg_baseline` (`AP 0.2517`), narrowing the gap toward the non-private `centralized_source_confirmed_ref` (`AP 0.3257`), `centralized_pooled_ref` (`0.4387`), and tree/linear pooled references (`random_forest 0.4743`, `xgboost 0.4648`, `logistic_regression 0.4124`) above the `0.014` (`1.4366%`) prevalence baseline.*

![Stage 5 Round Adaptation & Known Retention](plots/stage5_round_adaptation.svg)

*Figure 3 — 3-seed `R1..R8` adaptation dynamics on `Test_Jun` (`stage5_round_adaptation.svg`): `fedavg_tuned` (`source_boost8x_fedprox`) tracks `fedavg_baseline` closely through `R7` (`0.000–0.018` recipient ATO recall as `Axis` accumulates `4 -> 21 -> 34/35` confirmed ATO rows) before jumping sharply at `R8` (`46` `Axis` ATO rows) to `0.185 ± 0.022` recipient ATO recall (vs `0.023` baseline), while holding known-pattern macro recall steady near the `0.371` `R4` reference (`0.365 ± 0.001` at `R8`).*

| Round (`Axis` Confirmed ATO) | `fedavg_baseline` Recip. ATO Rec | `fedavg_baseline` Known Macro | `fedavg_baseline` Recip. AP | `fedavg_tuned` Recip. ATO Rec | `fedavg_tuned` Worst ATO | `fedavg_tuned` Known Macro | `fedavg_tuned` Recip. AP | `fedavg_tuned` `Axis` ATO | `fedavg_tuned` Recip. FPR |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `R1` (`T0_JanFeb`, `0` ATO) | `0.0000 ± 0.0000` | `0.3214 ± 0.0014` | `0.2416` | `0.0000 ± 0.0000` | `0.0000` | `0.3155 ± 0.0028` | `0.2456` | `0.0000 ± 0.0000` | `0.0110` |
| `R2` (`T0_JanFeb`, `0` ATO) | `0.0179 ± 0.0000` | `0.3437 ± 0.0076` | `0.2386` | `0.0119 ± 0.0084` | `0.0000` | `0.3484 ± 0.0083` | `0.2448` | `0.0000 ± 0.0000` | `0.0147` |
| `R3` (`T0_JanFeb`, `0` ATO) | `0.0179 ± 0.0000` | `0.3662 ± 0.0067` | `0.2505` | `0.0179 ± 0.0000` | `0.0000` | `0.3654 ± 0.0079` | `0.2605` | `0.0000 ± 0.0000` | `0.0177` |
| `R4` (Lag `0` ATO) | `0.0179 ± 0.0000` | `0.3709 ± 0.0000` | `0.2582` | `0.0119 ± 0.0084` | `0.0000` | `0.3709 ± 0.0000` | `0.2747` | `0.0000 ± 0.0000` | `0.0166` |
| `R5` (`4` `Axis` ATO) | `0.0000 ± 0.0000` | `0.3625 ± 0.0017` | `0.2738` | `0.0060 ± 0.0084` | `0.0000` | `0.3701 ± 0.0012` | `0.2818` | `0.0000 ± 0.0000` | `0.0170` |
| `R6` (`21` `Axis` ATO) | `0.0119 ± 0.0084` | `0.3622 ± 0.0068` | `0.2885` | `0.0179 ± 0.0000` | `0.0000` | `0.3546 ± 0.0152` | `0.2826` | `0.0000 ± 0.0000` | `0.0157` |
| `R7` (`34–35` `Axis` ATO) | `0.0152 ± 0.0107` | `0.3598 ± 0.0099` | `0.3034` | `0.0179 ± 0.0146` | `0.0000` | `0.3506 ± 0.0039` | `0.3126` | `0.0385 ± 0.0544` | `0.0165` |
| **`R8` (`46` `Axis` ATO)** | **`0.0227 ± 0.0000`** | **`0.3548 ± 0.0035`** | **`0.3248`** | **`0.1851 ± 0.0215`** | **`0.1082 ± 0.0245`** | **`0.3652 ± 0.0012`** | **`0.3417`** | **`0.3333 ± 0.0181`** | **`0.0217`** |

![Stage 5 Per-Bank & Per-Pattern Heatmap](plots/stage5_per_bank_heatmap.svg)

*Figure 4 — 3-seed per-bank × 6-pattern recall and Overall AP heatmap on `Test_Jun` (`stage5_per_bank_heatmap.svg`): `fedavg_tuned` improves `possible_account_takeover` recall across every silo vs. `local_only_before` (`Axis 0.333 [+0.333]`, `HDFC 0.143 [+0.048]`, `ICICI 0.121 [+0.030]`, `Kotak 0.286 [+0.286]`, `SBI 0.190 [+0.190]`) and lifts `Overall AP` on 4/5 banks (`Axis 0.267 [+0.124]`, `ICICI 0.391 [+0.016]`, `Kotak 0.477 [+0.077]`, `SBI 0.162 [+0.063]`; `HDFC 0.338 [-0.027]`), while silo-blind `fan_in` and `possible_mule_network` stay `0.000` across bank-local features.*

- **3-Seed Per-Bank `fedavg_tuned` `Test_Jun` Breakdown (`bank_pattern_breakdown`):**
  - `Axis` (Source, `26` ATO): AP `0.2665 ± 0.0019`, FPR `0.0241`, ATO Recall **`0.3333 ± 0.0181`**, `rapid_burst 0.8000`, `fan_out 0.7500`, `abnormal_spending 0.3333`, `fan_in 0.0000`.
  - `HDFC` (`7` ATO): AP `0.3376 ± 0.0082`, FPR `0.0138`, ATO Recall **`0.1429 ± 0.0000`**, `rapid_burst 0.7778`, `abnormal_spending 0.4444`, `fan_in 0.0000`, `mule 0.0000`.
  - `ICICI` (`11` ATO): AP `0.3905 ± 0.0126`, FPR `0.0190`, ATO Recall **`0.1212 ± 0.0429`**, `rapid_burst 0.7857`, `fan_out 0.7143`, `abnormal_spending 0.4375`, `fan_in 0.0000`, `mule 0.0000`.
  - `Kotak` (`28` ATO): AP **`0.4768 ± 0.0045`**, FPR `0.0303`, ATO Recall **`0.2857 ± 0.0505`**, `rapid_burst 0.8095`, `fan_out 0.7500`, `abnormal_spending 0.3333`, `fan_in 0.0000`, `mule 0.0000`.
  - `SBI` (`14` ATO): AP `0.1620 ± 0.0078`, FPR `0.0236`, ATO Recall **`0.1905 ± 0.0337`**, `rapid_burst 0.8571`, `abnormal_spending 0.3103`, `fan_in 0.0000`.

---

## 4. Honest Assessment of Positive & Negative Findings

1. **`source_boost8x_fedprox` Delivers Strong Cross-Bank Emerging ATO Transfer Without Known-Fraud Forgetting:** Raising `Axis`'s post-confirmation aggregation weight from `9.6%` (`baseline`) / `20%` (`equal`) to `66.67%` (`source_boost=8.0` vs `0.0833` per recipient) with mild `FedProx (mu=0.01)` lifts 3-seed `Test_Jun` recipient emerging ATO recall **8.1×** over `fedavg_baseline` (`0.1851 ± 0.0215` vs `0.0227 ± 0.0000`), raises the worst-recipient floor from `0.0000` to `0.1082 ± 0.0245`, achieves `+0.05` adaptation on `3/3` seeds (`total_delay = 4.0` rounds), boosts `Axis` ATO recall to `0.3333 ± 0.0181`, and exceeds `centralized_source_confirmed_ref` `R8` on recipient ATO recall (`0.1851` vs `0.1596 ± 0.0111`) with minimal known-pattern drift (`-0.0057 ± 0.0012` vs `R4`).
2. **Honest Trade-Off — Post-Confirmation Source Boost Privacy Consideration (`Proposal §05`):** Whereas pure unboosted FL (`best_unboosted_fl = sample_fedprox_mu05`, `Val Comp = 0.1404`, `Val Recip ATO = 0.0591`, `Worst = 0.0000`) uses fixed data-size ratios, `source_boost8x_fedprox` changes `Axis`'s scalar multiplier from `0.20` to `0.6667` upon confirmation release at `R5`. Although the aggregation itself stays 100% scalar-linear for CKKS (`sum_i w_i * Enc(theta_i)`), exposing confirmation-triggered weight changes leaks when `Axis` confirmed emerging fraud unless shielded by secure weighting (`Proposal §05`).
3. **Honest Negative Result — May->June Temporal Drift Nudges Frozen `Val_May` Thresholds Slightly Above `2.0%`:** Calibrating strictly on `Val_May` (`max_fpr <= 0.02`, e.g., `1.37%` recipient mean and `1.86–1.98%` pooled FPR for `fedavg_tuned`) and freezing thresholds unchanged onto `Test_Jun` exposes genuine May->June traffic shift: `fedavg_tuned` moves to **`2.28%` (`0.0228 ± 0.0008`) pooled FPR** and **`2.17%` (`0.0217 ± 0.0003`) recipient mean FPR** (driven by `Kotak 0.0300–0.0309`, `SBI 0.0227–0.0241`, and `Axis 0.0217–0.0282`, while `HDFC 0.0134–0.0141` and `ICICI 0.0179–0.0199` stay under `2.0%`); `logistic_regression` similarly shifts to `3.37%` pooled (`2.34%` recipient), `local_only_before` to `2.24%` pooled (`1.98%` recipient), and `centralized_pooled_ref` to `2.19%` pooled (`1.85%` recipient), whereas `random_forest` (`1.58%`), `xgboost` (`1.81%`), `fedavg_baseline` (`1.85%`), and `centralized_source_confirmed_ref` (`1.97%`) stay under `2.0%`.
4. **Honest Negative Result — Confirmation-Volume Lag (`R5..R7`) & Cross-Bank Structural Blindness:** Even under `8x` boosting, `fedavg_tuned` requires until `R8` (`46` confirmed `Axis` ATO rows) for recipient ATO recall to surge (`R5–R7` stay at `0.0060–0.0179` with `4–35` ATO rows), and bank-local silos remain blind to cross-bank `fan_in` (`0.0000` recall) and `possible_mule_network` (`0.0000` recall). Live TenSEAL CKKS noise and communication latency for `ckks_fedavg_after` remain **`PENDING_PERSON2_CKKS`**.

---

## 5. Reproducibility Commands & CKKS Integration Hook

```powershell
# Phase 5.1 — Validation-only tuning (Val_May ONLY; include_test=False)
.\.venv\Scripts\python.exe -m src.fraud_ml.experiments.run_stage5_tuning

# Phase 5.2–5.4 — Multi-seed Test_Jun evaluation, ablations, errors & 5 SVGs
.\.venv\Scripts\python.exe -m src.fraud_ml.experiments.run_stage5_evaluation

# Optional — Once Person 2 runs Flower + TenSEAL CKKS on identical manifests:
.\.venv\Scripts\python.exe -m src.fraud_ml.experiments.run_stage5_evaluation --ckks-json path\to\ckks_results.json
```
