# FedShield Stage 5 Phase 5.4 — Ablations, Error Analysis & Threats to Validity

**Evaluation Scope:** Held-out `Test_Jun` (`20,117` rows, `289` fraud, `86` `possible_account_takeover`, `seed=42`) using strictly frozen `Val_May` (`<= 2%` FPR) thresholds  
**Source JSON:** [`evaluation/results/stage5_ablations_error_analysis.json`](../evaluation/results/stage5_ablations_error_analysis.json)

![Feature Ablations and Error Analysis](plots/stage5_ablation_and_errors.svg)

*Figure 1 — Stage 5 feature-group ablation & error diagnostics (`stage5_ablation_and_errors.svg`): Left panel shows clean-retraining `Δ Overall AP` and `Δ Emerging ATO Recall` against the full `33`-feature `R8` reference (`beneficiary_novelty` `#1` `-0.084` AP; `velocity_burst_windows` `-0.070` ATO recall). Right panel breaks down `fedavg_tuned` `Test_Jun` errors (`FN=173` across `6` patterns; `FP=394` with **amber** bars highlighting unseen-beneficiary hard negatives `new_beneficiary_only` `168 [43%]` and `new_benef + zscore>=2` `14 [4%]`, plus per-bank FP/FN tiles).*

---

## 1. Feature-Group Ablation Study (`Test_Jun`, `seed=42`)

### 1.1 Clean Retraining Ablations (`centralized_source_confirmed_ref` `R8`, `FedShieldMLP`)

Baseline Full Model (`33` features, `val_threshold = 0.652775`):  
`Overall AP = 0.3257` | `ROC-AUC = 0.9178` | `Emerging ATO Recall = 0.2791` (`Recip. Mean = 0.1477`) | `Known Macro Recall = 0.4508` | `Test FPR = 0.0206`

| Ablated Feature Group | # Cols | Overall AP | Δ Overall AP | Emerging ATO Recall | Δ ATO Recall | Mean Recip. ATO Rec | Known Macro Recall | Δ Known Macro | Test FPR | `Val_May` Thr |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`beneficiary_novelty`** (`is_new_beneficiary`) | 1 | **0.2421** | **`-0.0836`** | 0.2791 | `+0.0000` | 0.2062 (`+0.0584`) | 0.4179 | `-0.0329` | 0.0202 | 0.405562 |
| **`receiver_fan_in`** (`1h/24h` fan-in & sum) | 3 | 0.2863 | `-0.0394` | 0.3140 | `+0.0349` | 0.1526 (`+0.0049`) | **0.3897** | **`-0.0611`** | 0.0214 | 0.670600 |
| **`velocity_burst_windows`** (`1h/24h` tx/amt/dist-recv) | 6 | 0.2931 | `-0.0326` | **0.2093** | **`-0.0698`** | **0.0852 (`-0.0625`)** | 0.4365 | `-0.0143` | 0.0203 | 0.654608 |
| **`sender_history_deviation`** (prior count, z-score, ratio, gap) | 5 | 0.2972 | `-0.0285` | 0.3023 | `+0.0233` | 0.1883 (`+0.0406`) | 0.4637 | `+0.0129` | 0.0234 | 0.543400 |
| **`cyclical_time`** (`hour`/`dow` sin/cos) | 4 | 0.3082 | `-0.0175` | 0.3256 | `+0.0465` | 0.2330 (`+0.0852`) | 0.4337 | `-0.0171` | 0.0182 | 0.621510 |
| **`amount_scale`** (`amount`, `log_amount`) | 2 | 0.3266 | `+0.0009` | 0.2791 | `+0.0000` | 0.1794 (`+0.0317`) | 0.4286 | `-0.0222` | 0.0182 | 0.637880 |
| **`rail_and_category`** (`tx_type_*`, `mcat_*`) | 12 | 0.3459 | `+0.0202` | 0.3721 | `+0.0930` | 0.2606 (`+0.1128`) | 0.5312 | `+0.0803` | 0.0196 | 0.596629 |

### 1.2 Inference Zero-Masking Sensitivity (`fedavg_tuned` `R8`, `seed=42`)

Baseline Full Model (`fedavg_tuned` `R8`, `Overall AP = 0.2803`, `Emerging ATO Recall = 0.2791`, `Mean Recip. ATO Recall = 0.1656`, `Known Macro Recall = 0.3870`, `Test FPR = 0.0225`):

| Zero-Masked Group | # Cols | Overall AP | Δ Overall AP | Emerging ATO Recall | Δ ATO Recall | Mean Recip. ATO Rec | Δ Recip. ATO | Known Macro Recall | Δ Known Macro | Test FPR | Masked `Val_May` Thr |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`velocity_burst_windows`** | 6 | **0.2267** | **`-0.0536`** | **0.0000** | **`-0.2791`** | **0.0000** | **`-0.1656`** | 0.3652 | `-0.0218` | 0.0174 | 0.640409 |
| **`beneficiary_novelty`** | 1 | 0.2370 | `-0.0433` | 0.2907 | `+0.0116` | 0.1883 | `+0.0227` | 0.3816 | `-0.0054` | 0.0204 | 0.250048 |
| **`receiver_fan_in`** | 3 | 0.2554 | `-0.0249` | 0.3256 | `+0.0465` | 0.0852 | `-0.0804` | 0.3816 | `-0.0054` | 0.0256 | 0.615327 |
| **`sender_history_deviation`** | 5 | 0.2606 | `-0.0197` | **0.0465** | **`-0.2326`** | **0.0089** | **`-0.1567`** | 0.3734 | `-0.0136` | 0.0239 | 0.637924 |
| **`rail_and_category`** | 12 | 0.2709 | `-0.0094` | 0.1279 | `-0.1512` | 0.0893 | `-0.0763` | 0.3921 | `+0.0051` | 0.0235 | 0.782566 |
| **`amount_scale`** | 2 | 0.2826 | `+0.0023` | 0.2674 | `-0.0116` | 0.1656 | `0.0000` | 0.3842 | `-0.0028` | 0.0209 | 0.634814 |
| **`cyclical_time`** | 4 | 0.2873 | `+0.0070` | 0.2791 | `0.0000` | 0.2102 | `+0.0446` | 0.3844 | `-0.0026` | 0.0227 | 0.643609 |

- **Ablation Takeaway:** In clean retraining, **`beneficiary_novelty`** (`is_new_beneficiary`) drives the single largest drop in Overall AP (**`-0.0836`**), **`receiver_fan_in`** drives the second-largest AP drop (`-0.0394`) and largest known-fraud drop (**`-0.0611`**), and **`velocity_burst_windows`** causes the largest emerging ATO recall loss (**`-0.0698` pooled / `-0.0625` recipient mean**), while removing the 12 sparse `rail_and_category` one-hot columns modestly raises `R8` reference performance (`+0.0202` AP, `+0.0930` ATO recall). Under federated inference masking (`fedavg_tuned`), zeroing `velocity_burst_windows` collapses ATO recall completely to **`0.0000` (`-0.2791`)** and zeroing `sender_history_deviation` drops it to **`0.0465` (`-0.2326`)**, confirming that `fedavg_tuned` relies heavily on temporal burst + deviation interactions alongside `is_new_beneficiary` (`-0.0433` AP).

### 1.3 FL Hyperparameter Sensitivity on `Val_May` (`stage5_tuning_log.json`)

- **`sample_fedprox_mu05` (`best_unboosted_fl`, `Axis` weight `0.0963`, `mu=0.05`, `ep=4`):** Adding `FedProx` (`mu=0.05`) and `4` local epochs over `baseline_fedavg` (`ep=2`, `mu=0.0`) lifts `Val Composite Score` from `0.1210` to **`0.1404`** and recipient ATO recall from `0.0132` to `0.0591` with **zero forgetting banks** (`strict_per_bank_and_fpr_pass`), yet `HDFC` stays at `0.0000` ATO recall because `90.37%` of aggregation weight resides in zero-ATO recipients.
- **`equal_client_fedprox` (`1/K = 0.20` per bank, `mu=0.05`, `ep=4`):** Raising `Axis` weight to `0.20` pushes `Val Composite Score` to `0.1491` (`0.0772` recipient ATO recall) and `Mean Recip AP` to `0.4000`, but still leaves `HDFC = 0.0000` and triggers localized forgetting on `Kotak` (`-0.1000` known retention delta vs `R4`, failing strict Tier-1 gate; `equal_client_pw75_ep4` drops further to `-0.1400` on `Kotak` and `0.0279` ATO recall).
- **`source_boost8x_fedprox` (`source_boost=8.0` in `R5..R8`, `Axis` weight `0.6667`, `mu=0.01`, `ep=3`):** At `2x` (`Axis` `0.3333`) `SBI` forgets (`-0.0571`); at `4x` (`0.5000`) forgetting clears (`[]`) with `0.0625` ATO recall; at **`8x` (`0.6667`)**, `Axis` emerging ATO gradients propagate cleanly across all four recipient silos without eroding known fraud (`[]` forgetting, `worst = -0.0143` at `SBI`), surging to **`Val Composite Score = 0.4049`**, **`Mean Recip. ATO Recall = 0.4366`**, and **`Worst Recip. ATO = 0.3529` (`Kotak`)**—subject to `Proposal §05` secure weighting so confirmation timing is not exposed.

---

## 2. Error Anatomy on Held-Out `Test_Jun` (`seed=42`)

### 2.1 Per-Bank Confusion Matrices (`fedavg_tuned`, `Val_May`-Frozen Thresholds)

| Bank | Test Rows (`Positives`) | `Val_May` Thr | `TP` | `FP` | `FN` | `TN` | `Test FPR` | Precision | Recall | Test AP | ATO Recall | Known Macro |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`Axis`** *(Source)* | 1,894 (`52`) | `0.6805` | 18 | 40 | 34 | 1,802 | `0.0217` | 0.3103 | 0.3462 | 0.2649 | **0.3077** | **0.4708** |
| **`HDFC`** | 6,643 (`58`) | `0.6873` | 28 | 92 | 30 | 6,493 | **`0.0140`** | 0.2333 | **0.4828** | 0.3459 | 0.1429 | 0.3090 |
| **`ICICI`** | 4,028 (`55`) | `0.6116` | 24 | 76 | 31 | 3,897 | `0.0191` | 0.2400 | 0.4364 | 0.3753 | **0.0909** | 0.3875 |
| **`Kotak`** | 1,232 (`67`) | `0.6861` | 28 | 35 | 39 | 1,130 | `0.0300` | **0.4444** | 0.4179 | **0.4755** | 0.2143 | 0.3786 |
| **`SBI`** | 6,320 (`57`) | `0.6687` | 18 | 151 | 39 | 6,112 | `0.0241` | 0.1065 | 0.3158 | 0.1524 | 0.2143 | 0.3892 |
| **Sum (Per-Bank Thrs)** | **20,117 (`289`)** | — | **116** | **394** | **173** | **19,434** | `0.0199` | `0.2275` | `0.4014` | — | — | — |
| **Pooled Threshold (`0.634094`)** | **20,117 (`289`)** | `0.6341` | **123** | **446** | **166** | **19,382** | `0.0225` | `0.2162` | `0.4256` | `0.2803` | `0.2791` | `0.3870` |

### 2.2 Cross-Model Confusion Summary (`error_analysis["models"]`, `Test_Jun`, `seed=42`)

| Model | Per-Bank Frozen Thr (`TP / FP / FN / TN`) | Micro FPR (Per-Bank) | Pooled Frozen Thr (`Val_May`) | Pooled Thr (`TP / FP / FN / TN`) | Pooled FPR | Pooled ATO FN (`86` total) |
|---|---|---:|---:|---|---:|---:|
| `fedavg_tuned` | `116 / 394 / 173 / 19,434` | `0.0199` | `0.634094` | `123 / 446 / 166 / 19,382` | `0.0225` | `67` (per-bank) / `62` (pooled) |
| `fedavg_baseline` | `91 / 253 / 198 / 19,575` | `0.0128` | `0.458693` | `104 / 396 / 185 / 19,432` | `0.0200` | `85` (per-bank) / `85` (pooled) |
| `centralized_source_confirmed_ref` | `130 / 278 / 159 / 19,550` | `0.0140` | `0.652775` | `134 / 408 / 155 / 19,420` | `0.0206` | `63` (per-bank) / `62` (pooled) |
| `xgboost_centralized` | `157 / 224 / 132 / 19,604` | `0.0113` | `0.668670` | `168 / 359 / 121 / 19,469` | `0.0181` | `57` (per-bank) / `48` (pooled) |

### 2.3 False Negatives by Behavioural Pattern (`fedavg_tuned`, Per-Bank `FN = 173` / Pooled `FN = 166`)

| Pattern | Total in `Test_Jun` | Detected (`TP`) | Missed (`FN`) | Miss Rate | Pooled Thr `FN` (Miss Rate) | Root Cause & Architectural Implication |
|---|---:|---:|---:|---:|---:|---|
| `rapid_burst` | 71 | 57 | 14 | `19.72%` | `13` (`18.31%`) | Strongest tabular detection via `1h/24h` velocity features. |
| `fan_out` | 15 | 11 | 4 | `26.67%` | `4` (`26.67%`) | High capture via `sender_distinct_receivers_1h`/`24h`. |
| `abnormal_spending` | 78 | 29 | 49 | `62.82%` | `48` (`61.54%`) | Mild `+0.20` shift cases overlap legitimate high-spend outliers. |
| `possible_account_takeover` | 86 | 19 | 67 | `77.91%` | `62` (`72.09%`) | Sharply improved over `fedavg_baseline` (`85` FN, `98.84%` miss); residual misses reflect subtle cross-bank ATO transfer limits. |
| `fan_in` | 36 | 0 | 36 | **`100.00%`** | `36` (`100.00%`) | Cross-bank inflows invisible inside bank-local `bank_id == B` history (`DEC-006`; pooled `xgboost` cuts `fan_in` misses to `8/36` per-bank, `7/36` pooled). |
| `possible_mule_network` | 3 | 0 | 3 | **`100.00%`** | `3` (`100.00%`) | Multi-hop cross-bank pass-through chain invisible to single-row features (`100%` FN across FL and `xgboost`); requires Person 3 graph signals. |

### 2.4 False Positives by Hard-Negative Profile (`fedavg_tuned`, Per-Bank `FP = 394` / Pooled `FP = 446`)

- **`other_genuine`:** **`187` (`47.46%` of per-bank FPs; `197` pooled)** — rendered in **blue** in `stage5_ablation_and_errors.svg`
- **`new_beneficiary_only` (`is_new_beneficiary == 1.0`, `zscore < 2.0`):** **`168` (`42.64%` of per-bank FPs; `211` pooled)** — rendered in **amber**
- **`high_zscore_only` (`zscore >= 2.0`, `is_new_beneficiary == 0.0`):** **`25` (`6.35%` of per-bank FPs; `25` pooled)** — rendered in **blue**
- **`both_zscore_ge2_and_new_benef` (`new_benef + zscore>=2`):** **`14` (`3.55%` of per-bank FPs; `13` pooled)** — rendered in **amber**
- **Amber-Bar Hard-Negative Plot Insight:** In `stage5_ablation_and_errors.svg`, **amber** bars highlight unseen-beneficiary hard negatives (`168 + 14 = 182` or **`46.19%`** of per-bank FPs; `224 / 446 = 50.22%` at the pooled threshold). The remaining **`53.81%`** (`187` `other_genuine` + `25` `high_zscore_only`) concentrate in `SBI` (`151` FPs, `2.41%` FPR) and `Kotak` (`35` FPs, `3.00%` FPR) under May->June drift and source-boosted boundary sensitivity—in contrast to pooled `xgboost_centralized`, where `210 / 224` (`93.75%`) of FPs carry hard-negative flags (`179` `new_beneficiary_only`, `29` `both_zscore_ge2_and_new_benef`, `2` `high_zscore_only`) and only `14` (`6.25%`) are `other_genuine`.

---

## 3. Single-Bank Dominance Audit & Known-vs.-Emerging Trade-Off

- **Leave-`Kotak`-Out Sensitivity (`dominant_bank_check` on `fedavg_tuned`, `seed=42`):** `Kotak` contributes **`6.12%`** of `Test_Jun` volume (`1,232` / `20,117` rows) yet **`23.18%`** of `Test_Jun` fraud (`67` / `289` rows; `5.44%` prevalence, `AP = 0.4755`, `Precision = 0.4444`, `Recall = 0.4179`, `ATO Recall = 0.2143`, `FPR = 0.0300`):
  - **All 5 banks macro:** `AP = 0.3228`, `Emerging ATO Recall = 0.1940`, `Known Macro = 0.3870`, `Recall = 0.3998`, `FPR = 0.0218`.
  - **Excluding `Kotak` (4 large banks):** `AP = 0.2846` (**`-0.0382`**), `Emerging ATO Recall = 0.1889` (`-0.0051`), `Known Macro = 0.3891` (`+0.0021`), `Recall = 0.3953`, `FPR = 0.0197`.
  - **4-Recipient macro vs. Excluding `Kotak` (`3` recipients):** `AP = 0.3373 -> 0.2912` (**`-0.0461`**); `Emerging ATO Recall = 0.1656 -> 0.1494` (`-0.0162`); `Known Macro = 0.3661 -> 0.3619`; `FPR = 0.0218 -> 0.0191`.
  - **Transaction-weighted micro/pooled:** `Pooled AP = 0.2803`, `Pooled ATO Recall = 0.2791`, `Micro Recall across bank thrs = 0.4014`, `Micro FPR across bank thrs = 0.0199`.
  - Because `Kotak` inflates macro AP by `+0.0382–0.0461` and nudges macro FPR above `2%`, Stage 5 reports macro means alongside worst-bank floor (`ICICI 0.0909`) and transaction-weighted micro totals (`116 / 289` TP, `1.99%` micro FPR).
- **Known-Pattern vs. Emerging Trade-Off (`R4 -> R8`, `seed=42`, `known_vs_emerging_tradeoff`):**
  - `fedavg_tuned` records **zero forgetting (`forgetting_detected = false`) at every bank**: `Axis` `0.4708 -> 0.4708` (`+0.0000`), `HDFC` `0.2951 -> 0.3090` (`+0.0139`), `ICICI` `0.3875 -> 0.3875` (`+0.0000`), `Kotak` `0.4119 -> 0.3786` (`-0.0333`, driven by `1` `abnormal_spending` transaction out of `6`, `0.5000 -> 0.3333`), and `SBI` `0.3892 -> 0.3892` (`+0.0000`), while lifting ATO recall across every silo (`Axis 0.0000 -> 0.3077`, `HDFC 0.0000 -> 0.1429`, `ICICI 0.0000 -> 0.0909`, `Kotak 0.0000 -> 0.2143`, `SBI 0.0714 -> 0.2143`).
  - Conversely, un-tuned `fedavg_baseline` triggers active forgetting on **`HDFC` (`0.2951 -> 0.2118`, delta `-0.0833`, `forgetting_detected = true`)** across `abnormal_spending` (`-0.1667`) and `rapid_burst` (`-0.1667`), while leaving `Axis`, `HDFC`, `Kotak`, and `SBI` at `0.0000` ATO recall.

---

## 4. Limitations & Threats to Validity

1. **Synthetic Data Assumptions:** Bank scales, `1.3152%` overall (`104,924` rows) / `1.4366%` `Test_Jun` prevalence, and `possible_account_takeover` campaign profiles are synthetic simulation assumptions (`dataset_v1`/`dataset_v2`), not live RBI/NPCI production logs.
2. **Silo Feature Blindness for Multi-Bank Patterns:** Because cross-bank sender histories are never pooled (`DEC-006`/`DEC-007`), `fan_in` (`100%` FN in `fedavg_tuned` vs `22.22%` per-bank FN in pooled `xgboost`) and `possible_mule_network` (`100%` FN across both FL and centralized tabular models) require Person 3's cross-bank/graph signals.
3. **Source-Boost Timing Privacy & Temporal Calibration Drift:** Post-confirmation source boosting (`source_boost8x_fedprox`, `Axis` `0.20 -> 0.6667` in `R5..R8`) requires protected scalar weighting per Proposal §05 to avoid leaking confirmation timing, and May->June distribution shift moved frozen `Val_May` (`<= 2%`) thresholds to `2.28%` pooled / `2.17%` recipient FPR on `Test_Jun` (`Kotak 3.00%`, `SBI 2.41%`).
4. **Pending Live CKKS Encryption Telemetry:** `ckks_fedavg_after` remains `PENDING_PERSON2_CKKS` (`--ckks-json`); live Flower + TenSEAL CKKS ciphertext packing (`4,289` params across 2 chunks at `N=8192` or 1 at `N=16384`), precision error, and communication latency await Person 2 execution.
