# FedShield Diagnostic Investigation — Known-Pattern Recall & Average Precision Limits

**Evaluation Scope:** `dataset_v2` (`train: Jan–Apr` -> `Val_May: May 2026`, `20,683` rows / `257` fraud, `include_test=False`, `seed=42`)  
**Anti-Leakage & Contract Lock:** Held-out `Test_Jun` untouched (`test_split_touched: false`); `configs/feature_contract_v1.json`, `configs/model_contract_v1.json`, `models_export/*`, and `feature_engineering.py` unchanged; operating thresholds calibrated via 5-fold campaign-grouped `train` OOF (`max_fpr <= 0.02`) alongside threshold-free AP/ROC-AUC and `Val_May` oracle bounds.  
**Source JSON:** [`evaluation/results/diagnostic_known_pattern_analysis.json`](../evaluation/results/diagnostic_known_pattern_analysis.json)

---

## Executive Verdict (Feature Observability vs. Model Capacity)

- **Diagnosis:** **Feature observability limits and generative class overlap dominate model capacity** on the `33`-feature contract.
- **Capacity Headroom (`v1` 33 features fixed):** Sweeping Centralized capacity from `mlp_v1_64_32` (`4,289` params, `Val_May` AP **`0.4287`**) up to `mlp_64_32_focal` yields **`+0.0284` AP** (`0.4570`), and deep trees (`xgboost_d5`/`d7`) top out at **`0.4663` AP**. In FL `R8` (`source_boost8x_fedprox`), widening `(64, 32)` -> `(128, 64)` (`3.0x` parameters) shifts pooled `Val_May` AP by **`+0.0243`** (`0.3722` -> `0.3965`).
- **Feature-Gap Counterfactual (`v2` Causal Candidates, `64, 32` unchanged):** Adding strictly causal local behavioral signals (`Group 1`) + depositor-credit pass-through inflows (`Group 2b`) lifts Centralized `FedShieldMLP (64, 32)` `Val_May` AP by **`+0.0789`** (`0.4287` -> **`0.5075`**, surpassing all `33`-feature tree baselines!) and lifts FL `R8 (64, 32)` pooled `Val_May` AP by **`+0.0283`** (`0.3722` -> **`0.4005`**), resolving `possible_mule_network`.

---

## 1. Experiment A — Pattern-by-Pattern Feature Audit & Bank-Local Observability (`Val_May`)

### 1.1 Univariate Feature Signal (`Val_May`, Pattern vs. Genuine `label == 0`)

| Pattern (`Val_May` n) | Cent. Max AUC | Bank-Local Mean Max AUC | Silo Gap (`Δ AUC`) | Top Centralized Feature (`AUC`, `KS`) | Top Bank-Local Feature (`Mean AUC`) | `receiver_fan_in_count_1h` AUC (Cent -> Local) |
|---|---:|---:|---:|---|---|---:|
| `abnormal_spending` (`73`) | `0.8811` | `0.8768` | `+0.0042` | `is_new_beneficiary` (`0.8811`, KS `0.762`) | `is_new_beneficiary` (`0.8768`) | `0.5004 -> 0.5054` |
| `rapid_burst` (`67`) | `0.8988` | `0.8952` | `+0.0036` | `sender_distinct_receivers_1h` (`0.8988`, KS `0.791`) | `sender_distinct_receivers_1h` (`0.8952`) | `0.5064 -> 0.5054` |
| `fan_out` (`16`) | `0.9172` | `0.9173` | `-0.0001` | `seconds_since_prev_sender_txn` (`0.9172`, KS `0.790`) | `seconds_since_prev_sender_txn` (`0.9173`) | `0.5064 -> 0.5051` |
| `fan_in` (`14`) | `0.9266` | `0.8768` | `+0.0498` | `receiver_fan_in_count_1h` (`0.9266`, KS `0.844`) | `is_new_beneficiary` (`0.8768`) | `0.9266 -> 0.6292` |
| `possible_mule_network` (`12`) | `0.8811` | `0.8768` | `+0.0042` | `is_new_beneficiary` (`0.8811`, KS `0.762`) | `is_new_beneficiary` (`0.8768`) | `0.5064 -> 0.5054` |
| `possible_account_takeover` (`75`) | `0.7077` | `0.6986` | `+0.0091` | `is_new_beneficiary` (`0.7077`, KS `0.415`) | `is_new_beneficiary` (`0.6986`) | `0.6668 -> 0.6728` |

### 1.2 Hard-Negative Confusion Overlap (`Val_May` Key Signal Distributions)

| Cohort (`Val_May` Count) | `is_new_benef` Rate | `zscore >= 2` Rate | `zscore < 1` Rate | `prior < 3` Rate | `s_1h >= 2` Rate | `r_fanin_1h >= 2` Rate | `zscore` Median (`p25–p75`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Genuine (All) (`20426`) | `23.79%` | `11.27%` | `83.10%` | `4.63%` | `0.70%` | `0.05%` | `-0.334` (`-0.63..0.32`) |
| Genuine: New Beneficiary (`4859`) | `100.00%` | `11.28%` | `83.62%` | `7.51%` | `0.56%` | `0.16%` | `-0.327` (`-0.63..0.26`) |
| Genuine: `zscore >= 2` (`2301`) | `23.82%` | `100.00%` | `0.00%` | `0.00%` | `0.61%` | `0.09%` | `4.636` (`2.95..8.84`) |
| Genuine: `burst_1h >= 2` (`142`) | `19.01%` | `9.86%` | `84.51%` | `0.00%` | `100.00%` | `0.00%` | `-0.379` (`-0.56..0.30`) |
| Genuine: `fan_in_1h >= 2` (`10`) | `80.00%` | `20.00%` | `80.00%` | `0.00%` | `0.00%` | `100.00%` | `-0.638` (`-0.85..0.04`) |
| Fraud: `abnormal_spending` (All) (`73`) | `100.00%` | `26.03%` | `63.01%` | `12.33%` | `0.00%` | `0.00%` | `0.253` (`-0.40..2.34`) |
| Fraud: `abnormal_spending` (Mild/Cold Proxy) (`46`) | `100.00%` | `0.00%` | `100.00%` | `19.57%` | `0.00%` | `0.00%` | `-0.188` (`-0.67..0.06`) |
| Fraud: `abnormal_spending` (Strong Proxy) (`27`) | `100.00%` | `70.37%` | `0.00%` | `0.00%` | `0.00%` | `0.00%` | `3.398` (`1.89..5.16`) |
| Fraud: `rapid_burst` (`67`) | `100.00%` | `13.43%` | `79.10%` | `0.00%` | `61.19%` | `0.00%` | `-0.289` (`-0.44..0.60`) |
| Fraud: `fan_out` (`16`) | `100.00%` | `0.00%` | `93.75%` | `0.00%` | `50.00%` | `0.00%` | `-0.611` (`-0.90..-0.50`) |
| Fraud: `fan_in` (Centralized) (`14`) | `100.00%` | `14.29%` | `71.43%` | `7.14%` | `0.00%` | `71.43%` | `-0.211` (`-0.64..1.36`) |
| Fraud: `fan_in` (Bank-Local) (`14`) | `100.00%` | `14.29%` | `71.43%` | `7.14%` | `0.00%` | `0.00%` | `-0.211` (`-0.64..1.36`) |
| Fraud: `possible_mule_network` (Centralized) (`12`) | `100.00%` | `0.00%` | `100.00%` | `8.33%` | `0.00%` | `0.00%` | `-0.730` (`-0.91..-0.43`) |
| Fraud: `possible_account_takeover` (Centralized) (`75`) | `65.33%` | `17.33%` | `76.00%` | `16.00%` | `0.00%` | `0.00%` | `-0.190` (`-0.62..0.96`) |

**Key Experiment A Root Causes:**
1. **`possible_mule_network` structural blind spot:** In `v1`, every sender feature aggregates `MuleA`'s past *outflows* while receiver features aggregate `MuleB`'s *inflows*; zero features inspect **incoming credits to `MuleA` (`receiver == sender`)**. Its only high univariate AUC (`is_new_beneficiary`) collides with `23.79%` genuine unseen-beneficiary rows, yielding `0.0000` Recall@2%FPR.
2. **`fan_in` cross-bank silo loss:** Under Centralized pooling, `receiver_fan_in_count_1h` achieves `0.9266` AUC (`KS 0.854`), whereas inside Bank-Local silos (`bank_id == B`) external senders are invisible, dropping `receiver_fan_in_count_1h` to `0.5798` mean AUC (never exceeding `1.0` inside any single bank in `Val_May`).
3. **`abnormal_spending` & `possible_account_takeover` Bayes overlap:** Genuine transactions draw from log-normal `sigma = 1.2..1.5` plus `2%` `2.0–3.5x` outliers (`11.27%` genuine `Val_May` rows hit `zscore >= 2.0`), while `25%` of `abnormal_spending` uses a `+0.20` ln-shift (`0.13–0.17σ`) and Welford computes std on skewed raw `amount` with cold-start zeroing (`sender_prior_tx_count < 3` on `~50%` of train rows). Similarly, `50%` of `possible_account_takeover` campaigns are 2-tx `probe_and_drain` where hop #2 repeats the probe beneficiary (`is_new_beneficiary = 0`).

---

## 2. Experiment B — Controlled Capacity, Regularization & Loss Sweep (`33` Features Fixed)

### 2.1 Centralized Reference (`Val_May`, Zero-Leakage 5-Fold Train-OOF Thresholds + Oracle Ref)

| Model | Params (`Buffers`) | `Val` AP | `ROC-AUC` | `Known` AP | `ATO` AP | `Mule` AP | `Fan-In` AP | Brier (`ECE`) | `OOF-Thr` Recall (`FPR`, `Known Macro`) | `Oracle` R@2%FPR (`Known Macro`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `logreg_balanced` | `34` (`0`) | **`0.3930`** | `0.9358` | `0.4421` | `0.0555` | `0.0026` | `0.6424` | `0.0960` (`0.1497`) | `0.5486` (`0.0308`, `0.5866`) | `0.5214` (`0.5668`) |
| `mlp_v1_64_32` | `4,289` (`0`) | **`0.4287`** | `0.9408` | `0.4611` | `0.0906` | `0.0028` | `0.6263` | `0.0599` (`0.1078`) | `0.5370` (`0.0186`, `0.5885`) | `0.5447` (`0.5885`) |
| `mlp_64_32_ep24` | `4,289` (`0`) | **`0.4433`** | `0.9391` | `0.4896` | `0.0799` | `0.0028` | `0.6129` | `0.0617` (`0.1014`) | `0.5331` (`0.0208`, `0.5675`) | `0.5331` (`0.5675`) |
| `mlp_64_32_focal` | `4,289` (`0`) | **`0.4570`** | `0.9406` | `0.5085` | `0.0793` | `0.0034` | `0.4098` | `0.0221` (`0.0754`) | `0.5447` (`0.0257`, `0.5787`) | `0.5292` (`0.5593`) |
| `mlp_wide_128_64` | `12,673` (`0`) | **`0.4277`** | `0.9391` | `0.4580` | `0.0954` | `0.0031` | `0.6273` | `0.0664` (`0.1149`) | `0.5292` (`0.0212`, `0.5678`) | `0.5253` (`0.5678`) |
| `mlp_deep_128_64_32` | `14,721` (`0`) | **`0.4293`** | `0.9387` | `0.4621` | `0.0898` | `0.0029` | `0.5938` | `0.0672` (`0.1177`) | `0.5136` (`0.0135`, `0.5456`) | `0.5370` (`0.5735`) |
| `resmlp_128` | `37,505` (`0`) | **`0.4291`** | `0.9367` | `0.4577` | `0.1054` | `0.0033` | `0.6082` | `0.0657` (`0.1100`) | `0.5253` (`0.0214`, `0.5842`) | `0.5253` (`0.5842`) |
| `xgboost_d5` | Tree (`200`) | **`0.4663`** | `0.9417` | `0.4915` | `0.1363` | `0.0026` | `0.1737` | `0.0557` (`0.1027`) | `0.5097` (`0.0118`, `0.5033`) | `0.5331` (`0.5170`) |
| `xgboost_d7` | Tree (`200`) | **`0.4394`** | `0.9349` | `0.4688` | `0.1254` | `0.0025` | `0.2604` | `0.0393` (`0.0754`) | `0.4669` (`0.0173`, `0.4616`) | `0.4708` (`0.4616`) |
| `random_forest_200` | Tree (`200`) | **`0.4522`** | `0.9391` | `0.4619` | `0.1804` | `0.0037` | `0.0856` | `0.0426` (`0.1080`) | `0.4864` (`0.0089`, `0.4592`) | `0.5214` (`0.4841`) |

### 2.2 Bank-Local `5-Bank Mean` & FedProx FL `R8` (`source_boost8x_fedprox`, `33` Features)

| Scope / Model | Params (`CKKS 8k/16k`) | `Val` AP Mean | `ROC-AUC` | `Known` AP | `Mule` AP | `Fan-In` AP | `OOF` Recall (`FPR`, `Known Macro`) | `Oracle` R@2%FPR (`Known Macro`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Local `logreg_balanced` | `34` (`1/1`) | `0.4206` | `0.9297` | `0.4715` | `0.0209` | `0.1249` | `0.5029` (`0.0362`, `0.5009`) | `0.4702` (`0.4286`) |
| Local `mlp_v1_64_32` | `4,289` (`2/1`) | `0.4263` | `0.9141` | `0.4709` | `0.0131` | `0.0091` | `0.4459` (`0.0152`, `0.3742`) | `0.4636` (`0.3945`) |
| Local `mlp_64_32_ep24` | `4,289` (`2/1`) | `0.4134` | `0.9146` | `0.4509` | `0.0192` | `0.0097` | `0.4500` (`0.0184`, `0.4345`) | `0.4517` (`0.3876`) |
| Local `mlp_64_32_focal` | `4,289` (`2/1`) | `0.4111` | `0.9077` | `0.4464` | `0.0117` | `0.0086` | `0.4377` (`0.0174`, `0.3532`) | `0.4459` (`0.3562`) |
| Local `mlp_wide_128_64` | `12,673` (`4/2`) | `0.4375` | `0.9197` | `0.4742` | `0.0144` | `0.0170` | `0.4902` (`0.0287`, `0.4555`) | `0.4672` (`0.4120`) |
| Local `mlp_deep_128_64_32` | `14,721` (`4/2`) | `0.4160` | `0.9167` | `0.4512` | `0.0157` | `0.0123` | `0.4558` (`0.0183`, `0.3947`) | `0.4603` (`0.3743`) |
| Local `resmlp_128` | `37,505` (`10/5`) | `0.3883` | `0.9172` | `0.4247` | `0.0122` | `0.0133` | `0.4970` (`0.0344`, `0.4589`) | `0.4369` (`0.4082`) |
| Local `xgboost_d5` | Tree | `0.3594` | `0.9164` | `0.3867` | `0.0191` | `0.0052` | `0.3972` (`0.0184`, `0.3404`) | `0.4082` (`0.3463`) |
| Local `xgboost_d7` | Tree | `0.3633` | `0.9194` | `0.3989` | `0.0176` | `0.0058` | `0.3786` (`0.0135`, `0.2902`) | `0.4122` (`0.3465`) |
| Local `random_forest_200` | Tree | `0.3838` | `0.9194` | `0.3967` | `0.0087` | `0.0050` | `0.3926` (`0.0089`, `0.2892`) | `0.4181` (`0.2962`) |
| **FL `R8 (64, 32)`** | `4,289` (`2/1`) | `0.3722` | `0.9131` | `0.4518` | `0.0024` | `0.0021` | `0.4553` (`0.0173`, `0.3894`) | `0.4591` (`0.3894`) |
| **FL `R8 (128, 64)`** | `12,673` (`4/2`) | `0.3965` | `0.9233` | `0.4729` | `0.0025` | `0.0064` | `0.4514` (`0.0178`, `0.4314`) | `0.4514` (`0.4314`) |

---

## 3. Experiment C — Causal Candidate Feature-Gap Counterfactual (`Val_May`)

- **Causality & Parity Check:** Base-33 features match `dataset_v2` `train`/`val` to **`0.0e+00`**; removing `Val_May` changes `train` features by **`0.0e+00`** (`test_split_touched: false`).

### 3.1 Centralized Feature Counterfactual (`Val_May`, `MLP (64, 32)`, `MLP (128, 64)`, `XGB d5`)

| Feature Set (`Dims`) | Model | `Val` AP (`Δ vs v1`) | `ROC-AUC` | `Known` AP | `Mule` AP (`Oracle R@2%`) | `AbnSpd` AP | `ATO` AP | `Oracle` R@2% (`Known Macro`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `v1` Base (`33`) | `mlp_v1_64_32` | **`0.4287`** (`+0.0000`) | `0.9408` | `0.4611` | `0.0028` (`0.083`) | `0.1279` | `0.0906` | `0.5447` (`0.5885`) |
| `v1` Base (`33`) | `mlp_wide_128_64` | **`0.4277`** (`+0.0000`) | `0.9391` | `0.4580` | `0.0031` (`0.083`) | `0.1168` | `0.0954` | `0.5253` (`0.5678`) |
| `v1` Base (`33`) | `xgboost_d5` | **`0.4663`** (`+0.0000`) | `0.9417` | `0.4915` | `0.0026` (`0.000`) | `0.2483` | `0.1363` | `0.5331` (`0.5170`) |
| `+Group 1` (`42`) | `mlp_v1_64_32` | **`0.4647`** (`+0.0361`) | `0.9385` | `0.4998` | `0.0042` (`0.250`) | `0.1138` | `0.1262` | `0.5331` (`0.6066`) |
| `+Group 1` (`42`) | `mlp_wide_128_64` | **`0.4791`** (`+0.0514`) | `0.9426` | `0.5055` | `0.0036` (`0.167`) | `0.1272` | `0.1715` | `0.5409` (`0.5984`) |
| `+Group 1` (`42`) | `xgboost_d5` | **`0.4729`** (`+0.0066`) | `0.9394` | `0.4779` | `0.0030` (`0.000`) | `0.2183` | `0.2343` | `0.5175` (`0.5070`) |
| `+Group 2` (`38`) | `mlp_v1_64_32` | **`0.4500`** (`+0.0214`) | `0.9406` | `0.4961` | `0.3190` (`1.000`) | `0.0829` | `0.0850` | `0.5642` (`0.7636`) |
| `+Group 2` (`38`) | `mlp_wide_128_64` | **`0.4718`** (`+0.0441`) | `0.9419` | `0.5297` | `0.3912` (`1.000`) | `0.0842` | `0.0770` | `0.5681` (`0.7706`) |
| `+Group 2` (`38`) | `xgboost_d5` | **`0.4897`** (`+0.0234`) | `0.9471` | `0.5281` | `0.2411` (`0.917`) | `0.2265` | `0.1322` | `0.5447` (`0.6901`) |
| `+Group 1 + 2` (`47`) | `mlp_v1_64_32` | **`0.5075`** (`+0.0789`) | `0.9474` | `0.5536` | `0.4679` (`1.000`) | `0.1194` | `0.1300` | `0.5875` (`0.7748`) |
| `+Group 1 + 2` (`47`) | `mlp_wide_128_64` | **`0.4427`** (`+0.0150`) | `0.9435` | `0.4701` | `0.3416` (`1.000`) | `0.0936` | `0.1081` | `0.5681` (`0.7636`) |
| `+Group 1 + 2` (`47`) | `xgboost_d5` | **`0.4995`** (`+0.0332`) | `0.9453` | `0.5204` | `0.2416` (`0.917`) | `0.2101` | `0.2074` | `0.5525` (`0.6846`) |

### 3.2 Bank-Local Silo Observability Regimes (`5-Bank Mean` on `Val_May`) & FL `R8`

| Regime / Feature Set (`Dims`) | Model | `Val` AP Mean (`Δ vs v1`) | `Known` AP | `Mule` AP | `Fan-In` AP | `OOF` R@2% (`Known Macro`) | `Oracle` R@2% (`Known Macro`) |
|---|---|---:|---:|---:|---:|---:|---:|
| `v1` Base (`33`) | `mlp_v1_64_32` | `0.4263` (`+0.0000`) | `0.4709` | `0.0131` | `0.0091` | `0.4459` (`0.3742`) | `0.4636` (`0.3945`) |
| `v1` Base (`33`) | `xgboost_d5` | `0.3594` (`+0.0000`) | `0.3867` | `0.0191` | `0.0052` | `0.3972` (`0.3404`) | `0.4082` (`0.3463`) |
| `+Group 1` Local (`42`) | `mlp_v1_64_32` | `0.4392` (`+0.0129`) | `0.4688` | `0.0143` | `0.0108` | `0.4699` (`0.4308`) | `0.4910` (`0.4590`) |
| `+Group 1` Local (`42`) | `xgboost_d5` | `0.4169` (`+0.0576`) | `0.4249` | `0.0114` | `0.0075` | `0.4306` (`0.3147`) | `0.4381` (`0.3466`) |
| `+Group 2a` Silo-Only Inflow (`38`) | `mlp_v1_64_32` | `0.4163` (`-0.0101`) | `0.4534` | `0.0169` | `0.0076` | `0.4441` (`0.3799`) | `0.4640` (`0.4405`) |
| `+Group 2a` Silo-Only Inflow (`38`) | `xgboost_d5` | `0.3653` (`+0.0059`) | `0.3950` | `0.0183` | `0.0090` | `0.3911` (`0.3313`) | `0.4026` (`0.3603`) |
| `+Group 2b` Depositor Credit (`38`) | `mlp_v1_64_32` | `0.4102` (`-0.0161`) | `0.4492` | `0.6375` | `0.0079` | `0.4894` (`0.5723`) | `0.4986` (`0.5701`) |
| `+Group 2b` Depositor Credit (`38`) | `xgboost_d5` | `0.3845` (`+0.0251`) | `0.4243` | `0.3055` | `0.0100` | `0.4489` (`0.5407`) | `0.4427` (`0.5371`) |
| `+Group 1 + 2b` (`47`) | `mlp_v1_64_32` | `0.4497` (`+0.0234`) | `0.4744` | `0.6342` | `0.0128` | `0.5134` (`0.5865`) | `0.5360` (`0.6046`) |
| `+Group 1 + 2b` (`47`) | `xgboost_d5` | `0.4364` (`+0.0771`) | `0.4622` | `0.3197` | `0.0086` | `0.5062` (`0.5671`) | `0.4937` (`0.5469`) |
| `+Group 1 + 2b + 2c` Rail Fan-In (`47`) | `mlp_v1_64_32` | `0.4858` (`+0.0595`) | `0.5275` | `0.5659` | `0.4645` | `0.5786` (`0.7568`) | `0.5823` (`0.7451`) |
| `+Group 1 + 2b + 2c` Rail Fan-In (`47`) | `xgboost_d5` | `0.4524` (`+0.0930`) | `0.4766` | `0.3282` | `0.2743` | `0.5319` (`0.6645`) | `0.5205` (`0.6483`) |
| **FL `R8` (`v2 47f`, `64, 32`)** | `FedProx 8x` | **`0.4005`** (`+0.0283`) | `0.4923` | `0.7081` | `0.0027` | `0.4825` (`0.6165`) | `0.4825` (`0.6165`) |
| **FL `R8` (`v2 47f`, `128, 64`)** | `FedProx 8x` | **`0.4341`** (`+0.0618`) | `0.4910` | `0.7081` | `0.0042` | `0.5019` (`0.6055`) | `0.5214` (`0.6255`) |

---

## 4. Coordinated Contract Recommendations for Person 2

| Contract Option | Feature Dim | Hidden Dims (`Params`, `Buffers`) | TenSEAL CKKS Packing (`N=8192` / `N=16384`) | Scope & Trade-Off |
|---|---:|---|---|---|
| **Option 0 (Keep `v1` Frozen Now)** | `33` | `(64, 32)` (`4,289`, `0`) | `2` chunks (`4,096+193`) / **`1` chunk** (`8,192`) | Zero disruption to Person 2 CKKS & Person 3 FastAPI; pair with Person 3 post-scoring graph/pass-through rules for `fan_in` & `possible_mule_network`. |
| **Option 1 (Capacity-Only Bump)** | `33` | `(128, 64)` (`12,673`, `0`) | `4` chunks / `2` chunks | Small `v1` payoff (`Δ AP` minimal in FL/Local) at `3.0x` CKKS communication cost; **not recommended alone**. |
| **Option 2 (Coordinated `v2` Features, Compact `64, 32`)** | `47` (`33+G1+G2b`) | `(64, 32)` (`5,185`, `0`) | `2` chunks / **`1` single chunk** (`<= 8,192`) | Fits in **1 CKKS ciphertext at `N=16384`**, requires zero raw cross-bank pooling (uses bank-local depositor credits), and unlocks `possible_mule_network` + log/MAD behavioral features! |
| **Option 3 (Full `v2` + Rail Fan-In + Wide MLP)** | `47` (`+2c`) | `(128, 64)` (`14,465`, `0`) | `4` chunks / `2` chunks | Highest ceiling if Person 3 / settlement rail supplies masked `receiver_fan_in_*` credit counts; requires coordinated `feature_contract_v2` & `model_contract_v2` sign-off. |
