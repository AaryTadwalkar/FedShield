# FedShield Stage 4 — Emerging Fraud Protocol & Evaluation Specification (`emerging_ato_v1`)

**Version:** `1.0.0` (`configs/emerging_scenario_v1.json`)  
**Dataset & Feature Contract:** `dataset_v2` / `feature_contract_v1` (`v1.0.0`, `33` features, `bank_id` excluded via `DEC-005`)  
**Model Contract:** `MODEL_CONTRACT_v1` (`FedShieldMLP(33 -> 64 -> 32 -> 1, dropout=0.15)`, `4,289` parameters, `0` buffers via `DEC-008`)  
**Owner:** Person 1 (Scenario Design, Manifests, Delayed Review Simulator, Evaluation Protocol)  
**Consumers:** Person 2 (Flower FedAvg + TenSEAL CKKS Pipeline), Person 3 (CPU Demo Replay & Review UI)  
**Test Quarantine Status:** `test_split_touched = false` (`Test_Jun` locked behind `include_test=False` until Stage 5 final evaluation)

---

## 1. Research Objective & Target Pattern Selection (`DEC-006`)

FedShield investigates the core collaborative fraud detection question:

> *Can privacy-preserving collaborative learning improve detection of emerging fraud patterns at banks with no prior labelled exposure, while maintaining detection of known fraud and limiting false alerts?*

### Why `possible_account_takeover` (`Axis` → `HDFC, ICICI, Kotak, SBI`) Was Chosen (`DEC-006`)

Although [`configs/dataset_v1.json`](../configs/dataset_v1.json) originally listed `fan_in` as an initial emerging-pattern candidate, Stage 2 empirical analysis ([`decisions.md`](../memory-bank/decisions.md) `DEC-006`) designated **`possible_account_takeover`** as the primary Stage 4 emerging target (`Source Bank: Axis`; `Recipient Banks: HDFC, ICICI, Kotak, SBI`) for three technical reasons:

1. **100% Bank-Local Feature Computability:** Unlike `fan_in`—which relies on multi-sender inflows from external banks that are invisible when `dataset_v2` isolates features strictly within `bank_id == B`—`possible_account_takeover` expresses its behavioral shift (off-peak timing, unseen beneficiary `is_new_beneficiary`, abnormal spending `amount_zscore_vs_sender_history`, and probe velocity) entirely inside each sender bank's private causal transaction history.
2. **Statistical Power Across All Silos:** `fan_in` contains only `3–4` held-out test rows per bank, whereas `possible_account_takeover` yields **`47`** `T1_MarApr` source cases at `Axis` (`46` confirmed `<= 2026-04-30`, `1` `PENDING_POST_T1`), **`8–21`** independent `Val_May` evaluation cases per bank (`75` total; `54` across the 4 recipients), and **`7–28`** independent `Test_Jun` cases per bank (`86` total; `60` across the 4 recipients).
3. **Zero Cross-Split Leakage:** Chronological monthly boundaries (`train <= 2026-04-30`, `val: May 2026`, `test: Jun 2026`) produce `0` campaign crossings and `0` repeated fraud sender–receiver pairs across splits.

---

## 2. Bank Exposure Matrix, 8-Round Schedule & Causal Lag Rationale

### 2.1 Bank-by-Bank Exposure Matrix (`configs/bank_exposure_matrix_v1.json`)

| Bank | Role | `T0_JanFeb` Total / Fraud / **ATO (Held Out)** | `T1_MarApr` Total / Fraud / **ATO (Raw → Eligible)** | `Val_May` Total / Fraud / **ATO** | `Test_Jun` Total / Fraud / **ATO (Locked)** |
|---|---|---:|---:|---:|---:|
| **`Axis`** | **Source Bank** | 2,811 / 68 / **20 (`0` in train)** | 3,365 / 82 / **47 (`46` released `R5..R8`)** | 1,979 / 41 / **21** | 1,894 / 52 / **26** |
| **`HDFC`** | Recipient Silo | 9,778 / 114 / **28 (`0` in train)** | 11,633 / 94 / **13 (`0` in train)** | 6,786 / 46 / **10** | 6,643 / 58 / **7** |
| **`ICICI`** | Recipient Silo | 5,964 / 80 / **21 (`0` in train)** | 6,913 / 85 / **22 (`0` in train)** | 4,217 / 65 / **19** | 4,028 / 55 / **11** |
| **`Kotak`** | Recipient Silo | 1,681 / 59 / **23 (`0` in train)** | 1,915 / 110 / **39 (`0` in train)** | 1,171 / 52 / **17** | 1,232 / 67 / **28** |
| **`SBI`** | Recipient Silo | 9,148 / 70 / **6 (`0` in train)** | 10,916 / 72 / **11 (`0` in train)** | 6,530 / 53 / **8** | 6,320 / 57 / **14** |
| **Total** | **5 Silos** | **29,382 / 391 / 98 (`0` in train)** | **34,742 / 443 / 132 (`46` in `Axis`)** | **20,683 / 257 / 75** | **20,117 / 289 / 86** |

*Note:* `Test_Jun` counts above come strictly from Stage 2's static inventory in [`configs/bank_exposure_matrix_v1.json`](../configs/bank_exposure_matrix_v1.json); Stage 4 code never loads `test` splits (`include_test=False` everywhere). Across `R1..R8`, all `98` `T0_JanFeb` ATO rows and all `85` `T1_MarApr` recipient ATO rows (`13+22+39+11`) are excluded from training manifests (`0` ATO exposure at recipients across all 8 rounds).

### 2.2 Eight-Round Chronological Schedule (`round_schedule.json`)

The first `Axis` `T1_MarApr` ATO transaction arrives at **`2026-03-03 11:09:14`** (`TXN_00030607_c764a96b`), dynamically fixing the `R4` emergence lag boundary at `+24h` (`2026-03-04 11:09:14`):

| Round | Stage | Phase | Cutoff (UTC) | `Axis` Rows (`Known` / **Confirmed ATO** / Excl. Unconf.) | Recipients Sum (`HDFC+ICICI+Kotak+SBI`) | Causal Gating Rule |
|---|---|---|---|---:|---:|---|
| **`R1`** | Pre-Emergence | `T0_JanFeb` | `2026-02-28 23:59:59` | 2,791 (`48` / **0** / 0) | 26,493 (`245` known / `0` ATO) | Known patterns only (`T0_JanFeb`) |
| **`R2`** | Pre-Emergence | `T0_JanFeb` | `2026-02-28 23:59:59` | 2,791 (`48` / **0** / 0) | 26,493 (`245` known / `0` ATO) | Known patterns only (`T0_JanFeb`) |
| **`R3`** | Pre-Emergence | `T0_JanFeb` | `2026-02-28 23:59:59` | 2,791 (`48` / **0** / 0) | 26,493 (`245` known / `0` ATO) | Final pre-emergence baseline (`R3`) |
| **`R4`** | Emergence Observation & Lag | `T1_MarApr` | `2026-03-04 11:09:14` | 2,962 (`50` / **0** / 1) | 28,108 (`260` known / `0` ATO) | First `Axis` ATO arrives; `0` released due to `>=48h` triage lag |
| **`R5`** | Emergence Incremental 1 | `T1_MarApr` | `2026-03-18 23:59:59` | 3,742 (`60` / **4** / 5) | 35,718 (`300` known / `0` ATO) | `Axis` ATO eligible iff `confirmed_at <= cutoff` |
| **`R6`** | Emergence Incremental 2 | `T1_MarApr` | `2026-04-02 23:59:59` | 4,590 (`68` / **21** / 10) | 43,388 (`389` known / `0` ATO) | Incremental confirmed ATO release at `Axis` |
| **`R7`** | Emergence Incremental 3 | `T1_MarApr` | `2026-04-17 23:59:59` | 5,428 (`71` / **34** / 10) | 51,092 (`455` known / `0` ATO) | Incremental confirmed ATO release at `Axis` (`35` ATO in seed `44`) |
| **`R8`** | Emergence Final T1 Window | `T1_MarApr` | `2026-04-30 23:59:59` | 6,155 (`83` / **46** / 1) | 57,785 (`521` known / `0` ATO) | Final train window (`seed=42`); post-`04-30` confirmation stays `PENDING_POST_T1` |

*Causal Lag Rationale:*
- **`R4` Zero-ATO Invariant:** Real-world investigators cannot verify an emerging ATO instantaneously. Setting `R4` cutoff = `first_source_t1_ato_ts + 24h` (`2026-03-04 11:09:14`) while enforcing `review_delay_hours = 48.0` guarantees `0` ATO labels leak into `R4`, capturing the true pre-confirmation detection gap.
- **`PENDING_POST_T1` Holdout:** Across all 3 seeds (`42`, `43`, `44`), `1` late-April `Axis` ATO transaction (`TXN_00063065_b5efa320`, occurred `2026-04-29 11:13:50`, confirmed `2026-05-01` via `HUMAN_TRIAGE_REVIEW` at `12:43:03` / `14:45:24` / `13:30:41` across seeds `42/43/44`) confirms after `2026-04-30 23:59:59` and stays strictly quarantined in `PENDING_POST_T1` (`R8` excluded).

---

## 3. Campaign, Entity & Feature-Space Independence Audit (`independence_audit.json`)

Audited read-only by [`src/fraud_ml/scenarios/emerging.py`](../src/fraud_ml/scenarios/emerging.py) against [`data/versions/dataset_v2/scenarios/emerging_ato_v1/independence_audit.json`](../data/versions/dataset_v2/scenarios/emerging_ato_v1/independence_audit.json) (`all_zero_overlap_verified = true`, `source_t1_ato_count = 47`, `30` unique campaigns, `28` unique senders, distances computed over the `20` continuous features standardized strictly on `T0_JanFeb` known patterns):

| Recipient Bank | Split | Recipient ATO Count | Unique Campaigns | Campaign / Sender / Pair / TX Overlap | Min Euclidean Dist | Mean Euclidean Dist | Mean Cosine Sim | Max Cosine Sim |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`HDFC`** | `Val_May` | 10 | 6 | `0 / 0 / 0 / 0` | 2.1296 | 10.3761 | 0.2046 | 0.9840 |
| **`HDFC`** | `Test_Jun` | 7 | 6 | `0 / 0 / 0 / 0` | 2.2728 | 10.3786 | 0.1906 | 0.9860 |
| **`ICICI`** | `Val_May` | 19 | 12 | `0 / 0 / 0 / 0` | 1.7138 | 9.6982 | 0.1685 | 0.9857 |
| **`ICICI`** | `Test_Jun` | 11 | 8 | `0 / 0 / 0 / 0` | 1.4809 | 9.9429 | 0.1700 | 0.9925 |
| **`Kotak`** | `Val_May` | 17 | 11 | `0 / 0 / 0 / 0` | 1.5308 | 9.0614 | 0.1380 | 0.9917 |
| **`Kotak`** | `Test_Jun` | 28 | 19 | `0 / 0 / 0 / 0` | 0.9893 | 9.0866 | 0.1644 | 0.9969 |
| **`SBI`** | `Val_May` | 8 | 5 | `0 / 0 / 0 / 0` | 1.6974 | 8.9189 | 0.1734 | 0.9765 |
| **`SBI`** | `Test_Jun` | 14 | 8 | `0 / 0 / 0 / 0` | 2.6367 | 12.3416 | 0.1437 | 0.9785 |

Every recipient evaluation slice passes `min_euclidean_distance > 0.5` (`0.9893` to `2.6367`), confirming zero duplicated or trivially shifted templates.

### Legitimate Hard-Negative Preservation

ATO-like genuine transactions (`label == 0`, `is_new_beneficiary == 1.0`, `amount_zscore_vs_sender_history >= 2.0` in `T0`-standardized space) are preserved in every silo and round so false-positive control remains realistic:

| Bank | `R1` Genuine Rows | `R1` Hard Negatives (`z >= 2.0` & New Benef.) | `R8` Genuine Rows | `R8` New-Beneficiary Genuine | `R8` High-Zscore Genuine | `R8` Hard Negatives (`z >= 2.0` & New Benef.) |
|---|---:|---:|---:|---:|---:|---:|
| **`Axis`** | 2,743 | 13 | 6,026 | 2,657 | 234 | **62** |
| **`HDFC`** | 9,664 | 92 | 21,203 | 7,684 | 1,135 | **297** |
| **`ICICI`** | 5,884 | 30 | 12,712 | 5,129 | 602 | **148** |
| **`Kotak`** | 1,622 | 3 | 3,427 | 1,592 | 112 | **33** |
| **`SBI`** | 9,078 | 45 | 19,922 | 8,341 | 820 | **209** |

---

## 4. Delayed Confirmation & Review Simulator (`stage4_review_timeline_v1.json`)

Implemented in [`src/fraud_ml/scenarios/review_simulator.py`](../src/fraud_ml/scenarios/review_simulator.py), `CausalPreEmergenceScorer` trains strictly on `T0_JanFeb` known patterns (`29,284` rows, `293` positives; zero `val`/`test` access), calibrates a 5-fold `T0` OOF `max_fpr <= 0.02` threshold, and flags incoming `Axis T1_MarApr` transactions (`3,365` rows: `3,283` genuine, `35` known fraud, `47` emerging ATO) using **only** the `33` standardized features (`mlp_score >= thr` OR causal heuristic `amount_zscore_vs_sender_history >= 2.0 & is_new_beneficiary == 1.0`). `DelayedReviewSimulator` then resolves flagged items via capacity-limited `HUMAN_TRIAGE_REVIEW` (`48h + U[0,6]h`, `max_daily_reviews = 25/day`) and unflagged fraud via `CUSTOMER_DISPUTE_CHARGEBACK` (`168h + U[0,12]h`, `24h` dispute report lead).

| Metric | Seed `42` | Seed `43` | Seed `44` | 3-Seed Mean (`multi_seed_aggregate`) |
|---|---:|---:|---:|---:|
| `T0` OOF Alert Threshold (`max_fpr=0.02`) | `0.548143` | `0.565090` | `0.567564` | — |
| Total Flagged at Arrival (`MLP` / `Rule`) | `203` (`164` / `51`) | `136` (`107` / `51`) | `225` (`184` / `51`) | **`188.0`** |
| `FALSE_POSITIVE_REJECTED` (Triage) | `180` | `117` | `202` | **`166.33`** |
| `CONFIRMED_KNOWN_FRAUD` / `UNFLAGGED_GENUINE` | `35` / `3,103` | `35` / `3,166` | `35` / `3,081` | `35.0` / `3,116.67` |
| `CONFIRMED_EMERGING_ATO` Total (`Triage` / `Dispute`) | `47` (`5` / `42`) | `47` (`4` / `43`) | `47` (`5` / `42`) | **`47.0`** (**`4.67`** / **`42.33`**) |
| `PENDING_POST_T1` ATO Holdout (`> 2026-04-30`) | `1` | `1` | `1` | **`1.0`** |
| Cumulative ATO Released (`R4 / R5 / R6 / R7 / R8`) | `0 / 4 / 21 / 34 / 46` | `0 / 4 / 21 / 34 / 46` | `0 / 4 / 21 / 35 / 46` | **`0.0 / 4.0 / 21.0 / 34.33 / 46.0`** |
| Mean ATO Confirmation Delay (`min`–`max` h) | `161.220` (`48.687`–`179.909`) | `163.975` (`49.348`–`179.919`) | `161.048` (`50.028`–`179.542`) | **`162.081` h** |
| Max Daily Triage Load / Overflow Delayed Items | `9` / `0` | `10` / `0` | `10` / `0` | `<= 25/day` (`0` overflow) |

---

## 5. Stage 4 Comparison Protocol & Measured `Val_May` Verification Results

Executed by [`src/fraud_ml/experiments/run_stage4_protocol.py`](../src/fraud_ml/experiments/run_stage4_protocol.py) (`include_test=False` everywhere, evaluating strictly on `Val_May` across `20,683` rows / `257` fraud / `75` ATO events; `54` ATO across the 4 recipients).

### 5.1 Protocol Configuration & Fairness Rules

- **Shared Model & Init:** `FedShieldMLP(33 -> 64 -> 32 -> 1, dropout=0.15)` initialized identically from [`models_export/handoff_p2/initial_mlp_v1.pt`](../models_export/handoff_p2/initial_mlp_v1.pt).
- **Optimizer & Loss:** `AdamW(lr=1e-3, weight_decay=1e-4)`, `batch_size=256`, `BCEWithLogitsLoss(pos_weight=min(50.0, n_neg / n_pos))`.
- **Training Budget:** `fedavg_local_epochs = 2` per round across `R1..R8`; `12` epochs for `recipient_local_only_before`, `source_local_only_after`, `centralized_source_confirmed_ref`, and `centralized_pooled_ref`.
- **Privacy-Preserving Federated Preprocessing:** `fedavg` fits `CausalPreprocessor.from_federated_stats(...)` strictly on `R1` (`T0_JanFeb` known patterns, `29,284` rows) bank-local `(count, sum, sum_sq)` summaries—zero raw data pooling. Local-only arms fit strictly on each bank's private silo rows.
- **Operating Threshold Policy:** Each arm/bank calibrates its operating threshold strictly on its own `Val_May` via `select_threshold_for_max_fpr(..., max_fpr=0.02)` (`2%` false-positive budget), alongside threshold-free `emerging_ap` and `emerging_recall_at_2pct_fpr`.
- **Default 3-Seed Execution:** `.\.venv\Scripts\python.exe -m src.fraud_ml.experiments.run_stage4_protocol` executes all `3` seeds (`[42, 43, 44]`) in **`125.789s`** (`seed=42`: `45.122s`, `seed=43`: `37.934s`, `seed=44`: `42.347s`), recording per-seed results and `mean +/- std` dispersion in [`evaluation/results/stage4_protocol_val_results.json`](../evaluation/results/stage4_protocol_val_results.json) (use `--seeds 42` for single-seed runs).

### 5.2 Measured `Val_May` Arm Comparison (`stage4_protocol_val_results.json`, `seed=42` & 3-Seed `[42, 43, 44]`)

#### Canonical `seed=42` Comparison Table (`evaluation/results/stage4_protocol_val_results.json`, `45.122s`)

| Arm Name | Privacy Scope | Source `Axis` Emg. Recall | Mean Recip. Emg. Recall | Worst Recip. Emg. Recall | Mean Recip. Transfer Gain | Mean Recip. Known Macro Recall | Mean Recip. Overall AP | Mean Recip. FPR |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `recipient_local_only_before` | `BANK-LOCAL SILO (NO COLLABORATION)` | 0.0000 | 0.0000 | 0.0000 | +0.0000 | 0.4044 | 0.3924 | 0.0152 |
| `fedavg_before_r3` | `FEDERATED PLAINTEXT (PRE-EMERGENCE R3)` | 0.0000 | 0.0147 | 0.0000 | — | 0.3646 | 0.3168 | 0.0153 |
| `fedavg_before` (`R4`) | `FEDERATED PLAINTEXT (PRE-EMERGENCE)` | 0.0000 | 0.0294 | 0.0000 | +0.0000 | 0.3646 | 0.3279 | 0.0151 |
| `fedavg_after` (`R8`) | `FEDERATED PLAINTEXT (POST-RELEASE)` | 0.0000 | 0.0132 | 0.0000 | -0.0163 | 0.3842 | 0.3829 | 0.0112 |
| `centralized_source_confirmed_ref` | **`NON-PRIVATE POOLED REFERENCE (R8 CONFIRMED)`** | 0.2857 | 0.3018 | 0.2500 | — | 0.4134 | 0.4396 | 0.0125 |
| `centralized_pooled_ref` | **`NON-PRIVATE POOLED REFERENCE (FULL TRAIN)`** | 0.3333 | 0.4582 | 0.4118 | — | 0.5475 | 0.4927 | 0.0160 |

- **Source Local-Only Progression (`Axis R4` → `Axis R8`, `seed=42`):** Emerging ATO recall improves from **`0.0000`** (`0/21`, `emerging_ap = 0.0142`) at `R4` (`0` ATO) to **`0.2381`** (`5/21`, `emerging_ap = 0.1379`, overall AP `0.3122`) at `R8` (`46` confirmed ATO), a **`+0.2381`** local gain (`+0.1237` emerging AP).
- **Pooled `Val_May` Scores (`NON-PRIVATE POOLED REFERENCE`, `seed=42`, `20,683` rows):** `centralized_source_confirmed_ref` (`63,940` train rows, `46` ATO) achieves overall AP `0.3896`, ROC-AUC `0.9301`, emerging recall `0.2933` (`22/75`, `emerging_ap = 0.0491`), known macro recall `0.4366`; `centralized_pooled_ref` (`64,124` train rows, `230` ATO) achieves overall AP `0.4610`, ROC-AUC `0.9399`, emerging recall `0.4267` (`32/75`, `emerging_ap = 0.0987`), known macro recall `0.5902`.

#### Multi-Seed Summary (`[42, 43, 44]`, `total_runtime_sec = 125.789s`, `mean +/- std`)

| Arm Name | Source `Axis` Emg. Recall | Mean Recip. Emg. Recall | Worst Recip. Emg. Recall | Mean Recip. Transfer Gain | Mean Recip. Known Macro Recall | Mean Recip. AP | Mean Recip. FPR |
|---|---:|---:|---:|---:|---:|---:|---:|
| `recipient_local_only_before` | `0.0000 +/- 0.0000` | `0.0049 +/- 0.0069` | `0.0000 +/- 0.0000` | `+0.0000` | `0.4000 +/- 0.0035` | `0.3966 +/- 0.0032` | `0.0152 +/- 0.0001` |
| `fedavg_before_r3` | `0.0000 +/- 0.0000` | `0.0147 +/- 0.0000` | `0.0000 +/- 0.0000` | — | `0.3632 +/- 0.0010` | `0.3163 +/- 0.0006` | `0.0133 +/- 0.0018` |
| `fedavg_before` (`R4`) | `0.0000 +/- 0.0000` | `0.0196 +/- 0.0069` | `0.0000 +/- 0.0000` | `+0.0000` | `0.3663 +/- 0.0024` | `0.3277 +/- 0.0007` | `0.0138 +/- 0.0014` |
| `fedavg_after` (`R8`) | `0.0000 +/- 0.0000` | `0.0044 +/- 0.0062` | `0.0000 +/- 0.0000` | `-0.0152 +/- 0.0007` | `0.3890 +/- 0.0039` | `0.3837 +/- 0.0038` | `0.0110 +/- 0.0006` |
| `centralized_source_confirmed_ref` | `0.2540 +/- 0.0224` | `0.3264 +/- 0.0251` | `0.2719 +/- 0.0310` | — | `0.4271 +/- 0.0147` | `0.4512 +/- 0.0085` | `0.0154 +/- 0.0021` |
| `centralized_pooled_ref` | `0.2698 +/- 0.0594` | `0.4867 +/- 0.0242` | `0.4314 +/- 0.0277` | — | `0.5650 +/- 0.0154` | `0.4737 +/- 0.0161` | `0.0143 +/- 0.0016` |

- **Source Local Progression (`Axis R4` → `R8`, 3-seed):** `0.0000 +/- 0.0000` (`AP = 0.0140`) → **`0.2063 +/- 0.0224`** (`AP = 0.1275`), gain = **`+0.2063 +/- 0.0224`**.

### 5.3 Per-Bank `Val_May` Breakdown & `R1..R8` Round Trace (`seed=42`)

| Bank | `local_before` Emg Rec / Emg AP / Known | `fedavg_before` (`R4`) Emg Rec / Emg AP / Known | `fedavg_after` (`R8`) Emg Rec / Emg AP / Known | `cent_source_confirmed` Emg Rec / Emg AP / Known | `cent_pooled_ref` Emg Rec / Emg AP / Known |
|---|---|---|---|---|---|
| **`Axis`** | `0.0000` / `0.0142` / `0.2708` | `0.0000` / `0.0178` / `0.2708` | `0.0000` / `0.0242` / `0.3333` | `0.2857` / `0.1109` / `0.3542` | `0.3333` / `0.1989` / `0.5417` |
| **`HDFC`** | `0.0000` / `0.0037` / `0.4154` | `0.0000` / `0.0013` / `0.3814` | `0.0000` / `0.0023` / `0.3814` | `0.4000` / `0.0449` / `0.4480` | `0.5000` / `0.0679` / `0.6480` |
| **`ICICI`** | `0.0000` / `0.0080` / `0.2930` | `0.0000` / `0.0050` / `0.2751` | `0.0526` / `0.0089` / `0.3763` | `0.2632` / `0.0685` / `0.3671` | `0.4211` / `0.1427` / `0.4418` |
| **`Kotak`** | `0.0000` / `0.0485` / `0.4638` | `0.1176` / `0.0306` / `0.3638` | `0.0000` / `0.0303` / `0.3838` | `0.2941` / `0.2095` / `0.3838` | `0.4118` / `0.3052` / `0.5192` |
| **`SBI`** | `0.0000` / `0.0041` / `0.4452` | `0.0000` / `0.0026` / `0.4381` | `0.0000` / `0.0031` / `0.3952` | `0.2500` / `0.0145` / `0.4548` | `0.5000` / `0.0617` / `0.5810` |

| Round | `Axis` Weight (`n / total`) | `Axis` ATO | `Axis` Emg Rec | Recip. Mean Emg Rec | Recip. Mean Emg AP | Recip. Known Macro | Recip. Mean AP |
|---|---:|---:|---:|---:|---:|---:|---:|
| `R1` | `0.0953` (`2,791 / 29,284`) | 0 | 0.0000 | 0.0000 | 0.0091 | 0.3462 | 0.2858 |
| `R2` | `0.0953` (`2,791 / 29,284`) | 0 | 0.0000 | 0.0000 | 0.0064 | 0.3480 | 0.3007 |
| `R3` | `0.0953` (`2,791 / 29,284`) | 0 | 0.0000 | 0.0147 | 0.0084 | 0.3646 | 0.3168 |
| `R4` | `0.0953` (`2,962 / 31,070`) | 0 | 0.0000 | 0.0294 | 0.0099 | 0.3646 | 0.3279 |
| `R5` | `0.0948` (`3,742 / 39,460`) | 4 | 0.0000 | 0.0294 | 0.0109 | 0.3498 | 0.3449 |
| `R6` | `0.0957` (`4,590 / 47,978`) | 21 | 0.0000 | 0.0279 | 0.0101 | 0.3917 | 0.3614 |
| `R7` | `0.0960` (`5,428 / 56,520`) | 34 | 0.0000 | 0.0132 | 0.0105 | 0.3792 | 0.3703 |
| `R8` | `0.0963` (`6,155 / 63,940`) | 46 | 0.0000 | 0.0132 | 0.0111 | 0.3842 | 0.3829 |

### 5.4 Honest Empirical Findings (Rare-Client Dilution & Known-Pattern Retention)

1. **The Emerging Transfer Signal Is Real (`centralized_source_confirmed_ref` = `0.3018` vs `0.3264 +/- 0.0251` 3-seed):** Pooling the exact `R8` manifest rows (`46` `Axis` ATO rows, `0` recipient ATO rows) transfers `possible_account_takeover` detection strongly across all four zero-exposure recipients (`HDFC 0.4000`, `ICICI 0.2632`, `Kotak 0.2941`, `SBI 0.2500` in `seed=42`). Likewise, `Axis` alone reaches `0.2381` ATO recall when trained locally on `R8` (`0.2063 +/- 0.0224` 3-seed).
2. **Naive Sample-Weighted FedAvg Severely Dilutes Rare Emerging Updates:** Under standard sample-count aggregation (`n_i / total_n` with `local_epochs = 2`), `Axis` holds only **`9.63%`** of total aggregation weight (`6,155 / 63,940`) at `R8`, whereas the four unexposed recipients (`HDFC 33.42%`, `SBI 31.35%`, `ICICI 20.07%`, `Kotak 5.53%`) hold **`90.37%`** weight with **`0` ATO labels** (`46 / 63,940 = 0.072%` of federated rows). Averaging `Axis`'s gradient step (`9.63%`) with four zero-ATO clients (`90.37%`) washes out the ATO representation: `fedavg_after` drops to **`0.0132`** recipient mean ATO recall (`0.0044 +/- 0.0062` across 3 seeds), `0.0000` at `Axis`, and `adaptation_delay.achieved = false` (`threshold_gain = 0.05` unachieved across `R5..R8`), even as overall known-fraud AP climbs from `0.2858` (`R1`) to `0.3829` (`R8`).
3. **Known-Pattern Retention & Per-Bank Variance:** Mean recipient known macro recall remains stable across rounds (`0.3646` `R3` → `0.3646` `R4` → `0.3842` `R8` in `seed=42`, delta `+0.0196` vs `R3` / `R4`). Under strict per-bank `-0.05` forgetting checks (`compute_cross_bank_transfer_summary`), both `fedavg_r8_vs_r3` and `fedavg_r8_vs_r4` show `any_forgetting_detected = false` across all 3 seeds (`42, 43, 44`), with `ICICI` gaining `+0.1012` to `+0.1283` and `SBI` dipping slightly (`-0.0429`, `-0.0357` in seed `44` vs `R3`); against standalone local baselines (`fedavg_r8_vs_local_before`), `Kotak` shows `-0.0800` (`seed=42`) / `-0.0600` (`seeds 43, 44`).
4. **Motivation for Stage 5 & Person 2 Extensions:** This un-tuned baseline diagnoses why naive FedAvg underperforms on minority-silo emergence and directly motivates Stage 5 validation-tuned strategies (`equal_client_fedprox` `1/K` weighting + FedProx regularization) compared on the exact same `Val_May` protocol.

### 5.5 Reproducible Execution Commands & Person 2 `ckks_fedavg_after` Integration Hook

```powershell
# Person 1 — Build/verify Stage 4 manifests, audit, and delayed review timeline
.\.venv\Scripts\python.exe -m src.fraud_ml.scenarios.emerging

# Person 1 — Run default 3-seed Stage 4 protocol verification (Val_May only, seeds 42 43 44, ~125.8s)
.\.venv\Scripts\python.exe -m src.fraud_ml.experiments.run_stage4_protocol

# Person 1 — Run single canonical seed=42 Stage 4 protocol verification (~45.1s)
.\.venv\Scripts\python.exe -m src.fraud_ml.experiments.run_stage4_protocol --seeds 42
```

**Person 2 Flower + TenSEAL CKKS Integration Contract (`ckks_fedavg_after` / `recipient_ckks_after`):**

Person 2 runs 5-client Flower FedAvg and TenSEAL CKKS encryption (`R1..R8`) using `models_export/handoff_p2/initial_mlp_v1.pt`, `round_manifests_seed_{seed}.json`, `load_round_bank_dataloader(...)`, and `CausalPreprocessor.from_federated_stats(R1_stats)`—evaluating strictly on `Val_May` (`include_test=False`) and dropping their `R8` per-bank `evaluate_scope_with_patterns(...)` dict into `arms["ckks_fedavg_after"]` (also documented inside `ckks_fedavg_after_hook` in [`evaluation/results/stage4_protocol_val_results.json`](../evaluation/results/stage4_protocol_val_results.json)):

```python
import json
from src.fraud_ml.evaluation import build_stage4_comparison_table, compute_cross_bank_transfer_summary

with open("evaluation/results/stage4_protocol_val_results.json", "r", encoding="utf-8") as fh:
    protocol_results = json.load(fh)

arms = {
    k: v
    for k, v in protocol_results["per_seed"]["42"]["arms"].items()
    if k != "source_local_only_after"
}
arms["ckks_fedavg_after"] = {
    "privacy_scope": "FEDERATED CKKS ENCRYPTED (POST-RELEASE)",
    "round_id": "R8",
    "by_bank": ckks_r8_by_bank,  # {bank: evaluate_scope_with_patterns(y_val, y_prob_val, meta_val, threshold=thr_val)}
}
comparison_rows = build_stage4_comparison_table(arms)
ckks_transfer = compute_cross_bank_transfer_summary(arms["fedavg_before"]["by_bank"], ckks_r8_by_bank)
```

---

## 6. Team Ownership Boundary & Held-Out `Test_Jun` Quarantine

| Team Member | Stage 4 Ownership | Primary Artifacts |
|---|---|---|
| **Person 1** (Data Science & Evaluation) | Scenario design, bank exposure matrix, campaign/entity independence audit, delayed review simulator, `round_manifests*.json`, pure-PyTorch reference protocol verification (`Val_May`), and Person 3 replay stream | [`configs/emerging_scenario_v1.json`](../configs/emerging_scenario_v1.json), [`configs/bank_exposure_matrix_v1.json`](../configs/bank_exposure_matrix_v1.json), [`src/fraud_ml/scenarios/emerging.py`](../src/fraud_ml/scenarios/emerging.py), [`src/fraud_ml/scenarios/review_simulator.py`](../src/fraud_ml/scenarios/review_simulator.py), [`src/fraud_ml/evaluation/emerging_metrics.py`](../src/fraud_ml/evaluation/emerging_metrics.py), [`src/fraud_ml/experiments/run_stage4_protocol.py`](../src/fraud_ml/experiments/run_stage4_protocol.py), [`evaluation/results/stage4_review_timeline_v1.json`](../evaluation/results/stage4_review_timeline_v1.json), [`evaluation/results/stage4_protocol_val_results.json`](../evaluation/results/stage4_protocol_val_results.json) |
| **Person 2** (FL & Privacy) | Flower FedAvg client/server orchestration, TenSEAL CKKS ciphertext packing (`N=8192` 2-chunk or `N=16384` single ciphertext for `4,289` params), and encrypted `ckks_fedavg_after` (`recipient_ckks_after`) results | Consumes `handoff_p2/`, `round_manifests*.json`, `load_round_bank_dataloader`, and `ckks_fedavg_after_hook` |
| **Person 3** (App & CPU Integration) | FastAPI scoring UI, reviewer confirmation workflow demo, and timeline playback | Consumes [`data/versions/dataset_v2/handoffs/stage4_replay_p3.json`](../data/versions/dataset_v2/handoffs/stage4_replay_p3.json) (`41` chronological events: `25` `Axis T1_MarApr` + `16` recipient `Val_May`) |

### Held-Out `Test_Jun` Quarantine Guarantee

- Programmatic enforcement: [`load_bank_split`](../src/fraud_ml/data/splits.py#L167-L187) and [`load_centralized_split`](../src/fraud_ml/data/splits.py#L190-L209) (via [`_load_split_files`](../src/fraud_ml/data/splits.py#L156-L160)) raise `PermissionError` whenever `split == "test"` unless `include_test=True` is explicitly passed.
- Every training, simulation, replay, and Stage 4 validation pipeline (`review_simulator.py`, `load_round_bank_split`, `load_round_bank_dataloader`, `build_person3_replay`, and `run_stage4_protocol.py`) strictly passes `include_test=False` and records `test_split_touched: false`.
- `Test_Jun` (`20,117` rows, `289` fraud, `86` `possible_account_takeover`) remains completely untouched until Stage 5's final frozen model evaluation.
