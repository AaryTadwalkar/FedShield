# FedShield Dataset Specification (`dataset_v1`)

**Version:** `1.1.0` (`dataset_v1` pilot, seed `42`)  
**Owner:** Person 1 — Data Science & Fraud Detection  
**Consumers:** Person 2 (Federated Learning & Privacy), Person 3 (Application & Integration)  
**Primary Reference:** `FedShield_Person1_Implementation_Plan.md`, `FedShield_Revised_Project_Proposal.docx`, [`configs/dataset_v1.json`](../configs/dataset_v1.json), [`dataset_profiling_report.md`](dataset_profiling_report.md)

---

## 1. Research Objective & Scenario Requirements

FedShield investigates:

> *Can privacy-preserving collaborative learning improve detection of emerging fraud patterns at banks with no prior labelled exposure, while maintaining detection of known fraud and limiting false alerts?*

To test this research question without leakage or artificial separability, `dataset_v1` must simultaneously support:

1. **Cross-bank transfer:** Legitimate and suspicious transfers cross institutional boundaries (`SBI`, `HDFC`, `ICICI`, `Axis`, `Kotak`; `15.15%` cross-bank genuine traffic) while keeping each bank's transaction ledger strictly partitioned locally by `bank_id` (sender's bank).
2. **Emerging-pattern detection:** Multiple independent fraud campaigns occur across bi-monthly periods (`Jan–Feb`, `Mar–Apr`, `May–Jun 2026`), tracked by evaluation-only `campaign_id` and `fraud_type` so Stage 4 can introduce a pattern at a source bank and evaluate independent held-out examples at recipient banks with zero prior labelled exposure.
3. **Known-fraud retention:** Baseline patterns remain active throughout all periods so collaborative rounds can be checked for catastrophic forgetting on previously known patterns.
4. **False-alert control & non-trivial separation:** Fraud prevalence is preserved in `[0.1%, 1.5%]` (measured **`1.3152%`**: `1,380` fraud out of `104,924` total rows; `103,544` genuine), global amount and hour-of-day distributions achieve `>= 0.95` histogram-intersection overlap with genuine transactions (`0.955212` amount, `0.955943` hour), and legitimate hard negatives exist for every behavioural pattern.

---

## 2. Synthetic Scope & Explicit Assumptions (Not Real Banking Facts)

> [!IMPORTANT]
> All bank allocations, account distributions, transaction volumes, INR amount scales, and fraud rates in `dataset_v1` are **synthetic simulation assumptions** engineered for reproducible federated learning research. They are **NOT** empirical Indian banking statistics, RBI reports, or NPCI production figures.

Key assumptions and post-audit `dataset_v1` measurements:
- **Time window:** 6 simulated months (`2026-01-01 00:00:00` to `2026-06-30 23:59:59`, UTC-normalized via `calendar.timegm`) across 3 bi-monthly drift periods (`Jan–Feb`, `Mar–Apr`, `May–Jun`).
- **Measured pilot volume (`data/versions/dataset_v1/manifest.json`):** `10,000` accounts and **`104,924`** transactions (`103,544` genuine, `1,380` fraud = **`1.3152%`** prevalence; SHA-256 `0303b4484eb03014ecba9bce89ce12ad48bc6bee4a9f3d763296e3bf16248818`), plus a stratified complete-campaign dev sample (`sample_dev_transactions.csv`: **`2,240`** rows, `226` fraud) and `20` Person 3 payloads (`sample_p3_requests.json`), scalable via [`configs/dataset_v1.json`](../configs/dataset_v1.json) toward `100,000–500,000` records.
- **Currency & rails:** All amounts are positive floats in `INR` (`>= 1.00`) over six digital payment rails (`UPI`, `NEFT`, `RTGS`, `IMPS`, `credit_card`, `debit_card`) and six causally sampled merchant categories (`p2p_transfer`, `retail_merchant`, `utilities_bills`, `ecommerce`, `travel_dining`, `corporate_settlement`).
- **Bank ownership invariant (Contract B):** Every transaction belongs strictly to its sender's bank (`transaction.bank_id == accounts[sender_account_id].bank_id`). Receiver bank is never exposed in raw transaction features.
- **Non-IID heterogeneity (Contract D):** Simulated banks differ deliberately across five axes: account count, transaction-type mix, amount lognormal parameters, per-account activity frequency, temporal hour profile + UPI drift, and fraud-pattern mix.
- **Scenario-then-label causality (Contract E):** Ground-truth labels (`label` in `{0, 1}`) and pattern tags come exclusively from the generative event assigned prior to emitting transactions, never from thresholding observable features afterwards.
- **Causal repeat-beneficiary mechanics (`new_beneficiary_rate = 0.20`):** Inside `data/generators/genuine.py` (`_pick_receivers_batch`), genuine base and burst transactions per bank are processed in chronological timestamp order while maintaining per-sender `seen_same` and `seen_cross` beneficiary books. On a sender's first transaction in the selected pool (intra-bank or cross-bank) or with probability `new_beneficiary_rate = 0.20`, `_pick_unseen_from_pool()` draws an unseen beneficiary and appends it to the sender's book; otherwise it reuses a previously seen beneficiary. Combined with initial cold-start interactions and structural hard negatives, this yields realistic repeat-beneficiary histories where `is_new_beneficiary` separates routine genuine transfers (`0.3363` in `dataset_v2` centralized) from fraudulent drops (`0.9065`) without artificial leakage.
- **Campaign-preserving Contract J calibration (`_calibrate_contract_j`):** After generating genuine and fraud events, `data/generators/__main__.py` adjusts histograms to hit `>= 0.95` overlap without breaking behavioural signatures or split boundaries:
  - *Whole-campaign hour matching:* Non-structural fraud rows are grouped by `campaign_id` and shifted atomically (`ts += delta_h`) from excess hour bins into deficit bins while remaining strictly inside both `[start, end]` and a single Stage 2 split/phase window (`_phase_bounds_list` boundaries `2026-03-01`, `2026-05-01`, `2026-06-01`), keeping `0` cross-split campaign crossings.
  - *Protected amount matching:* All `abnormal_spending` rows, `possible_account_takeover|abnormal_spending` co-tagged rows, multi-tx `ATO` (`probe+drain`) campaigns, and structural patterns (`fan_out`, `fan_in`, `possible_mule_network`) are **protected**; only eligible excess `rapid_burst` and single-tx non-elevated `ATO` rows move from over-represented quantile bins into deficit bins using same-bank genuine candidates first before cross-bank fallback. This achieves **`0.955212`** amount overlap (`20` quantile bins) and **`0.955943`** hour overlap (`24` hourly bins).

---

## 3. Simulated Bank Profiles (Non-IID Silos) & Temporal Drift

Five heterogeneous banks (`SBI`, `HDFC`, `ICICI`, `Axis`, `Kotak`) simulate diverse institutional sizes and payment profiles:

### Configured Bank Parameters (`configs/dataset_v1.json`)

| Bank | Account Share | Target Accounts | Amount `mu / sigma` (ln INR) | Mean TX / Acct | Peak Hour `mu / sigma` | Primary Payment Rails | Segment Skew |
|---|---:|---:|:---:|---:|:---:|---|---|
| **SBI** | 35% | 3,500 | `10.5 / 1.2` | 9 | `13.0 / 3.0` | `NEFT` (30%), `RTGS` (25%) | High corporate/affluent (`28%`) |
| **HDFC** | 25% | 2,500 | `9.5 / 1.5` | 13 | `15.0 / 4.5` | `UPI` (35%), `credit_card` (25%) | Active retail (`45%`) & merchant (`25%`) |
| **ICICI** | 20% | 2,000 | `9.0 / 1.4` | 10 | `15.0 / 4.0` | Balanced across all 6 rails | Balanced multi-segment |
| **Axis** | 12% | 1,200 | `8.8 / 1.3` | 8 | `14.0 / 5.0` | `UPI` (35%), `debit_card` (30%) | Higher casual digital (`30%`) |
| **Kotak** | 8% | 800 | `8.5 / 1.2` | 7 | `14.0 / 3.5` | `IMPS` (38%), `UPI` (30%) | Small-bank edge case; casual/merchant heavy |

### Measured `dataset_v1` Bank & Segment Distributions ([`dataset_profiling_report.md`](dataset_profiling_report.md))

| Bank | Accounts | Total TX | Fraud TX | Fraud % | Median INR | Mean INR | TX/Sender | Mean Hour |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **SBI** | 3,500 | 32,914 | 252 | 0.77% | INR 39,780.54 | INR 92,883.22 | 9.40 | 12.94 |
| **HDFC** | 2,500 | 34,840 | 312 | 0.90% | INR 13,309.42 | INR 45,117.13 | 13.94 | 14.86 |
| **ICICI** | 2,000 | 21,122 | 285 | 1.35% | INR 7,901.91 | INR 23,628.89 | 10.56 | 14.90 |
| **Axis** | 1,200 | 10,049 | 243 | 2.42% | INR 6,013.82 | INR 15,680.53 | 8.37 | 13.83 |
| **Kotak** | 800 | 5,999 | 288 | 4.80% | INR 4,439.89 | INR 10,717.02 | 7.50 | 13.83 |
| **Total** | **10,000** | **104,924** | **1,380** | **1.32%** | — | — | — | — |

Each account inside a bank is assigned one of four `customer_segment` profiles with generator-internal latent baselines (`retail_salaried`: `4,023` / `40.23%`, `micro_merchant`: `2,379` / `23.79%`, `affluent_corporate`: `1,909` / `19.09%`, `casual_digital`: `1,689` / `16.89%`), creating realistic within-bank customer variance without leaking latent parameters into `accounts.csv`.

### Measured Temporal Drift (`Jan–Jun 2026`, [`dataset_profiling_report.md`](dataset_profiling_report.md))

| Period | Total TX | Fraud TX | UPI Fraction | Mean Amount (INR) |
|---|---:|---:|---:|---:|
| `Jan-Feb` | 29,382 | 391 | 0.2363 | INR 47,750.75 |
| `Mar-Apr` | 34,742 | 443 | 0.2789 | INR 51,023.41 |
| `May-Jun` | 40,800 | 546 | 0.3147 | INR 53,292.29 |

---

## 4. Six Behavioural Fraud Patterns & Legitimate Hard Negatives

`dataset_v1` models six working behavioural patterns (`1,380` total fraud rows; consistent with `FedShield_Revised_Project_Proposal.docx` §02):

| # | Pattern ID (`fraud_type`) | Rows (Share) | Behavioural Mechanism | Legitimate Hard Negatives Included | Multi-label Overlap |
|---|---|---:|---|---|---|
| 1 | `abnormal_spending` | 337 (`24.42%`) | Amount significantly exceeds the account's normal baseline (`acct_mu + shift`), with ~25% mild-shift cases (`+0.20`) | 2% of genuine txs are `2.0x–3.5x` legitimate large purchases | Standalone `abnormal_spending` (`212` ATO rows also co-tagged `abnormal_spending`) |
| 2 | `rapid_burst` | 384 (`27.83%`) | `3–7` clustered transactions within `180–600s` across same/cross-bank receivers | 4% of genuine accounts exhibit legitimate `3–6` tx burst days within 20 minutes | `91` `fan_out` rows also co-tagged `rapid_burst` (`475` total `y_pat_rapid_burst`) |
| 3 | `possible_account_takeover` | 391 (`28.33%`) | Combined behavioural shift: off-peak/shoulder timing (`22%`) + fresh unseen beneficiary (`55%` cross-bank) + optional elevated spend / 2-tx `probe+drain` | Genuine accounts independently have 5% off-peak txs, 20% `new_beneficiary_rate`, 2% large txs | `212/391` rows co-tagged `abnormal_spending` (no 2-tx `rapid_burst` tag) |
| 4 | `fan_out` | 91 (`6.59%`) | One sender distributes funds to `>= 3` distinct recipients across `>= 2` banks within `<= 300s`, total `>= INR 10,000` (`25` campaigns) | `10` genuine batch/expense disbursements (`label=0`) by corporate/merchant accounts | Always co-tagged `fan_out\|rapid_burst` |
| 5 | `fan_in` | 132 (`9.57%`) | `>= 4` distinct senders across `>= 2` banks pay one common receiver within `<= 600s` (`25` campaigns) | `12` legitimate popular `micro_merchant` accounts receiving clustered payments from `4–7` genuine senders | Standalone `fan_in` |
| 6 | `possible_mule_network` | 45 (`3.26%`) | 5-node, 3-fraud-hop chain across distinct adjacent banks (`Victim [label=0] -> MuleA -> MuleB -> MuleC -> Consolidator`) within `300s/hop` and `>= 80%` retention (`15` chains) | Victim's outgoing leg is explicitly `label=0` (victim is not the fraud actor) | Multi-hop rapid pass-through |

---

## 5. Initial Fraud Exposure Assumptions (Supporting Stage 4)

In `dataset_v1` (pilot), all 6 patterns are generated across banks and across all 3 time periods (`Jan–Feb`, `Mar–Apr`, `May–Jun`) with explicit `campaign_id`s so Stage 2 feature validation and Stage 3 centralized/local baselines can inspect every pattern.

For the **Stage 4 emerging-fraud experiment**, [`configs/dataset_v1.json`](../configs/dataset_v1.json) documented `fan_in` as an initial candidate; subsequent Stage 2 empirical analysis (`DEC-006`) selected **`possible_account_takeover`** as the primary designated emerging pattern in [`configs/bank_exposure_matrix_v1.json`](../configs/bank_exposure_matrix_v1.json) (Source Bank: `Axis`; Recipient Banks: `HDFC`, `ICICI`, `Kotak`, `SBI`) because it is 100% computable from private bank-local causal history and supplies `8–19` `Val_May` and `7–28` independent held-out `Test_Jun` cases across recipient banks (`21` `Val_May` / `26` `Test_Jun` at `Axis`):

| Bank | Role in Emerging Experiment | Initial Labelled Exposure (`T0_JanFeb`) | Post-Confirmation Update (`T1_MarApr`) | `Val_May` / `Test_Jun` ATO Counts |
|---|---|---|---|---:|
| **Axis** | Primary Source Bank | Exposed to known patterns (`abnormal_spending`, `rapid_burst`, `fan_out`, `fan_in`, `possible_mule_network`); **`possible_account_takeover`** held out (`0` of `20`) | Observes `47` `T1_MarApr` ATO events (`46` confirmed `<= 2026-04-30` released across `R5..R8`; `1` `PENDING_POST_T1`) | `21` / `26` |
| **HDFC, ICICI, Kotak, SBI** | Recipient Banks (`4` silos, incl. small-bank `Kotak`) | **Zero labelled exposure** to `possible_account_takeover` (`0` of `78`) | **Zero labelled exposure** (`0` of `85` recipient `T1` ATO rows); evaluated before vs. after collaborative update | `54` (`8–19`/bank) / `60` (`7–28`/bank) |

*(Note: Campaign isolation ensures `0` `campaign_id`, sender, or `(sender, receiver)` pair overlap across training/confirmation and held-out evaluation sets; see [`dataset_validation_report.md`](dataset_validation_report.md).)*

---

## 6. Intended Experiments & Volume Scaling Plan

1. **Pilot (`dataset_v1`, `104,924` rows / `sample_dev_transactions.csv`: `2,240` rows):** Used by Person 1 (Stages 2–6), Person 2 (local client loaders & FedAvg/CKKS wiring), and Person 3 (SQLite DB, API payload validation, scenario replay).
2. **Split architecture (Stage 2):** Chronological `train` (`Jan–Apr`: `64,124`), `val` (`May`: `20,683`), and held-out `test` (`Jun`: `20,117`) partitions in `dataset_v2` with campaign isolation and bank-local manifests.
3. **Scaling option:** Controlled strictly by `target_accounts` in [`configs/dataset_v1.json`](../configs/dataset_v1.json) (e.g., `10,000` → `30,000` accounts = `~300k` transactions) only if baseline and FL turnaround times remain practical.
