# FedShield Separately Versioned `v2_47` (47-Feature) vs `v1` (33-Feature) Development Report

- **Evaluated Populations (Dev Only):** `dev_pop_seed_101, dev_pop_seed_102`
- **Sealed Population Quarantine:** `eval_pop_seed_999_SEALED` untouched (`sealed_eval_touched=False`, `151` files verified at `parity_passed=True`).
- **Frozen `v1` Integrity:** `37 / 37` canonical SHA-256 checksums intact.
- **Causality & Federated R1 Scaler Parity (`v2_47`):** Future-mutation diff = `0.0e+00`, federated vs pooled R1 max scaler diff = `2.33e-10`.

## Paired `Test_Jun` Comparison (`source_boost8x_fedprox`, `seeds = [42, 43, 44]`, `Val_May`-Calibrated Thresholds)

| Dev Pop | Scenario | Contract | Overall AP | Δ AP | Known Macro Recall | Δ Known | Mule Recall | Δ Mule | Emerging Recall | Δ Emerging | FPR |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `dev_pop_seed_101` | `emerging_ato_axis_allbanks_v2` | `v1 (33f)` | 0.2975 | — | 0.3260 | — | 0.0000 | — | 0.0208 | — | 0.0112 |
| `dev_pop_seed_101` | `emerging_ato_axis_allbanks_v2` | **`v2_47 (47f)`** | 0.3527 | +0.0552 | 0.5433 | +0.2172 | 0.8875 | +0.8875 | 0.0298 | +0.0089 | 0.0105 |
| `dev_pop_seed_101` | `emerging_ato_sbi_hdfc_allbanks_v2` | `v1 (33f)` | 0.3782 | — | 0.3726 | — | 0.0000 | — | 0.0423 | — | 0.0121 |
| `dev_pop_seed_101` | `emerging_ato_sbi_hdfc_allbanks_v2` | **`v2_47 (47f)`** | 0.3917 | +0.0134 | 0.5400 | +0.1674 | 0.8056 | +0.8056 | 0.0474 | +0.0051 | 0.0129 |
| `dev_pop_seed_101` | `emerging_rapid_burst_hdfc_allbanks_v2` | `v1 (33f)` | 0.2247 | — | 0.2174 | — | 0.0000 | — | 0.4191 | — | 0.0151 |
| `dev_pop_seed_101` | `emerging_rapid_burst_hdfc_allbanks_v2` | **`v2_47 (47f)`** | 0.3153 | +0.0906 | 0.4275 | +0.2102 | 0.8542 | +0.8542 | 0.4304 | +0.0114 | 0.0116 |
| `dev_pop_seed_102` | `emerging_ato_axis_allbanks_v2` | `v1 (33f)` | 0.2921 | — | 0.3898 | — | 0.1458 | — | 0.0175 | — | 0.0130 |
| `dev_pop_seed_102` | `emerging_ato_axis_allbanks_v2` | **`v2_47 (47f)`** | 0.3544 | +0.0623 | 0.6040 | +0.2141 | 1.0000 | +0.8542 | 0.0604 | +0.0429 | 0.0122 |
| `dev_pop_seed_102` | `emerging_ato_sbi_hdfc_allbanks_v2` | `v1 (33f)` | 0.3584 | — | 0.4132 | — | 0.1204 | — | 0.0434 | — | 0.0182 |
| `dev_pop_seed_102` | `emerging_ato_sbi_hdfc_allbanks_v2` | **`v2_47 (47f)`** | 0.4007 | +0.0423 | 0.6061 | +0.1929 | 1.0000 | +0.8796 | 0.0287 | -0.0147 | 0.0140 |
| `dev_pop_seed_102` | `emerging_rapid_burst_hdfc_allbanks_v2` | `v1 (33f)` | 0.2778 | — | 0.2916 | — | 0.0625 | — | 0.2251 | — | 0.0132 |
| `dev_pop_seed_102` | `emerging_rapid_burst_hdfc_allbanks_v2` | **`v2_47 (47f)`** | 0.3601 | +0.0823 | 0.5082 | +0.2167 | 1.0000 | +0.9375 | 0.2620 | +0.0369 | 0.0143 |
