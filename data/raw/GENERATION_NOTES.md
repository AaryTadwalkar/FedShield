# GENERATION_NOTES.md
## Generator Version: 1.1.0
## Seed: 42
## Generation Date: 2026-11-30

---

## Dataset Dimensions
- Total rows:       104,924
- Genuine rows:     103,544
- Fraud rows:       1,380
- Fraud prevalence: 1.3152%
- Prevalence in range [0.1%, 1.5%]: True

## Contract J - Overlap Coefficients
- Amount overlap (20 quantile bins): **0.955212**
- Hour overlap   (24 hourly bins):   **0.955943**

## Structural Pattern Checks
- fan_out:               {'found': True, 'passes': True, 'n_valid_campaigns': 25, 'campaign_id': 'CMP_FO_0001', 'sender': 'SBI_000199', 'sender_bank': 'SBI', 'n_receivers': 4, 'window_seconds': 186, 'total_amount': 10168.52, 'n_receiver_banks': 4}
- fan_in:                {'found': True, 'passes': True, 'n_valid_campaigns': 25, 'campaign_id': 'CMP_FI_0001', 'receiver': 'SBI_002284', 'n_senders': 4, 'n_sender_banks': 4, 'window_seconds': 457}
- possible_mule_network: {'found': True, 'passes': True, 'n_valid_chains': 15}

## Bank Summary (Contract D)
| Bank | Total TX | Fraud TX | Median INR | Mean INR | TX/Sender | Mean Hour |
|---|---:|---:|---:|---:|---:|---:|
| SBI | 32,914 | 252 | 39,780.54 | 92,883.22 | 9.40 | 12.94 |
| HDFC | 34,840 | 312 | 13,309.42 | 45,117.13 | 13.94 | 14.86 |
| ICICI | 21,122 | 285 | 7,901.91 | 23,628.89 | 10.56 | 14.90 |
| Axis | 10,049 | 243 | 6,013.82 | 15,680.53 | 8.37 | 13.83 |
| Kotak | 5,999 | 288 | 4,439.89 | 10,717.02 | 7.50 | 13.83 |

## Reproducibility SHA-256
- data/raw/synthetic_transactions.csv:         e88e0026096ef888dc767913b031a9b90728054ae7909aa0d55fa9bcac1030b0
- data/versions/dataset_v1/transactions.csv:   0303b4484eb03014ecba9bce89ce12ad48bc6bee4a9f3d763296e3bf16248818
- engineer_features compatibility:             engineer_features() verified: 33 feature columns.
