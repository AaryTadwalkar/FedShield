# FedShield academic CPU demonstration bundle

Release `fedshield_v1_dev101_axis_r8_demo_v1` contains the predetermined DEV101 Axis ATO seed-42, canonical 8× boosted FedProx R8 model. Its feature and model contracts are v1.0.0. This is a binary synthetic-data demonstration. Read [intended use](LIMITATIONS.md) in the bundle. The final EVAL999 evaluation concerned the frozen learning procedure, while this exact checkpoint comes from development.

## Setup and smoke test

Use an isolated Python 3.11 environment with the exact CPU packages in `requirements-cpu.txt`. The PyTorch package is the CPU build, obtained from the PyTorch CPU wheel index if it is unavailable in the environment's package source. Run from the extracted ZIP root on the import path. This bundle includes the frozen feature, scaler and MLP source under `src/`. No Flower, TenSEAL, GPU or training package is used. Share the expected `sha256_index.json` digest separately via the Person 2 release record, verify the code/archive before importing it, then pass that exact digest to the runtime loader. Internal SHA-256 verification is an integrity check and provides no publisher authentication by itself.

```bash
python verify_cpu_release.py <release-index-sha256>
```

```python
from cpu_release_adapter import BankBoundInference

scorer = BankBoundInference(bundle_dir, expected_index_sha256=trusted_release_index_digest)
responses = scorer.score_features("Axis", ordered_features, transaction_ids=["tx-001"])
```

`score_features(bank, features, transaction_ids=...)` takes one mapping with exactly the 33 field names, or a numeric pandas DataFrame in `feature_contract.json` order. Do not standardize upstream. Ordered table columns are checked, named mappings are reordered deterministically, and binary values must be 0 or 1. This endpoint returns one record per row in input order. The table cannot itself establish bank ownership or feature chronology; the application must supply only data engineered from the authenticated sender bank's pre-decision snapshot.

```python
result = scorer.score_transaction(
    "Axis", raw_transaction, prior_bank_history, account_banks=account_id_to_home_bank
)
```

`score_transaction` requires `transaction_id`, `timestamp`, `sender_account_id`, `receiver_account_id`, `bank_id`, `amount`, `transaction_type`, and `merchant_category`. Use UTC whole-second timestamps, exact vocabulary from the frozen feature contract and finite positive amounts. History is a pandas DataFrame with the same schema. An explicitly empty DataFrame represents known cold start. The caller owns authoritative data availability. The wrapper checks every historical sender's home bank, accepts a cross-bank receiver, rejects duplicates/current rows, and requires a known strictly earlier event snapshot. It rejects same-second and fractional-second histories where v1's seconds/ID ordering cannot certify decision-time visibility. This is a serving input boundary. Frozen feature computation is unchanged. The current transaction is scored once against the existing snapshot; append it to future history only after inference. Engineered inference is supported where Person 3 can supply a qualified feature vector but cannot supply the raw history contract.

The response contains `transaction_id`, `scoring_bank`, `fraud_risk_score`, `applied_threshold`, `threshold_id`, `model_alert`, `model_version`, `feature_schema_version` and `status`. Use authenticated route state and the sender's authoritative home-bank ownership to map exact IDs `Axis`, `HDFC`, `ICICI`, `Kotak`, `SBI`. The model alerts when the sigmoid score is **greater than or equal to** the bound calibration threshold. Each bank's exact R8 threshold and calibration provenance are in `bank_thresholds.json`. Reject missing or unknown bank IDs. Do not use a universal fallback. Sigmoid output is a risk score without evidence for calibrated transaction-level probability. `model_alert` is binary. Application policy owns approve, step-up, hold and block. It may present separate observed behavioral indicators, with no model-generated subtype probabilities.

`fixtures.json` contains five synthetic bank cases with expected features, scaled values, scores and alerts. The smoke test checks every bank, exact scaled fixture inputs, offline/online parity, and below/at/above threshold boundaries. Treat `ValueError` from bad requests as a validation failure. Failed asset identity, configuration or model load should block activation and retain the last verified release. Do not write labels, account history, secrets or asset paths into shared error bodies.

## Updating the model

Stage a new immutable directory and verify the separately trusted archive/index digest, all manifest entries, contract versions, tensor schema, scaler binding and all five bank thresholds. Review any schema, threshold or source-provenance change before activation. Run the fixture suite and application-level ownership, webhook/auth, request validation, single/batch, cold start, equal-second failure and rollback tests. Reload the verified candidate in isolation, then atomically select it for newly starting requests. Retain the previous valid bundle for rollback and keep version and threshold ID in prediction audit records. Reject incompatible or incomplete packages. Neither inference entry point retrains, invokes encryption or handles BFV keys. Federation and authorized aggregate release remain separate.

## Person 3 workspace assessment

The supplied `person3` folder contains implementation guides and datasets, with no runnable API or adapter source to inspect. The documented `scripts/live_eval.py` and the prediction payload/CSV in `PERSON3_IMPLEMENTATION_GUIDE_v3.md` should pass `merchant_category` and map `model_alert`/`fraud_risk_score` explicitly instead of inventing `fraud_probability` or overloading policy `decision`. The supplied `synthetic_transactions.csv` header omits `merchant_category`. Obtain the original valid feature from the source pipeline or use an already-qualified engineered record. Do not fill in categories arbitrarily. In the planned `shared/schemas.py` and service prediction boundary, separate authenticated bank identity, model response and policy output. Use the `accounts` lookup in the planned `shared/db_models.py` to bind history; persist model version, feature schema and threshold ID with `fraud_predictions`. Keep the current model authorization and application graph policy independent. No Person 3 files were changed.
