# Stage 5D CPU release record

**Release** `fedshield_v1_dev101_axis_r8_demo_v1`, frozen feature and model contracts `1.0.0`. The checkpoint is the selected DEV101 Axis ATO training/review seed 42, canonical 8× boosted FedProx R8 fit pinned by procedure at `aca1bea9fd6083128f5e55da798e8289f217439d` before EVAL999 access. Stage 5D reused the staged assets byte-for-byte for weights and scaler. Threshold metadata was wrapped with the release version and bank identifiers. Every threshold and calibration result exactly matches the pinned Stage 5A R8 trace. No training, parameter selection, retuning, EVAL999 scoring, June reads or new encryption experiments were performed.

## Release identity and integrity

Directory `models_export/fedshield_v1_dev101_axis_r8_demo_v1/`. ZIP `models_export/fedshield_v1_dev101_axis_r8_demo_v1.zip` (51,694 bytes, 18 members; 158,299 bytes uncompressed). It contains safe model state, v1 config/contracts, scaler, all five calibrated operating points, labels, manifest and digest index, the frozen CPU runtime subset, adapter, synthetic fixtures with expected scores, smoke checks, dependencies, README and limitations. No raw datasets, final evaluation records, bank updates or HE keys are included. The original Person 1 export remains unchanged.

| Artifact | SHA-256 |
|---|---|
| ZIP | `2ffdd42f7dc7384c6058c83c1378a67dbd57b5b4c668b00830dac0a2b1a6692f` |
| `sha256_index.json` | `cdaa2affd0411c67cf0424000b5ca1492047ba5ba5101e5d25cac232d177ab62` |
| `model.pt` | `6c3bff0a79d6405c625cf0e6d33a34732a780008c410fa7ad1f4ebeccef60803` |
| `preprocessor.json` | `a5b6191fbcb9b19fc5231d56bdeb1d4a6428cb38b9bae192494dbd53aeea6dad` |
| `bank_thresholds.json` (packaged) | `fcd2ec055ca2c0ca803dd8b905358d39c710de4722c5ce189a834b622af7af65` |
| Frozen `feature_contract.json` | `1a40eb40cdbbcca22d898065f30b18a90f7898248d0e7d73012d00870d294698` |
| Frozen `model_contract.json` | `dcb1cb1f09df184592bc4f7b8a470f21d17dc73440d85beff1726719077e65e3` |

The Git-tracked record is the separate reference for checking the ZIP/index. These checksums establish artifact integrity and were not independently publisher-signed. The ZIP was extracted into a separate ignored directory and smoke-tested in isolated Python mode, loading the bundled source without importing Flower or TenSEAL.

## Threshold and CPU verification

| Bank | Threshold (display rounded) | DEV101 May rows with bitwise scores and matching decisions |
|---|---:|---:|
| Axis | .7362709641 | 4,023 |
| HDFC | .7441266179 | 13,824 |
| ICICI | .7590333819 | 8,358 |
| Kotak | .7610292435 | 2,373 |
| SBI | .7864221931 | 13,024 |

CPU verification matched all 4,289 float32 parameter words and the exact scaler arrays. The model is in eval mode. All 41,602 DEV101 May scores were bitwise equal to the staged reference. All five bank thresholds reproduced early-May calibration and all five late-May metric blocks reproduced the archived results exactly. Synthetic fixtures passed 20 batch and 20 raw/online scores within `1e-6`, exact preprocessing and feature comparisons, all binary decisions, and 15 engineered threshold-boundary decisions (below, equal, above). Invalid/missing bank and features, reordered tables, nonfinite inputs, wrong-bank ownership, duplicate/current/future/same-second rows, unsupported categories and corrupt/missing assets were rejected. The raw interface uses the original bank-local extractor within its supported pre-decision snapshot domain; ambiguous same-second and fractional-second use is excluded by input checks. The validation audit is `data/versions/stage5d_cpu_verification_v1.json`.

Local warm-cache measurements on one PyTorch thread, Intel Core i5-13450HX, PyTorch 2.5.1+cpu, NumPy 2.4.6, pandas 3.1.2. `perf_counter_ns`, 10 warm-ups and 100 sequential measurements for request components. Checkpoint/bundle loads used 5 warm-ups and 30 calls. Each cell is median / p95 milliseconds per batch. Threshold comparisons time only the vector operation. The isolated feature benchmark included validation and three preceding history rows. No network, persistence or application policy run was timed.

| Batch size | Preprocessing ms | Model+sigmoid ms | Threshold vector ms |
|---:|---:|---:|---:|
| 1 | .727 / 1.538 | .040 / .052 | .0006 / .0007 |
| 32 | .666 / .748 | .041 / .044 | .0005 / .0006 |
| 256 | .724 / 1.053 | .073 / .105 | .0006 / .0006 |
| 1024 | .766 / 1.070 | .140 / .158 | .0007 / .0008 |

Checkpoint load **1.017 / 2.157 ms**; verified bundle load **10.375 / 22.035 ms**; raw extraction **6.964 / 11.424 ms**. Results are local component times, not banking transaction latency. **30 tests passed**, one older provisional-export case skipped because its artifact is absent, and 50 repeated pandas deprecation warnings from frozen feature code. No focused failures. The extracted ZIP smoke tests passed separately.

## Handoffs

- Person 3 has the [integration guide](person3_stage5d_integration_v1.md) and [intended use](person2_stage5d_intended_use_v1.md). The app must provide authenticated sender bank identity and distinct model/policy response handling. The supplied CSV lacks `merchant_category`. No runnable Person 3 adapter was available to verify. Raw ingestion requires an authoritative category and earlier local history, or the engineered feature interface can be used with qualified input.
- Person 1 has the [research handoff](person1_stage5d_research_handoff_v1.md), separate from the CPU package. This preserves original CKKS and v2 negative findings and uses BFV terminology.

**Recommendation B.** CPU release is valid, but Person 3 needs specific integration work for bank identity, input metadata and model-versus-policy mapping.
