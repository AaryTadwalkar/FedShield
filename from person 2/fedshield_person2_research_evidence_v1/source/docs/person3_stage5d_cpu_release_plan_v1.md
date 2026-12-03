# Stage 5D CPU demonstration release plan v1

Status **staged development assets verified**. Stage 5C chose the DEV101 Axis ATO seed-42 canonical 8× FedProx R8 fit at `aca1bea`, before opening EVAL999. The fit reproduces the archived Stage 5A arm, including all per-round scored metrics, optimizer counts and thresholds. The final research trajectories are specific to the EVAL999 learning-procedure campaign and are ineligible for release. No final bundle or application change was made.

| Stage 5C staging artifact | Purpose |
|---|---|
| `data/versions/person2_stage5c_dev_release/model.pt` | Frozen 33→64→32→1, 4,289 float32 CPU parameters with development provenance. Reloaded weights-only and checked exact vector equality. |
| `data/versions/person2_stage5c_dev_release/preprocessor.json` | DEV101 R1 bank-local-statistics common scaler, 20 continuous and 13 untouched binary fields. |
| `data/versions/person2_stage5c_dev_release/bank_thresholds.json` | One R8 threshold per bank from DEV101 May 1–15 at the existing empirical 2% calibration cap. Apply the bound bank threshold with `score >= threshold`. |
| `data/versions/person2_stage5c_dev_release/release_sha256.json` | SHA-256 for all three local staged assets and both v1 contracts, with freeze commit and canonical protocol version. This registry is local integrity evidence, not publisher authentication. |
| `configs/feature_contract_v1.json`, `configs/model_contract_v1.json`, `configs/label_mapping_v1.json` | Serving schema, strict tensor layout and fraud labels. |

Use `FedShieldMLP.save_checkpoint()` and `load_checkpoint()`, the versioned preprocessor loader and `FedShieldInferenceService` as building blocks. The existing inference service uses a single top-level threshold. Stage 5D needs explicit authenticated bank binding with the matching threshold and no silent pooled fallback. Do not invoke `export_stage6_package.py`, whose workflow includes June reproduction. A future packaging-only entry point can assemble immutable metadata and copied assets after verification. Record feature/model contract `1.0.0`, `canonical-rational-f32-v1` as the training arithmetic and `bfv-signed-limb-v1` as the separately verified secure aggregate protocol. Keep computed checksums and externally trusted release provenance together. Never label the development fit as an independently validated fixed model.

Before activation, verify loads on CPU, contract/shape and bitwise R8 weight identity, ordering, causal feature history parity and scaling, raw/precomputed and single/batch score parity, bank decision boundaries, missing or corrupted bundle handling, and staged activation and rollback. Do not run Flower, use BFV secret material or require a GPU on the scoring path. The score is a binary fraud risk flag and provides no subtype classification. Person 3 integration and release remain separately authorized work. The research protocol's in-process trust and metadata limits apply to any aggregation demonstration.
