# Person 1 final research handoff

Frozen model contract v1.0.0 uses 33 ordered features and a 33→64→32→1 MLP with 4,289 trainable float32 parameters. The academic release is the predetermined DEV101 Axis ATO seed-42, 8× boosted FedProx R8 fit at `aca1bea`. It is not independently evaluated as a fixed checkpoint. EVAL999 fitted the frozen learning procedure on January–April, calibrated on May 1–15, and scored May 16–31. June was not parsed or scored. All 27 final and 54 development plaintext arms are summarized in the separate machine-readable handoff.

| EVAL999 scope | Recipient macro emerging recall seed 42 / 43 / 44, boosted | Mean boost minus FedAvg / withheld | Mean boosted AP / FPR |
|---|---|---|---|
| Axis ATO | 0.00% / 12.04% / 7.34% | +5.82 / +6.04 pp | .3133 / 1.50% |
| SBI/HDFC ATO | 27.79% / 29.75% / 29.75% | +13.98 / +28.54 pp | .4285 / 1.48% |
| HDFC rapid burst | 68.42% / 55.69% / 51.65% | +23.01 / +38.88 pp | .2750 / 1.45% |

Axis ATO achieved weak absolute detection. All nine boosted macro FPR guards passed, with individual bank excursions above 2%. Recipient mule-network detections were zero. Campaign uncertainty and negative transfer are disaggregated in the [final report](person2_stage5c_final_results.md). Repeated training seeds and fresh BFV keys do not constitute independent populations. EVAL999 is one synthetic population generated separately from DEV101/102.

Formal BFV verification in Stages 4C, 4D and 5C covers **35 fresh-key trajectories, 280 rounds and 1,200,920 bitwise word comparisons** across the formal campaigns. The final 24 rounds passed exact signed-limb integers, model and prediction words, zero decisions differences, signed recipient authorization and replay rejection. Denominator 19 passed with both sources active. Mean final bank uploads 19.461 MB, modeled routing 46.792 MB per round, mean local secure round 1.377 s including independent client training and scoring. No network timing was measured. These results do not extend beyond the in-process noncolluding trust model. The original CKKS boosted closed-loop parameter gate failure remains preserved. The rejected original `v2_47` exposed settlement and timestamp-order lookahead. Rev2 passed the original probes but still allowed retrospective status changes and dynamic activation in the supplied optional ledger path. Neither v2 candidate has a valid Person 2 predictive comparison.

## Data files and reporting compatibility

- `data/versions/person2_stage5d_research/development_and_eval999_summary_v1.json` carries DEV101/102 and EVAL999 results by scenario/seed/arm, paired effects, campaign intervals, guards and release artifact hashes. For full bank/round denominators use the frozen Stage 5A, 5B and 5C traces.
- `data/versions/person2_stage5d_research/bfv_exact_evidence_v1.json` carries `he_scheme`, arm/privacy identifiers, scope, per-seed trajectories, explicit BFV numerics, timing and traffic. `handoff_sha256.json` holds both payload digests.
- The latest publisher `run_stage5_evaluation.py` inside `deliverables_v2.zip` exposes `--bfv-json` via `_build_he_hook`. Its shared evaluation validator and aggregator expect `pooled_test`/`by_bank` in the June-oriented reporting pipeline. EVAL999 late-May experiment scope and the three one-seed scenario/arm parity trajectories do not satisfy that semantics. Consume the separate metadata and summaries without invoking the June CLI or labeling them `pooled_test`. Do not fill nonexistent June metrics or overwrite CKKS output fields.
- Exact model, scaler, threshold/index and ZIP provenance is in the [release record](person2_stage5d_release_record_v1.md). No EVAL999 model is part of the CPU release.
