# FedShield Stage 5 Team Handoff (Person 1 -> Person 2 & Person 3)

**Date:** 2026-12-01 (re-verified post-system-audit)  
**Stage:** Stage 5 — Validation-Only Tuning (`Val_May`) & Held-Out Evaluation (`Test_Jun`)  
**Stage 5 Config Winner:** `source_boost8x_fedprox` (`configs/stage5_final_config.json`; unboosted runner-up: `sample_fedprox_mu05`)  
**CKKS Arm Hook Status:** `PENDING_PERSON2_CKKS` (ready for `--ckks-json` ingestion)

---

## 1. Handoff to Person 2 (Federated Learning & Privacy)

```text
Deliverable:   Frozen Stage 5 Config, Multi-Seed Test_Jun Reference Matrices, Adaptation Metrics & CKKS Ingestion Hook
Version:       stage5_final_config (v1.0.0) / emerging_ato_v1 (1.0.0) / MODEL_CONTRACT_v1 (1.0.0)
Location in repository:
  - Frozen Val Config:       configs/stage5_final_config.json
  - Tuning Log (Val_May):    evaluation/results/stage5_tuning_log.json
  - Held-Out Test JSON:      evaluation/results/stage5_test_results.json
  - Ablation & Error JSON:   evaluation/results/stage5_ablations_error_analysis.json
  - Evaluation & Abl. Docs:  docs/stage5_evaluation_report.md, docs/stage5_ablation_error_analysis.md
  - 5 Vector SVG Charts:     docs/plots/stage5_{model_comparison,pr_curves,round_adaptation,per_bank_heatmap,ablation_and_errors}.svg
  - Evaluation Script:       src/fraud_ml/experiments/run_stage5_evaluation.py (supports --ckks-json)

How to run/use it:
  1. Reproduce Person 1 validation-only sweep (Val_May ONLY, include_test=False):
       .\.venv\Scripts\python.exe -m src.fraud_ml.experiments.run_stage5_tuning
  2. Run your Flower + TenSEAL CKKS experiment (`seeds = [42, 43, 44]`) matching the frozen config:
       - Model & Init: FedShieldMLP(33->64->32->1), models_export/handoff_p2/initial_mlp_v1.pt
       - Tuned FL winner (`source_boost8x_fedprox`): source_boost 8.0 on confirmed Axis rounds
         (post-R5 Axis wt=0.6667, static scalar linear weights sum_i w_i * Enc(theta_i)), FedProx mu=0.01,
         lr=0.001, local_epochs=3, max_pos_weight=50.0, weight_decay=1e-4.
       - Also benchmark unboosted alternative `sample_fedprox_mu05` (no confirmation-timing weight exposure)
         or protected scalar weighting per Proposal §05.
       - Thresholding rule: select threshold on Val_May ONLY (max_fpr=0.02) and freeze for Test_Jun!
  3. Inject your validated CKKS Test_Jun outputs (`by_bank` + `pooled_test` + optional `per_seed`) into unified tables & plots:
       .\.venv\Scripts\python.exe -m src.fraud_ml.experiments.run_stage5_evaluation --ckks-json <your_ckks_results.json>

Expected input:
  Person 2 CKKS JSON containing `pooled_test`, `by_bank` (all 5 banks), and optional `per_seed` Test_Jun
  `evaluate_scope_with_patterns` outputs calibrated strictly via Val_May thresholds (`round_manifests_seed_{42,43,44}.json`).

Expected output:
  Updated unified Stage 5 tables & plots combining local-only, FedAvg baseline, source_boost8x_fedprox,
  Centralized Non-Private References, and CKKS Encrypted FedAvg overhead/accuracy side-by-side.

Known limitations:
  - Plaintext `source_boost8x_fedprox` improves recipient ATO recall 8.15x over naive sample FedAvg (`0.1851` vs
    `0.0227`, worst recipient `0.1082`), matching/exceeding `centralized_source_confirmed_ref` (`0.1596`), while
    still trailing full-label `centralized_pooled_ref` (`0.2124`) and drifting slightly on Test_Jun FPR (`2.28%`
    pooled / `2.17%` recipient vs `2.0%` Val_May budget).
  - Post-confirmation source boosting exposes confirmation-timing weight changes (`0.6667` Axis weight post-R5)
    unless protected via secure weighting (Proposal §05).
  - Because `FedShieldMLP` has 4,289 parameters, TenSEAL N=8192 requires 2 chunks / layer-wise packing
    (or N=16384 for single-ciphertext packing).

What I need you to verify:
  1. Confirm Flower + CKKS with `source_boost8x_fedprox` (and unboosted `sample_fedprox_mu05`) matches
     plaintext `Test_Jun` AP (`~0.2887`) and recipient ATO recall (`~0.1851`) within CKKS numeric precision.
  2. Supply genuine TenSEAL encryption latency, ciphertext byte overhead, and CKKS/prototype FL runs via `--ckks-json`.
```

---

## 2. Handoff to Person 3 (Application & Integration)

```text
Deliverable:   Stage 5 Held-Out Threshold Benchmarks, Pattern Sensitivity & Research Lab JSONs/SVGs
Version:       stage5_evaluation_v1 (Val-calibrated 2% FPR operating point; paired with Stage 6 fraud_model_v1/)
Location in repository:
  - Test Results JSON:       evaluation/results/stage5_test_results.json
  - Ablation & Error JSON:   evaluation/results/stage5_ablations_error_analysis.json
  - Evaluation Reports:      docs/stage5_evaluation_report.md, docs/stage5_ablation_error_analysis.md
  - 5 Research Lab SVGs:     docs/plots/stage5_*.svg
  - Production CPU Bundle:   models_export/fraud_model_v1/ (`FedShieldInferenceService`)

How to run/use it:
  1. Populate the Dashboard "Research Lab" screen directly from genuine measured JSONs
     (`stage5_test_results.json`, `stage5_ablations_error_analysis.json`, `stage4_review_timeline_v1.json`)
     and embed/serve `docs/plots/stage5_*.svg` without hardcoded success scores.
  2. Pair the ML model with local behavioural/graph signals in your decision engine especially for
     structural patterns (`fan_in` 100.00% FN, `possible_mule_network` 100.00% FN when scored strictly locally)
     and review triage for unseen-beneficiary hard negatives (`182/394 = 46.19%` of per-bank FPs).

Expected input / output:
  Read-only Research Lab JSON artifacts + serve `models_export/fraud_model_v1/` via `FedShieldInferenceService`.

Known limitations:
  - Frozen `Val_May` `2%` FPR threshold experiences mild longitudinal drift on shifted `Test_Jun` (`2.28%` pooled
    / `2.17%` recipient FPR), motivating periodic validation recalibration in production deployments.

What I need you to verify:
  1. Confirm your Research Lab dashboard renders `stage5_test_results.json` multi-seed tables cleanly.
  2. Confirm your local graph/rule explainer flags multi-hop mule and cross-bank fan-in patterns where single-row
     bank-local tabular recall is zero (`error_analysis.fn_by_pattern`), matching Proposal §02.
```

---

## 3. Stage 5 Completion Gate Checklist

- [x] Final model & FL settings selected strictly on `Val_May` (`run_stage5_tuning.py`, `include_test=False`, `test_split_touched: false`).
- [x] Held-out `Test_Jun` completely isolated from tuning & threshold selection (`Val_May`-frozen `max_fpr <= 0.02` thresholds transferred unchanged to `Test_Jun`).
- [x] Multi-seed (`42, 43, 44`) held-out evaluation executed across LR, RF, XGBoost, Local-Only, Plain FedAvg, Tuned FedAvg (`source_boost8x_fedprox`), and Centralized References (`NON-PRIVATE POOLED REFERENCE`).
- [x] Average Precision, ROC-AUC, Recall@1%/2%/5% FPR, per-bank & per-pattern recall, confusion matrices (`20,117` test rows / `289` fraud conserved), PR curves, adaptation delay, known-pattern retention, worst-bank analysis, and honest drift/privacy findings reported.
- [x] Feature-group ablations (`7` groups + masking cross-check), FP/FN error analysis, and `Kotak` dominance check completed (`stage5_ablation_error_analysis.md`) + `5` valid SVG charts generated (`docs/plots/stage5_*.svg`).
- [x] Automated Stage 5 QA & verification suite passing (`tests/unit/test_stage5_evaluation.py`: `10 passed`).
