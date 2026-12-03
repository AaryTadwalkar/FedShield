# FedShield Stage 4 Team Handoff (Person 1 -> Person 2 & Person 3)

**Date:** 2026-11-30  
**Stage:** Stage 4 — Emerging Fraud Scenarios (`emerging_ato_v1`)  
**Emerging Target:** `possible_account_takeover` | **Source Bank:** `Axis` | **Zero-Exposure Recipients:** `HDFC`, `ICICI`, `Kotak`, `SBI`  
**Test Set Status:** `test_split_touched = false` (`Test_Jun` quarantined behind `include_test=False` until Stage 5)

---

## 1. Handoff to Person 2 (Federated Learning & Privacy)

```text
Deliverable:   Stage 4 Emerging-Fraud Experiment Protocol, 8-Round Manifests, Causal Delay Timeline & Metrics Engine
Version:       emerging_ato_v1 (v1.0.0) / bank_exposure_matrix_v1 (1.0.0) / MODEL_CONTRACT_v1 (1.0.0)
Location in repository:
  - Protocol specification:  docs/emerging_fraud_protocol.md
  - Scenario config:         configs/emerging_scenario_v1.json
  - Bank exposure matrix:    configs/bank_exposure_matrix_v1.json
  - Round manifests (seeds): data/versions/dataset_v2/scenarios/emerging_ato_v1/
      * scenario_config.json
      * round_schedule.json
      * round_manifests.json (canonical seed=42)
      * round_manifests_seed_{42,43,44}.json
      * independence_audit.json
  - Review timeline (3-seed): evaluation/results/stage4_review_timeline_v1.json
  - Protocol Val benchmarks:  evaluation/results/stage4_protocol_val_results.json
  - Scenario & loader code:   src/fraud_ml/scenarios/emerging.py (load_round_bank_split, load_round_bank_dataloader)
                              src/fraud_ml/scenarios/review_simulator.py (DelayedReviewSimulator, CausalPreEmergenceScorer)
  - Emerging metrics module:  src/fraud_ml/evaluation/emerging_metrics.py (evaluate_scope_with_patterns,
                              compute_cross_bank_transfer_summary, compute_adaptation_delay,
                              build_stage4_comparison_table)
  - Protocol runner:          src/fraud_ml/experiments/run_stage4_protocol.py

How to run/use it:
  1. Rebuild/verify Stage 4 scenario manifests & timeline deterministically:
       python -m src.fraud_ml.scenarios.emerging
  2. Fit federated scaling strictly on R1 (T0_JanFeb known patterns, zero raw pooling):
       stats = [CausalPreprocessor.compute_local_stats(load_round_bank_split(manifest_dir, v2_dir, b, "R1")[0]) for b in ALL_BANKS]
       prep = CausalPreprocessor.from_federated_stats(stats)
  3. Across rounds r in ["R1".."R8"], train each bank client strictly on its manifest slice:
       loader = load_round_bank_dataloader(manifest_dir, v2_dir, bank_id, r, prep, batch_size=256, shuffle=True, seed=seed)
       # R1..R3: T0_JanFeb known patterns only (0 ATO everywhere)
       # R4: 0 ATO at Axis (2026-03-04 11:09:14 cutoff inside 48h triage lag) & 0 ATO at recipients
       # R5..R8: incremental Axis confirmed ATO only (4 -> 21 -> 34 -> 46 in seed 42; 0 ATO at recipients)
  4. Evaluate every round on Val_May ONLY (include_test=False) and plug ckks_fedavg_after into the
     comparison hook inside evaluation/results/stage4_protocol_val_results.json ("ckks_fedavg_after_hook").

Expected input:
  Initial weights models_export/handoff_p2/initial_mlp_v1.pt (4,289 params, 0 buffers),
  dataset_v2 bank parquet splits (train/val with include_test=False), and round_manifests_seed_{42,43,44}.json.

Expected output:
  Per-bank Val_May evaluations (`evaluate_scope_with_patterns`), cross-bank transfer summary
  (`compute_cross_bank_transfer_summary`), adaptation delay trace (`compute_adaptation_delay`),
  and unified comparison table rows including `ckks_fedavg_after` (`build_stage4_comparison_table`).

Known limitations:
  - Honest empirical baseline finding on Val_May (`seed=42` & 3-seed): while centralized_source_confirmed_ref
    achieves 0.3018 mean recipient emerging recall (0.3264 +/- 0.0251 3-seed) and Axis local R8 reaches 0.2381,
    standard sample-weighted FedAvg (`n_i / total_n`) gives Axis only ~9.6% weight against ~90.4% from four
    zero-ATO recipient clients, diluting naive fedavg_after to 0.0132 (0.0044 +/- 0.0062 3-seed). Stage 5 must evaluate
    pattern-/source-aware aggregation or FedProx tuning strictly on Val_May without touching Test_Jun.
  - At 4,289 params, TenSEAL CKKS requires either 2 chunks / layer-wise packing at N=8192 or single ciphertext at N=16384.
  - Pending post-April confirmations (1 row across seeds 42, 43, 44) stay excluded from R8 to prevent May leakage.

What I need you to verify:
  1. Run 5-client Flower FedAvg + TenSEAL CKKS across R1..R8 using round_manifests_seed_{42,43,44}.json and
     load_round_bank_dataloader(...) with identical optimizer/loss settings.
  2. Confirm Val_May plaintext FedAvg reproduces Stage 4 reference trace (0.0132 / rare-client dilution) and measure
     whether CKKS matches plaintext within numerical precision plus encryption runtime/communication overhead.
  3. Populate `ckks_fedavg_after` via ckks_fedavg_after_hook for Stage 5 joint comparison before unlocking Test_Jun.
```

---

## 2. Handoff to Person 3 (Application & Integration)

```text
Deliverable:   Chronological Emerging-Fraud Scenario Replay Stream & Reviewer Workflow Fixtures
Version:       stage4_replay_p3 (v1.0.0) / emerging_ato_v1
Location in repository:
  - Replay JSON (41 events): data/versions/dataset_v2/handoffs/stage4_replay_p3.json
  - Replay CSV summary:      data/versions/dataset_v2/handoffs/stage4_replay_p3.csv
  - Protocol narrative:      docs/emerging_fraud_protocol.md
  - Timeline aggregate JSON: evaluation/results/stage4_review_timeline_v1.json
  - Provisional CPU model:   models_export/provisional_mlp_v1/ (via FedShieldInferenceService)

How to run/use it:
  1. Load stage4_replay_p3.json chronologically by replay_index (1..41):
       - Send ONLY event["transaction"] (9 ScoringTimeTransaction fields) OR event["bank_local_features_ordered"]
         (33 floats) to FastAPI + FedShieldInferenceService.
       - NEVER send event["demo_metadata"] to inference endpoints (demo_metadata holds offline audit/timeline fields).
  2. Drive the Investigation & Reviewer Demo UI sequence from event["demo_metadata"]["expected_workflow_step"]:
       (1) 1_score_normal_approve -> genuine baseline traffic
       (2) 2_human_review_reject_false_positive & 2_confirm_known_fraud -> analyst FP rejection / known triage
       (3) 3_flag_and_confirm_emerging_ato_triage (48h SLA) & 3_customer_dispute_confirm_emerging_ato (168h SLA)
           -> emerging ATO detection, delayed confirmation timestamp (`confirmed_at > occurred_at`), and FL release round
       (4) 4_pending_post_t1_excluded_from_train -> demonstrates cutoff quarantine (`PENDING_POST_T1`)
       (5) 5_recipient_val_* -> demonstrates zero-exposure recipient bank Val_May transfer evaluation.

Expected input:
  For scoring API: `event["transaction"]` matching `transaction_schema_v1.json` (`#/$defs/ScoringTimeTransaction`)
  or precomputed 33-float `event["bank_local_features_ordered"]`.

Expected output:
  Per-event inference output (`fraud_probability`, `decision`, `threshold`) plus SQLite review state transitions
  (`occurred_at -> flagged_at -> confirmed_at -> eligible_from_round`).

Known limitations:
  - Uses Axis T1_MarApr (25 events) + recipient Val_May (16 events) ONLY — zero Test_Jun records included.
  - Pair with Stage 3 provisional_mlp_v1/ or Stage 6 validated fraud_model_v1/ for live UI scoring; do NOT invent
    new thresholds or feature computations in the frontend/API.

What I need you to verify:
  1. Confirm all 41 `event["transaction"]` payloads pass FastAPI Pydantic schema validation cleanly.
  2. Confirm your Investigation screen handles delayed `flagged_at` / `confirmed_at` / `review_outcome` transitions,
     including FALSE_POSITIVE_REJECTED (180 Axis T1 hard-negative triage rejections) and PENDING_POST_T1 rows.
  3. Confirm Research Lab panel cleanly consumes `evaluation/results/stage4_protocol_val_results.json` and
     `stage4_review_timeline_v1.json` without hardcoded scores.
```

---

## 3. Stage 4 Completion Gate Checklist

- [x] Target pattern (`possible_account_takeover`) is absent from all 5 banks in `T0_JanFeb` (`R1..R3`) and from all 4 recipient banks (`HDFC`, `ICICI`, `Kotak`, `SBI`) across `R1..R8`.
- [x] Source (`Axis T1_MarApr`) and recipient (`Val_May`, `Test_Jun`) emerging examples are strictly independent (`0` overlapping `campaign_id`, `sender_account_id`, `(sender, receiver)` pairs, `transaction_id`; `min_euclidean >= 0.9893`).
- [x] Delayed labels release strictly after simulated review confirmation (`confirmed_at <= round_cutoff`, `R4 == 0`, `PENDING_POST_T1` held out past `2026-04-30`).
- [x] Campaign IDs, labels, review outcomes, and `Test_Jun` remain excluded from model features and Stage 4 experiments (`include_test=False` everywhere, `test_split_touched: false`).
- [x] Person 2 executable protocol (`round_manifests_seed_{42,43,44}.json`, `load_round_bank_dataloader`, `emerging_metrics.py`, `run_stage4_protocol.py`, `docs/emerging_fraud_protocol.md`) and Person 3 replay stream (`stage4_replay_p3.json` & `.csv`) delivered and verified (`82 passed` unit/integration tests across Stages 1–4).
