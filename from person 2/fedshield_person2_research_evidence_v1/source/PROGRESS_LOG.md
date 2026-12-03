# Project Progress Log

## Project
FedShield — Privacy-Preserving Collaborative Fraud Intelligence Framework

## Repository
fraud-intel-framework

## Reference Document
`FedShield_Person1_Implementation_Plan.md` (finalised spec, 10 weeks: 1 Dec 2026 – 8 Feb 2027)

## Current Status
**Stages 1, 2, 3, and 4 COMPLETE** (`dataset_v1`, `dataset_v2`, `MODEL_CONTRACT_v1`, `emerging_ato_v1`). Ready for **Stage 5 (Model Tuning and Evaluation)**.

## Ownership (FedShield roles)
- **Person 1 (GPU — Data Science & Fraud Detection):** Dataset, causal features, splits, baselines, shared PyTorch MLP, emerging-fraud protocol, evaluation, model exports.
- **Person 2 (GPU — Federated Learning & Privacy):** Bank clients, FedAvg, CKKS homomorphic encryption, privacy/transfer benchmarks.
- **Person 3 (CPU — Application & Integration):** FastAPI scoring service, SQLite transaction history, dashboard, scenario replay, integration tests.

## Completed
- [x] Repository initialized & `.venv` configured
- [x] Stage 1 — Synthetic dataset generator (`dataset_v1`, `105,077` rows, 6 patterns, SVG profiling report, P2/P3 handoff)
- [x] Stage 2 — Causal 33-feature pipeline, `CausalPreprocessor`, `dataset_v2`, chronological splits, exposure matrix, leakage validation
- [x] Stage 3 — Classical baselines (LR, RF, XGBoost), shared `FedShieldMLP (33->64->32->1)` (`4,289` params, `0` buffers), `MODEL_CONTRACT_v1.md`, `handoff_p2/`, `provisional_mlp_v1/`
- [x] Stage 4 Phase 4.1 — `docs/emerging_fraud_protocol.md`, `configs/emerging_scenario_v1.json` (`possible_account_takeover`, `Axis` -> `HDFC, ICICI, Kotak, SBI`)
- [x] Stage 4 Phase 4.2–4.3 — `scenarios/{emerging,review_simulator}.py` -> `round_manifests_seed_{42,43,44}.json`, `independence_audit.json`, `stage4_review_timeline_v1.json`, `stage4_replay_p3.{json,csv}`
- [x] Stage 4 Phase 4.4 & Gate — `evaluation/emerging_metrics.py`, `experiments/run_stage4_protocol.py` (`stage4_protocol_val_results.json`), `docs/handoffs/stage4_handoff_p2_p3.md`, `tests/unit/test_stage4_scenarios.py`
- [ ] Stage 5 — Model tuning and evaluation (NOT STARTED)
- [ ] Stage 6 — Model exports and documentation (NOT STARTED)

## Stage 4 Completion Entry — 2026-11-30 (`Val_May` only; `test_split_touched = False`)
- **Independence Audit:** `0` overlapping `campaign_id`, `sender_account_id`, `(sender, receiver)` pairs, and `transaction_id` (`min_euclidean >= 1.0243`).
- **Delayed Review Timeline (`seed=42`, `Axis T1_MarApr` `43` ATO):** `255` flagged, `228` FP rejected, `7` triage (`48h`) + `36` dispute (`168h`), cumulative eligible `R4=0, R5=7, R6=16, R7=31, R8=41`, `pending_post_t1=2`.
- **`Val_May` Protocol Benchmark (`seed=42`, `max_fpr=0.02`):**
  - `source_local_only_after` (`Axis R8`): ATO recall **`0.4231`** (`+0.3077` vs `Axis R4`)
  - `centralized_source_confirmed_ref` (`NON-PRIVATE POOLED REFERENCE`, `R8` rows): recipient mean ATO recall **`0.2928`** (`0.2858 +/- 0.0098` 3-seed)
  - Naive `fedavg_after` (`R8`): recipient mean ATO recall **`0.0192`** (`-0.0035` vs `R4`), demonstrating honest rare-client update dilution (`Axis` weight `9.70%` vs `90.30%` zero-ATO recipients)
- **Test Suite:** `python -m pytest tests/unit/ -v` — **66 passed, 0 failed, 0 skipped**

## Person 2 — Stage 1 Phase 1, 1 December 2026

Upstream 279a65978da233212f22bbafa968fef1c93d6fdc. Both contracts v1.0.0. Research objective and acceptance criteria are in PERSON2_IMPLEMENTATION_PLAN.md. Person 1 historical results above remain unreproduced here.

Request the frozen Dataset V1/V2 and digest registry, five bank triplets, split/exposure manifests, scenario schedules and round membership for 42/43/44, initialization, 32-row parity batch and training configuration, plus original environment versions. Deliver June separately. See validate_handoff.required() for exact development paths. Do not substitute historical mywork data.

PowerShell commands from this checkout:

    python -m venv .venv
    .venv/Scripts/python -m pip install --only-binary=:all: -r requirements-person2-win311.lock
    .venv/Scripts/python -m pip check
    .venv/Scripts/python -m pytest -q tests/unit/test_person2_handoff.py tests/unit/test_stage3_models.py::TestFedShieldMLP
    .venv/Scripts/python validate_handoff.py
    .venv/Scripts/python validate_handoff.py --registry C:/handoff/trusted-sha256.json --parity

Inventory must fail until all inputs are supplied and authenticated. The last command checks development parquet structure, round summary constraints and CPU fixture parity. Independently audit primary/secondary ATO and history against actual transaction membership in Phase 2. Stage 4 reference uses fresh client model and optimizer each round, seed*1000 + one-based round*10 + zero-based bank index, local pos_weight and sample count from the eligible loader, common scaler from R1 only. Do not run the full experiment for parity.

Verified on Windows x64, CPython 3.11.9. Isolated venv: Flower 1.34.0, torch 2.5.1+cpu, TenSEAL 0.3.16; pip check passed, joint imports and synthetic CKKS addition/decryption passed. Locked installed dependencies in requirements-person2-win311.lock. Host RTX 3050 Laptop 6 GB, driver 617.42, driver CUDA capability 13.4, nvcc 11.8; existing host torch 2.5.1+cu121 detects GPU. CPU wheel selected for deterministic parity. Six focused tests passed (three new synthetic/registry tests and three upstream model tests). Inventory found two authenticated contracts and 43 missing development files. Real parity pending.

## Person 2 Stage 1 Phase 2 complete

Reference branch reference/person1-827a261 pins the exact source. The extracted Person 1 tree had no tracked modifications. Imported 43 missing files and verified both contracts plus the review timeline, 46 files total. The ignored digest registry combines publisher manifests supplied in the same archive, with no independent authentication. No June parquet or result file was imported. V1 CSV was copied and hashed as an opaque provenance input.

    .venv/Scripts/python validate_handoff.py --registry data/versions/person2_sha256_827a261.json --parity
    .venv/Scripts/python -m pytest -q tests/unit/test_person2_handoff.py tests/unit/test_stage3_models.py::TestFedShieldMLP

CPU fixture BCE 0.728923917. The 4,289-value round trip, train/May partition alignment, R1 scaling, exact ordered memberships and delayed confirmation gate passed. R4–R8 source counts for seeds 42 and 43 were 0/4/21/34/46 and for 44 were 0/4/21/35/46. No recipient ATO or secondary-only ATO memberships. Seven focused tests passed. Historical features can include earlier unlabeled transactions. No full training or June evaluation by Person 2.

## Person 2 Stage 2

Implemented CPU Flower NumPyClient fit and public FedAvg strategy calls in stage2_flower.py. Explicit equal/source weights use the reference float64 summation order inside a Flower strategy. Fit/proximal optimizer, initialization, R1 scaler and round data reuse Person 1. One-round pilot passed. Across all 8 seed-42 rounds, both Flower arms matched the same-environment Person 1 runner with zero maximum parameter and prediction error. Metric checks use absolute 1e-6 for floating values and exact event counts. The initial preweight-and-reaverage variant diverged at metric precision and was replaced. Stage 1 revalidation and 10 focused tests passed.

    .venv/Scripts/python stage2_flower.py --pilot --output data/versions/person2_stage2/pilot42.json
    .venv/Scripts/python stage2_flower.py --seed 42 --output data/versions/person2_stage2/seed42.json
    .venv/Scripts/python stage2_flower.py --seed 43 --output data/versions/person2_stage2/seed43.json
    .venv/Scripts/python stage2_flower.py --seed 44 --output data/versions/person2_stage2/seed44.json

JSON contains per-round and per-bank metrics, event counts, class weights, sample counts, optimizer steps, timing and raw parameter bytes. R8 late-May recall for 42/43/44 was 0/0/0 for FedAvg, .515179/.483929/.515179 exposed, and .125/0/0 withheld. Mean paired gain was .463095. Exposed versus withheld mean AP .37466/.34446, actual FPR .01277/.00844, known recall .30276/.29112, mean worst-recipient recall .27381/0. Axis steps 375/372 for each matched pair. Axis had 46 fewer R8 examples in each withheld run. Source exposure leaves causal history unchanged.

Archived full-May seed-42 metrics differ from the current CPU reproduction. Baseline AP .389891 vs archived .382928, with matching recall .013158. Tuned recall .405341 vs .436591, AP .434614 vs .431633. Two CPU threads did not change these outputs. Person 1 documented PyTorch 2.15.0+cpu and scikit-learn 1.9.1 versus local 2.5.1+cpu and 1.9.0. The archive venv points to its author's missing Python executable. Package effects were not isolated. Current three-seed results are valid for the pinned Person 2 environment. Running the archived package stack remains a separate reproduction check.

## Stage 3 Phase 1

    .venv/Scripts/python stage3_phase1.py --seed 42 --output data/versions/person2_stage3/seed42.json
    .venv/Scripts/python -m pytest -q tests/unit/test_person2_stage3.py tests/unit/test_person2_flower.py tests/unit/test_person2_handoff.py tests/unit/test_stage3_models.py::TestFedShieldMLP

Six seed-42 arms completed in 37.20 seconds CPU wall time. See the ignored JSON for per-round per-bank FPR, event counts, weights, timings and update budgets. FedAvg, source boost, step-matched exposed, step-matched withheld, adaptive and adaptive focal recipient ATO recall: 0/.515179/.515179/.125/0/0 respectively. Matched gain .390179 with 372 Axis steps in both arms. Processed 93,717 versus 93,435 Axis examples including epoch repeats. Adaptive and focal late-May recipient AP .34546/.35186 and known recall .28591/.28591. Both had zero recipient ATO detections at the calibrated thresholds and were stopped after seed 42. The Stage 2 three-seed comparison stays the existing comparator evidence. Thirteen focused tests passed. No June inputs were opened.

## Stage 3 Phase 2 completion

    .venv/Scripts/python stage3_phase2.py --output data/versions/person2_stage3_phase2/seed42.json

Five new configurations and the repeated 8x comparator completed in 37.84 seconds on one CPU thread. Calibrated recipient macro recall was .51518 for 8x FedProx, .125 for each 4x arm, .43393 for 8x without proximal loss, 0 for difficulty weighting, and .51518 for replay. Under common thresholds the values were .51518/0/0/.39821/0/.51518 respectively. Full per-bank and round outputs, including pooled metrics derivable from counts, are in the run JSON. The 8x replay matched the baseline's optimizer steps, positive weights, aggregation weights and example presentations. It replaced 1,071 presentations and improved Axis recall from 1/10 to 2/10. Recipient AP fell .00159, known recall rose .00368, and pooled FPR fell from .01538 to .01264 under per-arm calibration. FPR fell to .01506 under the common policy. Neither candidate passed the advancement gate. No new runs on seeds 43 or 44.

R8 prevalence excess was 9.94 for Axis and 8.82 for HDFC, mapping to raw weights 2.86 and 2.65. The previous cap was not active for either. Difficulty weighting moved Axis to .429 at R6 but to .254 at R8, below SBI .273. The 4x oracle cap analogue gives Axis .50 and the 8x comparator gives .667 after confirmation. Weight magnitude explains more of the seed-42 recall difference than the proximal penalty in this matched grid.

Sixteen focused tests and the Stage 2 seed-42 parity regression passed. No final holdout or June inputs were read.

## Stage 4 Phase 1 complete

Windows CPU, one PyTorch thread, TenSEAL 0.3.16. Synthetic bench compared N=8192 and N=16384 with the same addition-only 60/40/60-bit chain and 2^40 scale. Mean client ciphertext bytes 470,695 versus 459,897. Public context 366,450 versus 722,637 bytes. Five-client encrypt/serialize 35.2 versus 46.1 ms. Worst synthetic absolute error 2.08e-12 versus 3.85e-12. Selected 8192 for lower setup/context and encryption costs.

    .venv/Scripts/python -c "import json; from ckks_aggregation import benchmark; print(json.dumps([benchmark(n) for n in (8192,16384)], indent=2))"
    .venv/Scripts/python stage4_ckks.py --pilot --output data/versions/person2_stage4/pilot42.json
    .venv/Scripts/python stage4_ckks.py --output data/versions/person2_stage4/seed42_boost8.json
    .venv/Scripts/python stage2_flower.py --pilot --output data/versions/person2_stage4/plaintext_regression.json

One-round sample and boosted pilots passed. All eight boosted rounds passed. Maximum parameter absolute error 3.8893e-6, parameter relative L2 2.8213e-6, probability error 4.4704e-6. Zero late-May decision disagreements across rounds. R8 macro recipient AP .370642, emerging recall .515179, known recall .301535, FPR .013448 for both arms under plaintext early-May thresholds. No recalibration.

Eight-round measured fit duration 5.23 s plaintext and 5.33 s encrypted, plus .51 s separate setup. Per round mean 0.649 s plaintext and .492 s encrypted for fit and aggregation, excluding evaluation and trace writes. Fixed run order and one timing run do not establish a speed benefit. Measured average encrypt/serialize 7.06 ms per client, aggregation 5.12 ms per round, decryption 2.14 ms per round. Flower NumPy tensor bytes per round: 86,420 equivalent plaintext upload/downlink and 2,354,896 encrypted uplink. Aggregate authority transfer 470,735 ciphertext bytes. Public context distribution 2,198,694 bytes for five clients and coordinator. No actual network or peak memory measurement. Twenty-two focused tests and the plaintext regression passed. No June or final holdout opened.

## Stage 4 extended verification checkpoint

Added seed and arm selection, CPU timing, late-May threshold margins, and a matched-input diagnostic. Seed 42 sample FedAvg passed all eight rounds on a fresh key. Closed-loop boosted parity failed at R2 with default encoding (5.4844e-5 parameter max error). Common encoding gains 2^16 and 2^24 preserved the objective but failed the 1e-5 parameter gate at R8 (1.03032e-5 and 1.03023e-5). Zero late-May decisions changed in every attempted round. R8 boosted recipient AP .370642, ATO recall .515179, known recall .301535, and FPR .013448 agreed to reported precision for both gain trials.

    .venv/Scripts/python stage4_ckks.py --seed 42 --arm boosted --matched-input --output data/versions/person2_stage4/phase2_matched_input42.json

The eight-round matched-input diagnostic passed with max parameter error 2.98e-8 and max probability error 2.38e-7. It feeds the plaintext round model to both paths and therefore isolates one-step update agreement from propagation through later local training. Original encoding remains default. Preserve phase2_seed42.json, phase2_scaled_seed42.json and phase2_gain24_seed42.json as failed closed-loop traces. The additional seeds were not launched after the seed-42 gate failures. Twenty-six focused tests passed. The plaintext regression pilot passed. June and final holdout were unopened.

## Stage 4 Phase 2 diagnostic checkpoint

Decision B. The first reproduced large divergence has a causal explanation. Closed-loop parity remains unresolved. No production numerical correction or threshold change was adopted.

    .venv/Scripts/python diagnose_ckks_feedback.py --output data/versions/person2_stage4/feedback_diagnosis.json
    .venv/Scripts/python stage2_flower.py --pilot --output data/versions/person2_stage4/feedback_plaintext_regression.json

Four fresh-key seed-42 closed-loop training traces took 30.61 seconds including replays, with one CPU thread and deterministic PyTorch algorithms. The earliest gate failure was R2 in trial 4. Three trials exceeded the 1e-5 gate, in R8, R8 and R2. One trial stayed below it through R8. Max R8 errors by trial were 1.44504e-5, 1.03069e-5, 1.043e-7 and .00408665. Randomized CKKS encryption remains active. Keys and individual client updates are not written to files. The ignored NPZ contains the two global round inputs only. JSON records aggregate errors, per-client and per-tensor statistics, per-step gradients, AdamW moments, loss, proximal differences, gate changes and hashed batch ordering. The untouched prior traces remain in the same ignored results directory.

At R2, input max error was 1.49e-8. The four other clients ended within 4.47e-8. SBI step 4 was the first jump, in net.3.weight[20,40]. net.4 preactivation for batch row 150, unit 20 changed from +1.81608e-8 to -9.08040e-9. The backward gate change created a 2.33962e-4 max gradient difference and a 2.33962e-5 AdamW first-moment difference. Proximal scalar difference was zero at that step. Parameter max error increased from 2.98e-8 at step 3 to 6.93034e-5 at step 4, then 2.74181e-4 by the local end. SBI local L2 amplification was 2691.7x. The equal-weight plaintext average of the divergent local outputs already differed from the plaintext reference by 5.48363e-5. Encrypting and decrypting that aggregate added only 1.49e-8 max discrepancy.

Repeated plaintext training was exact. Nominal random and observed-direction perturbations were normalized to unit max absolute value, added in float64, then cast to the frozen float32 model. At 1e-12 both vanished in this fixture. Random 1e-8 and 1e-7 reproduced the same ReLU crossing and local error near 2.74e-4. The observed direction needed 1e-7 to reproduce the crossing in the nominal sweep. The actual captured decrypted vector was replayed separately. The ignored feedback_single_gate42.json records the one-gate backward intervention. It changed just that derivative to the plaintext branch and reduced the final local max error to 2.98e-8. This intervention needs a counterfactual mask and is diagnostic only. It does not cover every later gate flip or supply a deployable fix. Changing model precision, ReLU semantics or optimizer would need separate evidence and reference approval.

Twenty-seven focused tests and the plaintext parity pilot passed. The observer-preservation test passed again after adding the single-gate diagnostic. No June, other seeds, or application integration.

## Stage 4 Phase 3 diagnostic checkpoint

Decision C. Seed-42 matched-input ULP audit, archived worst-draw replay and exact rational shadow trajectory completed. With gain 2^24 all remaining differences were one ULP and near rounding boundaries. The exact rational shadow missed the unchanged global R8 gate at 1.02976e-5. Worst archived draw 4 reproduced the .00408665 R8 max error with plaintext aggregation after its saved R2 input. No production correction qualified and the eight-key verification batch was not opened. See docs/person2_ckks_reconstruction.md for measured timings, alternative protocol ordering and reproduction commands. The plaintext pilot was exact for sample and boosted arms. No June or other seeds were opened.
Thirty-one focused tests passed, including exact midpoint, binary64 versus rational rounding, ULP and signed-zero fixtures.

## Stage 4B exact aggregation feasibility checkpoint

Recommendation A, subject to approval of the revised baseline and secure gate. Preserve the production legacy float64 and CKKS paths. Canonical rational float32 v1 is a separate oracle. The isolated BFV signed-limb and CRT prototypes recovered 4,290 exact integers and 4,289 bitwise model words in both synthetic fixtures with full five-bank participation and no security level reduction. Benchmark 4.33 s, mean source-boost fixture uploads 19.46 MB (limbs) and 15.14 MB (CRT). BFV is exposed in the pinned TenSEAL version and BGV was assessed from upstream SEAL documentation, not measured locally.

Seed-42 development evaluation completed in 22.89 s. Sample FedAvg was bitwise identical. Canonical boosted FedProx reproduced all 274 historical matched midpoint discrepancies. It reached 1.0297633707523346e-5 maximum R8 parameter difference and 1.233816146850586e-5 maximum probability difference across rounds. Zero late-May decision differences with recalibrated and frozen thresholds. This does not close the legacy CKKS gate. Forty-five focused tests passed and both legacy plaintext pilot checks had zero parameter and prediction difference. See docs/person2_canonical_aggregation_v1.md. Original traces are retained and Stage 4B artifacts are in data/versions/person2_stage4b. No seeds 43/44, June data, final holdout, or production integration.

## Stage 4C signed-limb BFV verification

Recommendation A for the research protocol. The frozen specification is docs/person2_bfv_signed_limb_v1.md. The recipient-authenticated final batch passed eight independent keys per arm and all 128 rounds on seed 42. Each round matched the canonical numerator digest, denominator, all 4,289 float32 words and May probabilities and decisions exactly. Minimum accepted aggregate noise budget was 140 bits. Final verification wall time 142.84 s, process peak working set 923.8 MB. Mean per-round bank ciphertext upload 19.461 MB, with 46.79 MB estimated for the full independent-verifier routing. All 57 focused tests passed and both legacy plaintext pilot arms remained exact. Pilot, earlier trusted-routing traces, final authenticated traces and setup breakdown are under data/versions/person2_stage4c. Legacy CKKS is unchanged and its historical gate remains unresolved. Independent evaluation and production integration remain subject to approval.

## Stage 4D pre-execution checkpoint

Committed the versioned verification plan with artifact pins and recovered Stage 5 strict comparator guardrails. Execution awaits explicit project-owner approval of the five new arithmetic-baseline margins and confirmation of the proposed directional recall rule, which carries forward the plan's general improvement criterion without imposing an aspirational minimum. No seed-43 or seed-44 Stage 4D training or encrypted trial was run. The pinned binary, architecture, source boost and historical CKKS outcome remain as recorded.
Pre-approval checks: all 46 development artifact digests verified, 57 focused tests passed, and the seed-42 legacy plaintext regression pilot passed both arms with zero parameter and score error. Pilot artifact: data/versions/person2_stage4d/preapproval_legacy_plaintext_regression.json.

## Stage 4D owner approval

The project owner explicitly approved all five R8 canonical-minus-legacy margins, unchanged and applied per seed and arm using unrounded values. The owner also approved strictly greater canonical boosted emerging recall over canonical sample on each seed, together with both recovered historical comparator guardrails. The signed-limb verification remains 4 fresh keys per arm and seed, 8 rounds per trial. Approval is recorded before either seed-43 or seed-44 Stage 4D experiment.

## Stage 4D complete

Approval b55e9cc. All 20 arithmetic-revision checks and both seeds' comparator gates passed. Seed-43/44 boosted macro ATO gains were .4839285714/.5151785714. Negative transfer includes seed-43 Kotak known recall -.08 relative to sample and seed-44 SBI AP loss. Both seeds used the same May evaluation population. Full results and gates are in docs/person2_stage4d_results.md and data/versions/person2_stage4d.

Signed-limb BFV passed 16 fresh-key trials and 128 exact rounds. Every release matched integer digests, denominator, all 4,289 words, May scores and decisions. Every replayed release was rejected. Minimum noise 140 bits. Plaintext runs 75.42 s, secure runs 179.06 s, mean full round .9515 s, fresh setup 1.679 s. Bank ciphertexts averaged 19.461 MB/round, modeled routing 46.793 MB before framing. Fifty-seven focused tests and both legacy plaintext pilot arms passed. Legacy CKKS remains unresolved. Stage 4D recommendation A. No Stage 4E or final evaluation started.

## Stage 4E closeout

Started from clean f82f0e6 and rechecked all 12 published Stage 4D pins against their pinned values. Consolidated stored Stage 2–4 results. The 32 accepted BFV trials and 256 rounds retain exact canonical parity. The historical CKKS gate failure remains in the record. The checked Person 1 archive is clean at 827a261. Its Axis-specific confirmation simulation and V2 campaign metadata are available. New independent development and sealed final manifests, configurable scenario exports and independently authenticated hashes were not identified. The Person 3 CPU contract draft records the existing single-threshold service gap and the exporter's June dependency.

Ran 18 focused tests across canonical arithmetic, synthetic package CPU inference with validation/error guards, checkpoint CPU round-trip and parameter round-trip/FedAvg. All passed with seven dependency deprecation warnings. Checked all 256 archived exact rounds, including 128 explicit Stage 4D authorization/replay records, and both archived R1 legacy plaintext pilot arms. No new model training, encryption trials, export, application changes or June/final holdout access. Recommendation B.

## Stage 5A independent development

Verified 295 indexed inputs, exact train/May causal reconstruction and 720 bank-round memberships. DEV101/102 and legacy seed42 had zero identity or normalized exact-transaction-signature overlaps. Archive integrity has no independently authenticated reference. Freeze `461f6bb` preceded all training. Three-arm pilot took 27.74 s. Completed 42/54 plaintext runs in 320.49 summed group seconds, with 12 multi-source boost/control entries blocked by policy. One R8 pilot BFV aggregate passed exact integer, model and score reconstruction, recipient authorization and replay rejection. Structured traces are in `data/versions/person2_stage5a`, with audit in `data/versions/stage5a_handoff.json`. 27 focused tests passed. The legacy Stage 4 scenario module was blocked by missing `jsonschema`; membership replay and other focused gates passed. No final data were opened. [Stage 5A report](docs/person2_stage5a_results.md)

## Stage 5B

Freeze `0dcd7cf` preceded the 12 authorized v1 multi-source arm runs. Full v1 matrix consolidated in `data/versions/stage5b_v1_consolidated.json`; new traces in `data/versions/person2_stage5b_v1`. Denominator-19 BFV matched 4,289 words and May scores with authenticated one-time release. Total new runtime 130.42 s. In `deliverables2.zip`, verified 247 candidate entries and 243 matching v1 entries, excluding June payloads. V2 matched 337,571 development rows and CPU/scaler fixtures. Two settlement/ordering counterexamples triggered the predeclared v2 stop. No predictive v2 run or v2 BFV performed. The test-only jsonschema sidecar and verified historical fixture bindings yielded 43 passes, two June-reading tests deselected, two dependency warnings. [Stage 5B report](docs/person2_stage5b_results.md)

## Stage 5B.2 corrected candidate

Freeze `c184106`. Verified 247 rev2 payloads and 18 frozen v1 entries from `deliverables_v2.zip`. Reconstructed all 337,571 candidate development rows and both R1 scalers. Original pending-credit and subsecond cases pass. The later-reversal case and dynamically enabling fallback block the supplied serving interface. The pinned CPU fixture matched both initial losses and the 5,185-word round-trip but produced an absolute one-step error of `8.64267e-5`. The archive Torch 2.15.0+cpu environment reproduced the supplied one-step loss in a read-only diagnostic subprocess. Focused suite 25 passed, two warnings. No new predictive or BFV runs; v1 54/54 preserved. Read [results](docs/person2_stage5b2_results.md) and structured `data/versions/stage5b2_*` records. No 999 or June parquet access.

## Stage 5C final campaign

Freeze `aca1bea`, verified all 151 sealed digests, then opened EVAL999 once with the recorded authorization. All 360 bank-round inputs checked. No June evaluation. Completed 27 plaintext runs and 24/24 exact BFV rounds with 102,936 bitwise comparisons and zero score or decision differences. Boosted recipient macro recall was 6.46%, 29.10% and 58.58% by scenario. All macro FPR and known-retention checks passed, and Axis seed 42 tied both controls at zero. Total group runtime 274.11 s. 44 tests passed, five warnings. DEV101 seed-42 Axis boosted R8 staging reproduced all original metrics and thresholds, passed local hashes and CPU smoke scoring. EVAL999 is now opened. [Final results](docs/person2_stage5c_final_results.md)

## Stage 5D CPU release

Packaged and verified the frozen DEV101 release (18 files, 51,694-byte ZIP). Verified all 4,289 binary32 parameter words, exact preprocessing and bank thresholds, and 41,602 exact DEV101 May score and decision comparisons. Separate isolated ZIP smoke passed 20 batch, 20 online and 15 boundary comparisons. Focused suite 30 passed, one legacy provisional artifact test skipped, 50 pandas warnings. Person 3 source was unavailable; the provided CSV lacks `merchant_category`. Prepared separately scoped Person 1 BFV evidence without invoking the June CLI. No training, further encryption, EVAL999 scoring or Person 1/3 changes. [Release record](docs/person2_stage5d_release_record_v1.md)
