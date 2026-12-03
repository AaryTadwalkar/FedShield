# Person 2 research freeze and results v1

Stage 4D acceptance is recorded at `b55e9cc` and verified at `f82f0e6`. Stage 4E closes encryption research at those settings. Keep `legacy-f64-v0`, the original CKKS implementation and its failed numerical gate, `canonical-rational-f32-v1`, and `bfv-signed-limb-v1` reproducible. `canonical_aggregation_v1.py`, `secure_bfv_v1.py`, `evaluate_canonical_v1.py`, and `verify_secure_bfv_v1.py` define the reference and the verification path. All 12 [Stage 4D pins](person2_stage4d_verification_v1.md) were rechecked at closeout. The pins cover source, lockfile, contracts, configuration, initialization, two scenario manifests, registry and accepted seed-42 trace summaries. Text pins allow the existing CRLF normalization. Other artifact references, including seed 42 and the parity fixture, are in `data/versions/person2_sha256_827a261.json`. Its expectations came with the Person 1 archive and lack independent authentication. Upstream `827a261898cec38a339cc0e5c8d8bea8a9dc96e3`, Dataset V2, `emerging_ato_v1`, and feature/model contracts `1.0.0` govern these results. The Windows Python 3.11 runtime is pinned by `requirements-person2-win311.lock` including PyTorch 2.5.1, TenSEAL 0.3.16 and Flower 1.34.0.

## Learning and evaluation settings

Five banks and eight rounds, deterministic single-thread CPU, frozen common R1 scaler, per-round optimizer reset, AdamW at LR .001 and weight decay .0001, batch 256, local positive-weight cap 50. Sample FedAvg weights by eligible rows with two epochs and μ=0. Existing `source_boost8x_fedprox` uses three epochs and μ=.01. Its raw weights are all 1 until Axis has a confirmed source example, after which Axis has weight 8 and the other banks 1, giving Axis 8/12 of the aggregate. This is oracle source assignment with a confirmation trigger. The direct arms also differ in local training and weighting, so their contrast estimates a bundled effect. The exposure controls isolate a narrower contrast. May 1–15 per-bank calibration uses the existing 2% cap and May 16–31 is scored with frozen thresholds. Stage 4D also evaluated common legacy thresholds as a sensitivity. June and the separate final evaluation were outside Person 2's workflow.

## Stages 2 and 3

Readouts use the same late-May recipients. Across seeds 42/43/44, the exposed comparator produced macro emerging recall .515179/.483929/.515179 versus .125/0/0 with source target labels withheld and 0/0/0 for sample FedAvg. Mean exposed versus withheld recall was .504762 versus .041667, a +.463095 paired difference. Pooled target detections were 9/22, 8/22, 9/22 exposed versus 1/22, 0/22, 0/22 withheld. Mean exposed/withheld AP was .37466/.34446, known recall .30276/.29112, worst recall .27381/0 and macro FPR .01277/.00844. Stage 2 matched aggregation weights and kept causal history, with 375 versus 372 Axis steps and 46 fewer R8 rows when withheld. Flower passed same-environment reference parity. Archived Person 1 results came from a different environment.

Stage 3 seed-42 control held Axis at 372 steps and matched class weights, retaining .515179 versus .125 macro recall (+.390179), 9/22 versus 1/22 detections and 144 versus 96 recipient false positives. Presentations including repeats were 93,717 versus 93,435. The prevalence-based adaptive and focal arms each detected 0/22, with 71 and 67 false positives respectively. Difficulty weighting also detected 0/22 with 91 false positives. In the weight/optimizer diagnostic, 4× with and without FedProx gave .125 macro recall under own thresholds and zero under common thresholds. 8× without FedProx gave .43393 under its own thresholds and .39821 under common thresholds. 8× FedProx gave .51518 under both. Replay matched the 8× reference's aggregation, steps, positive weights and presentation count and replaced 1,071 presentations. It left recipient recall and counts at .51518 and 9/22, reduced AP .37064→.36905, increased known recall .30153→.30521 and reduced pooled FPR from 146/9,494 to 120/9,494 under own thresholds (.01538→.01264, .01506 under common thresholds). Axis detections increased 1/10→2/10. Replay missed the advancement gate. These are exploratory results from fixed trace files under `data/versions/person2_stage2`, `person2_stage3`, and `person2_stage3_phase2`.

## Canonical plaintext and BFV predictive results

Each row is R8 canonical plaintext. BFV exactly reproduced it. Seed 42 is development. Seeds 43 and 44 are verification training seeds, including review variation, on the same May population. AP is macro binary average precision. Known recall is the bank macro of known-pattern macro recalls. Worst is minimum recipient emerging recall. Rates are fractions. The historical per-seed values and sample SD are from `data/versions/person2_stage4d/verification_summary.json`; counts cross-check against R8 bank traces.

| Seed / arm | AP | Macro ATO recall | Pooled detected / 22 | Known | Worst | Macro FPR | Pooled FP / 9,494 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 42 sample | .35064 | 0 | 0 | .27341 | 0 | .00714 | 74 |
| 42 8× | .37064 | .51518 | 9 | .30153 | .28571 | .01345 | 146 |
| 43 sample | .34071 | 0 | 0 | .30591 | 0 | .01147 | 87 |
| 43 8× | .38101 | .48393 | 8 | .30153 | .25000 | .01214 | 133 |
| 44 sample | .34098 | 0 | 0 | .29072 | 0 | .00812 | 86 |
| 44 8× | .37231 | .51518 | 9 | .30521 | .28571 | .01271 | 137 |

| Mean ± sample SD | Sample | 8× |
|---|---:|---:|
| AP | .34411 ± .00565 | .37466 ± .00557 |
| Macro ATO recall | 0 ± 0 | .50476 ± .01804 |
| Pooled ATO recall | 0 ± 0 | .39394 ± .02624 |
| Known recall | .29001 ± .01626 | .30276 ± .00212 |
| Worst recipient recall | 0 ± 0 | .27381 ± .02062 |
| Macro FPR | .00891 ± .00227 | .01277 ± .00066 |
| Pooled FPR | .00867 ± .00076 | .01461 ± .00070 |

| Recipient | ATO events | Genuine events | Boosted ATO detections, seeds 42 / 43 / 44 | Sample→boost false positives, seeds 42 / 43 / 44 |
|---|---:|---:|---|---|
| HDFC | 5 | 3,468 | 2 / 2 / 2 | 7→54 / 8→47 / 9→47 |
| ICICI | 8 | 2,101 | 3 / 2 / 3 | 37→36 / 38→28 / 39→34 |
| Kotak | 7 | 564 | 2 / 2 / 2 | 0→3 / 9→3 / 0→3 |
| SBI | 2 | 3,361 | 2 / 2 / 2 | 30→53 / 32→55 / 38→53 |

All sample arms had zero recipient detections. Seed-43 Kotak known recall fell .42→.34 versus sample. Seed-44 SBI AP fell .25974→.23566. The prospective Stage 4D arithmetic margins passed 20/20 and both seeds passed all comparator guardrails, including known retention relative to each bank's own boosted R4. Negative transfer relative to sample can coexist with those guardrails. Small and uneven target counts, shared May records across seeds and simulated labels limit inference. These results describe behavior within the tested population. [Detailed Stage 4D results](person2_stage4d_results.md)

## Cryptographic findings and frozen boundary

The failed CKKS boosted trials missed the original absolute `1e-5` parameter gate. A near-zero SBI second-layer preactivation at R2 step 4 changed a ReLU backward gate. A one-gate intervention demonstrated the causal gradient and AdamW trajectory change for that branch. Plaintext continuation reproduced downstream amplification from the archived perturbed input without subsequent ciphertext noise. The exact rational diagnostic separately disagreed with the legacy float64 path at 274 exact midpoints in matched inputs, so exact arithmetic uses the versioned canonical reference. [CKKS reconstruction](person2_ckks_reconstruction.md)

Exact weighted binary32 lattice integers (unit 2^-149) and the denominator are added, then divided and rounded to binary32 ties-to-even once. Five positive uint32 weights give a total ≤21,474,836,475. The maximum finite lattice magnitude has 277 bits and multiplying by the total needs at most 312 magnitude bits (313 signed). Sixteen signed radix-2^20 limbs cover this domain. A slot sum is bounded by 5,242,875, comfortably below half the BFV plaintext modulus 16,760,833. Check centered digit bounds, zero padding, expected denominator and numerator limits before reconstruction. Frozen BFV uses N=8,192, coefficient bits 43/43/44/44/44, SEAL TC128 and nine ciphertext batches with addition only. Out-of-domain and authorization errors fail closed. [Numerical specification](person2_canonical_aggregation_v1.md) [Secure protocol](person2_bfv_signed_limb_v1.md)

The coordinator has public context only. A verifier independently authenticates and recomputes the frozen full-roster sum. The custodian alone holds the BFV secret and requires separate Ed25519 verifier and designated-recipient signatures over the authorized round and digest. A round releases once. Exact denominator, numerator digest, 4,289 model words, May scores and decisions passed over 32 fresh-key trials and 256 recipient-authenticated rounds (1,097,984 word comparisons), split equally between seed-42 development and seed-43/44 verification. All 128 Stage 4D round traces also explicitly record authorization, recipient authentication and repeated-release rejection. Minimum remaining noise budget was 140 bits. Fresh keys repeat secure numerical verification only. Stage 4C/4D commands took 142.84/179.06 s respectively. Stage 4D averaged 1.679 s fresh setup and .9515 s per round including May scoring, with 19.461 MB actual serialized bank uploads and 46.793 MB modeled total routing per round before framing. Network timing was unmeasured.

In-process verification trusts honest input encoding, the controller and noncolluding role code. An academic demo can show signed authorized release and CPU scoring, with simulated roles and clearly disclosed metadata. A banking deployment would need independently operated and isolated custody and verification, authenticated confidential transport, durable release/replay state, key lifecycle and audit controls, and an approved dropout/restart policy. The full roster is mandatory today. A custodian with individual ciphertext access could decrypt them. Declared count weights, source identity and confirmation-trigger metadata are visible. Global models and updates can leak information beyond this threat model. The signatures authenticate claims and digests. They give no proof of honest local training, formal differential privacy or malicious-client protection.
