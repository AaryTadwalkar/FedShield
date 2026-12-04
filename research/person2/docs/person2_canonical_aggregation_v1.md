# Canonical rational aggregation v1 and secure integer feasibility

## Version boundary

| Identifier | Definition and status |
|---|---|
| legacy-f64-v0 | Historical name for the frozen Flower float64 product and ordered-sum path, followed by the float32 cast. Code and artifacts are preserved. |
| legacy-ckks-v0 | Historical name for the existing approximate weighted CKKS implementation. The original closed-loop gate remains unresolved. |
| canonical-rational-f32-v1 | Versioned exact arithmetic oracle for development only. It preserves the real-valued weight policy and defines a different finite-precision reference. |
| bfv-exact-prototype-v1 | Synthetic BFV limb and CRT experiments. Neither layout is integrated with Flower or authorized for production. |

## Canonical operation and correctness

Admit five distinct banks, each with 4,289 finite native float32 values in the existing model parameter order. The oracle also accepts shorter equal-length vectors for arithmetic tests. Let M=2^32-1. Each raw client weight a_i is an integer in [1,M]. For sample FedAvg it is the eligible training row count. For the frozen boosted policy all weights are one until the existing confirmation trigger, then the source gets eight and the others one. The denominator is five or twelve for that policy. Source selection, trigger, and training protocol are inherited. No approximate normalized coefficients enter v1.

For sign b, biased exponent E and fraction F, define the signed integer x = (-1)^b times F when E=0, or (-1)^b times (2^23+F) times 2^(E-1) when 1<=E<=254. The parameter value is exactly x times 2^-149. E=255 is rejected, including NaNs and infinities. Negative and positive input zeros both encode integer zero. Preserve subnormals. Per coordinate compute N=sum(a_i*x_i) and D=sum(a_i) by integer arithmetic, independent of client order. Emit binary32 bits for N/D times 2^-149, rounded once to nearest with ties to even. Exact cancellation emits +0. A nonzero negative quotient that rounds to zero emits -0.

The implementation locates the exponent/significand step using integer bit lengths and comparisons. Integer division yields a significand and remainder. Twice the remainder compared with the divisor determines the nearest point or exact tie. A carry into the next exponent is applied before assembling the bits. There is no binary64 cast of the rational quotient. Positive weights bound the quotient to the convex hull of finite float32 values, so valid aggregates cannot overflow. Reject incompatible dtype, shape, weights, malformed bounds, and unsupported input without clipping. Implementations should identify the canonical word order explicitly and specify little-endian wire words if a future protocol sends binary32.

Tests cover finite extremes, signs, signed zero, subnormal/normal/exponent transition ties, cancellation, invalid inputs, weights, and every roster permutation on a fixture. An independent Fraction-and-midpoint implementation verified 1,000 deterministic random coordinates, an explicit double-rounding counterexample, and the historical boosted matched-input aggregates. Its per-round disagreement counts with the legacy cast were **10/10/11/9/58/61/61/54**, reproducing all **274** archived midpoint discrepancies.

## Representation and bounds

For the universal lattice, U=(2^24-1)2^253 is the maximum |x| and is 277 bits. A client coordinate |a_i x_i| is at most M U, a 309-bit magnitude. Total weight is at most 5M=21,474,836,475 (35 bits). |N| is at most V=5 M U, a 312-bit magnitude. To uniquely recover a signed result modulo an odd modulus or coprime product Q, require Q>2V and center the residue in [-floor(Q/2),floor(Q/2)]. The full signed interval needs at least 313 bits. Under fixed boost, |N|<=12U instead (281 bits of magnitude). The universal transport supports both policies under the larger bound.

| Representation | Range and overflow rule | Storage and transport |
|---|---|---|
| Universal integer lattice | All finite binary32. Use V and Q>2V if transporting direct residues. | Up to 313 signed bits, e.g. 40 bytes per coordinate before framing. A single SEAL plaintext modulus cannot encode the full numerator range. |
| Static reduced lattice or exponent groups | A version can predeclare k and B and admit x_real only if it is an exact multiple of 2^-k with abs(x_real)<=B. Then |N|<=5M floor(B 2^k) and direct modulus/product must exceed twice that bound. Example k=41, B=1 has at most 76 magnitude bits under the universal weight cap, and requires a 77-bit signed space. This only illustrates a restricted domain. Measured operands do not establish a future range or exponent bound. Public, fixed exponent groups require the same proof per group and exact rescaling of their sums before final rounding. Abort if any operand fails the contract. | Storage depends on admitted range. The illustrative restricted lattice would need two 46-bit CRT primes, one batched ciphertext per prime. Never publish observed exponent maxima or use variable per-client ciphertext counts without assessing magnitude leakage. A rejection signals that some bound was breached and should not expose a bank or coordinate. |
| Signed limbs, measured | Locally decompose signed preweighted numerator into 16 base-2^20 digits. Use negative digits for negative numbers, avoiding unsigned bias. Each summed digit has magnitude <=5(2^20-1). Plain modulus 16,760,833 exceeds twice that. Decode centered digits then combine in arbitrary precision, allowing carries across limbs after decryption. The same layout carries the denominator. | 16×4,290=68,640 slots and 9 ciphertexts per client at N=8192. One key/context. Fixed padding and chunk lengths. |
| CRT, measured | Seven distinct 46-bit batching primes, each 1 mod 16,384. Their 322-bit product exceeds 2V. Reduce signed preweighted coordinates mod each prime, reconstruct with CRT and center under the combined modulus. Validate reconstructed denominator and |N|<=DU. | Seven ciphertexts per client at N=8192, one per modulus, 4,290 logical slots each. Seven contexts with independent keys in the prototype. All channels must agree on roster, round and slot order. |

These are exact representations. Fixed-point quantization of values outside an admitted lattice would introduce rounding error and is outside v1. A BFV ciphertext can decrypt incorrectly if its noise margin is exhausted even when integer wraparound is impossible. The arithmetic bounds prove representability for well-formed inputs. They do not prove ciphertext validity or prevent malicious clients from submitting out-of-range values.

## BFV/BGV isolated measurements

TenSEAL 0.3.16 in the installed environment exposes BFV and CKKS in high- and low-level Python APIs. It exposes no BGV scheme. Current Microsoft SEAL documents BGV with the same batching congruence, modular integer arithmetic, and a distinct noise/level-management profile. A maintained native SEAL release or verified binding would be needed to test BGV on this host. BFV was sufficient for addition-only experiments. Both measured layouts use degree 8192 and TC128 default coefficient bit lengths [43,43,44,44,44], totaling 218, with no rotation or relinearization keys distributed. Batching uses N slots per plaintext; the CRT moduli have one 4,290-value batch each. No ciphertext multiplication or rescale is used. The measured public-weight smoke demonstrated exact multiply-by-8 and addition with 139 bits remaining versus 142 for addition alone. Public plaintext weighting exposes coefficients, and for a limb layout multiplication of individual digits would require a new wraparound bound. The main prototypes therefore preweight on the client and encrypt the denominator. [TenSEAL Python API](https://openmined.github.io/TenSEAL/) · [SEAL batching](https://github.com/microsoft/SEAL/blob/main/native/examples/2_encoders.cpp) · [SEAL BGV](https://github.com/microsoft/SEAL/blob/main/native/examples/4_bgv_basics.cpp)

Both layouts recovered **4,290 exact integers and all 4,289 canonical float32 words** on the 8× and extreme/subnormal/max-weight synthetic fixtures. Measured source-boost fixture on the Windows CPU follows. Byte counts are compressed serializations, not network measurements. The two-layout benchmark, including both fixtures, took 4.33 seconds.

| Layout | Context and keys / public serialization/load | Public bundle | Five client upload / authority transfer | Encrypt five / sum / decrypt and check | Aggregate noise |
|---|---:|---:|---:|---:|---:|
| Signed limbs | .191 s / .185 s | .542 MB | 19.46 MB / 3.89 MB | 213 / 69 / 32 ms | 141 bits |
| CRT | 1.236 s / 1.188 s | 3.794 MB | 15.14 MB / 3.03 MB | 197 / 60 / 28 ms | 119 bits |

Compared with the earlier ~2.35 MB CKKS uplink, these are approximately 8.3x and 6.4x, excluding protocol overhead. At this fixture rate an eight-round job would upload roughly 156 MB or 121 MB across the five banks. That is a size estimate, not a run. Context reuse favors CRT with more rounds while a one-context design simplifies deployment. The simulated coordinator/authority routing, frame authentication, canonical model checkpoints and secure client integration remain unimplemented. Noise was measured on synthetic aggregates only and is neither an external endpoint nor proof of noise margins under malicious input.

## Threat model and integration constraints

An honest-but-curious coordinator receives public encryption contexts and individual ciphertexts and performs authorized addition. A trusted noncolluding authority generates and retains the private key material, receives one approved full-roster aggregate per round, then releases the canonical global model. The authority technically could decrypt individual ciphertexts if given them. Aggregate-only decryption is a routing and trust assumption, not enforced by this prototype's arithmetic. In-process checks and role objects are not security isolation. Actual enforcement needs authenticated endpoints, separate key custody, signed session/round/roster and packing IDs, replay protection, an auditable policy binding all chunks or CRT residues to the same batch, and an independent authorization boundary. Threshold or multiparty decryption would require a separately approved scheme and collusion threshold.

Require all five clients or abort. Repeated or overlapping subset aggregates allow differencing and can reveal updates. Enforce one authorized aggregate for a roster and round, with explicit handling of retries, aborts, and cross-session links. Private sample weights can be summed encrypted, though the authority learns D, the controller may already know counts, and aggregate release can leak information. The frozen 8× trigger and source identity remain visible to its controller and anyone who can observe disclosed weight assignments or timing. Ciphertext lengths, metadata, failed range checks, local statistics and shared scalers can leak information. Keep fixed padding, avoid per-client exponent disclosure, and bind model version and data eligibility to each run. No protections against malicious client payloads, poisoning, collusion, membership inference, or global model leakage have been demonstrated. Noise-budget inspection and arbitrary decryption queries must remain outside any interface available to untrusted parties. Additive-sharing fallback would need at least two noncolluding share holders or an equivalent masking protocol, authenticated delivery and comparable safeguards for weights, dropouts and repeated releases. [SEAL security limitations](https://github.com/microsoft/SEAL/blob/main/SECURITY.md)

## Seed-42 development comparison

Eight rounds per arm. Original local training, optimizer, configs, eligible partitions, and architecture. Calibrate each model using the existing early-May policy and also score both with the frozen legacy bank thresholds. All late-May decisions matched in both comparisons across all rounds. The original Flower path was verified bitwise against the instrumented reference on every round. Total runtime 22.89 s on one CPU thread, including reference and canonical trajectories, Fraction cross-check, and May scoring. Two canonical oracle calls took about 17 ms combined per round on average.

| R8 recipient macro metric | Legacy sample | Canonical sample | Legacy boosted | Canonical boosted |
|---|---:|---:|---:|---:|
| AP | .35063759573578945 | .35063759573578945 | .3706420688369225 | .3706420688369226 |
| Emerging recall | 0 | 0 | .5151785714285715 | .5151785714285715 |
| Known recall | .2734096907993967 | .2734096907993967 | .30153469079939665 | .30153469079939665 |
| FPR | .007138757734149211 | .007138757734149211 | .013448474322404967 | .013448474322404967 |

Sample was bitwise identical every round with zero probability error and zero ReLU gate differences. Boosted max parameter errors from R1 through R8 were 7.45e-9, 1.49e-8, 2.24e-8, 2.98e-8, 7.79e-6, 7.76e-6, 7.78e-6, 1.0297633707523346e-5. ReLU gate disagreement counts were 0/0/0/0/1/3/2/34. Maximum probability difference was 1.233816146850586e-5. R8 canonical boosted ATO counts for Axis, HDFC, ICICI, Kotak, SBI respectively were 1/10, 2/5, 3/8, 2/7, 2/2. Their FPRs were .0118460, .0155709, .0171347, .00531915, .0157691. Worst recipient recall was 2/7. Per-bank and round measurements are stored in the verified JSON.

The observed boosted improvement over canonical sample is +.51518 emerging recall, +.02000 AP and +.02812 known recall with recipient macro FPR .01345. These compare the existing learning policies on one development population. Earlier improvement targets concerned changing the learner and do not establish equivalence margins for changing arithmetic. The legacy parameter gate still records a mismatch for canonical boosted R8 and remains unresolved for legacy CKKS. Matching this population's displayed metrics supplies development evidence, not predictive equivalence or final holdout acceptance.

## Proposed approval gates

1. Approve a new baseline version and a predictive study before opening independent populations. Specify AP and known-pattern noninferiority margins, recipient and worst-bank ATO criteria, a 2% FPR policy and campaign-level paired uncertainty up front. No suitable arithmetic-baseline margins were previously frozen. Candidate starting margins for discussion are at most 0.01 AP and 0.03 known recall loss and at most 0.05 macro/worst-recipient ATO recall loss, with false-alert budgets defined per bank as well as pooled. These were not used to pass this study.
2. Require exact secure numerator and denominator recovery and bitwise canonical model equality, including signed zero, for every round under fixed roster/order/version framing. Demonstrate this for both policies with independently generated keys and boundary fixtures. Validate aborts on malformed or incomplete rounds, reruns, invalid bounds and unsupported parameters.
3. Require authenticated aggregation authorization, isolated key custody and measured communication/network/decryption overhead before any production integration. Start with the one-context limb layout as the simpler role test and keep CRT as the lower-traffic comparator.

**Recommendation A.** The exact arithmetic and pinned BFV prototypes support proceeding to secure implementation research after explicit approval of the revised baseline, evaluation gates and deployment threat model. No production replacement or independent population run was performed.

Reproduce from the Person 2 root. Choose new output names to preserve prior traces.

```powershell
.venv/Scripts/python evaluate_canonical_v1.py --output data/versions/person2_stage4b/canonical_seed42_verified.json
.venv/Scripts/python prototype_bfv_v1.py --output data/versions/person2_stage4b/bfv_synthetic_v1.json
.venv/Scripts/python stage2_flower.py --pilot --output data/versions/person2_stage4b/plaintext_regression.json
```
