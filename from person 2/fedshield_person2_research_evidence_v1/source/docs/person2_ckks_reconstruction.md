# Stage 4 Phase 3 numerical reconstruction report

**Decision C.** No tested correction preserves the frozen plaintext trajectory reliably. Stage 4 verification remains open. The production Flower, CKKS, and model paths remain as in 1c20c20. The eight-key verification batch is conditional on a supported correction and was never opened.

## Arithmetic and rounding

Clients serialize a vector of 4,289 binary32 parameters. Standard source-boosted plaintext aggregation promotes it to binary64, multiplies each coordinate by a binary64 coefficient, sums the five products in bank order using NumPy, then rounds to binary32. Coefficients are binary64 approximations to 1/5 before the boost engages and 8/12 or 1/12 afterward. There is no separate denominator division in this plaintext strategy.

The encrypted strategy forms binary64 weighted products and appends a binary64 weight. It packs 4,096 and 194 real slots at N=8192 with the 60/40/60-bit coefficient chain and scale 2^40. The coordinator adds corresponding chunks. The authority decodes approximate numerators and a denominator, performs binary64 division, then returns a binary32 model for the next local training round. Serialization preserves the existing tensor bits. Approximation enters at CKKS encode, encrypt, and decode, and normalization has its own rounding. Increasing the common power-of-two gain increases the encoded signal and denominator together and leaves the real ratio unchanged. The same two chunks, moduli, scale, public context and addition-only depth were used throughout.

Let x be the pre-cast plaintext result and m its distance to the nearest boundary of the binary32 rounding cell. An approximation error strictly below m preserves the cast, barring signed-zero cases. At a midpoint m is zero. A smaller nonzero error can still put the result on the other side. An exact rational mean of the original binary32 values also differs from the frozen sequence of binary64 products and additions. The audit used exact rational comparison to choose the binary32 result, including midpoint ties and float64 double-rounding cases.

## Matched-input reconstruction

Each row aggregates 24 matched-input observations, comprising eight rounds by three exploratory fresh keys. ULP spans the ordered finite binary32 lattice. Bitwise agreement is measured separately and distinguishes signed zeros. Values come from the predeclared probe batch.

| Arithmetic | Bitwise identical | Worst single aggregate | Max abs / relative L2 | ULP histogram, 0 / 1 / 2–4 / 5–16 / >16 |
|---|---:|---:|---:|---|
| Frozen coefficients and base gain | 63.27% | 61.79% | 2.98e-8 / 4.32e-8 | 65,131 / 26,731 / 7,517 / 2,547 / 1,010 |
| Frozen coefficients and gain 2^24 | 97.62% | 96.11% | 2.98e-8 / 1.81e-8 | 100,485 / 2,451 / 0 / 0 / 0 |
| Raw integers and gain 2^24 | 97.81% | 96.46% | 2.98e-8 / 1.66e-8 | 100,682 / 2,254 / 0 / 0 / 0 |

All remaining higher-gain mismatches were within 0.01 ULP of a plaintext rounding boundary. For the normalized and raw-integer gain variants, 1,680 and 1,465 mismatches respectively were exactly at the frozen binary64 rounding boundary. Worst decoded error versus the ideal binary64 quotient was 2.89e-8, 1.47e-15, and 3.68e-16. The normalized binary64 quotient itself cast identically in this fixture. The raw-integer quotient could disagree before any encryption, with as many as 61 coordinates differing in one round. That rules out raw integers as a transparent replacement for the frozen finite-precision implementation.

Fixed follow-on probes train the next local round from each reconstructed model. R1-to-R2 ReLU mismatch counts across the three draws were 0/0/13 for base, 0/0/0 for normalized gain, and 0/0/0 for integer gain. R7-to-R8 counts were 3/3/2, 1/3/3, and 2/2/2 respectively. Every mode produced at least one local R8 error around 1.19e-5. The maximum per-client L2 amplification in those R8 probes was about 79x, 195x, and 219x. These are local probes and do not by themselves measure global closed-loop gate failure.

On one CPU thread, mean five-client encryption times were 34.4/33.8/33.5 ms, aggregation 4.93/4.89/4.86 ms, and decryption 2.12/2.09/2.10 ms. Mean raw ciphertext uplink was about 2.354 MB per round for every variant. One fresh Windows worker per variant ran a separate synthetic three-round smoke for process memory. Peak working sets were 64.9/64.5/64.6 MB, from initial working sets around 29.4 MB. These figures include NumPy, TenSEAL, Python and native allocations in that worker. They are not estimates of end-to-end trainer memory or proof of a memory difference between variants. The audit with practical follow-on training probes took 31.9 seconds.

## Archived closed-loop mapping and worst-draw replay

| Archived independent key draw | First round over 1e-5 | R8 max error |
|---:|---|---:|
| 1 | R8 | 1.44504e-5 |
| 2 | R8 | 1.03069e-5 |
| 3 | None | 1.04308e-7 |
| 4 | R2 | 4.08665e-3 |

The archived global input pair for draw 4 at R2 is available. Its later ciphertexts and individual updates were not retained. Starting from that pair, the new replay used the frozen plaintext aggregator for all later rounds. R2 through R8 gate disagreements summed across local training were 13, 15, 63, 303, 615, 3,416, and 13,376. The first gate was the previously isolated SBI second-layer switch. At R8, the replay reproduced the archived max error of 4.08665e-3, while all five banks showed gate disagreements. Subsequent CKKS noise was unnecessary for this measured amplification. The replay connects the initial gate event to widespread downstream training divergence. Individual later gate flips were not each subjected to an intervention. Full round and bank traces include max, L2 and relative errors.

## Exact real weighted mean versus the frozen trajectory

The diagnostic rational oracle multiplies each exact binary32 input by an integer coefficient, sums exactly, divides by the integer total, and resolves the final binary32 tie to even. On the frozen matched trajectory it detects 1,735 exact rational midpoints. At 274 of them the correctly rounded rational output differs from the frozen cast. Propagating the rational oracle from identical initialization changes the plaintext trajectory even with no encryption. Its outgoing max error reached 7.79e-6 at R5 and 1.02976e-5 at R8, with 34 local ReLU differences in R8. Under the frozen late-May policy, the oracle still produced recipient AP .370642, emerging recall .515179, known recall .301535 and FPR .013448 to the displayed precision. That agreement leaves the parameter failure intact.

An exact integer representation is feasible for the recorded operands. For a coordinate x_i, choose a common k and represent it by p_i = x_i times 2^k when integral. The exact rational weighted mean is N / (2^k times sum a_i), where N = sum a_i p_i. Across the observed operands and rounds, k=41 sufficed and the maximum absolute-sum bound was 10,028,035,145,728. A signed modular representation needs a modulus strictly larger than twice the bound, at least 45 bits for these observed operands, plus any scheme-specific batching and noise requirements. This is a data-dependent observation, not a future domain guarantee. A universal binary32 representation has grid 2^-149 and requires multiple limbs for general finite values. Binary64 decode cannot itself recover arbitrary integers beyond its exact integer range.

If p_i is rounded instead, with nonnegative weights the mean error is bounded by 2^(-k-1) before float32 rounding, assuming no clipping or overflow. Equality to the unquantized float32 result still requires a sufficient distance to each midpoint. Exact BFV/BGV or additive integer arithmetic can recover the chosen integer sum with a validated bound and no wraparound. CKKS-based rounding would require an independently justified <0.5-integer decoded error bound and valid range for every coordinate. The present experiments furnish empirical errors, not that guarantee. Exact recovery of integer data would still target a newly specified rational/quantized reference.

## Ranked alternatives requiring explicit approval

| Rank | Protocol | Math and cost | Privacy and revalidation |
|---|---|---|---|
| 1 | Canonical exact rational weighted sum with BFV/BGV or additive shares | Use checked integer coordinates, exact weighted sum, then one correctly rounded rational quotient. Moderate implementation effort for a bounded lattice. General input needs limbs, CRT or an explicit bounded-domain contract. | Retain aggregate-only release with fresh threat analysis for the chosen scheme. Confirm signed bounds, wrap handling, key custody, roster and metadata visibility. Freeze a new plaintext reference and revalidate transfer, thresholds, bytes and timing. The oracle already shows divergence from the current reference. |
| 2 | Secure computation of the frozen binary64 operations | Evaluate rounded products and the specified ordered sum before the final binary32 cast. This targets the frozen operation, but secure floating-point rounding and carries are substantially more costly than linear CKKS. | Requires an explicit MPC/HE trust model, arithmetic agreement tests around ties, new communication benchmarking and fresh-key verification. No plaintext per-client vectors or reference-derived masks may cross the boundary. |
| 3 | Versioned fixed-point or higher-precision local-training baseline | Coarser fixed point simplifies integer aggregation but introduces a known quantization error. Float64 training can reduce intermediate rounding sensitivity but changes the optimizer trajectory and leaves ReLU discontinuities. Neither is justified as a drop-in fix. | Freeze a new baseline, quantify clipping/rounding or model/dtype effects and run matched update, model and decision regressions. Rebench runtime, memory and encrypted payloads. |

The existing role and metadata assumptions still apply. This investigation added no decryption queries available to a coordinator, no deeper ciphertext operations, and no production access to plaintext reference gates. Validating stronger attacks or key leakage is outside these experiments. [Microsoft SEAL schemes](https://github.com/microsoft/SEAL) · [SEAL security limitations](https://github.com/microsoft/SEAL/blob/main/SECURITY.md)

## Evidence and commands

The ignored result files are reconstruction_phase3.json, reconstruction_phase3_probes.json, reconstruction_phase3_memory.json, and phase3_plaintext_regression.json under data/versions/person2_stage4. The first reconstruction audit and all failed prior traces are preserved. Neither June nor seeds 43/44 were opened.

```powershell
.venv/Scripts/python ckks_reconstruction_audit.py --output data/versions/person2_stage4/reconstruction_phase3_probes.json
.venv/Scripts/python stage2_flower.py --pilot --output data/versions/person2_stage4/phase3_plaintext_regression.json
```
