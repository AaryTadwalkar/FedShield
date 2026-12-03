# Stage 4C frozen signed-limb BFV protocol

**Identifiers** `bfv-signed-limb-v1`, `canonical-rational-f32-v1`, and SHA-256 of the sorted JSON model contract. The CKKS and legacy float64 paths retain their original versions and prior outcomes.

## Arithmetic and framing

- Freeze the existing model order, 4,289 native float32 words, five banks, full participation, and canonical lattice/rounding. The client converts each word to an exact signed integer in units of 2^-149 and multiplies by its authorized raw positive uint32 weight. Sample weights come from the training counts. Boosted weights stay 1 until the pre-existing source confirmation trigger and then use 8 for the source, 1 elsewhere. Append the weight as coordinate 4,290.
- Decompose each signed coordinate into 16 little-endian signed base-2^20 digits. Pack coordinate-major order, then pad the final batch with zeros. There are nine fixed batches, each containing 8,192 slots. A digit sum has magnitude at most 5(2^20-1). Center the signed residue modulo 16,760,833, which exceeds twice this bound. Reconstruct by summing digit times radix powers in arbitrary precision. Carry is implicit, including for mixed signs. The authority checks all digit bounds, zero padding, the exact authorized denominator and every numerator against D times the maximum finite lattice word. Decode by canonical integer ties-to-even. Exact zero maps to +0 and negative nonzero values that underflow round to -0.
- Use BFV degree 8,192 and coefficient modulus bit sizes 43/43/44/44/44 under SEAL TC128 defaults. The wire path uses addition only, without rotations, relinearization, or key switching. Reject wrong shape, invalid weights, nonfinite values, malformed ciphertexts, invalid reconstruction or zero noise budget. There is no plaintext fallback. Serialization for this pinned local protocol is ordered TenSEAL ciphertext bytes, length-framed SHA-256 digests and canonical sorted compact UTF-8 JSON for signed metadata. Authorized model recipients receive binary32 vectors in the same order. The verification comparator hashes signed numerator words as fixed 40-byte little-endian integers and the denominator as 8 unsigned little-endian bytes.

## Authorization and threat model

The trusted experiment controller freezes an eight-round policy per arm/session and provisions independent Ed25519 identities for banks and the verifier. The key custodian alone creates BFV key material and exports a public context. Session and context hashes bind signatures to one independently generated key. Both coordinator and verifier require the roster exactly, one bank signature per submission, and each authorized declared weight, schema, round, arm, session and ciphertext digest. Use independent bank submission channels in a deployment. The verifier recomputes the ordered homomorphic sum from authenticated bank contributions and checks the digest of the coordinator's proposed ciphertext bytes. This requires deterministic serialization for the pinned backend and addition order. An independent verifier signature authorizes only that digest and frozen round. The custodian sees the aggregate and verifier signature. It checks the signature against the pinned verifier key and schedule, consumes the round before attempting decryption, and releases the canonical global vector once. An authorized bad aggregate exhausts its release slot. Start a new, separately authorized experiment on an unrecoverable failure.

The verifier sees individual ciphertexts but has no BFV secret. The custodian receives aggregate ciphertexts only through the protocol but could decrypt individual messages if it acquired them. The verifier's signature gives independent recomputation evidence under a trusted noncolluding verifier, not a zero-knowledge proof. Participants are assumed to encode their signed declared weights and eligible trained values honestly. Authentication does not prove that encrypted contents correspond to the claimed weight or establish malicious-client security. The denominator and range checks do not repair that limitation. The local process also trusts its controller, bank clients, verifier, and custodian code. It does not provide organizational isolation, hardened key storage, network authentication, threshold decryption or protection against collusion, memory introspection, or global-model leakage. Per-bank declared weights and the boost trigger remain visible in this version. Release state is process-local. Durable anti-replay, cross-session policy, independently operated verifier and custodian, authenticated transport, key lifecycle, audit access controls, bounded inputs, and explicit dropout/restart policies are deployment prerequisites.

## Verification freeze

Run **eight independent fresh BFV keys per arm** for seed 42 sample and 8x boosted FedProx, eight rounds each, CPU one thread and deterministic PyTorch. Generate the canonical reference using the existing client trainer and manifests, and cross-check it with the Phase 4B oracle. Each secure round must match the authorized canonical denominator, the signed-numerator digest, and all 4,289 float32 words. Require exact May scores and exact decisions at the canonical per-bank early-May thresholds. Record every trial and stop on a failed gate after preserving its trace. Exploratory pilots and synthetic checks use separate keys and do not count. Do not train on May or read June. The original CKKS absolute gate of 1e-5 remains unchanged and unresolved.

The historical Phase 3 candidate criteria were for learning improvements. No approved predictive-equivalence margins exist for adopting a different arithmetic baseline. For future independent evaluation, propose preregistering paired campaign-level uncertainty and margins such as 0.01 recipient AP, 0.03 known recall, 0.05 macro and worst-bank emerging recall, plus an explicit 2% FPR definition. Team approval must freeze margins and eligibility before opening independent populations. These proposals do not apply retroactively to seed-42 development traces.

Release authentication supplement, frozen before the final eight-key batch: the custodian pins a separate Ed25519 key for the designated global-model recipient. It verifies that recipient's signature on the exact approved aggregate digest and round before consuming the slot. Verifier and recipient signatures use different frame purpose strings. The secure local controller routes the returned model. Signatures are not a substitute for an authenticated confidential recipient transport in a deployment. The initial rerun under trusted routing is retained as an implementation exercise and does not count toward the final batch.

## Stage 4C verification results

The final recipient-authenticated batch used 16 independent fresh BFV contexts, eight keys for each arm. It passed **128/128** rounds. Every reconstructed numerator hash matched the isolated canonical digest for all 4,289 signed integer coordinates. Every denominator matched exactly. All 4,289 binary32 words matched in every round, with zero absolute parameter error, zero May probability error and zero late-May decision disagreements. The new gate passed for this development population. The legacy CKKS gate remains unresolved. The trainer ran deterministically on CPU with one PyTorch thread. The canonical reference also matched the stored Phase 4B evaluation. No seeds 43 or 44, June split or independent final population was loaded.

| Key draw | Sample, rounds / seconds / min noise bits | Boosted, rounds / seconds / min noise bits |
|---:|---|---|
| 1 | 8/8 · 7.430 · 141 | 8/8 · 9.160 · 141 |
| 2 | 8/8 · 7.516 · 141 | 8/8 · 9.113 · 141 |
| 3 | 8/8 · 7.427 · 141 | 8/8 · 9.020 · 141 |
| 4 | 8/8 · 7.231 · 140 | 8/8 · 9.023 · 141 |
| 5 | 8/8 · 7.258 · 141 | 8/8 · 9.233 · 141 |
| 6 | 8/8 · 7.155 · 141 | 8/8 · 8.979 · 141 |
| 7 | 8/8 · 7.303 · 141 | 8/8 · 9.004 · 141 |
| 8 | 8/8 · 7.208 · 140 | 8/8 · 9.122 · 141 |

| R8 recipient macro | Sample | Boosted |
|---|---:|---:|
| AP | .35063759573578945 | .3706420688369226 |
| Emerging recall | 0 | .5151785714285715 |
| Known recall | .2734096907993967 | .30153469079939665 |
| FPR | .007138757734149211 | .013448474322404967 |

The initial trusted-routing implementation batch also completed all 128 rounds with exact results and is preserved under verification_v1. It precedes the explicit recipient signature and does not count toward the final accepted batch. The one-round pilot also used independent earlier keys. No observed trial failures were discarded. Final traces record every per-bank, per-round metric, numerical result and cost under verification_recipient_v1.

## Operational measurement

Final run elapsed time was **142.84 s**, including setup, canonical references, all trials and May scoring. Mean session setup was **1.480 s**. A separate three-session startup probe averaged .009 s for signing identities, .197 s for BFV key/context and public export, .371 s to load coordinator and verifier public contexts and .930 s to load all five client public contexts. They receive about 0.542 MB each from the custodian, including ~2.71 MB for the five clients and ~3.79 MB for all seven public roles. The one-process peak working set was **923.8 MB**, including the dataset caches, native library, reference work and all roles. It is not isolated BFV allocation or a deployed bank's memory.

| Per round, averaged over 128 rounds | Measured time |
|---|---:|
| Local training, five banks serialized | 333.9 ms |
| Client pack / encrypt and serialize / sign | 40.5 / 216.5 / 9.8 ms |
| Coordinator authenticate / homomorphic sum | 9.8 / 43.1 ms |
| Independent verifier authenticate / reproduce and attest | 9.9 / 44.3 ms |
| Custodian authorize / decrypt and check noise / reconstruct and hash | 2.0 / 25.2 / 17.8 ms |
| Complete train-through-release / with May scoring | 755.6 / 833.7 ms |

Measured serialization sizes were **19.461 MB** for the five ciphertext submissions, **3.892 MB** for one aggregate, and **86.42 kB** for five float32 tensor downloads. For independent bank-to-verifier delivery, estimate another 19.461 MB of ciphertext uplink, plus 3.892 MB for the proposed aggregate to verifier and 3.892 MB for the authorized aggregate to custodian. Total modeled payload including model fanout is **46.79 MB/round** or about **374 MB** per eight-round session, excluding context setup, signatures, envelopes, TLS, and retries. These are byte counts and routing estimates. No real network was used. Verifier recomputation is feasible on this host and adds roughly the cost of a second aggregation pass.

Signed limbs are practical for the research fixture. Keep CRT as an optimization candidate given its lower ciphertext count and higher key/context complexity. Before deployment, use independently operated verifier and custodian processes, authenticated network channels, durable authorization and privacy-reviewed session state, per-round key lifecycle and restart policy, audit access controls, and realistic failure and dropout tests. Authentication proves who signed the frame, not that the hidden weighted numerator was generated honestly. The approved global vector can still leak training information. This local exactness evidence does not establish predictive equivalence on independent populations.

### Reproduction

```powershell
.venv/Scripts/python verify_secure_bfv_v1.py --pilot --output data/versions/person2_stage4c/pilot_new
.venv/Scripts/python verify_secure_bfv_v1.py --output data/versions/person2_stage4c/verification_recipient_new
.venv/Scripts/python stage2_flower.py --pilot --output data/versions/person2_stage4c/legacy_plaintext_regression.json
```

The runner refuses an existing output directory. Select a new filename for rerunning the legacy pilot as well. The 57 focused tests include the original exact arithmetic fixtures, the signed BFV integration fixture, and simulated rejection of forged identities or receipts, unauthorized schema/round/weight, roster errors, forged aggregate provenance, wrong encrypted denominator, and duplicate release. The legacy pilot retained zero parameter and probability error in both arms.
