# Stage 5B.2 corrected candidate result

The unchanged selection rules and disabled-mode intent were committed at `c184106` before any candidate training. The 54/54 frozen v1 runs were reused. Rev2 did not proceed to its pilot because the pinned optimizer fixture and the supplied serving path's decision-time invariants did not clear the prerequisites. Population 999 stayed sealed. June partitions and score files were outside the audit.

## Verified artifact scope

The authoritative archive was `deliverables_v2.zip`, root `deliverables_v2/`, candidate `v2_47_rev2` feature version `2.1.0-candidate`. The index digest was `83370ce145230e0f591114d672984eaed0f88ffac1b767b278b876cc5d317e48`. Verified 247 of 283 candidate payloads and skipped the 36 June parquet files. All 18 included frozen-v1 entries matched the preceding verified index and the actual archive bytes. The earlier rejected v2 archive and extracted reference were preserved. The revised package contains no final population members. Final integrity is a publisher assertion from the external metadata; no final data were opened or hashed. Bundled hashes establish byte integrity without independent publisher authentication. Only 24 small verified files were staged in a separate directory. Parquets were read in place from the archive.

Reconstructed all **337,571** train/May rows from bank-local January–May input and verified feature order and exact disabled constants. Labels, IDs, accounts, timestamps, campaigns, phases and pattern annotations matched the verified v1 metadata and label frames. Scenario definitions, feeds and round memberships matched byte-for-byte. Omitting May reproduced the train features. Full-history online HDFC probes matched batch in both populations to the feature tolerance. Six DEV101 and two DEV102 rows differ from v1 on at least one base feature at `1e-12`, consistent with chronology changes in addition to the nine variable new features. The comparison would not isolate their effect.

## Causality and serving boundary

Both original failures reproduced in the rejected reference, with 50 counted for a pending credit and 50 batch versus 0 online for the later same-second credit. Rev2 returned zero for both, with batch/online parity. Independent cases covered an already posted credit one nanosecond before the decision, future and equal availability, pending/failed/reversed credits, missing status and timestamp inputs, foreign depositor exclusion through the ownership filter, cold start and unsupported ledger schema. One-nanosecond history, arbitrary unique ID permutation and equal-timestamp row permutation all passed. The prior same-time sender amounts committed symmetrically and were visible only to a later timestamp. A deployed version would need an authoritative bank-local history snapshot at the decision boundary. Reordering post-decision arrivals by their older initiation timestamp would change what the historical decision could observe.

The supplied ledger path still applies the row's current status to historical decisions. We gave the same earlier posted credit a `REVERSED` status with `reversed_at` after decision time. The earlier inflow changed from 50 to 0. The implementation does not reconstruct state as of the decision or use the reversal timestamp. Foreign credits are rejected by the bank-ownership helper. A direct batch entry point accepts a caller-supplied ledger without that check. In addition, the simulator's `unavailable_cold_start` policy is a fallback, not a fixed-off mode. When given a valid posted ledger, the very same policy changed an input from 0 to 50. The approved candidate must never do that once trained on inactive columns. Per the Stage 5B.2 stop rule, preserve these failures and leave the candidate untrained. [Conditional CPU contract](person3_cpu_v2_47_rev2_conditional_v1.md)

The archived simulator rows themselves have no settlement proxy. All five values were constant, with four zeros and recency `log1p(30 × 86400) = 14.767940722256697`. The feature contract's prose metadata lists `14.767940797729304`; the extractor, Parquets and fitted scaler agree with the mathematical value to floating-point precision. Both R1 scalers reconstructed exactly (58,390 and 58,254 rows), with unit scale for the five fields and maximum absolute scaled value `3.56e-15`. Audit metadata distinguished `UNAVAILABLE_NO_LEDGER`, `UNAVAILABLE_MISSING_SETTLEMENT_SCHEMA` and `CONFIRMED_EMPTY`. These are different observation states even when the numeric feature values coincide.

## Numerical verification and gates

The verified 47-column checkpoint has 34 continuous and 13 binary inputs, architecture 47→64→32→1, 5,185 trainable float32 parameters and no buffers. CPU weights-only loading, strict schema and bitwise flatten/restore passed. The rev2 vector was bitwise identical to the rejected v2 seed-42 initialization. Frozen v1 uses a separate seed-42 33-input checkpoint. For a candidate comparison the same rev2 checkpoint would initialize all arms and training seeds; local RNG and confirmation memberships would vary as predeclared. Feature scalers are population and contract specific.

| CPU fixture | Expected | Pinned PyTorch 2.5.1+cpu | Archived PyTorch 2.15.0+cpu |
|---|---:|---:|---:|
| Initial BCE | .6835232973098755 | .6835232973098755 | .6835232973098755 |
| Weighted BCE, weight 50 | 15.686956405639648 | 15.686956405639648 | 15.686956405639648 |
| One-step AdamW eval BCE | .6745808124542236 | **.6744943857192993** | .6745808124542236 |
| Flat-vector max error | 0 | 0 | 0 |

The one-step recheck used the rev2 exporter’s training-mode dropout step, post-step eval mode and seed-42 model-init/reload RNG sequence. The earlier candidate's dropout-disabled probe is a different fixture. Expectations were preserved. The pinned CPU runtime missed `1e-6` with absolute error `8.64267e-5`. A read-only subprocess using the publisher archive's package set reproduced the supplied loss exactly, so the mismatch is reproducible across environments. This comparison does not isolate a particular Torch kernel or authorize changing the pinned environment for training. It does not affect the serving-path stop decision.

| Approved gate | Result |
|---|---|
| 1 AP improvement | Untested |
| 2 known-pattern macro recall improvement | Untested |
| 3 group emerging recall floor | Untested |
| 4 group worst-recipient recall floor | Untested |
| 5 per-run macro FPR cap | Untested |
| 6 group macro FPR increase cap | Untested |
| 7 positive exposure gain in each group | Untested |
| 8 per-recipient R4-to-R8 known retention | Untested |
| 9 decision-time causality and observability | **Failed** for the supplied service path. Original numeric counterexamples passed in rev2. |
| 10 exact BFV and CPU inference | CPU scoring/restore passed; full compatibility blocked. BFV was not run. |

No paired rev2 metrics, campaign intervals, bank trade-offs or learning runtime exist. The 54-run v1 baseline and its six-group, per-seed and campaign-supported results are in the [Stage 5B report](person2_stage5b_results.md). The rejected candidate's reported gains cannot establish corrected-candidate utility. Under exact signed-limb arithmetic 5,185 parameters plus a denominator consume 82,976 slots across 11 ciphertexts. This is a layout calculation. There is no rev2 exactness, communication or runtime measurement. No crypto code was changed.

The independent audit traces are `data/versions/stage5b2_audit.json`, `data/versions/stage5b2_operational_cases.json` and `data/versions/stage5b2_fixture_runtime_comparison.json`. Focused verification passed 25 tests in 7.70 seconds with two dependency warnings. The standalone archive, model and causality audits preserved the observed failures. No dependencies were changed in the Person 2 venv and no model was exported.

**Recommendation C.** Keep frozen v1. The corrected candidate cannot satisfy the operational and parity preconditions of this evaluation.
