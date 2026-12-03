# Stage 5B results

The authorized design was committed at `0dcd7cf` before training. Completed all 54 v1 runs using 42 unchanged Stage 5A traces and 12 new multi-source runs. Candidate `v2_47` failed the causal observability gate before pilot training. The CPU parity probe performed only the supplied one-step fixture. No v2 predictive arm, encrypted trajectory, final evaluation or deployment export ran.

## Handoff integrity and population alignment

The incoming handoff was `deliverables2.zip`, with root `deliverables/START_HERE_PERSON2.md`. Verified its outer index digest (`f9e9e346353ad26d6bb1671d51fc55eb4671a11753e78707a9bef0436f97de96`), the candidate manifest, and 247/283 candidate artifacts. The remaining 36 entries are June parquet payloads and stayed unread. Verified and reused 243 unchanged v1 entries against the preceding archive index and new archive bytes. The v1 artifact registry itself differs in its generated inventory/time/storage fields and added HE metadata. Frozen v1 model, feature/init/fixture and train/May inputs matched. Only 28 small verified files were extracted to `deliverables 2 verified subset/`. Development parquets for v2 were read straight from the archive. Sources and archive folders were preserved. Only external population-999 seal metadata was read. Archive hashes establish package integrity without independent authentication.

On all 337,571 bank train/May rows, v2 metadata and label frames matched the preceding verified v1 inputs, including transaction/order, sender/receiver accounts, labels, campaigns, splits and pattern annotations. Embedded scenario, review feed and round membership JSON matched byte-for-byte. The v1 feature columns in v2 matched the v1 parquet values exactly. This retains the Stage 5A population verification. Publisher `START_HERE_PERSON2.md` incidentally displayed the old preview next to its reference to June. We read no June numerical report or parquet and did not use the preview. The candidate benchmark source shows full validation calibration, June scoring, a seed-42 round manifest shared across its training seeds, and a boosted-arm comparison. Person 2's precommitted policy uses early/late May, matched review/training seeds and three arms. Published improvements therefore do not reproduce or test this specification.

## Complete v1 matrix

The full 18 seed-group records and 54 arm results are consolidated in `data/versions/stage5b_v1_consolidated.json`. Stage 5B raw arm/per-bank/per-pattern traces remain in `data/versions/person2_stage5b_v1`, beside Stage 5A's original traces. Rates below are three-seed means within each development population and scenario. AP is macro binary AP.

| Population / scenario | FedAvg macro emerging | 8× macro emerging | Withheld macro emerging | 8× AP | 8× known recall | 8× worst emerging | 8× macro FPR |
|---|---:|---:|---:|---:|---:|---:|---:|
| 101 / Axis ATO | .01852 | .12189 | .02778 | .43516 | .41380 | 0 | .01274 |
| 101 / SBI/HDFC ATO | .23140 | .27454 | .02609 | .4748 | .3955 | .2281 | .0089 |
| 101 / HDFC rapid burst | .60000 | .77396 | .22188 | .41429 | .24417 | .75000 | .01385 |
| 102 / Axis ATO | .03175 | .26204 | .01852 | .36450 | .35826 | .10000 | .01434 |
| 102 / SBI/HDFC ATO | .16874 | .25279 | .01282 | .4505 | .4663 | .1778 | .0136 |
| 102 / HDFC rapid burst | .40067 | .73906 | .19024 | .35276 | .24960 | .60606 | .01374 |

| Multi-source group | Seed | FedAvg macro | Boost macro | Withheld macro | Boost pooled detections | Paired boost/withheld 95% campaign interval, macro delta |
|---|---:|---:|---:|---:|---:|---:|
| 101 | 42 | .24040 | .29634 | .01754 | 16/54 | [.1578, .3589] |
| 101 | 43 | .29874 | .28119 | .01754 | 15/54 | [.1421, .3452] |
| 101 | 44 | .15507 | .24610 | .04318 | 13/54 | [.0929, .2902] |
| 102 | 42 | .13370 | .28669 | .02564 | 18/62 | [.1545, .3389] |
| 102 | 43 | .14652 | .25165 | 0 | 16/62 | [.1566, .3296] |
| 102 | 44 | .22601 | .22002 | .01282 | 15/62 | [.1111, .2833] |

For the new `source-boost8x-per-source-confirmation-v1` policy, both sources first activated at R5 in all six groups. Per-round denominators were `5/5/5/5/19/19/19/19`. The independently activating case with denominator 12 is covered by a synthetic unit test and was absent here. Mean paired exposure gains were +24.85 and +24.00 percentage points; the five-bank weight schedule and local class weights matched in each pair. DEV101 SBI and DEV102 HDFC used three extra exposed optimizer steps across eight rounds. Source banks processed 147–288 more presentations including repeats. Exposure alone is therefore not separable from all update-budget differences. Recipient target campaigns numbered 37 and 41. Bootstrap intervals are conditional on the fitted models and measured campaigns, with repeated seeds sharing those campaigns. Reused FedAvg had aggregate metrics only, so no new campaign bootstrap was constructed for that contrast.

Boosted multi-source recall declined versus FedAvg in DEV101/43 and DEV102/44. In DEV101/43 Axis emerging/known recall fell 5.26/5.00 points. In DEV102/44 ICICI emerging recall fell 13.33 points, with 21 fewer false positives; Axis gained 11.54 points alongside eight additional false positives, and Kotak AP fell .0084. HDFC source recall fell to zero versus 11.11% for FedAvg in DEV101/42 and DEV102 seeds 42–44. Full per-bank false-positive counts, mule-network results and pattern denominators are retained in the trace data. The synthetic population and oracle source assignment limit external interpretation.

### Frozen v1 BFV probe

One DEV101 multi-source seed-42 R8 update set was exercised in one fresh authorized slot. `[1,8,1,1,8]` produced denominator 19. Exact numerator digest, denominator, all 4,289 reconstructed binary32 words and all May scores matched. The custodian verified the verifier and recipient bindings and rejected repeated release. Remaining noise was 141 bits. Total serialized bank uploads 19,460,582 bytes. Probe runtime 2.16 s, included in 130.42 summed seconds for the 12 new arms. The v1 protocol and historical CKKS failure remain preserved. The signed roster exposes weights and thus source activation; inputs and role custody are trusted in-process.

## Candidate numerical and causal findings

The v2 architecture can be instantiated as a separate explicit `FedShieldMLP` configuration with 47 ordered inputs (34 continuous and 13 binary), hidden layers 64/32, dropout .15, 5,185 trainable weights and no buffers. Existing v1 files and defaults are unchanged. CPU weights-only loading, state names/shapes/dtypes, bitwise parameter round-trip and logits passed. Initial BCE **0.6688238978**, weighted BCE **14.9390020370**, one-step AdamW eval BCE **0.6541765928** matched the publisher to its `1e-6` absolute tolerance. The R1 scalers reconstructed exactly for 58,390 and 58,254 rows. The supplied v2 comparison used the same seed-42 checkpoint within each model version for all training seeds. The latter change local training randomness; the proposed matched comparison additionally uses seed-specific review manifests as in Stage 5A.

Recomputed all DEV101/102 bank train/May candidate features to the published `1e-12` tolerance. Dropping May preserved train features. Changing later whole-second input left the score features unchanged. The external non-depositor mutation check and ordinary HDFC batch/online case passed. Home-bank filtering uses the receiver account ownership map. No fraud or campaign fields enter feature computation. However, these tests verify the archive's simulated inputs, whose raw transaction schema lacks posting/availability timestamps and settlement status. Two reproduced counterexamples fail the actual decision-time requirement:

1. The depositor ledger builder filters a pooled transfer table by receiver home bank, without checking settlement status or posting time. A credit initiated before the decision and explicitly pending until afterward contributed `50` to the ten-minute inflow sum. The source input must be actual posted credits in each bank's own ledger. Sender-side initiation time is insufficient.
2. Batch scoring truncates timestamps to seconds and breaks ties by lexicographic transaction ID. An event at `09:00:00.900` with a smaller ID entered a decision at `09:00:00.200` in batch (`50` inflow), while the online wrapper used the full time filter and excluded it (`0`). No operational same-second ordering guarantee was supplied. No exact sender/credit timestamp ties of this kind were observed in the archived train/May data. That does not validate the implementation's tie rule.

The 14 fields and their decision dependencies are reviewed in the [conditional CPU contract](person3_cpu_v2_47_conditional_v1.md). Missing or unsettled bank ledger inputs can change model features. A value shaped like cold start needs an explicit contract for distinguishing confirmed absence from unavailable data.

### Candidate gates

| Approved gate | Stage 5B result |
|---|---|
| 1 AP improvement | Untested, no valid v2 runs |
| 2 known-pattern improvement | Untested |
| 3 group emerging recall floor | Untested |
| 4 group worst-bank recall floor | Untested |
| 5 per-run macro FPR cap | Untested |
| 6 group macro FPR increase cap | Untested |
| 7 positive exposure gain per group | Untested |
| 8 per-bank R4-to-R8 retention | Untested |
| 9 causality and observability | **Failed**, settlement and timestamp-order counterexamples |
| 10 exact BFV and CPU inference | Model-level CPU fixture passes. Online observability is blocked and BFV revalidation is gated. |

V2 packing would use `(5,185 + 1) × 16 = 82,976` slots, which gives **11 ciphertexts of 8,192 slots** with 7,136 padding slots. One ciphertext would accommodate 5,185 single residues, but exact weighted float32 values at the prescribed range require 16 signed limbs and an encrypted denominator. Existing v1 width, schema binding, serialized frame and verifier checks are fixed. A later compatible schema/packing version would need independent verification. No v2 ciphertext, runtime or communications measurement exists from Stage 5B.

### Test environment

The pinned environment could not resolve `jsonschema==4.26.0` from the available package index. Staged that version and the archived matching dependency versions in an ignored, test-only sidecar after verifying distribution RECORD hashes: attrs 26.1.0, jsonschema-specifications 2025.9.1, referencing 0.37.0 and rpds-py 2026.6.3. The Person 2 venv and both source checkouts stayed unchanged. The first Stage 4 test run hit missing replay fixtures. Reusing two hash-verified replay fixtures exposed two timeline mismatch failures with the tracked historical timeline. Binding the runtime test module to the pinned synchronized timeline and those replay fixtures resolved both. **43 tests passed**, two historical tests that read June were deselected, and two existing dependency deprecation warnings remained. The v2 causal reconstruction and fixture audits ran separately and record the failed operational cases as evidence.

**Recommendation C.** Retain v1 as the development candidate. Require a corrected, independently verified settled-credit and event-ordering contract with rebuilt development features before considering another v2 comparison. No final candidate has been authorized for holdout access.
