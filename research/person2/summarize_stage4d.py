"""Summarize Stage 4D frozen gates and descriptive training-seed results."""
import argparse
import json
from pathlib import Path
from statistics import mean, stdev

ARMS = ("fedavg_baseline", "fedavg_tuned")
RECIPIENTS = ("HDFC", "ICICI", "Kotak", "SBI")
LIMITS = dict(ap=-.005, emerging=-.02, known=-.02, worst=-.02, fpr=.001)


def rates(by_bank):
    rows = [by_bank[bank] for bank in RECIPIENTS]
    emerging = [m["emerging"]["recall_at_op"] for m in rows]
    found = sum(m["emerging"]["detected"] for m in rows)
    count = sum(m["emerging"]["count"] for m in rows)
    fp = sum(m["overall"]["fp"] for m in rows)
    tn = sum(m["overall"]["tn"] for m in rows)
    return dict(
        ap=mean(m["overall"]["average_precision"] for m in rows),
        emerging=mean(emerging), pooled_emerging=found / count, worst=min(emerging),
        known=mean(m["known"]["known_macro_recall"] for m in rows),
        fpr=mean(m["overall"]["fpr"] for m in rows), pooled_fpr=fp / (fp + tn),
    )


def gate(value, relation, limit):
    if relation == ">=":
        passed = value >= limit
    elif relation == "<=":
        passed = value <= limit
    elif relation == ">":
        passed = value > limit
    else:
        raise ValueError("Unknown gate comparison")
    return dict(observed=value, comparison=relation, required=limit, passed=passed)


def analyze_seed(d):
    sample, boosted = (d["arms"][a]["rounds"]["R8"]["canonical"] for a in ARMS)
    by_arm = {}
    for arm in ARMS:
        rounds = d["arms"][arm]["rounds"]
        result = rounds["R8"]
        legacy, canonical = rates(result["legacy"]), rates(result["canonical"])
        delta = {k: canonical[k] - legacy[k] for k in canonical}
        by_arm[arm] = dict(
            legacy=legacy, canonical=canonical, delta=delta,
            accepted={k: gate(delta[k], "<=" if k == "fpr" else ">=", v) for k, v in LIMITS.items()},
            max_parameter_difference=max(q["closed_loop"]["max_abs"] for q in rounds.values()),
            max_probability_difference=max(b["max_abs"] for q in rounds.values() for b in q["probabilities"].values()),
            disagreements={k: sum(b[k] for q in rounds.values() for b in q["late_may_disagreement"].values())
                           for k in ("canonical_own", "shared")},
        )
    base, best = rates(sample), rates(boosted)
    delta = {metric: best[metric] - base[metric] for metric in best}
    before = d["arms"]["fedavg_tuned"]["rounds"]["R4"]["canonical"]
    guardrails = dict(fpr=gate(best["fpr"], "<=", .02),
                      emerging_gain=gate(delta["emerging"], ">", 0),
                      forgetting={b: gate(boosted[b]["known"]["known_macro_recall"]
                                           - before[b]["known"]["known_macro_recall"], ">=", -.05)
                                  for b in RECIPIENTS})
    banks = {}
    for bank in boosted:
        record = {}
        for arm, data in zip(ARMS, (sample, boosted), strict=True):
            o, e, k = (data[bank][field] for field in ("overall", "emerging", "known"))
            record[arm] = dict(ap=o["average_precision"], fpr=o["fpr"],
                               atod=e["detected"], aton=e["count"], known=k["known_macro_recall"],
                               fp=o["fp"], tp=o["tp"])
        a, b = (record[arm] for arm in ARMS)
        record["negative_transfer"] = [m for m in ("ap", "known", "atod") if b[m] < a[m]]
        banks[bank] = record
    return dict(seconds=d["seconds"], arms=by_arm, comparator=guardrails, delta=delta,
                relative_ap_gain=delta["ap"] / base["ap"], banks=banks,
                confirmed_source_rows=[r["confirmed_source_rows"] for r in d["arms"]["fedavg_tuned"]["rounds"].values()])


def verification(root):
    trials = []
    for seed in (43, 44):
        folder = root / f"bfv_seed{seed}"
        protocol = json.loads((folder / "protocol.json").read_text())
        assert protocol["seed"] == seed and protocol["trials_per_arm"] == 4
        for arm in ARMS:
            for i in range(1, 5):
                path = folder / f"{arm}_trial{i:02d}.json"
                t = json.loads(path.read_text())
                assert (t["seed"], t["arm"], t["trial"]) == (seed, arm, i)
                trials.append(t)
    keys = {t["context_id"] for t in trials}
    assert len(keys) == 16
    rounds = [q for trial in trials for q in trial["rounds"].values()]
    assert len(rounds) == 128 and all(t["passed"] for t in trials)
    assert all(q["bitwise_model_words"] == 4289 and q["max_parameter_abs"] == 0 and
               not any(q["max_probability_abs_by_bank"].values()) and not any(q["decision_disagreements"].values()) and
               all(q[k] for k in ("numerator_exact", "denominator_exact", "aggregate_authorized",
                                   "recipient_authenticated", "repeated_release_rejected")) for q in rounds)
    timing = {k: mean(r[k] for r in rounds) for k in (
        "protocol_s", "round_s", "coordinator_auth_s", "coordinator_sum_s", "verifier_auth_s",
        "verifier_recompute_s", "custodian_auth_s", "decrypt_and_noise_s", "reconstruct_s", "replay_check_s",
        "bank_ciphertext_upload_bytes", "verifier_bank_copy_bytes", "aggregate_proposal_to_verifier_bytes",
        "aggregate_to_custodian_bytes", "global_download_float32_tensor_bytes",
    )}
    for k in ("train_s", "pack_s", "encrypt_serialize_s", "sign_s"):
        timing[k] = mean(sum(b[k] for b in r["train_encrypt_by_bank"].values()) for r in rounds)
    wire_keys = ("bank_ciphertext_upload_bytes", "verifier_bank_copy_bytes",
                 "aggregate_proposal_to_verifier_bytes", "aggregate_to_custodian_bytes",
                 "global_download_float32_tensor_bytes")
    return dict(trials=len(trials), rounds=len(rounds), mean_setup_seconds=mean(t["setup_s"] for t in trials),
                mean_context_distribution_bytes=mean(t["public_distribution_payload_bytes"] for t in trials),
                mean_round_costs=timing, modeled_wire_bytes=sum(timing[k] for k in wire_keys),
                minimum_noise_bits=min(r["remaining_noise_bits"] for r in rounds),
                peak_bytes=max((r["process_peak_working_set_bytes"] or 0) for r in rounds),
                runs=[dict(seed=t["seed"], arm=t["arm"], trial=t["trial"], seconds=t["seconds"],
                           minimum_noise_bits=min(r["remaining_noise_bits"] for r in t["rounds"].values()))
                      for t in trials],
                wall_seconds=sum(json.loads((root / f"bfv_seed{s}/summary.json").read_text())["seconds"]
                                 for s in (43, 44)))


def describe(items):
    return dict(mean=mean(items), sample_sd=stdev(items), minimum=min(items), maximum=max(items))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    earlier = args.root.parent / "person2_stage4b/canonical_seed42_verified.json"
    raw = {42: json.loads(earlier.read_text()), **{
        s: json.loads((args.root / f"plaintext_seed{s}.json").read_text()) for s in (43, 44)
    }}
    independent = {s: analyze_seed(raw[s]) for s in (43, 44)}
    canonical = {s: {a: rates(d["arms"][a]["rounds"]["R8"]["canonical"]) for a in ARMS}
                 for s, d in raw.items()}
    metrics = canonical[42][ARMS[0]]
    descriptive = {a: {k: describe([canonical[s][a][k] for s in raw]) for k in metrics} for a in ARMS}
    paired = {k: describe([canonical[s][ARMS[1]][k] - canonical[s][ARMS[0]][k] for s in raw]) for k in metrics}
    data = dict(independent=independent, canonical_by_seed=canonical, descriptive=descriptive,
                paired_differences=paired, secure=verification(args.root))
    with args.output.open("x") as handle:
        json.dump(data, handle, indent=2)


if __name__ == "__main__":
    main()
