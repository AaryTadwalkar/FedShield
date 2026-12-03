"""Seed-42 reconstruction audit. All oracle arithmetic is confined to this diagnostic."""
import argparse
from fractions import Fraction
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

import ckks_aggregation as ckks
from diagnose_ckks_feedback import error
import stage2_flower as fl
import validate_handoff as handoff

GATE = 1e-5
SEED = 42
EXPLORATORY_KEYS = 3
METHODS = (
    ("normalized", 0, False),
    ("normalized_gain24", 24, False),
    ("integer_weights_gain24", 24, True),
)


def float32_order(values):
    """Map finite binary32 values onto an integer lattice for ULP distances."""
    bits = np.asarray(values, dtype=np.float32).view(np.uint32).astype(np.int64)
    sign = 1 << 31
    magnitude = bits & (sign - 1)
    return np.where(bits & sign, sign - magnitude, sign + magnitude)


def ulp_profile(reference, approximate, boundary_reference=None):
    rounded = approximate.astype(np.float32)
    bits = reference.view(np.uint32)
    equal = bits == rounded.view(np.uint32)
    distances = abs(float32_order(reference) - float32_order(rounded))
    center = reference.astype(np.float64)
    lower = (center + np.nextafter(reference, np.float32(-np.inf)).astype(float)) / 2
    upper = (center + np.nextafter(reference, np.float32(np.inf)).astype(float)) / 2
    source = center if boundary_reference is None else boundary_reference
    margin = np.maximum(0, np.minimum(source - lower, upper - source))
    spacing = upper - lower
    return dict(
        **error(reference, rounded),
        bitwise_identical=int(equal.sum()),
        bitwise_fraction=float(equal.mean()),
        ulp_max=int(distances.max()),
        ulp_bins={
            "0": int((distances == 0).sum()),
            "1": int((distances == 1).sum()),
            "2_to_4": int(((distances >= 2) & (distances <= 4)).sum()),
            "5_to_16": int(((distances >= 5) & (distances <= 16)).sum()),
            "above_16": int((distances > 16).sum()),
        },
        float64_error=error(source, approximate),
        reference_on_midpoint=int((margin == 0).sum()),
        midpoint_mismatches=int(((margin == 0) & ~equal).sum()),
        within_1pct_ulp_mismatches=int(((margin <= .01 * spacing) & ~equal).sum()),
    )


def round_fraction(value):
    """Round a rational to binary32, resolving midpoint double-rounding explicitly."""
    center = np.float32(float(value))
    exact_center = Fraction(float(center))
    if exact_center == value:
        return center, False
    direction = np.float32(np.inf if value > exact_center else -np.inf)
    neighbor = np.nextafter(center, direction)
    midpoint = (exact_center + Fraction(float(neighbor))) / 2
    if value == midpoint:
        return (neighbor if int(center.view(np.uint32)) & 1 else center), True
    beyond = value > midpoint if value > exact_center else value < midpoint
    return (neighbor if beyond else center), False


def exact_policy(vectors, integers):
    total = int(sum(integers))
    rounded, ties = [], []
    for coordinate in zip(*vectors, strict=True):
        value = sum(Fraction(float(x)) * int(weight)
                    for x, weight in zip(coordinate, integers, strict=True)) / total
        cast, is_tie = round_fraction(value)
        rounded.append(cast)
        ties.append(is_tie)
    return np.asarray(rounded, dtype=np.float32), np.asarray(ties)


def private_sum(packing, banks):
    start = perf_counter()
    authority = ckks.DecryptionAuthority(packing)
    coordinator = authority.coordinator(banks)
    encryptor = ckks.Encryptor(packing, coordinator.public_bytes)
    setup = perf_counter() - start
    def evaluate(index, vectors, weights):
        start = perf_counter()
        encrypted = {bank: encryptor.encrypt(vector, weight)
                     for bank, vector, weight in zip(banks, vectors, weights, strict=True)}
        encrypt_s = perf_counter() - start
        start = perf_counter()
        aggregate = coordinator.aggregate(index, encrypted)
        aggregate_s = perf_counter() - start
        start = perf_counter()
        decoded = authority.decrypt(aggregate)
        decrypt_s = perf_counter() - start
        return decoded, dict(
            encrypt_s=encrypt_s, aggregate_s=aggregate_s, decrypt_s=decrypt_s,
            upload_bytes=sum(len(chunk) for update in encrypted.values() for chunk in update),
        )
    return evaluate, dict(setup_s=setup, public_context_bytes=len(coordinator.public_bytes))


def local_train(incoming, cfg, config, round_data, index, masks=False, *, seed=42):
    vectors = []
    gates = []
    for bank_index, data in enumerate(round_data):
        local_seed = seed * 1000 + 10 * index + bank_index
        if not masks:
            (vector,), _, _ = fl.BankClient(config, data, cfg).fit([incoming], {"seed": local_seed})
            vectors.append(vector)
            continue
        model = fl.FedShieldMLP(**config)
        model.set_parameters_vector(incoming)
        gate_values = []
        for module in model.modules():
            if isinstance(module, torch.nn.ReLU):
                module.register_forward_hook(
                    lambda _, inputs, output: gate_values.append(inputs[0].detach().numpy() > 0)
                )
        weight = fl.compute_pos_weight(data.y, max_weight=cfg["max_pos_weight"])
        fl.ref.train_dataset_epochs_prox(
            model, data, weight, cfg["local_epochs"], cfg["lr"], cfg["weight_decay"],
            cfg["batch_size"], local_seed, cfg["fedprox_mu"],
        )
        vectors.append(model.get_parameters_vector())
        gates.append(gate_values)
    return vectors, gates


def gate_differences(a, b):
    counts = [int(np.count_nonzero(left != right)) for left, right in zip(a, b, strict=True)]
    first = next((i for i, count in enumerate(counts) if count), None)
    return dict(count=sum(counts), first_step=first // 2 + 1 if first is not None else None,
                first_relu_layer=first % 2 + 1 if first is not None else None)


def floating_sum(vectors, weights):
    return np.sum([weight * vector.astype(float)
                   for weight, vector in zip(weights, vectors, strict=True)], axis=0)


def audit(output):
    started = perf_counter()
    root = handoff.ROOT
    def read(name):
        return json.loads((root / name).read_text())
    if errors := handoff.validate(root, read("data/versions/person2_sha256_827a261.json")):
        raise ValueError("\n".join(errors))
    folder = "data/versions/person2_stage4"
    archive = read(f"{folder}/feedback_diagnosis.json")
    archived = [
        dict(key_draw=i, first_failure=next((rid for rid, result in trial.items()
                                             if result["max_abs"] > GATE), None),
             r8_max=trial["R8"]["max_abs"], **{"rounds": trial})
        for i, trial in enumerate(archive["fresh_key_trials"], 1)
    ]
    worst = max(archived, key=lambda trial: trial["r8_max"])
    if worst["key_draw"] != archive["selected_trial"]:
        raise ValueError("Saved incoming pair is not from the worst archived draw")
    saved = np.load(root / folder / "feedback_diagnosis.incoming.npz", allow_pickle=False)
    plain_cfg = read("configs/stage5_final_config.json")
    cfg = plain_cfg["fedavg_tuned"]
    manifest = read(f"{handoff.SCENARIO}/round_manifests_seed_42.json")
    checkpoint = str(root / handoff.HANDOFF / "initial_mlp_v1.pt")
    model = fl.FedShieldMLP.load_checkpoint(checkpoint)
    config = {k: model.get_config()[k] for k in ("input_dim", "hidden_dims", "dropout")}
    initial = model.get_parameters_vector()
    v2 = str(root / handoff.V2)
    banks = fl.ref.ALL_BANKS
    prep = fl.ref.fit_federated_r1_preprocessor(v2, manifest)
    datasets = fl.ref.load_round_datasets(manifest, v2, prep)
    scopes = fl.ref.prepare_scaled_scopes(prep, {
        bank: fl.load_bank_split(v2, bank, "val", include_test=False) for bank in banks
    })
    contexts = {}
    for name, gain, raw in METHODS:
        contexts[name] = [private_sum(ckks.Packing(gain_bits=gain), banks) for _ in range(EXPLORATORY_KEYS)]

    plain, rational = initial, initial.copy()
    counterfactual = None
    reports = []
    for index, rid in enumerate(fl.ref.ROUND_IDS, 1):
        round_data = [datasets[rid, bank] for bank in banks]
        weights = fl.ref.compute_round_weights(cfg["weighting_mode"], cfg["source_boost_factor"],
                                               manifest["rounds"][rid], [])
        integers = [8 if weight > .5 else 1 for weight in weights]
        vectors, reference_gates = local_train(plain, cfg, config, round_data, index, masks=True)
        total = floating_sum(vectors, weights)
        reference = total.astype(np.float32)
        exact, ties = exact_policy(vectors, integers)
        lattice_bits = max(float(v).as_integer_ratio()[1].bit_length() - 1
                           for vector in vectors for v in vector)
        max_abs_limb_sum = max(
            sum(abs(int(weight) * int(float(v) * 2**lattice_bits))
                for weight, v in zip(integers, coordinate, strict=True))
            for coordinate in zip(*vectors, strict=True)
        )
        entry = dict(round=rid, integer_weights=integers,
                     lossless_fraction_bits=lattice_bits, max_abs_lattice_sum_bound=max_abs_limb_sum,
                     rational=ulp_profile(reference, exact, total),
                     rational_true_midpoints=int(ties.sum()),
                     rational_tie_mismatches=int((ties & (reference.view(np.uint32) != exact.view(np.uint32))).sum()),
                     matched={})

        # Fixed probes exercise training following the archived jump and
        # following the last aggregate that feeds another local round.
        probe = index in (1, 7)
        if probe:
            next_round = fl.ref.ROUND_IDS[index]
            next_data = [datasets[next_round, bank] for bank in banks]
            next_ref, next_gates = local_train(reference, cfg, config, next_data, index + 1, masks=True)
        for name, _, raw in METHODS:
            actual_weights = integers if raw else weights
            preweighted_sum = floating_sum(vectors, actual_weights)
            ideal_decode = preweighted_sum / sum(actual_weights)
            entry["matched"][name] = []
            for draw, (aggregate, setup) in enumerate(contexts[name], 1):
                decoded, timing = aggregate(index, vectors, actual_weights)
                measurement = dict(
                    key_draw=draw, **setup, **timing,
                    **ulp_profile(reference, decoded, total),
                    quotient_only=ulp_profile(reference, ideal_decode, total),
                    ckks_error_vs_ideal_quotient=error(ideal_decode, decoded),
                )
                if probe:
                    other_vectors, other_masks = local_train(
                        decoded.astype(np.float32), cfg, config, next_data, index + 1, masks=True
                    )
                    measurement["next_round_probe"] = {
                        bank: dict(**gate_differences(ga, gb), **error(a, b))
                        for bank, ga, gb, a, b in zip(
                            banks, next_gates, other_masks, next_ref, other_vectors, strict=True
                        )
                    }
                entry["matched"][name].append(measurement)
        if np.array_equal(rational, plain):
            rational = exact
            rational_gates = {bank: dict(count=0, first_step=None, first_relu_layer=None) for bank in banks}
        else:
            alternate, alt_gates = local_train(rational, cfg, config, round_data, index, masks=True)
            rational, _ = exact_policy(alternate, integers)
            rational_gates = {bank: gate_differences(a, b)
                              for bank, a, b in zip(banks, reference_gates, alt_gates, strict=True)}
        entry["rational_closed_loop"] = dict(**ulp_profile(reference, rational), gates=rational_gates)
        if rid == archive["round"]:
            np.testing.assert_array_equal(plain, saved["plain"])
            counterfactual = saved["encrypted"]
        if counterfactual is not None:
            incoming = error(plain, counterfactual)
            other, other_gates = local_train(counterfactual, cfg, config, round_data, index, masks=True)
            counterfactual = floating_sum(other, weights).astype(np.float32)
            entry["worst_draw_replay"] = dict(
                incoming=incoming, **ulp_profile(reference, counterfactual),
                gates={bank: gate_differences(a, b)
                       for bank, a, b in zip(banks, reference_gates, other_gates, strict=True)},
                client_errors={bank: error(a, b) for bank, a, b in zip(banks, vectors, other, strict=True)},
            )
        reports.append(entry)
        plain = reference

    def evaluate(vector, thresholds=None):
        model.set_parameters_vector(vector)
        return fl.metrics(fl.scores(model, scopes), scopes, plain_cfg, "temporal", thresholds)
    plain_metrics = evaluate(plain)
    thresholds = {b: row["overall"]["threshold"] for b, row in plain_metrics.items()}
    payload = dict(seed=SEED, archived=archived, rounds=reports,
                   r8_plain=plain_metrics, r8_rational=evaluate(rational, thresholds),
                   r8_worst_replay=evaluate(counterfactual, thresholds),
                   seconds=perf_counter() - started)
    output.write_text(json.dumps(payload, indent=2))
    saved.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    audit(args.output)
