"""Single-seed, local-only diagnosis of amplification after CKKS aggregation."""
import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

import ckks_aggregation as ckks
import stage2_flower as fl
from stage4_ckks import EncryptedExperiment
import validate_handoff as handoff


GATE = 1e-5
SUBSTANTIAL = 1e-6


def error(a, b):
    delta = np.asarray(b, dtype=np.float64) - a
    l2 = float(np.linalg.norm(delta))
    norm = np.linalg.norm(a.astype(np.float64))
    return dict(max_abs=float(np.max(np.abs(delta))), l2=l2,
                relative_l2=float(l2 / norm) if norm else None)


def replay(incoming, dataset, config, settings, seed, fixed_masks=None, fixed_gate=None):
    model = fl.FedShieldMLP(**config)
    model.set_parameters_vector(incoming)
    traces, masks, preactivations = [], [], {}
    relus = [(name, module) for name, module in model.named_modules()
             if isinstance(module, torch.nn.ReLU)]

    def observe(name):
        def hook(_, inputs, output):
            preactivations[name] = inputs[0].detach().numpy().copy()
        return hook

    def force(name):
        def hook(_, grad_input, grad_output):
            if fixed_gate is not None:
                index, layer, row, col = fixed_gate
                if index != len(traces) or layer != name:
                    return None
                gradient = grad_input[0].clone()
                value = grad_output[0][row, col] if fixed_masks[index][name][row, col] else 0
                gradient[row, col] = value
                return (gradient,)
            mask = torch.from_numpy(fixed_masks[len(traces)][name])
            return (grad_output[0] * mask,)
        return hook

    for name, module in relus:
        module.register_forward_hook(observe(name))
        if fixed_masks is not None:
            module.register_full_backward_hook(force(name))

    def step(current, opt, indices, loss, prox):
        params = tuple(current.parameters())
        def flat(tensors):
            return torch.cat([t.detach().flatten() for t in tensors]).numpy().copy()
        traces.append(dict(parameters=current.get_parameters_vector(),
                           gradients=flat([p.grad for p in params]),
                           first_moment=flat([opt.state[p]["exp_avg"] for p in params]),
                           second_moment=flat([opt.state[p]["exp_avg_sq"] for p in params]),
                           batch=hashlib.sha256(indices.numpy().tobytes()).hexdigest(),
                           loss=loss.item(), prox=prox.item(), activations=preactivations.copy()))
        masks.append({name: arr > 0 for name, arr in preactivations.items()})

    weight = fl.compute_pos_weight(dataset.y, max_weight=settings["max_pos_weight"])
    fl.ref.train_dataset_epochs_prox(
        model, dataset, weight, settings["local_epochs"], settings["lr"],
        settings["weight_decay"], settings["batch_size"], seed, settings["fedprox_mu"],
        step_observer=step,
    )
    return traces, masks


def compare(base, variant, incoming_error):
    assert len(base) == len(variant)
    steps = []
    for a, b in zip(base, variant, strict=True):
        assert a["batch"] == b["batch"], "Batch order changed"
        steps.append({
            "batch_sha256": a["batch"],
            "max_parameter_index": int(np.argmax(np.abs(b["parameters"].astype(float) - a["parameters"]))),
            **{k: error(a[k], b[k]) for k in ("parameters", "gradients", "first_moment", "second_moment")},
            "loss_difference": b["loss"] - a["loss"],
            "prox_difference": b["prox"] - a["prox"],
            "relu_gate_changes": {
                name: int(np.count_nonzero((values > 0) != (b["activations"][name] > 0)))
                for name, values in a["activations"].items()
            },
            "relu_flips": {
                name: [
                    [int(row), int(col), float(values[row, col]), float(b["activations"][name][row, col])]
                    for row, col in np.argwhere((values > 0) != (b["activations"][name] > 0))[:8]
                ] for name, values in a["activations"].items()
            },
        })
    end = steps[-1]["parameters"]
    return dict(input=incoming_error, output=end,
                amplification_l2=end["l2"] / incoming_error["l2"] if incoming_error["l2"] else None,
                first_substantial_step=next((i for i, s in enumerate(steps, 1)
                                             if s["parameters"]["max_abs"] > SUBSTANTIAL), None),
                steps=steps)


def grouped_errors(a, b, model):
    offset = 0
    groups = {}
    for name, parameter in model.named_parameters():
        end = offset + parameter.numel()
        groups[name] = error(a[offset:end], b[offset:end])
        offset = end
    return groups


def diagnose(output):
    started = perf_counter()
    root = handoff.ROOT
    def read(name):
        return json.loads((root / name).read_text())
    if errors := handoff.validate(root, read("data/versions/person2_sha256_827a261.json")):
        raise ValueError("\n".join(errors))
    cfg = read("configs/stage5_final_config.json")["fedavg_tuned"]
    manifest = read(f"{handoff.SCENARIO}/round_manifests_seed_42.json")
    checkpoint = str(root / handoff.HANDOFF / "initial_mlp_v1.pt")
    baseline = fl.FedShieldMLP.load_checkpoint(checkpoint)
    config = {k: baseline.get_config()[k] for k in ("input_dim", "hidden_dims", "dropout")}
    initial = baseline.get_parameters_vector()
    v2 = str(root / handoff.V2)
    banks, rounds = fl.ref.ALL_BANKS, fl.ref.ROUND_IDS
    prep = fl.ref.fit_federated_r1_preprocessor(v2, manifest)
    datasets = fl.ref.load_round_datasets(manifest, v2, prep)

    def trajectory(encrypted=None):
        out = {}
        def capture(rid, model, *_):
            out[rid] = model.get_parameters_vector()
        fl.run_flower(manifest, datasets, checkpoint, cfg, 42, rounds, capture, encrypted_backend=encrypted)
        return out

    plain = trajectory()
    trials = []
    selected = None
    for _ in range(4):
        backend = EncryptedExperiment(ckks.Packing(), banks)
        decrypted = trajectory(backend)
        stats = {rid: error(plain[rid], decrypted[rid]) for rid in rounds}
        trials.append(stats)
        failures = [i for i, rid in enumerate(rounds) if stats[rid]["max_abs"] > GATE]
        if failures and (selected is None or failures[0] < selected[0]):
            selected = failures[0], decrypted, len(trials)
    if selected is None or selected[0] == 0:
        output.write_text(json.dumps({"fresh_key_trials": trials}, indent=2))
        raise RuntimeError("No downstream gate failure to replay")

    failure, decrypted, trial_number = selected
    rid = rounds[failure]
    plain_input, enc_input = plain[rounds[failure - 1]], decrypted[rounds[failure - 1]]
    np.savez_compressed(output.with_suffix(".incoming.npz"), plain=plain_input, encrypted=enc_input)
    per_client = {}
    local_outputs = []
    for j, bank in enumerate(banks):
        dataset = datasets[rid, bank]
        seed = 42000 + (failure + 1) * 10 + j
        a, masks = replay(plain_input, dataset, config, cfg, seed)
        b, _ = replay(enc_input, dataset, config, cfg, seed)
        local_outputs.append(b[-1]["parameters"])
        per_client[bank] = compare(a, b, error(plain_input, enc_input))
        per_client[bank]["parameter_groups"] = grouped_errors(a[-1]["parameters"], b[-1]["parameters"], baseline)
    bank = min(banks, key=lambda b: per_client[b]["first_substantial_step"] or 100000)
    dataset = datasets[rid, bank]
    local_seed = 42000 + (failure + 1) * 10 + banks.index(bank)
    a, masks = replay(plain_input, dataset, config, cfg, local_seed)
    b, _ = replay(enc_input, dataset, config, cfg, local_seed)
    control, _ = replay(plain_input, dataset, config, cfg, local_seed)
    anchored, _ = replay(enc_input, dataset, config, cfg, local_seed, fixed_masks=masks)
    experiments = {
        "repeat_plain": compare(a, control, error(plain_input, plain_input)),
        "actual_decrypted": compare(a, b, error(plain_input, enc_input)),
        "decrypted_fixed_relu_backward_masks": compare(a, anchored, error(plain_input, enc_input)),
    }
    first = experiments["actual_decrypted"]["first_substantial_step"]
    if first is not None:
        flips = experiments["actual_decrypted"]["steps"][first - 1]["relu_flips"]
        gates = [(first - 1, name, row, col)
                 for name, entries in flips.items() for row, col, _, _ in entries]
        if len(gates) == 1:
            repaired, _ = replay(enc_input, dataset, config, cfg, local_seed,
                                 fixed_masks=masks, fixed_gate=gates[0])
            experiments["single_gate_intervention"] = compare(a, repaired, error(plain_input, enc_input))
    rng = np.random.default_rng(42)
    random_direction = rng.choice([-1.0, 1.0], size=len(initial))
    aligned = enc_input.astype(np.float64) - plain_input
    for label, direction in (("random", random_direction), ("aligned", aligned)):
        direction = direction / np.max(np.abs(direction))
        for eps in (1e-12, 1e-10, 1e-8, 1e-7, 1e-6, 1e-5):
            incoming = (plain_input.astype(np.float64) + eps * direction).astype(np.float32)
            trial, _ = replay(incoming, dataset, config, cfg, local_seed)
            experiments[f"{label}_{eps:g}"] = compare(a, trial, error(plain_input, incoming))

    weights = fl.ref.compute_round_weights(cfg["weighting_mode"], cfg["source_boost_factor"],
                                          manifest["rounds"][rid], [len(datasets[rid, b]) for b in banks])
    same_input_aggregate = np.sum([w * v.astype(float) for w, v in zip(weights, local_outputs, strict=True)], axis=0).astype(np.float32)
    stats = dict(seed=42, selected_trial=trial_number, round=rid, earliest_client=bank,
                 fresh_key_trials=trials, clients=per_client, replays=experiments,
                 incoming_groups=grouped_errors(plain_input, enc_input, baseline),
                 same_input_aggregation_only=error(same_input_aggregate, decrypted[rid]),
                 after_local_training_before_encryption=error(plain[rid], same_input_aggregate),
                 seconds=perf_counter()-started, torch_version=str(torch.__version__))
    output.write_text(json.dumps(stats, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    diagnose(args.output)
