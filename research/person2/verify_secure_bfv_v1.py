"""Seed-specific signed-limb BFV development verification with fresh keys."""

import argparse
import ctypes
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from flwr.common import ndarrays_to_parameters

import canonical_aggregation_v1 as canonical
import secure_bfv_v1 as secure
from ckks_reconstruction_audit import local_train
import stage2_flower as fl
import validate_handoff as handoff


TRIALS = 8
SEED = 42
ARMS = ("fedavg_baseline", "fedavg_tuned")


def peak_working_set():
    if os.name != "nt":
        return None
    class Counters(ctypes.Structure):
        _fields_ = [("size", ctypes.c_ulong), ("faults", ctypes.c_ulong)] + [
            (key, ctypes.c_size_t) for key in ("peak", "working", "peak_paged", "paged",
                                               "peak_nonpaged", "nonpaged", "page", "peak_page")
        ]
    kernel = ctypes.WinDLL("kernel32")
    kernel.GetCurrentProcess.restype = ctypes.c_void_p
    get_memory = ctypes.WinDLL("psapi").GetProcessMemoryInfo
    get_memory.argtypes = (ctypes.c_void_p, ctypes.POINTER(Counters), ctypes.c_ulong)
    result = Counters()
    result.size = ctypes.sizeof(result)
    if not get_memory(kernel.GetCurrentProcess(), ctypes.byref(result), result.size):
        return None
    return result.peak


class ResearchBank:
    """Local trainer and BFV sender. No plaintext model update leaves this object."""

    def __init__(self, client, config, datasets, settings):
        self.client = client
        self.trainers = {index: fl.BankClient(config, data, settings)
                         for index, data in enumerate(datasets, 1)}

    def train_and_submit(self, spec, incoming, weight, seed):
        start = perf_counter()
        (vector,), _, _ = self.trainers[spec.index].fit([incoming], {"seed": seed})
        train_s = perf_counter() - start
        submission, timing = self.client.seal(spec, vector, weight)
        return submission, dict(train_s=train_s, **timing)


def write_new(path, value):
    with path.open("x") as stream:
        json.dump(value, stream, indent=2)


def run(output, pilot, seed=SEED, reference_path=None):
    wall = perf_counter()
    output.mkdir(parents=True, exist_ok=False)
    root = handoff.ROOT
    def read(name):
        return json.loads((root / name).read_text())
    if errors := handoff.validate(root, read("data/versions/person2_sha256_827a261.json")):
        raise ValueError("\n".join(errors))
    cfg = read("configs/stage5_final_config.json")
    contract = read("configs/model_contract_v1.json")
    schema = secure.sha256(secure.frame(contract)).hexdigest()
    manifest = read(f"{handoff.SCENARIO}/round_manifests_seed_{seed}.json")
    if seed != SEED and reference_path is None:
        raise ValueError("Independent verification requires a matching plaintext artifact")
    archived = read(reference_path or "data/versions/person2_stage4b/canonical_seed42_verified.json")
    if archived["seed"] != seed or archived["version"] != canonical.VERSION:
        raise ValueError("Plaintext artifact seed or canonical version mismatch")
    model = fl.FedShieldMLP.load_checkpoint(root / handoff.HANDOFF / "initial_mlp_v1.pt")
    initial = model.get_parameters_vector()
    model_config = {k: model.get_config()[k] for k in ("input_dim", "hidden_dims", "dropout")}
    v2 = str(root / handoff.V2)
    banks = fl.ref.ALL_BANKS
    rounds = fl.ref.ROUND_IDS[:1] if pilot else fl.ref.ROUND_IDS
    trials = 1 if pilot else (TRIALS if seed == SEED else 4)
    prep = fl.ref.fit_federated_r1_preprocessor(v2, manifest)
    datasets = fl.ref.load_round_datasets(manifest, v2, prep, rounds=rounds)
    scopes = fl.ref.prepare_scaled_scopes(prep, {
        bank: fl.load_bank_split(v2, bank, "val", include_test=False) for bank in banks
    })
    def score(vector):
        model.set_parameters_vector(vector)
        return fl.scores(model, scopes)

    write_new(output / "protocol.json", dict(
        version=secure.VERSION, recipient_authentication="pinned-ed25519", canonical=canonical.VERSION, seed=seed, schema=schema,
        reference_sha256=secure.sha256((root / (reference_path or "data/versions/person2_stage4b/canonical_seed42_verified.json")).read_bytes()).hexdigest(),
        trials_per_arm=trials, pilot=pilot, rounds=rounds, banks=banks,
        torch_version=str(torch.__version__), tenseal_version=secure.ts.__version__,
        deterministic_torch=torch.are_deterministic_algorithms_enabled(), torch_threads=torch.get_num_threads(),
    ))
    seen_contexts = set()
    statuses = {}
    for arm in ARMS:
        settings = cfg[arm]
        plain = initial
        reference = {}
        schedule = []
        for i, rid in enumerate(rounds, 1):
            round_data = [datasets[rid, bank] for bank in banks]
            weights = canonical.raw_policy(settings["weighting_mode"], manifest["rounds"][rid],
                                           [len(ds) for ds in round_data], banks, cfg["source_bank"])
            schedule.append(weights)
            updates, _ = local_train(plain, settings, model_config, round_data, i, seed=seed)
            integer_updates = [canonical.weighted_contribution(v, w)[0] for v, w in zip(updates, weights, strict=True)]
            numerators = [sum(position) for position in zip(*integer_updates, strict=True)]
            plain = canonical.aggregate(updates, weights)
            predictions = score(plain)
            metrics = fl.metrics(predictions, scopes, cfg, "temporal")
            fl.assert_metric_parity(metrics, archived["arms"][arm]["rounds"][rid]["canonical"])
            reference[rid] = (plain, secure.numerator_digest(numerators, sum(weights)), predictions, metrics)

        statuses[arm] = []
        for trial in range(1, trials + 1):
            started = perf_counter()
            specs, custodian, coordinator, verifier, clients, recipient = secure.provision(banks, arm, schema, schedule)
            trainers = {b: ResearchBank(clients[b], model_config, [datasets[rid, b] for rid in rounds], settings)
                        for b in banks}
            setup_s = perf_counter() - started
            if custodian.context_id in seen_contexts:
                raise RuntimeError("Verification did not generate an independent fresh context")
            seen_contexts.add(custodian.context_id)
            trial_path = output / f"{arm}_trial{trial:02d}.json"
            report = dict(seed=seed, arm=arm, trial=trial, context_id=custodian.context_id, setup_s=setup_s,
                          public_context_bytes=len(custodian.public),
                          public_distribution_payload_bytes=7 * len(custodian.public), rounds={})
            global_model = initial.copy()
            try:
                for spec, rid in zip(specs, rounds, strict=True):
                    phase = "client_training_and_encryption"
                    start = perf_counter()
                    submissions = []
                    by_bank = {}
                    for j, (bank, weight) in enumerate(spec.roster):
                        submission, times = trainers[bank].train_and_submit(
                            spec, global_model, weight, seed * 1000 + spec.index * 10 + j
                        )
                        submissions.append(submission)
                        by_bank[bank] = times
                    # Independent verifier and coordinator consume sender-authenticated
                    # submissions in this trusted local transport fixture.
                    phase = "coordinator_aggregation"
                    aggregate, coord_times = coordinator.aggregate(spec, submissions)
                    phase = "independent_verification"
                    approval, verify_times = verifier.approve(spec, submissions, aggregate)
                    phase = "custodian_authorization_and_reconstruction"
                    delivery = recipient.request(approval)
                    release = custodian.release(aggregate, approval, delivery)
                    phase = "one_time_release_check"
                    replay_start = perf_counter()
                    try:
                        custodian.release(aggregate, approval, delivery)
                    except ValueError as exc:
                        if str(exc) != "Custodian rejected unauthorized or repeated round":
                            raise
                    else:
                        raise RuntimeError("Custodian allowed a repeated release")
                    replay_check_s = perf_counter() - replay_start
                    phase = "canonical_comparison"
                    global_model = release.model
                    protocol_s = perf_counter() - start
                    expected, ref_hash, ref_prob, ref_metrics = reference[rid]
                    scores = score(global_model)
                    thresholds = {b: m["overall"]["threshold"] for b, m in ref_metrics.items()}
                    encrypted_metrics = fl.metrics(scores, scopes, cfg, "temporal", thresholds)
                    differences = {}
                    max_probability = {}
                    for b in banks:
                        late = scopes[b][2]["timestamp"].ge("2026-05-16").to_numpy()
                        differences[b] = int(np.count_nonzero(
                            (scores[b][late] >= thresholds[b]) != (ref_prob[b][late] >= thresholds[b])
                        ))
                        max_probability[b] = float(np.max(np.abs(scores[b] - ref_prob[b])))
                    bitwise = int(np.count_nonzero(global_model.view(np.uint32) == expected.view(np.uint32)))
                    cbytes = sum(len(ct) for s in submissions for ct in s.chunks)
                    abytes = sum(map(len, aggregate))
                    report["rounds"][rid] = dict(
                        aggregate_authorized=True, recipient_authenticated=True,
                        repeated_release_rejected=True, replay_check_s=replay_check_s,
                        numerator_exact=release.numerator_hash == ref_hash,
                        denominator_exact=release.denominator == spec.denominator, denominator=release.denominator,
                        bitwise_model_words=bitwise,
                        max_parameter_abs=float(np.max(np.abs(global_model.astype(float) - expected))),
                        max_probability_abs_by_bank=max_probability,
                        decision_disagreements=differences, canonical_metrics=ref_metrics,
                        encrypted_metrics=encrypted_metrics, remaining_noise_bits=release.noise_bits,
                        train_encrypt_by_bank=by_bank, protocol_s=protocol_s,
                        round_s=perf_counter() - start, **coord_times, **verify_times, **release.seconds,
                        bank_ciphertext_upload_bytes=cbytes, verifier_bank_copy_bytes=cbytes,
                        aggregate_proposal_to_verifier_bytes=abytes, aggregate_to_custodian_bytes=abytes,
                        global_download_float32_tensor_bytes=5 * len(ndarrays_to_parameters([global_model]).tensors[0]),
                        process_peak_working_set_bytes=peak_working_set(),
                    )
                    result = report["rounds"][rid]
                    if (not result["numerator_exact"] or not result["denominator_exact"]
                            or bitwise != secure.PARAMETERS or any(max_probability.values())
                            or any(differences.values())):
                        raise ArithmeticError(f"Canonical parity failed for {arm}, trial {trial}, {rid}")
                    fl.assert_metric_parity(encrypted_metrics, ref_metrics)
                report["passed"] = True
            except Exception as exc:
                report["passed"] = False
                report["failure"] = dict(round=rid, phase=phase, error=f"{type(exc).__name__}: {exc}")
                raise
            finally:
                report["seconds"] = perf_counter() - started
                write_new(trial_path, report)
                statuses[arm].append(report["passed"])
            print(f"{arm} key {trial}: {len(report['rounds'])} exact rounds", flush=True)
    write_new(output / "summary.json", dict(seconds=perf_counter() - wall, statuses=statuses,
                                         process_peak_working_set_bytes=peak_working_set()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--seed", type=int, choices=(42, 43, 44), default=SEED)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    run(args.output, args.pilot, args.seed, args.reference)
