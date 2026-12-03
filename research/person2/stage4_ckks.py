"""Encrypted versus plaintext comparison with fixed May decision thresholds."""
import argparse
import json
from pathlib import Path
from time import perf_counter, process_time

import numpy as np
import torch
from flwr.common import ndarrays_to_parameters, parameters_to_ndarrays

import ckks_aggregation as ckks
import stage2_flower as fl
import validate_handoff as handoff


class EncryptedExperiment:
    """Trusted in-process controller routing ciphertexts between logical roles."""

    def __init__(self, packing, banks):
        start = perf_counter()
        self.authority = ckks.DecryptionAuthority(packing)
        self.coordinator = self.authority.coordinator(banks)
        self.encryptors = {b: ckks.Encryptor(packing, self.coordinator.public_bytes) for b in banks}
        self.setup_s = perf_counter() - start
        self.bank_order = tuple(banks)
        self.trace = {}

    def finish(self, index, updates, incoming):
        payloads = dict(zip(self.bank_order, (
            tuple(arr.tobytes() for arr in parameters_to_ndarrays(update.parameters))
            for update in updates
        ), strict=True))
        start = perf_counter()
        aggregate = self.coordinator.aggregate(index, payloads)
        aggregate_s = perf_counter() - start
        start = perf_counter()
        vector = self.authority.decrypt(aggregate)
        decrypt_s = perf_counter() - start
        self.trace[index] = dict(
            client_encrypt_s={bank: update.metrics["encrypt_s"]
                              for bank, update in zip(self.bank_order, updates, strict=True)},
            coordinator_aggregate_s=aggregate_s, authority_decrypt_s=decrypt_s,
            encrypted_upload_serialized_bytes=sum(len(t) for u in updates for t in u.parameters.tensors),
            encrypted_upload_ciphertext_bytes=sum(len(c) for chunks in payloads.values() for c in chunks),
            authority_ciphertext_bytes=sum(map(len, aggregate.chunks)),
            global_download_serialized_bytes=len(self.bank_order) * len(ndarrays_to_parameters([incoming]).tensors[0]),
        )
        return vector.astype(np.float32)


def run(pilot, output, seed=42, arm_selection=None, gain_bits=0, matched_input=False):
    root = handoff.ROOT
    def read(name):
        return json.loads((root / name).read_text())
    if errors := handoff.validate(root, read("data/versions/person2_sha256_827a261.json")):
        raise ValueError("\n".join(errors))
    cfg = read("configs/stage5_final_config.json")
    manifest = read(f"{handoff.SCENARIO}/round_manifests_seed_{seed}.json")
    rounds = fl.ref.ROUND_IDS[:1] if pilot else fl.ref.ROUND_IDS
    v2 = str(root / handoff.V2)
    checkpoint = str(root / handoff.HANDOFF / "initial_mlp_v1.pt")
    prep = fl.ref.fit_federated_r1_preprocessor(v2, manifest)
    datasets = fl.ref.load_round_datasets(manifest, v2, prep, rounds=rounds)
    banks = fl.ref.ALL_BANKS
    scopes = fl.ref.prepare_scaled_scopes(prep, {
        bank: fl.load_bank_split(v2, bank, "val", include_test=False) for bank in banks
    })
    arms = {
        "both": ("fedavg_baseline", "fedavg_tuned"),
        "sample": ("fedavg_baseline",),
        "boosted": ("fedavg_tuned",),
    }[arm_selection or ("both" if pilot else "boosted")]
    results = {}
    for arm in arms:
        reference = {}
        def record(rid, model, clients, seconds, payload):
            pred = fl.scores(model, scopes)
            reference[rid] = (pred, model.get_parameters_vector(), seconds)
        start = perf_counter()
        cpu_start = process_time()
        fl.run_flower(manifest, datasets, checkpoint, cfg[arm], seed, rounds, record)
        plain_cpu_s = process_time() - cpu_start
        plain_s = perf_counter() - start
        backend = EncryptedExperiment(ckks.Packing(gain_bits=gain_bits), banks)
        traces = {}
        def compare(rid, model, clients, seconds, payload):
            pred = fl.scores(model, scopes)
            plain_pred, plain, plain_round_s = reference[rid]
            err = model.get_parameters_vector().astype(float) - plain
            absolute = float(np.max(np.abs(err)))
            relative = float(np.linalg.norm(err) / np.linalg.norm(plain))
            prob = max(float(np.max(np.abs(pred[b] - plain_pred[b]))) for b in banks)
            base = fl.metrics(plain_pred, scopes, cfg, "temporal")
            thresholds = {b: m["overall"]["threshold"] for b, m in base.items()}
            encrypted = fl.metrics(pred, scopes, cfg, "temporal", thresholds)
            decision_diff = {}
            max_disagreement_margin = 0.0
            for b in banks:
                late = scopes[b][2]["timestamp"].ge("2026-05-16").to_numpy()
                values = plain_pred[b][late]
                mismatched = (pred[b][late] >= thresholds[b]) != (values >= thresholds[b])
                decision_diff[b] = int(mismatched.sum())
                if decision_diff[b]:
                    max_disagreement_margin = max(
                        max_disagreement_margin,
                        float(np.max(np.abs(values[mismatched] - thresholds[b]))),
                    )
            fraction = sum(decision_diff.values()) / sum(m["overall"]["n_samples"] for m in base.values())
            passed = absolute <= 1e-5 and relative <= 1e-4 and prob <= 1e-4 and fraction <= 0.001
            traces[rid] = dict(max_parameter_error=absolute, relative_parameter_l2=relative,
                               max_probability_error=prob, disagreements=decision_diff,
                               disagreement_fraction=fraction, max_disagreement_margin=max_disagreement_margin,
                               plaintext=base, encrypted=encrypted,
                               plaintext_round_s=plain_round_s, encrypted_round_s=seconds, passed=passed,
                               **backend.trace[len(traces)+1])
            if not passed:
                output.write_text(json.dumps(results, indent=2))
                raise ArithmeticError(f"{arm} {rid}: encrypted parity gate failed")
        context_bytes = len(backend.coordinator.public_bytes)
        results[arm] = dict(seed=seed, encoding_gain_bits=gain_bits, matched_input=matched_input,
                            rounds=traces, plaintext_s=plain_s,
                            plaintext_cpu_s=plain_cpu_s, setup_s=backend.setup_s,
                            public_context_bytes=context_bytes,
                            context_distribution_bytes=context_bytes * (len(banks) + 1))
        start = perf_counter()
        cpu_start = process_time()
        # Diagnostic only: re-anchor each round to the plaintext model to
        # distinguish aggregation approximation from downstream training drift.
        inputs = None
        if matched_input:
            previous = fl.FedShieldMLP.load_checkpoint(checkpoint).get_parameters_vector()
            inputs = {}
            for rid in rounds:
                inputs[rid] = previous
                previous = reference[rid][1]
        fl.run_flower(manifest, datasets, checkpoint, cfg[arm], seed, rounds, compare,
                      encrypted_backend=backend, round_inputs=inputs)
        results[arm]["encrypted_cpu_s"] = process_time() - cpu_start
        results[arm]["encrypted_s"] = perf_counter() - start
        output.write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--seed", type=int, choices=(42, 43, 44), default=42)
    parser.add_argument("--arm", choices=("both", "sample", "boosted"))
    parser.add_argument("--gain-bits", type=int, choices=(0, 16, 24), default=0)
    parser.add_argument("--matched-input", action="store_true", help="Use plaintext round inputs for diagnosis")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    run(args.pilot, args.output, args.seed, args.arm, args.gain_bits, args.matched_input)
