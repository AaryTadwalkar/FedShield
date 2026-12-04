"""Deterministic in-process Flower experiment, restricted to train and May."""
import argparse
import json
import math
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from flwr.client import NumPyClient
from flwr.common import Code, FitIns, FitRes, Status, ndarrays_to_parameters, parameters_to_ndarrays
from flwr.server.strategy import FedAvg

import validate_handoff as handoff
from src.fraud_ml.data.splits import load_bank_split
from src.fraud_ml.data.torch_loaders import BankTransactionDataset, compute_pos_weight
from src.fraud_ml.evaluation.emerging_metrics import evaluate_scope_with_patterns
from src.fraud_ml.evaluation.metrics import select_threshold_for_max_fpr
from src.fraud_ml.experiments import fl_helpers as ref
from src.fraud_ml.models.mlp import FedShieldMLP


class BankClient(NumPyClient):
    def __init__(self, model_config, dataset, settings, *, local_weight=None, budget=None, replay_indices=None, encryptor=None):
        self.model_config = model_config
        self.dataset = dataset
        self.settings = settings
        self.local_weight = local_weight
        self.budget = budget
        self.replay_indices = replay_indices
        self.encryptor = encryptor

    def fit(self, parameters, config):
        model = FedShieldMLP(**self.model_config)
        model.set_parameters_vector(parameters[0])
        cfg = self.settings
        weight = compute_pos_weight(self.dataset.y, max_weight=cfg["max_pos_weight"])
        batches = math.ceil(len(self.dataset) / cfg["batch_size"])
        cap = None
        if self.budget is not None:
            cap, weight = self.budget
            batches = min(batches, cap)
        weight_multiplier = self.local_weight
        if callable(weight_multiplier):
            model.eval()
            with torch.no_grad():
                weight_multiplier = weight_multiplier(model, self.dataset)
        ref.train_dataset_epochs_prox(
            model, self.dataset, weight, cfg["local_epochs"], cfg["lr"],
            cfg["weight_decay"], cfg["batch_size"], config["seed"], cfg["fedprox_mu"],
            max_batches=cap, focal_gamma=cfg.get("focal_gamma", 0.0),
            replay_indices=self.replay_indices,
        )
        vector = model.get_parameters_vector()
        fit_metrics = {
            "pos_weight": weight,
            "steps": cfg["local_epochs"] * batches,
            "examples_processed": cfg["local_epochs"] * min(len(self.dataset), batches * cfg["batch_size"]),
        }

        if self.replay_indices is not None:
            processed = min(len(self.dataset), batches * cfg["batch_size"])
            full, remainder = divmod(processed, cfg["batch_size"])
            capacity = full * (cfg["batch_size"] // 16) + remainder // 16
            fit_metrics["replay_replacements"] = cfg["local_epochs"] * min(capacity, len(self.replay_indices))
        if self.encryptor is not None:
            start = perf_counter()
            encrypted = self.encryptor.encrypt(
                vector, len(self.dataset) if weight_multiplier is None else weight_multiplier
            )
            arrays = [np.frombuffer(chunk, dtype=np.uint8) for chunk in encrypted]
            return arrays, 1, {"encrypt_s": perf_counter() - start}
        if weight_multiplier is not None:
            # This payload is the future encrypted aggregation boundary.
            return [vector.astype(np.float64) * weight_multiplier, np.array([weight_multiplier])], len(self.dataset), fit_metrics
        return [vector], len(self.dataset), fit_metrics


class FixedWeightFedAvg(FedAvg):
    """Flower strategy for explicit weights, using the reference arithmetic order."""

    def __init__(self, weights):
        super().__init__(accept_failures=False)
        self.weights = weights

    def aggregate_fit(self, server_round, results, failures):
        if failures or len(results) != len(self.weights):
            return None, {}
        terms = [
            weight * parameters_to_ndarrays(result.parameters)[0].astype(np.float64)
            for weight, (_, result) in zip(self.weights, results, strict=True)
        ]
        return ndarrays_to_parameters([np.sum(terms, axis=0)]), {}


def aggregate(strategy, round_number, updates, weights=None):
    # The local driver calls the public strategy directly. These strategies
    # do not consume a network transport proxy during aggregation.
    if weights is not None:
        strategy = FixedWeightFedAvg(weights)
    results = [
        (None, FitRes(Status(Code.OK, ""), ndarrays_to_parameters(
            [arrays[0].astype(np.float64)]
        ), count, {}))
        for arrays, count, _ in updates
    ]
    packed, _ = strategy.aggregate_fit(round_number, results, [])
    if packed is None:
        raise RuntimeError("Flower aggregation failed")
    return parameters_to_ndarrays(packed)[0].astype(np.float32)


def aggregate_contributions(arrays):
    numerators, weights = zip(*arrays, strict=True)
    denominator = np.sum(weights)
    if not np.isfinite(denominator) or denominator <= 0:
        raise ValueError("Invalid aggregate weight")
    vector = (np.sum(numerators, axis=0) / denominator).astype(np.float32)
    return vector, [float(weight[0] / denominator) for weight in weights]



def run_flower(manifest, datasets, checkpoint, cfg, seed, rounds, capture, withheld=None, local_weights=None, budgets=None, replay_indices=None, encrypted_backend=None, round_inputs=None):
    model = FedShieldMLP.load_checkpoint(checkpoint)
    config = model.get_config()
    model_config = {k: config[k] for k in ("input_dim", "hidden_dims", "dropout")}
    strategy = FedAvg(inplace=False, accept_failures=False, fit_metrics_aggregation_fn=lambda _: {})
    for i, rid in enumerate(rounds, 1):
        start = perf_counter()
        incoming = model.get_parameters_vector() if round_inputs is None else round_inputs[rid]
        updates = []
        mode = cfg["weighting_mode"]
        policy_weights = None
        if encrypted_backend is not None and local_weights is None and mode != "sample":
            policy_weights = ref.compute_round_weights(
                mode, cfg["source_boost_factor"], manifest["rounds"][rid], []
            )
        for j, bank in enumerate(ref.ALL_BANKS):
            dataset = datasets[(rid, bank)]
            if withheld is not None and bank == "Axis":
                dataset = withheld[rid]
            key = (rid, bank)
            client = BankClient(
                model_config, dataset, cfg,
                local_weight=(local_weights[key] if local_weights is not None else
                              None if policy_weights is None else policy_weights[j]),
                budget=None if budgets is None else budgets.get(key),
                replay_indices=None if replay_indices is None else replay_indices[key],
                encryptor=None if encrypted_backend is None else encrypted_backend.encryptors[bank],
            )
            updates.append(client.to_client().fit(
                FitIns(ndarrays_to_parameters([incoming]), {"seed": seed * 1000 + i * 10 + j})
            ))
        if encrypted_backend is not None:
            vector = encrypted_backend.finish(i, updates, incoming)
            model.set_parameters_vector(vector)
            capture(rid, model, {}, perf_counter() - start, incoming.nbytes * len(updates))
            continue
        unpacked = [(parameters_to_ndarrays(u.parameters), u.num_examples, u.metrics) for u in updates]
        counts = [n for _, n, _ in unpacked]
        mode = cfg["weighting_mode"]
        if local_weights is None:
            weights = ref.compute_round_weights(mode, cfg["source_boost_factor"], manifest["rounds"][rid], counts)
            vector = aggregate(strategy, i, unpacked, None if mode == "sample" else weights)
        else:
            vector, weights = aggregate_contributions([arrays for arrays, _, _ in unpacked])
        model.set_parameters_vector(vector)
        client = {
            bank: dict(metrics, n_samples=n, aggregation_weight=w)
            for bank, (_, n, metrics), w in zip(ref.ALL_BANKS, unpacked, weights, strict=True)
        }
        capture(rid, model, client, perf_counter() - start, incoming.nbytes * len(updates))


def scores(model, scopes):
    model.eval()
    with torch.no_grad():
        return {bank: torch.sigmoid(model(x)).flatten().numpy().astype(float) for bank, (x, _, _) in scopes.items()}


def metrics(predictions, scopes, config, policy="reference", thresholds=None):
    output = {}
    for bank, pred in predictions.items():
        _, y, meta = scopes[bank]
        if policy == "reference":
            calibration = evaluation = np.ones(len(y), dtype=bool)
        else:
            calibration = meta["timestamp"].lt("2026-05-16").to_numpy()
            evaluation = ~calibration
        threshold = thresholds[bank] if thresholds is not None else select_threshold_for_max_fpr(y[calibration], pred[calibration], max_fpr=0.02)["threshold"]
        output[bank] = evaluate_scope_with_patterns(
            y[evaluation], pred[evaluation], meta.loc[evaluation],
            threshold=threshold, target_pattern=config["target_pattern"], known_patterns=config["known_patterns"],
        )
    return output


def assert_metric_parity(observed, expected):
    if isinstance(expected, dict):
        assert observed.keys() == expected.keys()
        for key, value in expected.items():
            assert_metric_parity(observed[key], value)
    elif isinstance(expected, float):
        np.testing.assert_allclose(observed, expected, rtol=0, atol=1e-6)
    else:
        assert observed == expected



def execute(seed, pilot, root):
    read = lambda name: json.loads((root / name).read_text())
    cfg = read("configs/stage5_final_config.json")
    manifest = read(f"{handoff.SCENARIO}/round_manifests_seed_{seed}.json")
    rounds = ref.ROUND_IDS[:1] if pilot else ref.ROUND_IDS
    v2 = str(root / handoff.V2)
    checkpoint = str(root / handoff.HANDOFF / "initial_mlp_v1.pt")
    prep = ref.fit_federated_r1_preprocessor(v2, manifest)
    datasets = ref.load_round_datasets(manifest, v2, prep, rounds=rounds)
    scopes = ref.prepare_scaled_scopes(prep, {b: load_bank_split(v2, b, "val", include_test=False) for b in ref.ALL_BANKS})
    withheld = {}
    for rid in rounds:
        _, _, meta = ref.load_round_bank_split(manifest, v2, "Axis", rid)
        keep = meta["fraud_type"].ne(cfg["target_pattern"]).to_numpy(copy=True)
        original = datasets[rid, "Axis"]
        withheld[rid] = BankTransactionDataset(original.X[keep], original.y[keep])
    result = {}
    for arm in ("fedavg_baseline", "fedavg_tuned"):
        settings = cfg[arm]
        expected = {}
        if seed == 42:
            def record(rid, _, model, clients):
                expected[rid] = (model.get_parameters_vector(), scores(model, scopes), clients)
            ref.run_fedprox_fl_rounds(manifest, datasets, checkpoint, settings, seed, rounds=rounds, round_callback=record)

        def run(control):
            trace = {}
            def capture(rid, model, clients, seconds, bytes_per_direction):
                pred = scores(model, scopes)
                parity = None
                if not control and rid in expected:
                    vector, reference, reference_clients = expected[rid]
                    parameter_error = float(np.max(np.abs(vector - model.get_parameters_vector())))
                    probability_error = max(float(np.max(np.abs(reference[b] - pred[b]))) for b in pred)
                    for bank, client in clients.items():
                        assert client["n_samples"] == reference_clients[bank]["n_samples"]
                        assert abs(client["aggregation_weight"] - reference_clients[bank]["aggregation_weight"]) <= 5.1e-7
                    assert parameter_error <= 1e-6 and probability_error <= 1e-6, (arm, rid, parameter_error, probability_error)
                    observed = metrics(pred, scopes, cfg)
                    baseline = metrics(reference, scopes, cfg)
                    try:
                        assert_metric_parity(observed, baseline)
                    except AssertionError as exc:
                        raise AssertionError(f"{arm} {rid} metric parity failed") from exc
                    parity = {"parameter_max_error": parameter_error, "prediction_max_error": probability_error}
                thresholds = None
                if control:
                    thresholds = {b: m["overall"]["threshold"] for b, m in result[arm][rid]["frozen"].items()}
                trace[rid] = dict(clients=clients, seconds=seconds, bytes_per_direction=bytes_per_direction,
                                  parity=parity, reference=metrics(pred, scopes, cfg), frozen=metrics(pred, scopes, cfg, "temporal", thresholds))
            run_flower(manifest, datasets, checkpoint, settings, seed, rounds, capture, withheld if control else None)
            return trace
        result[arm] = run(False)
        if arm == "fedavg_tuned" and not pilot:
            result["withheld"] = run(True)
            for rid in rounds:
                for bank in ref.ALL_BANKS:
                    exposed = result[arm][rid]["clients"][bank]
                    held = result["withheld"][rid]["clients"][bank]
                    assert exposed["aggregation_weight"] == held["aggregation_weight"]
                    assert result[arm][rid]["frozen"][bank]["overall"]["threshold"] == (
                        result["withheld"][rid]["frozen"][bank]["overall"]["threshold"]
                    )
                    assert exposed["n_samples"] - held["n_samples"] == (
                        manifest["rounds"][rid]["banks"][bank]["emerging_ato_rows"] if bank == "Axis" else 0
                    )
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, choices=(42, 43, 44), default=42)
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = handoff.ROOT
    registry = json.loads((root / "data/versions/person2_sha256_827a261.json").read_text())
    if errors := handoff.validate(root, registry):
        raise SystemExit("\n".join(errors))
    torch.set_num_threads(1)
    start = perf_counter()
    results = execute(args.seed, args.pilot, root)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(dict(seed=args.seed, pilot=args.pilot, seconds=perf_counter()-start, arms=results), indent=2))
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
