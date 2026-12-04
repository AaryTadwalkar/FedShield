"""Seed-specific development comparison. Uses canonical v1 only as a plaintext oracle."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

import canonical_aggregation_v1 as canonical
from ckks_reconstruction_audit import exact_policy, gate_differences, local_train, ulp_profile
from diagnose_ckks_feedback import error
import stage2_flower as fl
import validate_handoff as handoff


def evaluate(legacy_pred, exact_pred, scopes, config):
    legacy = fl.metrics(legacy_pred, scopes, config, "temporal")
    thresholds = {bank: stats["overall"]["threshold"] for bank, stats in legacy.items()}
    frozen = fl.metrics(exact_pred, scopes, config, "temporal", thresholds)
    candidate = fl.metrics(exact_pred, scopes, config, "temporal")
    disagreement = {}
    for bank, (_, _, meta) in scopes.items():
        late = meta["timestamp"].ge("2026-05-16").to_numpy()
        reference = legacy_pred[bank][late] >= thresholds[bank]
        disagreement[bank] = {
            policy: int(np.count_nonzero(reference != (
                exact_pred[bank][late] >= result[bank]["overall"]["threshold"]
            )))
            for policy, result in (("canonical_own", candidate), ("shared", frozen))
        }
    return dict(legacy=legacy, canonical=candidate, canonical_shared_thresholds=frozen,
                late_may_disagreement=disagreement,
                probabilities={b: error(legacy_pred[b], exact_pred[b]) for b in scopes})


def run(seed=42):
    started = perf_counter()
    root = handoff.ROOT
    def read(name):
        return json.loads((root / name).read_text())
    if errors := handoff.validate(root, read("data/versions/person2_sha256_827a261.json")):
        raise ValueError("\n".join(errors))
    settings = read("configs/stage5_final_config.json")
    manifest = read(f"{handoff.SCENARIO}/round_manifests_seed_{seed}.json")
    checkpoint = root / handoff.HANDOFF / "initial_mlp_v1.pt"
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
    def predict(vector):
        model.set_parameters_vector(vector)
        return fl.scores(model, scopes)

    arms = {}
    strategy = fl.FedAvg(inplace=False, accept_failures=False, fit_metrics_aggregation_fn=lambda _: {})
    for name in ("fedavg_baseline", "fedavg_tuned"):
        arm_start = perf_counter()
        cfg = settings[name]
        reference = {}
        def capture(rid, current, *_):
            reference[rid] = current.get_parameters_vector()
        fl.run_flower(manifest, datasets, str(checkpoint), cfg, seed, fl.ref.ROUND_IDS, capture)
        legacy, exact = initial, initial
        reports = {}
        for index, rid in enumerate(fl.ref.ROUND_IDS, 1):
            data = [datasets[rid, bank] for bank in banks]
            counts = [len(dataset) for dataset in data]
            round_meta = manifest["rounds"][rid]
            weights = canonical.raw_policy(cfg["weighting_mode"], round_meta, counts, banks, settings["source_bank"])
            weights_normalized = fl.ref.compute_round_weights(cfg["weighting_mode"], cfg["source_boost_factor"],
                                                              round_meta, counts)
            assert np.array_equal(np.asarray(weights) / sum(weights), weights_normalized)
            vectors, plain_masks = local_train(legacy, cfg, config, data, index, masks=True, seed=seed)
            if np.array_equal(exact.view(np.uint32), legacy.view(np.uint32)):
                candidate_vectors, candidate_masks = vectors, plain_masks
            else:
                candidate_vectors, candidate_masks = local_train(exact, cfg, config, data, index, masks=True, seed=seed)
            original = fl.aggregate(strategy, index, [([v], n, {}) for v, n in zip(vectors, counts, strict=True)],
                                    None if cfg["weighting_mode"] == "sample" else weights_normalized)
            np.testing.assert_array_equal(original.view(np.uint32), reference[rid].view(np.uint32))
            start = perf_counter()
            matched = canonical.aggregate(vectors, weights)
            exact = canonical.aggregate(candidate_vectors, weights)
            oracle_seconds = perf_counter() - start
            legacy = original
            midpoint_count = None
            if name == "fedavg_tuned":
                independent, ties = exact_policy(vectors, weights)
                np.testing.assert_array_equal(independent.view(np.uint32), matched.view(np.uint32))
                midpoint_count = int((ties & (matched.view(np.uint32) != legacy.view(np.uint32))).sum())
                if seed == 42:
                    assert midpoint_count == (10, 10, 11, 9, 58, 61, 61, 54)[index - 1]
            reports[rid] = dict(weights=weights, cutoff=round_meta["cutoff"],
                                confirmed_source_rows=round_meta["banks"][settings["source_bank"]]["emerging_ato_rows"], samples=dict(zip(banks, counts, strict=True)),
                                oracle_seconds_two_aggregates=oracle_seconds, legacy_midpoint_discrepancies=midpoint_count,
                                matched_input=ulp_profile(legacy, matched),
                                closed_loop=ulp_profile(legacy, exact),
                                gates={b: gate_differences(a, c) for b, a, c in zip(
                                    banks, plain_masks, candidate_masks, strict=True)},
                                **evaluate(predict(legacy), predict(exact), scopes, settings))
        arms[name] = dict(seconds=perf_counter() - arm_start, rounds=reports)
    return dict(version=canonical.VERSION, seed=seed, seconds=perf_counter() - started, arms=arms)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, choices=(42, 43, 44), default=42)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output already exists")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    results = run(args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as stream:
        json.dump(results, stream, indent=2)
