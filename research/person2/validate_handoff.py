"""Validate frozen development inputs. Registry JSON maps repo-relative names to SHA-256."""
import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
BANKS = ("Axis", "HDFC", "ICICI", "Kotak", "SBI")
V2 = "data/versions/dataset_v2"
SCENARIO = f"{V2}/scenarios/emerging_ato_v1"
HANDOFF = "models_export/handoff_p2"
KNOWN = {
    "configs/model_contract_v1.json": "dcb1cb1f09df184592bc4f7b8a470f21d17dc73440d85beff1726719077e65e3",
    "configs/feature_contract_v1.json": "1a40eb40cdbbcca22d898065f30b18a90f7898248d0e7d73012d00870d294698",
    "data/versions/dataset_v1/transactions.csv": "0303b4484eb03014ecba9bce89ce12ad48bc6bee4a9f3d763296e3bf16248818",
}


def required():
    yield from KNOWN
    for bank in BANKS:
        for split in ("train", "val"):
            for part in ("features", "labels", "metadata"):
                yield f"{V2}/banks/{bank}/{split}_{part}.parquet"
    for name in ("split_manifest_v1", "bank_exposure_matrix_v1"):
        yield f"{V2}/manifests/{name}.json"
    for name in ("scenario_config", "round_schedule", "independence_audit", "round_manifests"):
        yield f"{SCENARIO}/{name}.json"
    for seed in (42, 43, 44):
        yield f"{SCENARIO}/round_manifests_seed_{seed}.json"
    yield "data/versions/stage4_review_timeline_v1.json"
    for name in ("initial_mlp_v1.pt", "test_batch_v1.pt", "mlp_config_v1.json"):
        yield f"{HANDOFF}/{name}"


def validate(root, registry):
    errors = []
    for name in required():
        path = root / name
        if not path.is_file():
            errors.append(f"missing {name}")
            continue
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        expected = KNOWN.get(name, registry.get(name))
        if digest != expected and name.startswith("configs/"):
            digest = hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
        if digest != expected:
            errors.append(f"{name}: {'hash mismatch' if expected else 'trusted digest required'} (observed {digest})")
    return errors


def parity(root):
    import torch
    import pyarrow.parquet as pq
    from src.fraud_ml.models.mlp import FedShieldMLP

    columns = json.loads((root / "configs/model_contract_v1.json").read_text())["feature_columns"]
    features = json.loads((root / "configs/feature_contract_v1.json").read_text())
    assert features["ordered_feature_list"] == columns and len(columns) == 33
    for bank in BANKS:
        for split in ("train", "val"):
            base = root / V2 / "banks" / bank
            tables = [pq.ParquetFile(base / f"{split}_{part}.parquet") for part in ("features", "labels", "metadata")]
            assert tables[0].schema_arrow.names == columns
            assert {"transaction_id", "label"} <= set(tables[1].schema_arrow.names)
            assert {"transaction_id", "timestamp", "phase", "bank_id"} <= set(tables[2].schema_arrow.names)
            assert len({t.metadata.num_rows for t in tables}) == 1 and tables[0].metadata.num_rows > 0
    for seed in (42, 43, 44):
        manifest = json.loads((root / SCENARIO / f"round_manifests_seed_{seed}.json").read_text())
        assert manifest["seed"] == seed and manifest["test_split_touched"] is False
        for i in range(1, 9):
            banks = manifest["rounds"][f"R{i}"]["banks"]
            assert set(banks) == set(BANKS)
            for bank, entry in banks.items():
                ids = entry["transaction_ids"]
                assert len(set(ids)) == len(ids) == entry["total_rows"]
                if bank != "Axis" or i <= 4:
                    assert entry["emerging_ato_rows"] == 0
                else:
                    assert entry["emerging_ato_rows"] == (4, 21, 35 if seed == 44 else 34, 46)[i-5]
    model = FedShieldMLP.load_checkpoint(root / HANDOFF / "initial_mlp_v1.pt", map_location="cpu").eval()
    batch = torch.load(root / HANDOFF / "test_batch_v1.pt", map_location="cpu", weights_only=True)
    x, y = batch["X"], batch["y"]
    assert batch["feature_columns"] == columns and batch["source_split"] == "train"
    assert x.shape == (32, 33) and y.shape == (32, 1) and torch.isfinite(x).all()
    assert ((y == 0) | (y == 1)).all() and y.sum() == 16
    with torch.no_grad():
        before = model(x)
        vector = model.get_parameters_vector()
        assert vector.shape == (4289,)
        model.set_parameters_vector(vector)
        assert torch.equal(before, model(x))
        loss = torch.nn.functional.binary_cross_entropy_with_logits(before, y).item()
        assert abs(loss - 0.728924) <= 1e-6, loss
        assert abs(loss - batch.get("initial_bce_loss", 0.728924)) <= 1e-6
        print(f"CPU fixture BCE {loss:.9f}; 4,289 parameters round-tripped")


def audit_membership(root):
    """Rebuild expected memberships from authenticated train metadata and review events."""
    import numpy as np
    import pandas as pd
    from src.fraud_ml.data.preprocessing import CausalPreprocessor
    from src.fraud_ml.data.splits import load_bank_split
    from src.fraud_ml.scenarios.emerging import build_round_manifests_for_seed

    def read(name):
        return json.loads((root / name).read_text())

    cfg = read(f"{SCENARIO}/scenario_config.json")
    schedule = cfg["rounds"]
    timeline = read("data/versions/stage4_review_timeline_v1.json")
    assert not timeline["test_split_touched"]
    assert read(f"{SCENARIO}/round_manifests.json") == read(f"{SCENARIO}/round_manifests_seed_42.json")
    target = cfg["target_pattern"]
    v2 = str(root / V2)
    data = {}
    seen = set()
    for bank in BANKS:
        for split, start, stop in (("train", "2026-01-01", "2026-05-01"), ("val", "2026-05-01", "2026-06-01")):
            x, y, meta = load_bank_split(v2, bank, split, include_test=False)
            ids = meta["transaction_id"]
            assert ids.is_unique and not seen.intersection(ids)
            seen.update(ids)
            assert ids.equals(y["transaction_id"]) and meta["label"].equals(y["label"])
            assert meta["bank_id"].eq(bank).all() and meta["split"].eq(split).all()
            assert pd.to_datetime(meta["timestamp"]).between(pd.Timestamp(start), pd.Timestamp(stop), inclusive="left").all()
            assert np.isfinite(x.to_numpy()).all()
            if split == "train":
                data[bank] = (x, meta.assign(
                    secondary=meta["pattern_tags"].fillna("").str.split("|").map(lambda tags: target in tags)
                ).set_index("transaction_id"))

    for seed in (42, 43, 44):
        review = timeline["per_seed"][str(seed)]
        actual = read(f"{SCENARIO}/round_manifests_seed_{seed}.json")
        expected = build_round_manifests_for_seed(v2, cfg, schedule, review)
        assert actual == expected, f"Seed {seed} manifest diverges from review and train metadata"
        source = data[cfg["source_bank"]][1]
        for event in review["events"]:
            if event["review_outcome"] == "CONFIRMED_EMERGING_ATO":
                row = source.loc[event["transaction_id"]]
                occurred = pd.Timestamp(event["occurred_at"])
                confirmed = pd.Timestamp(event["confirmed_at"])
                assert occurred == pd.Timestamp(row["timestamp"]) and row["fraud_type"] == target
                delay_hours = (confirmed - occurred).total_seconds() / 3600
                assert delay_hours > 0 and abs(delay_hours - event["delay_hours"]) <= 0.0005 + 1 / 3600  # Rounded hours and whole-second timestamps.
        stats = []
        secondary_only = 0
        for rid, rnd in actual["rounds"].items():
            for bank, entry in rnd["banks"].items():
                x, meta = data[bank]
                ids = entry["transaction_ids"]
                selected = meta.loc[ids]
                primary = selected["fraud_type"].eq(target)
                assert primary.sum() == entry["emerging_ato_rows"]
                secondary_only += int((selected["secondary"] & ~primary).sum())
                if rid == "R1":
                    stats.append(CausalPreprocessor.compute_local_stats(x.set_axis(meta.index).loc[ids]))
        assert secondary_only == 0, f"Seed {seed}: {secondary_only} secondary-only ATO memberships"
        prep = CausalPreprocessor.from_federated_stats(stats)
        for x, _ in data.values():
            transformed = prep.transform(x, dtype=np.float32)
            assert transformed.shape == x.shape and np.isfinite(transformed).all()
        print(f"Seed {seed}: exact ordered round membership; no secondary-only ATO exposure")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--registry", type=Path)
    parser.add_argument("--parity", action="store_true")
    args = parser.parse_args()
    errors = validate(ROOT, json.loads(args.registry.read_text()) if args.registry else {})
    if errors:
        raise SystemExit("\n".join(errors))
    if args.parity:
        if not __debug__:
            raise SystemExit("Run without Python optimization for parity checks")
        parity(ROOT)
        audit_membership(ROOT)
    print("Verified development artifacts")
