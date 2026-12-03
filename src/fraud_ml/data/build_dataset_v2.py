"""
build_dataset_v2.py — Stage 2 dataset_v2 builder (features, multi-labels, splits, manifests).

What this file does:
    Transforms data/versions/dataset_v1/ into data/versions/dataset_v2/ containing:
      - Strictly isolated bank-local feature/label/metadata parquet splits (train/val/test)
      - Non-private centralized reference feature/label/metadata parquet splits
      - Split manifests (split_manifest_v1.json) and bank exposure matrix
        (configs/bank_exposure_matrix_v1.json + dataset_v2/manifests/)
      - Person 3 inference parity fixtures (sample_features_p3.csv & .json)
      - Provenance manifest with SHA-256 checksums.

Overall design:
    Reads dataset_v1 transactions + evaluation_metadata + label_mapping_v1.json.
    Computes bank-local features strictly per bank_id silo (zero cross-bank row reads).
    Writes parquet files with separated X, y, and metadata.

Elements:
    _sha256_file(path) -> str
    build_label_frame(meta_df, pattern_names, multi_label_cols) -> pd.DataFrame
    _write_split_triplet(base_dir, split_name, x_df, y_df, m_df) -> dict[str, str]
    build_dataset_v2(v1_dir, v2_dir, label_cfg_path, exposure_cfg_path, source_banks, target_pattern, dataset_version, population_role) -> dict
    main(argv=None) -> None

Final output:
    Populated data/versions/dataset_v2/ (or custom --v2-dir) and summary manifest dict.
"""

import argparse
import hashlib
import json
import os
from typing import Optional, Sequence, Union

import numpy as np
import pandas as pd

from src.fraud_ml.data.splits import (
    EMERGING_TARGET_PATTERN,
    SPLIT_TEST_START,
    SPLIT_VAL_START,
    PHASE_T1_START,
    assign_chronological_splits,
    build_bank_exposure_matrix,
)
from src.fraud_ml.features.feature_engineering import (
    FEATURE_COLUMNS,
    FEATURE_CONTRACT_VERSION,
    engineer_features,
)

_ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
DEFAULT_V1_DIR = os.path.join(_ROOT, "data", "versions", "dataset_v1")
DEFAULT_V2_DIR = os.path.join(_ROOT, "data", "versions", "dataset_v2")
DEFAULT_LABEL_CFG = os.path.join(_ROOT, "configs", "label_mapping_v1.json")
DEFAULT_EXPOSURE_CFG = os.path.join(_ROOT, "configs", "bank_exposure_matrix_v1.json")


def _sha256_file(path: str) -> str:
    """
    Compute SHA-256 hex digest of a file on disk.

    Use:
        Populates dataset_v2/manifest.json checksums for artifact integrity auditing.
    How it works:
        Streams 64 KiB chunks from path into hashlib.sha256.
    Concepts:
        Immutable cryptographic release checksums.
    Places used:
        build_dataset_v2.py (_write_split_triplet, build_dataset_v2).
    Output:
        Before: file path string. After: 64-character lowercase SHA-256 hex digest.
    """
    sha = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            sha.update(chunk)
    return sha.hexdigest()


def build_label_frame(
    meta_df: pd.DataFrame,
    pattern_names: list[str],
    multi_label_cols: list[str],
) -> pd.DataFrame:
    """
    Build separated binary and multi-label target DataFrame from evaluation metadata.

    Use:
        Keeps binary target ('label') and 6 multi-label pattern indicators ('y_pat_*')
        cleanly isolated from model input features.
    How it works:
        Validates matched lengths between pattern_names and multi_label_cols, then
        parses pipe-delimited pattern_tags (falling back to fraud_type) per row.
    Concepts:
        Dual binary + multi-label ontology (Phase 2.1).
    Places used:
        build_dataset_v2.py (build_dataset_v2).
    Output:
        Before: evaluation metadata DataFrame. After: DataFrame [transaction_id, label, y_pat_*].
    """
    if len(pattern_names) != len(multi_label_cols):
        raise ValueError("pattern_names and multi_label_cols must have identical lengths.")
    out = pd.DataFrame(index=meta_df.index)
    out["transaction_id"] = meta_df["transaction_id"].astype(str)
    out["label"] = meta_df["label"].astype(np.int64)

    tags_series = meta_df["pattern_tags"].fillna("").astype(str)
    ft_series = meta_df["fraud_type"].fillna("").astype(str)

    for pat, col in zip(pattern_names, multi_label_cols):
        has_tag = [
            1 if (pat in tags.split("|") or pat == ft) else 0
            for tags, ft in zip(tags_series, ft_series)
        ]
        out[col] = np.asarray(has_tag, dtype=np.int64)
    return out


def _write_split_triplet(
    base_dir: str,
    split_name: str,
    x_df: pd.DataFrame,
    y_df: pd.DataFrame,
    m_df: pd.DataFrame,
) -> dict[str, str]:
    """
    Write {split}_features/labels/metadata parquet files and return sha256 map.

    Use:
        Persists separated feature, target, and audit frames per split and bank silo.
    How it works:
        Creates base_dir, writes all three Parquet tables with index=False, and hashes each.
    Concepts:
        Parquet columnar storage with strict X/y/metadata file isolation.
    Places used:
        build_dataset_v2.py (build_dataset_v2).
    Output:
        Before: DataFrames x_df, y_df, m_df. After: dict {filename: sha256}.
    """
    os.makedirs(base_dir, exist_ok=True)
    paths = {
        f"{split_name}_features.parquet": os.path.join(base_dir, f"{split_name}_features.parquet"),
        f"{split_name}_labels.parquet": os.path.join(base_dir, f"{split_name}_labels.parquet"),
        f"{split_name}_metadata.parquet": os.path.join(base_dir, f"{split_name}_metadata.parquet"),
    }
    x_df.to_parquet(paths[f"{split_name}_features.parquet"], index=False)
    y_df.to_parquet(paths[f"{split_name}_labels.parquet"], index=False)
    m_df.to_parquet(paths[f"{split_name}_metadata.parquet"], index=False)
    return {k: _sha256_file(p) for k, p in paths.items()}


def build_dataset_v2(
    v1_dir: str = DEFAULT_V1_DIR,
    v2_dir: str = DEFAULT_V2_DIR,
    label_cfg_path: str = DEFAULT_LABEL_CFG,
    exposure_cfg_path: Optional[str] = None,
    source_banks: Optional[Union[str, Sequence[str]]] = None,
    target_pattern: Union[str, Sequence[str]] = EMERGING_TARGET_PATTERN,
    dataset_version: str = "dataset_v2",
    population_role: str = "canonical",
) -> dict:
    """
    Build the complete dataset_v2 release from dataset_v1.

    Use:
        Stage 2 master builder producing time-safe features, chronological/bank splits,
        exposure matrix, Person 3 feature parity examples, and SHA-256 manifest.
    How it works:
        1. Loads dataset_v1 scoring CSV, metadata CSV, optional v1 manifest, and label
           mapping (binding pattern names to multi_label_column inside pattern_taxonomy).
        2. Computes bank-local causal features per bank silo (bank_id == bank only).
        3. Computes centralized non-private reference features on pooled stream.
        4. Splits both by chronological cutoffs (train/val/test) and writes parquet files.
        5. Saves configurable exposure matrix (writing configs/bank_exposure_matrix_v1.json
           only for canonical default target or explicit exposure_cfg_path), split manifest,
           and Person 3 sample feature vectors.
    Concepts:
        Bank-local privacy boundary + zero-leakage chronological partitioning + multi-population isolation.
    Places used:
        CLI main(), Stage 2 tests.
    Output:
        Before: dataset_v1 artifacts. After: complete dataset_v2 release + manifest dict.
    """
    with open(label_cfg_path, "r", encoding="utf-8") as fh:
        label_cfg = json.load(fh)
    taxonomy = label_cfg["pattern_taxonomy"]
    patterns = [p["name"] for p in taxonomy]
    ml_cols = [p["multi_label_column"] for p in taxonomy]

    v1_manifest_path = os.path.join(v1_dir, "manifest.json")
    source_dataset_version = "dataset_v1"
    source_pop_tag = ""
    if os.path.isfile(v1_manifest_path):
        with open(v1_manifest_path, "r", encoding="utf-8") as fh:
            v1_manifest = json.load(fh)
        source_dataset_version = str(v1_manifest.get("dataset_version", "dataset_v1"))
        source_pop_tag = str(v1_manifest.get("population_tag", "")).strip()

    tx_df = pd.read_csv(os.path.join(v1_dir, "transactions.csv"), parse_dates=["timestamp"])
    meta_df = pd.read_csv(os.path.join(v1_dir, "evaluation_metadata.csv"), low_memory=False)
    if len(tx_df) != len(meta_df) or not (tx_df["transaction_id"].values == meta_df["transaction_id"].values).all():
        raise ValueError("dataset_v1 transactions.csv and evaluation_metadata.csv are misaligned.")

    split_s, phase_s = assign_chronological_splits(tx_df["timestamp"])
    y_all = build_label_frame(meta_df, patterns, ml_cols)

    meta_full = pd.DataFrame({
        "transaction_id": tx_df["transaction_id"].astype(str),
        "timestamp": tx_df["timestamp"],
        "bank_id": tx_df["bank_id"].astype(str),
        "sender_account_id": tx_df["sender_account_id"].astype(str),
        "receiver_account_id": tx_df["receiver_account_id"].astype(str),
        "label": meta_df["label"].astype(np.int64),
        "fraud_type": meta_df["fraud_type"].astype("object"),
        "pattern_tags": meta_df["pattern_tags"].astype("object"),
        "campaign_id": meta_df["campaign_id"].astype("object"),
        "split": split_s,
        "phase": phase_s,
    })

    banks = sorted(tx_df["bank_id"].unique().tolist())
    checksums: dict[str, str] = {}
    bank_summary: dict[str, dict] = {}
    bank_local_frames: list[pd.DataFrame] = []

    # 1. Strictly bank-local feature engineering and partitioning
    for bank in banks:
        mask_b = (tx_df["bank_id"] == bank).to_numpy()
        tx_b = tx_df.loc[mask_b].reset_index(drop=True)
        y_b = y_all.loc[mask_b].reset_index(drop=True)
        m_b = meta_full.loc[mask_b].reset_index(drop=True)

        x_b = engineer_features(tx_b)
        bank_local_frames.append(pd.concat([m_b[["transaction_id"]], x_b], axis=1))

        bank_dir = os.path.join(v2_dir, "banks", bank)
        b_splits = {}
        for sp_name in ["train", "val", "test"]:
            sp_mask = (m_b["split"] == sp_name).to_numpy()
            hashes = _write_split_triplet(
                bank_dir, sp_name,
                x_b.loc[sp_mask].reset_index(drop=True),
                y_b.loc[sp_mask].reset_index(drop=True),
                m_b.loc[sp_mask].reset_index(drop=True),
            )
            for fn, dg in hashes.items():
                checksums[f"banks/{bank}/{fn}"] = dg
            b_splits[sp_name] = {
                "rows": int(sp_mask.sum()),
                "fraud": int((m_b.loc[sp_mask, "label"] == 1).sum()),
            }
        bank_summary[bank] = b_splits

    # 2. Centralized reference feature engineering (pooled non-private baseline)
    x_cent = engineer_features(tx_df)
    cent_dir = os.path.join(v2_dir, "centralized")
    cent_summary = {}
    for sp_name in ["train", "val", "test"]:
        sp_mask = (meta_full["split"] == sp_name).to_numpy()
        hashes = _write_split_triplet(
            cent_dir, sp_name,
            x_cent.loc[sp_mask].reset_index(drop=True),
            y_all.loc[sp_mask].reset_index(drop=True),
            meta_full.loc[sp_mask].reset_index(drop=True),
        )
        for fn, dg in hashes.items():
            checksums[f"centralized/{fn}"] = dg
        cent_summary[sp_name] = {
            "rows": int(sp_mask.sum()),
            "fraud": int((meta_full.loc[sp_mask, "label"] == 1).sum()),
        }

    # 3. Manifests & bank exposure matrix
    manifests_dir = os.path.join(v2_dir, "manifests")
    os.makedirs(manifests_dir, exist_ok=True)

    exposure_matrix = build_bank_exposure_matrix(
        meta_full, banks, patterns, target_pattern=target_pattern, source_banks=source_banks,
    )
    exp_v2_path = os.path.join(manifests_dir, "bank_exposure_matrix_v1.json")
    is_canonical_target = (
        os.path.abspath(v2_dir) == os.path.abspath(DEFAULT_V2_DIR)
        and dataset_version == "dataset_v2"
        and population_role == "canonical"
        and source_banks is None
        and target_pattern == EMERGING_TARGET_PATTERN
    )
    resolved_exp_cfg = (
        exposure_cfg_path
        if exposure_cfg_path is not None
        else (DEFAULT_EXPOSURE_CFG if is_canonical_target else None)
    )
    exp_targets = [exp_v2_path] + ([resolved_exp_cfg] if resolved_exp_cfg else [])
    for p in exp_targets:
        parent = os.path.dirname(os.path.abspath(p))
        if parent:
            os.makedirs(parent, exist_ok=True)
        with open(p, "w", encoding="utf-8") as fh:
            json.dump(exposure_matrix, fh, indent=2)
    checksums["manifests/bank_exposure_matrix_v1.json"] = _sha256_file(exp_v2_path)

    split_manifest = {
        "dataset_version": dataset_version,
        "source_dataset_version": source_dataset_version,
        "population_role": population_role,
        "feature_contract_version": FEATURE_CONTRACT_VERSION,
        "label_version": label_cfg["label_version"],
        "n_features": len(FEATURE_COLUMNS),
        "feature_columns": FEATURE_COLUMNS,
        "split_boundaries": {
            "train": f"< {SPLIT_VAL_START}",
            "val": f"{SPLIT_VAL_START} to < {SPLIT_TEST_START}",
            "test": f">= {SPLIT_TEST_START}",
            "emergence_phase_t0": f"< {PHASE_T1_START}",
            "emergence_phase_t1": f"{PHASE_T1_START} to < {SPLIT_VAL_START}",
        },
        "centralized_summary": cent_summary,
        "bank_summary": bank_summary,
    }
    if source_pop_tag:
        split_manifest["population_tag"] = source_pop_tag
    sp_manifest_path = os.path.join(manifests_dir, "split_manifest_v1.json")
    with open(sp_manifest_path, "w", encoding="utf-8") as fh:
        json.dump(split_manifest, fh, indent=2)
    checksums["manifests/split_manifest_v1.json"] = _sha256_file(sp_manifest_path)

    # 4. Person 3 handoff: 20 example transactions with exact bank-local computed features
    handoff_dir = os.path.join(v2_dir, "handoffs")
    os.makedirs(handoff_dir, exist_ok=True)
    with open(os.path.join(v1_dir, "sample_p3_requests.json"), "r", encoding="utf-8") as fh:
        p3_examples = json.load(fh)

    bank_local_all = pd.concat(bank_local_frames, ignore_index=True).set_index("transaction_id")
    p3_rows = []
    p3_json_out = []
    for item in p3_examples:
        tid = item["payload"]["transaction_id"]
        feats = bank_local_all.loc[tid, FEATURE_COLUMNS]
        feat_dict = {col: float(feats[col]) for col in FEATURE_COLUMNS}
        p3_rows.append({"transaction_id": tid, "bank_id": item["payload"]["bank_id"], **feat_dict})
        p3_json_out.append({
            "example_category": item["example_category"],
            "transaction": item["payload"],
            "bank_local_features_ordered": [feat_dict[c] for c in FEATURE_COLUMNS],
            "bank_local_features": feat_dict,
        })

    p3_csv_path = os.path.join(handoff_dir, "sample_features_p3.csv")
    p3_json_path = os.path.join(handoff_dir, "sample_features_p3.json")
    pd.DataFrame(p3_rows).to_csv(p3_csv_path, index=False)
    with open(p3_json_path, "w", encoding="utf-8") as fh:
        json.dump(p3_json_out, fh, indent=2)
    checksums["handoffs/sample_features_p3.csv"] = _sha256_file(p3_csv_path)
    checksums["handoffs/sample_features_p3.json"] = _sha256_file(p3_json_path)

    manifest = {
        "dataset_version": dataset_version,
        "source_dataset_version": source_dataset_version,
        "population_role": population_role,
        "feature_contract_version": FEATURE_CONTRACT_VERSION,
        "label_version": label_cfg["label_version"],
        "total_rows": int(len(tx_df)),
        "n_features": len(FEATURE_COLUMNS),
        "checksums_sha256": checksums,
    }
    if source_pop_tag:
        manifest["population_tag"] = source_pop_tag
    with open(os.path.join(v2_dir, "manifest.json"), "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2)
    return manifest


def main(argv: Optional[Sequence[str]] = None) -> None:
    """
    CLI entry point to build dataset_v2 cleanly.

    Use:
        Invoked via `python -m src.fraud_ml.data.build_dataset_v2`.
    How it works:
        Parses optional CLI path, source-bank, target-pattern, version, and population-role
        flags, invokes build_dataset_v2(), and logs summary row/feature counts.
    Concepts:
        Deterministic Stage 2 artifact materialization with configurable protocol support.
    Places used:
        CLI execution, tests/unit/test_stage2_features_and_splits.py.
    Output:
        Before: Stage 1 dataset on disk. After: Stage 2 dataset_v2 written and logged.
    """
    parser = argparse.ArgumentParser(description="FedShield Stage 2 dataset_v2 Builder")
    parser.add_argument("--v1-dir", type=str, default=DEFAULT_V1_DIR, help="Path to Stage 1 dataset directory")
    parser.add_argument("--v2-dir", type=str, default=DEFAULT_V2_DIR, help="Output directory for dataset_v2 artifacts")
    parser.add_argument("--label-cfg", type=str, default=DEFAULT_LABEL_CFG, help="Path to label mapping JSON")
    parser.add_argument("--exposure-cfg", type=str, default=None, help="Optional output path for bank exposure matrix JSON")
    parser.add_argument("--source-banks", type=str, default=None, help="Comma-separated source bank(s), e.g. SBI,HDFC")
    parser.add_argument("--target-pattern", type=str, default=EMERGING_TARGET_PATTERN, help="Emerging target fraud pattern name")
    parser.add_argument("--dataset-version", type=str, default="dataset_v2", help="Output dataset version label")
    parser.add_argument("--population-role", type=str, default="canonical", help="Population role tag (canonical/dev/eval)")
    args = parser.parse_args(list(argv) if argv is not None else None)

    print(f"Building FedShield Stage 2 {args.dataset_version}...")
    manifest = build_dataset_v2(
        v1_dir=args.v1_dir,
        v2_dir=args.v2_dir,
        label_cfg_path=args.label_cfg,
        exposure_cfg_path=args.exposure_cfg,
        source_banks=args.source_banks,
        target_pattern=args.target_pattern,
        dataset_version=args.dataset_version,
        population_role=args.population_role,
    )
    print(f"[OK] {manifest['dataset_version']} built: {manifest['total_rows']:,} rows x {manifest['n_features']} features.")


if __name__ == "__main__":
    main()
