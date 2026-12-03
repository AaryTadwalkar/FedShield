"""
fl_helpers.py — Shared repository path, hashing, preprocessing, dataset, and FedProx FL helpers.

What this file does:
    Centralizes utilities shared across Stage 5 tuning (`run_stage5_tuning.py`), Stage 5 held-out
    evaluation (`run_stage5_evaluation.py`), and Stage 6 production export (`export_stage6_package.py`):
      1. Portable repository path resolution/formatting (`resolve_repo_path`, `rel_repo_path`) and
         streaming SHA-256 digests (`sha256_file`).
      2. Federated `R1` `CausalPreprocessor` fitting (`fit_federated_r1_preprocessor`) and direct
         `BankTransactionDataset` loading across rounds (`load_round_datasets`) strictly using
         `load_round_bank_split` (`include_test=False` enforced).
      3. Tensor pre-scaling (`prepare_scaled_scopes`), seeded local FedProx training
         (`train_dataset_epochs_prox`), CKKS-compatible scalar aggregation weights
         (`compute_round_weights`), and the unified `R1..R8` FL loop (`run_fedprox_fl_rounds`).

Overall design:
    Eliminates duplicate FL/path code across Stage 5 and Stage 6 without touching held-out `Test_Jun`
    inside data loaders and without creating unused `DataLoader` wrapper objects.

Elements:
    resolve_repo_path, rel_repo_path, sha256_file, fit_federated_r1_preprocessor,
    load_round_datasets, prepare_scaled_scopes, train_dataset_epochs_prox, compute_round_weights,
    run_fedprox_fl_rounds.

Final output:
    Reusable, leakage-free CPU federated learning and artifact utility primitives.
"""

import hashlib
import os
from typing import Any, Callable, Optional, Sequence, Union

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from src.fraud_ml.data.preprocessing import CausalPreprocessor
from src.fraud_ml.data.torch_loaders import BankTransactionDataset, compute_pos_weight
from src.fraud_ml.evaluation.emerging_metrics import SOURCE_BANK
from src.fraud_ml.experiments.run_stage4_protocol import ALL_BANKS, ROUND_IDS, set_global_seed
from src.fraud_ml.models.mlp import FedShieldMLP
from src.fraud_ml.scenarios.emerging import load_round_bank_split

_ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))


def resolve_repo_path(path: str) -> str:
    """
    Resolve a repo-relative or absolute path into a normalized filesystem path.

    Use: Ensures config-referenced artifacts resolve consistently from any working directory.
    How it works: Normalizes `path` directly if absolute; otherwise joins `_ROOT` with `path`.
    Concepts: CWD-independent path resolution for reproducible experiment and export scripts.
    Places used: `run_stage5_evaluation.py`, `export_stage6_package.py`.
    Output: Before: relative or absolute path string. After: normalized filesystem path string.
    """
    return os.path.normpath(path) if os.path.isabs(path) else os.path.normpath(os.path.join(_ROOT, path))


def rel_repo_path(path: str) -> str:
    """
    Format a filesystem path as a POSIX repo-relative string for portable JSON/Markdown metadata.

    Use: Keeps serialized manifests, tuning logs, and metadata portable across OS shells.
    How it works: Computes `os.path.relpath(os.path.abspath(path), _ROOT)` with `/` separators,
                  falling back to the POSIX absolute path across separate Windows drive mounts.
    Concepts: Portable artifact referencing across machines and repositories.
    Places used: `run_stage5_tuning.py`, `run_stage5_evaluation.py`, `export_stage6_package.py`.
    Output: Before: filesystem path string. After: POSIX relative (or fallback absolute) path string.
    """
    abs_p = os.path.abspath(path)
    try:
        return os.path.relpath(abs_p, _ROOT).replace("\\", "/")
    except ValueError:
        return abs_p.replace("\\", "/")


def sha256_file(path: str) -> str:
    """
    Compute the lowercase SHA-256 hex digest of a file using chunked binary reads.

    Use: Generates verifiable cryptographic integrity checksums for exported packages and manifests.
    How it works: Streams `path` in 64 KiB chunks into `hashlib.sha256()` and returns `.hexdigest()`.
    Concepts: Streaming SHA-256 integrity fingerprinting.
    Places used: `export_stage6_package.py`.
    Output: Before: file path string. After: 64-character lowercase SHA-256 hex digest.
    """
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def fit_federated_r1_preprocessor(
    v2_dir: str,
    manifest: Union[dict[str, Any], str, os.PathLike],
    banks: Sequence[str] = ALL_BANKS,
) -> CausalPreprocessor:
    """
    Fit the global `CausalPreprocessor` strictly from bank-local `R1` sufficient statistics.

    Use: Reconstructs the shared Stage 4/5 federated scaler without pooling raw rows or reading Val/Test.
    How it works: Calls `load_round_bank_split(manifest, v2_dir, bank, "R1")` (`include_test=False`
                  enforced internally) for each bank, computes `(count, sum, sum_sq)` via
                  `compute_local_stats`, and combines them via `CausalPreprocessor.from_federated_stats`.
    Concepts: Decentralized sufficient-statistics aggregation with strict split quarantine.
    Places used: `run_stage5_tuning.py`, `run_stage5_evaluation.py`, `export_stage6_package.py`.
    Output: Before: `v2_dir` and round manifest dict/path. After: fitted `CausalPreprocessor` instance.
    """
    r1_stats = [
        CausalPreprocessor.compute_local_stats(load_round_bank_split(manifest, v2_dir, bank, "R1")[0])
        for bank in banks
    ]
    return CausalPreprocessor.from_federated_stats(r1_stats)


def load_round_datasets(
    manifest: Union[dict[str, Any], str, os.PathLike],
    v2_dir: str,
    preprocessor: CausalPreprocessor,
    rounds: Sequence[str] = ROUND_IDS,
    banks: Sequence[str] = ALL_BANKS,
) -> dict[tuple[str, str], BankTransactionDataset]:
    """
    Load and standardize per-(round, bank) training splits directly into `BankTransactionDataset` objects.

    Use: Caches `R1..R8 x 5-bank` CPU training tensors once per seed without unused `DataLoader` wrappers.
    How it works: Validates `CausalPreprocessor`, loads each `(rid, bank)` split strictly from `train` via
                  `load_round_bank_split` (`include_test=False` inside), transforms features with
                  `preprocessor.transform(..., dtype=np.float32)`, and wraps `(X, y)` in `BankTransactionDataset`.
    Concepts: Single-pass round caching with strict test quarantine and direct tensor dataset construction.
    Places used: `run_stage5_tuning.py`, `run_stage5_evaluation.py`, `export_stage6_package.py`.
    Output: Before: manifest, `v2_dir`, fitted scaler. After: `{(round_id, bank_id): BankTransactionDataset}`.
    """
    if not isinstance(preprocessor, CausalPreprocessor):
        raise TypeError("preprocessor must be a fitted CausalPreprocessor instance.")
    datasets: dict[tuple[str, str], BankTransactionDataset] = {}
    for rid in rounds:
        for bank in banks:
            x_filt, y_filt, _ = load_round_bank_split(manifest, v2_dir, bank, rid)
            x_scaled = preprocessor.transform(x_filt, dtype=np.float32)
            y_arr = y_filt["label"].to_numpy(dtype=np.float32)
            datasets[(rid, bank)] = BankTransactionDataset(x_scaled, y_arr)
    return datasets


def prepare_scaled_scopes(
    preprocessor: CausalPreprocessor,
    scope_map: dict[str, tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]],
) -> dict[str, tuple[torch.Tensor, np.ndarray, pd.DataFrame]]:
    """
    Pre-transform cached split DataFrames into contiguous CPU float32 tensors for fast scoring.

    Use: Eliminates redundant DataFrame scaling across rounds/candidates while producing outputs
         bit-identical to `preprocessor.transform(..., dtype=np.float32)` for both `Val_May` and `Test_Jun`.
    How it works: Iterates over `scope_map`, scales feature DataFrames into `torch.Tensor`, extracts
                  `int64` binary labels, and pairs them with metadata DataFrames.
    Concepts: Immutable pre-scaled evaluation tensor caching.
    Places used: `run_stage5_tuning.py`, `run_stage5_evaluation.py`, `export_stage6_package.py`.
    Output: Before: `{scope: (X_df, y_df, meta_df)}` & scaler. After: `{scope: (x_tensor, y_true, meta_df)}`.
    """
    return {
        key: (
            torch.from_numpy(np.ascontiguousarray(preprocessor.transform(x_df, dtype=np.float32))),
            y_df["label"].to_numpy(dtype=np.int64),
            m_df,
        )
        for key, (x_df, y_df, m_df) in scope_map.items()
    }


def train_dataset_epochs_prox(
    model: FedShieldMLP,
    dataset: BankTransactionDataset,
    pos_weight: float,
    epochs: int,
    lr: float,
    weight_decay: float,
    batch_size: int,
    seed: int,
    fedprox_mu: float = 0.0,
) -> FedShieldMLP:
    """
    Train `FedShieldMLP` in-place with optional FedProx proximal drift regularization.

    Use: Executes identical seeded mini-batch training across FL clients (`fedprox_mu >= 0`) and
         centralized/local reference MLPs (`fedprox_mu == 0`), matching Stage 4 when `mu == 0`.
    How it works: Snapshots initial global parameters before local epochs if `fedprox_mu > 0`,
                  shuffles `(dataset.X, dataset.y)` each epoch via `torch.randperm(seed)`, and
                  minimizes `BCEWithLogitsLoss(pos_weight) + (mu / 2) * sum(||w - w_global||^2)`.
    Concepts: Cost-sensitive binary classification and FedProx proximal control (Li et al., 2020).
    Places used: `run_fedprox_fl_rounds()`, `run_stage5_tuning.py`, `run_stage5_evaluation.py`.
    Output: Before: initial `FedShieldMLP` & dataset. After: locally updated `FedShieldMLP`.
    """
    n_samples = len(dataset)
    if n_samples == 0:
        raise ValueError("Cannot train FedShieldMLP on an empty dataset.")
    set_global_seed(seed)
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([float(pos_weight)], dtype=torch.float32))
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(lr), weight_decay=float(weight_decay))
    gen = torch.Generator().manual_seed(int(seed))
    bs = int(batch_size)
    mu = float(fedprox_mu)
    global_params = [p.detach().clone() for p in model.parameters()] if mu > 0.0 else None

    for _ in range(int(epochs)):
        model.train()
        perm = torch.randperm(n_samples, generator=gen)
        x_shuf = dataset.X[perm]
        y_shuf = dataset.y[perm]
        for start in range(0, n_samples, bs):
            xb = x_shuf[start : start + bs]
            yb = y_shuf[start : start + bs]
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(xb), yb)
            if global_params is not None:
                prox = sum((p - gp).pow(2).sum() for p, gp in zip(model.parameters(), global_params))
                loss = loss + 0.5 * mu * prox
            loss.backward()
            optimizer.step()
    return model


def _resolve_round_source_banks(
    round_meta: dict[str, Any],
    banks: Sequence[str],
    source_banks: Optional[Union[str, Sequence[str]]] = None,
) -> list[str]:
    """
    Resolve active source bank IDs from explicit override, manifest roles, or canonical fallback.

    Use: Decouples `compute_round_weights` and FL round loops from single hardcoded `Axis`.
    How it works: Parses string/sequence `source_banks` if given, otherwise scans
                  `round_meta['banks'][b]['role'] == 'source_bank'`, falling back to `SOURCE_BANK`.
    Concepts: Configurable single/multi-source bank discovery from Stage 4 round manifests.
    Places used: fl_helpers.py (`compute_round_weights`, `run_fedprox_fl_rounds`).
    Output: Before: round metadata and bank list. After: deduplicated list of source bank IDs.
    """
    bank_set = set(banks)
    if source_banks is not None:
        raw = (
            [p.strip() for p in source_banks.split(",") if p.strip()]
            if isinstance(source_banks, str)
            else [str(p).strip() for p in source_banks if str(p).strip()]
        )
        dedup = [b for b in dict.fromkeys(raw) if b in bank_set]
        if dedup:
            return dedup
    banks_map = round_meta.get("banks", {})
    from_roles = [b for b in banks if str(banks_map.get(b, {}).get("role", "")) == "source_bank"]
    if from_roles:
        return from_roles
    return [SOURCE_BANK] if SOURCE_BANK in bank_set else ([banks[0]] if banks else [])


def compute_round_weights(
    weighting_mode: str,
    source_boost_factor: float,
    round_meta: dict[str, Any],
    client_ns: Sequence[int],
    banks: Sequence[str] = ALL_BANKS,
    source_banks: Optional[Union[str, Sequence[str]]] = None,
) -> list[float]:
    """
    Compute normalized CKKS-compatible linear aggregation weights for one FL round.

    Use: Implements `"sample"` (`n_i / sum(n)`), `"equal"` (`1 / K`), and `"source_boost"`
         (`"equal"` pre-confirmation `R1..R4`, scaled boost on source bank(s) with confirmed
         emerging target rows post-confirmation `R5..R8`).
    How it works: Inspects `weighting_mode`, resolved source banks, and `emerging_target_rows` /
                  `emerging_ato_rows` inside `round_meta["banks"]`, constructs positive weights
                  aligned to `banks`, and normalizes to sum to `1.0`.
    Concepts: Counteracting rare-client FedAvg dilution via configurable CKKS-compatible weights.
    Places used: `run_fedprox_fl_rounds()`, `run_stage5_tuning.py`, unit tests.
    Output: Before: mode, boost factor, round metadata, client counts. After: normalized weight list.
    """
    if weighting_mode == "sample":
        raw = [float(n_i) for n_i in client_ns]
    elif weighting_mode == "equal":
        raw = [1.0 for _ in banks]
    elif weighting_mode == "source_boost":
        src_banks = set(_resolve_round_source_banks(round_meta, banks, source_banks=source_banks))
        confirmed_by_src = {
            b: int(
                round_meta["banks"][b].get(
                    "emerging_target_rows",
                    round_meta["banks"][b].get("emerging_ato_rows", 0),
                )
            )
            for b in src_banks
            if b in round_meta.get("banks", {})
        }
        if any(cnt > 0 for cnt in confirmed_by_src.values()):
            raw = [
                float(source_boost_factor) if (bank in src_banks and confirmed_by_src.get(bank, 0) > 0) else 1.0
                for bank in banks
            ]
        else:
            raw = [1.0 for _ in banks]
    else:
        raise ValueError(f"Unknown weighting_mode '{weighting_mode}'.")

    total_w = float(sum(raw))
    if total_w <= 0.0:
        raise ValueError("Aggregation weights must sum to a positive value.")
    return [float(w / total_w) for w in raw]


def run_fedprox_fl_rounds(
    manifest_dict: dict[str, Any],
    round_datasets: dict[tuple[str, str], BankTransactionDataset],
    init_ckpt: str,
    fl_cfg: dict[str, Any],
    seed: int,
    batch_size: Optional[int] = None,
    weight_decay: Optional[float] = None,
    rounds: Sequence[str] = ROUND_IDS,
    banks: Sequence[str] = ALL_BANKS,
    round_callback: Optional[Callable[[str, dict[str, Any], FedShieldMLP, dict[str, dict[str, Any]]], None]] = None,
    weight_fn: Optional[Callable[[str, float, dict[str, Any], Sequence[int]], list[float]]] = None,
    source_banks: Optional[Union[str, Sequence[str]]] = None,
) -> FedShieldMLP:
    """
    Execute the seeded multi-round FedProx/FedAvg simulation loop (`R1..R8`) and return the final model.

    Use: Single shared federated round execution engine across Stage 5 tuning, Stage 5 evaluation,
         and Stage 6 production model export so client seeding and aggregation never diverge.
    How it works: Loads `init_ckpt`, iterates `rounds`, clones global weights into each bank's
                  `FedShieldMLP`, trains locally with `c_seed = seed * 1000 + r_idx * 10 + c_idx` via
                  `train_dataset_epochs_prox`, aggregates float64 vectors using `compute_round_weights`,
                  updates `global_model`, and optionally invokes `round_callback(rid, round_meta, global_model, client_meta)`.
    Concepts: Synchronous horizontal cross-silo FedAvg/FedProx with scalar-linear aggregation.
    Places used: `run_stage5_tuning.py`, `run_stage5_evaluation.py`, `export_stage6_package.py`.
    Output: Before: manifest, cached round datasets, checkpoint, FL config, seed. After: eval-mode `FedShieldMLP` (`R8`).
    """
    weighting_mode = str(fl_cfg["weighting_mode"])
    source_boost = float(fl_cfg["source_boost_factor"])
    fedprox_mu = float(fl_cfg["fedprox_mu"])
    lr = float(fl_cfg["lr"])
    local_epochs = int(fl_cfg["local_epochs"])
    max_pos_weight = float(fl_cfg["max_pos_weight"])
    eff_batch_size = int(batch_size if batch_size is not None else fl_cfg["batch_size"])
    eff_weight_decay = float(weight_decay if weight_decay is not None else fl_cfg["weight_decay"])
    eff_sources = source_banks if source_banks is not None else manifest_dict.get("source_banks")

    global_model = FedShieldMLP.load_checkpoint(init_ckpt, map_location="cpu")
    mcfg = global_model.get_config()

    for r_idx, rid in enumerate(rounds, start=1):
        global_vec = global_model.get_parameters_vector()
        round_meta = manifest_dict["rounds"][rid]
        client_vecs: list[np.ndarray] = []
        client_ns: list[int] = []
        client_meta: dict[str, dict[str, Any]] = {}

        for c_idx, bank in enumerate(banks):
            c_seed = int(seed) * 1000 + r_idx * 10 + c_idx
            ds = round_datasets[(rid, bank)]
            pos_w = compute_pos_weight(ds.y, max_weight=max_pos_weight)

            client_model = FedShieldMLP(
                input_dim=int(mcfg["input_dim"]),
                hidden_dims=tuple(int(h) for h in mcfg["hidden_dims"]),
                dropout=float(mcfg["dropout"]),
            )
            client_model.set_parameters_vector(global_vec)
            train_dataset_epochs_prox(
                model=client_model,
                dataset=ds,
                pos_weight=pos_w,
                epochs=local_epochs,
                lr=lr,
                weight_decay=eff_weight_decay,
                batch_size=eff_batch_size,
                seed=c_seed,
                fedprox_mu=fedprox_mu,
            )

            n_i = int(len(ds))
            client_vecs.append(client_model.get_parameters_vector().astype(np.float64))
            client_ns.append(n_i)
            bank_m_info = round_meta["banks"][bank]
            emg_cnt = int(bank_m_info.get("emerging_target_rows", bank_m_info.get("emerging_ato_rows", 0)))
            client_meta[bank] = {
                "n_samples": n_i,
                "pos_weight": round(float(pos_w), 4),
                "emerging_ato_rows": emg_cnt,
                "emerging_target_rows": emg_cnt,
                "known_fraud_rows": int(bank_m_info["known_fraud_rows"]),
                "genuine_rows": int(bank_m_info["genuine_rows"]),
            }

        if weight_fn is not None:
            weights = weight_fn(weighting_mode, source_boost, round_meta, client_ns)
        else:
            weights = compute_round_weights(
                weighting_mode,
                source_boost,
                round_meta,
                client_ns,
                banks=banks,
                source_banks=eff_sources,
            )
        for bank, w_i in zip(banks, weights):
            client_meta[bank]["aggregation_weight"] = round(float(w_i), 6)

        agg_vec = np.sum([w_i * vec for w_i, vec in zip(weights, client_vecs)], axis=0).astype(np.float32)
        global_model.set_parameters_vector(agg_vec)

        if round_callback is not None:
            round_callback(rid, round_meta, global_model, client_meta)

    global_model.to("cpu")
    global_model.eval()
    return global_model


_train_dataset_epochs_prox = train_dataset_epochs_prox
_compute_round_weights = compute_round_weights
_prepare_scaled_val_scopes = prepare_scaled_scopes
run_federated_rounds = run_fedprox_fl_rounds
