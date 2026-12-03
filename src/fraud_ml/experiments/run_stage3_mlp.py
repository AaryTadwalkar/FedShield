"""
run_stage3_mlp.py — Stage 3 Phase 3.2 & 3.3 PyTorch MLP selection, training, and exports.

What this file does:
    Executes the full Stage 3 neural pipeline on `dataset_v2` (strictly `train` -> `val`,
    never touching `test` via `include_test=False`):
      1. Compares FL-safe MLP candidates `(64, 32)` vs `(32, 16)` on Centralized `val` AUPRC.
      2. Exports deterministic initialization (`initial_mlp_v1.pt`), `mlp_config_v1.json`,
         and a 32-sample PyTorch test batch (`test_batch_v1.pt`) for Person 2.
      3. Trains 5 bank-local MLPs (`SBI`, `HDFC`, `ICICI`, `Axis`, `Kotak`) using private
         per-bank `CausalPreprocessor` fits and evaluates each on bank-local `val`.
      4. Trains the Centralized reference MLP (`NON-PRIVATE POOLED REFERENCE`), saves all
         checkpoints to `models_export/stage3_checkpoints/`, exports `provisional_mlp_v1/`
         (`provisional: true`), and saves `evaluation/results/stage3_mlp_results.json`.

Overall design:
    Shares one unified training/evaluation helper across candidate comparison, bank-local silos,
    and centralized reference runs so optimizer, loss weighting, best-val checkpointing, and
    configurable `max_fpr` validation thresholding remain identical, with portable repo-relative
    artifact paths recorded in JSON outputs.

Elements:
    _ROOT, DEFAULT_V2_DIR, DEFAULT_HANDOFF_P2_DIR, DEFAULT_CKPT_DIR, DEFAULT_PROVISIONAL_DIR,
    DEFAULT_OUTPUT_JSON, BANKS, CANDIDATE_HIDDEN_DIMS, FPR_TARGETS
    set_global_seed(seed) -> None
    _rel_repo_path(path) -> str
    _write_json(path, payload) -> None
    _score_loader(model, val_loader) -> tuple[np.ndarray, np.ndarray]
    train_and_evaluate_mlp(...) -> dict
    _export_p2_handoff(...) -> dict
    _summarize_local_banks(local_results, max_fpr=0.02) -> dict
    _verify_provisional_cpu_inference(provisional_dir, v2_dir) -> dict
    run_stage3_mlp(...) -> dict
    _print_summary(res) -> None
    main(argv=None) -> None

Final output:
    Checkpoints, Person 2 handoff artifacts, Person 3 provisional package, and JSON results.
"""

import argparse
import copy
import json
import math
import os
import random
import time
from typing import Any, Optional, Sequence

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from src.fraud_ml.data.preprocessing import CausalPreprocessor
from src.fraud_ml.data.splits import load_bank_split, load_centralized_split
from src.fraud_ml.data.torch_loaders import (
    compute_pos_weight,
    create_bank_dataloader,
    create_centralized_dataloader,
)
from src.fraud_ml.evaluation.metrics import (
    compute_per_pattern_recall,
    evaluate_binary_predictions,
    select_threshold_for_max_fpr,
)
from src.fraud_ml.features.feature_engineering import FEATURE_COLUMNS, FEATURE_CONTRACT_VERSION
from src.fraud_ml.models.inference import FedShieldInferenceService
from src.fraud_ml.models.mlp import FedShieldMLP

_ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
DEFAULT_V2_DIR = os.path.join(_ROOT, "data", "versions", "dataset_v2")
DEFAULT_HANDOFF_P2_DIR = os.path.join(_ROOT, "models_export", "handoff_p2")
DEFAULT_CKPT_DIR = os.path.join(_ROOT, "models_export", "stage3_checkpoints")
DEFAULT_PROVISIONAL_DIR = os.path.join(_ROOT, "models_export", "provisional_mlp_v1")
DEFAULT_OUTPUT_JSON = os.path.join(_ROOT, "evaluation", "results", "stage3_mlp_results.json")

BANKS: list[str] = ["SBI", "HDFC", "ICICI", "Axis", "Kotak"]
CANDIDATE_HIDDEN_DIMS: tuple[tuple[int, ...], ...] = ((64, 32), (32, 16))
FPR_TARGETS: tuple[float, ...] = (0.01, 0.02, 0.05)


def set_global_seed(seed: int = 42) -> None:
    """
    Seed Python, NumPy, and PyTorch RNGs deterministically for reproducible CPU runs.

    Use: Guarantees identical initial weights, batch ordering, and dropout masks across reruns.
    How it works: Seeds `random`, `np.random`, and `torch` CPU/CUDA RNGs.
    Concepts: Deterministic experiment reproducibility.
    Places used: run_stage3_mlp(), candidate comparison, per-bank & centralized training.
    Output: Before: unseeded RNG state. After: fixed deterministic RNG state for `seed`.
    """
    random.seed(int(seed))
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))


def _rel_repo_path(path: str) -> str:
    """
    Convert a filesystem path into a portable POSIX repo-relative string when inside `_ROOT`.

    Use: Keeps `stage3_mlp_results.json` free of machine-specific `C:\\college\\...` paths.
    How it works: Resolves `os.path.abspath(path)` and computes `os.path.relpath(..., _ROOT)`
                  using forward slashes, falling back to POSIX absolute path when outside `_ROOT`.
    Concepts: Portable experiment metadata serialization across workstations and OS shells.
    Places used: `_export_p2_handoff()`, `run_stage3_mlp()`.
    Output: Before: filesystem path string. After: POSIX repo-relative path string.
    """
    abs_p = os.path.abspath(path)
    try:
        rel = os.path.relpath(abs_p, _ROOT)
    except ValueError:
        return abs_p.replace("\\", "/")
    if rel.startswith(".."):
        return abs_p.replace("\\", "/")
    return rel.replace("\\", "/")


def _write_json(path: str, payload: dict[str, Any]) -> None:
    """
    Serialize a dictionary cleanly to indented UTF-8 JSON on disk.

    Use: Shared artifact writer for `mlp_config_v1.json`, `model_config.json`,
         `threshold_config.json`, and `stage3_mlp_results.json`.
    How it works: Creates missing parent directories via `os.makedirs(..., exist_ok=True)` and
                  writes formatted JSON with `indent=2`.
    Concepts: Reproducible JSON artifact persistence.
    Places used: `_export_p2_handoff()`, `run_stage3_mlp()`.
    Output: Before: target path & payload dict. After: formatted JSON file written to disk.
    """
    parent = os.path.dirname(os.path.abspath(path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)


@torch.no_grad()
def _score_loader(model: FedShieldMLP, val_loader: torch.utils.data.DataLoader) -> tuple[np.ndarray, np.ndarray]:
    """
    Run gradient-free CPU evaluation inference over `val_loader`.

    Use: Collects aligned 1-D labels and sigmoid fraud probabilities for validation metrics.
    How it works: Switches `model.eval()`, iterates over `(xb, yb)` batches under
                  `torch.no_grad()`, applies `torch.sigmoid(model(xb))`, and concatenates arrays.
    Concepts: Deterministic eval-mode probability scoring without gradient tracking.
    Places used: `train_and_evaluate_mlp()`.
    Output: Before: `FedShieldMLP` & DataLoader. After: `(int64 y_true, float64 y_prob)` tuple.
    """
    model.eval()
    probs_list: list[np.ndarray] = []
    targets_list: list[np.ndarray] = []
    for xb, yb in val_loader:
        logits = model(xb)
        probs = torch.sigmoid(logits).squeeze(-1).cpu().numpy()
        probs_list.append(probs)
        targets_list.append(yb.squeeze(-1).cpu().numpy())
    y_true = np.concatenate(targets_list, axis=0).astype(np.int64)
    y_prob = np.concatenate(probs_list, axis=0).astype(np.float64)
    return y_true, y_prob


def train_and_evaluate_mlp(
    model: FedShieldMLP,
    train_loader: torch.utils.data.DataLoader,
    val_loader: torch.utils.data.DataLoader,
    m_val_df: pd.DataFrame,
    pos_weight: float,
    epochs: int = 15,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    max_fpr: float = 0.02,
) -> dict[str, Any]:
    """
    Train a `FedShieldMLP` on `train_loader` and evaluate strictly on `val_loader`.

    Use: Unified training and validation loop for candidate comparison, local banks, and
         the centralized reference model.
    How it works: Validates `epochs >= 1` and `max_fpr` in `[0, 1]`, optimizes
                  `BCEWithLogitsLoss(pos_weight)` via AdamW for `epochs` epochs, evaluates
                  `val` AUPRC after every epoch, restores the highest-val-AUPRC `state_dict`,
                  calibrates the `max_fpr` decision threshold on `val`, and computes full
                  `evaluate_binary_predictions` + `compute_per_pattern_recall`.
    Concepts: Imbalanced BCE training, validation-only early-best selection, fixed-FPR calibration.
    Places used: run_stage3_mlp().
    Output: Before: initialized model & train/val loaders. After: dict with trained model & metrics.
    """
    if isinstance(epochs, (bool, np.bool_)) or int(epochs) < 1:
        raise ValueError(f"epochs must be >= 1, got {epochs!r}.")
    if isinstance(max_fpr, (bool, np.bool_)) or not math.isfinite(float(max_fpr)) or not (0.0 <= float(max_fpr) <= 1.0):
        raise ValueError(f"max_fpr must be finite and in [0.0, 1.0], got {max_fpr!r}.")

    n_epochs = int(epochs)
    target_fpr = float(max_fpr)
    eval_fpr_targets = tuple(dict.fromkeys([*FPR_TARGETS, target_fpr]))

    t0 = time.perf_counter()
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([float(pos_weight)], dtype=torch.float32))
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(lr), weight_decay=float(weight_decay))

    best_ap = -1.0
    best_epoch = 1
    best_state = copy.deepcopy(model.state_dict())
    epoch_history: list[dict[str, float | int]] = []

    for epoch in range(1, n_epochs + 1):
        model.train()
        running_loss = 0.0
        n_seen = 0
        for xb, yb in train_loader:
            optimizer.zero_grad(set_to_none=True)
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()
            bs = int(xb.shape[0])
            running_loss += float(loss.item()) * bs
            n_seen += bs

        y_val_true, y_val_prob = _score_loader(model, val_loader)
        val_summary = evaluate_binary_predictions(
            y_val_true,
            y_val_prob,
            threshold=0.5,
            fpr_targets=(target_fpr,),
        )
        epoch_ap = float(val_summary["average_precision"])
        epoch_roc = float(val_summary["roc_auc"])
        train_loss = float(running_loss / max(n_seen, 1))

        epoch_history.append({
            "epoch": epoch,
            "train_loss": round(train_loss, 6),
            "val_ap": round(epoch_ap, 6),
            "val_roc_auc": round(epoch_roc, 6),
        })
        if epoch_ap > best_ap:
            best_ap = epoch_ap
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_state, strict=True)
    model.eval()
    fit_time = float(time.perf_counter() - t0)

    y_val_true, y_val_prob = _score_loader(model, val_loader)
    thr_info = select_threshold_for_max_fpr(y_val_true, y_val_prob, max_fpr=target_fpr)
    val_metrics = evaluate_binary_predictions(
        y_val_true,
        y_val_prob,
        threshold=thr_info["threshold"],
        fpr_targets=eval_fpr_targets,
    )
    pattern_recall = compute_per_pattern_recall(y_val_prob, m_val_df, threshold=thr_info["threshold"])

    return {
        "model": model,
        "best_epoch": int(best_epoch),
        "best_val_ap": float(best_ap),
        "final_val_ap": float(epoch_history[-1]["val_ap"]),
        "fit_time_sec": round(fit_time, 3),
        "threshold_selection": thr_info,
        "val_metrics": val_metrics,
        "val_per_pattern_recall": pattern_recall,
        "epoch_history": epoch_history,
    }


def _export_p2_handoff(
    v2_dir: str,
    handoff_dir: str,
    best_hidden_dims: tuple[int, ...],
    dropout: float,
    seed: int,
    lr: float,
    weight_decay: float,
    batch_size: int,
    epochs: int,
    max_pos_weight: float,
    candidate_records: list[dict[str, Any]],
) -> dict[str, Any]:
    """
    Export deterministic initial MLP weights, architecture config, and 32-sample test batch.

    Use: Delivers everything Person 2 needs to initialize Flower FedAvg and TenSEAL CKKS clients.
    How it works: Seeds `seed`, creates initial `FedShieldMLP`, saves `initial_mlp_v1.pt` and
                  `mlp_config_v1.json`, builds a balanced 32-row train-split tensor batch scaled
                  via federated `CausalPreprocessor.from_federated_stats`, verifies round-trips,
                  and returns portable repo-relative artifact paths.
    Concepts: Reproducible FL initialization and zero-test-leakage verification fixture.
    Places used: run_stage3_mlp().
    Output: Before: selected architecture specs. After: dict of repo-relative paths and checks.
    """
    os.makedirs(handoff_dir, exist_ok=True)
    set_global_seed(seed)
    init_model = FedShieldMLP(
        input_dim=len(FEATURE_COLUMNS),
        hidden_dims=best_hidden_dims,
        dropout=dropout,
    )

    init_ckpt_path = os.path.join(handoff_dir, "initial_mlp_v1.pt")
    init_model.save_checkpoint(
        init_ckpt_path,
        extra_meta={
            "seed": seed,
            "selected_by": "centralized_val_average_precision",
            "provisional": False,
            "note": "Deterministic global initialization shared across all 5 bank FL clients.",
        },
    )

    reloaded = FedShieldMLP.load_checkpoint(init_ckpt_path, map_location="cpu")
    vec_before = init_model.get_parameters_vector()
    vec_after = reloaded.get_parameters_vector()
    ckpt_roundtrip_diff = float(np.max(np.abs(vec_before - vec_after)))
    reloaded.set_parameters_vector(vec_before)
    vec_roundtrip_diff = float(np.max(np.abs(reloaded.get_parameters_vector() - vec_before)))

    mlp_cfg_path = os.path.join(handoff_dir, "mlp_config_v1.json")
    mlp_cfg = {
        "model_version": "1.0.0",
        "architecture": "FedShieldMLP",
        "dataset_version": "dataset_v2",
        "feature_contract_version": FEATURE_CONTRACT_VERSION,
        "feature_columns": list(FEATURE_COLUMNS),
        "input_dim": len(FEATURE_COLUMNS),
        "hidden_dims": list(best_hidden_dims),
        "dropout": float(dropout),
        "output_dim": 1,
        "activation": "ReLU",
        "normalization": None,
        "n_parameters": init_model.count_parameters(),
        "ckks_compatibility": {
            "batch_norm_present": False,
            "state_buffers_count": len(list(init_model.buffers())),
            "flat_parameter_vector_len": init_model.count_parameters(),
            "fits_poly_modulus_degree_8192_single_ct": init_model.count_parameters() <= 4096,
            "fits_poly_modulus_degree_16384_single_ct": init_model.count_parameters() <= 8192,
        },
        "training_defaults": {
            "optimizer": "AdamW",
            "lr": float(lr),
            "weight_decay": float(weight_decay),
            "loss": "BCEWithLogitsLoss",
            "max_pos_weight": float(max_pos_weight),
            "batch_size": int(batch_size),
            "local_or_baseline_epochs": int(epochs),
            "seed": int(seed),
        },
        "candidate_comparison_val": candidate_records,
    }
    _write_json(mlp_cfg_path, mlp_cfg)

    # Construct deterministic 32-sample train-split batch (16 fraud + 16 genuine) using federated stats
    local_stats = [
        CausalPreprocessor.compute_local_stats(load_bank_split(v2_dir, bank, "train", include_test=False)[0])
        for bank in BANKS
    ]
    fed_prep = CausalPreprocessor.from_federated_stats(local_stats)
    x_tr_df, y_tr_df, _ = load_centralized_split(v2_dir, "train", include_test=False)
    y_np = y_tr_df["label"].to_numpy(dtype=np.int64)
    pos_idx = np.where(y_np == 1)[0][:16]
    neg_idx = np.where(y_np == 0)[0][:16]
    batch_idx = np.concatenate([pos_idx, neg_idx])

    x_batch_np = fed_prep.transform(x_tr_df.iloc[batch_idx].reset_index(drop=True), dtype=np.float32)
    y_batch_np = y_np[batch_idx].astype(np.float32).reshape(-1, 1)
    x_batch_t = torch.from_numpy(x_batch_np)
    y_batch_t = torch.from_numpy(y_batch_np)

    init_model.eval()
    with torch.no_grad():
        sample_logits = init_model(x_batch_t)
        sample_loss = float(nn.BCEWithLogitsLoss()(sample_logits, y_batch_t).item())

    test_batch_path = os.path.join(handoff_dir, "test_batch_v1.pt")
    torch.save(
        {
            "X": x_batch_t,
            "y": y_batch_t,
            "feature_columns": list(FEATURE_COLUMNS),
            "source_split": "train",
            "n_samples": int(x_batch_t.shape[0]),
            "n_positives": int((y_batch_np == 1).sum()),
            "n_negatives": int((y_batch_np == 0).sum()),
            "sample_logits_shape": list(sample_logits.shape),
            "initial_bce_loss": sample_loss,
        },
        test_batch_path,
    )

    return {
        "initial_weights_path": _rel_repo_path(init_ckpt_path),
        "mlp_config_path": _rel_repo_path(mlp_cfg_path),
        "test_batch_path": _rel_repo_path(test_batch_path),
        "checkpoint_roundtrip_max_diff": ckpt_roundtrip_diff,
        "vector_roundtrip_max_diff": vec_roundtrip_diff,
        "test_batch_shape": list(x_batch_t.shape),
        "test_batch_logits_shape": list(sample_logits.shape),
        "test_batch_initial_loss": round(sample_loss, 6),
    }


def _summarize_local_banks(
    local_results: dict[str, dict[str, Any]],
    max_fpr: float = 0.02,
) -> dict[str, Any]:
    """
    Aggregate cross-bank mean, std, best-bank, and worst-bank MLP validation metrics.

    Use: Summarizes private 5-bank local MLP validation spread and worst-client floor.
    How it works: Collects `average_precision`, `roc_auc`, operating recall at target `max_fpr`
                  (plus 2% reference), and operating `f1` per bank in `BANKS`, identifying
                  best/worst banks and computing sample means and standard deviations.
    Concepts: Cross-silo equity and worst-bank performance benchmarking.
    Places used: `run_stage3_mlp()`.
    Output: Before: per-bank MLP evaluation results dict. After: cross-bank summary statistics dict.
    """
    aps = {b: local_results[b]["val_metrics"]["average_precision"] for b in BANKS}
    rocs = {b: local_results[b]["val_metrics"]["roc_auc"] for b in BANKS}
    r_target = {b: local_results[b]["threshold_selection"]["val_recall"] for b in BANKS}
    r2s = {b: local_results[b]["val_metrics"]["recall_at_fpr"]["0.02"]["recall"] for b in BANKS}
    f1s = {b: local_results[b]["val_metrics"]["f1"] for b in BANKS}

    worst_ap_bank = min(aps, key=aps.get)
    best_ap_bank = max(aps, key=aps.get)
    worst_rt_bank = min(r_target, key=r_target.get)
    best_rt_bank = max(r_target, key=r_target.get)
    worst_r2_bank = min(r2s, key=r2s.get)
    best_r2_bank = max(r2s, key=r2s.get)

    return {
        "max_fpr_budget": float(max_fpr),
        "mean_ap": float(np.mean(list(aps.values()))),
        "std_ap": float(np.std(list(aps.values()))),
        "min_ap": float(aps[worst_ap_bank]),
        "worst_bank_ap": worst_ap_bank,
        "max_ap": float(aps[best_ap_bank]),
        "best_bank_ap": best_ap_bank,
        "mean_roc_auc": float(np.mean(list(rocs.values()))),
        "std_roc_auc": float(np.std(list(rocs.values()))),
        "mean_recall_at_target_fpr": float(np.mean(list(r_target.values()))),
        "std_recall_at_target_fpr": float(np.std(list(r_target.values()))),
        "min_recall_at_target_fpr": float(r_target[worst_rt_bank]),
        "worst_bank_recall_at_target_fpr": worst_rt_bank,
        "max_recall_at_target_fpr": float(r_target[best_rt_bank]),
        "best_bank_recall_at_target_fpr": best_rt_bank,
        "mean_recall_at_2pct_fpr": float(np.mean(list(r2s.values()))),
        "std_recall_at_2pct_fpr": float(np.std(list(r2s.values()))),
        "min_recall_at_2pct_fpr": float(r2s[worst_r2_bank]),
        "worst_bank_recall_at_2pct_fpr": worst_r2_bank,
        "max_recall_at_2pct_fpr": float(r2s[best_r2_bank]),
        "best_bank_recall_at_2pct_fpr": best_r2_bank,
        "mean_f1": float(np.mean(list(f1s.values()))),
    }


def _verify_provisional_cpu_inference(provisional_dir: str, v2_dir: str) -> dict[str, Any]:
    """
    Verify the exported provisional package on CPU against Person 3 parity fixtures.

    Use: Confirms `FedShieldInferenceService` loads `provisional_mlp_v1` cleanly on CPU and
         scores both ordered feature vectors and cold-start raw transaction payloads.
    How it works: Instantiates `FedShieldInferenceService(provisional_dir)`, loads
                  `sample_features_p3.json`, invokes `predict_from_features` and
                  `predict_transaction(..., prior_history_df=None)` on every sample, and
                  summarizes flagged counts and prediction previews.
    Concepts: Train-serving CPU inference verification under `provisional=True`.
    Places used: `run_stage3_mlp()`.
    Output: Before: provisional export & dataset_v2 paths. After: verification summary dict.
    """
    service = FedShieldInferenceService(provisional_dir)
    p3_path = os.path.join(v2_dir, "handoffs", "sample_features_p3.json")
    with open(p3_path, "r", encoding="utf-8") as fh:
        samples = json.load(fh)

    feature_preds = []
    tx_preds = []
    for item in samples:
        fp = service.predict_from_features(item["bank_local_features_ordered"])
        tp = service.predict_transaction(item["transaction"], prior_history_df=None)
        feature_preds.append({
            "transaction_id": item["transaction"]["transaction_id"],
            "example_category": item["example_category"],
            **fp,
        })
        tx_preds.append({
            "transaction_id": item["transaction"]["transaction_id"],
            "example_category": item["example_category"],
            **tp,
        })

    n_flagged_from_features = sum(1 for p in feature_preds if p["decision"] == "FRAUD")
    return {
        "n_samples_scored": len(samples),
        "model_version": service.model_version,
        "provisional": service.provisional,
        "threshold": service.threshold,
        "n_flagged_fraud_from_features": n_flagged_from_features,
        "sample_feature_predictions_preview": feature_preds[:3],
        "sample_fraud_feature_predictions_preview": [
            p for p in feature_preds if p["example_category"].startswith("pattern:")
        ][:4],
        "sample_cold_start_tx_predictions_preview": tx_preds[:2],
    }


def run_stage3_mlp(
    v2_dir: str = DEFAULT_V2_DIR,
    handoff_p2_dir: str = DEFAULT_HANDOFF_P2_DIR,
    ckpt_dir: str = DEFAULT_CKPT_DIR,
    provisional_dir: str = DEFAULT_PROVISIONAL_DIR,
    output_json: str = DEFAULT_OUTPUT_JSON,
    seed: int = 42,
    epochs: int = 15,
    batch_size: int = 256,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    dropout: float = 0.15,
    max_pos_weight: float = 50.0,
    max_fpr: float = 0.02,
) -> dict[str, Any]:
    """
    Run end-to-end Stage 3 Phase 3.2 & 3.3 MLP selection, local/centralized training, and exports.

    Use: Primary programmatic & CLI entrypoint for Stage 3 MLP experiments and handoffs.
    How it works:
        1. Validates `epochs >= 1`, `batch_size >= 1`, and finite `max_fpr` in `[0, 1]`.
        2. Fits Centralized `CausalPreprocessor` on `train`, compares `(64, 32)` vs `(32, 16)`
           on Centralized `val` AUPRC, and picks the best architecture.
        3. Exports deterministic initial weights, config, and test batch to `handoff_p2/`.
        4. Trains 5 private bank-local MLPs (starting from `initial_mlp_v1.pt` with per-bank
           `CausalPreprocessor`) and evaluates each on bank-local `val`.
        5. Trains the Centralized reference MLP (flagged NON-PRIVATE POOLED REFERENCE), saves all
           checkpoints, exports `provisional_mlp_v1/`, verifies CPU inference, and writes JSON
           using portable repo-relative artifact paths.
    Concepts: FL-compatible neural architecture selection without test-split leakage.
    Places used: CLI `python -m src.fraud_ml.experiments.run_stage3_mlp`.
    Output: Before: `dataset_v2` paths & hyperparameters. After: complete results dictionary & files.
    """
    if isinstance(epochs, (bool, np.bool_)) or int(epochs) < 1:
        raise ValueError(f"epochs must be >= 1, got {epochs!r}.")
    if isinstance(batch_size, (bool, np.bool_)) or int(batch_size) < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size!r}.")
    if isinstance(max_fpr, (bool, np.bool_)) or not math.isfinite(float(max_fpr)) or not (0.0 <= float(max_fpr) <= 1.0):
        raise ValueError(f"max_fpr must be finite and in [0.0, 1.0], got {max_fpr!r}.")

    n_epochs = int(epochs)
    bs = int(batch_size)
    target_fpr = float(max_fpr)

    os.makedirs(ckpt_dir, exist_ok=True)

    # 1. Candidate architecture comparison on Centralized val AUPRC (strictly train -> val)
    x_c_tr, y_c_tr, _ = load_centralized_split(v2_dir, "train", include_test=False)
    _, _, m_c_va = load_centralized_split(v2_dir, "val", include_test=False)

    cent_prep = CausalPreprocessor().fit(x_c_tr)
    cent_pos_weight = compute_pos_weight(y_c_tr, max_weight=max_pos_weight)

    candidate_records: list[dict[str, Any]] = []
    candidate_runs: list[tuple[tuple[int, ...], dict[str, Any]]] = []
    for h_dims in CANDIDATE_HIDDEN_DIMS:
        set_global_seed(seed)
        c_train_loader = create_centralized_dataloader(
            v2_dir, "train", cent_prep, batch_size=bs, shuffle=True, include_test=False, seed=seed
        )
        c_val_loader = create_centralized_dataloader(
            v2_dir, "val", cent_prep, batch_size=bs, shuffle=False, include_test=False
        )
        cand_model = FedShieldMLP(input_dim=len(FEATURE_COLUMNS), hidden_dims=h_dims, dropout=dropout)
        res = train_and_evaluate_mlp(
            model=cand_model,
            train_loader=c_train_loader,
            val_loader=c_val_loader,
            m_val_df=m_c_va,
            pos_weight=cent_pos_weight,
            epochs=n_epochs,
            lr=lr,
            weight_decay=weight_decay,
            max_fpr=target_fpr,
        )
        rec = {
            "hidden_dims": list(h_dims),
            "n_parameters": cand_model.count_parameters(),
            "best_epoch": res["best_epoch"],
            "best_val_ap": res["best_val_ap"],
            "final_val_ap": res["final_val_ap"],
            "val_roc_auc": res["val_metrics"]["roc_auc"],
            "target_max_fpr": target_fpr,
            "val_recall_at_target_fpr": res["threshold_selection"]["val_recall"],
            "val_recall_at_2pct_fpr": res["val_metrics"]["recall_at_fpr"]["0.02"]["recall"],
            "val_threshold": res["threshold_selection"]["threshold"],
            "fit_time_sec": res["fit_time_sec"],
            "epoch_history": res["epoch_history"],
        }
        candidate_records.append(rec)
        candidate_runs.append((h_dims, res))

    # Select best candidate by Centralized val AUPRC (tie-break by smaller parameter count)
    best_idx = max(
        range(len(candidate_records)),
        key=lambda i: (candidate_records[i]["best_val_ap"], -candidate_records[i]["n_parameters"]),
    )
    best_hidden_dims = CANDIDATE_HIDDEN_DIMS[best_idx]
    best_cent_run = candidate_runs[best_idx][1]

    # 2. Export deterministic initial weights, config, and test batch for Person 2
    p2_handoff = _export_p2_handoff(
        v2_dir=v2_dir,
        handoff_dir=handoff_p2_dir,
        best_hidden_dims=best_hidden_dims,
        dropout=dropout,
        seed=seed,
        lr=lr,
        weight_decay=weight_decay,
        batch_size=bs,
        epochs=n_epochs,
        max_pos_weight=max_pos_weight,
        candidate_records=candidate_records,
    )
    init_ckpt_path = os.path.join(handoff_p2_dir, "initial_mlp_v1.pt")

    # 3. Train 5 bank-local MLPs starting from identical initial_mlp_v1.pt
    local_results: dict[str, dict[str, Any]] = {}
    for bank in BANKS:
        x_b_tr, y_b_tr, _ = load_bank_split(v2_dir, bank, "train", include_test=False)
        _, y_b_va, m_b_va = load_bank_split(v2_dir, bank, "val", include_test=False)

        b_prep = CausalPreprocessor().fit(x_b_tr)
        b_pos_weight = compute_pos_weight(y_b_tr, max_weight=max_pos_weight)

        set_global_seed(seed)
        b_train_loader = create_bank_dataloader(
            v2_dir, bank, "train", b_prep, batch_size=bs, shuffle=True, include_test=False, seed=seed
        )
        b_val_loader = create_bank_dataloader(
            v2_dir, bank, "val", b_prep, batch_size=bs, shuffle=False, include_test=False
        )
        b_model = FedShieldMLP.load_checkpoint(init_ckpt_path, map_location="cpu")
        b_res = train_and_evaluate_mlp(
            model=b_model,
            train_loader=b_train_loader,
            val_loader=b_val_loader,
            m_val_df=m_b_va,
            pos_weight=b_pos_weight,
            epochs=n_epochs,
            lr=lr,
            weight_decay=weight_decay,
            max_fpr=target_fpr,
        )

        b_ckpt_path = os.path.join(ckpt_dir, f"local_{bank}_mlp.pt")
        b_prep_path = os.path.join(ckpt_dir, f"local_{bank}_preprocessor.json")
        b_prep.save(b_prep_path)
        b_res["model"].save_checkpoint(
            b_ckpt_path,
            extra_meta={
                "bank_id": bank,
                "training_scope": "BANK-LOCAL SILO ONLY",
                "seed": seed,
                "best_epoch": b_res["best_epoch"],
                "pos_weight": b_pos_weight,
                "val_ap": b_res["val_metrics"]["average_precision"],
                "val_roc_auc": b_res["val_metrics"]["roc_auc"],
                "val_threshold": b_res["threshold_selection"]["threshold"],
            },
        )

        n_tr_pos = int((y_b_tr["label"].to_numpy() == 1).sum())
        n_va_pos = int((y_b_va["label"].to_numpy() == 1).sum())
        local_results[bank] = {
            "bank_id": bank,
            "training_scope": "BANK-LOCAL SILO ONLY",
            "n_train": int(len(x_b_tr)),
            "n_train_pos": n_tr_pos,
            "n_val": int(len(y_b_va)),
            "n_val_pos": n_va_pos,
            "pos_weight": round(b_pos_weight, 4),
            "best_epoch": b_res["best_epoch"],
            "fit_time_sec": b_res["fit_time_sec"],
            "threshold_selection": b_res["threshold_selection"],
            "val_metrics": b_res["val_metrics"],
            "val_per_pattern_recall": b_res["val_per_pattern_recall"],
            "checkpoint_path": _rel_repo_path(b_ckpt_path),
            "preprocessor_path": _rel_repo_path(b_prep_path),
        }

    # 4. Save Centralized Reference checkpoint (NON-PRIVATE POOLED REFERENCE) + provisional package
    cent_ckpt_path = os.path.join(ckpt_dir, "centralized_mlp.pt")
    cent_prep_path = os.path.join(ckpt_dir, "centralized_preprocessor.json")
    cent_prep.save(cent_prep_path)
    cent_model = best_cent_run["model"]
    cent_extra_meta = {
        "training_scope": "NON-PRIVATE POOLED REFERENCE",
        "warning": "Pooled across all 5 banks for upper-bound comparison only; never privacy-preserving.",
        "seed": seed,
        "best_epoch": best_cent_run["best_epoch"],
        "pos_weight": cent_pos_weight,
        "val_ap": best_cent_run["val_metrics"]["average_precision"],
        "val_roc_auc": best_cent_run["val_metrics"]["roc_auc"],
        "val_threshold": best_cent_run["threshold_selection"]["threshold"],
        "provisional": True,
    }
    cent_model.save_checkpoint(cent_ckpt_path, extra_meta=cent_extra_meta)

    os.makedirs(provisional_dir, exist_ok=True)
    prov_model_path = os.path.join(provisional_dir, "model.pt")
    prov_prep_path = os.path.join(provisional_dir, "preprocessor.json")
    prov_mcfg_path = os.path.join(provisional_dir, "model_config.json")
    prov_tcfg_path = os.path.join(provisional_dir, "threshold_config.json")

    cent_model.save_checkpoint(prov_model_path, extra_meta=cent_extra_meta)
    cent_prep.save(prov_prep_path)
    _write_json(
        prov_mcfg_path,
        {
            "architecture": "FedShieldMLP",
            "model_version": "provisional_mlp_v1",
            "provisional": True,
            "dataset_version": "dataset_v2",
            "feature_contract_version": FEATURE_CONTRACT_VERSION,
            "feature_columns": list(FEATURE_COLUMNS),
            "input_dim": len(FEATURE_COLUMNS),
            "hidden_dims": list(best_hidden_dims),
            "dropout": float(dropout),
            "output_dim": 1,
            "activation": "ReLU",
            "normalization": None,
            "n_parameters": cent_model.count_parameters(),
            "training_scope": "NON-PRIVATE POOLED REFERENCE (provisional until Stage 5/6 FL export)",
            "training_seed": int(seed),
        },
    )
    _write_json(
        prov_tcfg_path,
        {
            "model_version": "provisional_mlp_v1",
            "provisional": True,
            "selection_split": "val",
            "selection_criterion": "max_val_recall_under_max_fpr",
            **best_cent_run["threshold_selection"],
            "decision_labels": {"positive": "FRAUD", "negative": "GENUINE"},
        },
    )

    # 5. Verify CPU inference service on sample_features_p3.json
    cpu_verify = _verify_provisional_cpu_inference(provisional_dir, v2_dir)

    n_c_tr_pos = int((y_c_tr["label"].to_numpy() == 1).sum())
    n_c_va_pos = int((m_c_va["label"].to_numpy() == 1).sum())
    results = {
        "experiment": "stage3_mlp",
        "dataset_version": "dataset_v2",
        "feature_contract_version": FEATURE_CONTRACT_VERSION,
        "n_features": len(FEATURE_COLUMNS),
        "seed": int(seed),
        "test_split_touched": False,
        "training_hyperparameters": {
            "optimizer": "AdamW",
            "lr": float(lr),
            "weight_decay": float(weight_decay),
            "loss": "BCEWithLogitsLoss",
            "max_pos_weight": float(max_pos_weight),
            "batch_size": bs,
            "epochs": n_epochs,
            "dropout": float(dropout),
            "max_fpr_target": target_fpr,
        },
        "candidate_comparison": {
            "candidates": candidate_records,
            "selected_architecture": {
                "hidden_dims": list(best_hidden_dims),
                "n_parameters": cent_model.count_parameters(),
                "selection_criterion": "centralized_val_average_precision",
                "selected_val_ap": candidate_records[best_idx]["best_val_ap"],
            },
        },
        "local_bank_models": local_results,
        "local_bank_summary": _summarize_local_banks(local_results, max_fpr=target_fpr),
        "centralized_reference": {
            "training_scope": "NON-PRIVATE POOLED REFERENCE",
            "warning": "Non-private pooled upper-bound reference only; never privacy-preserving.",
            "n_train": int(len(x_c_tr)),
            "n_train_pos": n_c_tr_pos,
            "n_val": int(len(m_c_va)),
            "n_val_pos": n_c_va_pos,
            "pos_weight": round(cent_pos_weight, 4),
            "best_epoch": best_cent_run["best_epoch"],
            "fit_time_sec": best_cent_run["fit_time_sec"],
            "threshold_selection": best_cent_run["threshold_selection"],
            "val_metrics": best_cent_run["val_metrics"],
            "val_per_pattern_recall": best_cent_run["val_per_pattern_recall"],
            "checkpoint_path": _rel_repo_path(cent_ckpt_path),
            "preprocessor_path": _rel_repo_path(cent_prep_path),
        },
        "handoff_artifacts": {
            "handoff_p2": p2_handoff,
            "provisional_mlp_v1": {
                "package_dir": _rel_repo_path(provisional_dir),
                "model_path": _rel_repo_path(prov_model_path),
                "preprocessor_path": _rel_repo_path(prov_prep_path),
                "model_config_path": _rel_repo_path(prov_mcfg_path),
                "threshold_config_path": _rel_repo_path(prov_tcfg_path),
                "provisional": True,
            },
        },
        "cpu_inference_verification": cpu_verify,
    }
    _write_json(output_json, results)
    return results


def _print_summary(res: dict[str, Any]) -> None:
    """
    Print an ASCII-safe stdout summary of Stage 3 MLP validation and inference checks.

    Use: Provides quick terminal visibility after CLI completion without parsing JSON manually.
    How it works: Reads dynamic `max_fpr_target`, candidate records, local-bank metrics,
                  centralized reference metrics, and CPU parity check counts, formatting all
                  recall headers as `Recall@{max_fpr:.1%}FPR`.
    Concepts: Human-readable CLI experiment reporting with dynamic FPR labeling.
    Places used: `main()`.
    Output: Before: complete Stage 3 MLP results dict. After: formatted stdout summary lines.
    """
    max_fpr = float(res["training_hyperparameters"]["max_fpr_target"])
    recall_label = f"Recall@{max_fpr:.1%}FPR"

    print("=== Stage 3 MLP Candidate Comparison (Centralized val) ===")
    for c in res["candidate_comparison"]["candidates"]:
        r_op = c.get("val_recall_at_target_fpr", c["val_recall_at_2pct_fpr"])
        print(
            f"  hidden={c['hidden_dims']} params={c['n_parameters']} "
            f"best_ep={c['best_epoch']} val_AP={c['best_val_ap']:.4f} "
            f"val_ROC={c['val_roc_auc']:.4f} {recall_label}={r_op:.4f}"
        )
    sel = res["candidate_comparison"]["selected_architecture"]
    print(f"Selected: hidden={sel['hidden_dims']} params={sel['n_parameters']} val_AP={sel['selected_val_ap']:.4f}")

    print("\n=== Local-Only Bank MLPs vs Centralized Reference (val) ===")
    for bank in BANKS:
        b = res["local_bank_models"][bank]
        vm = b["val_metrics"]
        r_op = b["threshold_selection"]["val_recall"]
        print(
            f"  {bank:5s} [LOCAL] AP={vm['average_precision']:.4f} "
            f"ROC={vm['roc_auc']:.4f} {recall_label}={r_op:.4f} ep={b['best_epoch']}"
        )
    cent = res["centralized_reference"]
    cvm = cent["val_metrics"]
    cr_op = cent["threshold_selection"]["val_recall"]
    print(
        f"  CENT  [{cent['training_scope']}] AP={cvm['average_precision']:.4f} "
        f"ROC={cvm['roc_auc']:.4f} {recall_label}={cr_op:.4f} ep={cent['best_epoch']}"
    )
    inf = res["cpu_inference_verification"]
    print(
        f"\nCPU Inference Verified: {inf['n_samples_scored']} P3 samples scored | "
        f"version={inf['model_version']} provisional={inf['provisional']} "
        f"thr={inf['threshold']:.4f} flagged={inf['n_flagged_fraud_from_features']}/{inf['n_samples_scored']}"
    )


def main(argv: Optional[Sequence[str]] = None) -> None:
    """
    Parse CLI arguments and run Stage 3 MLP architecture selection, training, and exports.

    Use: Entrypoint for `python -m src.fraud_ml.experiments.run_stage3_mlp`.
    How it works: Parses optional flags and invokes `run_stage3_mlp()`, printing compact summary.
    Concepts: Reproducible CLI experiment execution.
    Places used: `__main__` block.
    Output: Before: optional CLI args. After: exported artifacts and stdout summary.
    """
    parser = argparse.ArgumentParser(description="FedShield Stage 3 MLP training and handoff CLI")
    parser.add_argument("--v2-dir", default=DEFAULT_V2_DIR)
    parser.add_argument("--handoff-p2-dir", default=DEFAULT_HANDOFF_P2_DIR)
    parser.add_argument("--ckpt-dir", default=DEFAULT_CKPT_DIR)
    parser.add_argument("--provisional-dir", default=DEFAULT_PROVISIONAL_DIR)
    parser.add_argument("--output-json", default=DEFAULT_OUTPUT_JSON)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--dropout", type=float, default=0.15)
    parser.add_argument("--max-pos-weight", type=float, default=50.0)
    parser.add_argument("--max-fpr", type=float, default=0.02)
    args = parser.parse_args(argv)

    res = run_stage3_mlp(
        v2_dir=args.v2_dir,
        handoff_p2_dir=args.handoff_p2_dir,
        ckpt_dir=args.ckpt_dir,
        provisional_dir=args.provisional_dir,
        output_json=args.output_json,
        seed=args.seed,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        weight_decay=args.weight_decay,
        dropout=args.dropout,
        max_pos_weight=args.max_pos_weight,
        max_fpr=args.max_fpr,
    )
    _print_summary(res)


if __name__ == "__main__":
    main()
