"""
mlp.py — Shared FL-compatible PyTorch MLP architecture for FedShield (Stage 3 Phase 3.2).

What this file does:
    Defines FedShieldMLP, a compact feed-forward binary fraud classifier using strictly
    Linear + ReLU + Dropout layers with zero normalization buffers so every parameter
    aggregates identically under Flower FedAvg and TenSEAL CKKS homomorphic encryption.

Overall design:
    - Fixed layer-stack factory building Linear -> ReLU -> Dropout blocks plus a 1-logit head.
    - Flat-vector parameter export/import (`get_parameters_vector`, `set_parameters_vector`)
      matching parameter order deterministically across all 5 simulated banks with strict
      float32 overflow guarding.
    - Pure-primitive + CPU-tensor checkpoint serialization compatible with `weights_only=True`.

Elements:
    _to_builtin(obj) -> Any
    FedShieldMLP (__init__, forward, predict_proba, count_parameters, get_config,
                  get_parameters_vector, set_parameters_vector,
                  save_checkpoint, load_checkpoint).

Final output:
    (B, 1) raw logit tensors during training/eval and portable `.pt` checkpoints on disk.
"""

import math
import os
from typing import Any, Optional, Sequence

import numpy as np
import torch
import torch.nn as nn

from src.fraud_ml.features.feature_engineering import FEATURE_CONTRACT_VERSION


def _to_builtin(obj: Any) -> Any:
    """
    Recursively coerce NumPy scalars and arrays into pure Python primitives for safe serialization.

    Use: Sanitizes checkpoint metadata dictionaries so `torch.save` produces files strictly
         readable under `torch.load(..., weights_only=True)` without NumPy pickle globals.
    How it works: Walks dicts and list/tuple sequences recursively, calling `.item()` on
                  `np.generic` scalars and `.tolist()` on `np.ndarray` objects.
    Concepts: Safe primitive serialization compatible with `weights_only=True`.
    Places used: `FedShieldMLP.save_checkpoint()`.
    Output: Before: nested metadata possibly containing NumPy types. After: pure Python structure.
    """
    if isinstance(obj, dict):
        return {str(k): _to_builtin(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_builtin(v) for v in obj]
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    return obj


class FedShieldMLP(nn.Module):
    """
    Compact FedAvg- and CKKS-compatible PyTorch MLP for binary fraud detection.

    Use:
        Shared neural architecture trained locally per bank, centrally (non-private reference),
        and across federated rounds (Plain FedAvg and TenSEAL CKKS) in Stages 3-6.
    What this class contains:
        Sequential stack of (nn.Linear, nn.ReLU, nn.Dropout) hidden blocks followed by a
        single-output nn.Linear logit projection, plus flat parameter-vector & checkpoint I/O.
    Technologies used and why:
        PyTorch `nn.Module` using exclusively `nn.Linear`, `nn.ReLU`, and `nn.Dropout` — NO
        `BatchNorm`/`LayerNorm` — because running mean/variance buffers diverge across non-IID
        bank silos and complicate encrypted flat-vector aggregation in TenSEAL CKKS.
    Key design and overall design:
        Deterministic layer naming (`self.net`) with zero non-parameter buffers (`buffers == []`),
        enforcing exact `(B, input_dim)` -> `(B, 1)` logit tensor shapes and reversible 1-D
        NumPy parameter flattening.
    """

    def __init__(
        self,
        input_dim: int = 33,
        hidden_dims: Sequence[int] = (64, 32),
        dropout: float = 0.15,
    ) -> None:
        """
        Construct FedShieldMLP with validated input dimension, hidden widths, and dropout.

        Use: Instantiates identical network topology across all banks, baselines, and FL clients.
        How it works: Rejects booleans, validates positive dimensions and finite dropout in
                      `[0.0, 1.0)`, loops over `hidden_dims` appending Linear+ReLU+Dropout into
                      `self.net`, and finishes with Linear(last_dim, 1).
        Concepts: Buffer-free feed-forward MLP for horizontal federated learning.
        Places used: run_stage3_mlp.py, FedShieldInferenceService, Person 2 FL clients.
        Output: Before: architectural hyperparameters. After: initialized `FedShieldMLP` module.
        """
        super().__init__()
        if isinstance(input_dim, (bool, np.bool_)) or int(input_dim) <= 0:
            raise ValueError(f"input_dim must be a positive integer, got {input_dim!r}.")
        if isinstance(hidden_dims, (str, bytes)) or not isinstance(hidden_dims, Sequence):
            raise ValueError(f"hidden_dims must be a sequence of positive ints, got {hidden_dims!r}.")
        if any(isinstance(h, (bool, np.bool_)) for h in hidden_dims):
            raise ValueError("hidden_dims cannot contain boolean values.")
        dims = tuple(int(h) for h in hidden_dims)
        if len(dims) == 0 or any(h <= 0 for h in dims):
            raise ValueError(f"hidden_dims must be a non-empty sequence of positive ints, got {hidden_dims}.")
        if isinstance(dropout, (bool, np.bool_)) or not math.isfinite(float(dropout)) or not (0.0 <= float(dropout) < 1.0):
            raise ValueError(f"dropout must be finite and in [0.0, 1.0), got {dropout!r}.")

        self.input_dim: int = int(input_dim)
        self.hidden_dims: tuple[int, ...] = dims
        self.dropout: float = float(dropout)
        self.checkpoint_meta: dict[str, Any] = {}

        layers: list[nn.Module] = []
        prev_dim = self.input_dim
        for h_dim in self.hidden_dims:
            layers.append(nn.Linear(prev_dim, h_dim))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(p=self.dropout))
            prev_dim = h_dim
        layers.append(nn.Linear(prev_dim, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Run forward pass returning unnormalized fraud logits of shape `(B, 1)`.

        Use: Primary model invocation during training (with BCEWithLogitsLoss) and inference.
        How it works: Validates 2-D `(B, input_dim)` tensor shape and runs `self.net(x)`.
        Concepts: Logit-space output avoiding premature sigmoid saturation during weighted BCE.
        Places used: run_stage3_mlp.py, FedShieldInferenceService, Person 2 FL clients.
        Output: Before: float32 tensor `(B, input_dim)`. After: float32 logit tensor `(B, 1)`.
        """
        if x.ndim != 2 or x.shape[1] != self.input_dim:
            raise ValueError(f"Expected input tensor of shape (B, {self.input_dim}), got {tuple(x.shape)}.")
        return self.net(x)

    @torch.no_grad()
    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        """
        Compute calibrated-range sigmoid probabilities `(B, 1)` without tracking gradients.

        Use: Convenience scoring helper after switching caller model to `.eval()`.
        How it works: Applies `torch.sigmoid(self.forward(x))` under `torch.no_grad()`.
        Concepts: Inference-mode probability mapping from raw logits.
        Places used: Evaluation scripts and inference sanity checks.
        Output: Before: float32 tensor `(B, input_dim)`. After: probabilities `(B, 1)` in `[0, 1]`.
        """
        return torch.sigmoid(self.forward(x))

    def count_parameters(self) -> int:
        """
        Return exact total scalar parameter count across all linear layers.

        Use: Verifies CKKS ciphertext slot capacity and reports model footprint.
        How it works: Sums `p.numel()` over `self.parameters()`.
        Concepts: Parameter accounting for encrypted FL communication budgeting.
        Places used: run_stage3_mlp.py, mlp_config_v1.json, model_config.json.
        Output: Before: model instance. After: integer total parameter count.
        """
        return int(sum(p.numel() for p in self.parameters()))

    def get_config(self) -> dict[str, Any]:
        """
        Return JSON-serializable architecture specification for this MLP instance.

        Use: Captures exact constructor args and parameter count in checkpoints & configs.
        How it works: Packs dimensions, activation, dropout, and contract metadata into a dict.
        Concepts: Versioned model contract metadata.
        Places used: save_checkpoint(), run_stage3_mlp.py.
        Output: Before: model instance. After: architecture metadata dict.
        """
        return {
            "architecture": "FedShieldMLP",
            "model_version": "1.0.0",
            "feature_contract_version": FEATURE_CONTRACT_VERSION,
            "input_dim": self.input_dim,
            "hidden_dims": list(self.hidden_dims),
            "dropout": self.dropout,
            "output_dim": 1,
            "activation": "ReLU",
            "normalization": None,
            "n_parameters": self.count_parameters(),
        }

    def get_parameters_vector(self) -> np.ndarray:
        """
        Flatten all model parameters into one contiguous 1-D float32 NumPy vector.

        Use: Enables zero-overhead serialization for Flower FedAvg and TenSEAL CKKS encryption.
        How it works: Iterates `self.parameters()` in canonical order, detaches to CPU, and
                      concatenates flattened arrays as `np.float32`.
        Concepts: Canonical 1-D parameter vectorization for encrypted/federated averaging.
        Places used: Person 2 FedAvg & CKKS wrappers, Stage 3 round-trip verification.
        Output: Before: model weights across layers. After: 1-D `np.float32` array `(n_params,)`.
        """
        parts = [p.detach().cpu().numpy().reshape(-1) for p in self.parameters()]
        return np.concatenate(parts, axis=0).astype(np.float32, copy=False)

    def set_parameters_vector(self, vec: np.ndarray) -> None:
        """
        Overwrite all model parameters in-place from a flat 1-D finite NumPy vector.

        Use: Restores aggregated global parameters returned by FedAvg or CKKS decryption.
        How it works: Rejects bool/complex arrays, validates 1-D shape, exact length
                      (`count_parameters()`), input finiteness, and float32 cast finiteness
                      (catching extreme `float64` values like `1e40` before tensor copy), then
                      copies slices back into each parameter tensor under `torch.no_grad()`.
        Concepts: Inverse canonical vectorization matching `get_parameters_vector()` with overflow guard.
        Places used: Person 2 FL clients, Stage 3 round-trip verification, Stage 4-6 trainers.
        Output: Before: existing weights & 1-D `vec`. After: model updated in-place to match `vec`.
        """
        if isinstance(vec, (list, tuple)) and any(isinstance(el, (bool, np.bool_, complex, np.complexfloating)) for el in vec):
            raise ValueError("Parameter vector cannot contain booleans or complex numbers.")
        arr = np.asarray(vec)
        if arr.dtype.kind not in {"i", "u", "f"}:
            raise ValueError(f"Parameter vector must be real numeric, got dtype {arr.dtype}.")
        if arr.ndim != 1:
            raise ValueError(f"Parameter vector must be 1-D, got shape {arr.shape}.")
        expected = self.count_parameters()
        if arr.size != expected:
            raise ValueError(f"Parameter vector length mismatch: expected {expected}, got {arr.size}.")
        if not np.all(np.isfinite(arr)):
            raise ValueError("Parameter vector contains NaN or Inf values.")
        with np.errstate(over="ignore"):
            arr_f32 = arr.astype(np.float32)
        if not np.all(np.isfinite(arr_f32)):
            raise ValueError("Parameter vector overflows float32 finite bounds.")

        offset = 0
        with torch.no_grad():
            for param in self.parameters():
                numel = param.numel()
                chunk = arr_f32[offset : offset + numel].reshape(param.shape)
                param.copy_(torch.as_tensor(chunk, dtype=param.dtype, device=param.device))
                offset += numel

    def save_checkpoint(self, path: str, extra_meta: Optional[dict[str, Any]] = None) -> None:
        """
        Save model configuration, CPU state_dict, and optional metadata safely to disk.

        Use: Persists deterministic initial weights, bank-local checkpoints, and provisional exports.
        How it works: Moves state_dict tensors to CPU, sanitizes `extra_meta` to pure Python
                      primitives, and calls `torch.save` with parent directory auto-creation.
        Concepts: Device-agnostic, `weights_only=True`-compatible checkpoint persistence.
        Places used: run_stage3_mlp.py, Stage 5/6 exports.
        Output: Before: trained/init model. After: portable `.pt` file written at `path`.
        """
        parent = os.path.dirname(os.path.abspath(path))
        if parent:
            os.makedirs(parent, exist_ok=True)
        payload = {
            "model_config": _to_builtin(self.get_config()),
            "state_dict": {k: v.detach().cpu().clone() for k, v in self.state_dict().items()},
            "extra_meta": _to_builtin(extra_meta) if extra_meta is not None else {},
        }
        torch.save(payload, path)

    @classmethod
    def load_checkpoint(
        cls,
        path: str,
        map_location: str | torch.device = "cpu",
    ) -> "FedShieldMLP":
        """
        Reconstruct a `FedShieldMLP` instance from a saved checkpoint on target device.

        Use: Loads initial weights for Person 2, checkpoints for evaluation, or CPU models for Person 3.
        How it works: Loads payload via `torch.load(..., weights_only=True)`, verifies
                      `architecture == "FedShieldMLP"` and `output_dim == 1` inside `model_config`,
                      instantiates `FedShieldMLP`, loads `state_dict` strictly, and attaches metadata.
        Concepts: Architecture-verified, CPU-safe checkpoint restoration.
        Places used: FedShieldInferenceService, run_stage3_mlp.py, Stage 4-6 scripts.
        Output: Before: path to `.pt` checkpoint. After: restored `FedShieldMLP` instance.
        """
        if not os.path.isfile(path):
            raise FileNotFoundError(f"Checkpoint not found: {path}")
        payload = torch.load(path, map_location=map_location, weights_only=True)
        if not isinstance(payload, dict) or "state_dict" not in payload or "model_config" not in payload:
            raise ValueError(f"Invalid FedShieldMLP checkpoint format at '{path}'.")

        cfg = payload["model_config"]
        if not isinstance(cfg, dict):
            raise ValueError(f"Invalid model_config in checkpoint '{path}'.")
        if cfg.get("architecture") != "FedShieldMLP":
            raise ValueError(f"Unexpected checkpoint architecture in '{path}': {cfg.get('architecture')!r}.")
        out_dim = cfg.get("output_dim")
        if isinstance(out_dim, (bool, np.bool_)) or out_dim != 1:
            raise ValueError(f"Unexpected checkpoint output_dim in '{path}': {out_dim!r}; expected 1.")
        for req_key in ("input_dim", "hidden_dims", "dropout"):
            if req_key not in cfg:
                raise ValueError(f"Missing '{req_key}' in checkpoint model_config at '{path}'.")

        raw_in = cfg["input_dim"]
        raw_drop = cfg["dropout"]
        if isinstance(raw_in, (bool, np.bool_)) or isinstance(raw_drop, (bool, np.bool_)):
            raise ValueError(f"Invalid boolean architecture hyperparameter in checkpoint '{path}'.")

        model = cls(
            input_dim=int(raw_in),
            hidden_dims=tuple(cfg["hidden_dims"]),
            dropout=float(raw_drop),
        )
        model.load_state_dict(payload["state_dict"], strict=True)
        model.to(map_location)
        extra_meta = payload.get("extra_meta", {})
        if not isinstance(extra_meta, dict):
            raise ValueError(f"Invalid extra_meta type in checkpoint '{path}'.")
        model.checkpoint_meta = dict(extra_meta)
        return model
