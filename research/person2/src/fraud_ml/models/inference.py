"""
inference.py — CPU-only provisional & production inference service for FedShield (Stage 3-6).

What this file does:
    Implements FedShieldInferenceService, a lightweight CPU inference wrapper with zero
    dependency on `flwr` or `tenseal`. It loads a versioned model export directory
    (`model.pt`, `preprocessor.json`, `model_config.json`, `threshold_config.json`),
    validates inputs strictly, and scores either pre-engineered 33-feature vectors or raw
    scoring-time transaction payloads via `engineer_single_transaction()`.

Overall design:
    - Enforces `map_location="cpu"` and `.eval()` at load time plus contract cross-checks.
    - Normalizes 1-D, 2-D, dict, or DataFrame feature inputs through one shared validation
      and scoring helper to guarantee train-serving preprocessing parity.
    - Rejects booleans, complex numbers, non-numeric scalars/columns, duplicate columns,
      NaN/Inf inputs, and float32 scaling overflows with `ValueError`.

Elements:
    _coerce_finite_float_scalar(val, field_name) -> float
    _validate_numeric_sequence(seq, depth=0) -> None
    FedShieldInferenceService (__init__, from_package_dir, _coerce_features_df,
                               _format_response, _score_df, predict_batch,
                               predict_from_features, predict_transaction).

Final output:
    Dictionary (or list of dictionaries for multi-row batches) containing
    `fraud_probability`, `decision`, `threshold`, `model_version`, and `provisional`.
"""

import json
import math
import os
from typing import Any, Optional, Union

import numpy as np
import pandas as pd
import torch

from src.fraud_ml.data.preprocessing import CausalPreprocessor
from src.fraud_ml.features.feature_engineering import (
    FEATURE_COLUMNS,
    FEATURE_CONTRACT_VERSION,
    REQUIRED_INPUT_COLUMNS,
    engineer_single_transaction,
)
from src.fraud_ml.models.mlp import FedShieldMLP


def _coerce_finite_float_scalar(val: Any, field_name: str) -> float:
    """
    Strictly validate and coerce a real numeric scalar into a finite Python float.

    Use: Provides one uniform scalar guard rejecting booleans, complex numbers, strings,
         collections, non-0-D arrays/tensors, and NaN/Inf across configs and inputs.
    How it works: Rejects bool/np.bool_/complex/str/bytes/container/pandas types first, handles
                  0-D PyTorch tensors and NumPy arrays/scalars by verifying real numeric kind
                  `{"i", "u", "f"}`, converts via `float()`, and enforces `math.isfinite`.
    Concepts: Defensive type narrowing before NumPy/Python numeric coercion.
    Places used: FedShieldInferenceService.__init__, _coerce_features_df,
                 _validate_numeric_sequence, predict_transaction.
    Output: Before: arbitrary scalar candidate. After: finite Python `float` (or `ValueError`).
    """
    if val is None or isinstance(
        val,
        (bool, np.bool_, complex, np.complexfloating, str, bytes, list, tuple, dict, set, pd.Series, pd.DataFrame, pd.Index),
    ):
        raise ValueError(f"{field_name} must be a finite real numeric scalar, got {type(val).__name__}.")

    if isinstance(val, torch.Tensor):
        if val.ndim != 0 or val.dtype == torch.bool or val.is_complex():
            raise ValueError(
                f"{field_name} must be a real numeric 0-D tensor, got shape={tuple(val.shape)}, dtype={val.dtype}."
            )
        raw_t = val.detach().cpu().numpy()
        if raw_t.dtype.kind not in {"i", "u", "f"}:
            raise ValueError(f"{field_name} must be real numeric, got dtype {raw_t.dtype}.")
        fval = float(raw_t.item())
    elif isinstance(val, np.ndarray):
        if val.ndim != 0 or val.dtype.kind not in {"i", "u", "f"}:
            raise ValueError(
                f"{field_name} must be a real numeric 0-D array, got shape={val.shape}, dtype={val.dtype}."
            )
        fval = float(val.item())
    elif isinstance(val, np.generic):
        if np.asarray(val).dtype.kind not in {"i", "u", "f"}:
            raise ValueError(f"{field_name} must be real numeric, got dtype {type(val).__name__}.")
        fval = float(val)
    else:
        try:
            fval = float(val)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{field_name} is non-numeric: {val!r}") from exc

    if not math.isfinite(fval):
        raise ValueError(f"{field_name} must be finite, got {fval}.")
    return fval


def _validate_numeric_sequence(seq: Union[list, tuple], depth: int = 0) -> None:
    """
    Recursively verify that nested lists/tuples contain only valid real numeric items.

    Use: Prevents NumPy from silently promoting mixed lists such as `[True] + [0.0] * 32`
         into `float64` arrays during `np.asarray(X)`.
    How it works: Walks nested lists/tuples up to 2-D nesting, checks contained arrays/tensors
                  for real numeric kind `{"i", "u", "f"}`, and delegates scalar items to
                  `_coerce_finite_float_scalar`.
    Concepts: Pre-conversion element inspection avoiding silent bool-to-float type promotion.
    Places used: FedShieldInferenceService._coerce_features_df.
    Output: Before: Python list/tuple feature input. After: None (raises `ValueError` on bad item).
    """
    if depth > 4:
        raise ValueError("Feature sequence nesting exceeds supported 2-D structure.")
    for item in seq:
        if isinstance(item, (list, tuple)):
            _validate_numeric_sequence(item, depth=depth + 1)
        elif isinstance(item, torch.Tensor):
            if item.dtype == torch.bool or item.is_complex():
                raise ValueError(f"Feature tensor element must be real numeric, got dtype {item.dtype}.")
            raw_t = item.detach().cpu().numpy()
            if raw_t.dtype.kind not in {"i", "u", "f"}:
                raise ValueError(f"Feature tensor element must be real numeric, got dtype {raw_t.dtype}.")
        elif isinstance(item, np.ndarray):
            if item.dtype.kind not in {"i", "u", "f"}:
                raise ValueError(f"Feature array element must be real numeric, got dtype {item.dtype}.")
        else:
            _coerce_finite_float_scalar(item, "Feature element")


class FedShieldInferenceService:
    """
    CPU-compatible inference service for FedShield transaction fraud scoring.

    Use:
        Consumed by Person 3's FastAPI backend and Stage 3-6 verification tests to run
        deterministic CPU predictions using exported model + scaler + threshold packages.
    What this class contains:
        Loaded `FedShieldMLP` (CPU eval mode), `CausalPreprocessor`, model/threshold configs,
        and strict input validation + scoring methods.
    Technologies used and why:
        PyTorch CPU (`torch.inference_mode`), NumPy, and JSON configs with zero `flwr`/`tenseal`
        imports so application servers stay minimal and lightweight.
    Key design and overall design:
        Loads all four contract files (`model.pt`, `preprocessor.json`, `model_config.json`,
        `threshold_config.json`), verifies feature-contract alignment, and routes all feature
        and raw-transaction requests through a unified CPU scoring path.
    """

    def __init__(self, package_dir: str) -> None:
        """
        Load model weights, scaler, architecture config, and operating threshold onto CPU.

        Use: Initializes a ready-to-serve inference instance from an exported model directory.
        How it works: Validates presence of all 4 package files, loads JSON metadata & scaler,
                      reconstructs `FedShieldMLP` on CPU in `.eval()` mode, cross-checks
                      `input_dim`, `hidden_dims`, `feature_columns`, optional `feature_contract_version`,
                      `dropout`, and `provisional` alignment, and validates non-bool threshold in `[0, 1]`.
        Concepts: Co-versioned model + preprocessing + threshold artifact packaging.
        Places used: Person 3 backend service, run_stage3_mlp.py verification, Stage 6 tests.
        Output: Before: directory path (`models_export/provisional_mlp_v1`). After: service object.
        """
        self.package_dir = os.path.abspath(package_dir)
        model_path = os.path.join(self.package_dir, "model.pt")
        prep_path = os.path.join(self.package_dir, "preprocessor.json")
        mcfg_path = os.path.join(self.package_dir, "model_config.json")
        tcfg_path = os.path.join(self.package_dir, "threshold_config.json")

        for req_path in (model_path, prep_path, mcfg_path, tcfg_path):
            if not os.path.isfile(req_path):
                raise FileNotFoundError(f"Missing inference artifact: {req_path}")

        with open(mcfg_path, "r", encoding="utf-8") as fh:
            self.model_config: dict[str, Any] = json.load(fh)
        with open(tcfg_path, "r", encoding="utf-8") as fh:
            self.threshold_config: dict[str, Any] = json.load(fh)

        if not isinstance(self.model_config, dict) or not isinstance(self.threshold_config, dict):
            raise ValueError("model_config.json and threshold_config.json must be JSON objects.")

        self.preprocessor: CausalPreprocessor = CausalPreprocessor.load(prep_path)
        self.model: FedShieldMLP = FedShieldMLP.load_checkpoint(model_path, map_location="cpu")
        self.model.to("cpu")
        self.model.eval()

        if self.model_config.get("feature_columns") != FEATURE_COLUMNS:
            raise ValueError("Model config feature_columns do not match frozen FEATURE_COLUMNS.")
        raw_input_dim = self.model_config.get("input_dim", -1)
        if isinstance(raw_input_dim, bool) or int(raw_input_dim) != self.model.input_dim:
            raise ValueError("Model config input_dim mismatch against loaded model.pt.")
        if list(self.model_config.get("hidden_dims", [])) != list(self.model.hidden_dims):
            raise ValueError("Model config hidden_dims mismatch against loaded model.pt.")
        if "architecture" in self.model_config and self.model_config["architecture"] != "FedShieldMLP":
            raise ValueError(f"Unexpected model_config architecture: {self.model_config['architecture']!r}.")
        if "output_dim" in self.model_config:
            out_dim = self.model_config["output_dim"]
            if isinstance(out_dim, bool) or int(out_dim) != 1:
                raise ValueError(f"Unexpected model_config output_dim: {out_dim!r}; expected 1.")
        if "dropout" in self.model_config and self.model_config["dropout"] is not None:
            cfg_dropout = _coerce_finite_float_scalar(self.model_config["dropout"], "model_config['dropout']")
            if not math.isclose(cfg_dropout, self.model.dropout, abs_tol=1e-9):
                raise ValueError(
                    f"Model config dropout {cfg_dropout} mismatch against loaded model.pt ({self.model.dropout})."
                )

        cfg_fc_ver = self.model_config.get("feature_contract_version")
        if cfg_fc_ver is not None and str(cfg_fc_ver) != FEATURE_CONTRACT_VERSION:
            raise ValueError(
                f"Model config feature_contract_version '{cfg_fc_ver}' != expected '{FEATURE_CONTRACT_VERSION}'."
            )
        self.feature_columns: list[str] = list(FEATURE_COLUMNS)
        self.feature_contract_version: str = (
            str(cfg_fc_ver) if cfg_fc_ver is not None else FEATURE_CONTRACT_VERSION
        )

        if "threshold" not in self.threshold_config:
            raise ValueError("threshold_config.json missing required 'threshold' field.")
        self.threshold: float = _coerce_finite_float_scalar(
            self.threshold_config["threshold"],
            "threshold_config['threshold']",
        )
        if not (0.0 <= self.threshold <= 1.0):
            raise ValueError(f"Invalid decision threshold: {self.threshold}")

        prov_sources: list[tuple[str, bool]] = []
        for src_name, src_dict in (
            ("model_config", self.model_config),
            ("threshold_config", self.threshold_config),
            ("model.checkpoint_meta", self.model.checkpoint_meta),
        ):
            if "provisional" in src_dict:
                pval = src_dict["provisional"]
                if not isinstance(pval, bool):
                    raise ValueError(f"{src_name}['provisional'] must be a bool, got {type(pval).__name__}.")
                prov_sources.append((src_name, pval))
        if len({val for _, val in prov_sources}) > 1:
            raise ValueError(f"Mismatched 'provisional' flags across artifacts: {prov_sources}")

        self.model_version: str = str(self.model_config.get("model_version", "provisional_mlp_v1"))
        self.provisional: bool = prov_sources[0][1] if prov_sources else True
        labels = self.threshold_config.get("decision_labels", {})
        if not isinstance(labels, dict):
            raise ValueError("threshold_config['decision_labels'] must be a mapping.")
        self.pos_label: str = str(labels.get("positive", "FRAUD"))
        self.neg_label: str = str(labels.get("negative", "GENUINE"))

    @classmethod
    def from_package_dir(cls, package_dir: str) -> "FedShieldInferenceService":
        """
        Construct a `FedShieldInferenceService` instance from an exported model package directory.

        Use: Preferred explicit factory entrypoint used by Person 3 API startup and Stage 6 tests.
        How it works: Delegates directly to `cls(package_dir)` to load and verify all 4 artifacts.
        Concepts: Explicit factory constructor matching `MODEL_CONTRACT_v1` deployment spec.
        Places used: `export_stage6_package.py`, `test_stage6_exports.py`, Person 3 FastAPI app.
        Output: Before: filesystem path `package_dir`. After: initialized `FedShieldInferenceService`.
        """
        return cls(package_dir)

    def _coerce_features_df(
        self,
        X: Union[pd.DataFrame, dict[str, Any], np.ndarray, torch.Tensor, list, tuple],
    ) -> tuple[pd.DataFrame, bool]:
        """
        Validate supported feature input formats and return `(ordered_DataFrame, is_single)`.

        Use: Normalizes heterogeneous caller inputs (DataFrame, feature dict, list/tuple, NumPy array,
             or PyTorch tensor) into a canonical 33-column `float64` DataFrame before scaling.
        How it works: Rejects scalar primitives upfront; verifies DataFrames have non-empty rows,
                      unique required `FEATURE_COLUMNS`, and non-bool real numeric dtypes; validates
                      dicts field-by-field via `_coerce_finite_float_scalar`; validates sequences via
                      `_validate_numeric_sequence`; rejects bool/complex tensors & arrays (`kind not in
                      {'i', 'u', 'f'}`); and checks 1-D/2-D shapes and finiteness.
        Concepts: Train-serving schema parity and strict type-safe input boundary validation.
        Places used: `predict_batch()`, `predict_from_features()`.
        Output: Before: raw feature payload `X`. After: `(ordered_33col_df, is_single_row_bool)`.
        """
        if X is None or isinstance(X, (str, bytes, bool, np.bool_, int, float, complex, np.generic)):
            raise ValueError(f"Unsupported feature input type: {type(X).__name__}.")

        n_expected = len(self.feature_columns)

        if isinstance(X, pd.DataFrame):
            if len(X) == 0:
                raise ValueError("Input feature DataFrame cannot be empty.")
            missing = [c for c in self.feature_columns if c not in X.columns]
            if missing:
                raise ValueError(f"Missing feature columns: {missing}")
            ordered = X[self.feature_columns]
            if not ordered.columns.is_unique or ordered.shape[1] != n_expected:
                raise ValueError(
                    f"Expected {n_expected} unique feature columns, got shape {ordered.shape}."
                )
            for col in ordered.columns:
                col_series = ordered[col]
                dt = col_series.dtype
                if pd.api.types.is_bool_dtype(dt):
                    raise ValueError(f"Feature column '{col}' cannot have boolean dtype ({dt}).")
                if dt == object or getattr(dt, "kind", "") == "O":
                    for val in col_series.tolist():
                        _coerce_finite_float_scalar(val, f"Feature '{col}'")
                elif not (pd.api.types.is_integer_dtype(dt) or pd.api.types.is_float_dtype(dt)):
                    raise ValueError(
                        f"Feature column '{col}' must have real numeric dtype, got {dt}."
                    )
            try:
                arr = ordered.to_numpy(dtype=np.float64, na_value=np.nan)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"Feature DataFrame contains non-numeric values: {exc}") from exc
            if not np.all(np.isfinite(arr)):
                raise ValueError("Feature matrix contains NaN or Inf values.")
            return pd.DataFrame(arr, columns=self.feature_columns, index=ordered.index), (len(ordered) == 1)

        if isinstance(X, dict):
            missing = [c for c in self.feature_columns if c not in X]
            if missing:
                raise ValueError(f"Missing feature keys in input dict: {missing}")
            row = {
                col: _coerce_finite_float_scalar(X[col], f"Feature '{col}'")
                for col in self.feature_columns
            }
            return pd.DataFrame([row], columns=self.feature_columns), True

        try:
            if isinstance(X, torch.Tensor):
                if X.dtype == torch.bool or X.is_complex():
                    raise ValueError(f"Feature tensor must be real numeric, got dtype {X.dtype}.")
                raw = X.detach().cpu().numpy()
            else:
                if isinstance(X, (list, tuple)):
                    _validate_numeric_sequence(X)
                raw = np.asarray(X)
            if raw.dtype.kind not in {"i", "u", "f"}:
                raise ValueError(f"Feature array must be real numeric, got dtype {raw.dtype}.")
            arr = np.asarray(raw, dtype=np.float64)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Could not convert feature input to numeric array: {exc}") from exc

        if arr.ndim == 1:
            if arr.shape[0] != n_expected:
                raise ValueError(f"Expected {n_expected} features, got shape {arr.shape}.")
            arr_2d = arr.reshape(1, n_expected)
            is_single = True
        elif arr.ndim == 2:
            if arr.shape[0] == 0 or arr.shape[1] != n_expected:
                raise ValueError(f"Expected shape (N, {n_expected}) with N>=1, got {arr.shape}.")
            arr_2d = arr
            is_single = arr.shape[0] == 1
        else:
            raise ValueError(f"Feature array must be 1-D or 2-D, got {arr.ndim}-D.")

        if not np.all(np.isfinite(arr_2d)):
            raise ValueError("Feature array contains NaN or Inf values.")
        return pd.DataFrame(arr_2d, columns=self.feature_columns), is_single

    def _format_response(self, prob: float) -> dict[str, Any]:
        """
        Format one prediction probability into the frozen inference response dictionary.

        Use: Centralizes thresholding and response schema construction across batch and single calls.
        How it works: Validates `prob` is finite, compares `p >= self.threshold` to emit
                      `self.pos_label` or `self.neg_label`, and attaches version metadata.
        Concepts: Frozen `MODEL_CONTRACT_v1` inference response schema.
        Places used: `_score_df()`, `test_stage6_exports.py`.
        Output: Before: float fraud probability. After: dict `{fraud_probability, decision,
                threshold, model_version, provisional}`.
        """
        p = float(prob)
        if not math.isfinite(p):
            raise ValueError(f"Prediction probability must be finite, got {p}.")
        return {
            "fraud_probability": p,
            "decision": self.pos_label if p >= self.threshold else self.neg_label,
            "threshold": self.threshold,
            "model_version": self.model_version,
            "provisional": self.provisional,
        }

    def _score_df(self, df: pd.DataFrame) -> list[dict[str, Any]]:
        """
        Scale a validated feature DataFrame and compute CPU sigmoid probability responses.

        Use: Shared internal scoring engine called by `predict_batch` and `predict_from_features`.
        How it works: Transforms `df` via `self.preprocessor.transform(..., dtype=np.float32)`,
                      verifies no float32 overflow (`np.all(np.isfinite(x_scaled))`), runs CPU
                      `torch.inference_mode()` forward pass + sigmoid, validates finite output
                      probabilities, and formats every row via `_format_response`.
        Concepts: Float32 overflow guarding and deterministic CPU inference parity.
        Places used: `predict_batch()`, `predict_from_features()`.
        Output: Before: validated `(N, 33)` DataFrame. After: list of `N` prediction dicts.
        """
        with np.errstate(over="ignore"):
            x_scaled = self.preprocessor.transform(df, dtype=np.float32)
        if not np.all(np.isfinite(x_scaled)):
            raise ValueError("Scaled features overflowed float32 finite bounds.")
        with torch.inference_mode():
            logits = self.model(torch.from_numpy(x_scaled))
            probs = torch.sigmoid(logits).squeeze(-1).cpu().numpy()
        probs_1d = np.atleast_1d(probs)
        if not np.all(np.isfinite(probs_1d)):
            raise ValueError("Model inference produced non-finite probabilities.")
        return [self._format_response(float(p)) for p in probs_1d]

    def predict_batch(
        self,
        X: Union[pd.DataFrame, dict[str, Any], np.ndarray, torch.Tensor, list, tuple],
    ) -> list[dict[str, Any]]:
        """
        Score one or more 33-feature vectors on CPU and always return a list of result dicts.

        Use: Batch scoring endpoint helper where callers always iterate over a list of responses.
        How it works: Validates and orders features via `_coerce_features_df`, applies
                      `CausalPreprocessor.transform`, runs CPU `torch.inference_mode()` forward
                      pass + sigmoid, and maps each probability against `self.threshold`.
        Concepts: Train-serving preprocessing parity and deterministic CPU inference.
        Places used: predict_from_features(), Stage 3-6 batch inference tests.
        Output: Before: feature batch `X`. After: list of prediction dictionaries.
        """
        df, _ = self._coerce_features_df(X)
        return self._score_df(df)

    def predict_from_features(
        self,
        X: Union[pd.DataFrame, dict[str, Any], np.ndarray, torch.Tensor, list, tuple],
    ) -> Union[dict[str, Any], list[dict[str, Any]]]:
        """
        Score precomputed 33-dimensional feature input on CPU, failing safely on invalid inputs.

        Use: Primary feature-level scoring interface for Person 3 and feature-parity tests.
        How it works: Validates shape/types/finiteness via `_coerce_features_df`, scores via
                      `_score_df`, and returns a single dict for 1-row/1-D/dict inputs or
                      a list of dicts for multi-row batches.
        Concepts: Frozen 33-feature inference contract with strict validation guards.
        Places used: predict_transaction(), Person 3 API, Stage 3 verification.
        Output: Before: 1-D/2-D/dict/DataFrame features. After: prediction dict (or list for N>1).
        """
        df, is_single = self._coerce_features_df(X)
        results = self._score_df(df)
        return results[0] if is_single else results

    def predict_transaction(
        self,
        tx_dict: dict[str, Any],
        prior_history_df: Optional[pd.DataFrame] = None,
    ) -> dict[str, Any]:
        """
        Compute causal features from a raw transaction + prior history and score on CPU.

        Use: End-to-end transaction scoring method guaranteeing zero train-serving skew.
        How it works: Validates `tx_dict` schema, strictly enforces finite positive non-bool
                      non-complex numeric `tx_dict["amount"]` and optional `prior_history_df`,
                      runs `engineer_single_transaction(tx_dict, prior_history_df)` to emit a
                      causal `(1, 33)` DataFrame, and scores via `predict_from_features()`.
        Concepts: Causal single-transaction feature parity (`feature_contract_v1`).
        Places used: Person 3 backend scoring pipeline, Stage 3 CPU verification.
        Output: Before: raw transaction dict + prior history. After: single prediction dict.
        """
        if not isinstance(tx_dict, dict) or len(tx_dict) == 0:
            raise ValueError("tx_dict must be a non-empty dictionary.")
        missing = [c for c in REQUIRED_INPUT_COLUMNS if c not in tx_dict]
        if missing:
            raise ValueError(f"Missing required transaction fields: {missing}")
        amt = _coerce_finite_float_scalar(tx_dict.get("amount"), "Transaction 'amount'")
        if amt <= 0.0:
            raise ValueError(f"Transaction 'amount' must be > 0, got {amt}.")
        if prior_history_df is not None and not isinstance(prior_history_df, pd.DataFrame):
            raise ValueError("prior_history_df must be a pandas DataFrame or None.")

        try:
            feats_df = engineer_single_transaction(tx_dict, prior_history_df=prior_history_df)
        except Exception as exc:
            raise ValueError(f"Failed to engineer causal transaction features: {exc}") from exc

        result = self.predict_from_features(feats_df)
        if not isinstance(result, dict):
            raise RuntimeError("Expected single prediction dict from predict_transaction().")
        return result
