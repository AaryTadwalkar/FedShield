"""
preprocessing.py — Leakage-free feature scaling with federated sufficient-statistics support.

What this file does:
    Implements CausalPreprocessor to standardize the 20 continuous features while keeping
    the 13 binary indicators intact as 0.0/1.0. Supports both local/centralized .fit()
    and privacy-preserving federated .from_federated_stats() without pooling raw records.

Overall design:
    Pure numpy + JSON serialization (zero pickle dependency). Enforces exact column order
    matching FEATURE_COLUMNS and fails loudly on missing/non-finite inputs.

Elements:
    CausalPreprocessor class (fit, transform, fit_transform, compute_local_stats,
    from_federated_stats, to_dict, from_dict, save, load).

Final output:
    Standardized float32/float64 feature arrays ready for sklearn baselines and PyTorch MLP.
"""

import json
import os
from typing import Optional, Sequence

import numpy as np
import pandas as pd

from src.fraud_ml.features.feature_engineering import (
    BINARY_FEATURE_COLUMNS,
    CONTINUOUS_FEATURE_COLUMNS,
    FEATURE_COLUMNS,
    FEATURE_CONTRACT_VERSION,
)


class CausalPreprocessor:
    """
    Leakage-free feature scaler for FedShield tabular models (LR, RF, MLP, FedAvg).

    Use:
        Fits scaling parameters exclusively on training data (either centralized train,
        single-bank train, or federated aggregate sufficient statistics) and transforms
        validation/test/live inference batches consistently.
    What this class contains:
        Continuous feature mean_ and scale_ vectors, column indices, and JSON I/O.
    Technologies used and why:
        NumPy + JSON so artifacts load cleanly on CPU/GPU without sklearn/pickle lock-in.
    Key design:
        Scales only CONTINUOUS_FEATURE_COLUMNS; leaves binary 0/1 indicators untouched.
        Supports exact federated mean/std from bank-local (n, sum, sum_sq) summaries.
    """

    def __init__(
        self,
        continuous_columns: Optional[Sequence[str]] = None,
        binary_columns: Optional[Sequence[str]] = None,
        feature_contract_version: Optional[str] = None,
    ) -> None:
        """
        Initialise an unfitted CausalPreprocessor.

        Use:
            Creates a fresh scaler locked to either the frozen 33-feature `v1` contract (default)
            or an explicitly versioned candidate contract (such as `v2_47` 47 features).
        How it works:
            Sets mean_/scale_ to None and binds continuous/binary/ordered feature column lists.
        Concepts:
            Contract-pinned stateful transformer initialization.
        Places used:
            Stage 2-6 pipelines, v2_47 dev candidate builder, and unit tests.
        Output:
            Before: no instance. After: unfitted CausalPreprocessor instance.
        """
        self.mean_: Optional[np.ndarray] = None
        self.scale_: Optional[np.ndarray] = None
        self.n_samples_: int = 0
        self.continuous_columns: list[str] = (
            list(continuous_columns) if continuous_columns is not None else list(CONTINUOUS_FEATURE_COLUMNS)
        )
        self.binary_columns: list[str] = (
            list(binary_columns) if binary_columns is not None else list(BINARY_FEATURE_COLUMNS)
        )
        self.feature_columns: list[str] = list(self.continuous_columns) + list(self.binary_columns)
        self.feature_contract_version: str = (
            str(feature_contract_version) if feature_contract_version is not None else FEATURE_CONTRACT_VERSION
        )

    def _validate_df(self, X: pd.DataFrame) -> pd.DataFrame:
        """
        Verify X contains all FEATURE_COLUMNS with finite values.

        Use:
            Guards fit() and transform() against missing columns, NaNs, or Infs.
        How it works:
            Checks membership of every column in self.feature_columns, reorders X,
            and verifies np.isfinite over the float64 projection.
        Concepts:
            Column-order invariance and finite numeric guardrails.
        Places used:
            CausalPreprocessor.fit(), CausalPreprocessor.transform().
        Output:
            Before: raw feature DataFrame. After: column-ordered finite DataFrame.
        """
        missing = [c for c in self.feature_columns if c not in X.columns]
        if missing:
            raise ValueError(f"Missing feature columns: {missing}")
        ordered = X[self.feature_columns]
        arr = ordered.to_numpy(dtype=np.float64)
        if not np.all(np.isfinite(arr)):
            raise ValueError("Feature matrix contains NaN or Inf values.")
        return ordered

    def fit(self, X_train: pd.DataFrame) -> "CausalPreprocessor":
        """
        Compute continuous feature mean and std exclusively from training rows.

        Use:
            Standard fit for centralized or single-bank local models.
        How it works:
            Validates X_train, extracts continuous block, computes mean & std (>=1e-6).
        Concepts:
            Train-only standardization preventing validation/test distribution leakage.
        Places used:
            Stage 2 verification, Stage 3-5 training pipelines.
        Output:
            Before: unfitted. After: fitted self with mean_ and scale_.
        """
        ordered = self._validate_df(X_train)
        if len(ordered) == 0:
            raise ValueError("Cannot fit preprocessor on empty training data.")
        cont = ordered[self.continuous_columns].to_numpy(dtype=np.float64)
        self.mean_ = cont.mean(axis=0)
        std = cont.std(axis=0)
        self.scale_ = np.where(std < 1e-6, 1.0, std)
        self.n_samples_ = int(len(ordered))
        return self

    def transform(self, X: pd.DataFrame, dtype=np.float32) -> np.ndarray:
        """
        Transform features into standardized numpy array in exact FEATURE_COLUMNS order.

        Use:
            Converts engineered feature DataFrames into model-ready matrices.
        How it works:
            Standardizes continuous columns using fitted mean_/scale_ and
            appends binary columns unchanged.
        Concepts:
            Train-test consistent feature scaling.
        Places used:
            Stage 3 baselines/MLP, Person 2 FL clients, Person 3 CPU API.
        Output:
            Before: DataFrame (N x 33). After: finite ndarray (N x 33).
        """
        if self.mean_ is None or self.scale_ is None:
            raise RuntimeError("CausalPreprocessor must be fitted before calling transform().")
        ordered = self._validate_df(X)
        cont = ordered[self.continuous_columns].to_numpy(dtype=np.float64)
        bina = ordered[self.binary_columns].to_numpy(dtype=np.float64)
        cont_scaled = (cont - self.mean_) / self.scale_
        return np.hstack([cont_scaled, bina]).astype(dtype)

    def fit_transform(self, X_train: pd.DataFrame, dtype=np.float32) -> np.ndarray:
        """
        Fit on X_train and immediately return transformed array.

        Use:
            Convenience shorthand for training-split preprocessing.
        How it works:
            Calls self.fit(X_train) followed by self.transform(X_train, dtype=dtype).
        Concepts:
            Sklearn-style fit-transform composition.
        Places used:
            Training scripts and unit tests.
        Output:
            Before: X_train DataFrame. After: standardized ndarray (N x 33).
        """
        return self.fit(X_train).transform(X_train, dtype=dtype)

    @staticmethod
    def compute_local_stats(
        X_train: pd.DataFrame,
        continuous_columns: Optional[Sequence[str]] = None,
    ) -> dict:
        """
        Compute privacy-preserving first/second moment sufficient statistics locally.

        Use:
            Lets banks share only aggregate (count, sum, sum_sq) instead of raw records.
        How it works:
            Sums continuous values and squared values locally over X_train for `continuous_columns`
            (defaulting to frozen `v1` `CONTINUOUS_FEATURE_COLUMNS`).
        Concepts:
            Exact federated variance aggregation (sum_sq/N - mean^2).
        Places used:
            Person 2 federated preprocessing setup & Stage 2 parity tests.
        Output:
            Before: local X_train DataFrame. After: JSON-serializable summary dict.
        """
        cols = list(continuous_columns) if continuous_columns is not None else list(CONTINUOUS_FEATURE_COLUMNS)
        missing = [c for c in cols if c not in X_train.columns]
        if missing:
            raise ValueError(f"Missing continuous columns: {missing}")
        cont = X_train[cols].to_numpy(dtype=np.float64)
        if not np.all(np.isfinite(cont)):
            raise ValueError("Cannot compute stats on NaN/Inf features.")
        return {
            "count": int(len(cont)),
            "sum": cont.sum(axis=0).tolist(),
            "sum_sq": np.square(cont).sum(axis=0).tolist(),
        }

    @classmethod
    def from_federated_stats(
        cls,
        stats_list: list[dict],
        continuous_columns: Optional[Sequence[str]] = None,
        binary_columns: Optional[Sequence[str]] = None,
        feature_contract_version: Optional[str] = None,
    ) -> "CausalPreprocessor":
        """
        Construct a globally identical scaler from per-bank aggregate stats without raw pooling.

        Use:
            Produces global FedAvg scaling parameters matching pooled standardization.
        How it works:
            Sums count, sum, sum_sq across banks; computes pooled mean and variance.
        Concepts:
            Decentralized sufficient-statistics aggregation.
        Places used:
            Person 2 federated experiments, Stage 2 validation tests, `v2_47` candidate builder.
        Output:
            Before: list of bank stat dicts. After: fitted CausalPreprocessor.
        """
        total_n = sum(int(s["count"]) for s in stats_list)
        if total_n <= 0:
            raise ValueError("Total sample count across federated stats must be > 0.")
        total_sum = np.sum([np.asarray(s["sum"], dtype=np.float64) for s in stats_list], axis=0)
        total_sq = np.sum([np.asarray(s["sum_sq"], dtype=np.float64) for s in stats_list], axis=0)

        mean = total_sum / float(total_n)
        var = np.maximum(0.0, (total_sq / float(total_n)) - np.square(mean))
        std = np.sqrt(var)

        obj = cls(
            continuous_columns=continuous_columns,
            binary_columns=binary_columns,
            feature_contract_version=feature_contract_version,
        )
        obj.mean_ = mean
        obj.scale_ = np.where(std < 1e-6, 1.0, std)
        obj.n_samples_ = total_n
        return obj

    def to_dict(self) -> dict:
        """
        Serialize fitted parameters and contract metadata to a dict.

        Use:
            Produces JSON-serializable scaler state for Stage 3/6 and candidate exports without pickle.
        How it works:
            Packs feature_contract_version, column lists, n_samples, mean, and scale lists.
        Concepts:
            Portable JSON model artifact serialization.
        Places used:
            CausalPreprocessor.save(), Stage 3/6 export scripts.
        Output:
            Before: fitted CausalPreprocessor. After: JSON-compatible dict.
        """
        if self.mean_ is None or self.scale_ is None:
            raise RuntimeError("Cannot serialize unfitted CausalPreprocessor.")
        return {
            "feature_contract_version": self.feature_contract_version,
            "n_samples": self.n_samples_,
            "feature_columns": self.feature_columns,
            "continuous_columns": self.continuous_columns,
            "binary_columns": self.binary_columns,
            "mean": self.mean_.tolist(),
            "scale": self.scale_.tolist(),
        }

    @classmethod
    def from_dict(cls, payload: dict, allow_custom_contract: bool = False) -> "CausalPreprocessor":
        """
        Reconstruct a fitted CausalPreprocessor from a serialized dict.

        Use:
            Restores saved scaling state while enforcing exact `v1` contract equality by default
            (or restoring custom `2.0.0-candidate` contracts cleanly when requested).
        How it works:
            Validates `payload['feature_columns'] == FEATURE_COLUMNS` unless `allow_custom_contract=True`
            (or explicit `2.0.0-candidate` contract), checks array lengths, and loads mean/scale arrays.
        Concepts:
            Schema-checked artifact deserialization.
        Places used:
            CausalPreprocessor.load(), FedShieldInferenceService.
        Output:
            Before: JSON dict payload. After: fitted CausalPreprocessor instance.
        """
        contract_ver = str(payload.get("feature_contract_version", FEATURE_CONTRACT_VERSION))
        is_custom = allow_custom_contract or (
            contract_ver != FEATURE_CONTRACT_VERSION
            and isinstance(payload.get("continuous_columns"), list)
            and isinstance(payload.get("binary_columns"), list)
        )
        if is_custom:
            c_cols = list(payload["continuous_columns"])
            b_cols = list(payload["binary_columns"])
            if payload.get("feature_columns") != (c_cols + b_cols):
                raise ValueError("Custom CausalPreprocessor feature_columns must equal continuous_columns + binary_columns.")
            obj = cls(continuous_columns=c_cols, binary_columns=b_cols, feature_contract_version=contract_ver)
        else:
            if payload.get("feature_columns") != FEATURE_COLUMNS:
                raise ValueError("Feature contract mismatch while loading CausalPreprocessor.")
            obj = cls()
        obj.n_samples_ = int(payload["n_samples"])
        obj.mean_ = np.asarray(payload["mean"], dtype=np.float64)
        obj.scale_ = np.asarray(payload["scale"], dtype=np.float64)
        if len(obj.mean_) != len(obj.continuous_columns) or len(obj.scale_) != len(obj.continuous_columns):
            raise ValueError("Continuous scaler vector length mismatch while loading CausalPreprocessor.")
        return obj

    def save(self, path: str) -> None:
        """
        Write preprocessor parameters cleanly to JSON.

        Use:
            Persists fitted scaler state alongside exported model bundles.
        How it works:
            Ensures parent directory exists and dumps self.to_dict() as UTF-8 JSON.
        Concepts:
            Reproducible zero-pickle artifact persistence.
        Places used:
            Stage 3/6 export pipelines and unit tests.
        Output:
            Before: target file path. After: JSON file written on disk.
        """
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(self.to_dict(), fh, indent=2)

    @classmethod
    def load(cls, path: str) -> "CausalPreprocessor":
        """
        Load preprocessor parameters from JSON.

        Use:
            Instantiates a CausalPreprocessor at inference or evaluation time.
        How it works:
            Reads UTF-8 JSON from path and delegates to cls.from_dict().
        Concepts:
            Safe JSON-based serving artifact loading.
        Places used:
            Stage 3/5/6 evaluation and inference services, unit tests.
        Output:
            Before: JSON file path. After: fitted CausalPreprocessor instance.
        """
        with open(path, "r", encoding="utf-8") as fh:
            return cls.from_dict(json.load(fh))
