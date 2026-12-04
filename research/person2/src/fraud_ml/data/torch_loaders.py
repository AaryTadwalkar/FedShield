"""
torch_loaders.py — Bank-local & centralized PyTorch Dataset/DataLoader builders (Stage 3-5).

What this file does:
    Provides BankTransactionDataset, capped positive-class loss weighting (`compute_pos_weight`),
    and leak-safe DataLoader factories (`create_bank_dataloader`, `create_centralized_dataloader`)
    consuming dataset_v2 splits and CausalPreprocessor with Stage 4 `exclude_patterns` support.

Overall design:
    - Delegates raw parquet loading strictly to `splits.py` (preserving `include_test=False`).
    - Enforces aligned split lengths, strictly binary `{0, 1}` targets, and finite real numeric
      tensors across datasets and `compute_pos_weight`.
    - Filters rows by `metadata["fraud_type"]` (`exclude_patterns`) and optional `phases` via one
      shared helper so bank-local silos and centralized reference stay structurally identical.
    - Emits `(float32 [B, 33], float32 [B, 1])` batches ready for `FedShieldMLP` + `BCEWithLogitsLoss`.

Elements:
    _validate_binary_labels(raw, name) -> np.ndarray
    BankTransactionDataset (__init__, __len__, __getitem__)
    compute_pos_weight(y_train, max_weight=50.0) -> float
    _normalize_str_filter(values) -> Optional[set[str]]
    _build_dataloader_from_split(...) -> DataLoader
    create_bank_dataloader(...) -> DataLoader
    create_centralized_dataloader(...) -> DataLoader

Final output:
    Deterministic PyTorch `DataLoader` instances and bounded float `pos_weight` values in `(0, max_weight]`.
"""

import math
from typing import Any, Iterable, Optional, Union

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

from src.fraud_ml.data.preprocessing import CausalPreprocessor
from src.fraud_ml.data.splits import load_bank_split, load_centralized_split


def _validate_binary_labels(raw: Any, name: str = "labels") -> np.ndarray:
    """
    Validate and convert a 1-D (or `(N, 1)`) label container into binary `{0, 1}` int64 values.

    Use: Prevents silent `int64` truncation of fractional floats (e.g. `[0.9, 0.1]`), bools,
         complex numbers, NaNs, or multi-column arrays in `BankTransactionDataset` and `compute_pos_weight`.
    How it works: Extracts NumPy arrays (checking Tensor/sequence elements for bool/complex),
                  verifies 1-D or `(N, 1)` shape, enforces real numeric dtype `{"i", "u", "f"}`,
                  checks finiteness, and confirms every entry equals exact `0.0` or `1.0`.
    Concepts: Strict binary label contract enforcement without lossy truncation.
    Places used: `BankTransactionDataset.__init__()`, `compute_pos_weight()`.
    Output: Before: raw array/Series/Tensor of targets. After: contiguous 1-D `int64` `{0, 1}` array.
    """
    if isinstance(raw, torch.Tensor):
        if raw.dtype == torch.bool or raw.is_complex():
            raise ValueError(f"{name} tensor must be real numeric {{0, 1}}, got dtype {raw.dtype}.")
        arr_raw = raw.detach().cpu().numpy()
    elif isinstance(raw, (list, tuple)):
        flat_items = [el for item in raw for el in (item if isinstance(item, (list, tuple)) else [item])]
        if any(isinstance(el, (bool, np.bool_, complex, np.complexfloating, str, bytes)) or el is None for el in flat_items):
            raise ValueError(f"{name} sequence contains invalid non-real-numeric elements.")
        arr_raw = np.asarray(raw)
    else:
        arr_raw = np.asarray(raw)

    if arr_raw.dtype.kind not in {"i", "u", "f"}:
        raise ValueError(f"{name} must contain real numeric binary values {{0, 1}}, got dtype {arr_raw.dtype}.")
    if arr_raw.ndim == 2 and arr_raw.shape[1] == 1:
        arr_1d = arr_raw.reshape(-1)
    elif arr_raw.ndim == 1:
        arr_1d = arr_raw
    else:
        raise ValueError(f"{name} must be 1-D or shape (N, 1), got shape {arr_raw.shape}.")

    if arr_1d.size == 0:
        raise ValueError(f"{name} cannot be empty.")

    arr_f = np.asarray(arr_1d, dtype=np.float64)
    if not np.all(np.isfinite(arr_f)):
        raise ValueError(f"{name} contains NaN or Inf values.")
    if not np.all((arr_f == 0.0) | (arr_f == 1.0)):
        raise ValueError(f"{name} must contain strictly binary values {{0, 1}}.")
    return arr_f.astype(np.int64)


class BankTransactionDataset(Dataset):
    """
    In-memory PyTorch Dataset wrapping standardized `(N, 33)` features and `(N, 1)` targets.

    Use:
        Feeds bank-local or centralized transaction batches into `FedShieldMLP` training and
        validation loops without keeping DataFrame or metadata references in memory.
    What this class contains:
        Contiguous float32 CPU tensors `self.X` of shape `(N, n_features)` and `self.y` of shape `(N, 1)`.
    Technologies used and why:
        PyTorch `Dataset` backed by `torch.from_numpy` float32 tensors for zero-copy batching
        and direct shape compatibility with `BCEWithLogitsLoss` `(B, 1)` logits.
    Key design and overall design:
        Validates non-emptiness, 2-D finite real feature matrix shape, aligned sample counts,
        and strictly binary `{0, 1}` targets at construction time so training loops never fail silently.
    """

    def __init__(
        self,
        X: Union[np.ndarray, torch.Tensor],
        y: Union[np.ndarray, pd.Series, torch.Tensor],
    ) -> None:
        """
        Validate and wrap preprocessed features `X` and binary labels `y` as float32 tensors.

        Use: Instantiated by `create_bank_dataloader` / `create_centralized_dataloader` or directly.
        How it works: Validates real non-bool numeric 2-D `X` and strictly binary `{0, 1}` `y`,
                      casts both to finite `float32` arrays, reshapes `y` to `(N, 1)`, checks
                      length alignment, and stores contiguous CPU tensors.
        Concepts: Tensor contract enforcement (`(N, 33)` features, `(N, 1)` binary BCE targets).
        Places used: torch_loaders.py, run_stage3_mlp.py, Stage 4-5 trainers.
        Output: Before: feature array & label vector. After: validated `BankTransactionDataset`.
        """
        if isinstance(X, torch.Tensor):
            if X.dtype == torch.bool or X.is_complex():
                raise ValueError(f"X tensor must be real numeric, got dtype {X.dtype}.")
            x_raw = X.detach().cpu().numpy()
        else:
            x_raw = np.asarray(X)
        if x_raw.dtype.kind not in {"i", "u", "f"}:
            raise ValueError(f"X must be real numeric, got dtype {x_raw.dtype}.")
        if x_raw.ndim != 2 or x_raw.shape[0] == 0 or x_raw.shape[1] == 0:
            raise ValueError(f"X must be a non-empty 2-D array, got shape {x_raw.shape}.")
        with np.errstate(over="ignore"):
            x_arr = np.asarray(x_raw, dtype=np.float32)
        if not np.all(np.isfinite(x_arr)):
            raise ValueError("X contains NaN, Inf, or float32-overflowing values.")

        y_bin = _validate_binary_labels(y, name="y")
        if y_bin.shape[0] != x_arr.shape[0]:
            raise ValueError(f"Sample mismatch: X has {x_arr.shape[0]} rows, y has {y_bin.shape[0]}.")
        y_arr = y_bin.astype(np.float32).reshape(-1, 1)

        self.X: torch.Tensor = torch.from_numpy(np.ascontiguousarray(x_arr))
        self.y: torch.Tensor = torch.from_numpy(np.ascontiguousarray(y_arr))

    def __len__(self) -> int:
        """
        Return the total number of transactions stored in this dataset.

        Use: Queried by PyTorch `DataLoader` and experiment reporting to determine dataset size.
        How it works: Returns the leading dimension (`N`) of `self.X`.
        Concepts: Standard PyTorch map-style `Dataset` protocol.
        Places used: `torch.utils.data.DataLoader`, Stage 3-5 trainers and unit tests.
        Output: Before: `BankTransactionDataset` instance. After: integer sample count `N`.
        """
        return int(self.X.shape[0])

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Return the `(feature_vector [n_features], target_label [1])` tensor pair at `idx`.

        Use: Indexed by PyTorch `DataLoader` workers during mini-batch collation.
        How it works: Slices row `idx` from pre-validated contiguous CPU tensors `self.X` and `self.y`.
        Concepts: Zero-copy PyTorch tensor indexing for mini-batch SGD.
        Places used: `torch.utils.data.DataLoader`, `test_stage3_models.py`.
        Output: Before: integer index `idx`. After: tuple `(x_row [33], y_row [1])` of float32 tensors.
        """
        return self.X[idx], self.y[idx]


def compute_pos_weight(
    y_train: Union[np.ndarray, pd.Series, pd.DataFrame, torch.Tensor],
    max_weight: float = 50.0,
) -> float:
    """
    Compute bounded negative-to-positive BCEWithLogitsLoss weight strictly from training labels.

    Use: Mitigates severe fraud class imbalance (~1-4% positive) while bounding gradient spikes.
    How it works: Validates `max_weight` is finite and `> 0`, extracts a single `"label"` (or
                  1-column) DataFrame/Series/Tensor/array, enforces strictly binary `{0, 1}` values,
                  returns neutral `min(1.0, max_weight)` when only one class is present (`n_pos == 0`
                  or `n_neg == 0`), and otherwise returns `min(max_weight, n_neg / n_pos)`.
    Concepts: Train-only cost-sensitive weighting bounded inside `(0, max_weight]`.
    Places used: run_stage3_mlp.py, Stage 4-6 trainers, Person 2 FL clients.
    Output: Before: training label array. After: finite float positive class weight in `(0, max_weight]`.
    """
    if isinstance(max_weight, (bool, np.bool_, complex, np.complexfloating)):
        raise ValueError(f"max_weight must be a finite float > 0, got {max_weight!r}.")
    mw = float(max_weight)
    if not math.isfinite(mw) or mw <= 0.0:
        raise ValueError(f"max_weight must be a finite float > 0, got {max_weight}.")

    if isinstance(y_train, pd.DataFrame):
        if "label" in y_train.columns:
            label_col = y_train["label"]
            if isinstance(label_col, pd.DataFrame):
                raise ValueError("y_train DataFrame contains duplicate 'label' columns.")
            raw = label_col.to_numpy()
        elif y_train.shape[1] == 1:
            raw = y_train.iloc[:, 0].to_numpy()
        else:
            raise ValueError(
                f"y_train DataFrame must contain 'label' or exactly 1 column, got {list(y_train.columns)}."
            )
    else:
        raw = y_train

    y_arr = _validate_binary_labels(raw, name="y_train")
    n_pos = int((y_arr == 1).sum())
    n_neg = int((y_arr == 0).sum())
    if n_pos == 0 or n_neg == 0:
        return float(min(1.0, mw))
    return float(min(mw, float(n_neg / n_pos)))


def _normalize_str_filter(values: Optional[Union[str, Iterable[str]]]) -> Optional[set[str]]:
    """
    Normalize an optional string or iterable of strings into a non-empty set (or `None`).

    Use: Accepts either single names (e.g. `"possible_account_takeover"`) or collections in
         `exclude_patterns` and `phases` filter arguments uniformly.
    How it works: Returns `None` for `None` or empty iterables, wraps a single `str` in a 1-element
                  set, and coerces iterable elements to `set[str]`.
    Concepts: Polymorphic optional filter normalization.
    Places used: `_build_dataloader_from_split()`.
    Output: Before: `None`, `str`, or iterable of strings. After: `set[str]` or `None`.
    """
    if values is None:
        return None
    if isinstance(values, str):
        return {values}
    vals = {str(v) for v in values}
    return vals if vals else None


def _build_dataloader_from_split(
    x_df: pd.DataFrame,
    y_df: pd.DataFrame,
    m_df: pd.DataFrame,
    preprocessor: CausalPreprocessor,
    batch_size: int = 256,
    shuffle: bool = True,
    exclude_patterns: Optional[Union[str, Iterable[str]]] = None,
    phases: Optional[Union[str, Iterable[str]]] = None,
    seed: Optional[int] = None,
    drop_last: bool = False,
    num_workers: int = 0,
) -> DataLoader:
    """
    Filter aligned split DataFrames, transform features, and wrap in a PyTorch DataLoader.

    Use: Shared internal builder guaranteeing parity between bank-local and centralized loaders.
    How it works: Validates aligned `(x_df, y_df, m_df)` row counts and `"label"` presence,
                  applies optional `exclude_patterns` (`fraud_type`) and `phases` masks,
                  transforms `x_df` via fitted `CausalPreprocessor`, wraps `(X, y)` in
                  `BankTransactionDataset`, and configures deterministic seeded shuffling.
    Concepts: Uniform data pipeline supporting Stage 4 emerging-pattern holdout filtering.
    Places used: create_bank_dataloader(), create_centralized_dataloader().
    Output: Before: raw `(X_df, y_df, m_df)` triplet. After: ready PyTorch `DataLoader`.
    """
    if not isinstance(preprocessor, CausalPreprocessor):
        raise TypeError("preprocessor must be a fitted CausalPreprocessor instance.")
    if isinstance(batch_size, bool) or int(batch_size) <= 0:
        raise ValueError(f"batch_size must be positive, got {batch_size}.")
    if isinstance(num_workers, bool) or int(num_workers) < 0:
        raise ValueError(f"num_workers must be >= 0, got {num_workers}.")
    if not (len(x_df) == len(y_df) == len(m_df)):
        raise ValueError(
            f"Split length mismatch: x_df={len(x_df)}, y_df={len(y_df)}, m_df={len(m_df)}."
        )
    if "label" not in y_df.columns:
        raise ValueError("Label DataFrame missing required 'label' column.")

    mask = np.ones(len(x_df), dtype=bool)
    excl_set = _normalize_str_filter(exclude_patterns)
    if excl_set is not None:
        if "fraud_type" not in m_df.columns:
            raise ValueError("Metadata DataFrame missing 'fraud_type' required for exclude_patterns.")
        mask &= ~m_df["fraud_type"].isin(excl_set).to_numpy()

    phase_set = _normalize_str_filter(phases)
    if phase_set is not None:
        if "phase" not in m_df.columns:
            raise ValueError("Metadata DataFrame missing 'phase' required for phase filtering.")
        mask &= m_df["phase"].isin(phase_set).to_numpy()

    if not np.any(mask):
        raise ValueError("No rows remain after applying exclude_patterns/phases filters.")

    x_filt = x_df.loc[mask].reset_index(drop=True)
    y_filt = y_df.loc[mask, "label"].to_numpy()
    x_scaled = preprocessor.transform(x_filt, dtype=np.float32)

    dataset = BankTransactionDataset(x_scaled, y_filt)
    generator = None
    if shuffle and seed is not None:
        generator = torch.Generator()
        generator.manual_seed(int(seed))

    return DataLoader(
        dataset,
        batch_size=int(batch_size),
        shuffle=bool(shuffle),
        drop_last=bool(drop_last),
        num_workers=int(num_workers),
        generator=generator,
    )


def create_bank_dataloader(
    v2_dir: str,
    bank_id: str,
    split: str,
    preprocessor: CausalPreprocessor,
    batch_size: int = 256,
    shuffle: bool = True,
    include_test: bool = False,
    exclude_patterns: Optional[Union[str, Iterable[str]]] = None,
    phases: Optional[Union[str, Iterable[str]]] = None,
    seed: Optional[int] = None,
    drop_last: bool = False,
    num_workers: int = 0,
) -> DataLoader:
    """
    Create a PyTorch DataLoader for one bank's strictly isolated `dataset_v2` split.

    Use: Primary local client DataLoader for Stage 3 local MLPs and Stage 4-5 FL rounds.
    How it works: Calls `load_bank_split(v2_dir, bank_id, split, include_test=include_test)`
                  and delegates filtering, scaling, and wrapping to `_build_dataloader_from_split`.
    Concepts: Silo data isolation, held-out test guard, Stage 4 pattern masking.
    Places used: run_stage3_mlp.py, Person 2 FL clients.
    Output: Before: bank ID & split selector. After: PyTorch `DataLoader` yielding `(X, y)`.
    """
    x_df, y_df, m_df = load_bank_split(v2_dir, bank_id, split, include_test=include_test)
    return _build_dataloader_from_split(
        x_df=x_df,
        y_df=y_df,
        m_df=m_df,
        preprocessor=preprocessor,
        batch_size=batch_size,
        shuffle=shuffle,
        exclude_patterns=exclude_patterns,
        phases=phases,
        seed=seed,
        drop_last=drop_last,
        num_workers=num_workers,
    )


def create_centralized_dataloader(
    v2_dir: str,
    split: str,
    preprocessor: CausalPreprocessor,
    batch_size: int = 256,
    shuffle: bool = True,
    include_test: bool = False,
    exclude_patterns: Optional[Union[str, Iterable[str]]] = None,
    phases: Optional[Union[str, Iterable[str]]] = None,
    seed: Optional[int] = None,
    drop_last: bool = False,
    num_workers: int = 0,
) -> DataLoader:
    """
    Create a PyTorch DataLoader for the non-private centralized reference `dataset_v2` split.

    Use: Loads pooled training/validation batches for centralized upper-bound MLP benchmarks.
    How it works: Calls `load_centralized_split(v2_dir, split, include_test=include_test)`
                  and delegates filtering, scaling, and wrapping to `_build_dataloader_from_split`.
    Concepts: Non-private centralized benchmark parity with bank-local DataLoaders.
    Places used: run_stage3_mlp.py, Stage 5 evaluation.
    Output: Before: dataset dir & split selector. After: PyTorch `DataLoader` yielding `(X, y)`.
    """
    x_df, y_df, m_df = load_centralized_split(v2_dir, split, include_test=include_test)
    return _build_dataloader_from_split(
        x_df=x_df,
        y_df=y_df,
        m_df=m_df,
        preprocessor=preprocessor,
        batch_size=batch_size,
        shuffle=shuffle,
        exclude_patterns=exclude_patterns,
        phases=phases,
        seed=seed,
        drop_last=drop_last,
        num_workers=num_workers,
    )
