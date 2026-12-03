"""
overlap.py — Contract J exact overlap coefficient computation.

What this file does:
    Implements the mathematically frozen Histogram Intersection / Overlap Coefficient:
        overlap = sum(min(P_fraud_bin_i, P_genuine_bin_i))
    for both amount (20 quantile bins from the combined distribution) and
    hour-of-day (24 bins, one per hour), as specified by Contract J.

Overall design:
    Two pure functions, no side effects, no I/O. Both functions operate on
    numpy arrays of raw values and return a float in [0.0, 1.0].
    A helper _normalise() centralises probability-distribution normalisation.

Elements:
    compute_amount_overlap(fraud_amounts, genuine_amounts, n_bins=20) -> float
    compute_hour_overlap(fraud_hours, genuine_hours) -> float
    _normalise(hist) -> np.ndarray

Final output:
    Float in [0.0, 1.0]. Contract J requires >= 0.95 for both amount and hour.
    The generator (__main__.py) treats a value below 0.95 as a hard failure.
"""

import numpy as np


def _normalise(hist: np.ndarray) -> np.ndarray:
    """
    Normalise a histogram to a probability distribution (sum = 1).

    Use:
        Called internally by both overlap functions to produce P_fraud and
        P_genuine distributions before computing sum(min(P_fraud, P_genuine)).
    How it works:
        Divides counts by total sum; returns all-zeros when total is zero to
        avoid division-by-zero.
    Concepts:
        Discrete probability mass function normalisation.
    Places used:
        data/generators/overlap.py (compute_amount_overlap, compute_hour_overlap).
    Output:
        Before: integer count array. After: float array summing to 1.0 or 0.0.
    """
    total = hist.sum()
    if total == 0:
        return np.zeros_like(hist, dtype=float)
    return hist.astype(float) / total


def compute_amount_overlap(
    fraud_amounts: np.ndarray,
    genuine_amounts: np.ndarray,
    n_bins: int = 20,
) -> float:
    """
    Compute the histogram-intersection overlap coefficient for INR transaction amounts.

    Use:
        Enforces Contract J (>= 0.95 overlap between fraud and genuine amount
        distributions) during generation calibration and verification tests.
    How it works:
        Pools fraud and genuine amounts, derives n_bins quantile edges with
        np.unique deduplication, histograms both classes on identical edges,
        normalises both PMFs, and returns sum(min(p_fraud, p_genuine)).
    Concepts:
        Histogram Intersection (Swain & Ballard 1991) over shared quantile bins
        for right-skewed financial amounts.
    Places used:
        data/generators/__main__.py, tests/unit/test_dataset_generation.py.
    Output:
        Before: raw 1-D amount arrays. After: float overlap in [0.0, 1.0].
    """
    if len(fraud_amounts) == 0 or len(genuine_amounts) == 0:
        return 0.0

    combined = np.concatenate([fraud_amounts, genuine_amounts])
    quantiles = np.linspace(0.0, 100.0, n_bins + 1)
    raw_edges = np.percentile(combined, quantiles)
    bin_edges = np.unique(raw_edges)

    if len(bin_edges) < 2:
        return 1.0

    fraud_hist, _ = np.histogram(fraud_amounts, bins=bin_edges)
    genuine_hist, _ = np.histogram(genuine_amounts, bins=bin_edges)

    p_fraud = _normalise(fraud_hist)
    p_genuine = _normalise(genuine_hist)

    return float(np.sum(np.minimum(p_fraud, p_genuine)))


def compute_hour_overlap(
    fraud_hours: np.ndarray,
    genuine_hours: np.ndarray,
) -> float:
    """
    Compute the histogram-intersection overlap coefficient for hour-of-day (0-23).

    Use:
        Enforces Contract J (>= 0.95 overlap between fraud and genuine hourly
        activity distributions) during calibration and verification tests.
    How it works:
        Histograms both classes onto 24 unit bins [0..24], normalises both PMFs,
        and returns sum(min(p_fraud, p_genuine)).
    Concepts:
        Histogram Intersection over discrete 24-hour bins (Contract J).
    Places used:
        data/generators/__main__.py, tests/unit/test_dataset_generation.py.
    Output:
        Before: raw 1-D hour arrays in [0, 23]. After: float overlap in [0.0, 1.0].
    """
    if len(fraud_hours) == 0 or len(genuine_hours) == 0:
        return 0.0

    bin_edges = np.arange(25)

    fraud_hist, _ = np.histogram(fraud_hours, bins=bin_edges)
    genuine_hist, _ = np.histogram(genuine_hours, bins=bin_edges)

    p_fraud = _normalise(fraud_hist)
    p_genuine = _normalise(genuine_hist)

    return float(np.sum(np.minimum(p_fraud, p_genuine)))
