"""
evaluation/__init__.py — Public exports for FedShield Stage 3-5 evaluation utilities.

What this file does:
    Exposes standard fraud evaluation functions (`metrics.py`) alongside Stage 4-5
    emerging-pattern, cross-bank transfer, adaptation-delay, and comparison-table
    utilities (`emerging_metrics.py`).

Overall design:
    Thin package re-export module preserving backward compatibility with Stage 3 imports
    while surfacing Stage 4 emerging-fraud evaluation primitives at the package level.

Elements:
    Stage 3 metrics: evaluate_binary_predictions, select_threshold_for_max_fpr,
                     recall_at_fpr, compute_per_pattern_recall.
    Stage 4 constants: EMERGING_PATTERN, KNOWN_PATTERNS, SOURCE_BANK, RECIPIENT_BANKS.
    Stage 4 emerging metrics: evaluate_scope_with_patterns,
                              compute_cross_bank_transfer_summary,
                              compute_adaptation_delay,
                              build_stage4_comparison_table.

Final output:
    Package namespace exports listed in `__all__`.
"""

from src.fraud_ml.evaluation.emerging_metrics import (
    EMERGING_PATTERN,
    KNOWN_PATTERNS,
    RECIPIENT_BANKS,
    SOURCE_BANK,
    build_stage4_comparison_table,
    compute_adaptation_delay,
    compute_cross_bank_transfer_summary,
    evaluate_scope_with_patterns,
)
from src.fraud_ml.evaluation.metrics import (
    compute_per_pattern_recall,
    evaluate_binary_predictions,
    recall_at_fpr,
    select_threshold_for_max_fpr,
)

__all__ = [
    "evaluate_binary_predictions",
    "select_threshold_for_max_fpr",
    "recall_at_fpr",
    "compute_per_pattern_recall",
    "EMERGING_PATTERN",
    "KNOWN_PATTERNS",
    "SOURCE_BANK",
    "RECIPIENT_BANKS",
    "evaluate_scope_with_patterns",
    "compute_cross_bank_transfer_summary",
    "compute_adaptation_delay",
    "build_stage4_comparison_table",
]
