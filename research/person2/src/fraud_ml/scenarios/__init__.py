"""
__init__.py — Public Stage 4 emerging-scenario and delayed-review simulator exports.

What this file does:
    Exposes the primary Stage 4 Phase 4.2 & 4.3 classes and functions from `emerging.py` and
    `review_simulator.py` under `src.fraud_ml.scenarios` lazily via PEP 562 `__getattr__`.

Overall design:
    Uses module-level `__getattr__` lazy imports instead of eager submodule imports so running
    `python -m src.fraud_ml.scenarios.emerging` never triggers a `runpy` double-import
    `RuntimeWarning`, while preserving direct `from src.fraud_ml.scenarios import ...` imports.

Elements:
    CausalPreEmergenceScorer, DelayedReviewSimulator, resolve_eligible_round,
    run_multi_seed_review_simulation, resolve_round_schedule, build_round_manifests_for_seed,
    run_independence_audit, load_round_bank_split, load_round_bank_dataloader,
    build_person3_replay, build_emerging_scenario, __getattr__.

Final output:
    Clean, warning-free Python package namespace `src.fraud_ml.scenarios`.
"""

from importlib import import_module
from typing import Any

_EXPORT_MAP: dict[str, tuple[str, str]] = {
    "CausalPreEmergenceScorer": ("src.fraud_ml.scenarios.review_simulator", "CausalPreEmergenceScorer"),
    "DelayedReviewSimulator": ("src.fraud_ml.scenarios.review_simulator", "DelayedReviewSimulator"),
    "resolve_eligible_round": ("src.fraud_ml.scenarios.review_simulator", "resolve_eligible_round"),
    "run_multi_seed_review_simulation": (
        "src.fraud_ml.scenarios.review_simulator",
        "run_multi_seed_review_simulation",
    ),
    "build_emerging_scenario": ("src.fraud_ml.scenarios.emerging", "build_emerging_scenario"),
    "build_person3_replay": ("src.fraud_ml.scenarios.emerging", "build_person3_replay"),
    "build_round_manifests_for_seed": (
        "src.fraud_ml.scenarios.emerging",
        "build_round_manifests_for_seed",
    ),
    "load_round_bank_dataloader": ("src.fraud_ml.scenarios.emerging", "load_round_bank_dataloader"),
    "load_round_bank_split": ("src.fraud_ml.scenarios.emerging", "load_round_bank_split"),
    "resolve_round_schedule": ("src.fraud_ml.scenarios.emerging", "resolve_round_schedule"),
    "run_independence_audit": ("src.fraud_ml.scenarios.emerging", "run_independence_audit"),
}

__all__ = sorted(_EXPORT_MAP.keys())


def __getattr__(name: str) -> Any:
    """
    Lazily resolve public symbols from `emerging` or `review_simulator` on attribute access.

    Use: Supports `from src.fraud_ml.scenarios import ...` without eager `runpy` conflicts.
    How it works: Looks up `name` in `_EXPORT_MAP`, imports the target submodule on demand via
                  `importlib.import_module`, caches the attribute in module globals, and returns it.
    Concepts: PEP 562 lazy module attribute resolution.
    Places used: Python import machinery when callers import symbols from `src.fraud_ml.scenarios`.
    Output: Before: symbol name string. After: resolved class or function object (or AttributeError).
    """
    if name not in _EXPORT_MAP:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod_name, attr_name = _EXPORT_MAP[name]
    val = getattr(import_module(mod_name), attr_name)
    globals()[name] = val
    return val
