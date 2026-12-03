"""
tests.unit package marker for FedShield Stage 1-6 unit and integration suites.

What this file does:
    Marks `tests/unit/` as a pytest package containing per-stage automated test suites.

Overall design:
    Separates stage-scoped test modules cleanly (`test_dataset_generation.py` through
    `test_stage6_exports.py`).

Elements:
    Submodules: `test_dataset_generation`, `test_stage2_features_and_splits`,
                `test_stage3_models`, `test_stage4_scenarios`, `test_stage5_evaluation`,
                `test_stage6_exports`.

Final output:
    Importable unit test package executed via `python -m pytest tests/unit/ -v`.
"""
