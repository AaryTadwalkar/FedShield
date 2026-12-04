"""
experiments/__init__.py — FedShield Stage 3-5 experiment runners package.

What this file does:
    Marks src/fraud_ml/experiments as a package housing reproducible CLI scripts
    for Stage 3 baselines, MLP training, and Stage 4-5 evaluations.

Overall design:
    Intentionally lightweight to avoid eager submodule imports when running
    `python -m src.fraud_ml.experiments.<script>`.

Elements:
    Package metadata constants (__all__).

Final output:
    Clean package namespace for experiment entry points.
"""

__all__: list[str] = []
