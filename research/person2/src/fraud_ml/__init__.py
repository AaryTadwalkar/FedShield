"""
src/fraud_ml/__init__.py — FedShield ML pipeline package root (Stages 2-6).

What this file does:
    Marks `src.fraud_ml` as the Python package enclosing causal feature
    engineering (`features`), chronological/bank data splits (`data`), shared
    PyTorch MLP & baselines (`models`), delayed-label emerging-fraud scenarios
    (`scenarios`), evaluation metrics (`evaluation`), and experiments (`experiments`).

Overall design:
    Zero side-effect package root so CPU inference services can import
    submodules cleanly without triggering heavy training dependencies.

Elements:
    Subpackages: features, data, models, scenarios, evaluation, experiments.

Final output:
    Importable `src.fraud_ml` Python package namespace.
"""
