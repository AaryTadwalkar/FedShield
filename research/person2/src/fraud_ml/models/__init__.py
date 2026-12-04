"""
models/__init__.py — Public exports for FedShield neural models and CPU inference service.

What this file does:
    Exposes FedShieldMLP and FedShieldInferenceService at `src.fraud_ml.models` package level.

Overall design:
    Thin re-export module decoupled from classical baseline wrappers so CPU inference and
    federated learning clients import only the PyTorch MLP and inference contract.

Elements:
    FedShieldMLP, FedShieldInferenceService.

Final output:
    Clean package namespace exports for Stages 3-6, Person 2, and Person 3.
"""

from src.fraud_ml.models.inference import FedShieldInferenceService
from src.fraud_ml.models.mlp import FedShieldMLP

__all__ = ["FedShieldMLP", "FedShieldInferenceService"]
