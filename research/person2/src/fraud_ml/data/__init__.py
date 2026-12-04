"""
data/__init__.py — Public exports for FedShield preprocessing & Stage 2 dataset loaders.

What this file does:
    Exposes CausalPreprocessor and split/dataset loaders once implemented.

Overall design:
    Thin package export layer.

Elements:
    CausalPreprocessor.

Final output:
    Package namespace exports.
"""

from src.fraud_ml.data.preprocessing import CausalPreprocessor

__all__ = ["CausalPreprocessor"]
