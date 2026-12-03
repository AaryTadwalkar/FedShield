"""
features/__init__.py — Public exports for FedShield feature engineering contract v1.

What this file does:
    Exposes engineer_features, engineer_single_transaction, FEATURE_COLUMNS, and
    related contract constants at package level (src.fraud_ml.features).

Overall design:
    Thin re-export module ensuring clean imports across tests, dataset builders, and APIs.

Elements:
    FEATURE_CONTRACT_VERSION, FEATURE_COLUMNS, CONTINUOUS_FEATURE_COLUMNS,
    BINARY_FEATURE_COLUMNS, TRANSACTION_TYPE_VOCAB, MERCHANT_CATEGORY_VOCAB,
    engineer_features, engineer_single_transaction.

Final output:
    Package namespace exports.
"""

from src.fraud_ml.features.feature_engineering import (
    FEATURE_CONTRACT_VERSION,
    FEATURE_COLUMNS,
    CONTINUOUS_FEATURE_COLUMNS,
    BINARY_FEATURE_COLUMNS,
    TRANSACTION_TYPE_VOCAB,
    MERCHANT_CATEGORY_VOCAB,
    engineer_features,
    engineer_single_transaction,
)

__all__ = [
    "FEATURE_CONTRACT_VERSION",
    "FEATURE_COLUMNS",
    "CONTINUOUS_FEATURE_COLUMNS",
    "BINARY_FEATURE_COLUMNS",
    "TRANSACTION_TYPE_VOCAB",
    "MERCHANT_CATEGORY_VOCAB",
    "engineer_features",
    "engineer_single_transaction",
]
