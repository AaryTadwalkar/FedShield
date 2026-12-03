"""Bank-bound CPU inference for the frozen FedShield v1 demonstration bundle."""

import hashlib
import json
from collections.abc import Mapping
from datetime import datetime
from pathlib import Path, PurePosixPath

import numpy as np
import pandas as pd
import torch

from src.fraud_ml.data.preprocessing import CausalPreprocessor
from src.fraud_ml.features.feature_engineering import (
    BINARY_FEATURE_COLUMNS, CONTINUOUS_FEATURE_COLUMNS, FEATURE_COLUMNS, FEATURE_CONTRACT_VERSION,
    MERCHANT_CATEGORY_VOCAB, REQUIRED_INPUT_COLUMNS, TRANSACTION_TYPE_VOCAB,
    _normalize_utc_naive, engineer_single_transaction,
)
from src.fraud_ml.models.mlp import FedShieldMLP

BANKS = ('Axis', 'HDFC', 'ICICI', 'Kotak', 'SBI')
ASSETS = {'model.pt', 'model_config.json', 'model_contract.json', 'feature_contract.json',
          'preprocessor.json', 'bank_thresholds.json', 'provenance.json'}


def sha256(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def verify_bundle(root, expected_index_sha256):
    """Compare against a reference index digest obtained separately from the ZIP."""
    root = Path(root).resolve(strict=True)
    index = root / 'sha256_index.json'
    if sha256(index) != expected_index_sha256:
        raise ValueError('Release index digest mismatch')
    entries = read_json(index)
    if not ASSETS.issubset(entries):
        raise ValueError('Incomplete release index')
    for name, expected in entries.items():
        relative = PurePosixPath(name)
        if relative.is_absolute() or '..' in relative.parts or '\\' in name or ':' in name:
            raise ValueError('Invalid release asset path')
        path = root / name
        if not path.resolve().is_relative_to(root) or not path.is_file() or sha256(path) != expected:
            raise ValueError(f'Release asset missing or digest mismatch: {name}')
    return root


class BankBoundInference:
    """Read-only binary scorer. The caller supplies the authenticated scoring bank."""

    def __init__(self, bundle, *, expected_index_sha256):
        root = verify_bundle(bundle, expected_index_sha256)
        config = read_json(root / 'model_config.json')
        contract = read_json(root / 'model_contract.json')
        features = read_json(root / 'feature_contract.json')
        scaler = read_json(root / 'preprocessor.json')
        if not (features['ordered_feature_list'] == contract['feature_columns'] == scaler['feature_columns'] == FEATURE_COLUMNS
                and features['feature_contract_version'] == contract['feature_contract_version']
                == scaler['feature_contract_version'] == config['feature_schema_version'] == FEATURE_CONTRACT_VERSION
                and scaler['continuous_columns'] == CONTINUOUS_FEATURE_COLUMNS
                and scaler['binary_columns'] == BINARY_FEATURE_COLUMNS):
            raise ValueError('Model/scaler feature schema mismatch')
        self.model_version = config['model_version']
        self.feature_schema_version = config['feature_schema_version']
        self.preprocessor = CausalPreprocessor.from_dict(scaler)
        means, scales = self.preprocessor.mean_, self.preprocessor.scale_
        if (means.shape != (20,) or scales.shape != (20,) or self.preprocessor.n_samples_ <= 0
                or not np.isfinite(means).all() or not np.isfinite(scales).all() or np.any(scales <= 0)):
            raise ValueError('Invalid preprocessor statistics')
        table = read_json(root / 'bank_thresholds.json')
        if (table['model_version'] != self.model_version or table['comparison'] != '>='
                or set(table['banks']) != set(BANKS)):
            raise ValueError('Bank threshold binding mismatch')
        self._threshold_set = table['threshold_set_id']
        self._thresholds = table['banks']
        if any(type(v) not in (int, float) or not 0 <= v <= 1 for v in self._thresholds.values()):
            raise ValueError('Invalid bank threshold')
        self.model = FedShieldMLP.load_checkpoint(root / 'model.pt', map_location='cpu').eval()
        architecture = self.model.get_config()
        if (architecture != config['architecture'] or self.model.count_parameters() != 4289
                or not np.isfinite(self.model.get_parameters_vector()).all()):
            raise ValueError('Unsupported checkpoint architecture or tensor values')

    def _threshold(self, bank):
        if not isinstance(bank, str) or bank not in self._thresholds:
            raise ValueError('An exact scoring bank identifier is required')
        return self._thresholds[bank]

    def model_alert(self, bank, risk_score):
        """Use the exact stored threshold; equality alerts."""
        threshold = self._threshold(bank)
        if not 0 <= risk_score <= 1:
            raise ValueError('Risk score is outside [0, 1]')
        return bool(risk_score >= threshold)

    def _feature_table(self, features):
        if isinstance(features, Mapping):
            if set(features) != set(FEATURE_COLUMNS):
                raise ValueError('Feature record must contain exactly the 33 named columns')
            features = pd.DataFrame([{name: features[name] for name in FEATURE_COLUMNS}])
        if not isinstance(features, pd.DataFrame) or list(features.columns) != FEATURE_COLUMNS or features.empty:
            raise ValueError('Supply a nonempty table in frozen feature order or a single named record')
        if any(dtype.kind not in 'iuf' for dtype in features.dtypes):
            raise ValueError('Features must be real numeric values')
        values = features.to_numpy(dtype=np.float64)
        if not np.isfinite(values).all() or not np.isin(features[BINARY_FEATURE_COLUMNS].to_numpy(), [0, 1]).all():
            raise ValueError('Nonfinite features or nonbinary indicator')
        return features

    def _preprocess(self, features):
        with np.errstate(over='ignore', invalid='ignore'):
            transformed = self.preprocessor.transform(features)
        if not np.isfinite(transformed).all():
            raise ValueError('Preprocessed values exceed the finite float32 domain')
        return transformed

    def _score(self, features):
        with torch.inference_mode():
            scores = self.model.predict_proba(torch.from_numpy(features)).flatten().numpy()
        if not np.isfinite(scores).all():
            raise ValueError('Model produced a nonfinite score')
        return scores

    def score_features(self, bank, features, *, transaction_ids=None):
        """Score a named single record or an ordered DataFrame, returning responses in row order."""
        threshold = self._threshold(bank)
        table = self._feature_table(features)
        ids = [None] * len(table) if transaction_ids is None else transaction_ids
        if (not isinstance(ids, (list, tuple)) or len(ids) != len(table)
                or any(v is not None and (not isinstance(v, str) or not v) for v in ids)):
            raise ValueError('Transaction IDs must align with feature rows')
        return [dict(transaction_id=tid, scoring_bank=bank, fraud_risk_score=float(score),
                     applied_threshold=threshold, threshold_id=f'{self._threshold_set}:{bank}',
                     model_alert=self.model_alert(bank, float(score)), model_version=self.model_version,
                     feature_schema_version=self.feature_schema_version, status='scored_engineered_features')
                for tid, score in zip(ids, self._score(self._preprocess(table)), strict=True)]

    def extract_transaction(self, bank, transaction, history, *, account_banks):
        """Validate an authoritative, bank-scoped raw snapshot before calling the frozen extractor."""
        self._threshold(bank)
        required = [*REQUIRED_INPUT_COLUMNS, 'transaction_id', 'bank_id']
        if not isinstance(transaction, Mapping) or any(k not in transaction for k in required):
            raise ValueError('Missing required raw transaction fields')
        if not isinstance(account_banks, Mapping) or not isinstance(history, pd.DataFrame):
            raise ValueError('A bank ownership lookup and explicit history table are required')
        if not history.empty and any(k not in history.columns for k in required):
            raise ValueError('History does not match raw transaction schema')
        target = pd.DataFrame([dict(transaction)])[required]
        previous = history[required].copy() if not history.empty else target.iloc[:0].copy()
        combined = pd.concat([previous, target], ignore_index=True)
        for field in ('transaction_id', 'sender_account_id', 'receiver_account_id'):
            if not combined[field].map(lambda v: isinstance(v, str) and bool(v)).all():
                raise ValueError(f'Invalid or missing {field}')
        if not combined['bank_id'].eq(bank).all() or not combined['sender_account_id'].map(account_banks).eq(bank).all():
            raise ValueError('Request or history does not belong to the authenticated sender bank')
        if (not combined['transaction_type'].isin(TRANSACTION_TYPE_VOCAB).all()
                or not combined['merchant_category'].isin(MERCHANT_CATEGORY_VOCAB).all()):
            raise ValueError('Unknown transaction type or merchant category')
        if (combined['amount'].dtype.kind not in 'iuf' or not np.isfinite(combined['amount']).all()
                or not combined['amount'].gt(0).all()):
            raise ValueError('Raw amounts must be positive finite numbers')
        if not combined['timestamp'].map(lambda v: isinstance(v, (str, datetime))).all():
            raise ValueError('Raw timestamps must be datetime or ISO text')
        times = _normalize_utc_naive(combined['timestamp'])
        if times.isna().any() or not times.eq(times.dt.floor('s')).all():
            raise ValueError('Raw demo mode supports whole-second timestamps only')
        prior = combined.iloc[:-1].copy()
        same = prior['transaction_id'].eq(transaction['transaction_id'])
        if same.any() or not prior['transaction_id'].is_unique:
            raise ValueError('Duplicate or current transaction in history')
        if (times.iloc[:-1] >= times.iloc[-1]).any():
            raise ValueError('History must be strictly earlier; equal-second order is unresolved')
        prior['timestamp'] = times.iloc[:-1]
        tx = target.iloc[0].to_dict()
        tx['timestamp'] = times.iloc[-1]
        return engineer_single_transaction(tx, prior)

    def score_transaction(self, bank, transaction, history, *, account_banks):
        """Score the current transaction using only the supplied pre-decision bank history."""
        features = self.extract_transaction(bank, transaction, history, account_banks=account_banks)
        result, = self.score_features(bank, features, transaction_ids=[transaction['transaction_id']])
        result['status'] = 'scored_raw_transaction'
        return result
