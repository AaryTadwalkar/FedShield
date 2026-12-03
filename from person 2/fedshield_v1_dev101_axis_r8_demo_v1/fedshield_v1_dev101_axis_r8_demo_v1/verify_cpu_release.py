"""Portable CPU smoke checks for the bundled synthetic fixtures."""

import argparse

import numpy as np
import pandas as pd
import torch

from cpu_release_adapter import BankBoundInference, FEATURE_COLUMNS, read_json


def verify_fixtures(bundle, index_sha256):
    scorer = BankBoundInference(bundle, expected_index_sha256=index_sha256)
    fixtures = read_json(bundle / 'fixtures.json')
    counts = dict(batch_scores=0, online_scores=0, threshold_boundaries=0)
    for case in fixtures['cases']:
        bank = case['bank']
        raw = case['raw']
        table = pd.DataFrame(case['engineered'], columns=FEATURE_COLUMNS)
        expected = case['expected_scores']
        ids = [r['transaction_id'] for r in raw]
        np.testing.assert_array_equal(scorer._preprocess(table), np.asarray(case['preprocessed'], dtype=np.float32))
        batch = scorer.score_features(bank, table, transaction_ids=ids)
        np.testing.assert_allclose([r['fraud_risk_score'] for r in batch], expected, atol=fixtures['score_absolute_tolerance'], rtol=0)
        assert [r['model_alert'] for r in batch] == case['expected_alerts']
        assert [r['transaction_id'] for r in batch] == ids
        for i, tx in enumerate(raw):
            prior = pd.DataFrame(raw[:i])
            owners = {tx['sender_account_id']: bank}
            extracted = scorer.extract_transaction(bank, tx, prior, account_banks=owners)
            np.testing.assert_array_equal(extracted.to_numpy(), table.iloc[[i]].to_numpy())
            actual = scorer.score_transaction(bank, tx, prior, account_banks=owners)
            assert abs(actual['fraud_risk_score'] - expected[i]) <= fixtures['score_absolute_tolerance']
            assert actual['model_alert'] == case['expected_alerts'][i]
        t = batch[0]['applied_threshold']
        assert [scorer.model_alert(bank, score) for score in (np.nextafter(t, 0.), t, np.nextafter(t, 1.))] == [False, True, True]
        counts['batch_scores'] += len(raw)
        counts['online_scores'] += len(raw)
        counts['threshold_boundaries'] += 3
    return counts


if __name__ == '__main__':
    from pathlib import Path

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('index_sha256')
    args = p.parse_args()
    torch.set_num_threads(1)
    print(verify_fixtures(Path(__file__).resolve().parent, args.index_sha256))
