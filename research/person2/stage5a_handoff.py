"""Verify only the allowlisted Stage 5A development inputs and external seal metadata."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.fraud_ml.features.feature_engineering import engineer_features

ROOT = Path(__file__).resolve().parent
BANKS = ('Axis', 'HDFC', 'ICICI', 'Kotak', 'SBI')
SEEDS = (42, 43, 44)
POPULATIONS = (101, 102)
SCENARIOS = {
    'emerging_ato_axis_allbanks_v2': ('possible_account_takeover', ('Axis',)),
    'emerging_ato_sbi_hdfc_allbanks_v2': ('possible_account_takeover', ('SBI', 'HDFC')),
    'emerging_rapid_burst_hdfc_allbanks_v2': ('rapid_burst', ('HDFC',)),
}
MAY = pd.Timestamp('2026-05-01')
JUNE = pd.Timestamp('2026-06-01')


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def paths(bundle, population, scenario=None):
    require(population in POPULATIONS, 'Only development populations 101 and 102 are eligible')
    pop = bundle / 'development_populations' / f'dev_pop_seed_{population}'
    if scenario is None:
        return pop
    require(scenario in SCENARIOS, 'Unknown Stage 5A scenario')
    return pop / 'v2/scenarios' / scenario


def load_bank(pop, bank, split):
    require(bank in BANKS and split in ('train', 'val'), 'Unsupported bank or split')
    folder = pop / 'v2/banks' / bank
    return tuple(pd.read_parquet(folder / f'{split}_{kind}.parquet')
                 for kind in ('features', 'labels', 'metadata'))


def verify_archive(bundle):
    index_path = bundle / 'SHA256_ARTIFACT_INDEX.json'
    index = read(index_path)['artifacts']
    seal = 'sealed_final_evaluation/eval_pop_seed_999_SEALED/sealed_evaluation_lock.json'
    selected = {'START_HERE_PERSON2.md', seal, 'reports/DIAGNOSTIC_KNOWN_PATTERN_PERFORMANCE.md'}
    for p in POPULATIONS:
        prefix = f'development_populations/dev_pop_seed_{p}/'
        selected.update(prefix + name for name in (
            'v1/manifest.json', 'v1/transactions.csv', 'v1/evaluation_metadata.csv',
            'v1/accounts.csv', 'v1/generation_config_v1.json', 'v2/manifest.json',
        ))
        for bank in BANKS:
            selected.update(prefix + f'v2/banks/{bank}/{split}_{kind}.parquet'
                            for split in ('train', 'val') for kind in ('features', 'labels', 'metadata'))
        for scenario in SCENARIOS:
            sub = prefix + f'v2/scenarios/{scenario}/'
            selected.update((sub + 'round_schedule.json', sub + 'scenario_config.json'))
            for seed in SEEDS:
                selected.update((sub + f'round_manifests_seed_{seed}.json', sub + f'feeds/feed_index_seed_{seed}.json'))
                selected.update(sub + f'feeds/{bank}_confirmations_seed_{seed}.json' for bank in BANKS)
    frozen = 'v1_verified_frozen/'
    selected.update(name for name in index if name.startswith((frozen, 'code_and_tests/', 'configs/')))
    for name in sorted(selected):
        path = bundle / name
        require(path.resolve().is_relative_to(bundle.resolve()), f'Bundle path escapes root: {name}')
        expected = index[name]
        require(path.stat().st_size == expected['size_bytes'] and digest(path) == expected['sha256'],
                f'Archive digest differs: {name}')
    lock = read(bundle / seal)
    require(lock['untouched_by_tuning'] and lock['model_evaluations_run'] == lock['threshold_calibrations_run'] == 0,
            'Final external seal does not declare untouched evaluation')
    registry = read(ROOT / 'data/versions/person2_sha256_827a261.json')
    for name in ('configs/model_contract_v1.json', 'configs/feature_contract_v1.json',
                 'handoff_p2/initial_mlp_v1.pt', 'handoff_p2/test_batch_v1.pt'):
        prior = 'models_export/' + name if name.startswith('handoff') else name
        path = bundle / frozen / name
        expected = registry.get(prior)
        require(expected is not None and digest(path) == expected, f'Frozen pin differs: {name}')
    return {'files_verified': len(selected), 'index_sha256': digest(index_path),
            'deliverables_manifest_sha256': digest(bundle / 'DELIVERABLES_MANIFEST.json'),
            'final_seal_sha256': digest(bundle / seal), 'final_seal_entries': lock['n_sealed_files'],
            'independently_authenticated': False}


def validate_membership(scenario_dir, scenario, seed, train):
    target, sources = SCENARIOS[scenario]
    manifest = read(scenario_dir / f'round_manifests_seed_{seed}.json')
    schedule = read(scenario_dir / 'round_schedule.json')
    cfg = read(scenario_dir / 'scenario_config.json')
    recipients = tuple(bank for bank in BANKS if bank not in sources)
    feed_index = read(scenario_dir / 'feeds' / f'feed_index_seed_{seed}.json')
    require(manifest['scenario_id'] == scenario and manifest['target_pattern'] == target
            and tuple(manifest['source_banks']) == sources and tuple(manifest['recipient_banks']) == recipients
            and manifest['seed'] == seed and manifest['confirmations_mode'] == 'all_banks'
            and not manifest['val_split_touched'] and not manifest['test_split_touched'], 'Invalid round manifest identity')
    require(cfg['scenario_id'] == feed_index['scenario_id'] == scenario
            and cfg['target_pattern'] == feed_index['target_pattern'] == target
            and tuple(cfg['source_banks']) == tuple(feed_index['source_banks']) == sources
            and tuple(cfg['recipient_banks']) == tuple(feed_index['recipient_banks']) == recipients
            and feed_index['seed'] == seed and set(feed_index['banks']) == set(BANKS)
            and feed_index['confirmations_mode'] == 'all_banks' and feed_index['scorer_scope'] == 'bank_local',
            'Scenario configuration or feed index mismatch')
    exclude_secondary = cfg['exclude_co_tagged_target_from_known']
    cutoff_list = [pd.Timestamp(v['cutoff']) for v in schedule['rounds']]
    first_target = min(meta.loc[meta['phase'].eq('T1_MarApr') & meta['fraud_type'].eq(target), 'timestamp'].min()
                       for bank, meta in train.items() if bank in sources)
    require(cutoff_list[:3] == [pd.Timestamp('2026-02-28 23:59:59')] * 3
            and cutoff_list[3] == first_target + pd.Timedelta(hours=cfg['rounds'][3]['offset_hours_after_first_ato'])
            and all(a < b for a, b in zip(cutoff_list[2:], cutoff_list[3:])) and cutoff_list[-1] < MAY,
            'Invalid chronological round schedule')
    summary = {}
    for bank, meta in train.items():
        feed = read(scenario_dir / 'feeds' / f'{bank}_confirmations_seed_{seed}.json')
        require(feed['bank_id'] == bank and feed['scenario_id'] == scenario and feed['seed'] == seed
                and feed['scorer_scope'] == 'bank_local', 'Unexpected confirmation feed scope')
        events = pd.DataFrame(feed['confirmed_events']).set_index('transaction_id')
        require(events.index.is_unique and events.index.isin(meta.index).all(), 'Duplicate or foreign feed IDs')
        entry = feed_index['banks'][bank]
        require(entry['n_confirmed_events'] == len(events) and entry['role'] == feed['role'],
                'Feed count or role differs from index')
        occurred = pd.to_datetime(events['occurred_at'])
        flagged = pd.to_datetime(events['flagged_at'])
        confirmed = pd.to_datetime(events['confirmed_at'])
        rejected = events['review_outcome'].eq('FALSE_POSITIVE_REJECTED')
        expected_label = (~rejected).astype(int)
        require((events['bank_id'] == bank).all() and (occurred == meta.loc[events.index, 'timestamp']).all()
                and (occurred <= flagged).all() and (flagged <= confirmed).all()
                and meta.loc[events.index, 'label'].eq(expected_label).all()
                and meta.loc[events.index, 'fraud_type'].fillna('').eq(events['ground_truth_fraud_type'].fillna('')).all(),
                f'Bad confirmation timestamps, bank or label: {scenario}/{seed}/{bank}')
        expected_round = [next((f'R{i}' for i, cutoff in enumerate(cutoff_list, 1) if i >= 5 and ts <= cutoff),
                               'PENDING_POST_T1') for ts in confirmed]
        require(events['eligible_from_round'].tolist() == expected_round, 'Review eligibility field disagrees with cutoffs')
        primary = meta['fraud_type'].eq(target).fillna(False)
        secondary = meta['pattern_tags'].fillna('').str.split('|', regex=False).map(lambda tags: target in tags) & ~primary
        confirmed = confirmed.loc[~rejected]
        known = events.loc[confirmed.index, 'review_outcome'].eq('CONFIRMED_KNOWN_FRAUD')
        require((~known == primary.loc[confirmed.index]).all() and (bank in sources or known.all()),
                'Target confirmation wrongly classified or sent to recipient')
        if exclude_secondary and bank in recipients:
            require(not secondary.loc[events.index].any(), 'Recipient target co-tag in confirmation feed')
        t0 = meta['phase'].eq('T0_JanFeb')
        t1 = meta['phase'].eq('T1_MarApr')
        gen = meta['label'].eq(0)
        summary[bank] = []
        for i, (rid, cutoff) in enumerate(zip(manifest['rounds'], cutoff_list, strict=True), 1):
            round_meta = manifest['rounds'][rid]
            require(rid == f'R{i}' and pd.Timestamp(round_meta['cutoff']) == cutoff, 'Unexpected round or cutoff')
            record = round_meta['banks'][bank]
            allowed = t0 & ~primary & ~(secondary & exclude_secondary)
            if i >= 4:
                allowed |= t1 & gen
            if i >= 5:
                seen = meta.index.isin(confirmed.index[confirmed.le(cutoff)])
                allowed |= t1 & ~gen & seen & ~(secondary & exclude_secondary & (bank in recipients))
            expected = meta.index[allowed & meta['timestamp'].le(cutoff)]
            ids = record['transaction_ids']
            require(expected.tolist() == ids and len(ids) == record['total_rows'],
                    f'Eligibility mismatch: {scenario}/{seed}/{bank}/{rid}')
            n = int(primary.loc[ids].sum())
            require(n == record['emerging_target_rows'] and (bank in sources or n == 0), 'Unexpected primary target count')
            summary[bank].append({'rows': len(ids), 'primary_target': n, 'secondary_target': int(secondary.loc[ids].sum())})
    return summary


def audit(bundle):
    report = {'integrity': verify_archive(bundle), 'populations': {}}
    reference = ROOT.parent / 'fraud-intel-framework/data/versions/dataset_v1'
    id_sets = {}
    features = read(ROOT / 'configs/model_contract_v1.json')['feature_columns']
    for seed, v1 in [(42, reference), *((p, paths(bundle, p) / 'v1') for p in POPULATIONS)]:
        accounts = pd.read_csv(v1 / 'accounts.csv', usecols=['account_id'])['account_id']
        meta = pd.read_csv(v1 / 'evaluation_metadata.csv')
        raw = pd.read_csv(v1 / 'transactions.csv', parse_dates=['timestamp'])
        require(accounts.is_unique and meta['transaction_id'].is_unique and raw['transaction_id'].is_unique
                and set(meta['transaction_id']) == set(raw['transaction_id']), 'Inconsistent raw identities')
        signature = raw.drop(columns='transaction_id').copy()
        for col in ('sender_account_id', 'receiver_account_id'):
            signature[col] = signature[col].str.replace(r'^DEV(?:101|102)[_:-]+', '', regex=True)
        id_sets[seed] = (set(accounts), set(meta['transaction_id']), set(meta['campaign_id'].dropna()),
                         set(pd.util.hash_pandas_object(signature, index=False)))
        if seed == 42:
            continue
        pop = paths(bundle, seed)
        gen = read(v1 / 'manifest.json')
        require(gen['seed'] == seed and gen['population_role'] == 'development', 'Unexpected generator provenance')
        raw = raw.loc[raw['timestamp'].lt(JUNE)].set_index('transaction_id', drop=False)
        by_id = meta.set_index('transaction_id')
        parts = {split: {} for split in ('train', 'val')}
        for bank in BANKS:
            source = raw.loc[raw['bank_id'].eq(bank)].reset_index(drop=True)
            rebuilt = engineer_features(source)
            rebuilt.index = source['transaction_id']
            prefix = source.loc[source['timestamp'].lt(MAY)].reset_index(drop=True)
            prefix_features = engineer_features(prefix)
            np.testing.assert_array_equal(prefix_features.to_numpy(), rebuilt.loc[prefix['transaction_id']].to_numpy())
            for split in parts:
                x, y, m = load_bank(pop, bank, split)
                require(list(x.columns) == features and len(x) == len(y) == len(m)
                        and np.array_equal(y['label'], m['label']) and m['transaction_id'].is_unique
                        and m['bank_id'].eq(bank).all(), 'Invalid aligned V2 data')
                require((m['timestamp'].lt(MAY) if split == 'train' else
                         m['timestamp'].ge(MAY) & m['timestamp'].lt(JUNE)).all(), 'Bad train/May chronology')
                for col in ('label', 'fraud_type', 'pattern_tags', 'campaign_id'):
                    require(np.array_equal(m[col].astype('string').fillna(''),
                                           by_id.loc[m['transaction_id'], col].astype('string').fillna('')),
                            f'V1/V2 metadata differs for {col}')
                np.testing.assert_allclose(x.to_numpy(dtype=np.float32),
                                           rebuilt.loc[m['transaction_id'], features].to_numpy(dtype=np.float32),
                                           atol=0, rtol=0, err_msg=f'{seed}/{bank}/{split} causal reconstruction')
                parts[split][bank] = m.set_index('transaction_id', drop=False)
        train, val = parts.values()
        campaigns = [{c for frame in part.values() for c in frame['campaign_id'].dropna()} for part in (train, val)]
        require(not campaigns[0] & campaigns[1], 'Campaign crosses train and May')
        report['populations'][seed] = {'accounts': len(accounts), 'transactions': len(meta), 'campaigns': len(id_sets[seed][2]),
                                       'generator_version': gen['generator_version'], 'rounds': {}}
        for scenario in SCENARIOS:
            report['populations'][seed]['rounds'][scenario] = {
                s: validate_membership(paths(bundle, seed, scenario), scenario, s, train) for s in SEEDS}
    report['overlap'] = {}
    for a, b in ((42, 101), (42, 102), (101, 102)):
        counts = [len(x & y) for x, y in zip(id_sets[a], id_sets[b], strict=True)]
        require(not any(counts[:3]), f'Identity overlap between {a} and {b}')
        report['overlap'][f'{a}/{b}'] = dict(zip(('accounts', 'transactions', 'campaigns', 'exact_transaction_signatures'), counts))
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('bundle', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    report = audit(args.bundle)
    with args.output.open('x', encoding='utf-8') as stream:
        json.dump(report, stream, indent=2)
