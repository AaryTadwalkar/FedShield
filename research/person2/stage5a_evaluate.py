"""Run the precommitted Stage 5A plaintext matrix and one pilot BFV check."""

import argparse
import hashlib
import json
from pathlib import Path
from statistics import mean
from time import perf_counter

import numpy as np
import pandas as pd
import torch

import canonical_aggregation_v1 as canonical
import stage2_flower as fl
from src.fraud_ml.data.preprocessing import CausalPreprocessor
from src.fraud_ml.data.torch_loaders import BankTransactionDataset
from src.fraud_ml.evaluation.emerging_metrics import evaluate_scope_with_patterns
from src.fraud_ml.evaluation.metrics import select_threshold_for_max_fpr
from stage5a_handoff import (BANKS, MAY, POPULATIONS, ROOT, SCENARIOS, SEEDS,
                             load_bank, paths, read, require, verify_archive)

AXIS, MULTI, RAPID = SCENARIOS
PILOT = (101, AXIS, 42)
MID_MAY = pd.Timestamp('2026-05-16')


def write_new(path, value):
    with path.open('x', encoding='utf-8') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)


def secondary_target(meta, target):
    return (~meta['fraud_type'].eq(target)
            & meta['pattern_tags'].fillna('').str.split('|', regex=False).map(lambda tags: target in tags))


def summarize(results, recipients):
    banks = [results[bank] for bank in recipients]
    positives = [b['emerging'] for b in banks if b['emerging']['count']]
    counts = [b['overall'] for b in banks]
    detect = sum(b['detected'] for b in positives)
    n_target = sum(b['count'] for b in positives)
    fp = sum(b['fp'] for b in counts)
    n_gen = sum(b['fp'] + b['tn'] for b in counts)
    return dict(macro_emerging=mean(b['recall_at_op'] for b in positives) if positives else None,
                pooled_emerging=detect / n_target if n_target else None,
                worst_emerging=min((b['recall_at_op'] for b in positives), default=None),
                recipient_ap=mean(b['average_precision'] for b in counts),
                known_recall=mean(b['known']['known_macro_recall'] for b in banks),
                macro_fpr=mean(b['fpr'] for b in counts), pooled_fpr=fp / n_gen if n_gen else None,
                fp=fp, genuine=n_gen, emerging_tp=detect, emerging_n=n_target,
                tp=sum(b['tp'] for b in counts), positive=sum(b['n_positives'] for b in counts))


def campaign_intervals(scores, recipients, left, right):
    # scores groups each recipient's target rows by campaign, preserving cross-bank groups.
    campaigns = sorted(set.union(*(set(scores[left][b].index) for b in recipients)))
    by_bank = [len(scores[left][bank]) for bank in recipients]
    if len(campaigns) < 10 or min(by_bank) < 2:
        return {'campaigns': len(campaigns), 'per_bank': dict(zip(recipients, by_bank, strict=True)), 'intervals': None}
    delta = np.column_stack([
        (scores[left][b]['tp'] - scores[right][b]['tp']).reindex(campaigns, fill_value=0) for b in recipients])
    denominator = np.column_stack([scores[left][b]['n'].reindex(campaigns, fill_value=0) for b in recipients])
    rng = np.random.default_rng(5101)
    draws = rng.multinomial(len(campaigns), np.full(len(campaigns), 1 / len(campaigns)), size=1000)
    sampled_delta, sampled_n = draws @ delta, draws @ denominator
    valid = np.all(sampled_n > 0, axis=1)
    macro = (sampled_delta[valid] / sampled_n[valid]).mean(axis=1)
    pooled = sampled_delta.sum(axis=1) / sampled_n.sum(axis=1)
    return {'campaigns': len(campaigns), 'per_bank': dict(zip(recipients, by_bank, strict=True)),
            'macro_valid_draws': int(valid.sum()), 'pooled_draws': 1000,
            'macro_ci95': np.quantile(macro, [.025, .975]).tolist() if len(macro) else None,
            'pooled_ci95': np.quantile(pooled, [.025, .975]).tolist()}


def secure_check(vectors, weights, expected, predict, schema):
    import secure_bfv_v1 as secure

    started = perf_counter()
    specs, custodian, coordinator, verifier, clients, recipient = secure.provision(BANKS, 'stage5a_pilot_r8', schema, [weights])
    spec, = specs
    submissions = [clients[b].seal(spec, v, w)[0] for b, v, w in zip(BANKS, vectors, weights, strict=True)]
    aggregate, _ = coordinator.aggregate(spec, submissions)
    approval, _ = verifier.approve(spec, submissions, aggregate)
    delivery = recipient.request(approval)
    release = custodian.release(aggregate, approval, delivery)
    integer_vectors = [canonical.weighted_contribution(v, w)[0] for v, w in zip(vectors, weights, strict=True)]
    numerators = [sum(values) for values in zip(*integer_vectors, strict=True)]
    require(release.denominator == sum(weights) and release.numerator_hash == secure.numerator_digest(numerators, sum(weights)),
            'BFV integer recovery mismatch')
    np.testing.assert_array_equal(release.model.view(np.uint32), expected.view(np.uint32))
    expected_scores, actual_scores = predict(expected), predict(release.model)
    for bank in BANKS:
        np.testing.assert_array_equal(expected_scores[bank].view(np.uint32), actual_scores[bank].view(np.uint32))
    try:
        custodian.release(aggregate, approval, delivery)
    except ValueError as exc:
        require(str(exc) == 'Custodian rejected unauthorized or repeated round', 'Unexpected replay rejection')
    else:
        raise ValueError('Custodian allowed a replay')
    return dict(passed=True, local_schedule_slot=1, represented_round='R8', weights=dict(zip(BANKS, weights, strict=True)),
                denominator=sum(weights), bitwise_words=len(expected), exact_may_scores=True,
                authorized_release=True, replay_rejected=True, remaining_noise_bits=release.noise_bits,
                upload_bytes=sum(len(chunk) for item in submissions for chunk in item.chunks),
                seconds=perf_counter() - started)


def evaluate(bundle, population, scenario, seed, checkpoint, secure_output=None, *, multi_policy=None,
             population_root=None, arm_names=None, observer=None):
    started = perf_counter()
    target, sources = SCENARIOS[scenario]
    recipients = tuple(b for b in BANKS if b not in sources)
    pop = paths(bundle, population) if population_root is None else population_root
    scenario_dir = pop / 'v2/scenarios' / scenario
    manifest = read(scenario_dir / f'round_manifests_seed_{seed}.json')
    definitions = read(scenario_dir / 'scenario_config.json')
    settings = read(ROOT / 'configs/stage5_final_config.json')
    model = fl.FedShieldMLP.load_checkpoint(checkpoint)
    config = {k: model.get_config()[k] for k in ('input_dim', 'hidden_dims', 'dropout')}
    contract = read(ROOT / 'configs/model_contract_v1.json')
    require(model.count_parameters() == 4289 and config['input_dim'] == 33, 'Unexpected model architecture')
    initial = model.get_parameters_vector()
    train = {}
    validation = {bank: load_bank(pop, bank, 'val') for bank in BANKS}
    for bank in BANKS:
        x, y, meta = load_bank(pop, bank, 'train')
        ids = meta['transaction_id']
        train[bank] = (x.set_axis(ids), y.set_axis(ids), meta.set_axis(ids))
    rounds = manifest['rounds']
    prep = CausalPreprocessor.from_federated_stats([
        CausalPreprocessor.compute_local_stats(train[b][0].loc[rounds['R1']['banks'][b]['transaction_ids']]) for b in BANKS])
    scopes = fl.ref.prepare_scaled_scopes(prep, validation)
    def predict(vector):
        model.set_parameters_vector(vector)
        return fl.scores(model, scopes)

    methods = {'fedavg': settings['fedavg_baseline']}
    if multi_policy is not None:
        require(len(sources) == 2, 'The extension requires exactly two sources')
        methods = {}
    if len(sources) == 1 or multi_policy is not None:
        methods.update(boost=settings['fedavg_tuned'], withheld=settings['fedavg_tuned'])
    if arm_names is not None:
        methods = {arm: settings['fedavg_baseline'] if arm == 'fedavg' else methods[arm] for arm in arm_names}
    multi_schedule = multi_policy(rounds, sources) if multi_policy is not None else None
    def round_weights(arm, rid, detail, counts):
        if arm == 'fedavg':
            return canonical.raw_policy('sample', detail, counts, BANKS, sources[0])
        if multi_schedule is not None:
            return multi_schedule[rid]
        trigger = {'banks': {b: {'emerging_ato_rows': detail['banks'][b]['emerging_target_rows']} for b in BANKS}}
        return canonical.raw_policy('source_boost', trigger, counts, BANKS, sources[0])

    outcomes, campaign_scores = {}, {}
    for arm, cfg in methods.items():
        arm_started = perf_counter()
        vector = initial.copy()
        outcomes[arm], campaign_scores[arm] = {}, {}
        if observer:
            schedule = [round_weights(arm, rid, detail, [detail['banks'][b]['total_rows'] for b in BANKS])
                        for rid, detail in rounds.items()]
            observer.start(arm, cfg, config, initial, schedule)
        for i, (rid, detail) in enumerate(rounds.items(), 1):
            local_round_started = perf_counter()
            updates, counts, fit = [], [], {}
            datasets = []
            for j, bank in enumerate(BANKS):
                x, y, meta = train[bank]
                ids = detail['banks'][bank]['transaction_ids']
                membership = meta.loc[ids]
                if arm == 'withheld' and bank in sources:
                    retained = ~(membership['fraud_type'].eq(target) | secondary_target(membership, target))
                    membership = membership.loc[retained]
                ids = membership.index
                require(len(ids) and membership['timestamp'].lt(MAY).all(), 'Invalid training membership')
                ds = BankTransactionDataset(prep.transform(x.loc[ids]), y.loc[ids, 'label'].to_numpy(dtype=np.float32))
                datasets.append(ds)
                (update,), count, stats = fl.BankClient(config, ds, cfg).fit([vector], {'seed': seed * 1000 + 10 * i + j})
                updates.append(update)
                counts.append(count)
                fit[bank] = stats | {'rows': count, 'target_labels': int(membership['fraud_type'].eq(target).sum())}
            weights = round_weights(arm, rid, detail, counts)
            vector = canonical.aggregate(updates, weights)
            if arm == 'withheld':
                require(weights == outcomes['boost']['rounds'][rid]['weights'], 'Withheld schedule changed')
            scores = predict(vector)
            bank_stats = {}
            for bank in BANKS:
                _, labels, meta = validation[bank]
                early = meta['timestamp'].lt(MID_MAY).to_numpy()
                y = labels['label'].to_numpy()
                threshold = select_threshold_for_max_fpr(y[early], scores[bank][early], max_fpr=settings['max_fpr'])
                require(threshold['val_fpr'] <= settings['max_fpr'] + 1e-12, 'Calibration exceeded FPR cap')
                late_meta = meta.loc[~early].copy()
                secondary = secondary_target(late_meta, target)
                late_y, late_score = y[~early], scores[bank][~early]
                target_rows = late_meta['fraud_type'].eq(target) & late_meta['label'].eq(1)
                decisions = late_score >= threshold['threshold']
                fraud_campaigns = late_meta.loc[late_meta['label'].eq(1) & late_meta['campaign_id'].notna()]
                if definitions['exclude_co_tagged_target_from_known']:
                    late_meta.loc[secondary, 'fraud_type'] = ''
                bank_stats[bank] = evaluate_scope_with_patterns(
                    late_y, late_score, late_meta, threshold['threshold'], target, definitions['known_patterns'])
                bank_stats[bank].update(calibration=threshold, target_campaigns=int(late_meta.loc[target_rows, 'campaign_id'].nunique()),
                                        secondary_target_rows=int(secondary.sum()),
                                        fraud_campaigns=int(fraud_campaigns['campaign_id'].nunique()),
                                        pattern_campaigns=fraud_campaigns.groupby('fraud_type')['campaign_id'].nunique().to_dict())
                if rid == 'R8':
                    require(late_meta.loc[target_rows, 'campaign_id'].notna().all(), 'Missing target campaign ID')
                    frame = pd.DataFrame({'campaign': late_meta['campaign_id'], 'tp': decisions.astype(int)})
                    campaign_scores[arm][bank] = frame.loc[target_rows].groupby('campaign').agg(tp=('tp', 'sum'), n=('tp', 'size'))
            outcomes[arm].setdefault('rounds', {})[rid] = dict(weights=weights, fit=fit, banks=bank_stats,
                                                             seconds=perf_counter() - local_round_started,
                                                             recipient=summarize(bank_stats, recipients))
            if observer:
                observer.round(arm, i, weights, datasets, updates, vector, scores, predict, prep,
                               outcomes[arm]['rounds'][rid])
            if secure_output is not None and arm == 'boost' and rid == 'R8':
                if multi_policy is not None:
                    require(sum(weights) == 19, 'The two-source probe requires both sources to be active')
                schema = hashlib.sha256(json.dumps(contract, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
                try:
                    secured = secure_check(updates, weights, vector, predict, schema)
                except Exception as exc:
                    write_new(secure_output, {'passed': False, 'error': str(exc)})
                    raise
                write_new(secure_output, secured)
        outcomes[arm]['seconds'] = perf_counter() - arm_started
    contrasts = {}
    if 'boost' in outcomes:
        for reference in (name for name in outcomes if name != 'boost'):
            lhs = outcomes['boost']['rounds']['R8']['recipient']
            rhs = outcomes[reference]['rounds']['R8']['recipient']
            contrasts[reference] = {'deltas': {k: lhs[k] - rhs[k] for k in lhs if lhs[k] is not None and rhs[k] is not None},
                                    'campaign_bootstrap': campaign_intervals(campaign_scores, recipients, 'boost', reference)}
    return dict(population=population, scenario=scenario, seed=seed, sources=sources, recipients=recipients,
                canonical=canonical.VERSION, seconds=perf_counter() - started, arms=outcomes, contrasts=contrasts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('bundle', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--pilot', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    require(verify_archive(args.bundle) == read(args.output.parent / 'stage5a_handoff.json')['integrity'], 'Handoff changed since the audit')
    checkpoint = args.bundle / 'v1_verified_frozen/handoff_p2/initial_mlp_v1.pt'
    args.output.mkdir(exist_ok=True)
    groups = [PILOT] if args.pilot else [(p, s, t) for p in POPULATIONS for s in SCENARIOS for t in SEEDS]
    pilot_summary = args.output / f'{PILOT[0]}_{PILOT[1]}_{PILOT[2]}.json'
    if not args.pilot:
        require(read(pilot_summary)['seconds'] <= 90 and read(args.output / 'secure_pilot.json')['passed'], 'Pilot gate is incomplete')
    for group in groups:
        population, scenario, seed = group
        path = args.output / f'{population}_{scenario}_{seed}.json'
        if not args.pilot and path.exists():
            continue
        require(not path.exists(), 'Evaluation already exists')
        print('Starting', *group, flush=True)
        result = evaluate(args.bundle, *group, checkpoint, args.output / 'secure_pilot.json' if args.pilot else None)
        write_new(path, result)
        print('Completed', *group, 'seconds:', round(result['seconds'], 2), flush=True)


if __name__ == '__main__':
    main()
