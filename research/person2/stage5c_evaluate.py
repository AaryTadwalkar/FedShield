"""Execute the committed, single-access Stage 5C protocol or stage the pinned development fit."""

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
import subprocess
from time import perf_counter

import numpy as np
import pandas as pd
import torch

import canonical_aggregation_v1 as canonical
import secure_bfv_v1 as secure
import stage2_flower as fl
from stage5a_evaluate import AXIS, MULTI, evaluate, write_new
from stage5a_handoff import BANKS, JUNE, MAY, ROOT, SCENARIOS, SEEDS, digest, load_bank, read, require, validate_membership, verify_archive
from stage5b_multisource import activation_schedule

ARMS = ('fedavg', 'boost', 'withheld')
PRESELECTED = {(AXIS, 42): {'fedavg', 'boost'}, (MULTI, 42): {'boost'}}
REL_SEAL = 'sealed_final_evaluation/eval_pop_seed_999_SEALED'
LOCK = 'sealed_evaluation_lock.json'
INDEX = 'SHA256_ARTIFACT_INDEX.json'
INIT = 'v1_verified_frozen/handoff_p2/initial_mlp_v1.pt'
SPEC = 'docs/person2_stage5c_final_evaluation_v1.md'
PINS = 'docs/person2_stage5c_pins_v1.json'


def git(*args):
    return subprocess.check_output(['git', *args], cwd=ROOT, text=True).strip()


def verify_freeze(bundle):
    head = git('rev-parse', 'HEAD')
    require(not git('status', '--porcelain') and head == git('log', '-1', '--format=%H', '--', SPEC),
            'Use the clean, committed Stage 5C pre-access checkpoint')
    pins = read(ROOT / PINS)
    for root, entries in ((ROOT, pins['checkout_files']), (bundle, pins['bundle_files']),
                          (ROOT, pins['development_evidence'])):
        for name, expected in entries.items():
            require(digest(root / name) == expected, f'Frozen bytes differ: {name}')
    require(str(torch.__version__) == pins['torch'] and str(secure.ts.__version__) == pins['tenseal'], 'Wrong pinned runtime')
    return head


def verify_seal(bundle):
    sealed = bundle / REL_SEAL
    lock = read(sealed / LOCK)
    index = read(bundle / INDEX)['artifacts']
    summary = lock['population_summary']
    require(lock['population_name'] == sealed.name and lock['population_role'] == 'untouched_final_evaluation'
            and summary['population_tag'] == 'EVAL999' and summary['seed'] == 999
            and lock['untouched_by_tuning'] is True
            and lock['model_evaluations_run'] == lock['threshold_calibrations_run'] == 0,
            'Sealed provenance mismatch')
    entries = lock['sha256_manifest']
    require(len(entries) == lock['n_sealed_files'] == 151, 'Sealed artifact count changed')
    actual = {p.relative_to(sealed).as_posix() for p in sealed.rglob('*') if p.is_file()}
    require(actual == set(entries) | {LOCK}, 'Unexpected sealed file inventory')
    for name, expected in sorted(entries.items()):
        candidate = sealed / name
        require(candidate.resolve().is_relative_to(sealed.resolve()), 'Sealed path escapes the original folder')
        reference = index[f'{REL_SEAL}/{name}']
        require(reference['sha256'] == expected and candidate.stat().st_size == reference['size_bytes']
                and digest(candidate) == expected, f'Sealed integrity failure: {name}')
    return sealed, dict(verified_opaque_files=len(entries), lock_sha256=digest(sealed / LOCK),
                        outer_index_sha256=digest(bundle / INDEX), identity='EVAL999', seed=999,
                        independently_authenticated=False, declared_prior_evaluations=0,
                        declared_prior_calibrations=0, declared_untouched_by_tuning=True)


def validate_input(sealed):
    the_v1, the_v2 = read(sealed / 'v1/manifest.json'), read(sealed / 'v2/manifest.json')
    require(the_v1['seed'] == 999 and the_v1['population_tag'] == 'EVAL999'
            and the_v2['feature_contract_version'] == '1.0.0' and the_v2['n_features'] == 33,
            'Development contract or population identity mismatch')
    feature_order = read(ROOT / 'configs/model_contract_v1.json')['feature_columns']
    train, rows = {}, {}
    campaigns = {'train': set(), 'early': set(), 'late': set()}
    scopes = {'train': set(), 'val': set()}
    for bank in BANKS:
        rows[bank] = {}
        for split in ('train', 'val'):
            features, labels, meta = load_bank(sealed, bank, split)
            require(list(features) == feature_order and np.isfinite(features.to_numpy()).all()
                    and len(features) == len(labels) == len(meta)
                    and np.array_equal(labels['label'].to_numpy(), meta['label'].to_numpy())
                    and meta['label'].isin((0, 1)).all() and meta['bank_id'].eq(bank).all()
                    and meta['transaction_id'].is_unique and not scopes[split].intersection(meta['transaction_id']),
                    f'Bank contract or row alignment failed: {bank}/{split}')
            scopes[split].update(meta['transaction_id'])
            if split == 'train':
                require(meta['timestamp'].lt(MAY).all() and meta['phase'].isin(('T0_JanFeb', 'T1_MarApr')).all(),
                        'Nontraining rows in train')
                train[bank] = meta.set_index('transaction_id', drop=False)
                campaigns['train'].update(meta['campaign_id'].dropna())
                rows[bank]['train'] = len(meta)
            else:
                require((meta['timestamp'].ge(MAY) & meta['timestamp'].lt(JUNE)).all(), 'Non-May validation rows')
                early = meta['timestamp'].lt(pd.Timestamp('2026-05-16'))
                require(early.any() and (~early).any(), 'Missing a May window')
                rows[bank].update(early=int(early.sum()), late=int((~early).sum()))
                campaigns['early'].update(meta.loc[early, 'campaign_id'].dropna())
                campaigns['late'].update(meta.loc[~early, 'campaign_id'].dropna())
    require(not scopes['train'] & scopes['val'] and not campaigns['train'] & (campaigns['early'] | campaigns['late']),
            'Training overlaps evaluation IDs or campaigns')
    for scenario in SCENARIOS:
        for seed in SEEDS:
            validate_membership(sealed / 'v2/scenarios' / scenario, scenario, seed, train)
    return dict(rows=rows, may_campaign_overlap=len(campaigns['early'] & campaigns['late']), bank_rounds_verified=360)


class Trace:
    def __init__(self, output, scenario, seed, contexts):
        self.output, self.scenario, self.seed = output, scenario, seed
        self.contexts = contexts
        self.trial = None
        self.scope = PRESELECTED.get((scenario, seed), set())
        self.schema = hashlib.sha256(json.dumps(read(ROOT / 'configs/model_contract_v1.json'),
                                                sort_keys=True, separators=(',', ':')).encode()).hexdigest()

    def log(self, event, **values):
        with (self.output / 'round_trace.jsonl').open('a', encoding='utf-8') as result:
            result.write(json.dumps(dict(event=event, scenario=self.scenario, seed=self.seed) | values, allow_nan=False) + '\n')

    def start(self, arm, settings, config, initial, schedule):
        self.log('arm_started', arm=arm, schedule=schedule)
        self.trial = None
        if arm in self.scope:
            started = perf_counter()
            participant = secure.provision(BANKS, f'stage5c:{self.scenario}:{arm}:{self.seed}', self.schema, schedule)
            context = participant[1].context_id
            require(context not in self.contexts, 'BFV context repeated')
            self.contexts.add(context)
            self.trial = participant, settings, config
            self.previous = initial.copy()
            self.log('bfv_started', arm=arm, context_id=context, seconds=perf_counter() - started,
                     context_broadcast_bytes=len(participant[1].public) * 7)

    def round(self, arm, index, weights, datasets, updates, vector, scores, predict, prep, stats):
        self.log('plaintext_round', arm=arm, round=index, result=stats)
        if self.trial is None:
            return
        started = perf_counter()
        (specs, custodian, coordinator, verifier, clients, recipient), settings, config = self.trial
        spec = specs[index-1]
        self.log('bfv_round_started', arm=arm, round=index, weights=weights)
        try:
            require(list(spec.roster) == list(zip(BANKS, weights, strict=True)), 'Authorized BFV weights differ')
            submissions = []
            for j, (bank, dataset, weight) in enumerate(zip(BANKS, datasets, weights, strict=True)):
                (local,), _, _ = fl.BankClient(config, dataset, settings).fit(
                    [self.previous], {'seed': self.seed * 1000 + index * 10 + j})
                submissions.append(clients[bank].seal(spec, local, weight)[0])
            packet, _ = coordinator.aggregate(spec, submissions)
            approval, _ = verifier.approve(spec, submissions, packet)
            authorization = recipient.request(approval)
            result = custodian.release(packet, approval, authorization)
            integer_rows = [canonical.weighted_contribution(update, weight)[0]
                            for update, weight in zip(updates, weights, strict=True)]
            expected = secure.numerator_digest([sum(col) for col in zip(*integer_rows, strict=True)], sum(weights))
            require(result.denominator == sum(weights) and result.numerator_hash == expected, 'BFV integer output differs')
            np.testing.assert_array_equal(vector.view(np.uint32), result.model.view(np.uint32))
            secure_scores = predict(result.model)
            for bank in BANKS:
                np.testing.assert_array_equal(scores[bank].view(np.uint64), secure_scores[bank].view(np.uint64))
                threshold = stats['banks'][bank]['calibration']['threshold']
                np.testing.assert_array_equal(scores[bank] >= threshold, secure_scores[bank] >= threshold)
            try:
                custodian.release(packet, approval, authorization)
            except ValueError as exc:
                require(str(exc) == 'Custodian rejected unauthorized or repeated round', 'Unexpected replay guard error')
            else:
                raise ValueError('BFV release was repeated')
        except Exception as exc:
            self.log('bfv_round_failed', arm=arm, round=index, error=str(exc))
            raise
        upload = sum(len(chunk) for submission in submissions for chunk in submission.chunks)
        aggregate = sum(map(len, packet))
        self.log('bfv_round_passed', arm=arm, round=index, denominator=result.denominator, bitwise_words=len(vector),
                 numerator_sha256=result.numerator_hash, exact_scores=True, decision_disagreements=0,
                 authorized=True, recipient_authenticated=True, replay_rejected=True, noise_bits=result.noise_bits,
                 upload_bytes=upload, aggregate_bytes=aggregate,
                 modeled_routing_bytes=2*(upload + aggregate) + len(vector)*4*5, seconds=perf_counter() - started)
        self.previous = result.model


def stage_deployment(bundle, output):
    require(verify_archive(bundle) == read(ROOT / 'data/versions/stage5a_handoff.json')['integrity'], 'Development inputs changed')
    previous = read(ROOT / 'data/versions/person2_stage5a' / f'101_{AXIS}_42.json')['arms']['boost']
    class SaveR8:
        def start(self, arm, settings, config, initial, schedule):
            self.model = fl.FedShieldMLP(**config)

        def round(self, arm, index, weights, datasets, updates, vector, scores, predict, prep, stats):
            reference = previous['rounds'][f'R{index}']
            require({k:v for k,v in stats.items() if k != 'seconds'} ==
                    {k:v for k,v in reference.items() if k != 'seconds'}, 'Development regeneration differs from Stage 5A')
            if index == 8:
                self.model.set_parameters_vector(vector)
                self.scaler = prep
                self.thresholds = {b: stats['banks'][b]['calibration']['threshold'] for b in BANKS}

    save = SaveR8()
    evaluate(bundle, 101, AXIS, 42, bundle / INIT, arm_names=('boost',), observer=save)
    output.mkdir(exist_ok=False)
    weights = output / 'model.pt'
    save.model.save_checkpoint(weights, extra_meta={'population': 'DEV101', 'seed': 42, 'round': 'R8', 'scenario': AXIS})
    reload = fl.FedShieldMLP.load_checkpoint(weights)
    np.testing.assert_array_equal(save.model.get_parameters_vector().view(np.uint32), reload.get_parameters_vector().view(np.uint32))
    write_new(output / 'preprocessor.json', save.scaler.to_dict())
    write_new(output / 'bank_thresholds.json', save.thresholds)
    write_new(output / 'release_sha256.json', {
        'development_only': True, 'person2_code': git('rev-parse', 'HEAD'), 'protocol': canonical.VERSION,
        'files': {name: digest(output / name) for name in ('model.pt','preprocessor.json','bank_thresholds.json')},
        'frozen_contracts': {name: digest(ROOT / 'configs' / name) for name in ('feature_contract_v1.json','model_contract_v1.json')},
    })


def campaign(bundle, output, head):
    output.mkdir(exist_ok=False)
    phase = 'opaque_integrity'
    try:
        sealed, integrity = verify_seal(bundle)
        write_new(output / 'access_opened.json', dict(pre_access_commit=head, verified=integrity,
                    authorization='Owner Stage 5C, Tasks 1–3 committed; one final synthetic learning-procedure campaign',
                    utc=datetime.now(timezone.utc).isoformat(), interpreting_payload_from_this_point=True))
        phase = 'structured_input_audit'
        write_new(output / 'input_audit.json', validate_input(sealed))
        contexts = set()
        phase = 'evaluation'
        for scenario in SCENARIOS:
            for seed in SEEDS:
                print(f'EVAL999 {scenario} seed {seed}', flush=True)
                result = evaluate(bundle, 999, scenario, seed, bundle / INIT, population_root=sealed,
                                  multi_policy=activation_schedule if scenario == MULTI else None,
                                  arm_names=ARMS, observer=Trace(output, scenario, seed, contexts))
                write_new(output / f'{scenario}_{seed}.json', result)
        require(len(contexts) == 3, 'Wrong final BFV trial count')
        write_new(output / 'campaign_complete.json', {'plaintext_runs':27, 'bfv_trials':3, 'bfv_rounds':24})
    except Exception as exc:
        write_new(output / 'campaign_stopped.json', {'phase':phase, 'error':str(exc)})
        raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('bundle', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--development-release-only', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    checkpoint = verify_freeze(args.bundle)
    if args.development_release_only:
        stage_deployment(args.bundle, args.output)
    else:
        campaign(args.bundle, args.output, checkpoint)
