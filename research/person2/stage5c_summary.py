"""Summarize the completed campaign from immutable output traces, with no data access."""

import argparse
from collections import Counter
import json
from pathlib import Path
from statistics import mean, stdev

from stage5a_evaluate import write_new
from stage5a_handoff import ROOT, SCENARIOS, SEEDS, read, require
from stage5c_evaluate import ARMS, PRESELECTED

METRICS = ('macro_emerging', 'pooled_emerging', 'worst_emerging', 'recipient_ap',
           'known_recall', 'macro_fpr', 'pooled_fpr')


def release_checks(result):
    outcomes = {}
    for bank in result['recipients']:
        boosted = result['arms']['boost']['rounds']
        end = boosted['R8']['banks'][bank]
        earlier = boosted['R4']['banks'][bank]
        delta = end['known']['known_macro_recall'] - earlier['known']['known_macro_recall']
        outcomes[bank] = dict(known_r8_minus_own_r4=delta, passed=delta >= -.05,
                              legacy_rounded_passed=round(delta,12) >= -.05)
    end = result['arms']['boost']['rounds']['R8']['recipient']
    fpr = end['macro_fpr']
    gain = result['contrasts']['fedavg']['deltas'].get('macro_emerging')
    return dict(fpr=dict(value=fpr, passed=fpr <= .02, legacy_rounded_passed=round(fpr,12) <= .02),
                known=outcomes, directional=dict(gain=gain, passed=None if gain is None else gain > 0))


def metrics(r):
    return r['rounds']['R8']['recipient']


def summarize(root, development):
    complete = read(root / 'campaign_complete.json')
    require(complete == {'plaintext_runs':27, 'bfv_trials':3, 'bfv_rounds':24}, 'Wrong completion marker')
    reference = read(development)['groups']
    dim = {}
    for scenario in SCENARIOS:
        by_seed = {}
        results = [read(root / f'{scenario}_{seed}.json') for seed in SEEDS]
        for seed, result in zip(SEEDS, results, strict=True):
            require(result['population'] == 999 and result['scenario'] == scenario and result['seed'] == seed
                    and set(result['arms']) == set(ARMS) and all(len(r['rounds']) == 8 for r in result['arms'].values()),
                    'Wrong scenario, seed, or arm cardinality')
            end = {arm: trace['rounds']['R8'] for arm, trace in result['arms'].items()}
            bank_delta = {}
            for bank in result['recipients']:
                refs = {arm: end[arm]['banks'][bank] for arm in ARMS}
                bank_delta[bank] = {ref: {
                    'emerging': refs['boost']['emerging']['recall_at_op'] - refs[ref]['emerging']['recall_at_op']
                        if refs['boost']['emerging']['count'] else None,
                    'known': refs['boost']['known']['known_macro_recall'] - refs[ref]['known']['known_macro_recall'],
                    'ap': refs['boost']['overall']['average_precision'] - refs[ref]['overall']['average_precision'],
                    'fp': refs['boost']['overall']['fp'] - refs[ref]['overall']['fp'],
                } for ref in ('fedavg','withheld')}
            by_seed[str(seed)] = dict(arms={arm: val['recipient'] for arm, val in end.items()},
                                     contrasts=result['contrasts'], guards=release_checks(result), bank_delta=bank_delta,
                                     source_recalls={arm: {bank: val['banks'][bank]['emerging'] for bank in result['sources']}
                                                     for arm, val in end.items()},
                                     mule_network={arm: {bank: val['banks'][bank]['per_pattern'].get('possible_mule_network')
                                                         for bank in result['recipients']} for arm,val in end.items()},
                                     seconds=result['seconds'])
        aggregates = {arm: {key: dict(mean=mean(vals), sample_sd=stdev(vals)) for key in METRICS
                            if (vals := [metrics(r['arms'][arm])[key] for r in results]) and all(v is not None for v in vals)}
                      for arm in ARMS}
        diffs = {str(pop): {arm: {k:v['mean'] - reference[f'{pop}/{scenario}']['seed_means'][arm][k]
                                 for k,v in aggregates[arm].items() if k in reference[f'{pop}/{scenario}']['seed_means'][arm]}
                            for arm in ARMS} for pop in (101,102)}
        dim[scenario] = dict(seeds=by_seed, final_seed_variation=aggregates, final_minus_development=diffs)
    with (root / 'round_trace.jsonl').open(encoding='utf-8') as stream:
        events = [json.loads(line) for line in stream]
    starts = [e for e in events if e['event'] == 'bfv_started']
    rounds = [e for e in events if e['event'] == 'bfv_round_passed']
    expected_trials = {(s,t,a) for (s,t), arms in PRESELECTED.items() for a in arms}
    require(Counter((e['scenario'],e['seed'],e['arm']) for e in rounds) == Counter({k:8 for k in expected_trials})
            and len(starts) == len({s['context_id'] for s in starts}) == 3
            and sum(e['event']=='plaintext_round' for e in events) == 216
            and not any(e['event']=='bfv_round_failed' for e in events), 'Trace cardinality or uniqueness failed')
    require(all(e['authorized'] and e['recipient_authenticated'] and e['replay_rejected'] and e['exact_scores']
                and e['bitwise_words']==4289 and e['decision_disagreements']==0 for e in rounds), 'Round gates failed')
    secure_summary = dict(trials=starts, rounds=rounds, words=sum(e['bitwise_words'] for e in rounds),
                          min_noise_bits=min(e['noise_bits'] for e in rounds),
                          mean_upload_bytes=mean(e['upload_bytes'] for e in rounds),
                          mean_modeled_routing_bytes=mean(e['modeled_routing_bytes'] for e in rounds),
                          mean_round_seconds=mean(e['seconds'] for e in rounds))
    return dict(scenarios=dim, secure=secure_summary, total_group_seconds=sum(
        x['seconds'] for s in dim.values() for x in s['seeds'].values()))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('results', type=Path)
    args = parser.parse_args()
    report = summarize(args.results, ROOT / 'data/versions/stage5b_v1_consolidated.json')
    write_new(args.results / 'consolidated_summary.json', report)
