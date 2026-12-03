"""Build or verify the compact research archive using only existing reports and metrics."""

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import io
import json
import math
from pathlib import Path, PurePosixPath
from statistics import mean, stdev
import subprocess
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

ROOT = Path(__file__).resolve().parent
BASE = 'f6ecb72'
DATA = 'data/versions/'
GUIDES = ROOT / 'docs/research_archive'
ARMS = ('fedavg', 'boost', 'withheld')
RATES = ('macro_emerging', 'pooled_emerging', 'worst_emerging', 'recipient_ap',
         'known_recall', 'macro_fpr', 'pooled_fpr')
NAMES = ('emerging_ato_axis_allbanks_v2', 'emerging_ato_sbi_hdfc_allbanks_v2', 'emerging_rapid_burst_hdfc_allbanks_v2')
SOURCES_5C = 'person2_stage5c/consolidated_summary.json'


def require(condition, message):
    if not condition:
        raise ValueError(message)


def exact(a, b):
    return a is b if a is None or b is None else math.isclose(a, b, rel_tol=1e-12, abs_tol=1e-12)


def sha(blob):
    return hashlib.sha256(blob).hexdigest()


class Evidence:
    def __init__(self):
        self.files = {}
        self.sources = {}

    def save(self, name, blob):
        require(name not in self.files, f'Duplicate archive member {name}')
        self.files[name] = blob

    def text(self, name, text):
        self.save(name, text.encode('utf-8'))

    def source(self, name, member='', *, git=False):
        if git:
            raw = subprocess.check_output(['git', 'show', f'{BASE}:{name}'], cwd=ROOT)
        else:
            raw = (ROOT / name).read_bytes()
        current = self.sources.get(name)
        if current:
            require(current['sha256'] == sha(raw), f'Source changed during assembly: {name}')
        self.sources[name] = dict(source_path=name, sha256=sha(raw), bytes=len(raw),
                                  archive_member=member or (current['archive_member'] if current else ''),
                                  source_checkpoint=BASE if git else '')
        if member:
            self.save(member, raw)
        return raw

    def json(self, name, member=''):
        return json.loads(self.source(DATA + name, member))

    def csv(self, name, rows):
        require(bool(rows), f'No records for {name}')
        fields = list(dict.fromkeys(k for row in rows for k in row))
        output = io.StringIO(newline='')
        writer = csv.DictWriter(output, fieldnames=fields, lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
        self.text(name, output.getvalue())


def bank_fields(r):
    d, o = r['emerging'], r['overall']
    genuine = o['fp'] + o['tn']
    require(o['n_positives'] == o['tp'] + o['fn'] and o['n_samples'] == o['n_positives'] + genuine
            and 0 <= d['detected'] <= d['count'] and (not genuine or exact(o['fpr'], o['fp']/genuine)),
            'Inconsistent bank counts')
    return dict(target=r['target_pattern'], emerging_tp=d['detected'], emerging_n=d['count'],
                emerging_recall=d['detected']/d['count'] if d['count'] else None,
                ap=o['average_precision'], known_macro=r['known']['known_macro_recall'],
                fp=o['fp'], tn=o['tn'], tp=o['tp'], fn=o['fn'], genuine=genuine, positive=o['n_positives'],
                fpr=o['fpr'], threshold=o['threshold'], target_campaigns=r.get('target_campaigns'),
                fraud_campaigns=r.get('fraud_campaigns'))


def aggregate(banks):
    counts = {m: sum(b[m] for b in banks) for m in ('fp', 'tp', 'genuine', 'positive', 'emerging_tp', 'emerging_n')}
    recalls = [b['emerging_recall'] for b in banks if b['emerging_recall'] is not None]
    return counts | dict(macro_emerging=mean(recalls) if recalls else None,
                         pooled_emerging=counts['emerging_tp']/counts['emerging_n'] if recalls else None,
                         worst_emerging=min(recalls, default=None), recipient_ap=mean(b['ap'] for b in banks),
                         known_recall=mean(b['known_macro'] for b in banks), macro_fpr=mean(b['fpr'] for b in banks),
                         pooled_fpr=counts['fp']/counts['genuine'] if counts['genuine'] else None)


def build_predictive(e):
    dev = e.json('stage5b_v1_consolidated.json', 'source/summaries/stage5b_v1_consolidated.json')['groups']
    final = e.json(SOURCES_5C, 'source/summaries/stage5c_consolidated_summary.json')['scenarios']
    runs, banks, patterns, pairs, intervals, differences, budgets, stats = ([] for _ in range(8))
    for pop in (101, 102, 999):
        for scenario in NAMES:
            group_runs = defaultdict(list)
            for seed in (42, 43, 44):
                ident = dict(population=pop, scenario=scenario, seed=seed)
                filename = f'{scenario}_{seed}.json'
                if pop == 999:
                    primary = f'person2_stage5c/{filename}'
                    summary = final[scenario]['seeds'][str(seed)]
                else:
                    primary = f'person2_stage5a/{pop}_{filename}'
                    summary = dev[f'{pop}/{scenario}']['seed_results'][seed-42]
                group = e.json(primary)
                arms = {a:(value, primary) for a,value in group['arms'].items()}
                if pop != 999 and scenario == NAMES[1]:
                    extension = f'person2_stage5b_v1/{pop}_{filename}'
                    arms.update({a:(v, extension) for a,v in e.json(extension)['arms'].items()})
                require((group['population'], group['scenario'], group['seed']) == (pop, scenario, seed)
                        and set(arms) == set(ARMS), 'Unexpected run identity/cardinality')
                values, by_bank = {}, {}
                b_rounds, w_rounds = (arms[a][0]['rounds'] for a in ('boost','withheld'))
                require(all(b_rounds[r]['weights'] == w_rounds[r]['weights'] for r in b_rounds), 'Withheld weights differ')
                for bank in group['sources']:
                    local = [(r['fit'][bank], w_rounds[k]['fit'][bank]) for k,r in b_rounds.items()]
                    budgets.append(ident | dict(bank=bank, same_weights=True,
                        boost_optimizer_steps=sum(a['steps'] for a,b in local), withheld_optimizer_steps=sum(b['steps'] for a,b in local),
                        boost_presentations=sum(a['examples_processed'] for a,b in local), withheld_presentations=sum(b['examples_processed'] for a,b in local),
                        rounds_with_class_weight_difference=sum(a['pos_weight'] != b['pos_weight'] for a,b in local)))
                for arm in ARMS:
                    record, path = arms[arm]
                    require(set(record['rounds']) == {f'R{i}' for i in range(1,9)}, 'Incomplete run')
                    r8 = record['rounds']['R8']
                    by_bank[arm] = {bank: bank_fields(r) for bank,r in r8['banks'].items()}
                    values[arm] = aggregate([by_bank[arm][bank] for bank in group['recipients']])
                    for key, value in values[arm].items():
                        require(exact(r8['recipient'][key], value) and exact(summary['arms'][arm][key], value),
                                f'Run summary disagrees: {ident}/{arm}/{key}')
                    group_runs[arm].append(values[arm])
                    row_id = ident | dict(arm=arm, round=8, source_record=DATA+path)
                    runs.append(row_id | values[arm])
                    for bank, fields in by_bank[arm].items():
                        obs = row_id | dict(bank=bank, role='source' if bank in group['sources'] else 'recipient')
                        banks.append(obs | fields)
                        for pattern, outcome in sorted(r8['banks'][bank]['per_pattern'].items()):
                            require(0 <= outcome['detected'] <= outcome['count'], 'Pattern counts are inconsistent')
                            patterns.append(obs | dict(pattern=pattern, event_n=outcome['count'], detected=outcome['detected'],
                                recall=outcome['detected']/outcome['count'] if outcome['count'] else None))
                for comparator in ('fedavg','withheld'):
                    record = summary['contrasts'][comparator]
                    keys = tuple(k for k in RATES if values['boost'][k] is not None and values[comparator][k] is not None)
                    deltas = {k:values['boost'][k]-values[comparator][k] for k in keys}
                    require(all(exact(v,record['deltas'][k]) for k,v in deltas.items()), 'Paired result differs from reference')
                    labelled = ident | dict(comparator=comparator)
                    pairs.append(labelled | {k+'_delta':v for k,v in deltas.items()})
                    for bank in group['recipients']:
                        boosted, control = by_bank['boost'][bank], by_bank[comparator][bank]
                        delta = {k+'_delta':boosted[k]-control[k] if boosted[k] is not None and control[k] is not None else None
                                 for k in ('emerging_recall','known_macro','ap','fp','fpr')}
                        differences.append(labelled | dict(bank=bank, boosted_fpr=boosted['fpr'],
                            boosted_fpr_gt_2pct=boosted['fpr'] > .02) | delta)
                    ci = record['campaign_bootstrap']
                    for metric in ('macro','pooled'):
                        limits = ci.get(f'{metric}_ci95')
                        support = ci.get('reason') or ('insufficient campaign support' if limits is None else 'reported')
                        if limits is not None:
                            require(limits[0] <= limits[1] and all(abs(v) <= 1 for v in limits), 'Invalid interval')
                        intervals.append(labelled | dict(metric=metric, recipient_campaigns=ci.get('campaigns'),
                            per_bank_campaigns=json.dumps(ci['per_bank'], sort_keys=True) if 'per_bank' in ci else None,
                            valid_draws=ci.get('macro_valid_draws' if metric=='macro' else 'pooled_draws'),
                            ci95_low=limits[0] if limits is not None else None, ci95_high=limits[1] if limits is not None else None,
                            availability=support))
            for arm, sample in group_runs.items():
                agg = dict(population=pop, scenario=scenario, arm=arm, training_seeds=len(sample))
                for key in RATES:
                    valid = [x[key] for x in sample if x[key] is not None]
                    if len(valid) == len(sample):
                        center, spread = mean(valid), stdev(valid)
                        if pop == 999:
                            reference = final[scenario]['final_seed_variation'][arm][key]
                            require(exact(center,reference['mean']) and exact(spread,reference['sample_sd']), 'Final aggregate differs')
                        else:
                            require(exact(center,dev[f'{pop}/{scenario}']['seed_means'][arm][key]), 'Development aggregate differs')
                        agg.update({key+'_mean':center, key+'_sample_sd':spread})
                stats.append(agg)
    require(Counter(r['population'] for r in runs) == {101:27,102:27,999:27}, 'Wrong 54+27 matrix size')
    for name, records in (('matrix_runs',runs), ('cohort_summary',stats), ('bank_r8',banks), ('pattern_r8',patterns),
                          ('paired_contrasts',pairs), ('campaign_intervals',intervals),('bank_contrasts',differences),
                          ('matched_source_budgets',budgets)):
        e.csv(f'tables/{name}.csv', records)
    return runs, stats, patterns


def build_history(e):
    verification = e.json('person2_stage4d/verification_summary.json', 'source/summaries/stage4d_verification_summary.json')
    historical = [{ 'seed':int(seed), 'arm':arm, **metrics} for seed,entries in verification['canonical_by_seed'].items()
                  for arm,metrics in entries.items()]
    for arm, metrics in verification['descriptive'].items():
        for metric,r in metrics.items():
            values=[row[metric] for row in historical if row['arm']==arm]
            require(all(exact(r[k], v) for k,v in dict(mean=mean(values), sample_sd=stdev(values),
                                                        minimum=min(values), maximum=max(values)).items()), 'Historical aggregate differs')
    e.csv('tables/historical_canonical_three_seed.csv', historical)
    controls = []
    for stage, seed, scope in [('stage2',s,'frozen') for s in (42,43,44)] + [
        ('stage3',42,'metrics'),('stage3_phase2',42,'calibrated'),('stage3_phase2',42,'common')]:
        path = f'person2_{stage}/seed{seed}.json'
        for arm, rounds in e.json(path)['arms'].items():
            r8 = rounds['R8']
            values = aggregate([bank_fields(v) for b,v in r8[scope].items() if b!='Axis'])
            info = r8['clients']['Axis']
            controls.append(dict(stage=stage, seed=seed, arm=arm, threshold_scope=scope, source_record=DATA+path) | values
                            | {f'axis_{k}':info[k] for k in ('pos_weight','steps','examples_processed') if k in info})
    e.csv('tables/historical_controls.csv', controls)
    return verification, historical


def build_bfv(e, verification):
    rows, trials, ids = [], [], set()
    for campaign, seed, path in (('4C',42,'person2_stage4c/verification_recipient_v1'),
                                 ('4D',43,'person2_stage4d/bfv_seed43'),('4D',44,'person2_stage4d/bfv_seed44')):
        for filename in ('summary.json','protocol.json'):
            e.json(f'{path}/{filename}', f'source/summaries/bfv_{campaign}_{seed}_{filename}')
        for arm in ('fedavg_baseline','fedavg_tuned'):
            for index in range(1, 9 if campaign=='4C' else 5):
                file=f'{path}/{arm}_trial{index:02d}.json'
                trial=e.json(file)
                require(trial['passed'] and trial['context_id'] not in ids and len(trial['rounds'])==8,'BFV trial incomplete or repeated')
                ids.add(trial['context_id'])
                tag=dict(campaign=campaign, seed=seed, arm=arm, trial=index, scenario='historical_axis_ato', source_record=DATA+file)
                trials.append(tag | dict(setup_seconds=trial['setup_s'], context_distribution_bytes=trial['public_distribution_payload_bytes'],
                                         trial_seconds=trial['seconds']))
                for label,r in trial['rounds'].items():
                    require(r['numerator_exact'] and r['denominator_exact'] and r['bitwise_model_words']==4289
                            and r['max_parameter_abs']==0 and all(v==0 for v in r['max_probability_abs_by_bank'].values())
                            and not any(r['decision_disagreements'].values()), 'Archived 4C/4D arithmetic failure')
                    routing=sum(r[k] for k in ('bank_ciphertext_upload_bytes','verifier_bank_copy_bytes',
                          'aggregate_proposal_to_verifier_bytes','aggregate_to_custodian_bytes','global_download_float32_tensor_bytes'))
                    row=tag | dict(round=int(label[1:]), denominator=r['denominator'],
                         bitwise_words=r['bitwise_model_words'], exact_numerator=True, exact_denominator=True,
                         score_exact=True, disagreements=0, noise_bits=r['remaining_noise_bits'],
                         round_seconds=r['round_s'], bank_upload_bytes=r['bank_ciphertext_upload_bytes'], modeled_routing_bytes=routing,
                         authorized=r.get('aggregate_authorized'), recipient_authenticated=r.get('recipient_authenticated'),
                         replay_rejected=r.get('repeated_release_rejected'))
                    if campaign=='4D':
                        require(all(row[k] for k in ('authorized','recipient_authenticated','replay_rejected')), '4D authorization gate missing')
                    rows.append(row)
    require(sum(r['campaign']=='4D' for r in rows) == verification['secure']['rounds']==128,'4D summary differs')
    final=json.loads((ROOT / (DATA+SOURCES_5C)).read_bytes())['secure']
    final_events=[json.loads(line) for line in e.source(DATA+'person2_stage5c/round_trace.jsonl').splitlines()]
    require([r for r in final_events if r['event']=='bfv_started']==final['trials'] and
            [r for r in final_events if r['event']=='bfv_round_passed']==final['rounds'], '5C BFV summary differs from trace')
    for trial in final['trials']:
        require(trial['context_id'] not in ids, 'Final BFV context repeated')
        ids.add(trial['context_id'])
        trials.append(dict(campaign='5C', seed=trial['seed'], arm=trial['arm'], trial=1, scenario=trial['scenario'],
                           source_record=DATA+SOURCES_5C, setup_seconds=trial['seconds'],
                           context_distribution_bytes=trial['context_broadcast_bytes']))
    for r in final['rounds']:
        require(r['bitwise_words']==4289 and r['authorized'] and r['recipient_authenticated'] and r['replay_rejected']
                and r['exact_scores'] and r['decision_disagreements']==0, 'Final BFV gate failed')
        rows.append(dict(campaign='5C',seed=r['seed'],arm=r['arm'],trial=1,scenario=r['scenario'], source_record=DATA+SOURCES_5C,
                         round=r['round'],denominator=r['denominator'],bitwise_words=r['bitwise_words'], exact_numerator=True,
                         exact_denominator=True,score_exact=True,disagreements=0,noise_bits=r['noise_bits'],round_seconds=r['seconds'],
                         bank_upload_bytes=r['upload_bytes'],modeled_routing_bytes=r['modeled_routing_bytes'],
                         authorized=True,recipient_authenticated=True,replay_rejected=True))
    require(len(ids)==len(trials)==35 and len(rows)==280 and sum(r['bitwise_words'] for r in rows)==1200920,'Formal BFV totals differ')
    counts = Counter((r['campaign'],r['seed'],r['scenario'],r['arm'],r['trial']) for r in rows)
    require(len(counts)==35 and set(counts.values())=={8},'BFV trajectory length differs')
    summaries=[]
    for stage in ('4C','4D','5C'):
        batch=[r for r in rows if r['campaign']==stage]
        summaries.append(dict(campaign=stage,trials=sum(r['campaign']==stage for r in trials),rounds=len(batch),
                         words=sum(r['bitwise_words'] for r in batch),minimum_noise_bits=min(r['noise_bits'] for r in batch),
                         mean_local_round_s=mean(r['round_seconds'] for r in batch),mean_bank_upload_bytes=mean(r['bank_upload_bytes'] for r in batch),
                         mean_modeled_routing_bytes=mean(r['modeled_routing_bytes'] for r in batch)))
    e.csv('tables/bfv_trials.csv', trials)
    e.csv('tables/bfv_rounds.csv', rows)
    e.csv('tables/formal_bfv_summary.csv', summaries)
    return summaries


def paper_tables(e, runs, stats, patterns, secure, historical):
    lines=['# Publication tables', '', 'Rates are percentages except AP. Three training seeds per row; values are descriptive.',
           '', '| Population / scenario | FedAvg / boosted / withheld macro target recall | Boosted AP | Boosted macro FPR |',
           '|---|---:|---:|---:|']
    short=dict(zip(NAMES, ('Axis ATO','SBI/HDFC ATO','HDFC rapid burst'), strict=True))
    grouped=defaultdict(dict)
    for s in stats:
        grouped[s['population'],s['scenario']][s['arm']]=s
    for (pop,scenario), group in grouped.items():
        values=' / '.join(f"{group[a]['macro_emerging_mean']:.2%}" for a in ARMS)
        boost=group['boost']
        lines.append(f"| {pop} / {short[scenario]} | {values} | {boost['recipient_ap_mean']:.4f} | {boost['macro_fpr_mean']:.2%} |")
    lines+=['', '## Historical shared-May canonical evaluation', '',
             'Seed 42 is exploratory. Seeds 43 and 44 repeat training and review on the same May evaluation population.',
             '', '| Arm | Recipient AP (mean ± sample SD) | Macro ATO recall | Pooled ATO recall | Worst ATO recall | Known recall | Macro FPR |',
             '|---|---:|---:|---:|---:|---:|---:|']
    for name, arm in (('Sample FedAvg','fedavg_baseline'),('8× boosted FedProx','fedavg_tuned')):
        metrics = {k:[r[k] for r in historical if r['arm']==arm] for k in ('ap','emerging','pooled_emerging','worst','known','fpr')}
        ap = metrics.pop('ap')
        values = ' | '.join(f'{mean(v):.2%} ± {stdev(v)*100:.2f} pp' for v in metrics.values())
        lines.append(f'| {name} | {mean(ap):.4f} ± {stdev(ap):.4f} | {values} |')
    lines+=['', '## Exact secure aggregation', '',
             '| Formal BFV campaign | Keys | Rounds | Bitwise words | Mean local round (s) | Mean serialized bank MB | Mean modeled routing MB |',
             '|---|---:|---:|---:|---:|---:|---:|']
    for r in secure:
        lines.append(f"| {r['campaign']} | {r['trials']} | {r['rounds']} | {r['words']:,} | {r['mean_local_round_s']:.3f} | {r['mean_bank_upload_bytes']/1e6:.3f} | {r['mean_modeled_routing_bytes']/1e6:.3f} |")
    lines+=['', 'Formal BFV total: **35 trajectories, 280 rounds, 1,200,920 bitwise words**. Per-round authorization fields are blank when the 4C traces did not log those booleans explicitly. Network latency was unmeasured.',
        '', 'Use `matrix_runs.csv` for exact arm rows, `cohort_summary.csv` for descriptive sample SD (ddof=1), and `bank_r8.csv` / `pattern_r8.csv` for event denominators. `campaign_intervals.csv` republishes predeclared conditional intervals from existing results; it does not bootstrap from transaction records.', '']
    mule=[row for row in patterns if row['population']==999 and row['role']=='recipient' and row['pattern']=='possible_mule_network']
    axis=[r for r in runs if r['population']==999 and r['scenario']==NAMES[0] and r['seed']==42]
    require(mule and not any(r['detected'] for r in mule) and len(axis)==3 and not any(r['emerging_tp'] for r in axis), 'Negative evidence not reproduced')
    lines+=['EVAL999 Axis seed 42 recorded zero detections in all arms. Recipient mule-network detection was zero across the preserved scopes. Do not add scenario denominators into an independent population count.', '']
    e.text('tables/PUBLICATION_TABLES.md','\n'.join(lines))


def build(output):
    e=Evidence()
    for path in sorted(GUIDES.glob('*.md')):
        e.text(path.name,path.read_text(encoding='utf-8'))
    names=subprocess.check_output(['git','ls-tree','-r','--name-only',BASE,'docs'],cwd=ROOT,text=True).splitlines()
    for name in names:
        if name.startswith(('docs/person2_','docs/person1_stage5d','docs/person3_stage5d','docs/person3_cpu_')):
            e.source(name,'source/'+name,git=True)
    for name in ('AGENTS.md','PROGRESS_LOG.md','DECISION_LOG.md','FEDSHIELD_AGENT_CONTEXT.md','PERSON2_IMPLEMENTATION_PLAN.md',
                 'requirements-person2-win311.lock','configs/feature_contract_v1.json','configs/model_contract_v1.json',
                 'configs/stage5_final_config.json','configs/emerging_scenario_v1.json','configs/label_mapping_v1.json'):
        e.source(name,'source/'+name,git=True)
    e.json('person2_sha256_827a261.json','source/configs/handoff_sha256_827a261.json')
    for name in ('person2_stage5c/access_opened.json','person2_stage5c/input_audit.json','person2_stage5c/population_independence_audit.json',
                 'person2_stage5c/campaign_complete.json','person2_stage5a/secure_pilot.json','person2_stage5b_v1/denominator19_bfv.json',
                 'stage5a_handoff.json','stage5b_handoff.json','stage5b_candidate_audit.json','stage5b2_audit.json',
                 'stage5b2_fixture_runtime_comparison.json','stage5b2_operational_cases.json','stage5d_cpu_verification_v1.json',
                 'person2_stage5d_research/bfv_exact_evidence_v1.json','person2_stage5c_dev_release/release_sha256.json'):
        e.json(name,'source/summaries/'+ Path(name).name)
    for name in ('feedback_diagnosis.json','feedback_single_gate42.json','phase2_seed42.json','phase2_scaled_seed42.json',
                 'phase2_matched_input42.json','reconstruction_phase3.json','reconstruction_phase3_probes.json','reconstruction_phase3_memory.json'):
        e.source(DATA+'person2_stage4/'+name)
    release_record = e.files['source/docs/person2_stage5d_release_record_v1.md'].decode('utf-8')
    for name in ('models_export/fedshield_v1_dev101_axis_r8_demo_v1.zip',
                 'models_export/fedshield_v1_dev101_axis_r8_demo_v1/sha256_index.json'):
        require(sha(e.source(name)) in release_record, 'CPU release digest differs from committed verification')
    verify,historical=build_history(e)
    predictions=build_predictive(e)
    secure=build_bfv(e,verify)
    paper_tables(e,*predictions,secure,historical)
    e.csv('SOURCE_PROVENANCE.csv', sorted(e.sources.values(), key=lambda v:v['source_path']))
    e.text('SOURCE_COMMITS.txt', subprocess.check_output(['git','log','--format=%H %s',BASE],cwd=ROOT,text=True))
    e.save('archive_person2_research.py',Path(__file__).read_bytes())
    e.text('SHA256SUMS.json',json.dumps({n:sha(b) for n,b in sorted(e.files.items())},indent=2)+'\n')
    with ZipFile(output,'x') as archive:
        for name,blob in sorted(e.files.items()):
            archive.writestr(ZipInfo(name,date_time=(2026,12,2,0,0,0)),blob,compress_type=ZIP_DEFLATED,compresslevel=9)
    verify_zip(output)


def verify_zip(path):
    with ZipFile(path) as archive:
        names = archive.namelist()
        require(archive.testzip() is None and len(set(names))==len(names), 'ZIP integrity or duplicate members')
        expected = json.loads(archive.read('SHA256SUMS.json'))
        require(set(expected)|{'SHA256SUMS.json'}==set(names), 'Archive inventory differs')
        for name, value in expected.items():
            name_path = PurePosixPath(name)
            require(not name_path.is_absolute() and '..' not in name_path.parts and '\\' not in name and ':' not in name
                    and name_path.suffix in {'.md','.json','.csv','.txt','.py','.lock'}, 'Unsafe credential, dataset or model member')
            require(sha(archive.read(name))==value,'Archive member digest differs: '+name)
        counts={'tables/matrix_runs.csv':81,'tables/cohort_summary.csv':27,'tables/bfv_trials.csv':35,
                'tables/bfv_rounds.csv':280,'tables/historical_canonical_three_seed.csv':6}
        for name,total in counts.items():
            require(sum(1 for _ in csv.DictReader(io.StringIO(archive.read(name).decode('utf-8'))))==total,
                    'Unexpected table cardinality: '+name)
    print(f'{path} | {len(names)} members | {path.stat().st_size:,} bytes | SHA-256 {sha(path.read_bytes())}')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('zip',type=Path)
    parser.add_argument('--verify',action='store_true')
    args=parser.parse_args()
    (verify_zip if args.verify else build)(args.zip)
