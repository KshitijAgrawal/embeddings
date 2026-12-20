"""Score genuinely later request logs with the frozen Exp012 protocol."""

import argparse
from argparse import Namespace
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits


KEYS = ['user_id', 'video_id', 'time_ms']


def later_frame(path, tasks, boundary, minimum):
    fields = KEYS + list(tasks)
    try:
        frame = pd.read_csv(path, usecols=fields, dtype={name: 'Int64' for name in fields})
    except ValueError as error:
        raise ValueError(f'{path.name}: expected integer request keys, Unix milliseconds and binary outcomes.') from error
    if len(frame) < minimum or frame.isna().to_numpy().any():
        raise ValueError(f'{path.name}: expected at least {minimum} complete labeled requests.')
    if frame.time_ms.min() <= boundary:
        raise ValueError(f'{path.name}: every request must follow the entire historical logging period.')
    if frame.duplicated(KEYS).any() or not frame[list(tasks)].isin((0, 1)).to_numpy().all():
        raise ValueError(f'{path.name}: expected unique request keys and binary labels.')
    if any(frame[task].nunique() != 2 for task in tasks):
        raise ValueError(f'{path.name}: each task needs both positive and negative outcomes.')
    ordered = frame.sort_values(['time_ms', 'user_id', 'video_id'], kind='stable')
    return (ordered[KEYS].to_numpy(dtype=np.int64), ordered[list(tasks)].to_numpy(dtype=np.float32))


def baseline_policy(exp, args, config, sizes, inputs, record, name):
    from sparse_experts import MultiTaskExperts, Spec

    model = MultiTaskExperts(sizes, config.experts, config.width, Spec(**record['spec'])).eval()
    checkpoint = args.source / record['checkpoint']
    if exp.sha256(checkpoint) != record['sha256']:
        raise ValueError(f'Baseline weights changed for {name}.')
    model.load_state_dict(torch.load(checkpoint, weights_only=True, map_location='cpu'))
    scale = torch.tensor(record['calibration']['scale'], dtype=torch.float32)
    offset = torch.tensor(record['calibration']['intercept'], dtype=torch.float32)

    def forward(raw):
        return model(*inputs(raw)) * scale + offset

    return dict(family=record['spec']['name'], workload='compact_summary', forward=forward)


def main(args):
    sys.path.insert(0, str(args.exp011))
    import run_experiment as exp
    from reporting import evaluate, paired_interval, write_csv

    protocol = exp.read_json(args.protocol)
    rule = protocol['decision_rule']
    if rule['like_bce_max_delta'] != .001 or rule['like_ap_min_delta'] != -.005 or not rule['all_seeds_pass']:
        raise ValueError('Protocol guardrails differ from the locked evaluation rules.')
    benchmark_path = args.source / 'report.json'
    if exp.sha256(benchmark_path) != protocol['source_report_sha256']:
        raise ValueError('The source report differs from the frozen protocol.')
    archived = exp.read_json(benchmark_path)
    config = archived['config'].copy()
    for key in ('outputs', 'exp010', 'early', 'standard', 'random', 'output'):
        config[key] = Path(config[key])
    config = Namespace(**config)
    audit = protocol['cohort_audit']
    new_cohorts = {}
    if not args.historical_smoke:
        for name in ('standard', 'randomized'):
            path = getattr(args, name)
            if path is not None:
                new_cohorts[name] = later_frame(path, exp.TASKS, audit['original_period_end_ms'],
                                               protocol['minimum_requests_per_cohort'])
        if len(new_cohorts) == 2:
            keys_a, keys_b = (pd.MultiIndex.from_arrays(new_cohorts[name][0].T)
                              for name in ('standard', 'randomized'))
            if len(keys_a.intersection(keys_b)):
                raise ValueError('The standard and randomized cohorts share request keys.')

    for name in ('early', 'standard', 'random'):
        if exp.sha256(getattr(config, name)) != audit['historical_input_sha256'][name]:
            raise ValueError(f'Historical input changed: {name}.')
    settings = protocol['timing']
    torch.set_num_threads(settings['threads'])
    trials = ((1, 4), (1024, 3)) if args.historical_smoke else (
        (1, settings['batch1_trials']), (1024, settings['batch1024_trials']))
    args.destination.mkdir(parents=True, exist_ok=True)
    if any(args.destination.iterdir()):
        raise ValueError('Use a new or empty result directory.')
    report = dict(mode='historical_smoke_only' if args.historical_smoke else 'later_frozen_evaluation',
                  protocol_sha256=exp.sha256(args.protocol), trials=dict(trials), runs=[],
                  new_input_sha256={name: exp.sha256(getattr(args, name)) for name in new_cohorts})
    flat, pairs = [], {}
    with threadpool_limits(limits=settings['threads']), torch.inference_mode():
        provider = exp.real_provider(config, prepare=False)
        for seed_text, frozen in protocol['seeds'].items():
            seed = int(seed_text)
            original = next(row for row in archived['runs'] if row['seed'] == seed)
            sizes, _, inputs, historical, references, fingerprints = provider(seed)
            if fingerprints != frozen['historical_fingerprints']:
                raise ValueError(f'Seed {seed}: historical cohort fingerprint changed.')
            if exp.sha256(config.outputs / 'models' / frozen['e3']['path']) != frozen['e3']['sha256']:
                raise ValueError(f'Seed {seed}: E3 weights changed.')
            policies, metadata = references(historical['validation'][0])
            if metadata != frozen['exp010']:
                raise ValueError(f'Seed {seed}: thresholds, calibration, or expert checkpoint metadata changed.')
            policies = {name: policies[name] for name in protocol['policies'] if name in policies}
            for name, record in frozen['baselines'].items():
                policies[name] = baseline_policy(exp, args, config, sizes, inputs, record, name)
            if set(policies) != set(protocol['policies']):
                raise ValueError('Frozen policy list differs from evaluation.')
            to_score = ({'standard': historical['standard_reused'], 'randomized': historical['random_new']}
                        if args.historical_smoke else new_cohorts)
            entry = dict(seed=seed, cohorts={})
            for name, (raw, labels) in to_score.items():
                quality, losses = evaluate(raw, labels, exp.TASKS, policies, seed, trials, exp.REFERENCE)
                if args.historical_smoke:
                    old_cohort = 'standard_reused' if name == 'standard' else 'random_new'
                    for key, row in quality.items():
                        prior = original['cohorts'][old_cohort][key]['macro_bce']
                        if not np.isclose(row['macro_bce'], prior, rtol=0, atol=1e-9):
                            raise ValueError(f'Seed {seed} {name}: {key} BCE differs from the historical run.')
                primary = protocol['primary'][name]
                alternatives = (exp.REFERENCE, *frozen['baselines'])
                for control in alternatives:
                    pairs.setdefault((name, primary, control), []).append((raw[:, 0], losses[primary] - losses[control]))
                for key, row in quality.items():
                    flat.append(dict(seed=seed, cohort=name, policy=key, macro_bce=row['macro_bce'],
                                     like_bce=row['task_bce']['is_like'], like_ap=row['task_ap']['is_like'],
                                     like_guardrails_pass=row['like_guardrails_pass'],
                                     **{field: row[field] for field in ('batch1_p50_ms', 'batch1_p95_ms',
                                                                       'batch1024_p50_ms', 'batch1024_p95_ms',
                                                                       'batch1024_p50_fraction_of_reference')},
                                     e3_fraction=row.get('e3_fraction')))
                entry['cohorts'][name] = dict(requests=len(raw), first_ms=int(raw[:, 2].min()),
                                              last_ms=int(raw[:, 2].max()), quality=quality)
                print(f'Seed {seed} {name}: {len(quality)} frozen policies verified.', flush=True)
            report['runs'].append(entry)
    report['paired'] = [
        dict(cohort=cohort, policy=policy, reference=control,
             **paired_interval(records, draws=30 if args.historical_smoke else 1500))
        for (cohort, policy, control), records in pairs.items()
    ]
    if not args.historical_smoke:
        report['primary_decision'] = []
        for item in report['paired']:
            if item['reference'] != exp.REFERENCE:
                continue
            selected = [row for row in flat if row['cohort'] == item['cohort'] and row['policy'] == item['policy']]
            guardrails = all(row['like_guardrails_pass'] for row in selected)
            latency = all(row['batch1024_p50_fraction_of_reference'] <= rule['batch1024_p50_max_fraction_of_e3']
                          for row in selected)
            quality = item['ci95'][1] < rule['macro_bce_delta_ci95_upper_below']
            report['primary_decision'].append(dict(cohort=item['cohort'], policy=item['policy'],
                                                   macro_bce_pass=quality, all_seeds_like_pass=guardrails,
                                                   all_seeds_batch_pass=latency, passes=quality and guardrails and latency))
    write_csv(args.destination / 'per_seed.csv', flat)
    write_csv(args.destination / 'paired_macro_bce.csv', report['paired'])
    (args.destination / 'report.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n',
                                                   encoding='utf-8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('exp011', 'source', 'protocol', 'destination', 'standard', 'randomized'):
        parser.add_argument('--' + key, type=lambda value: Path(value).resolve(),
                            required=key not in ('standard', 'randomized'))
    parser.add_argument('--historical-smoke', action='store_true')
    args = parser.parse_args()
    if args.historical_smoke == bool(args.standard or args.randomized):
        parser.error('Supply genuinely later cohort files, or use --historical-smoke by itself.')
    main(args)
