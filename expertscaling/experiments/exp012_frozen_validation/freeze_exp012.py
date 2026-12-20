"""Audit historical interaction coverage and lock the Exp012 policy settings."""

import argparse
from argparse import Namespace
import json
from pathlib import Path
import sys

import pandas as pd


KEYS = ['user_id', 'video_id', 'time_ms']
PRIMARY = {'standard': 'direct59_at_0.40', 'randomized': 'wider_shared_at_0.60'}
POLICIES = ('e3_calibrated', 'compact_calibrated', 'direct59_at_0.40',
            'wider_shared_at_0.40', 'wider_shared_at_0.60',
            'independent_balanced_k4', 'shared_private_balanced_k4')
EXPERIMENTS = {3: 'exp003_context_predictor', 4: 'exp004_router_efficiency', 5: 'exp005_serving_frontier',
               6: 'exp006_direct_task_routing', 7: 'exp007_direct_predictor_tuning',
               8: 'exp008_e1_shared_routing_head', 9: 'exp009_product_e1_direct_routing'}


def index(frame):
    return pd.MultiIndex.from_frame(frame[KEYS])


def main(args):
    sys.path.insert(0, str(args.exp011))
    import run_experiment as exp

    benchmark_path = args.source / 'report.json'
    benchmark = exp.read_json(benchmark_path)
    config = benchmark['config']
    assets = Path(config['outputs'])
    old = Namespace(outputs=assets, **{name: Path(config[name]) for name in ('early', 'standard', 'random')})
    for number, directory in EXPERIMENTS.items():
        setattr(old, f'exp{number:03d}', assets / directory)
    exp010 = Path(config['exp010'])
    sys.path.insert(0, str(exp010))
    from oracle_diagnostic import load_cohorts, load_script

    _, _, _, aligned, previous, _ = load_cohorts(old, exp.ROLES)
    from runtime import collect_predictions as collector

    standard = collector.read_events(old.standard)
    random = collector.read_events(old.random)
    manifest = exp.read_json(assets / 'exp002_expert_complementarity/results/prediction_manifest.json')
    model_manifest = exp.read_json(assets / 'models/manifest.json')
    start = manifest['roles']['final_test']['first_ms']
    candidates = random.loc[(random.time_ms >= start) & ~index(random).isin(index(standard))]
    third = candidates.sample(n=60000, random_state=2026).sort_values('time_ms', kind='stable')
    after_third = candidates.loc[~index(candidates).isin(index(third))].drop_duplicates(KEYS)
    fourth = after_third.sample(n=90000, random_state=704).sort_values('time_ms', kind='stable')
    serving = load_script('serving_audit012', old.exp005 / 'run_experiment.py')
    sixth_code = load_script('direct_audit012', old.exp006 / 'run_experiment.py')
    seventh_code = load_script('prior_audit012', old.exp007 / 'run_experiment.py')
    eighth_code = load_script('shared_audit012', old.exp008 / 'run_experiment.py')
    archived = {
        3: third, 4: fourth,
        5: serving.test_cohort(random, standard, start, old, collector),
        6: sixth_code.heldout(random, standard, manifest, old, collector, serving),
        7: previous,
        8: eighth_code.fresh_test(random, standard, manifest, collector, serving, sixth_code, seventh_code, old),
        9: previous,
    }
    for number, rows in archived.items():
        recorded = exp.read_json(assets / EXPERIMENTS[number] / 'results/summary.json')
        fingerprint = recorded['random_test']['fingerprint'] if number == 4 else recorded['fresh_fingerprint']
        if collector.fingerprint(rows) != fingerprint:
            raise ValueError(f'Historical Exp{number:03d} cohort does not match the archive.')

    eligible_random = candidates.drop_duplicates(KEYS)
    covered_random = index(pd.concat(list(archived.values()), ignore_index=True)).unique()
    eligible_standard = standard.loc[standard.time_ms >= start].drop_duplicates(KEYS)
    covered_standard = index(aligned).unique()
    files = {name: getattr(old, name) for name in ('early', 'standard', 'random')}
    boundaries = {name: int(pd.read_csv(path, usecols=['time_ms']).time_ms.max()) for name, path in files.items()}
    audit = dict(
        original_period_end_ms=max(boundaries.values()), per_log_last_timestamp_ms=boundaries,
        historical_input_sha256={name: exp.sha256(path) for name, path in files.items()},
        first_historical_test_timestamp_ms=start,
        recorded_randomized_cohorts={f'exp{k:03d}': len(v) for k, v in archived.items()},
        eligible_historical_standard=len(eligible_standard),
        eligible_historical_standard_uncovered=int((~index(eligible_standard).isin(covered_standard)).sum()),
        eligible_historical_randomized=len(eligible_random),
        eligible_historical_randomized_uncovered=int((~index(eligible_random).isin(covered_random)).sum()),
    )

    frozen = dict(schema=1, primary=PRIMARY, policies=POLICIES, cohort_audit=audit,
                  source_report_sha256=exp.sha256(benchmark_path), seeds={},
                  decision_rule=dict(macro_bce_delta_ci95_upper_below=0, like_bce_max_delta=.001, like_ap_min_delta=-.005,
                                     batch1024_p50_max_fraction_of_e3=1.0, all_seeds_pass=True),
                  timing=dict(threads=4, batch1_trials=400, batch1024_trials=84),
                  minimum_requests_per_cohort=1024)
    for row in benchmark['runs']:
        seed = row['seed']
        fixed = row['exp010']
        e3 = next(entry for entry in model_manifest['models'] if entry['name'] == 'e3' and entry['seed'] == seed)
        frozen['seeds'][str(seed)] = dict(
            e3=e3, exp010=fixed, baselines={name: row['training'][name] for name in POLICIES
                                          if name in row['training']},
            historical_fingerprints=row['fingerprints'])
    args.destination.mkdir(parents=True, exist_ok=True)
    for name, value in (('frozen_protocol.json', frozen), ('historical_coverage.json', audit)):
        with (args.destination / name).open('x', encoding='utf-8') as file:
            file.write(json.dumps(value, indent=2, allow_nan=False) + '\n')
    print(json.dumps(audit, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('exp011', 'source', 'destination'):
        parser.add_argument('--' + key, type=lambda value: Path(value).resolve(), required=True)
    main(parser.parse_args())
