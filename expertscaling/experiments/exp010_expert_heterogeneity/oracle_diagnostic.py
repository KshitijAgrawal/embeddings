"""Measure label-aware complementarity on the reused Exp009 cohorts."""

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits


SETS = {
    'E2 + E3': ('e2', 'e3'),
    'Product E1 + E3': ('e1_product', 'e3'),
    'Product E1 + E2 + E3': ('e1_product', 'e2', 'e3'),
}


def load_script(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def losses(labels, logits):
    logits = logits.astype(np.float64)
    return np.logaddexp(0, logits) - labels * logits


def oracle(loss, names, tasks):
    # Put E3 first so exact ties retain the baseline.
    names = ('e3', *[name for name in names if name != 'e3'])
    values = np.stack([loss[name] for name in names], axis=1)
    whole = values.mean(2).min(1)
    task_choices = values.argmin(1)
    task_wise = values.min(1)
    mixed = np.any(task_choices != task_choices[:, :1], axis=1)
    return dict(whole_request_macro_bce=float(whole.mean()),
                task_wise_macro_bce=float(task_wise.mean()),
                task_wise_incremental_gain=float(whole.mean() - task_wise.mean()),
                task_wise_gain_vs_e3=float(loss['e3'].mean() - task_wise.mean()),
                mixed_assignment_fraction=float(mixed.mean()),
                task_bce=dict(zip(tasks, task_wise.mean(0).tolist(), strict=True)),
                task_expert_fractions={task: {name: float((task_choices[:, t] == i).mean())
                                             for i, name in enumerate(names)}
                                       for t, task in enumerate(tasks)})


def load_cohorts(args, roles=('final_test',)):
    out = args.outputs.resolve()
    exp002 = out / 'exp002_expert_complementarity'
    exp005 = out / 'exp005_serving_frontier'
    exp006 = out / 'exp006_direct_task_routing'
    exp007 = out / 'exp007_direct_predictor_tuning'
    exp009 = out / 'exp009_product_e1_direct_routing'
    for folder in (out / 'models', exp005, exp002):
        sys.path.insert(0, str(folder))
    import collect_predictions as collector
    from load_models import KEYS, Registry

    serving = load_script('serving', exp005 / 'run_experiment.py')
    direct = load_script('direct', exp006 / 'run_experiment.py')
    prior = load_script('prior', exp007 / 'run_experiment.py')
    manifest = json.loads((exp002 / 'results/prediction_manifest.json').read_text())
    reference = json.loads((exp009 / 'results/summary.json').read_text())
    args.exp005, args.exp006 = exp005, exp006
    args.exp003 = out / 'exp003_context_predictor'
    args.exp004 = out / 'exp004_router_efficiency'
    standard = collector.read_events(args.standard)
    random = collector.read_events(args.random)
    fresh = prior.fresh_test(random, standard, manifest, collector, serving, direct, args)
    if collector.fingerprint(fresh) != reference['fresh_fingerprint'] or len(fresh) != reference['fresh_rows']:
        raise ValueError('The randomized cohort differs from Exp009.')
    del random, standard
    tasks = collector.TASKS
    columns = ['seed', 'role', *KEYS, *tasks]
    aligned = pd.concat([part[part.role.isin(roles)] for part in pd.read_csv(
        exp002 / 'results/aligned_predictions.csv.gz', usecols=columns, chunksize=100_000)])
    return Registry, KEYS, tasks, aligned, fresh, reference


def main(args):
    Registry, keys, tasks, aligned, fresh, reference = load_cohorts(args)
    out = args.outputs.resolve()
    torch.set_num_threads(4)
    rows = []
    with threadpool_limits(limits=4), torch.inference_mode():
        for seed in (42, 43, 44):
            registry = Registry(args.early, seed, out / 'models')
            for cohort, frame in [('standard_reused', aligned[aligned.seed == seed]), ('random_new', fresh)]:
                raw = frame[list(keys)].to_numpy(dtype=np.int64)
                labels = frame[list(tasks)].to_numpy()
                parts = np.array_split(raw, (len(raw) + 4095) // 4096)
                loss = {name: losses(labels, torch.cat([registry.predict(name, part) for part in parts]).numpy())
                        for name in ('e1_product', 'e2', 'e3')}
                for policy, name in [('E1', 'e1_product'), ('E3', 'e3')]:
                    expected = next(item['macro_bce'] for item in reference['quality']
                                    if item['seed'] == seed and item['cohort'] == cohort
                                    and item['policy'] == policy)
                    np.testing.assert_allclose(loss[name].mean(), expected, atol=1e-8, rtol=0)
                rows.append(dict(
                    seed=seed, cohort=cohort, requests=len(raw),
                    standalone={name: dict(macro_bce=float(value.mean()),
                                           task_bce=dict(zip(tasks, value.mean(0).tolist(), strict=True)))
                                for name, value in loss.items()},
                    pairs={name: oracle(loss, experts, tasks) for name, experts in SETS.items()},
                ))
                print(f'Seed {seed}, {cohort}: scored {len(raw):,} requests.', flush=True)
    payload = dict(experiment='010', protocol='unrestricted label-aware oracle, inference cost unconstrained',
                   randomized_fingerprint=reference['fresh_fingerprint'], rows=rows)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, allow_nan=False) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ('outputs', 'early', 'standard', 'random', 'output'):
        parser.add_argument('--' + flag, required=True, type=Path)
    main(parser.parse_args())
