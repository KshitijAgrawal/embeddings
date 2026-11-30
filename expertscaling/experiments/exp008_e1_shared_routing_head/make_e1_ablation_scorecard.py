import argparse
import json
import statistics
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


SEEDS = (42, 43, 44)
DISPLAY = {'original': ('Original E1', '#667788', 'o'),
           'product': ('E1 + u*v', '#136b76', '*'),
           'wide_no_product': ('Wider E1, no product', '#cc7722', 's')}


def combine_tasks(sources):
    return {task: {metric: statistics.mean(row[task][metric] for row in sources) for metric in sources[0][task]}
            for task in sources[0]}


def ci(user_losses, variant, reference):
    differences = np.stack([block[variant].to_numpy() - block[reference].to_numpy()
                            for block in user_losses]).mean(0)
    sizes = user_losses[0].rows.to_numpy()
    random = np.random.default_rng(909)
    means = []
    for _ in range(1500):
        sample = random.integers(len(sizes), size=len(sizes))
        means.append(float(differences[sample].sum() / sizes[sample].sum()))
    return np.quantile(means, [.025, .975]).tolist()


def main(folder, checkpoints):
    documents = [json.loads((folder / f'seed{seed}.json').read_text()) for seed in SEEDS]
    users = [pd.read_csv(checkpoints / f'seed{seed}' / 'late_user_clusters.csv') for seed in SEEDS]
    for block in users[1:]:
        pd.testing.assert_frame_equal(block[['user_id','rows']], users[0][['user_id','rows']])
    report = dict(later_rows=documents[0]['late_test_rows'], later_positive_counts=documents[0]['late_positive_counts'],
                  equal_budget_upgrade_fraction=documents[0]['cascade_budget'],
                  always_e3_later_macro_bce=statistics.mean(row['late_always_e3']['macro_bce'] for row in documents),
                  variants={})
    for variant in DISPLAY:
        runs = [row['variants'][variant] for row in documents]
        result = dict(dense_parameters=runs[0]['dense_parameters'],
                      total_parameters=statistics.median(row['total_parameters'] for row in runs),
                      cpu={str(size): {point: statistics.median(run['cpu'][str(size)][point] for run in runs)
                                       for point in ('p50_us','p95_us')} for size in (1,1024)})
        metrics = combine_tasks([run['early_test'] for run in runs])
        result['early_test'] = dict(tasks=metrics, macro_bce=statistics.mean(task['bce'] for task in metrics.values()))
        for key in ('later_standard', 'fixed_budget_cascade'):
            rows = [run[key] for run in runs]
            result[key] = dict(tasks=combine_tasks([{task['task']: {k: v for k, v in task.items() if k != 'task'}
                                                     for task in run['tasks']} for run in rows]),
                               macro_bce=statistics.mean(run['macro_bce'] for run in rows))
        result['fixed_budget_cascade'].update(
            calls=runs[0]['fixed_budget_cascade']['calls'],
            **{metric: statistics.mean(run['fixed_budget_cascade'][metric] for run in runs)
               for metric in ('upgrade_precision','oracle_gain_recovered','bce_saved_vs_E1')})
        if variant != 'original':
            result['later_standard']['delta_bce_vs_original_ci95'] = ci(users, variant, 'original')
            result['fixed_budget_cascade']['delta_bce_vs_original_ci95'] = ci(
                users, variant + '_cascade', 'original_cascade')
        if variant == 'product':
            result['later_standard']['delta_bce_vs_wide_ci95'] = ci(users, 'product', 'wide_no_product')
            result['fixed_budget_cascade']['delta_bce_vs_wide_ci95'] = ci(
                users, 'product_cascade', 'wide_no_product_cascade')
        report['variants'][variant] = result
    (folder / 'scorecard.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.9), layout='constrained')
    for axis, key, title in zip(axes, ('early_test','later_standard'),
                               ('Original matched test', 'Later standard holdout'), strict=True):
        for variant, (label, color, mark) in DISPLAY.items():
            row = report['variants'][variant]
            axis.scatter(row['cpu']['1024']['p50_us'] / 1000, row[key]['macro_bce'], label=label,
                         color=color, marker=mark, s=125 if variant == 'product' else 70, zorder=3)
        axis.set(title=title, xlabel='E1 CPU p50 per 1,024 requests (ms)', ylabel='Macro BCE (lower is better)')
        axis.grid(alpha=.2)
    axes[1].legend(frameon=False, fontsize=8)
    fig.suptitle('Experiment 009 — A direct user–video product feature in E1')
    fig.savefig(folder / 'latency_bce.png', dpi=165)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--folder', type=Path, required=True)
    parser.add_argument('--checkpoints', type=Path, required=True)
    args = parser.parse_args()
    main(args.folder, args.checkpoints)
