import argparse
import json
import statistics
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd


LABELS = {
    'E1': 'Fixed E1', 'E2': 'Fixed E2', 'E3': 'Fixed E3', 'fixed_task': 'Fixed by task',
    'static_ensemble': 'Static ensemble', 'random': 'Random routing', 'confidence': 'Confidence routing',
    'boosted': 'Boosted gain router', 'tiny': 'Tiny gain router',
}


def aggregate(report):
    quality = pd.DataFrame(report['quality'])
    timing = pd.DataFrame(report['cpu'])
    rows = []
    for (cohort, name), runs in quality.groupby(['cohort', 'policy']):
        block = timing[(timing.cohort == cohort) & (timing.policy == name)]
        row = dict(cohort=cohort, policy=name)
        for key in ('macro_bce', 'bce_saved_vs_E1', 'attention_fraction', 'oracle_recovery', 'unconstrained_oracle_macro_bce'):
            samples = runs[key].dropna()
            row[key] = float(samples.mean()) if len(samples) else None
        for size in (1, 1024):
            metrics = block[(block.batch_size == size) & (block.stage == 'full')]
            row.update({f'batch{size}_{metric}_us': float(metrics[f'{metric}_us'].median()) for metric in ('p50', 'p95')})
        decision = block[block.stage == 'decision']['p50_us']
        row['decision_fraction'] = float(decision.median() / row['batch1024_p50_us']) if len(decision) else None
        like = [run[1] for run in runs.tasks]
        row['like_bce'] = statistics.mean(task['bce'] for task in like)
        row['like_ap'] = statistics.mean(task['average_precision'] for task in like)
        tasks = list(runs.tasks)
        row['tasks'] = [{key: task[key] if key == 'task' else statistics.mean(seed[index][key] for seed in tasks)
                         for key in task} for index, task in enumerate(tasks[0])]
        interval = next(point['delta_bce_vs_E3_ci95'] for point in report['intervals']
                        if point['cohort'] == cohort and point['policy'] == name)
        row['macro_bce_delta_vs_E3_ci95'] = interval
        rows.append(row)
    lookup = {(row['cohort'], row['policy']): row for row in rows}
    for row in rows:
        cheap = lookup[row['cohort'], 'E1']
        expensive = lookup[row['cohort'], 'E3']
        added = (row['batch1024_p50_us'] - cheap['batch1024_p50_us']) / 1024
        row['bce_gain_per_added_us_per_interaction'] = row['bce_saved_vs_E1'] / added if added > 0 else None
        row['batch_cpu_reduction_vs_E3'] = 1 - row['batch1024_p50_us'] / expensive['batch1024_p50_us']
        row['batch1024_cpu_saved_vs_E3_us'] = expensive['batch1024_p50_us'] - row['batch1024_p50_us']
        row['macro_bce_delta_vs_E3'] = row['macro_bce'] - expensive['macro_bce']
        row['macro_bce_improvement_vs_E3'] = -row['macro_bce_delta_vs_E3']
        row['like_guardrails_pass'] = (row['like_bce'] - expensive['like_bce'] <= .001
                                       and expensive['like_ap'] - row['like_ap'] <= .005)
        shared = row['like_guardrails_pass'] and row['batch_cpu_reduction_vs_E3'] >= .30
        upper = row['macro_bce_delta_vs_E3_ci95'][1]
        row['level_1'] = shared and upper <= .001
        row['level_2'] = shared and upper < 0
    return rows


def plot(rows, folder):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.2), layout='constrained')
    colors = ['#4477aa', '#66ccee', '#228833', '#aa3377', '#777777',
              '#ccbb44', '#ee6677', '#b5651d', '#114455']
    marks = ('o', 'o', 'o', 's', 's', '^', '^', 'D', '*')
    for axis, cohort in zip(axes, ('standard_reused', 'random_new'), strict=True):
        lookup = {row['policy']: row for row in rows if row['cohort'] == cohort}
        e3 = lookup['E3']
        axis.axhline(e3['macro_bce'], color='#aaa', linewidth=1)
        axis.axvline(e3['batch1024_p50_us'] / 1000, color='#aaa', linewidth=1)
        for (name, label), color, mark in zip(LABELS.items(), colors, marks, strict=True):
            point = lookup[name]
            axis.scatter(point['batch1024_p50_us'] / 1000, point['macro_bce'],
                         color=color, marker=mark, s=85 if name == 'tiny' else 53, label=label)
        axis.set(title='Reused standard cohort' if cohort == 'standard_reused' else 'Previously unscored randomized cohort',
                 xlabel='Local CPU p50 per 1,024 interactions (ms)', ylabel='Macro BCE ↓')
        axis.grid(alpha=.18)
    axes[1].legend(frameon=False, fontsize=8)
    fig.suptitle('Quality and CPU cost of validation-selected serving policies')
    fig.savefig(folder / 'serving_frontier.png', dpi=170)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--folder', type=Path, default=Path('results'))
    folder = parser.parse_args().folder
    summary = json.loads((folder / 'summary.json').read_text())
    scorecard = aggregate(summary)
    (folder / 'scorecard.json').write_text(json.dumps(scorecard, allow_nan=False, indent=2) + '\n')
    plot(scorecard, folder)
