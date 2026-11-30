import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd


POLICIES = {'E1': ('Always E1','#667788','o'), 'E3': ('Always E3','#884466','o'),
            'logit_tiny': ('Five-input router','#cc7722','D'),
            'shared_linear': ('Shared E1 head','#136b76','*')}


def main(folder):
    data = json.loads((folder / 'summary.json').read_text())
    quality = pd.DataFrame(data['quality'])
    cpu = pd.DataFrame(data['cpu'])
    match = pd.DataFrame(data['matched']).drop(columns='seed').groupby(
        ['cohort','policy','rule'], as_index=False).mean().to_dict('records')
    points = []
    for (cohort, policy), records in quality.groupby(['cohort','policy']):
        measurements = cpu[(cpu.cohort == cohort) & (cpu.policy == policy) & (cpu.stage == 'full')]
        entry = dict(cohort=cohort, policy=policy, macro_bce=records.macro_bce.mean(),
                     attention_fraction=records.attention_fraction.mean(), bce_saved_vs_E1=records.bce_saved_vs_E1.mean())
        for size in (1, 1024):
            rows = measurements.loc[measurements.batch_size == size]
            for key in ('p50_us','p95_us'):
                entry[f'cpu_batch{size}_{key}'] = float(rows[key].median())
        for row in data['paired_intervals']:
            if (row['cohort'], row['policy']) == (cohort, policy):
                entry[f'delta_vs_{row["reference"]}_ci95'] = row['ci95_diff']
        entry['tasks'] = pd.DataFrame([task for tasks in records.tasks for task in tasks]).groupby(
            'task', as_index=False).mean().to_dict('records')
        points.append(entry)
    for point in points:
        e3 = next(row for row in points if row['cohort'] == point['cohort'] and row['policy'] == 'E3')
        like = next(row for row in point['tasks'] if row['task'] == 'is_like')
        e3_like = next(row for row in e3['tasks'] if row['task'] == 'is_like')
        point['like_guardrails_pass'] = (
            like['bce'] <= e3_like['bce'] + .001 and like['average_precision'] >= e3_like['average_precision'] - .005)
        point['cpu_fraction_of_E3'] = point['cpu_batch1024_p50_us'] / e3['cpu_batch1024_p50_us']
    stages = cpu[cpu.stage != 'full'].groupby(
        ['cohort','policy','stage'], as_index=False)[['p50_us','p95_us']].median().to_dict('records')
    out = dict(e1_variant=data.get('e1_variant', 'original'), fresh_rows=data['fresh_rows'], fresh_positive_counts=data['fresh_positive_counts'],
               fixed_coverage=data['fixed_coverage'], operating_points=points, matched_budget=match, stage_timings=stages)
    (folder / 'scorecard.json').write_text(json.dumps(out, indent=2, allow_nan=False) + '\n')
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 5.0), layout='constrained')
    randomized_title = 'Matched randomized rerun' if data.get('e1_variant') == 'product' else 'Previously unscored randomized'
    for axis, cohort, title in zip(axes, ('standard_reused','random_remaining'),
                                   ('Reused standard', randomized_title), strict=True):
        group = {row['policy']: row for row in points if row['cohort'] == cohort}
        e3 = group['E3']
        axis.axhline(e3['macro_bce'], color='#aaaaaa', linewidth=1)
        axis.axvline(e3['cpu_batch1024_p50_us'] / 1000, color='#aaaaaa', linewidth=1)
        for policy, (label,color,mark) in POLICIES.items():
            row = group[policy]
            axis.scatter(row['cpu_batch1024_p50_us'] / 1000, row['macro_bce'], color=color,
                         marker=mark, label=label, s=120 if policy == 'shared_linear' else 58, zorder=3)
        axis.set(title=title, xlabel='CPU p50 per 1,024 requests (ms)', ylabel='Macro BCE (lower is better)')
        axis.grid(alpha=.2)
    axes[1].legend(frameon=False, fontsize=8)
    title = 'E1 + u*v' if data.get('e1_variant') == 'product' else 'original E1'
    fig.suptitle(f'Experiment 008 — Shared routing head with {title}')
    fig.savefig(folder / 'latency_bce.png', dpi=165)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--folder', type=Path, default=Path('results'))
    main(parser.parse_args().folder)
