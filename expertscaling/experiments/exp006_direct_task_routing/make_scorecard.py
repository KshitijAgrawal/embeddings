import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd


LABELS = {'E1': 'E1 fixed', 'E2': 'E2 fixed', 'E3': 'E3 fixed', 'cascade': 'E1-first',
          'binary': 'Direct E1/E3', 'three_way': 'Direct E1/E2/E3', 'task_aware': 'Direct task-aware'}


def main(folder):
    summary = json.loads((folder / 'summary.json').read_text())
    timing = pd.DataFrame(summary['timing'])
    overhead = pd.read_csv(folder / 'controller_cpu.csv')
    quality = pd.DataFrame(summary['quality'])
    profile = pd.DataFrame([dict(size=row['batch_size'], mode=mode, **values)
                            for row in json.loads((folder / 'e3_task_profile.json').read_text())
                            for mode, values in row['timing'].items()])
    out = []
    for (cohort, name), rows in quality.groupby(['cohort', 'policy']):
        measure = timing[(timing.cohort == cohort) & (timing.policy == name)]
        point = dict(cohort=cohort, policy=name)
        for metric in ('macro_bce', 'bce_saved_vs_E1', 'mixed_fraction', 'oracle_recovery'):
            values = rows[metric].dropna()
            point[metric] = float(values.mean()) if len(values) else None
        point['expert_execution_fractions'] = pd.DataFrame(rows.expert_execution_fractions.to_list()).mean().to_list()
        for size in (1, 1024):
            for metric in ('p50_us', 'p95_us'):
                point[f'batch{size}_{metric}'] = float(measure.loc[measure.batch_size == size, metric].median())
        stage = overhead.loc[(overhead.cohort == cohort) & (overhead.policy == name), 'p50_us']
        point['controller_p50_us'] = float(stage.median()) if len(stage) else None
        point['controller_fraction'] = (point['controller_p50_us'] / point['batch1024_p50_us']
                                        if point['controller_p50_us'] is not None else None)
        point['tasks'] = pd.DataFrame([task for run in rows.tasks for task in run]).groupby('task', as_index=False).mean().to_dict('records')
        point['delta_bce_vs_E3_ci95'] = next(row['delta_bce_vs_E3_ci95'] for row in summary['paired_intervals']
                                              if row['cohort'] == cohort and row['policy'] == name)
        out.append(point)
    for point in out:
        e1 = next(row['batch1024_p50_us'] for row in out if row['cohort'] == point['cohort'] and row['policy'] == 'E1')
        extra = (point['batch1024_p50_us'] - e1) / 1024
        point['bce_saved_per_added_batch_derived_us'] = point['bce_saved_vs_E1'] / extra if extra > 0 else None
    e3_modes = profile.groupby(['size', 'mode'], as_index=False).median().to_dict('records')
    (folder / 'scorecard.json').write_text(json.dumps(dict(routing=out, e3_modes=e3_modes), indent=2, allow_nan=False) + '\n')
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.8), layout='constrained')
    markers = ('o', 'o', 'o', '*', 's', '^', 'D')
    colors = ('#4477aa', '#228833', '#aa3377', '#114455', '#ee6677', '#cc7722', '#667799')
    for axis, cohort, title in zip(axes, ('standard_reused', 'random_new'),
                                   ('Reused standard', 'Previously unscored randomized'), strict=True):
        for (name, label), marker, color in zip(LABELS.items(), markers, colors, strict=True):
            point = next(row for row in out if row['cohort'] == cohort and row['policy'] == name)
            axis.scatter(point['batch1024_p50_us'] / 1000, point['macro_bce'], label=label,
                         marker=marker, color=color, s=120 if name == 'cascade' else 60)
        axis.grid(alpha=.2)
        axis.set(title=title, xlabel='Measured CPU p50 per 1,024 requests (ms)', ylabel='Macro BCE ↓')
    axes[1].legend(frameon=False, fontsize=8)
    fig.suptitle('Direct routing and the E1-first cascade at validation-selected operating points')
    fig.savefig(folder / 'routing_comparison.png', dpi=165)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--folder', type=Path, default=Path('results'))
    main(parser.parse_args().folder)
