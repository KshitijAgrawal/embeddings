import argparse
import json
import statistics
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd


POLICIES = {
    'E1': ('Always E1', 'o', '#667788'),
    'E3': ('Always E3', 'o', '#884466'),
    'cascade': ('E1-first cascade', 'D', '#cc7722'),
    'original_simple_dispatch': ('Original direct cutoff', 's', '#8899bb'),
    'retuned_11': ('Retuned 11', '^', '#aa8844'),
    'task_11': ('Task 11', '^', '#558877'),
    'embedding_59': ('Embedding 59', '*', '#136b76'),
}


def plot(points, folder):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.2), layout='constrained')
    for axis, cohort, title in zip(axes, ('standard_reused','random_new'),
                                   ('Reused standard','Previously unscored randomized'), strict=True):
        policies = {point['policy']: point for point in points if point['cohort'] == cohort}
        e3 = policies['E3']
        axis.axhline(e3['macro_bce'], color='#aaaaaa', linewidth=1)
        axis.axvline(e3['cpu_batch1024_p50_us'] / 1000, color='#aaaaaa', linewidth=1)
        for name, (label, marker, color) in POLICIES.items():
            point = policies[name]
            axis.scatter(point['cpu_batch1024_p50_us'] / 1000, point['macro_bce'], label=label,
                         marker=marker, color=color, s=145 if name == 'embedding_59' else 68, zorder=3)
        axis.set(title=title, xlabel='CPU p50 per 1,024 requests (ms)', ylabel='Macro BCE (lower is better)')
        axis.grid(alpha=.2)
    axes[1].legend(frameon=False, fontsize=8, loc='lower left')
    fig.suptitle('Experiment 007 — Direct routing quality and CPU latency')
    fig.savefig(folder / 'latency_bce.png', dpi=165)


def followups(folder, fraction):
    samples = json.loads((folder / 'matched_upgrade_timing.json').read_text())
    timing = pd.DataFrame([dict(cohort=row['cohort'], stage=stage, **metrics)
                           for row in samples for stage, metrics in row['timing'].items()])
    timing = timing.groupby(['cohort', 'stage'], as_index=False).median().to_dict('records')
    raw = pd.read_csv(folder / 'upgrade_breakdown.csv')
    breakdown = raw.drop(columns='seed').groupby(['cohort','policy'], as_index=False).mean().to_dict('records')
    decomposition = []
    for (cohort, seed), records in raw.groupby(['cohort','seed']):
        by_policy = records.set_index('policy')
        old, new = (by_policy.loc[kind] for kind in ('original','embedding_59'))
        probability = (new.win_fraction - old.win_fraction) * (new.mean_win_bce + old.mean_win_bce) / 2
        probability -= (new.harm_fraction - old.harm_fraction) * (new.mean_harm_bce + old.mean_harm_bce) / 2
        total = (new.win_fraction * new.mean_win_bce - new.harm_fraction * new.mean_harm_bce
                 - old.win_fraction * old.mean_win_bce + old.harm_fraction * old.mean_harm_bce)
        decomposition.append(dict(cohort=cohort, change_from_win_harm_rates=float(probability * fraction),
                                  change_from_win_harm_sizes=float((total - probability) * fraction)))
    terms = pd.DataFrame(decomposition).groupby('cohort', as_index=False).mean().to_dict('records')
    return dict(matched_upgrade_timing=timing, matched_budget_upgrade_breakdown=breakdown,
                descriptive_upgrade_gain_decomposition=terms)


def main(folder):
    data = json.loads((folder / 'summary.json').read_text())
    quality = pd.DataFrame(data['quality'])
    times = pd.DataFrame(data['timings'])
    winners = {row['seed']: row['best']['name'] for row in data['chosen']}
    rows = []
    for (cohort, policy), records in quality.groupby(['cohort', 'policy']):
        chosen = times.seed.map(winners) if policy == 'selected_on_validation' else policy
        times_for_policy = times[(times.cohort == cohort) & (times.policy == chosen)]
        tasks = pd.DataFrame([task for example in records.tasks for task in example]).groupby(
            'task', as_index=False).mean().to_dict('records')
        point = dict(cohort=cohort, policy=policy, macro_bce=records.macro_bce.mean(),
                     attention_fraction=records.attention_fraction.mean(), tasks=tasks)
        for size in (1, 1024):
            elapsed = times_for_policy[times_for_policy.batch_size == size]
            point[f'cpu_batch{size}_p50_us'] = statistics.median(elapsed.p50_us)
            point[f'cpu_batch{size}_p95_us'] = statistics.median(elapsed.p95_us)
        for item in data['paired']:
            if (item['cohort'], item['policy']) == (cohort, policy):
                point[f'delta_vs_{item["reference"]}_ci95'] = item['ci95_diff']
        rows.append(point)
    for row in rows:
        e3 = next(point for point in rows if point['cohort'] == row['cohort'] and point['policy'] == 'E3')
        original = next(point for point in rows if point['cohort'] == row['cohort'] and point['policy'] == 'original_simple_dispatch')
        like = next(task for task in row['tasks'] if task['task'] == 'is_like')
        e3_like = next(task for task in e3['tasks'] if task['task'] == 'is_like')
        row['cpu_fraction_of_E3'] = row['cpu_batch1024_p50_us'] / e3['cpu_batch1024_p50_us']
        row['bce_delta_vs_E3'] = row['macro_bce'] - e3['macro_bce']
        row['bce_delta_vs_original'] = row['macro_bce'] - original['macro_bce']
        row['like_guardrails_pass'] = bool(like['bce'] <= e3_like['bce'] + .001 and
                                          like['average_precision'] >= e3_like['average_precision'] - .005)
    matched = pd.DataFrame(data['matched']).drop(columns='seed').groupby(['cohort', 'policy'], as_index=False).mean()
    result = dict(fixed_upgrade_rate=data['fixed_budget'], operating_points=rows,
                  matched_call_comparison=matched.to_dict('records'), **followups(folder, data['fixed_budget']))
    (folder / 'scorecard.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    plot(rows, folder)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--folder', default=Path('results'), type=Path)
    main(parser.parse_args().folder)
