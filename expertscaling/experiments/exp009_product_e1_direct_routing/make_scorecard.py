import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd


POLICIES = {
    'E1': ('Always product E1', '#667788', 'o'),
    'E3': ('Always E3', '#884466', 'o'),
    'cascade_5': ('Product E1 cascade', '#cc7722', 'D'),
    'direct_11': ('Direct 11 (no embeddings)', '#999199', '^'),
    'direct_original_embeddings': ('Embedding 59 (original E1)', '#558877', 's'),
    'direct_product_embeddings': ('Embedding 59 (product E1)', '#136b76', '*'),
}

FIXED_CALLS = {'standard_reused': 11818, 'random_new': 12000}
SEEDS = (42, 43, 44)
RANKING_METRICS = ['macro_bce', 'calls', 'precision', 'recall', 'gain', 'recovered']


def aligned_comparison(data, previous, previous_results):
    if data['fixed_budget'] != previous['fixed_budget'] or data['fixed_budget'] != .2:
        raise ValueError('Both experiments must use a 20% E3-call budget.')
    cohort_keys = pd.MultiIndex.from_product([SEEDS, FIXED_CALLS], names=['seed', 'cohort'])
    for policy in ('E1', 'E3'):
        for summary in (previous, data):
            rows = pd.DataFrame(summary['quality']).query('policy == @policy')
            if not rows.set_index(['seed', 'cohort']).index.sort_values().equals(cohort_keys.sort_values()):
                raise ValueError(f'Missing or duplicate seed/cohort baseline for {policy}.')
    e3 = [pd.DataFrame(summary['quality']).query('policy == "E3"')
          .set_index(['seed', 'cohort'])['macro_bce'].reindex(cohort_keys) for summary in (previous, data)]
    if not (e3[0] - e3[1]).abs().le(1e-8).all():
        raise ValueError('The E3 reference values differ across experiments.')

    ablation = pd.read_csv(previous_results / 'embedding_ablation.csv')
    prior_direct = ablation.loc[ablation['like_weight'] == 1].copy()
    prior_direct['policy'] = prior_direct['policy'].map(
        {'task_11': 'direct_11', 'embedding_59': 'direct_original_embeddings'})
    prior_cascade = pd.DataFrame(previous['matched']).query('policy == "cascade_score"').copy()
    prior_cascade['policy'] = 'cascade_5'
    prior = pd.concat([prior_direct, prior_cascade], ignore_index=True)
    prior_e1 = pd.DataFrame(previous['quality']).query('policy == "E1"')[['seed', 'cohort', 'macro_bce']]
    prior = prior.merge(prior_e1, on=['seed', 'cohort'], validate='many_to_one')
    prior['macro_bce'] -= prior['gain']
    current = pd.DataFrame(data['matched']).query('rule == "equal_tasks"')
    for rows, policies in (
        (prior, ('direct_11', 'direct_original_embeddings', 'cascade_5')),
        (current, ('direct_11', 'direct_original_embeddings', 'direct_product_embeddings', 'cascade_5')),
    ):
        keys = pd.MultiIndex.from_product([SEEDS, FIXED_CALLS, policies], names=['seed', 'cohort', 'policy'])
        if not rows.set_index(keys.names).index.sort_values().equals(keys.sort_values()):
            raise ValueError('Missing or duplicate aligned routing results.')
        if not rows['calls'].eq(rows['cohort'].map(FIXED_CALLS)).all():
            raise ValueError('Unexpected E3-call count in aligned routing results.')

    combined = pd.concat([prior.assign(experiment='exp007'), current.assign(experiment='exp009')])
    group_columns = ['experiment', 'cohort', 'policy']
    return combined.groupby(group_columns, as_index=False)[RANKING_METRICS].mean().astype({'calls': int})


def attach_fixed_budget_latency(aligned, path):
    timings = pd.read_csv(path)
    keys = ['experiment', 'cohort', 'policy']
    baseline_e1 = pd.MultiIndex.from_product(
        [['exp007', 'exp009'], FIXED_CALLS, ['E1']], names=keys)
    baseline_e3 = pd.MultiIndex.from_product([['shared'], FIXED_CALLS, ['E3']], names=keys)
    routes = aligned.set_index(keys).index.append(baseline_e1).append(baseline_e3)
    medians = timings.groupby(keys + ['batch_size'])[['p50_us', 'p95_us']].median()
    for size in (1, 1024):
        samples = timings[timings['batch_size'] == size]
        for seed in SEEDS:
            index = samples[samples['seed'] == seed].set_index(keys).index
            if not index.sort_values().equals(routes.sort_values()):
                raise ValueError(f'Missing or duplicate fixed-budget timing for seed {seed}, batch {size}.')
    latency = medians.unstack('batch_size').div(1000)
    latency.columns = [f'batch{size}_{metric.removesuffix("_us")}_ms' for metric, size in latency.columns]
    return aligned.merge(latency, on=keys, validate='one_to_one'), latency.reset_index()


def plot(points, folder):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.4), layout='constrained')
    for axis, cohort, title in zip(axes, ('standard_reused', 'random_new'),
                                   ('Reused standard', 'Matched randomized rerun'), strict=True):
        rows = {row['policy']: row for row in points if row['cohort'] == cohort}
        baseline = rows['E3']
        axis.axhline(baseline['macro_bce'], color='#aaa', linewidth=1)
        axis.axvline(baseline['batch1024_p50_us'] / 1000, color='#aaa', linewidth=1)
        for name, (label, color, marker) in POLICIES.items():
            row = rows[name]
            axis.scatter(row['batch1024_p50_us'] / 1000, row['macro_bce'], color=color, label=label,
                         marker=marker, s=145 if name == 'direct_product_embeddings' else 62, zorder=3)
        axis.set(title=title, xlabel='CPU p50 per 1,024 requests (ms)', ylabel='Macro BCE (lower is better)')
        axis.grid(alpha=.2)
    axes[1].legend(frameon=False, fontsize=8, loc='best')
    fig.suptitle('Experiment 009 — Direct and E1-first routing with product E1')
    fig.savefig(folder / 'latency_bce.png', dpi=165)


def main(folder, exp007):
    data = json.loads((folder / 'summary.json').read_text())
    previous_results = exp007 / 'results'
    previous = json.loads((previous_results / 'summary.json').read_text())
    if (data['fresh_fingerprint'], data['fresh_rows']) != (previous['fresh_fingerprint'], previous['fresh_rows']):
        raise ValueError('The randomized cohorts do not match.')
    aligned = aligned_comparison(data, previous, previous_results)
    latency_path = folder / 'aligned_20pct_cpu.csv'
    fixed_latency = None
    if latency_path.is_file():
        aligned, fixed_latency = attach_fixed_budget_latency(aligned, latency_path)
    quality = pd.DataFrame(data['quality'])
    timings = pd.DataFrame(data['timings'])
    matched = pd.DataFrame(data['matched']).drop(columns='seed').groupby(
        ['cohort', 'policy', 'rule'], as_index=False).mean().to_dict('records')
    points = []
    for (cohort, policy), samples in quality.groupby(['cohort','policy']):
        measures = timings[(timings.cohort == cohort) & (timings.policy == policy) & (timings.stage == 'full')]
        row = dict(cohort=cohort, policy=policy, macro_bce=samples.macro_bce.mean(),
                   attention_fraction=samples.attention_fraction.mean(), e1_fraction=samples.e1_fraction.mean())
        for size in (1,1024):
            for metric in ('p50_us','p95_us'):
                row[f'batch{size}_{metric}'] = float(measures.loc[measures.batch_size == size, metric].median())
        row['tasks'] = pd.DataFrame([task for sample in samples.tasks for task in sample]).groupby(
            'task', as_index=False).mean().to_dict('records')
        for interval in data['paired_intervals']:
            if (interval['cohort'], interval['policy']) == (cohort, policy):
                row[f'delta_vs_{interval["reference"]}_ci95'] = interval['ci95_diff']
        points.append(row)
    for row in points:
        e3 = next(point for point in points if point['policy'] == 'E3' and point['cohort'] == row['cohort'])
        e3_like = next(task for task in e3['tasks'] if task['task'] == 'is_like')
        like = next(task for task in row['tasks'] if task['task'] == 'is_like')
        row['p50_fraction_of_E3'] = row['batch1024_p50_us'] / e3['batch1024_p50_us']
        row['like_guardrails_pass'] = like['bce'] <= e3_like['bce'] + .001 and like['average_precision'] >= e3_like['average_precision'] - .005
    examples007 = aligned.query('experiment == "exp007" and policy == "direct_original_embeddings"')[
        ['cohort', 'calls', 'precision', 'recovered', 'macro_bce']].to_dict('records')
    same = timings[timings.stage == 'same_upgrades'].groupby(
        ['cohort','policy'], as_index=False)[['p50_us','p95_us']].median().to_dict('records')
    score = dict(fresh_rows=data['fresh_rows'], fixed_budget=data['fixed_budget'], operating_points=points,
                 fixed_budget_results=matched, same_upgrades_latency=same, exp007_reference_at_same_call_count=examples007,
                 aligned_20pct_results=aligned.to_dict('records'))
    if fixed_latency is not None:
        score['aligned_20pct_latency'] = fixed_latency.to_dict('records')
    aligned.to_csv(folder / 'aligned_20pct_exp007_exp009.csv', index=False)
    (folder / 'scorecard.json').write_text(json.dumps(score, indent=2, allow_nan=False) + '\n')
    plot(points, folder)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--folder', type=Path, required=True)
    parser.add_argument('--exp007', type=Path, required=True)
    args = parser.parse_args()
    main(args.folder, args.exp007)
