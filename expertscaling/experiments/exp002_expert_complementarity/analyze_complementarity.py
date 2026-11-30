import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from analysis_common import EXPERTS, PAIRS, TASKS, arrays, load_predictions


def compare(first, second):
    gain = first - second
    count = len(gain)
    extreme_count = max(1, int(np.ceil(count * 0.10)))
    worst_first = np.argsort(first, kind='stable')[-extreme_count:]
    worst_second = np.argsort(second, kind='stable')[-extreme_count:]
    shared = len(np.intersect1d(worst_first, worst_second, assume_unique=True))
    quantiles = np.quantile(gain, [0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99])
    upside = np.maximum(gain, 0)
    positive_total = upside.sum()
    return dict(
        examples=count, first_bce=float(first.mean()), second_bce=float(second.mean()),
        win_rate=float(np.mean(gain > 1e-8)), tie_rate=float(np.mean(np.abs(gain) <= 1e-8)),
        harm_rate=float(np.mean(gain < -1e-8)), mean_gain=float(gain.mean()),
        average_gain_on_wins=float(gain[gain > 1e-8].mean()) if np.any(gain > 1e-8) else 0.0,
        average_harm_on_losses=float(-gain[gain < -1e-8].mean()) if np.any(gain < -1e-8) else 0.0,
        positive_gain_share_top_decile=float(np.sort(upside)[-extreme_count:].sum() / positive_total) if positive_total else 0.0,
        worst_decile_jaccard=shared / (2 * extreme_count - shared),
        **dict(zip(('p01', 'p05', 'p25', 'p50', 'p75', 'p95', 'p99'), map(float, quantiles))),
    )


def main(folder):
    frame = load_predictions(folder, {'final_test'})
    output = []
    distributions = {task: [] for task in (*TASKS, 'like_positive')}
    for seed, records in frame.groupby('seed'):
        labels, _, losses = arrays(records)
        for task_index, task in enumerate(TASKS):
            masks = {'all': np.ones(len(records), dtype=bool)}
            if task == 'is_like':
                masks.update(positive=labels[:, task_index] == 1, negative=labels[:, task_index] == 0)
            for cohort, mask in masks.items():
                for first, second in PAIRS:
                    output.append(dict(seed=seed, task=task, cohort=cohort,
                                       comparison=f'{EXPERTS[second]} minus {EXPERTS[first]}',
                                       **compare(losses[mask, task_index, first], losses[mask, task_index, second])))
            gain = losses[:, task_index, 1] - losses[:, task_index, 2]
            distributions[task].append(gain)
            if task == 'is_like':
                distributions['like_positive'].append(gain[masks['positive']])
    table = pd.DataFrame(output)
    table.to_csv(folder / 'expert_pairwise_metrics.csv', index=False)
    ranks = np.linspace(0.01, 0.99, 99)
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 7), layout='constrained')
    for axis, (key, samples) in zip(axes.flat, distributions.items(), strict=True):
        quantiles = np.array([np.quantile(sample, ranks) for sample in samples])
        axis.axhline(0, color='#777777', linewidth=1)
        axis.fill_between(ranks * 100, quantiles.min(0), quantiles.max(0), color='#1b7d86', alpha=0.2, label='Seed range')
        axis.plot(ranks * 100, quantiles.mean(0), color='#125d65', label='Mean across seeds')
        axis.set(title={'is_click': 'Click', 'is_like': 'Like · all', 'long_view': 'Long view',
                        'like_positive': 'Like · positive examples'}[key],
                 xlabel='Percentile of examples', ylabel='Pooling BCE − attention BCE')
        axis.grid(alpha=0.2)
    axes[0, 0].legend(frameon=False)
    fig.suptitle('Where attention changes loss on the final test cohort', fontsize=14)
    fig.savefig(folder / 'loss_gain_distribution.png', dpi=170)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--folder', type=Path, default=Path('results'))
    main(parser.parse_args().folder)
