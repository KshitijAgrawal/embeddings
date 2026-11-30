import argparse
import itertools
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

from analysis_common import EXPERTS, TASKS, arrays, load_predictions, metrics


def record(seed, scope, policy, penalty, choices, labels, logits, losses, costs):
    selected_logits = np.take_along_axis(logits, choices[..., None], axis=-1).squeeze(-1)
    selected_losses = np.take_along_axis(losses, choices[..., None], axis=-1).squeeze(-1)
    executed = np.column_stack([(choices == expert).any(axis=1) for expert in range(len(EXPERTS))])
    by_task = [metrics(labels[:, index], selected_logits[:, index], selected_losses[:, index])
               for index in range(labels.shape[1])]
    summary = {key: float(np.mean([task[key] for task in by_task])) for key in by_task[0]}
    if scope == 'shared':
        summary.update({f'{task}_{key}': value for task, stats in zip(TASKS, by_task, strict=True)
                        for key, value in stats.items()})
    return dict(seed=seed, scope=scope, policy=policy, penalty=penalty,
                estimated_forward_us=float((executed @ costs).mean()),
                **{f'{expert}_execution_fraction': float(executed[:, index].mean())
                   for index, expert in enumerate(EXPERTS)},
                **summary)


def evaluate_seed(seed, labels, logits, losses, costs, penalties):
    entries = []
    for index, task in enumerate(TASKS):
        block = tuple(array[:, index:index + 1] for array in (labels, logits, losses))
        for expert, name in enumerate(EXPERTS):
            choices = np.full((len(labels), 1), expert, dtype=np.int64)
            entries.append(record(seed, task, name, None, choices, *block, costs))
        for penalty in penalties:
            choices = (block[2] + penalty * costs).argmin(axis=-1)
            entries.append(record(seed, task, 'oracle', penalty, choices, *block, costs))
    assignments = np.array(list(itertools.product(range(len(EXPERTS)), repeat=len(TASKS))))
    execution_costs = np.array([costs[np.unique(assignment)].sum() for assignment in assignments])
    task_indices = np.arange(len(TASKS))
    assignment_losses = np.column_stack([losses[:, task_indices, assignment].mean(axis=1)
                                         for assignment in assignments])
    for expert, name in enumerate(EXPERTS):
        choices = np.full(labels.shape, expert, dtype=np.int64)
        entries.append(record(seed, 'shared', name, None, choices, labels, logits, losses, costs))
    for penalty in penalties:
        chosen = (assignment_losses + penalty * execution_costs).argmin(axis=1)
        entries.append(record(seed, 'shared', 'oracle', penalty, assignments[chosen], labels, logits, losses, costs))
    return entries


def plot(table, folder):
    fig, axes = plt.subplots(4, 3, figsize=(12.5, 11), layout='constrained')
    keys = {'is_click': 'Click', 'is_like': 'Like', 'long_view': 'Long view', 'shared': 'Shared · macro mean'}
    colors = dict(E1='#1b699b', E2='#ab641a', E3='#7e438b')
    for index, (scope, label) in enumerate(keys.items()):
        data = table.loc[table.scope == scope]
        curve = data.loc[data.policy == 'oracle'].groupby('penalty').mean(numeric_only=True).sort_values('estimated_forward_us')
        fixed = data.loc[data.policy != 'oracle'].groupby('policy').mean(numeric_only=True)
        for axis, (metric, title) in zip(axes[index], [('bce', 'BCE'), ('auc', 'ROC-AUC'),
                                                       ('average_precision', 'Average precision')], strict=True):
            axis.plot(curve.estimated_forward_us, curve[metric], color='#126c66', linewidth=1.8, label='Label-aware oracle')
            for expert, point in fixed.iterrows():
                axis.scatter(point.estimated_forward_us, point[metric], label=expert, color=colors[expert], s=26)
            axis.set(title=f'{label} · {title}', ylabel=title)
            axis.grid(alpha=0.18)
            if index == len(keys) - 1:
                axis.set_xlabel('Estimated forward µs / interaction')
    axes[0, 0].legend(frameon=False, fontsize=8)
    fig.suptitle('Label-aware quality–compute oracle on the final test cohort', fontsize=15)
    fig.savefig(folder / 'oracle_frontier.png', dpi=155)


def main(folder, config):
    settings = yaml.safe_load(config.read_text())['oracle']
    penalties = np.r_[0.0, np.geomspace(settings['penalty_min'], settings['penalty_max'], settings['penalty_points'])]
    manifest = json.loads((folder / 'prediction_manifest.json').read_text())
    frame = load_predictions(folder, {'final_test'})
    rows = []
    for seed, data in frame.groupby('seed'):
        costs = np.array([manifest['seeds'][str(seed)]['experts'][expert]['forward_us_per_example'] for expert in EXPERTS])
        rows.extend(evaluate_seed(int(seed), *arrays(data), costs, penalties))
        print(f'Seed {seed}: oracle sweep complete.', flush=True)
    table = pd.DataFrame(rows)
    table.to_csv(folder / 'oracle_frontier.csv', index=False)
    plot(table, folder)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--folder', type=Path, default=Path('results'))
    parser.add_argument('--config', type=Path, default=Path('configs/experiment.yaml'))
    args = parser.parse_args()
    main(args.folder, args.config)
