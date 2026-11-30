import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits

from analysis_common import EXPERTS, PAIRS, TASKS, arrays, load_predictions


def cheap_features(frame):
    columns = [f'E1_{task}_logit' for task in TASKS] + ['known_user', 'known_video']
    return frame[columns].to_numpy(dtype=np.float64)


def normalized_rank_correlation(predicted, observed):
    if np.ptp(predicted) == 0 or np.ptp(observed) == 0:
        return None
    return float(spearmanr(predicted, observed).statistic)


def timing(model, features):
    batch = features[:1024]
    for _ in range(10):
        model.predict(batch)
    durations = []
    for _ in range(60):
        started = time.perf_counter()
        model.predict(batch)
        durations.append((time.perf_counter() - started) * 1000)
    return float(np.median(durations))


def budget_evaluation(validation_scores, test_scores, test_gain, fraction):
    threshold = float(np.quantile(validation_scores, 1.0 - fraction))
    selected = test_scores >= threshold
    count = int(selected.sum())
    oracle = float(np.sort(np.maximum(test_gain, 0))[-count:].sum() / len(test_gain)) if count else 0.0
    realized = float(test_gain[selected].sum() / len(test_gain))
    return dict(validation_threshold=threshold, final_selected_fraction=count / len(test_gain),
                selected_positive_gain_fraction=float(np.mean(test_gain[selected] > 0)) if count else None,
                realized_bce_gain=realized, label_oracle_bce_gain_at_most_same_count=oracle,
                fraction_of_oracle_gain=realized / oracle if oracle else None,
                random_budget_expected_bce_gain=float(test_gain.mean()) * count / len(test_gain))


def score(seed, task, pair, train_x, val_x, test_x, train_gain, val_gain, test_gain, fraction, costs):
    first, second = pair
    model = HistGradientBoostingRegressor(max_iter=50, learning_rate=0.08, max_leaf_nodes=7,
                                          min_samples_leaf=300, l2_regularization=1.0, early_stopping=False)
    model.fit(train_x, train_gain)
    val_prediction, test_prediction = model.predict(val_x), model.predict(test_x)
    budget = budget_evaluation(val_prediction, test_prediction, test_gain, fraction)
    task_index = TASKS.index(task)
    val_uncertainty, test_uncertainty = -np.abs(val_x[:, task_index]), -np.abs(test_x[:, task_index])
    uncertainty_budget = budget_evaluation(val_uncertainty, test_uncertainty, test_gain, fraction)
    validation_realized = float(val_gain[val_prediction >= budget['validation_threshold']].sum() / len(val_gain))
    constant = float(train_gain.mean())
    controller_cost = timing(model, test_x)
    result = dict(seed=seed, task=task, comparison=f'{EXPERTS[second]} minus {EXPERTS[first]}',
                  spearman=normalized_rank_correlation(test_prediction, test_gain),
                  uncertainty_spearman=normalized_rank_correlation(test_uncertainty, test_gain),
                  test_rmse=float(np.sqrt(np.mean((test_prediction - test_gain) ** 2))),
                  constant_test_rmse=float(np.sqrt(np.mean((constant - test_gain) ** 2))),
                  validation_realized_mean_gain=validation_realized, controller_cpu_ms_per_1024=controller_cost,
                  **budget, **{f'uncertainty_{key}': value for key, value in uncertainty_budget.items()})
    if first == 0:
        result['estimated_expert_forward_us'] = costs[0] + result['final_selected_fraction'] * costs[second]
    return result


def main(folder, config):
    settings = yaml.safe_load(config.read_text())
    fraction = settings['controller']['validation_upgrade_fraction']
    manifest = json.loads((folder / 'prediction_manifest.json').read_text())
    frame = load_predictions(folder, cheap_features=True)
    results = []
    with threadpool_limits(limits=4):
        for seed, block in frame.groupby('seed'):
            splits = [block.loc[block.role == role] for role in
                      ('controller_train', 'controller_validation', 'final_test')]
            train_x, val_x, test_x = [cheap_features(split) for split in splits]
            train, validation, test = [arrays(split)[2] for split in splits]
            costs = [manifest['seeds'][str(seed)]['experts'][expert]['forward_us_per_example'] for expert in EXPERTS]
            for index, task in enumerate(TASKS):
                for first, second in PAIRS:
                    gains = [loss[:, index, first] - loss[:, index, second] for loss in (train, validation, test)]
                    results.append(score(seed, task, (first, second), train_x, val_x, test_x, *gains, fraction, costs))
            print(f'Seed {seed}: offline gain prediction complete.', flush=True)
    pd.DataFrame(results).to_csv(folder / 'gain_predictability.csv', index=False)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--folder', type=Path, default=Path('results'))
    parser.add_argument('--config', type=Path, default=Path('configs/experiment.yaml'))
    args = parser.parse_args()
    main(args.folder, args.config)
