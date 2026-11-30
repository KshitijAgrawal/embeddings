import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from analysis_common import EXPERTS, TASKS, write_json


def verify_matrix(folder, manifest):
    columns = ['seed', 'example_id', 'role', 'time_ms', *TASKS]
    columns += [f'{expert}_checkpoint' for expert in EXPERTS]
    for expert in EXPERTS:
        columns += [f'{expert}_{task}_{kind}' for task in TASKS for kind in ('logit', 'probability')]
    frame = pd.read_csv(folder / 'aligned_predictions.csv.gz', usecols=columns)
    reference = None
    for seed, source in manifest['seeds'].items():
        rows = frame.loc[frame.seed == int(seed)].reset_index(drop=True)
        if rows.example_id.duplicated().any() or not rows.time_ms.is_monotonic_increasing:
            raise ValueError('Duplicate or unsorted examples in prediction matrix.')
        keys = rows[['example_id', 'role', 'time_ms', *TASKS]]
        if reference is None:
            reference = keys
        else:
            pd.testing.assert_frame_equal(keys, reference)
        end = manifest['early_max_ms']
        for role, block in manifest['roles'].items():
            times = rows.loc[rows.role == role, 'time_ms']
            if len(times) != block['rows'] or times.min() != block['first_ms'] or times.max() != block['last_ms'] or times.min() <= end:
                raise ValueError('Prediction roles must be strictly chronological and disjoint.')
            end = times.max()
        audit = source['history_audit']
        if (audit['heldout_source_overlap'] or audit['history_source_max_ms'] >= audit['validation_start_ms']
                or audit['validation_start_ms'] >= rows.time_ms.min()):
            raise ValueError('Frozen history source overlaps the evaluation period.')
        for expert in EXPERTS:
            if not rows[f'{expert}_checkpoint'].eq(source['experts'][expert]['checkpoint_id']).all():
                raise ValueError('Prediction checkpoint ID mismatch.')
            for task in TASKS:
                logits = rows[f'{expert}_{task}_logit'].to_numpy()
                expected = np.exp(-np.logaddexp(0, -logits))
                np.testing.assert_allclose(rows[f'{expert}_{task}_probability'], expected, atol=1e-7, rtol=1e-6)
    return len(frame), int(reference.loc[reference.role == 'final_test', 'is_like'].sum())


def aggregate(frame, groups, measures):
    avg = frame.groupby(groups, as_index=False)[measures].mean()
    return json.loads(avg.to_json(orient='records', double_precision=12))


def main(folder):
    manifest = json.loads((folder / 'prediction_manifest.json').read_text())
    rows, positives = verify_matrix(folder, manifest)
    pairwise = pd.read_csv(folder / 'expert_pairwise_metrics.csv')
    oracle = pd.read_csv(folder / 'oracle_frontier.csv')
    if not all((np.diff(group.sort_values('penalty').estimated_forward_us) <= 1e-8).all()
               for _, group in oracle.loc[oracle.policy == 'oracle'].groupby(['seed', 'scope'])):
        raise ValueError('Oracle compute should be nonincreasing with the penalty.')
    reference = oracle.loc[oracle.policy != 'oracle'].copy()
    ceilings = oracle.loc[(oracle.policy == 'oracle') & oracle.penalty.isin([0.0, 0.01])]
    summary = dict(
        chronological_roles=manifest['roles'], rows_across_seeds=rows, final_like_positives=positives,
        excluded_later_rows=manifest['excluded_later_rows_at_or_before_early_max'],
        fixed_experts=aggregate(reference, ['scope', 'policy'], ['bce', 'auc', 'average_precision', 'estimated_forward_us']),
        oracle_points=aggregate(ceilings, ['scope', 'penalty'], ['bce', 'auc', 'average_precision', 'estimated_forward_us']),
        complementarity=aggregate(pairwise, ['task', 'cohort', 'comparison'],
                                  ['examples', 'win_rate', 'mean_gain', 'average_gain_on_wins',
                                   'average_harm_on_losses', 'worst_decile_jaccard', 'positive_gain_share_top_decile']),
    )
    predictor = folder / 'gain_predictability.csv'
    if predictor.is_file():
        summary['offline_gain_prediction'] = aggregate(
            pd.read_csv(predictor), ['task', 'comparison'],
            ['spearman', 'uncertainty_spearman', 'test_rmse', 'constant_test_rmse',
             'final_selected_fraction', 'realized_bce_gain', 'label_oracle_bce_gain_at_most_same_count',
             'fraction_of_oracle_gain', 'random_budget_expected_bce_gain', 'uncertainty_realized_bce_gain',
             'uncertainty_final_selected_fraction', 'uncertainty_fraction_of_oracle_gain',
             'controller_cpu_ms_per_1024', 'estimated_expert_forward_us'])
    write_json(folder / 'summary.json', summary)
    print(f'Verified {rows:,} seed-by-interaction rows, strict time roles, checkpoint IDs, scores, and oracle cost monotonicity.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--folder', type=Path, default=Path('results'))
    main(parser.parse_args().folder)
