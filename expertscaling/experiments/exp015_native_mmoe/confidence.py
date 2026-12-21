"""Paired uncertainty for the frozen Exp015 test policies."""

import json
from statistics import mean

import numpy as np
from scipy.stats import rankdata

from expert_bank import TASKS


ON_DEMAND = 'native_sparse_history_on_demand'
CASCADE = 'wider_shared_0.40'
DIRECT = 'direct59_0.40'
RANKING_PAIRS = ((ON_DEMAND, CASCADE), (ON_DEMAND, DIRECT))
BCE_PAIRS = (*RANKING_PAIRS, ('native_dense_history_always', 'always_heavy'),
             ('native_sparse_history_always', 'always_heavy'))


def paired_ranking(users, labels, by_seed, draws, seed, pooled_auc):
    """Use the same sampled users for each model, task, and training seed."""
    _, membership = np.unique(users, return_inverse=True)
    n_users = int(membership.max()) + 1
    ordered = np.argsort(membership, kind='stable')
    groups = np.split(ordered, np.flatnonzero(np.diff(membership[ordered])) + 1)
    names = tuple(dict.fromkeys(name for pair in RANKING_PAIRS for name in pair))
    weights = np.empty((draws + 1, n_users), dtype=np.int16)
    weights[0] = 1
    rng = np.random.default_rng(seed)
    for row in weights[1:]:
        row[:] = np.bincount(rng.integers(n_users, size=n_users), minlength=n_users)
    rows = []
    for index, task in enumerate(TASKS):
        positive = labels[:, index] == 1
        scores = np.column_stack([run[name][:, index] for run in by_seed for name in names])
        weighted_auc = np.zeros((n_users, scores.shape[1]))
        counts = np.zeros(n_users, dtype=np.int64)
        for group in groups:
            mask = positive[group]
            n_pos = int(mask.sum())
            n_neg = len(group) - n_pos
            if n_pos and n_neg:
                ranks = rankdata(scores[group], axis=0)
                auc = (ranks[mask].sum(axis=0) - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)
                user = membership[group[0]]
                counts[user] = len(group)
                weighted_auc[user] = len(group) * auc
        auc = np.column_stack([pooled_auc(weights, membership, positive, values) for values in scores.T])
        gauc = (weights @ weighted_auc) / (weights @ counts)[:, None]
        for metric, matrix in (('auc', auc), ('gauc', gauc)):
            estimates = matrix.reshape(len(weights), len(by_seed), len(names)).mean(axis=1)
            for policy, baseline in RANKING_PAIRS:
                difference = estimates[:, names.index(policy)] - estimates[:, names.index(baseline)]
                lo, hi = np.quantile(difference[1:], [.025, .975])
                rows.append(dict(policy=policy, baseline=baseline, task=task, metric=metric,
                                 delta=difference[0], ci95_low=lo, ci95_high=hi, draws=draws))
        print(f'Completed paired AUC/GAUC intervals for {task}.', flush=True)
    return rows


def write_confidence(args, raw, labels, seed_logits, persisted_scores, manifest):
    from bootstrap_bce import bootstrap, ranking_scores
    from ranking_intervals import pooled_auc
    from reporting import write_csv

    users = raw[:, 0]
    by_seed = []
    losses = []
    for seed, logits in seed_logits.items():
        scores = persisted_scores[seed]
        by_seed.extend(dict(seed=seed, **row) for row in ranking_scores(users, labels, logits))
        seed_losses = {}
        for policy, values in logits.items():
            values = values.astype(np.float64)
            loss = np.logaddexp(0., values) - labels * values
            seed_losses[policy] = loss
            expected = [scores[policy]['task_bce'][task] for task in TASKS]
            np.testing.assert_allclose(loss.mean(axis=0), expected, atol=1e-9, rtol=0)
        losses.append(np.stack([seed_losses[policy] - seed_losses[baseline] for policy, baseline in BCE_PAIRS], axis=1))
    grouped = {}
    for row in by_seed:
        expected = persisted_scores[row['seed']][row['policy']]['task_auc'][row['task']]
        np.testing.assert_allclose(row['auc'], expected, atol=1e-9, rtol=0)
        grouped.setdefault((row['policy'], row['task']), []).append(row)
    ranking = [dict(policy=policy, task=task, seeds=len(group),
                    auc=mean(row['auc'] for row in group), gauc=mean(row['gauc'] for row in group),
                    eligible_users=group[0]['eligible_users'], eligible_requests=group[0]['eligible_requests'])
               for (policy, task), group in grouped.items()]
    write_csv(args.output / 'ranking_per_seed.csv', by_seed)
    write_csv(args.output / 'ranking_summary.csv', ranking)
    print('Reproduced archived per-task BCE and AUC for every replayed policy.', flush=True)

    delta = np.mean(losses, axis=0)
    delta = np.concatenate((delta.mean(axis=2, keepdims=True), delta), axis=2)
    n_users, bounds = bootstrap(users, delta, args.bce_draws, args.bootstrap_seed)
    bce_rows = []
    for index, (policy, baseline) in enumerate(BCE_PAIRS):
        for task, effect, (lo, hi) in zip(('macro', *TASKS), delta[:, index].mean(axis=0),
                                          bounds[:, index].T, strict=True):
            bce_rows.append(dict(policy=policy, baseline=baseline, task=task, metric='bce', delta=effect,
                                 ci95_low=lo, ci95_high=hi, draws=args.bce_draws))
    write_csv(args.output / 'paired_bce_intervals.csv', bce_rows)

    rank_rows = paired_ranking(users, labels, list(seed_logits.values()), args.ranking_draws,
                               args.bootstrap_seed, pooled_auc)
    means = {(row['policy'], row['task']): row for row in ranking}
    for row in rank_rows:
        task, metric = row['task'], row['metric']
        expected = means[row['policy'], task][metric] - means[row['baseline'], task][metric]
        np.testing.assert_allclose(row['delta'], expected, atol=1e-12, rtol=0)
    write_csv(args.output / 'paired_ranking_intervals.csv', rank_rows)
    report = dict(requests=len(raw), users=n_users, model_seeds=list(seed_logits), bootstrap_seed=args.bootstrap_seed,
                  bce_draws=args.bce_draws, ranking_draws=args.ranking_draws,
                  test_sha256=manifest['splits']['test']['sha256'],
                  bce_intervals=bce_rows, ranking_intervals=rank_rows)
    (args.output / 'confidence_report.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n',
                                                        encoding='utf-8')
