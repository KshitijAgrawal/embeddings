"""Paired user-cluster bootstrap for pooled and within-user ranking."""

import numpy as np
from scipy.stats import rankdata

from prepare_data import TASKS


POLICIES = ('always_heavy', 'wider_shared_0.40', 'direct59_0.40')
PAIRS = ((1, 0), (2, 0), (1, 2))


def pooled_auc(weights, membership, positive, scores):
    """Compute weighted pair concordance, including half credit for ties."""
    positive_scores = scores[positive]
    negative_order = np.flatnonzero(~positive)
    negative_order = negative_order[np.argsort(scores[negative_order], kind='stable')]
    negative_scores = scores[negative_order]
    left = np.searchsorted(negative_scores, positive_scores, side='left')
    right = np.searchsorted(negative_scores, positive_scores, side='right')
    positive_users = membership[positive]
    negative_users = membership[negative_order]
    estimates = []
    for block in np.array_split(weights, (len(weights) + 15) // 16):
        positives = block[:, positive_users]
        negatives = np.pad(block[:, negative_users].cumsum(axis=1), ((0, 0), (1, 0)))
        numerator = np.sum(positives * (negatives[:, left] + negatives[:, right]), axis=1)
        estimates.extend(numerator / (2 * positives.sum(axis=1) * negatives[:, -1]))
    return np.asarray(estimates)


def ranking_intervals(users, labels, logits_by_seed, draws, seed):
    _, membership = np.unique(users, return_inverse=True)
    user_count = int(membership.max()) + 1
    order = np.argsort(membership, kind='stable')
    groups = np.split(order, np.flatnonzero(np.diff(membership[order])) + 1)
    # Row zero is the original cohort. Every following row is a shared user draw.
    weights = np.empty((draws + 1, user_count), dtype=np.int16)
    weights[0] = 1
    rng = np.random.default_rng(seed)
    for row in weights[1:]:
        row[:] = np.bincount(rng.integers(user_count, size=user_count), minlength=user_count)

    rows = []
    for index, task in enumerate(TASKS):
        positive = labels[:, index] == 1
        scores = np.stack([run[name][:, index] for run in logits_by_seed for name in POLICIES], axis=1)
        weighted_auc = np.zeros((user_count, scores.shape[1]))
        eligible_counts = np.zeros(user_count, dtype=np.int64)
        for group in groups:
            mask = positive[group]
            n_pos = int(mask.sum())
            n_neg = len(group) - n_pos
            if n_pos and n_neg:
                ranks = rankdata(scores[group], axis=0)
                auc = (ranks[mask].sum(axis=0) - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)
                user = membership[group[0]]
                eligible_counts[user] = len(group)
                weighted_auc[user] = len(group) * auc

        gauc = (weights @ weighted_auc) / (weights @ eligible_counts)[:, None]
        auc = np.column_stack([pooled_auc(weights, membership, positive, values) for values in scores.T])
        for metric, matrix in (('auc', auc), ('gauc', gauc)):
            means = matrix.reshape(len(weights), len(logits_by_seed), len(POLICIES)).mean(axis=1)
            for first, second in PAIRS:
                deltas = means[:, first] - means[:, second]
                lower, upper = np.quantile(deltas[1:], [.025, .975])
                rows.append(dict(policy=POLICIES[first], baseline=POLICIES[second], task=task, metric=metric,
                                 delta=deltas[0], ci95_low=lower, ci95_high=upper, draws=draws))
        print(f'Computed paired AUC and GAUC intervals for {task}.', flush=True)
    return rows
