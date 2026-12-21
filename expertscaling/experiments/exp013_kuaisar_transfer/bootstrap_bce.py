"""Rescore fixed KuaiSAR checkpoints and bootstrap paired BCE by user."""

import argparse
import hashlib
import json
import sys
from functools import partial
from pathlib import Path
from statistics import mean
from types import SimpleNamespace

import numpy as np
import torch
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits
from torch import nn

from prepare_data import TASKS
from ranking_intervals import POLICIES as RANKING_POLICIES, ranking_intervals
from run_transfer import load_cohorts, make_store


COMPARISONS = (
    ('wider_shared_0.40', 'always_heavy'),
    ('direct59_0.40', 'always_heavy'),
    ('wider_shared_0.40', 'smes_balanced_k4'),
    ('wider_shared_0.55', 'wider_shared_0.40'),
)


def bootstrap(users, differences, draws, seed):
    """Use one resampled user draw for every policy, task, and model seed."""
    _, membership = np.unique(users, return_inverse=True)
    counts = np.bincount(membership)
    sums = np.zeros((len(counts), *differences.shape[1:]), dtype=np.float64)
    np.add.at(sums, membership, differences)
    rng = np.random.default_rng(seed)
    estimates = []
    for start in range(0, draws, 16):
        indices = rng.integers(len(counts), size=(min(16, draws - start), len(counts)))
        totals = counts[indices].sum(axis=1)
        estimates.append(sums[indices].sum(axis=1) / totals[:, None, None])
    samples = np.concatenate(estimates)
    return len(counts), np.quantile(samples, [.025, .975], axis=0)


def ranking_scores(users, labels, logits):
    """Return pooled AUC and request-weighted AUC over eligible users."""
    policies = list(logits)
    predictions = np.stack([logits[name] for name in policies], axis=-1)
    order = np.argsort(users, kind='stable')
    users_sorted = users[order]
    groups = np.split(order, np.flatnonzero(users_sorted[1:] != users_sorted[:-1]) + 1)
    rows = []
    for index, task in enumerate(TASKS):
        weighted = np.zeros(len(policies))
        eligible_users = eligible_requests = 0
        for group in groups:
            positive = labels[group, index] == 1
            n_pos = int(positive.sum())
            n_neg = len(group) - n_pos
            if n_pos and n_neg:
                ranks = rankdata(predictions[group, index, :], axis=0)
                auc = (ranks[positive].sum(axis=0) - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)
                weighted += len(group) * auc
                eligible_users += 1
                eligible_requests += len(group)
        if not eligible_users:
            raise ValueError(f'No users with both outcomes for {task}.')
        for col, policy in enumerate(policies):
            rows.append(dict(policy=policy, task=task, auc=roc_auc_score(labels[:, index], predictions[:, index, col]),
                             gauc=weighted[col] / eligible_requests, eligible_users=eligible_users,
                             eligible_requests=eligible_requests))
    return rows


def run(args):
    sys.path[:0] = [str(args.repo / name) for name in
                    ('models', 'experiments/exp010_expert_heterogeneity', 'experiments/exp011_smes_fidelity')]
    from compact_e3_fusion import Fusion
    from compact_router_followup import RouterSuite
    from reporting import pieces, write_csv
    from runtime.baseline.models import BehavioralExpert
    from sparse_experts import MultiTaskExperts, Spec
    from summary_expert import SummaryExpert, summary_inputs
    from task_aware_upgrade import TaskAware

    report = json.loads((args.source / 'report.json').read_text(encoding='utf-8'))
    manifest = json.loads((args.cohorts / 'manifest.json').read_text(encoding='utf-8'))
    if manifest != report['cohort_manifest']:
        raise ValueError('Prepared cohorts do not match the benchmark report.')
    args.output.mkdir(parents=True, exist_ok=True)
    if any(args.output.iterdir()):
        raise ValueError('Choose a new or empty interval output directory.')

    all_differences, hashes, seed_rows, ranking_rows = [], {}, [], []
    ranking_logits = []
    torch.set_num_threads(report['threads'])
    with threadpool_limits(limits=report['threads']), torch.inference_mode():
        cohorts = load_cohorts(args.cohorts, manifest)
        store = make_store(cohorts, manifest)
        registry = SimpleNamespace(store=store)
        raw, labels, _ = cohorts['test']
        for original in report['runs']:
            seed = original['seed']
            models = {
                'compact': SummaryExpert(store.sizes),
                'heavy': BehavioralExpert(*store.sizes, store.event_videos, store.signals, pooling=False),
                'smes_k4': MultiTaskExperts(store.sizes, 8, 64, Spec('smes_k4', 4, 3, .02, True)),
                'wider_shared': nn.Sequential(nn.Linear(13, 42), nn.ReLU(), nn.Linear(42, 3)),
                'direct59': nn.Sequential(nn.Linear(59, 16), nn.ReLU(), nn.Linear(16, 3)),
            }
            for name, model in models.items():
                path = args.source / f'seed{seed}' / f'{name}.pt'
                with path.open('rb') as stream:
                    hashes[f'seed{seed}/{name}.pt'] = hashlib.file_digest(stream, 'sha256').hexdigest()
                model.load_state_dict(torch.load(path, map_location='cpu', weights_only=True))
                model.eval()

            fusion = Fusion.__new__(Fusion)
            fusion.registry, fusion.store = registry, store
            fusion.compact, fusion.e3 = models['compact'], models['heavy']
            calibration = original['calibration']
            weights = {key: torch.tensor(calibration[key], dtype=torch.float32)
                       for key in ('compact_calibrated', 'e3_calibrated')}
            wide, direct = TaskAware(fusion, weights), RouterSuite(fusion, weights)
            wide.heads['tiny13'], direct.heads['direct59'] = models['wider_shared'], models['direct59']
            smes_scale = torch.tensor(calibration['smes']['scale'], dtype=torch.float32)
            smes_offset = torch.tensor(calibration['smes']['intercept'], dtype=torch.float32)

            def smes_predict(batch):
                features = tuple(torch.from_numpy(x) for x in summary_inputs(registry, batch))
                return models['smes_k4'](*features) * smes_scale + smes_offset

            thresholds = {name: spec['threshold'] for name, spec in original['thresholds'].items()}
            policies = {
                'always_heavy': partial(fusion.predict, mode='e3_calibrated', weights=weights),
                'always_compact': partial(fusion.predict, mode='compact_calibrated', weights=weights),
                'smes_balanced_k4': smes_predict,
                'wider_shared_0.40': partial(wide.serve, policy='max_full', cutoff=thresholds['wider_shared_0.40']),
                'wider_shared_0.55': partial(wide.serve, policy='max_full', cutoff=thresholds['wider_shared_0.55']),
                'direct59_0.40': partial(direct.predict_policy, policy='direct59_macro', cutoff=thresholds['direct59_0.40']),
                'direct59_0.55': partial(direct.predict_policy, policy='direct59_macro', cutoff=thresholds['direct59_0.55']),
            }
            losses, policy_logits = {}, {}
            for policy, predict in policies.items():
                logits = torch.cat([predict(batch) for batch in pieces(raw)]).numpy().astype(np.float64)
                policy_logits[policy] = logits
                losses[policy] = np.logaddexp(0, logits) - labels * logits
                expected = [original['scores'][policy]['task_bce'][task] for task in TASKS]
                np.testing.assert_allclose(losses[policy].mean(axis=0), expected, atol=1e-8, rtol=0,
                                           err_msg=f'Seed {seed}, policy {policy}')
            for row in ranking_scores(raw[:, 0], labels, policy_logits):
                expected = original['scores'][row['policy']]['task_auc'][row['task']]
                np.testing.assert_allclose(row['auc'], expected, atol=1e-8, rtol=0)
                ranking_rows.append(dict(seed=seed, **row))
            ranking_logits.append({name: policy_logits[name] for name in RANKING_POLICIES})
            delta = np.stack([losses[policy] - losses[baseline] for policy, baseline in COMPARISONS], axis=1)
            all_differences.append(delta)
            for (policy, baseline), effects in zip(COMPARISONS, delta.mean(axis=0), strict=True):
                seed_rows.append(dict(seed=seed, policy=policy, baseline=baseline, macro_bce_delta=effects.mean(),
                                      **dict(zip(TASKS, effects, strict=True))))
            print(f'Seed {seed}: verified archived BCE and AUC, and computed GAUC for {len(policies)} policies.', flush=True)

    deltas = np.mean(all_differences, axis=0)
    deltas = np.concatenate((deltas.mean(axis=-1, keepdims=True), deltas), axis=-1)
    clusters, bounds = bootstrap(raw[:, 0], deltas, args.draws, args.bootstrap_seed)
    rows = []
    for idx, (policy, baseline) in enumerate(COMPARISONS):
        for metric, point, (lower, upper) in zip(('macro', *TASKS), deltas[:, idx].mean(axis=0),
                                                  bounds[:, idx].T, strict=True):
            rows.append(dict(policy=policy, baseline=baseline, metric=metric, bce_delta=point,
                             ci95_low=lower, ci95_high=upper))
    write_csv(args.output / 'paired_bce_intervals.csv', rows)
    write_csv(args.output / 'paired_bce_by_seed.csv', seed_rows)
    ranking_groups = {}
    for row in ranking_rows:
        ranking_groups.setdefault((row['policy'], row['task']), []).append(row)
    ranking_summary = [dict(policy=policy, task=task, seeds=len(group),
                            auc=mean(row['auc'] for row in group), gauc=mean(row['gauc'] for row in group),
                            eligible_users=group[0]['eligible_users'], eligible_requests=group[0]['eligible_requests'])
                       for (policy, task), group in ranking_groups.items()]
    write_csv(args.output / 'ranking_by_seed.csv', ranking_rows)
    write_csv(args.output / 'ranking_summary.csv', ranking_summary)
    if args.ranking_draws:
        rank_intervals = ranking_intervals(raw[:, 0], labels, ranking_logits, args.ranking_draws, args.bootstrap_seed)
        ranked = {(row['policy'], row['task']): row for row in ranking_summary}
        for row in rank_intervals:
            metric, task = row['metric'], row['task']
            expected = ranked[row['policy'], task][metric] - ranked[row['baseline'], task][metric]
            np.testing.assert_allclose(row['delta'], expected, atol=1e-12, rtol=0)
        write_csv(args.output / 'paired_ranking_intervals.csv', rank_intervals)
    metadata = dict(requests=len(raw), users=clusters, model_seeds=[row['seed'] for row in report['runs']],
                    draws=args.draws, bootstrap_seed=args.bootstrap_seed, test_sha256=manifest['splits']['test']['sha256'],
                    checkpoint_sha256=hashes, intervals=rows)
    (args.output / 'bootstrap_report.json').write_text(json.dumps(metadata, indent=2, allow_nan=False) + '\n',
                                                       encoding='utf-8')
    print(f'Computed {args.draws:,} paired draws over {clusters:,} users.', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('repo', 'cohorts', 'source', 'output'):
        parser.add_argument('--' + name, required=True, type=lambda value: Path(value).resolve())
    parser.add_argument('--draws', type=int, default=10_000)
    parser.add_argument('--bootstrap-seed', type=int, default=13043)
    parser.add_argument('--ranking-draws', type=int, default=2000)
    args = parser.parse_args()
    if args.draws < 1 or args.ranking_draws < 0:
        parser.error('Use a positive BCE draw count and a nonnegative ranking draw count.')
    run(args)
