"""Train Compact, a dense native MMoE, and a new gain router for that pair."""

import argparse
import copy
import hashlib
import json
import os
import platform
import sys
from collections import defaultdict
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from scipy.stats import rankdata
from threadpoolctl import threadpool_limits
from torch import nn


TARGET = .40
BASE = 'always_native'
CASCADE = 'compact_to_native_0.40'
RANDOM = 'random_to_native_0.40'
TASKS = ('is_click', 'is_like', 'long_view')


def loss(logits, labels):
    logits = logits.astype(np.float64)
    return np.logaddexp(0., logits) - labels * logits


def cutoff(raw, score, request_order):
    keys = request_order(raw)
    keep = int(TARGET * len(score))
    row = np.lexsort((keys, score))[len(score) - keep - 1]
    return float(score[row]), int(keys[row])


def fit_router(train_x, gains, val_x, val_gains, val_raw, cutoff_picker, choose_history, seed):
    """Fit task-wise signed BCE gains and select a checkpoint at the target budget."""
    torch.manual_seed(seed)
    router = nn.Sequential(nn.Linear(train_x.shape[1], 42), nn.ReLU(), nn.Linear(42, 3))
    offset = train_x.mean(0)
    scale = train_x.std(0, unbiased=False).clamp_min(1e-5)
    target = torch.from_numpy(gains.astype(np.float32))
    target_offset = target.mean(0)
    target_scale = target.std(0, unbiased=False).clamp_min(1e-6)
    x = (train_x - offset) / scale
    v = (val_x - offset) / scale
    y = (target - target_offset) / target_scale
    optimizer = torch.optim.AdamW(router.parameters(), lr=.002, weight_decay=.01)
    rng = torch.Generator().manual_seed(seed)
    best = -float('inf')
    for epoch in range(1, 13):
        for batch in torch.randperm(len(x), generator=rng).split(2048):
            objective = nn.functional.mse_loss(router(x[batch]), y[batch])
            optimizer.zero_grad(set_to_none=True)
            objective.backward()
            optimizer.step()
        with torch.inference_mode():
            scores = (router(v) * target_scale + target_offset).amax(1)
            selected = choose_history(val_raw, scores, cutoff_picker(val_raw, scores.numpy()))
            gain = float((val_gains * selected[:, None]).mean())
        if gain > best:
            best, chosen, state = gain, epoch, copy.deepcopy(router.state_dict())
        if epoch - chosen >= 3:
            break
    router.load_state_dict(state)
    with torch.no_grad():
        # Fold both affine transforms into the live router, as in the original wider router.
        router[0].weight.div_(scale)
        router[0].bias.sub_(router[0].weight @ offset)
        router[-1].weight.mul_(target_scale[:, None])
        router[-1].bias.mul_(target_scale).add_(target_offset)
    return router.eval(), dict(best_epoch=chosen, epochs_run=epoch, validation_gain=best)


def like_gauc_interval(users, labels, logits_by_seed, draws, seed):
    """Bootstrap a request-weighted, within-user AUC difference between policies."""
    _, membership = np.unique(users, return_inverse=True)
    order = np.argsort(membership, kind='stable')
    groups = np.split(order, np.flatnonzero(np.diff(membership[order])) + 1)
    scores = np.column_stack([run[name][:, 1] for run in logits_by_seed for name in (CASCADE, BASE)])
    counts, deltas = np.zeros(len(groups), dtype=np.int64), np.zeros(len(groups))
    for index, rows in enumerate(groups):
        positive = labels[rows, 1] == 1
        n_pos = int(positive.sum())
        n_neg = len(rows) - n_pos
        if n_pos and n_neg:
            ranks = rankdata(scores[rows], axis=0)
            auc = (ranks[positive].sum(axis=0) - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)
            counts[index] = len(rows)
            deltas[index] = len(rows) * (auc[::2] - auc[1::2]).mean()
    rng = np.random.default_rng(seed)
    samples = []
    for start in range(0, draws, 32):
        sampled = rng.integers(len(groups), size=(min(32, draws - start), len(groups)))
        totals = counts[sampled].sum(axis=1)
        if not totals.all():
            raise ValueError('A user draw contained no users eligible for like GAUC.')
        samples.extend(deltas[sampled].sum(axis=1) / totals)
    return float(deltas.sum() / counts.sum()), np.quantile(samples, [.025, .975]), int((counts > 0).sum())


def run(args):
    paths = ('models', 'experiments/exp010_expert_heterogeneity', 'experiments/exp011_smes_fidelity',
             'experiments/exp013_kuaisar_transfer')
    sys.path[:0] = [str(args.exp015), *(str(args.repo / name) for name in paths)]
    from bootstrap_bce import bootstrap, ranking_scores
    from compact_e3_fusion import fit as fit_calibration
    from native_history_mmoe import NativeMMoE, choose_history, fit as fit_native, request_order
    from reporting import TIMING, aggregate_measures, evaluate, flatten, pieces, write_csv
    from run_transfer import load_cohorts, make_store, train as fit_compact
    from summary_expert import SummaryExpert, summary_inputs

    manifest = json.loads((args.cohorts / 'manifest.json').read_text(encoding='utf-8'))
    args.output.mkdir(parents=True, exist_ok=True)
    if any(args.output.iterdir()):
        raise ValueError('Choose a new or empty output directory.')
    cohorts = load_cohorts(args.cohorts, manifest)
    store = make_store(cohorts, manifest)
    registry = SimpleNamespace(store=store)
    train_raw, train_y, _ = cohorts['model_train']
    valid_raw, valid_y, _ = cohorts['model_validation']
    calibration_raw, calibration_y, _ = cohorts['calibration']
    router_raw, router_y, _ = cohorts['router_train']
    cutoff_raw, cutoff_y, _ = cohorts['router_validation']
    test_raw, test_y, _ = cohorts['test']

    def inputs(raw):
        ids, stats = summary_inputs(registry, raw)
        return ids, torch.from_numpy(ids), torch.from_numpy(stats)

    train_rich, valid_rich = store.rich(train_raw), store.rich(valid_raw)
    train_cheap = inputs(train_raw)[1:]
    valid_cheap = inputs(valid_raw)[1:]
    train_labels, valid_labels = torch.from_numpy(train_y), torch.from_numpy(valid_y)
    cutoff_picker = lambda raw, scores: cutoff(raw, scores, request_order)
    # Random ranks are fixed by request identity, and the budget is chosen on validation only.
    random_cutoff = cutoff_picker(cutoff_raw, np.zeros(len(cutoff_raw)))

    rows, rankings, reports, macro_deltas, paired_logits = [], [], [], [], []
    for seed in args.seeds:
        torch.manual_seed(seed)
        native = NativeMMoE(store, dense=True, early=False, prevalence=train_labels.mean(0))

        def native_logits(rich):
            base = native.cheap(rich[:, :2].long(), rich[:, 2:10])
            history = native.history(base, rich[:, 10:50].long(), rich[:, 50:])
            return native.output(base, history)

        def validation_bce():
            logits = torch.cat([native_logits(batch) for batch in valid_rich.split(4096)])
            return nn.functional.binary_cross_entropy_with_logits(logits, valid_labels).item()

        native_epoch = fit_native(native, train_rich, train_labels, validation_bce, seed, args.native_epochs)
        print(f'Seed {seed}: trained native dense MMoE from scratch, selected epoch {native_epoch}.', flush=True)
        torch.manual_seed(seed)
        compact = SummaryExpert(store.sizes)
        compact_fit = fit_compact(compact, train_cheap, train_y, valid_cheap, valid_y, seed, args.compact_epochs)
        print(f'Seed {seed}: trained Compact from scratch, selected epoch {compact_fit["best_epoch"]}.', flush=True)

        def raw_outputs(raw):
            ids, ids_tensor, stats = inputs(raw)
            return native_logits(store.rich(raw, ids)), compact(ids_tensor, stats)

        def router_features(ids, stats, low):
            flags = torch.from_numpy(ids != np.array(store.sizes) - [1, 0]).to(dtype=stats.dtype)
            return torch.cat((low, flags, stats), dim=1)

        def batches(raw):
            return [raw_outputs(part) for part in pieces(raw)]

        with torch.inference_mode():
            high, low = (torch.cat(seq).numpy() for seq in zip(*batches(calibration_raw), strict=True))
            weights = fit_calibration(high, low, calibration_y)
            high_offset, high_scale, _ = weights['e3_calibrated']
            low_offset, _, low_scale = weights['compact_calibrated']

            def development(raw, labels):
                high, low = (torch.cat(seq) for seq in zip(*batches(raw), strict=True))
                high, low = high * high_scale + high_offset, low * low_scale + low_offset
                ids, _, stats = inputs(raw)
                return router_features(ids, stats, low), loss(low.numpy(), labels) - loss(high.numpy(), labels)

            train_x, gains = development(router_raw, router_y)
            val_x, val_gains = development(cutoff_raw, cutoff_y)
        # The saved calibration is also used to construct the supervised router targets.
        router, router_fit = fit_router(train_x, gains, val_x, val_gains, cutoff_raw,
                                        cutoff_picker, choose_history, seed)
        with torch.inference_mode():
            locked = cutoff_picker(cutoff_raw, router(val_x).amax(1).numpy())
            validation_rate = float(choose_history(cutoff_raw, router(val_x).amax(1), locked).mean())

        def heavy(raw, ids=None):
            return native_logits(store.rich(raw, ids)) * high_scale + high_offset

        def low_and_features(raw):
            ids, ids_tensor, stats = inputs(raw)
            low = compact(ids_tensor, stats) * low_scale + low_offset
            return ids, low, router_features(ids, stats, low)

        def mask(raw, features, random):
            if random:
                return request_order(raw) > np.uint64(random_cutoff[1])
            return choose_history(raw, router(features).amax(1), locked)

        def routed(raw, random=False):
            ids, low, features = low_and_features(raw)
            chosen = np.flatnonzero(mask(raw, features, random))
            if len(chosen):
                low[chosen] = heavy(raw[chosen], ids[chosen])
            return low

        def coverage(raw, random=False):
            stages = (mask(batch, None if random else low_and_features(batch)[2], random) for batch in pieces(raw))
            return float(np.concatenate(list(stages)).mean())

        def always_compact(raw):
            _, ids, stats = inputs(raw)
            return compact(ids, stats) * low_scale + low_offset

        policies = {
            BASE: dict(forward=heavy, coverage=lambda raw: 1., family=BASE, workload='history_always'),
            CASCADE: dict(forward=routed, coverage=coverage, family=CASCADE, workload='conditional_history'),
            RANDOM: dict(forward=partial(routed, random=True), coverage=partial(coverage, random=True),
                         family=RANDOM, workload='conditional_history'),
            'always_compact': dict(forward=always_compact, coverage=lambda raw: 0.,
                                   family='always_compact', workload='no_history'),
        }
        with torch.inference_mode():
            sample = test_raw[:1024]
            sample_ids, sample_low, sample_features = low_and_features(sample)
            for random in (False, True):
                selected = mask(sample, sample_features, random)
                actual = routed(sample, random)
                torch.testing.assert_close(actual[~selected], sample_low[~selected], atol=0, rtol=0)
                torch.testing.assert_close(actual[selected], heavy(sample[selected], sample_ids[selected]), atol=0, rtol=0)
                torch.testing.assert_close(actual[selected], heavy(sample)[selected], rtol=2e-5, atol=3e-6)
        scores, losses = evaluate(test_raw, test_y, TASKS, policies, seed, TIMING, BASE)
        macro_deltas.append(losses[CASCADE] - losses[BASE])
        with torch.inference_mode():
            logits = {name: torch.cat([policy['forward'](batch) for batch in pieces(test_raw)]).numpy()
                      for name, policy in policies.items()}
        paired_logits.append({name: logits[name] for name in (CASCADE, BASE)})
        rankings.extend(dict(seed=seed, **row) for row in ranking_scores(test_raw[:, 0], test_y, logits))
        rows.extend(dict(seed=seed, **flatten(point)) for point in scores.values())
        seed_dir = args.output / f'seed{seed}'
        seed_dir.mkdir()
        checkpoint_hashes = {}
        for name, module in (('native_mmoe', native), ('compact', compact), ('router', router)):
            path = seed_dir / f'{name}.pt'
            torch.save(module.state_dict(), path)
            with path.open('rb') as stream:
                checkpoint_hashes[path.name] = hashlib.file_digest(stream, 'sha256').hexdigest()
        reports.append(dict(seed=seed, native_epoch=native_epoch, compact_training=compact_fit,
                            router_training=router_fit, validation_rate=validation_rate, cutoff=locked,
                            calibration={name: value.tolist() for name, value in weights.items()},
                            checkpoints=checkpoint_hashes, scores=scores))
        write_csv(args.output / 'per_seed.csv', rows)
        print(f'Seed {seed}: new router fit, validation calls {validation_rate:.4f}, benchmark complete.', flush=True)

    summary = []
    for name in policies:
        group = [row for row in rows if row['policy'] == name]
        summary.append(dict(policy=name, like_passes=sum(row['like_guardrails_pass'] for row in group),
                            **aggregate_measures(group)))
    by_task = defaultdict(list)
    for row in rankings:
        by_task[row['policy'], row['task']].append(row)
    ranking_summary = [dict(policy=key[0], task=key[1], auc=float(np.mean([r['auc'] for r in group])),
                            gauc=float(np.mean([r['gauc'] for r in group])), eligible_users=group[0]['eligible_users'],
                            eligible_requests=group[0]['eligible_requests']) for key, group in by_task.items()]
    users = test_raw[:, 0]
    delta = np.mean(macro_deltas, axis=0)
    cluster_count, bce_ci = bootstrap(users, delta[:, None, None], 10000, 16043)
    gauc_delta, gauc_ci, eligible = like_gauc_interval(users, test_y, paired_logits, 10000, 16043)
    means = {(r['policy'], r['task']): r['gauc'] for r in ranking_summary}
    np.testing.assert_allclose(gauc_delta, means[CASCADE, 'is_like'] - means[BASE, 'is_like'], atol=1e-8, rtol=0)
    intervals = [dict(metric='macro_bce', policy=CASCADE, reference=BASE, delta=float(delta.mean()),
                      ci95_low=float(bce_ci[0, 0, 0]), ci95_high=float(bce_ci[1, 0, 0]), users=cluster_count),
                 dict(metric='like_gauc', policy=CASCADE, reference=BASE, delta=gauc_delta,
                      ci95_low=float(gauc_ci[0]), ci95_high=float(gauc_ci[1]), users=eligible)]
    for name, values in (('summary', summary), ('ranking_summary', ranking_summary), ('ranking_per_seed', rankings),
                         ('paired_intervals', intervals)):
        write_csv(args.output / f'{name}.csv', values)
    metadata = dict(exploratory=True, cohort_manifest=manifest, seeds=args.seeds, target=TARGET, threads=args.threads,
                    platform=platform.platform(), processor=os.getenv('PROCESSOR_IDENTIFIER') or platform.processor(),
                    python=platform.python_version(), pytorch=torch.__version__, timing_trials=TIMING,
                    native_epochs=args.native_epochs, compact_epochs=args.compact_epochs, random_cutoff=random_cutoff,
                    intervals=intervals, bootstrap_draws=10000, bootstrap_seed=16043, runs=reports)
    (args.output / 'report.json').write_text(json.dumps(metadata, indent=2, allow_nan=False) + '\n', encoding='utf-8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('repo', 'cohorts', 'output', 'exp015'):
        parser.add_argument('--' + name, required=name != 'exp015', type=lambda path: Path(path).resolve())
    parser.add_argument('--seeds', type=int, nargs='+', choices=(42, 43, 44), default=[42, 43, 44])
    parser.add_argument('--native-epochs', type=int, default=8)
    parser.add_argument('--compact-epochs', type=int, default=12)
    parser.add_argument('--threads', type=int, default=4)
    args = parser.parse_args()
    args.exp015 = args.exp015 or args.repo / 'experiments/exp015_native_mmoe'
    if min(args.native_epochs, args.compact_epochs, args.threads) < 1 or len(set(args.seeds)) != len(args.seeds):
        parser.error('Use positive epochs and threads and distinct seeds.')
    torch.set_num_threads(args.threads)
    with threadpool_limits(limits=args.threads):
        run(args)
