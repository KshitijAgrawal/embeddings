"""Compare shared and independently trained Tiny13 gain heads with full E3 execution."""

import argparse
import copy
import csv
import hashlib
import json
from pathlib import Path
from statistics import mean, median

import numpy as np
import torch
from scipy.stats import spearmanr
from threadpoolctl import threadpool_limits
from torch import nn

from compact_e3_fusion import Fusion
from compact_routing_sweep import calibration_weights, guard, select
from like_only_fallback import quality
from oracle_diagnostic import load_cohorts, load_script, losses
from task_aware_upgrade import TaskAware, checked_load


ROUTERS = ('shared16', 'independent16', 'shared42')
BUDGETS = (.20, .40)
MODES = ('full', 'task')


def fit_mlp(context, train, valid, target, val_target, seed, width):
    """Use the existing Tiny13 recipe with a configurable width and output count."""
    center, input_scale = context.normalize_features(train)
    x = torch.from_numpy((train - center) / input_scale)
    v = torch.from_numpy((valid - center) / input_scale)
    offset = target.mean(0)
    output_scale = target.std(0).clip(min=1e-6)
    y = torch.from_numpy(((target - offset) / output_scale).astype(np.float32))
    torch.manual_seed(seed)
    head = nn.Sequential(nn.Linear(train.shape[1], width), nn.ReLU(), nn.Linear(width, target.shape[1]))
    optimizer = torch.optim.AdamW(head.parameters(), lr=.002, weight_decay=.01)
    best, best_epoch, state = -np.inf, 0, None
    for epoch in range(1, 13):
        for batch in torch.randperm(len(x)).split(2048):
            objective = nn.functional.mse_loss(head(x[batch]), y[batch])
            optimizer.zero_grad(set_to_none=True)
            objective.backward()
            optimizer.step()
        with torch.no_grad():
            estimates = head(v).numpy() * output_scale + offset
        gain, oracle = context.top_budget(estimates, val_target)
        score = float(np.mean(gain / np.maximum(oracle, 1e-9)))
        if score > best:
            best, best_epoch, state = score, epoch, copy.deepcopy(head.state_dict())
        if epoch - best_epoch >= 3:
            break
    head.load_state_dict(state)
    context.fold_input(head[0], center, input_scale)
    with torch.no_grad():
        multiplier = torch.from_numpy(output_scale.astype(np.float32))
        head[-1].weight.mul_(multiplier[:, None])
        head[-1].bias.mul_(multiplier).add_(torch.from_numpy(offset.astype(np.float32)))
    return head.eval(), dict(best_epoch=best_epoch, epochs_run=epoch, selected_validation_gain_recovery=best)


class Independent(nn.Module):
    def __init__(self, heads):
        super().__init__()
        self.heads = nn.ModuleList(heads)

    def forward(self, features):
        return torch.cat([head(features) for head in self.heads], dim=1)


def gain_diagnostics(prediction, actual, labels, tasks):
    output = {}
    for index, task in enumerate(tasks):
        p, g, y = prediction[:, index], actual[:, index], labels[:, index]
        selected = p > 0
        strongest = select(p, len(p) // 5)
        bins = []
        for group in np.array_split(np.argsort(p, kind='stable'), 10):
            bins.append(dict(rows=len(group), predicted_gain=float(p[group].mean()),
                             actual_gain=float(g[group].mean())))
        output[task] = dict(spearman=float(spearmanr(p, g).statistic),
                            mean_prediction=float(p.mean()), mean_actual=float(g.mean()), bins=bins,
                            positive_predictions=int(selected.sum()),
                            positive_sign_precision=float((g[selected] > 0).mean()) if selected.any() else None,
                            actual_gain_on_predicted_positive=float(g[selected].mean()) if selected.any() else None,
                            predicted_gain_on_predicted_positive=float(p[selected].mean()) if selected.any() else None,
                            top20_actual_gain=float(g[strongest].mean()), positive_labels=int(y.sum()),
                            positive_labels_in_top20=int(y[strongest].sum()))
    return output


def replacement_stats(mask, actual, tasks, requested):
    net = (actual * mask).mean(1)
    return dict(e3_calls=int(requested.sum()), e3_fraction=float(requested.mean()),
                replacements_by_task=dict(zip(tasks, mask.sum(0).tolist(), strict=True)),
                positive_task_precision=float((actual[mask] > 0).mean()),
                positive_request_precision=float((net[requested] > 0).mean()),
                by_task={task: dict(replaced=int(mask[:, i].sum()),
                                   precision=float((actual[mask[:, i], i] > 0).mean()),
                                   mean_actual_gain=float(actual[mask[:, i], i].mean()))
                         for i, task in enumerate(tasks) if mask[:, i].any()})


def evaluate(suite, heads, raw, labels, tasks, seed, prior, profile):
    low, high, features = suite.offline(raw)
    low_loss, high_loss = losses(labels, low), losses(labels, high)
    actual = low_loss - high_loss
    reference = quality(labels, high, tasks)
    metrics, timings, deltas = {}, {}, {}
    predictions = {name: head(torch.from_numpy(features)).numpy() for name, head in heads.items()}
    sign = {name: value > 0 for name, value in predictions.items()}
    diagnostics = {name: gain_diagnostics(value, actual, labels, tasks) for name, value in predictions.items()}
    prior_points = {p['key']: p for p in prior['points']}
    for budget in BUDGETS:
        # Use the smallest eligible count to ensure each ranker is compared at the same E3 budget.
        calls = min(int(len(raw) * budget), *(int(mask.any(1).sum()) for mask in sign.values()))
        selected = {name: select(value.max(1), calls) for name, value in predictions.items()}
        for name, picks in selected.items():
            for mode in MODES:
                mask = sign[name] & picks[:, None] if mode == 'task' else np.broadcast_to(picks[:, None], actual.shape)
                point = quality(labels, np.where(mask, high, low), tasks)
                key = (budget, name, mode)
                metrics[key] = dict(**point, like_guardrails_pass=bool(guard(point, reference)),
                                    **replacement_stats(mask, actual, tasks, picks))
                deltas[key] = -(actual * mask).mean(1)
                timings[key] = (name, mask)
                if name == 'shared16' and calls == int(len(raw) * budget):
                    prior_mode = 'max_full' if mode == 'full' else 'task_aware_full_execution'
                    np.testing.assert_allclose(point['macro_bce'], prior_points[f'{prior_mode}:{budget}']['macro_bce'],
                                               rtol=0, atol=1e-8)
            # Quality-only check holds the shared head's E3 requests fixed for every replacement head.
            fixed = selected['shared16']
            mask = sign[name] & fixed[:, None]
            point = quality(labels, np.where(mask, high, low), tasks)
            key = (budget, name, 'task_on_shared_requests')
            metrics[key] = dict(**point, like_guardrails_pass=bool(guard(point, reference)),
                                **replacement_stats(mask, actual, tasks, fixed))
            deltas[key] = -(actual * mask).mean(1)

    for name, logits in [('compact_calibrated', low), ('e3_calibrated', high)]:
        point = quality(labels, logits, tasks)
        metrics[None, name, 'reference'] = dict(**point, like_guardrails_pass=bool(guard(point, reference)),
                                               e3_fraction=float(name == 'e3_calibrated'))
        timings[None, name, 'reference'] = (name, None)

    for key, (name, mask) in timings.items():
        if mask is not None:
            suite.heads['tiny13'] = heads[name]
            expected = np.where(mask[:1024], high[:1024], low[:1024])
            np.testing.assert_allclose(suite.serve(raw[:1024], 'task_aware_full_execution',
                                                   override=mask[:1024]).numpy(),
                                       expected, rtol=2e-5, atol=3e-5)

    def served(name, batch, mask):
        if mask is None:
            return suite.serve(batch, name)
        suite.heads['tiny13'] = heads[name]
        return suite.serve(batch, 'task_aware_full_execution', override=mask)

    for size, trials in ((1, 320), (1024, 70)):
        rng = np.random.default_rng(seed + size)
        indices = [rng.choice(len(raw), size=size, replace=False) for _ in range(trials)]
        batches = [(raw[idx], idx) for idx in indices]
        functions = {f'{key}': (lambda batch, idx, name=name, mask=mask:
                                served(name, batch, mask[idx] if mask is not None else None))
                     for key, (name, mask) in timings.items()}
        times = profile(functions, batches, seed)
        for key in timings:
            metrics[key].setdefault('timing_us', {})[str(size)] = times[f'{key}']
    return ([dict(budget=b, router=n, mode=m, **row) for (b, n, m), row in metrics.items()], diagnostics, deltas)


def write_summary(path, runs, tasks):
    rows = []
    for cohort in ('standard_reused', 'random_new'):
        views = [run for run in runs if run['cohort'] == cohort]
        maps = [{(p['budget'], p['router'], p['mode']): p for p in run['points']} for run in views]
        for key in maps[0]:
            group = [points[key] for points in maps]
            budget, name, mode = key
            row = dict(cohort=cohort, budget=budget, router=name, mode=mode,
                       e3_fraction=mean(p['e3_fraction'] for p in group), macro_bce=mean(p['macro_bce'] for p in group),
                       like_ap=mean(p['like_ap'] for p in group),
                       seeds_passing_both_like_guardrails=sum(p['like_guardrails_pass'] for p in group))
            for task in tasks:
                row[f'{task}_bce'] = mean(p['task_bce'][task] for p in group)
            for name in ('positive_task_precision', 'positive_request_precision'):
                row[name] = mean(p[name] for p in group) if name in group[0] else None
            for size in ('1', '1024'):
                for percentile in ('p50', 'p95'):
                    row[f'batch{size}_{percentile}_ms'] = median(
                        p['timing_us'][size][f'{percentile}_us'] for p in group) / 1000 if 'timing_us' in group[0] else None
            rows.append(row)
    with path.with_suffix('.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main(args):
    roles = ('controller_train', 'controller_validation', 'final_test')
    Registry, keys, tasks, aligned, randomized, reference = load_cohorts(args, roles)
    directory = Path(__file__).resolve().parent / 'results'
    pilot = json.loads((directory / 'summary_expert.json').read_text())
    calibration = json.loads((directory / 'compact_e3_fusion.json').read_text())
    followup = json.loads((directory / 'compact_router_followup.json').read_text())
    prior = json.loads((directory / 'task_aware_upgrade.json').read_text())
    prior_views = {(r['seed'], r['cohort']): r for r in prior['rows']}
    context = load_script('context', args.outputs / 'exp003_context_predictor/run_experiment.py')
    routing = load_script('routing', args.outputs / 'exp004_router_efficiency/run_experiment.py')
    runs, training, paired = [], [], {}
    torch.set_num_threads(4)
    with threadpool_limits(limits=4):
        for seed in (42, 43, 44):
            registry = Registry(args.early, seed, args.outputs / 'models')
            compact = next(r for r in pilot['rows'] if r['seed'] == seed)['training']['multitask']
            fusion = Fusion(registry, checked_load(directory / compact['checkpoint'], compact['sha256']))
            suite = TaskAware(fusion, calibration_weights(calibration, seed))
            tiny = next(r for r in followup['training'] if r['seed'] == seed)['models']['tiny13']
            shared = nn.Sequential(nn.Linear(13, 16), nn.ReLU(), nn.Linear(16, 3)).eval()
            shared.load_state_dict(torch.load(checked_load(directory / tiny['path'], tiny['sha256']),
                                              weights_only=True, map_location='cpu'))
            seed_rows = aligned[aligned.seed == seed]
            train, val, standard = [seed_rows[seed_rows.role == role] for role in roles]
            if train.time_ms.max() >= val.time_ms.min() or val.time_ms.max() >= min(
                    standard.time_ms.min(), randomized.time_ms.min()):
                raise ValueError('Expected strictly chronological splits.')
            with torch.inference_mode():
                values = [suite.offline(frame[list(keys)].to_numpy(dtype=np.int64)) for frame in (train, val)]
                targets = [losses(frame[list(tasks)].to_numpy(), low) - losses(frame[list(tasks)].to_numpy(), high)
                           for frame, (low, high, _) in zip((train, val), values, strict=True)]
            x, v = [value[2] for value in values]
            wide, wide_info = fit_mlp(context, x, v, *targets, seed, 42)
            fitted = [fit_mlp(context, x, v, *[t[:, i:i+1] for t in targets], seed, 16) for i in range(len(tasks))]
            independent = Independent([head for head, _ in fitted]).eval()
            heads = dict(zip(ROUTERS, (shared, independent, wide), strict=True))
            metadata = {'shared42': wide_info, 'independent16': {task: info for task, (_, info) in zip(tasks, fitted)}}
            checkpoint_dir = args.output.parent / 'independent_router_checkpoints' / f'seed{seed}'
            checkpoint_dir.mkdir(parents=True, exist_ok=True)
            artifacts = {}
            for name, head in heads.items():
                if name == 'shared16':
                    artifacts[name] = tiny
                    continue
                checkpoint = checkpoint_dir / f'{name}.pt'
                torch.save(head.state_dict(), checkpoint)
                artifacts[name] = dict(path=checkpoint.relative_to(args.output.parent).as_posix(),
                                       sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
                                       parameters=sum(p.numel() for p in head.parameters()))
            training.append(dict(seed=seed, train_rows=len(train), validation_rows=len(val), checkpoints=artifacts,
                                 train_positives=train[list(tasks)].sum().to_dict(),
                                 validation_positives=val[list(tasks)].sum().to_dict(), selected=metadata))
            print(f'Seed {seed}: trained three independent heads and the matched-capacity shared control.', flush=True)
            with torch.inference_mode():
                for cohort, frame in [('standard_reused', standard), ('random_new', randomized)]:
                    raw = frame[list(keys)].to_numpy(dtype=np.int64)
                    labels = frame[list(tasks)].to_numpy()
                    points, diagnostics, deltas = evaluate(suite, heads, raw, labels, tasks, seed,
                                                           prior_views[seed, cohort], routing.profile)
                    runs.append(dict(seed=seed, cohort=cohort, requests=len(frame), points=points,
                                     diagnostics=diagnostics))
                    for budget in BUDGETS:
                        for name in ROUTERS:
                            for comparison, delta in (
                                ('task_minus_full', deltas[budget, name, 'task'] - deltas[budget, name, 'full']),
                                ('task_minus_shared_task', deltas[budget, name, 'task'] - deltas[budget, 'shared16', 'task']),
                                ('on_shared_requests_minus_shared_task', deltas[budget, name, 'task_on_shared_requests']
                                 - deltas[budget, 'shared16', 'task_on_shared_requests']),
                            ):
                                key = (cohort, budget, name, comparison)
                                ids, samples = paired.setdefault(key, (raw[:, 0].copy(), []))
                                np.testing.assert_array_equal(ids, raw[:, 0])
                                samples.append(delta)
                    print(f'Seed {seed}, {cohort}: like-gain diagnostics, quality and same-request timings verified.',
                          flush=True)
    intervals = [dict(cohort=c, budget=b, router=n, comparison=k,
                      macro_bce_delta_ci95=routing.cluster_ci(samples, ids, 101003))
                 for (c, b, n, k), (ids, samples) in paired.items()]
    args.output.write_text(json.dumps(dict(rows=runs, training=training, paired=intervals,
                                          randomized_fingerprint=reference['fresh_fingerprint']),
                                      indent=2, allow_nan=False) + '\n')
    write_summary(args.output, runs, tasks)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ('outputs', 'early', 'standard', 'random', 'output'):
        parser.add_argument('--' + flag, required=True, type=Path)
    main(parser.parse_args())
