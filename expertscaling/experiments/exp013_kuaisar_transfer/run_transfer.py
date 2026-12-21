"""Refit ExpertScaling models on chronological KuaiSAR-small cohorts."""

import argparse
import copy
import hashlib
import json
import sys
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits
from torch import nn
from torch.nn import functional as F

from prepare_data import KEYS, TASKS


TARGETS = (.40, .55)


def load_cohorts(folder, manifest):
    cohorts = {}
    past_end = None
    for name, record in manifest['splits'].items():
        path = folder / f'{name}.npz'
        with path.open('rb') as stream:
            if hashlib.file_digest(stream, 'sha256').hexdigest() != record['sha256']:
                raise ValueError(f'Checksum changed for {name}.')
        with np.load(path, allow_pickle=False) as archive:
            raw, labels, watch = (archive[key] for key in ('raw', 'labels', 'watch'))
        if len(raw) != record['rows'] or (past_end is not None and raw[0, 2] <= past_end):
            raise ValueError(f'Unexpected cohort size or order for {name}.')
        past_end = raw[-1, 2]
        cohorts[name] = raw, labels.astype(np.float32), watch
    return cohorts


def train(model, train_features, train_labels, val_features, val_labels, seed, epochs):
    optimizer = torch.optim.AdamW(model.parameters(), lr=.003, weight_decay=.01)
    rng = torch.Generator().manual_seed(seed)
    train_labels, val_labels = torch.from_numpy(train_labels), torch.from_numpy(val_labels)
    best, chosen = float('inf'), 0
    for epoch in range(1, epochs + 1):
        model.train()
        for batch in torch.randperm(len(train_labels), generator=rng).split(2048):
            output = model(*(x[batch] for x in train_features))
            logits, penalty = output if isinstance(output, tuple) else (output, 0)
            objective = F.binary_cross_entropy_with_logits(logits, train_labels[batch]) + penalty
            optimizer.zero_grad(set_to_none=True)
            objective.backward()
            optimizer.step()
        model.eval()
        with torch.inference_mode():
            logits = torch.cat([model(*batch) for batch in zip(*(x.split(2048) for x in val_features), strict=True)])
            metric = F.binary_cross_entropy_with_logits(logits, val_labels).item()
        if not np.isfinite(metric):
            raise ValueError('Model validation BCE is nonfinite.')
        if metric < best:
            best, chosen = metric, epoch
            state = copy.deepcopy(model.state_dict())
        if epoch - chosen >= 3:
            break
    model.load_state_dict(state)
    return dict(best_epoch=chosen, epochs_run=epoch, validation_bce=best)


def make_store(cohorts, manifest):
    from runtime.baseline import features as collector
    from runtime.feature_store import FrozenStore

    # Same frozen-time summary as FrozenStore.past_statistics, batched by entity.
    class KuaiSARStore(FrozenStore):
        def statistics(self, source, keys, name, outcome_cutoff, _collector):
            visible = source.loc[source.time_ms < outcome_cutoff]
            groups = visible.groupby(name, sort=False)[list(TASKS)]
            count = groups.size().reindex(keys, fill_value=0).to_numpy()
            outcomes = groups.sum().reindex(keys, fill_value=0).to_numpy()
            values = np.column_stack((np.log1p(count) / 8, (outcomes + [4, .2, 3]) / (count[:, None] + 10)))
            return np.vstack((values, [0, .4, .02, .3])).astype(np.float32)

    raw_history, history_labels, history_watch = cohorts['history']
    history = pd.DataFrame(raw_history, columns=KEYS)
    history[list(TASKS)] = history_labels
    history['play_time_ms'] = np.where(history_watch[:, 1] > 0, history_watch[:, 0], 0)
    history['duration_ms'] = history_watch[:, 1]
    train_raw = cohorts['model_train'][0]
    # Only training data define the model ID vocabulary.
    users, items = (pd.Index(np.unique(train_raw[:, col])) for col in (0, 1))
    return KuaiSARStore(history, users, items, manifest['history_cutoff_ms'] - 1, collector)


def run(args):
    repo = args.repo
    exp010 = repo / 'experiments/exp010_expert_heterogeneity'
    sys.path[:0] = [str(repo / 'models'), str(exp010), str(repo / 'experiments/exp011_smes_fidelity')]
    from compact_e3_fusion import arrays, fit, Fusion
    from compact_router_followup import RouterSuite, fit_head
    from independent_task_routers import fit_mlp
    from oracle_diagnostic import load_script
    from reporting import TIMING, aggregate_measures, evaluate, flatten, pieces, write_csv
    from run_experiment import model_policy
    from runtime.baseline.models import BehavioralExpert
    from sparse_experts import MultiTaskExperts, Spec
    from summary_expert import SummaryExpert, summary_inputs
    from task_aware_upgrade import TaskAware

    args.output.mkdir(parents=True, exist_ok=True)
    if any(args.output.iterdir()):
        raise ValueError('Choose a new or empty run directory.')
    manifest = json.loads((args.cohorts / 'manifest.json').read_text(encoding='utf-8'))
    cohorts = load_cohorts(args.cohorts, manifest)
    train_raw, train_labels, _ = cohorts['model_train']
    val_raw, val_labels, _ = cohorts['model_validation']
    store = make_store(cohorts, manifest)
    registry = SimpleNamespace(store=store)

    def compact_inputs(raw):
        return tuple(torch.from_numpy(x) for x in summary_inputs(registry, raw))

    context = load_script('exp013_context', repo / 'experiments/exp003_context_predictor/run_experiment.py')
    train_summary, val_summary = compact_inputs(train_raw), compact_inputs(val_raw)
    train_rich, val_rich = (store.rich(train_raw),), (store.rich(val_raw),)
    unscored = dict(cohort_manifest=manifest, epochs=args.epochs, threads=args.threads,
                    targets=TARGETS, timing_trials=dict(TIMING), runs=[])
    rows = []
    for seed in args.seeds:
        models, fits = {}, {}
        factories = {
            'compact': (lambda: SummaryExpert(store.sizes), train_summary, val_summary),
            'heavy': (lambda: BehavioralExpert(*store.sizes, store.event_videos, store.signals, pooling=False),
                      train_rich, val_rich),
            'smes_k4': (lambda: MultiTaskExperts(store.sizes, 8, 64, Spec('smes_k4', 4, 3, .02, True)),
                        train_summary, val_summary),
        }
        for name, (make, training_inputs, validation_inputs) in factories.items():
            torch.manual_seed(seed)
            models[name] = make()
            print(f'Seed {seed}: training {name}', flush=True)
            fits[name] = train(models[name], training_inputs, train_labels, validation_inputs, val_labels, seed, args.epochs)

        fusion = Fusion.__new__(Fusion)
        fusion.registry, fusion.store = registry, store
        fusion.compact, fusion.e3 = models['compact'], models['heavy']
        calibration_raw, calibration_labels, _ = cohorts['calibration']
        router_raw, router_labels, _ = cohorts['router_train']
        threshold_raw, threshold_labels, _ = cohorts['router_validation']
        with torch.inference_mode():
            high, low = arrays(fusion, calibration_raw)
            weights = fit(high, low, calibration_labels)
            smes, smes_calibration = model_policy(models['smes_k4'], compact_inputs, calibration_raw, calibration_labels)
            wide, direct = TaskAware(fusion, weights), RouterSuite(fusion, weights)
            low, high, designs = direct.design(router_raw)
            val_low, val_high, val_designs = direct.design(threshold_raw)
        # Per-task gain is the calibrated compact loss minus calibrated heavy loss.
        gain = np.logaddexp(0, low) - np.logaddexp(0, high) - router_labels * (low - high)
        val_gain = np.logaddexp(0, val_low) - np.logaddexp(0, val_high) - threshold_labels * (val_low - val_high)
        wide.heads['tiny13'], fits['wider_shared'] = fit_mlp(
            context, designs['tiny13'], val_designs['tiny13'], gain, val_gain, seed, 42)
        direct.heads['direct59'], fits['direct59'] = fit_head(
            context, 'direct59', designs, val_designs, gain, val_gain, seed)

        def wide_rank(raw):
            ids, stats = summary_inputs(registry, raw)
            logits = wide.low(ids, stats).numpy()
            return wide.raw_gains(wide.input_features(raw, logits, ids, stats)).max(1)

        def direct_rank(raw):
            return direct.decision(raw, 'direct59', 'macro')[-1]

        def coverage(raw, scorer, threshold):
            return np.concatenate([scorer(batch) > threshold for batch in pieces(raw)]).mean()

        policies = {'smes_balanced_k4': smes}
        for name, mode, rate in (('always_heavy', 'e3_calibrated', 1.), ('always_compact', 'compact_calibrated', 0.)):
            policies[name] = dict(forward=partial(fusion.predict, mode=mode, weights=weights), family=name,
                                  workload=mode, coverage=lambda raw, rate=rate: rate)
        thresholds = {}
        for name, scorer, serve in (
            ('wider_shared', wide_rank, partial(wide.serve, policy='max_full')),
            ('direct59', direct_rank, partial(direct.predict_policy, policy='direct59_macro')),
        ):
            with torch.inference_mode():
                validation_ranks = np.concatenate([scorer(batch) for batch in pieces(threshold_raw)])
            for rate in TARGETS:
                threshold = float(np.quantile(validation_ranks, 1 - rate))
                policy = f'{name}_{rate:.2f}'
                thresholds[policy] = dict(threshold=threshold, validation_target=rate,
                                          validation_actual=float((validation_ranks > threshold).mean()))
                policies[policy] = dict(forward=partial(serve, cutoff=threshold), family=name,
                                        workload='conditional_rich_history',
                                        coverage=partial(coverage, scorer=scorer, threshold=threshold))

        test_raw, test_labels, _ = cohorts['test']
        scores, _ = evaluate(test_raw, test_labels, TASKS, policies, seed, TIMING, 'always_heavy')
        seed_dir = args.output / f'seed{seed}'
        seed_dir.mkdir()
        for name, model in {**models, 'wider_shared': wide.heads['tiny13'], 'direct59': direct.heads['direct59']}.items():
            torch.save(model.state_dict(), seed_dir / f'{name}.pt')
        unscored['runs'].append(dict(seed=seed, training=fits, thresholds=thresholds, scores=scores,
                                    calibration={**{key: value.tolist() for key, value in weights.items()},
                                                 'smes': smes_calibration}))
        rows.extend(dict(seed=seed, **flatten(point)) for point in scores.values())
        write_csv(args.output / 'per_seed.csv', rows)
        (args.output / 'report.json').write_text(json.dumps(unscored, indent=2, allow_nan=False) + '\n', encoding='utf-8')
        print(f'Seed {seed}: scored and timed {len(scores)} policies on {len(test_raw):,} test requests.', flush=True)

    summary = []
    for policy in scores:
        group = [row for row in rows if row['policy'] == policy]
        summary.append(dict(policy=policy, seeds=len(group),
                            like_guardrail_passes=sum(bool(row['like_guardrails_pass']) for row in group),
                            **aggregate_measures(group)))
    write_csv(args.output / 'summary.csv', summary)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('repo', 'cohorts', 'output'):
        parser.add_argument('--' + name, required=True, type=lambda path: Path(path).resolve())
    parser.add_argument('--seeds', type=int, nargs='+', default=[42, 43, 44])
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--epochs', type=int, default=12)
    args = parser.parse_args()
    if min(args.threads, args.epochs) < 1 or len(set(args.seeds)) != len(args.seeds):
        parser.error('Use positive thread and epoch counts and distinct seeds.')
    torch.set_num_threads(args.threads)
    with threadpool_limits(limits=args.threads):
        run(args)
