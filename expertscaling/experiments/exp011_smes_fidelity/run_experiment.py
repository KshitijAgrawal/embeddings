"""Train and compare matched Exp011 baselines and Exp010 serving policies."""

import argparse
import hashlib
import json
import platform
import shutil
import sys
from dataclasses import asdict
from functools import partial
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits
from torch import nn

from reporting import TIMING, evaluate, paired_interval, pieces, select_points, write_scorecards
from sparse_experts import MultiTaskExperts, configurations, train_model


TASKS = ('is_click', 'is_like', 'long_view')
ROLES = ('controller_train', 'controller_validation', 'final_test')
REFERENCE = 'e3_calibrated'
ROUTE_FRACTIONS = (.05, .10, .20, .40, .60, .80)
FAMILIES = ('dense_mmoe', 'independent', 'shared_private', 'independent_balanced',
            'shared_private_balanced', 'smes', 'smes_balanced', 'wider_shared', 'direct59')


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def sha256(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def model_policy(model, inputs, calibration_raw, calibration_labels):
    def forward(raw, **kwargs):
        return model(*inputs(raw), **kwargs)

    with torch.inference_mode():
        batch = calibration_raw[:1024]
        for sample in (batch[:1], batch):
            torch.testing.assert_close(forward(sample), forward(sample, masked_reference=True),
                                       rtol=2e-5, atol=3e-6)
        raw_logits = torch.cat([forward(part) for part in pieces(calibration_raw)]).numpy()
    fits = [
        LogisticRegression(C=1., max_iter=500, tol=1e-9).fit(raw_logits[:, idx:idx+1], target)
        for idx, target in enumerate(calibration_labels.T)
    ]
    offset = torch.tensor([fit.intercept_[0] for fit in fits], dtype=torch.float32)
    scale = torch.tensor([fit.coef_[0, 0] for fit in fits], dtype=torch.float32)
    return dict(forward=lambda raw: forward(raw) * scale + offset,
                active=lambda raw: forward(raw, diagnostics=True)[1],
                workload='compact_summary', family=model.spec.name.split('_k')[0]), {
                    'intercept': offset.tolist(), 'scale': scale.tolist(),
                }


def train_policies(args, seed, sizes, data, inputs, calibration_raw, calibration_labels, controls):
    policies, training = {}, {}
    for spec in configurations(args.experts, args.top_k, args.balance, include_smes=args.include_smes):
        torch.manual_seed(seed)
        model = MultiTaskExperts(sizes, args.experts, args.width, spec)
        checkpoint = args.output / 'checkpoints' / f'seed{seed}' / f'{spec.name}.pt'
        checkpoint.parent.mkdir(parents=True, exist_ok=True)
        original = controls.get(spec.name)
        if original is not None:
            source = args.reuse_controls / original['checkpoint']
            if sha256(source) != original['sha256']:
                raise ValueError(f'Control checkpoint changed: {source}')
            shutil.copyfile(source, checkpoint)
            model.load_state_dict(torch.load(checkpoint, weights_only=True, map_location='cpu'))
            model.eval()
            metadata = original.copy()
        else:
            metadata = train_model(model, data, seed, args.epochs, args.training_batch)
            torch.save(model.state_dict(), checkpoint)
        policy, calibration = model_policy(model, inputs, calibration_raw, calibration_labels)
        if original is not None and calibration != original['calibration']:
            raise ValueError(f'Seed {seed} {spec.name}: control calibration changed')
        metadata.update(spec=asdict(spec), parameters=sum(value.numel() for value in model.parameters()),
                        gate_parameters=sum(value.numel() for value in model.gate.parameters()),
                        calibration=calibration, checkpoint=checkpoint.relative_to(args.output).as_posix(),
                        sha256=sha256(checkpoint))
        policies[spec.name], training[spec.name] = policy, metadata
        status = 'verified saved control' if original is not None else f'selected epoch {metadata["best_epoch"]}'
        print(f'Seed {seed} {spec.name}: {status}.', flush=True)
    return policies, training


def load_references(args, registry, seed, raw):
    from compact_e3_fusion import Fusion
    from compact_router_followup import RouterSuite
    from compact_routing_sweep import calibration_weights
    from task_aware_upgrade import TaskAware, checked_load

    folder = args.exp010 / 'results'
    pilot = read_json(folder / 'summary_expert.json')
    followup = read_json(folder / 'compact_router_followup.json')
    independent = read_json(folder / 'independent_task_routers.json')
    compact = next(row for row in pilot['rows'] if row['seed'] == seed)['training']['multitask']
    direct = next(row for row in followup['training'] if row['seed'] == seed)['models']['direct59']
    wider = next(row for row in independent['training'] if row['seed'] == seed)['checkpoints']['shared42']
    calibration_path = folder / 'compact_e3_fusion.json'
    calibration = read_json(calibration_path)
    weights = calibration_weights(calibration, seed)
    recorded_quality = {
        row['cohort']: {name: row['metrics'][name]['macro_bce'] for name in ('compact_calibrated', REFERENCE)}
        for row in calibration['rows'] if row['seed'] == seed and row['cohort'] != 'validation'
    }
    fusion = Fusion(registry, checked_load(folder / compact['checkpoint'], compact['sha256']))

    heads = {}
    for name, artifact, inputs, width in (
        ('wider_shared', wider, 13, 42), ('direct59', direct, 59, 16)
    ):
        head = nn.Sequential(nn.Linear(inputs, width), nn.ReLU(), nn.Linear(width, 3)).eval()
        checkpoint = checked_load(folder / artifact['path'], artifact['sha256'])
        head.load_state_dict(torch.load(checkpoint, weights_only=True, map_location='cpu'))
        heads[name] = head
    taskwise = TaskAware(fusion, weights)
    taskwise.heads['tiny13'] = heads['wider_shared']
    direct_suite = RouterSuite(fusion, weights)
    direct_suite.heads['direct59'] = heads['direct59']

    def wide_scores(batch):
        from summary_expert import summary_inputs

        ids, stats = summary_inputs(registry, batch)
        low = taskwise.low(ids, stats)
        return taskwise.raw_gains(taskwise.input_features(batch, low.numpy(), ids, stats)).max(axis=1)

    def direct_scores(batch):
        return direct_suite.decision(batch, 'direct59', 'macro')[-1]

    policies = {
        name: dict(forward=partial(fusion.predict, mode=name, weights=weights), family=name,
                   workload=workload, coverage=lambda raw, rate=rate: rate)
        for name, workload, rate in (
            ('compact_calibrated', 'compact_summary', 0.0), (REFERENCE, 'rich_history', 1.0)
        )
    }
    thresholds = {}
    for name, scorer, forward in (
        ('wider_shared', wide_scores, partial(taskwise.serve, policy='max_full')),
        ('direct59', direct_scores, partial(direct_suite.predict_policy, policy='direct59_macro')),
    ):
        with torch.inference_mode():
            validation_scores = np.concatenate([scorer(batch) for batch in pieces(raw)])
        for fraction in ROUTE_FRACTIONS:
            key = f'{name}_at_{fraction:.2f}'
            threshold = float(np.quantile(validation_scores, 1 - fraction))
            thresholds[key] = dict(validation_target=fraction, threshold=threshold)

            def coverage(raw, scorer=scorer, threshold=threshold):
                return np.concatenate([scorer(batch) > threshold for batch in pieces(raw)]).mean()

            policies[key] = dict(forward=partial(forward, cutoff=threshold), coverage=coverage, family=name,
                                 workload='compact_summary_plus_selected_rich_history')
    return policies, dict(compact=compact, wider_shared=wider, direct59=direct,
                          calibration_sha256=sha256(calibration_path), thresholds=thresholds,
                          archival_macro_bce=recorded_quality)


def record_pairs(paired, cohort, seed, users, scores, losses, selection, reference):
    def add(label, left, right):
        key = (cohort, label)
        entry = paired.setdefault(key, {'records': [], 'policies': []})
        entry['records'].append((users, losses[left] - losses[right]))
        entry['policies'].append(dict(seed=seed, candidate=left, comparator=right))

    for name in scores:
        if name != reference:
            add(f'{name} vs {reference}', name, reference)
        if name.startswith('shared_private'):
            add(f'{name} vs matched independent', name, name.replace('shared_private', 'independent', 1))
        if name.startswith('smes'):
            add(f'{name} vs original shared + private', name, name.replace('smes', 'shared_private', 1))
            for control in ('wider_shared_at_0.40', 'direct59_at_0.40'):
                if control in scores:
                    add(f'{name} vs {control}', name, control)
        if '_balanced_k' in name:
            add(f'{name} vs no balancing', name, name.replace('_balanced_k', '_k'))
    for cap in ('0.7', '1.0'):
        for candidate in ('shared_private', 'shared_private_balanced', 'independent', 'independent_balanced',
                          'smes', 'smes_balanced'):
            chosen = selection.get(candidate, {}).get(cap, {}).get('policy')
            if chosen is None:
                continue
            for comparator in ('wider_shared', 'direct59', 'dense_mmoe'):
                control = selection.get(comparator, {}).get(cap, {}).get('policy')
                if control:
                    add(f'{candidate} vs {comparator} at {cap}', chosen, control)


def run_seed(args, seed, provider, paired, saved):
    sizes, data, inputs, cohorts, references, fingerprints = provider(seed)
    calibration_raw, calibration_labels = cohorts.pop('calibration')
    if saved and saved['fingerprints'] != fingerprints:
        raise ValueError(f'Seed {seed}: control cohorts changed')
    policies, training = train_policies(args, seed, sizes, data, inputs, calibration_raw, calibration_labels,
                                       saved.get('training', {}))
    validation_raw, _ = cohorts['validation']
    external, metadata = references(validation_raw)
    if saved and saved['exp010'] != metadata:
        raise ValueError(f'Seed {seed}: router checkpoint or thresholds changed')
    policies.update(external)
    reference = 'dense_mmoe' if args.smoke else REFERENCE
    trials = ((1, 4), (1024, 3)) if args.smoke else (
        (1, args.single_trials), (1024, args.batch_trials))
    results, selection = {}, None
    for cohort, (raw, labels) in cohorts.items():
        scores, losses = evaluate(raw, labels, TASKS, policies, seed, trials, reference)
        if saved:
            for name, archived in saved['cohorts'][cohort].items():
                if name in scores and not np.isclose(scores[name]['macro_bce'], archived['macro_bce'],
                                                     rtol=0, atol=1e-9):
                    raise ValueError(f'Seed {seed} {cohort}: saved control {name} BCE changed')
        for name, expected in metadata.get('archival_macro_bce', {}).get(cohort, {}).items():
            if not np.isclose(scores[name]['macro_bce'], expected, rtol=0, atol=1e-6):
                raise ValueError(f'Seed {seed} {cohort}: {name} macro BCE {scores[name]["macro_bce"]:.10f} '
                                 f'differs from archival {expected:.10f}')
        results[cohort] = scores
        if cohort == 'validation':
            selection = select_points(scores, [name for name in FAMILIES if any(
                point['family'] == name for point in scores.values())])
        else:
            record_pairs(paired, cohort, seed, raw[:, 0], scores, losses, selection, reference)
        print(f'Seed {seed} {cohort}: scored and timed {len(scores)} policies.', flush=True)
    return dict(seed=seed, fingerprints=fingerprints, trial_counts=dict(trials),
                requests={name: len(raw) for name, (raw, _) in cohorts.items()},
                training=training, exp010=metadata,
                selection=selection, cohorts=results)


def real_provider(args, *, prepare=True):
    sys.path.insert(0, str(args.exp010))
    from oracle_diagnostic import load_cohorts
    from summary_expert import prepare_training, summary_inputs

    Registry, keys, tasks, aligned, randomized, reference = load_cohorts(args, ROLES)
    if tuple(tasks) != TASKS:
        raise ValueError(f'Unexpected Exp010 task order: {tasks}')
    from runtime import collect_predictions as collector

    manifest = read_json(args.outputs / 'models/manifest.json')
    early = collector.read_events(args.early, outcomes=True) if prepare else None

    def provide(seed):
        registry = Registry(args.early, seed, args.outputs / 'models')
        training = prepare_training(early, registry, seed, collector, manifest) if prepare else None
        seed_rows = aligned[aligned.seed == seed]
        calibration, validation, standard = (seed_rows[seed_rows.role == role] for role in ROLES)
        if not (calibration.time_ms.max() < validation.time_ms.min() and
                validation.time_ms.max() < min(standard.time_ms.min(), randomized.time_ms.min())):
            raise ValueError(f'Seed {seed}: development and held-out cohorts must be chronological')
        frames = dict(calibration=calibration, validation=validation, standard_reused=standard, random_new=randomized)
        cohorts = {name: (frame[list(keys)].to_numpy(dtype=np.int64),
                          frame[list(tasks)].to_numpy(dtype=np.float32)) for name, frame in frames.items()}
        fingerprints = {name: collector.fingerprint(frame) for name, frame in frames.items()}
        if fingerprints['random_new'] != reference['fresh_fingerprint']:
            raise ValueError('Randomized fingerprint differs from Exp010')
        return (registry.store.sizes, training,
                lambda raw: tuple(torch.from_numpy(value) for value in summary_inputs(registry, raw)),
                cohorts, partial(load_references, args, registry, seed), fingerprints)

    return provide


def smoke_provider(seed):
    rng = np.random.default_rng(seed)
    summary = rng.normal(size=(1200, 8)).astype(np.float32)

    def inputs(raw):
        return torch.from_numpy(raw[:, :2].copy()), torch.from_numpy(summary[raw[:, 2]])

    def cohort(rows):
        raw = np.column_stack([rng.integers(32, size=rows), rng.integers(64, size=rows),
                               rng.integers(len(summary), size=rows)])
        labels = (summary[raw[:, 2], :3] + rng.normal(size=(rows, 3)) > 0).astype(np.float32)
        return raw, labels

    raw, labels = cohort(512)
    training = (*inputs(raw), torch.from_numpy(labels), 400)
    cohorts = dict(calibration=cohort(256), validation=cohort(1024), synthetic_test=cohort(1024))
    return (33, 64), training, inputs, cohorts, lambda raw: ({}, {}), {}


def main(args):
    args.output.mkdir(parents=True, exist_ok=True)
    if any(args.output.iterdir()):
        raise ValueError(f'Use a new or empty output directory: {args.output}')
    torch.set_num_threads(args.threads)
    report = dict(schema=1, mode='synthetic_smoke' if args.smoke else 'kuairand_pure',
                  config={name: str(value) if isinstance(value, Path) else value for name, value in vars(args).items()},
                  environment=dict(python=platform.python_version(), torch=str(torch.__version__),
                                   numpy=np.__version__, machine=platform.machine(),
                                   processor=platform.processor(), platform=platform.platform()), runs=[])
    saved = {}
    if args.reuse_controls:
        prior = read_json(args.reuse_controls / 'report.json')
        for key in ('mode',):
            if prior[key] != report[key]:
                raise ValueError('Control data mode differs')
        for key in ('experts', 'width', 'balance', 'epochs', 'training_batch', 'threads'):
            if prior['config'][key] != getattr(args, key):
                raise ValueError(f'Control configuration differs in {key}')
        saved = {row['seed']: row for row in prior['runs']}
        if not set(args.seeds).issubset(saved):
            raise ValueError('Control report is missing a requested seed')
    paired = {}
    with threadpool_limits(limits=args.threads):
        provider = smoke_provider if args.smoke else real_provider(args)
        for seed in args.seeds:
            report['runs'].append(run_seed(args, seed, provider, paired, saved.get(seed, {})))
            (args.output / 'partial.json').write_text(
                json.dumps(report, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    report['paired_intervals'] = [
        dict(cohort=cohort, comparison=label, policies=entry['policies'],
             **paired_interval(entry['records'], draws=30 if args.smoke else 1500))
        for (cohort, label), entry in paired.items()
    ]
    write_scorecards(args.output, report)
    (args.output / 'report.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    (args.output / 'partial.json').unlink()


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('outputs', 'exp010', 'early', 'standard', 'random', 'output'):
        parser.add_argument('--' + name, type=lambda value: Path(value).resolve(), required=name == 'output')
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--include-smes', action='store_true')
    parser.add_argument('--reuse-controls', type=lambda value: Path(value).resolve())
    parser.add_argument('--seeds', nargs='+', type=int, choices=(42, 43, 44))
    parser.add_argument('--epochs', type=int)
    parser.add_argument('--experts', type=int, default=8)
    parser.add_argument('--width', type=int, default=64)
    parser.add_argument('--top-k', type=int, nargs='+', default=[2, 3, 4])
    parser.add_argument('--balance', type=float, default=.02)
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--training-batch', type=int, default=2048)
    parser.add_argument('--single-trials', type=int, default=TIMING[0][1])
    parser.add_argument('--batch-trials', type=int, default=TIMING[1][1])
    args = parser.parse_args()
    args.seeds = args.seeds or ([42] if args.smoke else [42, 43, 44])
    args.epochs = args.epochs if args.epochs is not None else (1 if args.smoke else 12)
    if not args.smoke and not all((args.outputs, args.early, args.standard, args.random)):
        parser.error('KuaiRand mode requires --outputs, --early, --standard and --random')
    if args.exp010 is None and args.outputs is not None:
        args.exp010 = args.outputs / 'exp010_expert_heterogeneity'
    if len(args.seeds) != len(set(args.seeds)) or len(args.top_k) != len(set(args.top_k)):
        parser.error('Seeds and top-k budgets must be distinct')
    if any(not 2 <= budget < args.experts for budget in args.top_k):
        parser.error('Each top-k budget must be at least 2 and below the number of experts')
    if not np.isfinite(args.balance) or args.balance < 0 or min(
        args.width, args.epochs, args.threads, args.training_batch, args.single_trials, args.batch_trials
    ) < 1:
        parser.error('Use positive dimensions, epochs, threads and trial counts, and nonnegative finite balance')
    return args


if __name__ == '__main__':
    main(parse_args())
