"""Measure the marginal value of calibrated E3 in a Compact-first cascade."""

import argparse
import hashlib
import inspect
import json
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from compact_e3_fusion import Fusion, arrays
from like_only_fallback import LIKE, forward_like, quality
from oracle_diagnostic import load_cohorts, load_script, losses
from summary_expert import summary_inputs


RATES = (.05, .10, .20, .40)
ROUTES = ('macro_full', 'like_full', 'like_only')
REFERENCES = ('compact_calibrated', 'e3_calibrated', 'e3_compact_fusion')
CAP = .70


def calibration_weights(report, seed):
    record = next(row for row in report['coefficients'] if row['seed'] == seed)
    keys = ('intercept', 'e3_logit_weight', 'compact_logit_weight')
    return {name: torch.tensor([values[key] for key in keys], dtype=torch.float32)
            for name, values in record['weights'].items()}


def select(scores, count):
    mask = np.zeros(len(scores), dtype=bool)
    mask[np.argsort(-scores, kind='stable')[:count]] = True
    return mask


def replace(low, high, selected, like_only):
    logits = low.copy()
    if like_only:
        logits[selected, LIKE] = high[selected, LIKE]
    else:
        logits[selected] = high[selected]
    return logits


def guard(point, e3):
    return (point['task_bce']['is_like'] <= e3['task_bce']['is_like'] + .001
            and point['like_ap'] >= e3['like_ap'] - .005)


class Cascade:
    def __init__(self, fusion, weights):
        self.fusion = fusion
        self.weights = weights
        self.head = None

    def input_features(self, raw, calibrated, ids, stats):
        store = self.fusion.store
        known = ids != [len(store.train_users), len(store.train_videos)]
        return np.column_stack((calibrated, known, stats))

    def offline(self, raw):
        high, low = arrays(self.fusion, raw)
        e3_offset, e3_scale, _ = self.weights['e3_calibrated'].numpy()
        compact_offset, _, compact_scale = self.weights['compact_calibrated'].numpy()
        calibrated = low * compact_scale + compact_offset
        ids, stats = summary_inputs(self.fusion.registry, raw)
        return calibrated, high * e3_scale + e3_offset, self.input_features(raw, calibrated, ids, stats)

    def score(self, features, policy):
        gains = self.head(torch.from_numpy(features)).numpy()
        return gains.mean(1) if policy == 'macro_full' else gains[:, LIKE]

    def run(self, raw, policy, cutoff=None, override=None):
        if policy in REFERENCES:
            return self.fusion.predict(raw, policy, self.weights)
        ids, stats = summary_inputs(self.fusion.registry, raw)
        logits = self.fusion.compact(torch.from_numpy(ids), torch.from_numpy(stats))
        offset, _, scale = self.weights['compact_calibrated']
        output = logits * scale + offset
        mask = override
        if policy in ROUTES:
            scores = self.score(self.input_features(raw, output.numpy(), ids, stats), policy)
            if override is None:
                mask = scores > cutoff
        indices = np.flatnonzero(mask)
        if len(indices):
            features = self.fusion.store.rich(raw[indices], ids[indices])
            offset, scale, _ = self.weights['e3_calibrated']
            if policy.endswith('_only'):
                output[indices, LIKE] = forward_like(self.fusion.e3, features) * scale[LIKE] + offset[LIKE]
            else:
                output[indices] = self.fusion.e3(features) * scale + offset
        return output


def points(cascade, raw, labels, values, tasks, seed, routing, validation=False, locked=None):
    low, high, features = values
    e3 = quality(labels, high, tasks)
    initial_losses = losses(labels, low)
    gains = initial_losses - losses(labels, high)
    rows, plans, paired = [], {}, {}

    def register(key, policy, selected, mode, target, cutoff=None, oracle=False):
        like_only = policy.endswith('_only')
        logits = replace(low, high, selected, like_only)
        metrics = quality(labels, logits, tasks)
        calls = int(selected.sum())
        objective = gains[:, LIKE] if like_only else gains.mean(1)
        max_gain = objective[select(objective, calls)].sum() if calls else 0.
        rows.append(dict(key=key, policy=policy, mode=mode, budget=target, e3_calls=calls,
                         e3_fraction=float(selected.mean()), cutoff=cutoff,
                         like_guardrails_pass=bool(guard(metrics, e3)), **metrics,
                         oracle_gain_recovered=float(objective[selected].sum() / max_gain) if max_gain > 0 else None))
        if not oracle:
            plans[key] = (policy, cutoff, selected if mode == 'matched' else None)
        if mode == 'matched' and policy in (*ROUTES, 'random_full', 'random_only') and target in RATES:
            paired[policy, target] = losses(labels, logits).mean(1)
        if not oracle:
            np.testing.assert_allclose(cascade.run(raw[:512], policy, cutoff,
                                                   selected[:512] if mode == 'matched' else None).numpy(),
                                       logits[:512], rtol=2e-5, atol=3e-5)

    scores = {policy: cascade.score(features, policy) for policy in ROUTES}
    if validation:
        for target in RATES:
            for policy in ROUTES:
                cutoff = float(np.quantile(scores[policy], 1 - target))
                register(f'{policy}:{target}', policy, scores[policy] > cutoff, 'live', target, cutoff)
    else:
        random = np.random.default_rng(seed + 101099).random(len(raw))
        for target in (*RATES, 1.):
            calls = int(target * len(raw))
            for policy, rank in {**scores, 'random_full': random, 'random_only': random,
                                 'oracle_full': gains.mean(1), 'oracle_only': gains[:, LIKE]}.items():
                if target == 1 and policy not in ('macro_full', 'like_only'):
                    continue
                register(f'{policy}:{target}', policy, select(rank, calls), 'matched', target,
                         oracle=policy.startswith('oracle'))
        for name, choice in locked.items():
            policy, cutoff = choice['policy'], choice['cutoff']
            register(name, policy, scores[policy] > cutoff, 'live', choice['budget'], cutoff)

    plans.update({name: (name, None, None) for name in REFERENCES})
    if validation:
        del plans['e3_compact_fusion']
    for name in plans:
        if name not in REFERENCES:
            continue
        ref_logits = low if name == 'compact_calibrated' else high
        if name == 'e3_compact_fusion':
            raw_high, raw_low = arrays(cascade.fusion, raw)
            a, b, c = cascade.weights[name].numpy()
            ref_logits = raw_high * b + raw_low * c + a
        metrics = quality(labels, ref_logits, tasks)
        calls = 0 if name == 'compact_calibrated' else len(raw)
        rows.append(dict(key=name, policy=name, mode='reference', budget=calls / len(raw),
                         e3_calls=calls, e3_fraction=calls / len(raw), like_guardrails_pass=bool(guard(metrics, e3)),
                         **metrics))

    for size, count in (((1024, 28),) if validation else ((1, 320), (1024, 64))):
        rng = np.random.default_rng(seed + size)
        indices = [rng.choice(len(raw), size=size, replace=False) for _ in range(count)]
        batches = [(raw[idx], idx) for idx in indices]
        functions = {
            name: (lambda batch, idx, policy=policy, cutoff=cutoff, mask=mask:
                   cascade.run(batch, policy, cutoff, mask[idx] if mask is not None else None))
            for name, (policy, cutoff, mask) in plans.items()
        }
        timing = routing.profile(functions, batches, seed)
        for row in rows:
            if row['key'] in timing:
                row.setdefault('timing_us', {})[str(size)] = timing[row['key']]
    now = {point['key']: point for point in rows}
    e3_p50 = now['e3_calibrated']['timing_us']['1024']['p50_us']
    for row in rows:
        if 'timing_us' in row:
            row['batch_p50_fraction_of_e3'] = row['timing_us']['1024']['p50_us'] / e3_p50
    if validation:
        feasible = [row for row in rows if row['mode'] == 'live' and row['batch_p50_fraction_of_e3'] <= CAP]
        guarded = [row for row in feasible if row['like_guardrails_pass']]
        choices = {}
        if feasible:
            choices['locked_macro'] = min(feasible, key=lambda row: row['macro_bce'])
            choices['locked_like'] = (min(guarded, key=lambda row: row['macro_bce']) if guarded else
                                      min(feasible, key=lambda row: row['task_bce']['is_like']))
        return rows, choices
    return rows, paired


def main(args):
    roles = ('controller_train', 'controller_validation', 'final_test')
    Registry, keys, tasks, aligned, randomized, reference = load_cohorts(args, roles)
    folder = Path(__file__).resolve().parent / 'results'
    pilot = json.loads((folder / 'summary_expert.json').read_text())
    calibrated = json.loads((folder / 'compact_e3_fusion.json').read_text())
    expected = {(row['seed'], row['cohort']): row for row in calibrated['rows']}
    routing = load_script('routing', args.outputs / 'exp004_router_efficiency/run_experiment.py')
    context = load_script('context', args.outputs / 'exp003_context_predictor/run_experiment.py')
    seeds = (42, 43, 44)
    checks, results, bootstraps = [], [], {}
    torch.set_num_threads(4)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with threadpool_limits(limits=4):
        for seed in seeds:
            prior = next(row for row in pilot['rows'] if row['seed'] == seed)['training']['multitask']
            checkpoint = folder / prior['checkpoint']
            if hashlib.sha256(checkpoint.read_bytes()).hexdigest() != prior['sha256']:
                raise ValueError('Compact checkpoint hash differs from Exp010 pilot.')
            registry = Registry(args.early, seed, args.outputs / 'models')
            cascade = Cascade(Fusion(registry, checkpoint), calibration_weights(calibrated, seed))
            data = aligned.loc[aligned.seed == seed]
            frames = [data.loc[data.role == role] for role in roles]
            train, val, standard = frames
            if train.time_ms.max() >= val.time_ms.min() or val.time_ms.max() >= min(
                    standard.time_ms.min(), randomized.time_ms.min()):
                raise ValueError('Expected strict chronological separation of router development and evaluation.')
            inputs = [(f[list(keys)].to_numpy(dtype=np.int64), f[list(tasks)].to_numpy()) for f in frames[:2]]
            with torch.inference_mode():
                values = [cascade.offline(raw) for raw, _ in inputs]
                targets = [losses(y, low) - losses(y, high)
                           for (_, y), (low, high, _) in zip(inputs, values, strict=True)]
            predict, parameter_count = context.fit_head('linear_5', values[0][2], targets[0], values[1][2], targets[1], seed)
            cascade.head = inspect.getclosurevars(predict).nonlocals['head']
            checkpoint_path = args.output.parent / 'compact_router_checkpoints' / f'seed{seed}.pt'
            checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(cascade.head.state_dict(), checkpoint_path)
            with torch.inference_mode():
                grid, choices = points(cascade, *inputs[1], values[1], tasks, seed, routing, validation=True)
                checks.append(dict(seed=seed, parameters=parameter_count, training_rows=len(train),
                                   grid=grid, selected=choices,
                                   checkpoint=checkpoint_path.relative_to(args.output.parent).as_posix(),
                                   sha256=hashlib.sha256(checkpoint_path.read_bytes()).hexdigest()))
                for cohort, frame in [('standard_reused', standard), ('random_new', randomized)]:
                    raw, labels = frame[list(keys)].to_numpy(dtype=np.int64), frame[list(tasks)].to_numpy()
                    rows, paired = points(cascade, raw, labels, cascade.offline(raw), tasks, seed, routing, locked=choices)
                    for row in rows:
                        if row['policy'] in REFERENCES:
                            reference_value = expected[seed, cohort]['metrics'][row['policy']]['macro_bce']
                            np.testing.assert_allclose(row['macro_bce'], reference_value, atol=1e-8, rtol=0)
                    results.append(dict(seed=seed, cohort=cohort, requests=len(frame), points=rows))
                    for policy in ROUTES:
                        random = 'random_only' if policy == 'like_only' else 'random_full'
                        for rate in RATES:
                            tag = (cohort, policy, rate)
                            if tag not in bootstraps:
                                bootstraps[tag] = (raw[:, 0].copy(), [])
                            users, deltas = bootstraps[tag]
                            np.testing.assert_array_equal(raw[:, 0], users)
                            deltas.append(paired[policy, rate] - paired[random, rate])
                    print(f'Seed {seed}, {cohort}: matched sweep and validation-locked policies complete.', flush=True)
    intervals = [dict(cohort=cohort, policy=policy, budget=rate,
                      macro_bce_delta_vs_random_ci95=routing.cluster_ci(deltas, users, 1010))
                 for (cohort, policy, rate), (users, deltas) in bootstraps.items()]
    args.output.write_text(json.dumps(dict(rates=RATES, validation_cap=CAP, validation=checks, rows=results,
                                          paired_vs_random=intervals,
                                          randomized_fingerprint=reference['fresh_fingerprint']),
                                      indent=2, allow_nan=False) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ('outputs', 'early', 'standard', 'random', 'output'):
        parser.add_argument('--' + flag, required=True, type=Path)
    main(parser.parse_args())
