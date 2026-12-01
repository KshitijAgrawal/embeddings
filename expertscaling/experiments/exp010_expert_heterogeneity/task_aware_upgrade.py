"""Use Tiny 13's predicted task gains to select which E3 scores replace Compact."""

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits
from torch.nn.functional import linear

from compact_e3_fusion import Fusion
from compact_router_followup import RouterSuite
from compact_routing_sweep import RATES, calibration_weights, guard, select
from like_only_fallback import quality
from oracle_diagnostic import load_cohorts, load_script, losses
from summary_expert import summary_inputs


MODES = ('macro_full', 'max_full', 'task_aware_full_execution', 'task_aware_selective_execution')
REFERENCES = ('compact_calibrated', 'e3_calibrated')


def shared_attention_inputs(model, features):
    ids = features[:, :2].long()
    user = model.embedding_dropout(model.user(ids[:, 0]))
    video = model.embedding_dropout(model.video(ids[:, 1] + 1))
    rows, ages = features[:, 10:50].long(), features[:, 50:]
    valid = rows.ne(0)
    signals = model.signals[rows]
    observed = (ages > 30).unsqueeze(-1) & signals[..., 4:].bool()
    outcomes = signals[..., :4] * observed
    age = ages.log1p().unsqueeze(-1) / 10
    history = model.video((model.event_videos[rows] - 1).clamp_min(0))
    history = (history + model.event_projection(torch.cat((outcomes, age, observed), dim=-1))) * valid.unsqueeze(-1)
    keys = model.key(history)
    interaction = torch.cat((user, video, user * video, (user - video).abs(), features[:, 2:10]), dim=1)
    shared = model.shared(interaction)
    return torch.cat((user, video), dim=1), keys, valid, history, shared


def selective_scores(model, features, tasks):
    """Score only marked tasks, with one shared history/trunk computation per row."""
    if tasks.all():
        return model(features)
    query_inputs, keys, valid, history, shared = shared_attention_inputs(model, features)
    output = shared.new_zeros((len(shared), tasks.shape[1]))
    width = keys.shape[-1]
    for task in range(tasks.shape[1]):
        active = np.flatnonzero(tasks[:, task])
        if not len(active):
            continue
        weights = slice(task * width, (task + 1) * width)
        query = linear(query_inputs[active], model.query.weight[weights], model.query.bias[weights]).unsqueeze(1)
        scores = query.bmm(keys[active].transpose(1, 2)) / math.sqrt(width)
        attention = scores.masked_fill(~valid[active].unsqueeze(1), torch.finfo(scores.dtype).min)
        context = attention.softmax(dim=-1).bmm(history[active]).squeeze(1)
        value = torch.cat((shared[active], context), dim=-1)
        output[active, task] = (value * model.head_weight[task]).sum(-1) + model.head_bias[task]
    return output


class TaskAware(RouterSuite):
    def raw_gains(self, features):
        return self.heads['tiny13'](torch.from_numpy(features)).numpy()

    def serve(self, raw, policy, cutoff=None, override=None, selective_forward=selective_scores):
        if policy in REFERENCES:
            return self.fusion.predict(raw, policy, self.weights)
        ids, stats = summary_inputs(self.fusion.registry, raw)
        low = self.low(ids, stats)
        gains = self.raw_gains(self.input_features(raw, low.numpy(), ids, stats))
        if policy == 'macro_full':
            ranks = gains.mean(1)
        else:
            ranks = gains.max(1)
        if override is None:
            calls = ranks > cutoff
            task_mask = calls[:, None] & ((gains > 0) if policy.startswith('task_aware') else True)
            task_mask = np.broadcast_to(task_mask, gains.shape)
        else:
            task_mask = override
        rows = np.flatnonzero(task_mask.any(1))
        if len(rows):
            rich = self.fusion.store.rich(raw[rows], ids[rows])
            requested = task_mask[rows]
            high = (selective_forward(self.fusion.e3, rich, requested) if policy == 'task_aware_selective_execution'
                    else self.fusion.e3(rich))
            offset, scale, _ = self.weights['e3_calibrated']
            low[rows] = torch.where(torch.from_numpy(requested), high * scale + offset, low[rows])
        return low


def evaluate(suite, frame, keys, tasks, seed, profile, cutoff, previous):
    raw = frame[list(keys)].to_numpy(dtype=np.int64)
    labels = frame[list(tasks)].to_numpy()
    low, high, features = suite.offline(raw)
    prediction = suite.raw_gains(features)
    maximum = prediction.max(1)
    positive = prediction > 0
    before = losses(labels, low)
    actual_gain = before - losses(labels, high)
    e3 = quality(labels, high, tasks)
    points, plans, deltas = [], {}, {}

    def append(key, policy, mask, group, target=None, live_cutoff=None):
        selected = mask.any(1)
        masks_per_row = mask.sum(1)
        logits = np.where(mask, high, low)
        outcome = quality(labels, logits, tasks)
        net_gain = (actual_gain * mask).mean(1)
        estimates = suite.serve(raw[:1024], policy, cutoff=live_cutoff,
                                override=mask[:1024] if group == 'matched' else None)
        np.testing.assert_allclose(estimates.numpy(), logits[:1024], rtol=2e-5, atol=3e-5)
        points.append(dict(key=key, policy=policy, group=group, target_budget=target, cutoff=live_cutoff,
                           e3_calls=int(selected.sum()), e3_fraction=float(selected.mean()),
                           task_replacement_fraction=dict(zip(tasks, mask.mean(0).tolist(), strict=True)),
                           request_counts_by_tasks=np.bincount(masks_per_row, minlength=4).tolist(),
                           beneficial_request_precision=float((net_gain[selected] > 0).mean()) if selected.any() else None,
                           beneficial_task_precision=float((actual_gain[mask] > 0).mean()) if mask.any() else None,
                           like_guardrails_pass=bool(guard(outcome, e3)), **outcome))
        plans[key] = (policy, live_cutoff, mask if group == 'matched' else None)
        deltas[key] = -net_gain

    for rate in RATES:
        count = int(rate * len(raw))
        chosen = select(maximum, count) & (maximum > 0)
        macro = select(prediction.mean(1), int(chosen.sum()))
        masks = (np.broadcast_to(macro[:, None], prediction.shape),
                 np.broadcast_to(chosen[:, None], prediction.shape),
                 positive & chosen[:, None], positive & chosen[:, None])
        for mode, mask in zip(MODES, masks, strict=True):
            append(f'{mode}:{rate}', mode, mask, 'matched', rate)
        if chosen.sum() == count:
            reference = next(row for row in previous['points'] if row['key'] == f'tiny13_macro:{rate}')
            measured = next(row for row in points if row['key'] == f'macro_full:{rate}')
            np.testing.assert_allclose(measured['macro_bce'], reference['macro_bce'], atol=1e-8, rtol=0)

    for name, gate in [('any_positive', 0.), ('validation_20pct', cutoff)]:
        chosen = maximum > gate
        for mode in MODES[1:]:
            mask = positive & chosen[:, None] if mode.startswith('task_aware') else np.broadcast_to(
                chosen[:, None], prediction.shape)
            append(f'{mode}:{name}', mode, mask, name, live_cutoff=gate)
    for name, logits in zip(REFERENCES, (low, high), strict=True):
        outcome = quality(labels, logits, tasks)
        rows = len(raw) if name == 'e3_calibrated' else 0
        plans[name] = (name, None, None)
        points.append(dict(key=name, policy=name, group='reference', e3_calls=rows, e3_fraction=rows / len(raw),
                           like_guardrails_pass=bool(guard(outcome, e3)), **outcome))

    for size, trials in ((1, 320), (1024, 70)):
        rng = np.random.default_rng(seed + size)
        indices = [rng.choice(len(raw), size=size, replace=False) for _ in range(trials)]
        samples = [(raw[idx], idx) for idx in indices]
        functions = {key: (lambda batch, idx, policy=policy, gate=gate, mask=mask:
                           suite.serve(batch, policy, gate, mask[idx] if mask is not None else None))
                     for key, (policy, gate, mask) in plans.items()}
        measured = profile(functions, samples, seed)
        for point in points:
            point.setdefault('timing_us', {})[str(size)] = measured[point['key']]
    paired = {str(rate): {
        'selective_minus_macro_bce': deltas[f'task_aware_full_execution:{rate}'] - deltas[f'macro_full:{rate}'],
        'selective_minus_max_full_bce': deltas[f'task_aware_full_execution:{rate}'] - deltas[f'max_full:{rate}']}
        for rate in RATES}
    return points, paired


def checked_load(path, expected):
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError(f'Unexpected checkpoint hash for {path}.')
    return path


def main(args):
    Registry, keys, tasks, aligned, random, reference = load_cohorts(args, ('controller_validation', 'final_test'))
    folder = Path(__file__).resolve().parent / 'results'
    pilot = json.loads((folder / 'summary_expert.json').read_text())
    calibration = json.loads((folder / 'compact_e3_fusion.json').read_text())
    previous = json.loads((folder / 'compact_router_followup.json').read_text())
    recorded = {(entry['seed'], entry['cohort']): entry for entry in previous['rows']}
    router = load_script('routing', args.outputs / 'exp004_router_efficiency/run_experiment.py')
    outputs, validation_cutoffs, paired = [], [], {}
    torch.set_num_threads(4)
    with threadpool_limits(limits=4), torch.inference_mode():
        for seed in (42, 43, 44):
            registry = Registry(args.early, seed, args.outputs / 'models')
            compact = next(row for row in pilot['rows'] if row['seed'] == seed)['training']['multitask']
            model = checked_load(folder / compact['checkpoint'], compact['sha256'])
            suite = TaskAware(Fusion(registry, model), calibration_weights(calibration, seed))
            tiny = next(row for row in previous['training'] if row['seed'] == seed)['models']['tiny13']
            state = checked_load(folder / tiny['path'], tiny['sha256'])
            head = torch.nn.Sequential(torch.nn.Linear(13, 16), torch.nn.ReLU(), torch.nn.Linear(16, 3)).eval()
            head.load_state_dict(torch.load(state, weights_only=True, map_location='cpu'))
            suite.heads['tiny13'] = head
            seed_data = aligned[aligned.seed == seed]
            valid = seed_data[seed_data.role == 'controller_validation']
            standard = seed_data[seed_data.role == 'final_test']
            if valid.time_ms.max() >= min(standard.time_ms.min(), random.time_ms.min()):
                raise ValueError('Validation must precede both evaluation cohorts.')
            validation_raw = valid[list(keys)].to_numpy(dtype=np.int64)
            *_, val_features = suite.offline(validation_raw)
            cutoff = max(0., float(np.quantile(suite.raw_gains(val_features).max(1), .80)))
            validation_cutoffs.append(dict(seed=seed, cutoff=cutoff, tiny13_sha256=tiny['sha256']))
            for cohort, frame in [('standard_reused', standard), ('random_new', random)]:
                rows, pairs = evaluate(suite, frame, keys, tasks, seed, router.profile, cutoff, recorded[seed, cohort])
                outputs.append(dict(seed=seed, cohort=cohort, requests=len(frame), points=rows))
                user_ids = frame[keys[0]].to_numpy()
                for rate, deltas in pairs.items():
                    for key, delta in deltas.items():
                        users, loss = paired.setdefault((cohort, rate, key), (user_ids, []))
                        np.testing.assert_array_equal(user_ids, users)
                        loss.append(delta)
                print(f'Seed {seed}, {cohort}: task-aware call counts, output parity, and timing verified.',
                      flush=True)
    intervals = [dict(cohort=cohort, budget=float(rate), comparison=name,
                      macro_bce_delta_ci95=router.cluster_ci(delta, users, 101002))
                 for (cohort, rate, name), (users, delta) in paired.items()]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(dict(rows=outputs, validation=validation_cutoffs, paired=intervals,
                                          randomized_fingerprint=reference['fresh_fingerprint']),
                                      indent=2, allow_nan=False) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ('outputs', 'early', 'standard', 'random', 'output'):
        parser.add_argument('--' + flag, required=True, type=Path)
    main(parser.parse_args())
