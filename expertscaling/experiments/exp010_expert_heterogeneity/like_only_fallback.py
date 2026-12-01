"""Compare full E3 and true like-only E3 under identical cascade decisions."""

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import average_precision_score
from threadpoolctl import threadpool_limits
from torch.nn.functional import linear

from oracle_diagnostic import load_cohorts, load_script, losses


RATES = (.0, .05, .10, .15, .20, .25, .30, .40, .50, .60, .75, .90, 1.0)
LIKE = 1
CAP = .70
MODES = ('full_e3', 'full_e3_keep_like', 'like_only_e3')


def forward_like(model, features):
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
    dim = user.shape[1]
    head = slice(LIKE * dim, (LIKE + 1) * dim)
    query = linear(torch.cat((user, video), dim=1), model.query.weight[head], model.query.bias[head]).unsqueeze(1)
    keys = model.key(history)
    scores = query.bmm(keys.transpose(1, 2)) / math.sqrt(dim)
    weights = scores.masked_fill(~valid.unsqueeze(1), torch.finfo(keys.dtype).min)
    summary = weights.softmax(dim=-1).bmm(history).squeeze(1)
    interaction = torch.cat((user, video, user * video, (user - video).abs(), features[:, 2:10]), dim=1)
    return (torch.cat((model.shared(interaction), summary), dim=-1) * model.head_weight[LIKE]).sum(-1) + model.head_bias[LIKE]


class Cascade:
    def __init__(self, registry):
        self.store = registry.store
        self.e1 = registry.load('e1_product')
        self.e2 = registry.load('e2')
        self.e3 = registry.load('e3')
        self.head = registry.load('exp009_cascade_5')

    def prepare(self, raw):
        ids = self.store.ids(raw)
        logits = self.e1(torch.from_numpy(ids))
        known = ids != [len(self.store.train_users), len(self.store.train_videos)]
        return ids, logits, self.head(torch.cat((logits, torch.from_numpy(known)), dim=1)).numpy()

    def cascade(self, raw, mode, cutoff, mask=None):
        ids, result, gain = self.prepare(raw)
        selected = gain[:, LIKE] > cutoff
        if mask is not None:
            selected = mask
        if selected.any():
            rows = np.flatnonzero(selected)
            if mode == 'full_e3':
                result[rows] = self.e3(self.store.rich(raw[rows], ids[rows]))
            else:
                result[rows, LIKE] = self.fallback(raw[rows], mode, ids[rows])
        return result

    def fallback(self, raw, mode, ids=None):
        rich = self.store.rich(raw, ids)
        if mode == 'like_only_e3':
            return forward_like(self.e3, rich)
        return (self.e2 if mode == 'full_e2_keep_like' else self.e3)(rich)[:, LIKE]

    def arrays(self, raw, include_e2=False):
        low, high, scores, middle = [], [], [], []
        for part in np.array_split(raw, (len(raw) + 4095) // 4096):
            ids, logits, gains = self.prepare(part)
            features = self.store.rich(part, ids)
            low.append(logits.numpy())
            high.append(self.e3(features).numpy())
            scores.append(gains[:, LIKE])
            if include_e2:
                middle.append(self.e2(features).numpy())
        return np.concatenate(low), np.concatenate(high), np.concatenate(scores), np.concatenate(middle) if middle else None


def quality(labels, logits, tasks):
    value = losses(labels, logits)
    return dict(macro_bce=float(value.mean()), task_bce=dict(zip(tasks, value.mean(0).tolist(), strict=True)),
                like_ap=float(average_precision_score(labels[:, LIKE], logits[:, LIKE])))


def replaced(low, high, mask, mode):
    output = low.copy()
    if mode == 'full_e3':
        output[mask] = high[mask]
    else:
        output[mask, LIKE] = high[mask, LIKE]
    return output


def called(scores, cutoff):
    return scores > cutoff


def tune(cascade, raw, labels, tasks, seed, profile):
    low, high, scores, _ = cascade.arrays(raw)
    e3 = quality(labels, high, tasks)
    rng = np.random.default_rng(seed + 1010)
    batches = [(raw[rng.choice(len(raw), size=1024, replace=False)], None) for _ in range(26)]
    functions = {'e3': lambda batch, _: cascade.e3(cascade.store.rich(batch))}
    grid = []
    for i, rate in enumerate(RATES):
        cutoff = float(np.nextafter(scores.min(), np.float32(-np.inf))) if rate == 1 else float(np.quantile(scores, 1 - rate))
        mask = called(scores, cutoff)
        point = quality(labels, replaced(low, high, mask, 'like_only_e3'), tasks)
        guarded = point['task_bce']['is_like'] <= e3['task_bce']['is_like'] + .001 and point['like_ap'] >= e3['like_ap'] - .005
        grid.append(dict(key=str(i), target_fraction=rate, cutoff=cutoff, realized_fraction=float(mask.mean()),
                         like_guardrails_pass=bool(guarded), **point))
        functions[str(i)] = lambda batch, _, cutoff=cutoff: cascade.cascade(batch, 'like_only_e3', cutoff)
    timing = profile(functions, batches, seed)
    for row in grid:
        row['batch_p50_ms'] = timing[row['key']]['p50_us'] / 1000
        row['batch_p50_fraction_of_e3'] = timing[row['key']]['p50_us'] / timing['e3']['p50_us']
    feasible = [row for row in grid if row['batch_p50_fraction_of_e3'] <= CAP]
    guarded = [row for row in feasible if row['like_guardrails_pass']]
    if guarded:
        chosen = min(guarded, key=lambda row: row['macro_bce'])
    elif feasible:
        chosen = min(feasible, key=lambda row: row['task_bce']['is_like'])
    else:
        chosen = min(grid, key=lambda row: row['batch_p50_fraction_of_e3'])
    return dict(grid=grid, selected=chosen, e3_reference=e3, e3_batch_p50_ms=timing['e3']['p50_us'] / 1000)


def measure(cascade, raw, mask, cutoff, seed, profile, replay):
    modes = (*MODES, 'full_e2_keep_like') if replay else MODES
    functions = {mode: (lambda batch, override, mode=mode: cascade.cascade(batch, mode, cutoff, override))
                 for mode in modes}
    functions['always_e3'] = lambda batch, _: cascade.e3(cascade.store.rich(batch))
    timings = {}
    for size, trials in ((1, 500), (1024, 120)):
        rng = np.random.default_rng(seed + size)
        indices = [rng.choice(len(raw), size=size, replace=False) for _ in range(trials)]
        batches = [(raw[idx], mask[idx] if replay else None) for idx in indices]
        picks = [raw[idx][mask[idx]] for idx in indices if mask[idx].any()]
        full = profile(functions, batches, seed)
        upgraded = profile({mode: (lambda part, _, mode=mode: cascade.fallback(part, mode))
                            for mode in ('full_e3_keep_like', 'like_only_e3')},
                           [(part, None) for part in picks], seed) if picks else None
        timings[str(size)] = dict(trials=trials, timing_us=full,
                                  sampled_upgrade_fraction=float(np.mean([mask[idx].mean() for idx in indices])),
                                  upgraded_subbatch_trials=len(picks), upgraded_subbatch_timing_us=upgraded)
    return timings


def evaluate(cascade, frame, keys, tasks, cutoff, seed, cohort, profile, reference):
    raw = frame[list(keys)].to_numpy(dtype=np.int64)
    labels = frame[list(tasks)].to_numpy()
    low, high, scores, middle = cascade.arrays(raw, include_e2=True)
    reference_points = {row['policy']: row for row in reference['quality']
                        if row['seed'] == seed and row['cohort'] == cohort}
    baselines = dict(e1=quality(labels, low, tasks), e2=quality(labels, middle, tasks), e3=quality(labels, high, tasks))
    for policy, name in [('E1', 'e1'), ('E3', 'e3')]:
        np.testing.assert_allclose(baselines[name]['macro_bce'], reference_points[policy]['macro_bce'], atol=1e-8, rtol=0)
    options = {}
    oracle_gains = losses(labels, low)[:, LIKE] - losses(labels, high)[:, LIKE]
    for label in ('fixed_20pct', 'validation_cutoff'):
        replay = label == 'fixed_20pct'
        fixed_cutoff = cutoff
        if replay:
            selected = np.argsort(-scores, kind='stable')[:int(len(raw) * .20)]
            mask = np.zeros(len(raw), dtype=bool)
            mask[selected] = True
            fixed_cutoff = float(scores[selected[-1]])
        else:
            mask = called(scores, cutoff)
        parity_max = 0.0
        outputs = {mode: [] for mode in MODES}
        for idx in np.array_split(np.arange(len(raw)), (len(raw) + 1023) // 1024):
            for mode in MODES:
                outputs[mode].append(cascade.cascade(raw[idx], mode, fixed_cutoff, mask[idx] if replay else None))
            left, right = outputs['full_e3_keep_like'][-1], outputs['like_only_e3'][-1]
            torch.testing.assert_close(left, right, rtol=1e-5, atol=2e-6)
            parity_max = max(parity_max, float((left - right).abs().max()))
        metrics = {mode: quality(labels, torch.cat(parts).numpy(), tasks) for mode, parts in outputs.items()}
        for mode in MODES:
            expected = quality(labels, replaced(low, high, mask, mode), tasks)
            np.testing.assert_allclose(metrics[mode]['macro_bce'], expected['macro_bce'], atol=1e-8, rtol=0)
        if replay:
            metrics['full_e2_keep_like'] = quality(labels, replaced(low, middle, mask, 'full_e2_keep_like'), tasks)
        calls = int(mask.sum())
        available = float(np.sort(np.maximum(oracle_gains, 0))[-calls:].sum()) if calls else 0
        options[label] = dict(calls=calls, coverage=float(mask.mean()), cutoff=fixed_cutoff,
                              max_abs_paired_logit_difference=parity_max, quality=metrics,
                              beneficial_like_upgrade_precision=float((oracle_gains[mask] > 0).mean()) if calls else None,
                              like_oracle_gain_recovered=float(oracle_gains[mask].sum() / available) if available else None,
                              timing=measure(cascade, raw, mask, fixed_cutoff, seed, profile, replay))
    return dict(seed=seed, cohort=cohort, requests=len(raw), baselines=baselines, comparisons=options)


def main(args):
    Registry, keys, tasks, aligned, randomized, reference = load_cohorts(args, ('controller_validation', 'final_test'))
    out = args.outputs.resolve()
    profile = load_script('routing', out / 'exp004_router_efficiency/run_experiment.py').profile
    torch.set_num_threads(4)
    results, validation = [], []
    with threadpool_limits(limits=4), torch.inference_mode():
        for seed in (42, 43, 44):
            cascade = Cascade(Registry(args.early, seed, out / 'models'))
            frames = aligned[aligned.seed == seed]
            dev = frames[frames.role == 'controller_validation']
            tuned = tune(cascade, dev[list(keys)].to_numpy(dtype=np.int64), dev[list(tasks)].to_numpy(),
                         tasks, seed, profile)
            validation.append(dict(seed=seed, **tuned))
            print(f'Seed {seed}: locked validation cutoff at {tuned["selected"]["realized_fraction"]:.1%}.', flush=True)
            for cohort, frame in [('standard_reused', frames[frames.role == 'final_test']), ('random_new', randomized)]:
                results.append(evaluate(cascade, frame, keys, tasks, tuned['selected']['cutoff'], seed, cohort,
                                        profile, reference))
                print(f'Seed {seed}, {cohort}: matched-mask quality, execution parity, and timing verified.', flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(dict(validation_latency_cap=CAP, validation=validation, rows=results,
                                          randomized_fingerprint=reference['fresh_fingerprint']),
                                      indent=2, allow_nan=False) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ('outputs', 'early', 'standard', 'random', 'output'):
        parser.add_argument('--' + flag, required=True, type=Path)
    main(parser.parse_args())
