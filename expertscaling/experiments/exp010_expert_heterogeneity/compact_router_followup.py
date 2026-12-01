"""Profile the gain head and compare linear, E1-style, and direct Compact routing."""

import argparse
import hashlib
import inspect
import json
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from compact_e3_fusion import Fusion
from compact_routing_sweep import Cascade, RATES, calibration_weights, guard, replace, select
from like_only_fallback import LIKE, forward_like, quality
from oracle_diagnostic import load_cohorts, load_script, losses
from summary_expert import summary_inputs


# Each policy names the gain head, rank reduction, and execution plan.
POLICIES = {
    'linear_macro': ('linear13', 'macro', 'cascade'),
    'linear_like_full': ('linear13', 'like', 'cascade'),
    'linear_like_only': ('linear13', 'like', 'like_only'),
    'tiny5_macro': ('tiny5', 'macro', 'cascade'),
    'tiny5_like_full': ('tiny5', 'like', 'cascade'),
    'tiny5_like_only': ('tiny5', 'like', 'like_only'),
    'tiny13_macro': ('tiny13', 'macro', 'cascade'),
    'direct59_macro': ('direct59', 'macro', 'direct'),
    'random_full': (None, None, 'cascade'),
    'random_only': (None, None, 'like_only'),
}
TIMED = ('linear_macro', 'tiny5_macro', 'tiny5_like_only', 'tiny13_macro', 'direct59_macro', 'random_full')
LIVE = ('linear_macro', 'tiny5_macro', 'tiny5_like_only', 'direct59_macro')


class RouterSuite(Cascade):
    def __init__(self, fusion, weights):
        super().__init__(fusion, weights)
        self.heads = {}
        self.history_length = np.count_nonzero(fusion.store.events, axis=1).astype(np.float32) / 40
        self.embeddings = (fusion.compact.user.weight.detach().numpy(), fusion.compact.video.weight.detach().numpy())

    def low(self, ids, stats):
        logits = self.fusion.compact(torch.from_numpy(ids), torch.from_numpy(stats))
        offset, _, scale = self.weights['compact_calibrated']
        return logits * scale + offset

    def direct_features(self, raw, ids, stats):
        from runtime.feature_store import lookup

        store = self.fusion.store
        known = ids != [len(store.train_users), len(store.train_videos)]
        history_idx = lookup(store.history_users, raw[:, 0])
        user, video = self.embeddings[0][ids[:, 0]], self.embeddings[1][ids[:, 1]]
        return np.column_stack((known, stats, self.history_length[history_idx], user, video, user * video))

    def design(self, raw):
        low, high, cascade = self.offline(raw)
        ids, stats = summary_inputs(self.fusion.registry, raw)
        return low, high, {'linear13': cascade, 'tiny5': cascade[:, :5].copy(), 'tiny13': cascade,
                           'direct59': self.direct_features(raw, ids, stats)}

    def rank(self, name, features, method):
        gain = self.heads[name](torch.from_numpy(features)).numpy()
        return gain.mean(1) if method == 'macro' else gain[:, LIKE]

    def decision(self, raw, head, method):
        ids, stats = summary_inputs(self.fusion.registry, raw)
        if head == 'direct59':
            features = self.direct_features(raw, ids, stats)
            logits = None
        else:
            logits = self.low(ids, stats)
            features = self.input_features(raw, logits.numpy(), ids, stats)
            if head == 'tiny5':
                features = features[:, :5].copy()
        return ids, stats, logits, self.rank(head, features, method)

    def predict_policy(self, raw, policy, mask=None, cutoff=None):
        head, method, mode = POLICIES[policy]
        if head is None:
            ids, stats = summary_inputs(self.fusion.registry, raw)
            logits = self.low(ids, stats)
        else:
            ids, stats, logits, scores = self.decision(raw, head, method)
            if mask is None:
                mask = scores > cutoff
        rows = np.flatnonzero(mask)
        if mode == 'direct':
            logits = torch.empty((len(raw), 3), dtype=torch.float32)
            compact = np.flatnonzero(~mask)
            if len(compact):
                logits[compact] = self.low(ids[compact], stats[compact])
        if len(rows):
            rich = self.fusion.store.rich(raw[rows], ids[rows])
            offset, scale, _ = self.weights['e3_calibrated']
            if mode == 'like_only':
                logits[rows, LIKE] = forward_like(self.fusion.e3, rich) * scale[LIKE] + offset[LIKE]
            else:
                logits[rows] = self.fusion.e3(rich) * scale + offset
        return logits


def upgrade_metrics(gains, mask, like_only, tasks):
    macro = gains.mean(1)
    value = gains[:, LIKE] if like_only else macro
    chosen = value[mask]
    helpful, harmful = chosen > 0, chosen < 0
    oracle = value[select(value, len(chosen))].sum()
    return dict(beneficial_precision=float(helpful.mean()), harmful_fraction=float(harmful.mean()),
                helpful_recall=float(helpful.sum() / (value > 0).sum()),
                population_beneficial_fraction=float((value > 0).mean()),
                task_precision=dict(zip(tasks, (gains[mask] > 0).mean(0).tolist(), strict=True)),
                mean_gain_per_call=float(chosen.mean()),
                mean_gain_when_helpful=float(chosen[helpful].mean()) if helpful.any() else None,
                mean_loss_when_harmful=float(-chosen[harmful].mean()) if harmful.any() else None,
                oracle_recovery=float(chosen.sum() / oracle) if oracle > 0 else None)


def evaluate(suite, raw, labels, users, tasks, seed, profile, previous, cutoffs):
    low, high, features = suite.design(raw)
    gains = losses(labels, low) - losses(labels, high)
    low_loss = losses(labels, low)
    e3 = quality(labels, high, tasks)
    old = {r['key']: r for r in previous['points']}
    rank = {key: suite.rank(head, features[head], method) for key, (head, method, _) in POLICIES.items()
            if head is not None}
    random = np.random.default_rng(seed + 101099).random(len(raw))
    rank.update(random_full=random, random_only=random)
    masks, rows, reports = {}, [], {}

    def add(key, policy, budget, mask, mode):
        like_only = POLICIES[policy][2] == 'like_only'
        logits = replace(low, high, mask, like_only)
        metrics = quality(labels, logits, tasks)
        advanced = upgrade_metrics(gains, mask, like_only, tasks) if mask.any() else {}
        rows.append(dict(key=key, policy=policy, mode=mode, budget=budget, e3_calls=int(mask.sum()),
                         coverage=float(mask.mean()), like_guardrails_pass=bool(guard(metrics, e3)), **metrics,
                         **advanced))
        masks[key] = mask
        if mode == 'matched':
            reports[policy, budget] = (low_loss - losses(labels, logits)).mean(1)
        if policy in TIMED or mode == 'live':
            cutoff = cutoffs[policy] if mode == 'live' else None
            actual = suite.predict_policy(raw[:512], policy, None if mode == 'live' else mask[:512], cutoff)
            np.testing.assert_allclose(actual.numpy(), logits[:512], rtol=2e-5, atol=3e-5)

    for rate in RATES:
        for policy, values in rank.items():
            key = f'{policy}:{rate}'
            add(key, policy, rate, select(values, int(rate * len(raw))), 'matched')
            previous_name = {'linear_macro': 'macro_full', 'linear_like_full': 'like_full',
                             'linear_like_only': 'like_only', 'random_full': 'random_full',
                             'random_only': 'random_only'}.get(policy)
            if previous_name is not None:
                np.testing.assert_allclose(rows[-1]['macro_bce'], old[f'{previous_name}:{rate}']['macro_bce'], atol=1e-8, rtol=0)
    for policy, cutoff in cutoffs.items():
        add(f'{policy}:live', policy, .20, rank[policy] > cutoff, 'live')

    f = suite.fusion
    for key, point in (('compact_calibrated', quality(labels, low, tasks)), ('e3_calibrated', e3)):
        rows.append(dict(key=key, policy=key, mode='reference', budget=float(key == 'e3_calibrated'),
                         coverage=float(key == 'e3_calibrated'), like_guardrails_pass=bool(guard(point, e3)), **point))

    overhead = {}
    for size, trials in ((1, 400), (1024, 72)):
        rng = np.random.default_rng(seed + size)
        indices = [rng.choice(len(raw), size=size, replace=False) for _ in range(trials)]
        batches = [(raw[idx], idx) for idx in indices]
        functions = {
            key: (lambda batch, idx, key=key: f.predict(batch, key, suite.weights))
            for key in ('compact_calibrated', 'e3_calibrated')
        }
        for row in rows:
            key, policy = row['key'], row['policy']
            if row['mode'] == 'live':
                functions[key] = lambda batch, _, policy=policy: suite.predict_policy(
                    batch, policy, cutoff=cutoffs[policy])
            elif row['mode'] == 'matched' and policy in TIMED:
                functions[key] = lambda batch, idx, key=key, policy=policy: suite.predict_policy(
                    batch, policy, mask=masks[key][idx])
        timing = profile(functions, batches, seed)
        for row in rows:
            if row['key'] in timing:
                row.setdefault('timing_us', {})[str(size)] = timing[row['key']]

        def decision_only(batch, head, cutoff):
            return suite.decision(batch, head, 'macro')[3] > cutoff

        raw_stages = {
            'compact_only': functions['compact_calibrated'],
            'compact_plus_linear13': lambda batch, _: decision_only(batch, 'linear13', cutoffs['linear_macro']),
            'compact_plus_tiny5': lambda batch, _: decision_only(batch, 'tiny5', cutoffs['tiny5_macro']),
            'direct59_before_expert': lambda batch, _: decision_only(batch, 'direct59', cutoffs['direct59_macro']),
        }
        staged = [(features['linear13'][idx], None) for idx in indices]
        staged_head = {'linear13_on_prepared_inputs':
                       lambda data, _: suite.rank('linear13', data, 'macro') > cutoffs['linear_macro']}
        overhead[str(size)] = dict(raw_stages_us=profile(raw_stages, batches, seed),
                                   prepared_stages_us=profile(staged_head, staged, seed))
    return dict(points=rows, overhead=overhead), reports


def fit_head(context, name, train, valid, target, val_target, seed):
    predict, count = context.fit_head('tiny_5', train[name], target, valid[name], val_target, seed)
    return inspect.getclosurevars(predict).nonlocals['head'], count


def main(args):
    roles = ('controller_train', 'controller_validation', 'final_test')
    Registry, keys, tasks, aligned, random, ref = load_cohorts(args, roles)
    folder = Path(__file__).resolve().parent / 'results'
    pilot = json.loads((folder / 'summary_expert.json').read_text())
    calibration = json.loads((folder / 'compact_e3_fusion.json').read_text())
    old = json.loads((folder / 'compact_routing_sweep.json').read_text())
    existing = {(point['seed'], point['cohort']): point for point in old['rows']}
    routing = load_script('routing', args.outputs / 'exp004_router_efficiency/run_experiment.py')
    context = load_script('context', args.outputs / 'exp003_context_predictor/run_experiment.py')
    rows, models, paired = [], [], {}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    with threadpool_limits(limits=4):
        for seed in (42, 43, 44):
            registry = Registry(args.early, seed, args.outputs / 'models')
            artifact = next(r for r in pilot['rows'] if r['seed'] == seed)['training']['multitask']
            checkpoint = folder / artifact['checkpoint']
            if hashlib.sha256(checkpoint.read_bytes()).hexdigest() != artifact['sha256']:
                raise ValueError('Compact checkpoint mismatch.')
            suite = RouterSuite(Fusion(registry, checkpoint), calibration_weights(calibration, seed))
            original = next(row for row in old['validation'] if row['seed'] == seed)
            checkpoint = folder / original['checkpoint']
            if hashlib.sha256(checkpoint.read_bytes()).hexdigest() != original['sha256']:
                raise ValueError('Original gain head checkpoint mismatch.')
            suite.heads['linear13'] = torch.nn.Linear(13, 3).eval()
            suite.heads['linear13'].load_state_dict(torch.load(checkpoint, weights_only=True, map_location='cpu'))
            data = aligned[aligned.seed == seed]
            train, valid, standard = [data[data.role == role] for role in roles]
            if train.time_ms.max() >= valid.time_ms.min() or valid.time_ms.max() >= min(
                    standard.time_ms.min(), random.time_ms.min()):
                raise ValueError('Router splits are not strictly chronological.')
            with torch.inference_mode():
                records = [suite.design(frame[list(keys)].to_numpy(dtype=np.int64)) for frame in (train, valid)]
                target, val_target = [losses(frame[list(tasks)].to_numpy(), low) - losses(frame[list(tasks)].to_numpy(), high)
                                      for frame, (low, high, _) in zip((train, valid), records, strict=True)]
            details = {}
            for name in ('tiny5', 'tiny13', 'direct59'):
                head, n = fit_head(context, name, records[0][2], records[1][2], target, val_target, seed)
                suite.heads[name] = head
                path = args.output.parent / 'compact_router_followup_checkpoints' / f'seed{seed}' / f'{name}.pt'
                path.parent.mkdir(parents=True, exist_ok=True)
                torch.save(head.state_dict(), path)
                details[name] = dict(parameters=n, path=path.relative_to(args.output.parent).as_posix(),
                                     sha256=hashlib.sha256(path.read_bytes()).hexdigest())
            with torch.inference_mode():
                cutoffs = {name: float(np.quantile(suite.rank(head, records[1][2][head], method), .8))
                           for name in LIVE for head, method, _ in [POLICIES[name]]}
                models.append(dict(seed=seed, trained_rows=len(train), validation_rows=len(valid),
                                   models=details, validation_cutoffs=cutoffs))
                print(f'Seed {seed}: trained both cascade MLPs and the direct MLP.', flush=True)
                for cohort, frame in [('standard_reused', standard), ('random_new', random)]:
                    raw, labels = frame[list(keys)].to_numpy(dtype=np.int64), frame[list(tasks)].to_numpy()
                    summary, comparisons = evaluate(suite, raw, labels, raw[:, 0], tasks, seed, routing.profile,
                                                    existing[seed, cohort], cutoffs)
                    rows.append(dict(seed=seed, cohort=cohort, requests=len(raw), **summary))
                    for policy in ('linear_macro', 'tiny5_macro', 'tiny13_macro', 'direct59_macro', 'tiny5_like_only'):
                        baseline = 'random_only' if policy.endswith('_only') else 'random_full'
                        for rate in RATES:
                            prev_users, group = paired.setdefault((cohort, policy, rate), (raw[:, 0].copy(), []))
                            np.testing.assert_array_equal(raw[:, 0], prev_users)
                            group.append(comparisons[baseline, rate] - comparisons[policy, rate])
                    print(f'Seed {seed}, {cohort}: upgrade audit, overhead, and serving benchmarks verified.', flush=True)
    intervals = [dict(cohort=cohort, policy=policy, budget=rate,
                      macro_bce_delta_vs_random_ci95=routing.cluster_ci(deltas, users, 101001))
                 for (cohort, policy, rate), (users, deltas) in paired.items()]
    args.output.write_text(json.dumps(dict(rows=rows, training=models, paired_vs_random=intervals,
                                          randomized_fingerprint=ref['fresh_fingerprint']),
                                      indent=2, allow_nan=False) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ('outputs', 'early', 'standard', 'random', 'output'):
        parser.add_argument('--' + flag, required=True, type=Path)
    main(parser.parse_args())
