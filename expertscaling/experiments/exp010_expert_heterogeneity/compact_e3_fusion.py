"""Compare raw, calibrated, and combined compact and E3 predictions."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

from like_only_fallback import quality
from oracle_diagnostic import load_cohorts, load_script
from summary_expert import SummaryExpert, summary_forward


FITTED = {'e3_calibrated': (0,), 'compact_calibrated': (1,), 'e3_compact_fusion': (0, 1)}
MODES = ('e3', 'compact', *FITTED)


class Fusion:
    def __init__(self, registry, checkpoint):
        self.registry = registry
        self.store = registry.store
        self.e3 = registry.load('e3')
        self.compact = SummaryExpert(self.store.sizes)
        self.compact.load_state_dict(torch.load(checkpoint, weights_only=True, map_location='cpu'))
        self.compact.eval()

    def logits(self, raw, include_compact):
        ids = self.store.ids(raw)
        rich = self.store.rich(raw, ids)
        high = self.e3(rich)
        compact = self.compact(torch.from_numpy(ids), rich[:, 2:10]) if include_compact else None
        return high, compact

    def predict(self, raw, mode, weights):
        if mode in ('compact', 'compact_calibrated'):
            logits = summary_forward(self.registry, self.compact, raw)
            if mode == 'compact':
                return logits
            intercept, _, scale = weights[mode]
            return logits * scale + intercept
        high, compact = self.logits(raw, mode == 'e3_compact_fusion')
        if mode == 'e3':
            return high
        intercept, high_coef, compact_coef = weights[mode]
        prediction = high * high_coef + intercept
        if compact is not None:
            prediction += compact * compact_coef
        return prediction


def arrays(fusion, raw):
    parts = np.array_split(raw, (len(raw) + 4095) // 4096)
    scored = [fusion.logits(part, True) for part in parts]
    return tuple(torch.cat(tensors).numpy() for tensors in zip(*scored, strict=True))


def fit(high, compact, labels):
    weights = {}
    experts = (high, compact)
    for mode, columns in FITTED.items():
        rows = []
        for task in range(labels.shape[1]):
            inputs = np.column_stack([experts[index][:, task] for index in columns])
            head = LogisticRegression(C=1., max_iter=500, tol=1e-9).fit(inputs, labels[:, task])
            expert_weights = dict(zip(columns, head.coef_[0].tolist(), strict=True))
            rows.append((float(head.intercept_[0]), expert_weights.get(0, 0.0), expert_weights.get(1, 0.0)))
        weights[mode] = torch.tensor(rows, dtype=torch.float32).T.contiguous()
    return weights


def evaluate(seed, cohort, frame, keys, tasks, fusion, weights, profile, reference):
    raw = frame[list(keys)].to_numpy(dtype=np.int64)
    labels = frame[list(tasks)].to_numpy()
    high, compact = arrays(fusion, raw)
    predictions = {'e3': high, 'compact': compact}
    for mode, params in weights.items():
        offset, high_coef, compact_coef = params.numpy()
        predictions[mode] = high * high_coef + offset + compact * compact_coef
    for mode, logits in predictions.items():
        np.testing.assert_allclose(fusion.predict(raw[:1024], mode, weights).numpy(), logits[:1024],
                                   rtol=2e-5, atol=3e-5)
    metrics = {mode: quality(labels, logits, tasks) for mode, logits in predictions.items()}
    if reference:
        for name, previous in [('e3', 'e3'), ('compact', 'summary_multitask')]:
            np.testing.assert_allclose(metrics[name]['macro_bce'], reference['metrics'][previous]['macro_bce'],
                                       rtol=0, atol=1e-8)
    timer = {}
    if profile is not None:
        for size, trials in ((1, 400), (1024, 84)):
            rng = np.random.default_rng(seed + size)
            batches = [(raw[rng.choice(len(raw), size=size, replace=False)], None) for _ in range(trials)]
            paths = {mode: (lambda part, _, mode=mode: fusion.predict(part, mode, weights)) for mode in MODES}
            timer[str(size)] = profile(paths, batches, seed)
    return dict(seed=seed, cohort=cohort, requests=len(raw), metrics=metrics, timing_us=timer)


def main(args):
    roles = ('controller_train', 'controller_validation', 'final_test')
    Registry, keys, tasks, aligned, random, reference = load_cohorts(args, roles)
    out = args.outputs.resolve()
    previous_path = Path(__file__).resolve().parent / 'results/summary_expert.json'
    previous = json.loads(previous_path.read_text())
    prior = {(row['seed'], row['cohort']): row for row in previous['rows']}
    profile = load_script('routing', out / 'exp004_router_efficiency/run_experiment.py').profile
    torch.set_num_threads(4)
    rows, coefficients = [], []
    with threadpool_limits(limits=4), torch.inference_mode():
        for seed in (42, 43, 44):
            registry = Registry(args.early, seed, out / 'models')
            artifact = prior[seed, 'standard_reused']['training']['multitask']
            checkpoint = previous_path.parent / artifact['checkpoint']
            if hashlib.sha256(checkpoint.read_bytes()).hexdigest() != artifact['sha256']:
                raise ValueError('Compact checkpoint hash differs from Exp010 pilot.')
            fusion = Fusion(registry, checkpoint)
            seed_rows = aligned[aligned.seed == seed]
            train, validation, standard = [seed_rows[seed_rows.role == role] for role in roles]
            if train.time_ms.max() >= validation.time_ms.min() or validation.time_ms.max() >= min(
                    standard.time_ms.min(), random.time_ms.min()):
                raise ValueError('Expected chronological separation after fusion training.')
            high, compact = arrays(fusion, train[list(keys)].to_numpy(dtype=np.int64))
            weights = fit(high, compact, train[list(tasks)].to_numpy())
            coefficients.append(dict(seed=seed, training_requests=len(train), weights={
                mode: dict(zip(('intercept', 'e3_logit_weight', 'compact_logit_weight'), values.tolist(), strict=True))
                for mode, values in weights.items()}))
            for cohort, frame in [('validation', validation), ('standard_reused', standard), ('random_new', random)]:
                rows.append(evaluate(seed, cohort, frame, keys, tasks, fusion, weights,
                                     None if cohort == 'validation' else profile, prior.get((seed, cohort))))
            print(f'Seed {seed}: calibration and fusion fit on controller-train, evaluation and timing complete.',
                  flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(dict(tasks=tasks, coefficients=coefficients, rows=rows,
                                          randomized_fingerprint=reference['fresh_fingerprint']),
                                      indent=2, allow_nan=False) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ('outputs', 'early', 'standard', 'random', 'output'):
        parser.add_argument('--' + flag, required=True, type=Path)
    main(parser.parse_args())
