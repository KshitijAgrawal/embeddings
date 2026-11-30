import argparse
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import Ridge
from sklearn.metrics import average_precision_score
from threadpoolctl import threadpool_limits
from torch import nn


CAP = .70
FIXED_RATE = .20
ALPHAS = (1, 16, 128, 1024)
COVERAGES = (0, .05, .10, .15, .20, .25, .30, .40, .50, .60, .75, 1.0)
NAMES = ('logit_tiny', 'shared_linear')


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class SharedE1:
    def __init__(self, model):
        self.model = model
        self.trunk = nn.Sequential(*list(model.net.children())[:-1]).eval()
        self.prediction_head = model.net[-1]
        self.include_product = getattr(model, 'variant', None) == 'product'

    def forward(self, ids):
        model = self.model
        user_ids, video_ids = ids[:, 0], ids[:, 1]
        user, video = model.user(user_ids), model.video(video_ids)
        inputs = (user, video, user * video) if self.include_product else (user, video)
        hidden = self.trunk(torch.cat(inputs, dim=1))
        bias = model.user_bias(user_ids) + model.video_bias(video_ids) + model.bias
        return self.prediction_head(hidden) + bias, hidden

    def flags(self, ids):
        return torch.stack((ids[:, 0] != self.model.user.padding_idx, ids[:, 1] != self.model.video.padding_idx), dim=1)


class Service:
    def __init__(self, store, low, high):
        self.store, self.low, self.high = store, SharedE1(low), high
        self.heads = {}

    def prepare(self, raw):
        encoded = self.store.ids(raw)
        ids = torch.from_numpy(encoded)
        logits, hidden = self.low.forward(ids)
        return encoded, logits, hidden

    def gains(self, name, encoded, logits, hidden):
        if name == 'shared_linear':
            return self.heads[name](hidden).numpy()
        flags = self.low.flags(torch.from_numpy(encoded))
        return self.heads[name](torch.cat((logits, flags), dim=1))

    def fixed(self, name, raw):
        if name == 'E1':
            return self.low.model(torch.from_numpy(self.store.ids(raw)))
        return self.high(self.store.rich(raw))

    def route(self, name, setting, raw, common_mask=None):
        encoded, logits, hidden = self.prepare(raw)
        values = weighted(self.gains(name, encoded, logits, hidden), setting['weight'])
        upgrades = choose(values, setting['cutoff']) if common_mask is None else common_mask
        rows = np.flatnonzero(upgrades)
        if len(rows):
            logits[rows] = self.high(self.store.rich(raw[rows], encoded[rows]))
        return logits


def weighted(gains, weight):
    if weight == 1:
        return gains.mean(1)
    return (gains[:, 0] + weight * gains[:, 1] + gains[:, 2]) / (weight + 2)


def choose(scores, cutoff):
    return scores > cutoff if cutoff is not None else np.zeros(len(scores), dtype=bool)


def rank_selection(scores, gains):
    count = int(len(gains) * FIXED_RATE)
    chosen = np.argsort(-scores, kind='stable')[:count]
    picked = gains[chosen]
    ceiling = np.partition(np.maximum(gains, 0), -count)[-count:].sum()
    return dict(calls=count, precision=float(np.mean(picked > 0)),
                recall=float(np.sum(picked > 0) / np.sum(gains > 0)),
                bce_saved=float(picked.sum() / len(gains)),
                oracle_recovered=float(picked.sum() / ceiling))


def fit_shared(train, validation, train_y, val_y, context):
    center, scale = context.normalize_features(train)
    normalized = (train - center) / scale
    best = -np.inf
    metadata = []
    for alpha in ALPHAS:
        model = Ridge(alpha=alpha).fit(normalized, train_y)
        scores = model.predict((validation - center) / scale).mean(1)
        result = rank_selection(scores, val_y.mean(1))
        metadata.append(dict(alpha=alpha, **result))
        if result['bce_saved'] > best:
            best, chosen, selected = result['bce_saved'], alpha, model
    head = nn.Linear(32, 3)
    with torch.no_grad():
        head.weight.copy_(torch.from_numpy(selected.coef_))
        head.bias.copy_(torch.from_numpy(selected.intercept_))
    context.fold_input(head, center, scale)
    return head.eval(), chosen, metadata


def fresh_test(random, standard, manifest, collector, experiment005, experiment006, experiment007, args):
    start = manifest['roles']['final_test']['first_ms']
    sixth = experiment006.heldout(random, standard, manifest, args, collector, experiment005)
    seventh = experiment007.fresh_test(random, standard, manifest, collector, experiment005, experiment006, args)
    fifth = experiment005.test_cohort(random, standard, start, args, collector)
    locked = json.loads((args.exp007 / 'results/summary.json').read_text())
    if collector.fingerprint(seventh) != locked['fresh_fingerprint']:
        raise ValueError('Could not reproduce the previous randomized holdout before exclusion.')
    def key(block):
        return pd.MultiIndex.from_frame(block[experiment005.KEYS])
    candidates = random.loc[random.time_ms >= start]
    candidates = candidates.loc[~key(candidates).isin(key(standard))]
    third = candidates.sample(n=60000, random_state=2026)
    candidates = candidates.loc[~key(candidates).isin(key(third))].drop_duplicates(experiment005.KEYS)
    fourth = candidates.sample(n=90000, random_state=704)
    excluded = key(pd.concat((fourth, fifth, sixth, seventh)))
    return candidates.loc[~key(candidates).isin(excluded)].sort_values('time_ms', kind='stable')


def encode_for_head(service, raw):
    logits, hidden = [], []
    for batch in np.array_split(raw, len(raw) // 8192 + 1):
        _, low, representation = service.prepare(batch)
        logits.append(low)
        hidden.append(representation)
    return torch.cat(logits), torch.cat(hidden)


def tune(service, raw, labels, low, high, serving, routing, seed):
    encoded = service.store.ids(raw)
    logits, hidden = encode_for_head(service, raw)
    predicted = {name: service.gains(name, encoded, logits, hidden) for name in NAMES}
    e3_like_bce = float(routing.bce(labels[:, 1], high[:, 1]).mean())
    e3_like_ap = float(average_precision_score(labels[:, 1], high[:, 1]))
    functions = {'E3': lambda raw, _: service.fixed('E3', raw)}
    grid = []
    for name, gains in predicted.items():
        for weight in (1, 2, 4, 8):
            scores = weighted(gains, weight)
            for target in COVERAGES:
                cutoff = float(np.quantile(scores, 1 - target)) if target else None
                allocation = choose(scores, cutoff)
                output = np.where(allocation[:, None], high, low)
                loss = routing.bce(labels, output)
                like_bce = float(loss[:, 1].mean())
                like_ap = float(average_precision_score(labels[:, 1], output[:, 1]))
                key = f'{name}_{weight}_{target}'
                record = dict(seed=seed, family=name, weight=weight, target=target, cutoff=cutoff,
                              actual_coverage=float(allocation.mean()), bce=float(loss.mean()), like_bce=like_bce,
                              like_ap=like_ap, guardrails=like_bce <= e3_like_bce + .001 and like_ap >= e3_like_ap - .005)
                grid.append((key, record))
                functions[key] = lambda raw, _, name=name, record=record: service.route(name, record, raw)
    timing = routing.profile(functions, serving.sample_batches(raw, 1024, 18, seed + 4), seed)
    for key, record in grid:
        record['fraction_of_E3'] = timing[key]['p50_us'] / timing['E3']['p50_us']
    selected = {}
    for name in NAMES:
        candidates = [row for _, row in grid if row['family'] == name]
        feasible = [row for row in candidates if row['fraction_of_E3'] <= CAP]
        guarded = [row for row in feasible if row['guardrails']]
        winner = min(guarded or feasible, key=lambda row: row['bce']) if feasible else min(
            candidates, key=lambda row: row['fraction_of_E3'])
        selected[name] = dict(winner, feasible=bool(feasible), guarded_candidate=bool(guarded))
    return selected, [row for _, row in grid]


def evaluate(service, targets, policies, seed, cohort, collector, serving, routing):
    raw = targets[serving.KEYS].to_numpy()
    labels = targets[list(collector.TASKS)].to_numpy()
    encoded = service.store.ids(raw)
    logits, hidden = encode_for_head(service, raw)
    low = logits.numpy()
    high = torch.cat([service.fixed('E3', batch) for batch in np.array_split(raw, len(raw) // 4096 + 1)]).numpy()
    loss_e1, loss_e3 = routing.bce(labels, low), routing.bce(labels, high)
    true_gains = (loss_e1 - loss_e3).mean(1)
    functions = {name: (lambda raw, _, name=name: service.fixed(name, raw)) for name in ('E1','E3')}
    predictions = {'E1': (low, 0), 'E3': (high, len(raw))}
    matched = []
    for name, setting in policies.items():
        gains = service.gains(name, encoded, logits, hidden)
        values = weighted(gains, setting['weight'])
        active = choose(values, setting['cutoff'])
        predictions[name] = (np.where(active[:, None], high, low), int(active.sum()))
        functions[name] = lambda raw, _, name=name, setting=setting: service.route(name, setting, raw)
        matched.extend(dict(seed=seed, cohort=cohort, policy=name, rule=rule, **rank_selection(score, true_gains))
                       for rule, score in [('equal_tasks', gains.mean(1)), ('validation_weight', values)])
    timings, output, diffs = [], [], {}
    origin = routing.bce(labels, predictions['logit_tiny'][0])
    for name, (prediction, upgrades) in predictions.items():
        torch.testing.assert_close(functions[name](raw[:1024], None), torch.from_numpy(prediction[:1024]),
                                   rtol=2e-5, atol=3e-5)
        result, losses = routing.report_quality(labels, prediction, loss_e1.mean())
        output.append(dict(seed=seed, cohort=cohort, policy=name, attention_fraction=upgrades / len(raw), **result))
        diffs[name, 'E3'] = (losses - loss_e3).mean(1)
        diffs[name, 'logit_tiny'] = (losses - origin).mean(1)
    for size, trials in ((1, 400), (1024, 64)):
        measures = routing.profile(functions, serving.sample_batches(raw, size, trials, seed + size), seed)
        timings.extend(dict(seed=seed, cohort=cohort, policy=name, batch_size=size, stage='full', **values)
                       for name, values in measures.items())

    batches = serving.sample_batches(raw, 1024, 64, seed + 628)
    cached = [(part, service.prepare(part)) for part, _ in batches]
    heads = {name: (lambda _, features, name=name: service.gains(name, *features)) for name in NAMES}
    measures = routing.profile(heads, cached, seed)
    timings.extend(dict(seed=seed, cohort=cohort, policy=name, batch_size=1024, stage='head_only', **values)
                   for name, values in measures.items())
    same = [(part, choose(weighted(service.gains('logit_tiny', *states), policies['logit_tiny']['weight']),
                          policies['logit_tiny']['cutoff'])) for part, states in cached]
    fixed = {name: (lambda raw, mask, name=name: service.route(name, policies[name], raw, common_mask=mask))
             for name in NAMES}
    for part, mask in same[:8]:
        torch.testing.assert_close(fixed['logit_tiny'](part, mask), fixed['shared_linear'](part, mask), rtol=0, atol=0)
    measures = routing.profile(fixed, same, seed)
    timings.extend(dict(seed=seed, cohort=cohort, policy=name, batch_size=1024, stage='same_upgrades', **values)
                   for name, values in measures.items())
    return output, timings, matched, diffs


def main(args):
    sys.path.insert(0, str(args.exp005.resolve()))
    from feature_store import FrozenStore
    sys.path.insert(0, str(args.exp002.resolve()))
    import collect_predictions as collector
    context = load('context', args.exp003 / 'run_experiment.py')
    routing = load('routing', args.exp004 / 'run_experiment.py')
    serving = load('serving', args.exp005 / 'run_experiment.py')
    experiment006 = load('direct006', args.exp006 / 'run_experiment.py')
    experiment007 = load('direct007', args.exp007 / 'run_experiment.py')
    config = collector.yaml.safe_load((args.exp002 / 'configs/experiment.yaml').read_text())
    manifest = json.loads((args.exp002 / 'results/prediction_manifest.json').read_text())
    early, standard, random = collector.read_events(args.early, True), collector.read_events(args.standard), collector.read_events(args.random)
    fresh = fresh_test(random, standard, manifest, collector, serving, experiment006, experiment007, args)
    if fresh.time_ms.min() <= manifest['roles']['controller_validation']['last_ms']:
        raise ValueError('Fresh interactions must follow all controller development.')
    product_e1 = args.product_checkpoints is not None
    if product_e1:
        reference_run = json.loads((Path(__file__).resolve().parent / 'results/summary.json').read_text())
        if collector.fingerprint(fresh) != reference_run['fresh_fingerprint']:
            raise ValueError('Product-E1 test must match the original Experiment 008 randomized cohort.')
    columns = ['seed', 'role', *serving.KEYS, *collector.TASKS, 'known_user','known_video']
    columns += [f'{name}_{task}_logit' for name in ('E1','E3') for task in collector.TASKS]
    aligned = pd.read_csv(args.exp002 / 'results/aligned_predictions.csv.gz', usecols=columns)
    quality, cpu, fixed, selection, grid = [], [], [], [], []
    paired, cohort_users, product_digests = {}, {}, {}
    torch.set_num_threads(4)
    with threadpool_limits(limits=4):
        for seed in config['seeds']:
            reference = json.loads((args.baseline_results / f'seed{seed}.json').read_text())
            source, users, videos, cutoff = collector.reconstruct_source(early, seed, config, reference)
            store = FrozenStore(source, users, videos, cutoff, collector)
            low, high = [serving.load_model(name, config['experts'][name], store, seed, args, manifest, collector)
                         for name in ('E1','E3')]
            if product_e1:
                from e1_ablation import variant_class
                ablation_path = Path(__file__).resolve().parent / f'results/e1_ablation/seed{seed}.json'
                ablation = json.loads(ablation_path.read_text())
                if ablation['history_audit'] != reference['history_audit']:
                    raise ValueError('Product E1 provenance does not match the original split.')
                low = variant_class(type(low))(*store.sizes, 'product')
                path = args.product_checkpoints / f'seed{seed}' / 'product.pt'
                low.load_state_dict(torch.load(path, weights_only=True, map_location='cpu'))
                low.eval()
                product_digests[seed] = hashlib.sha256(path.read_bytes()).hexdigest()
            service = Service(store, low, high)
            data = aligned.loc[aligned.seed == seed]
            train, val = (data.loc[data.role == role] for role in ('controller_train','controller_validation'))
            targets, representations, logit_inputs = [], [], []
            for block in (train, val):
                with torch.no_grad():
                    logits, hidden = encode_for_head(service, block[serving.KEYS].to_numpy())
                recorded_e1 = (logits.numpy() if product_e1 else
                               block[[f'E1_{task}_logit' for task in collector.TASKS]].to_numpy())
                recorded_e3 = block[[f'E3_{task}_logit' for task in collector.TASKS]].to_numpy()
                if not product_e1:
                    np.testing.assert_allclose(logits.numpy(), recorded_e1, rtol=1e-5, atol=2e-5)
                labels = block[list(collector.TASKS)].to_numpy()
                targets.append(routing.bce(labels, recorded_e1) - routing.bce(labels, recorded_e3))
                representations.append(hidden.numpy())
                logit_inputs.append(np.column_stack((recorded_e1, block[['known_user','known_video']])).astype(np.float32))
            shared, alpha, ridge_grid = fit_shared(*representations, *targets, context)
            tiny = context.fit_head('tiny_5', logit_inputs[0], targets[0], logit_inputs[1], targets[1], seed)[0]
            service.heads = {'shared_linear': shared, 'logit_tiny': tiny}
            with torch.inference_mode():
                val_raw = val[serving.KEYS].to_numpy()
                torch.testing.assert_close(service.prepare(val_raw[:1024])[1], service.fixed('E1', val_raw[:1024]),
                                           rtol=0, atol=0)
                settings, all_options = tune(service, val_raw, labels, recorded_e1, recorded_e3, serving, routing, seed)
                selection.append(dict(seed=seed, shared_ridge_alpha=alpha, ridge_grid=ridge_grid, choices=settings))
                grid.extend(all_options)
                for cohort, block in [('standard_reused', data.loc[data.role == 'final_test']), ('random_remaining', fresh)]:
                    rows, timings, ranking, differences = evaluate(service, block, settings, seed, cohort, collector, serving, routing)
                    if product_e1 and cohort == 'standard_reused':
                        reproduced = next(row for row in rows if row['policy'] == 'E1')
                        expected = ablation['variants']['product']['later_standard']
                        if len(block) != ablation['late_test_rows'] or abs(reproduced['macro_bce'] - expected['macro_bce']) > 1e-7:
                            raise ValueError('Product-E1 metrics differ from the matched ablation checkpoint.')
                    quality.extend(rows)
                    cpu.extend(timings)
                    fixed.extend(ranking)
                    cohort_users[cohort] = block.user_id.to_numpy()
                    for (name, reference), values in differences.items():
                        paired.setdefault((cohort, name, reference), []).append(values)
                    print(f'Seed {seed}: {cohort} scores, conditional timings, and unchanged E1 logits verified.', flush=True)
    intervals = [dict(cohort=cohort, policy=policy, reference=reference,
                      ci95_diff=routing.cluster_ci(values, cohort_users[cohort], 1008))
                 for (cohort, policy, reference), values in paired.items()]
    args.output.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(cpu).to_csv(args.output / 'cpu.csv', index=False)
    pd.DataFrame(grid).to_csv(args.output / 'validation.csv', index=False)
    pd.DataFrame(fixed).to_csv(args.output / 'matched_budget.csv', index=False)
    result = dict(e1_variant='product' if product_e1 else 'original', product_checkpoint_sha256=product_digests,
                  fresh_rows=len(fresh), fresh_fingerprint=collector.fingerprint(fresh),
                  fresh_positive_counts=fresh[list(collector.TASKS)].sum().to_dict(), fixed_coverage=FIXED_RATE,
                  quality=quality, cpu=cpu, matched=fixed, selection=selection, paired_intervals=intervals)
    (args.output / 'summary.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    for flag in ('early','standard','random','exp002','exp003','exp004','exp005','exp006','exp007','checkpoints',
                 'baseline-results','output'):
        parser.add_argument('--' + flag, required=True, type=Path)
    parser.add_argument('--product-checkpoints', type=Path)
    main(parser.parse_args())
