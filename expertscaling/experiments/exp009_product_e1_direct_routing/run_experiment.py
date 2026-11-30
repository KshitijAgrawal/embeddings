import argparse
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score
from threadpoolctl import threadpool_limits


NAMES = ('direct_11', 'direct_original_embeddings', 'direct_product_embeddings', 'cascade_5')
CAP = .70
FIXED_RATE = .20
WEIGHTS = (1, 2, 4, 8)
COVERAGES = (0, .05, .10, .15, .20, .25, .30, .40, .50, .60, .75, 1.0)


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class ProductService:
    def __init__(self, direct_service, original_e1, experiment007):
        self.direct = direct_service
        self.exp007 = experiment007
        self.caches = {
            'direct_11': None,
            'direct_original_embeddings': self.embeddings(original_e1),
            'direct_product_embeddings': self.embeddings(self.direct.models['E1']),
        }
        self.heads = {}

    def embeddings(self, model):
        return model.user.weight.detach().numpy(), model.video.weight.detach().numpy()

    def encoded(self, raw):
        return self.direct.store.ids(raw)

    def fixed(self, name, raw):
        model = self.direct.models[name]
        inputs = torch.from_numpy(self.encoded(raw)) if name == 'E1' else self.direct.store.rich(raw)
        return model(inputs)

    def cascade_inputs(self, encoded, logits):
        store = self.direct.store
        known = encoded != np.array([len(store.train_users), len(store.train_videos)])
        return np.column_stack((logits, known)).astype(np.float32, copy=False)

    def decision(self, name, setting, raw):
        if name == 'cascade_5':
            ids = self.encoded(raw)
            logits = self.direct.models['E1'](torch.from_numpy(ids))
            values = self.cascade_inputs(ids, logits.numpy())
        else:
            ids, values = self.exp007.features(self.direct, raw, self.caches[name])
            logits = None
        gain = self.exp007.score(self.heads[name], values, setting['weight'])
        active = self.exp007.gate(gain, setting['cutoff'])
        return ids, logits, active

    def route(self, name, setting, raw, override=None):
        ids, logits, active = self.decision(name, setting, raw)
        if override is not None:
            active = override
        if logits is None:
            return self.exp007.dispatch(self.direct, raw, ids, active)
        rows = np.flatnonzero(active)
        if len(rows):
            logits[rows] = self.direct.models['E3'](self.direct.store.rich(raw[rows], ids[rows]))
        return logits

    def predictor_inputs(self, name, raw, e1_logits):
        if name == 'cascade_5':
            return self.cascade_inputs(self.encoded(raw), e1_logits)
        return self.exp007.features(self.direct, raw, self.caches[name])[1]


def predictions(model, raw, name):
    return torch.cat([model.fixed(name, batch) for batch in np.array_split(raw, len(raw) // 8192 + 1)]).numpy()


def select_policy(service, raw, labels, low, high, serving, routing, seed):
    exp007 = service.exp007
    e3_like_bce = routing.bce(labels[:, 1], high[:, 1]).mean()
    e3_ap = average_precision_score(labels[:, 1], high[:, 1])
    baseline = {'E3': lambda raw, _: service.fixed('E3', raw)}
    candidates = []
    for name in NAMES:
        inputs = service.predictor_inputs(name, raw, low)
        for weight in WEIGHTS:
            scores = exp007.score(service.heads[name], inputs, weight)
            for coverage in COVERAGES:
                cutoff = float(np.quantile(scores, 1 - coverage)) if coverage else None
                active = exp007.gate(scores, cutoff)
                logits = np.where(active[:, None], high, low)
                losses = routing.bce(labels, logits)
                like_bce = float(losses[:, 1].mean())
                like_ap = float(average_precision_score(labels[:, 1], logits[:, 1]))
                key = f'{name}_{weight}_{coverage}'
                row = dict(seed=seed, name=name, key=key, weight=weight, cutoff=cutoff, target_coverage=coverage,
                           actual_coverage=float(active.mean()), macro_bce=float(losses.mean()), like_bce=like_bce,
                           like_ap=like_ap, guarded=bool(like_bce <= e3_like_bce + .001 and like_ap >= e3_ap - .005))
                candidates.append(row)
                baseline[key] = lambda x, _, name=name, row=row: service.route(name, row, x)
    times = routing.profile(baseline, serving.sample_batches(raw, 1024, 18, seed + 125), seed)
    for row in candidates:
        row['fraction_of_E3'] = times[row['key']]['p50_us'] / times['E3']['p50_us']
    selected = {}
    for name in NAMES:
        family = [row for row in candidates if row['name'] == name]
        feasible = [row for row in family if row['fraction_of_E3'] <= CAP]
        guarded = [row for row in feasible if row['guarded']]
        winner = min(guarded or feasible, key=lambda row: row['macro_bce']) if feasible else min(
            family, key=lambda row: row['fraction_of_E3'])
        selected[name] = dict(winner, guarded_under_cap=bool(guarded), feasible=bool(feasible))
    return selected, candidates


def evaluate(service, data, chosen, seed, cohort, serving, routing, tasks):
    raw = data[serving.KEYS].to_numpy()
    labels = data[list(tasks)].to_numpy()
    low, high = [predictions(service, raw, name) for name in ('E1', 'E3')]
    if cohort == 'standard_reused':
        prior = data[[f'E3_{task}_logit' for task in tasks]].to_numpy()
        np.testing.assert_allclose(high, prior, rtol=1e-5, atol=2e-5)
    loss_e1, loss_e3 = routing.bce(labels, low), routing.bce(labels, high)
    gain = (loss_e1 - loss_e3).mean(1)
    exp007 = service.exp007
    scored = {'E1': (low, 0), 'E3': (high, len(raw))}
    functions = {name: (lambda raw, _, name=name: service.fixed(name, raw)) for name in scored}
    matched, cpu, quality, deltas = [], [], [], {}
    for name, setting in chosen.items():
        inputs = service.predictor_inputs(name, raw, low)
        scores = exp007.score(service.heads[name], inputs, setting['weight'])
        active = exp007.gate(scores, setting['cutoff'])
        scored[name] = (np.where(active[:, None], high, low), int(active.sum()))
        functions[name] = lambda raw, _, name=name, setting=setting: service.route(name, setting, raw)
        for rule, values in [('equal_tasks', exp007.score(service.heads[name], inputs, 1)),
                             ('validation_weight', scores)]:
            ranking = exp007.fixed_budget(values, gain, FIXED_RATE)
            matched.append(dict(seed=seed, cohort=cohort, policy=name, rule=rule,
                                macro_bce=float(loss_e1.mean() - ranking['gain']), **ranking))
    references = {name: routing.bce(labels, scored[name][0]) for name in ('E3','cascade_5','direct_original_embeddings')}
    for name, (logits, count) in scored.items():
        torch.testing.assert_close(functions[name](raw[:1024], None), torch.from_numpy(logits[:1024]), rtol=2e-5, atol=3e-5)
        row, loss = routing.report_quality(labels, logits, loss_e1.mean())
        quality.append(dict(seed=seed, cohort=cohort, policy=name, attention_fraction=count / len(raw),
                            e1_fraction=1.0 if name == 'cascade_5' else 1 - count / len(raw), **row))
        for reference, base in references.items():
            deltas[name, reference] = (loss - base).mean(1)
    for size, trials in ((1, 400), (1024, 64)):
        measures = routing.profile(functions, serving.sample_batches(raw, size, trials, seed + size), seed)
        cpu.extend(dict(seed=seed, cohort=cohort, policy=name, batch_size=size, stage='full', **value)
                   for name, value in measures.items())
    anchor = 'direct_product_embeddings'
    pair = ('cascade_5', anchor)
    batches = serving.sample_batches(raw, 1024, 64, seed + 925)
    forced = [(part, service.decision(anchor, chosen[anchor], part)[2]) for part, _ in batches]
    shared_paths = {name: (lambda raw, mask, name=name: service.route(name, chosen[name], raw, mask)) for name in pair}
    for batch, mask in forced[:8]:
        torch.testing.assert_close(shared_paths[pair[0]](batch, mask), shared_paths[pair[1]](batch, mask), rtol=2e-5, atol=3e-5)
    measures = routing.profile(shared_paths, forced, seed)
    cpu.extend(dict(seed=seed, cohort=cohort, policy=name, batch_size=1024, stage='same_upgrades', **value)
               for name, value in measures.items())
    return quality, matched, cpu, deltas


def main(args):
    sys.path.insert(0, str(args.exp005.resolve()))
    from feature_store import FrozenStore, lookup
    sys.path.insert(0, str(args.exp002.resolve()))
    import collect_predictions as collector
    context = load('context', args.exp003 / 'run_experiment.py')
    routing = load('routing', args.exp004 / 'run_experiment.py')
    serving = load('serving', args.exp005 / 'run_experiment.py')
    direct006 = load('direct006', args.exp006 / 'run_experiment.py')
    exp007 = load('direct007', args.exp007 / 'run_experiment.py')
    ablation = load('e1_ablation008', args.exp008 / 'e1_ablation.py')
    config = collector.yaml.safe_load((args.exp002 / 'configs/experiment.yaml').read_text())
    manifest = json.loads((args.exp002 / 'results/prediction_manifest.json').read_text())
    reference007 = json.loads((args.exp007 / 'results/summary.json').read_text())
    reference008 = json.loads((args.exp008 / 'results/product_e1/summary.json').read_text())
    early, standard, random = collector.read_events(args.early, True), collector.read_events(args.standard), collector.read_events(args.random)
    fresh = exp007.fresh_test(random, standard, manifest, collector, serving, direct006, args)
    if collector.fingerprint(fresh) != reference007['fresh_fingerprint']:
        raise ValueError('Randomized rows do not match Experiment 007.')
    columns = ['seed', 'role', *serving.KEYS, *collector.TASKS, *[f'E3_{task}_logit' for task in collector.TASKS]]
    aligned = pd.read_csv(args.exp002 / 'results/aligned_predictions.csv.gz', usecols=columns)
    quality, ranking, timing, selected, validation = [], [], [], [], []
    pairing, users_by_cohort, digests = {}, {}, {}
    torch.set_num_threads(4)
    with threadpool_limits(limits=4):
        for seed in config['seeds']:
            baseline = json.loads((args.baseline_results / f'seed{seed}.json').read_text())
            source, users, videos, cutoff = collector.reconstruct_source(early, seed, config, baseline)
            store = FrozenStore(source, users, videos, cutoff, collector)
            original, high = [serving.load_model(name, config['experts'][name], store, seed, args, manifest, collector)
                              for name in ('E1','E3')]
            product = ablation.variant_class(type(original))(*store.sizes, 'product')
            path = args.product_checkpoints / f'seed{seed}' / 'product.pt'
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            if digest != reference008['product_checkpoint_sha256'][str(seed)]:
                raise ValueError('Product E1 checkpoint does not match Experiment 008.')
            product.load_state_dict(torch.load(path, weights_only=True, map_location='cpu'))
            digests[seed] = digest
            service = ProductService(direct006.DirectService(store, {'E1': product.eval(), 'E3': high}, lookup),
                                     original, exp007)
            records = aligned.loc[aligned.seed == seed]
            train, val = (records.loc[records.role == role] for role in ('controller_train','controller_validation'))
            dev = []
            for block in (train, val):
                raw = block[serving.KEYS].to_numpy()
                labels = block[list(collector.TASKS)].to_numpy()
                with torch.no_grad():
                    low = predictions(service, raw, 'E1')
                high_logits = block[[f'E3_{task}_logit' for task in collector.TASKS]].to_numpy()
                gains = routing.bce(labels, low) - routing.bce(labels, high_logits)
                dev.append((raw, labels, low, high_logits, gains))
            for name in NAMES:
                train_x, val_x = [service.predictor_inputs(name, block[0], block[2]) for block in dev]
                service.heads[name] = context.fit_head('tiny_5', train_x, dev[0][4], val_x, dev[1][4], seed)[0]
            print(f'Seed {seed}: fit all four product-E1 controllers.', flush=True)
            with torch.inference_mode():
                policies, grid = select_policy(service, *dev[1][:4], serving, routing, seed)
                selected.append(dict(seed=seed, choices=policies))
                validation.extend(grid)
                for cohort, targets in [('standard_reused', records.loc[records.role == 'final_test']), ('random_new', fresh)]:
                    result, gains, measures, delta = evaluate(service, targets, policies, seed, cohort, serving,
                                                              routing, collector.TASKS)
                    quality.extend(result)
                    ranking.extend(gains)
                    timing.extend(measures)
                    users_by_cohort[cohort] = targets.user_id.to_numpy()
                    for (name, reference), values in delta.items():
                        pairing.setdefault((cohort, name, reference), []).append(values)
                    print(f'Seed {seed}: {cohort} outcomes and matched-upgrade timings verified.', flush=True)
    intervals = [dict(cohort=cohort, policy=name, reference=reference,
                      ci95_diff=routing.cluster_ci(values, users_by_cohort[cohort], 1009))
                 for (cohort, name, reference), values in pairing.items()]
    args.output.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(timing).to_csv(args.output / 'cpu.csv', index=False)
    pd.DataFrame(validation).to_csv(args.output / 'validation.csv', index=False)
    pd.DataFrame(ranking).to_csv(args.output / 'matched_budget.csv', index=False)
    summary = dict(fresh_rows=len(fresh), fresh_fingerprint=collector.fingerprint(fresh),
                   positive_counts=fresh[list(collector.TASKS)].sum().to_dict(), fixed_budget=FIXED_RATE,
                   product_checkpoint_sha256=digests, quality=quality, timings=timing, matched=ranking,
                   selection=selected, paired_intervals=intervals)
    (args.output / 'summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False) + '\n')


def parse_args():
    parser = argparse.ArgumentParser()
    for flag in ('early','standard','random','exp002','exp003','exp004','exp005','exp006','exp007','exp008','checkpoints',
                 'product-checkpoints','baseline-results','output'):
        parser.add_argument('--' + flag, required=True, type=Path)
    return parser.parse_args()


if __name__ == '__main__':
    main(parse_args())
