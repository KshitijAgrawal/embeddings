import argparse
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.special import expit, logit
from threadpoolctl import threadpool_limits

from feature_store import FrozenStore


KEYS = ['user_id', 'video_id', 'time_ms']
ROUTERS = ('random', 'confidence', 'boosted', 'tiny')
CAP = 0.70


def import_file(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def noise(raw, seed):
    keys = raw.astype(np.uint64)
    value = keys[:, 2] ^ (keys[:, 0] << np.uint64(17)) ^ (keys[:, 1] << np.uint64(41)) ^ np.uint64(seed)
    value = value[:, None] + (np.arange(3, dtype=np.uint64) + 1) * np.uint64(0x9E3779B97F4A7C15)
    value = (value ^ (value >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    value = (value ^ (value >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    value ^= value >> np.uint64(31)
    return (value >> np.uint64(11)).astype(np.float64) / (2 ** 53) - 0.5


class Service:
    def __init__(self, store, models, heads, confidence_center, seed, contexts, routing):
        self.store, self.models, self.heads = store, models, heads
        self.center, self.seed, self.contexts, self.routing = confidence_center, seed, contexts, routing

    def fixed(self, name, raw):
        model = self.models[name]
        return model(torch.from_numpy(self.store.ids(raw)) if name == 'E1' else self.store.rich(raw))

    def scores(self, name, raw, features):
        if name == 'random':
            return noise(raw, self.seed)
        if name == 'confidence':
            return -np.abs(features[:, :3].numpy()) - self.center
        return self.heads[name](features)

    def decisions(self, name, setting, raw, features):
        return self.routing.candidate_masks(self.scores(name, raw, features),
                                             setting['threshold'], setting['mode'])

    def routed(self, name, setting, raw):
        encoded = self.store.ids(raw)
        features = self.contexts.e1_features(self.models['E1'], torch.from_numpy(encoded), False)
        active, choices = self.decisions(name, setting, raw, features)
        output = features[:, :3].contiguous()
        rows = np.flatnonzero(active)
        if len(rows):
            upgrades = self.models['E3'](self.store.rich(raw[rows], encoded[rows]))
            if setting['mode'] == 'taskwise':
                upgrades = torch.where(torch.from_numpy(np.ascontiguousarray(choices[rows])), upgrades, output[rows])
            output[rows] = upgrades
        return output

    def static(self, name, weights, raw):
        if np.all(weights == 0):
            return self.fixed('E1', raw)
        if np.all(weights == 1):
            return self.fixed('E3', raw)
        encoded = self.store.ids(raw)
        low = self.models['E1'](torch.from_numpy(encoded))
        high = self.models['E3'](self.store.rich(raw, encoded))
        return static_outputs(name, weights, low, high)


def static_outputs(name, weights, low, high):
    weights = torch.as_tensor(weights, dtype=low.dtype)
    if name == 'fixed_task':
        return torch.where(weights.bool(), high, low)
    return torch.logit((1 - weights) * low.sigmoid() + weights * high.sigmoid(), eps=1e-7)


def sample_batches(raw, size, count, seed):
    rng = np.random.default_rng(seed)
    return [(raw[rng.choice(len(raw), size=size, replace=False)], None) for _ in range(count)]


def load_model(name, kind, store, seed, args, manifest, collector):
    model, _ = collector.create_model(kind, None if name != 'E1' else torch.empty((0, 2), dtype=torch.long),
                                      None, store.sizes, store.event_videos, store.signals)
    path = args.checkpoints / f'seed{seed}' / f'{kind}.pt'
    if hashlib.sha256(path.read_bytes()).hexdigest() != manifest['seeds'][str(seed)]['experts'][name]['sha256']:
        raise ValueError('Expert weights do not match the reference manifest.')
    model.load_state_dict(torch.load(path, weights_only=True, map_location='cpu'))
    return model.eval()


def validation_policies(service, raw, features, labels, low, high, seed, routing):
    functions = {'E3': lambda raw, _: service.fixed('E3', raw)}
    options = []
    for name in ROUTERS:
        scores = service.scores(name, raw, features)
        values = np.maximum(scores, 0).mean(axis=1)
        for mode in ('taskwise', 'all_tasks'):
            for coverage in routing.COVERAGES:
                threshold = float(np.quantile(values, 1 - coverage)) if coverage else None
                active, mask = routing.candidate_masks(scores, threshold, mode)
                key = f'{name}_{mode}_{coverage}'
                setting = dict(name=name, key=key, mode=mode, threshold=threshold, target_coverage=coverage)
                options.append(dict(**setting, actual_coverage=float(active.mean()),
                                    macro_bce=float(routing.bce(labels, np.where(mask, high, low)).mean())))
                functions[key] = lambda raw, _, name=name, setting=setting: service.routed(name, setting, raw)
    latency = routing.profile(functions, sample_batches(raw, 1024, 24, seed), seed)
    for row in options:
        row['p50_us'] = latency[row['key']]['p50_us']
        row['fraction_of_E3'] = row['p50_us'] / latency['E3']['p50_us']
    selected = {}
    for name in ROUTERS:
        family = [row for row in options if row['name'] == name]
        feasible = [row for row in family if row['fraction_of_E3'] <= CAP]
        winner = min(feasible, key=lambda row: (row['macro_bce'], row['p50_us'])) if feasible else min(
            family, key=lambda row: row['p50_us'])
        selected[name] = dict(winner, met_validation_cap=bool(feasible))
    task_weights = (routing.bce(labels, high).mean(axis=0) < routing.bce(labels, low).mean(axis=0)).astype(int)
    weights = np.linspace(0, 1, 21)
    predictions = [logit(np.clip((1 - w) * expit(low) + w * expit(high), 1e-7, 1 - 1e-7)) for w in weights]
    ensemble_weights = weights[np.argmin([routing.bce(labels, pred).mean(axis=0) for pred in predictions], axis=0)]
    return selected, options, {'fixed_task': task_weights, 'static_ensemble': ensemble_weights}


def test_cohort(random, standard, start, args, collector):
    random = random.loc[random.time_ms >= start]
    index = lambda frame: pd.MultiIndex.from_frame(frame[KEYS])
    random = random.loc[~index(random).isin(index(standard))]
    previous = random.sample(n=60000, random_state=2026).sort_values('time_ms', kind='stable')
    fingerprint003 = json.loads((args.exp003 / 'results/summary.json').read_text())['fresh_fingerprint']
    if collector.fingerprint(previous) != fingerprint003:
        raise ValueError('Unexpected Experiment 003 holdout fingerprint.')
    random = random.loc[~index(random).isin(index(previous))].drop_duplicates(KEYS)
    previous = random.sample(n=90000, random_state=704).sort_values('time_ms', kind='stable')
    fingerprint004 = json.loads((args.exp004 / 'results/summary.json').read_text())['random_test']['fingerprint']
    if collector.fingerprint(previous) != fingerprint004:
        raise ValueError('Unexpected Experiment 004 holdout fingerprint.')
    return random.loc[~index(random).isin(index(previous))].sample(
        n=90000, random_state=805).sort_values('time_ms', kind='stable')


def timed_features(service, raw):
    ids = torch.from_numpy(service.store.ids(raw))
    return service.contexts.e1_features(service.models['E1'], ids, False)


def evaluate(service, selected, static, cohort, targets, seed, routing):
    raw = targets[KEYS].to_numpy()
    labels = targets[list(service.contexts.TASKS)].to_numpy()
    feature_rows = torch.cat([timed_features(service, part) for part in np.array_split(raw, int(len(raw) / 4096) + 1)])
    low = feature_rows[:, :3]
    outputs = {'E1': low}
    for name in ('E2', 'E3'):
        outputs[name] = torch.cat([service.fixed(name, part) for part in np.array_split(raw, int(len(raw) / 4096) + 1)])
    functions = {name: (lambda raw, _, name=name: service.fixed(name, raw)) for name in outputs}
    delta_rows, results, timings = {}, [], []
    calls = {'E1': 0, 'E2': 0, 'E3': len(raw)}
    for name, weights in static.items():
        outputs[name] = static_outputs(name, weights, low, outputs['E3'])
        calls[name] = len(raw) if np.any(weights > 0) else 0
        functions[name] = lambda raw, _, name=name, weights=weights: service.static(name, weights, raw)
    for name, setting in selected.items():
        active, choices = service.decisions(name, setting, raw, feature_rows)
        outputs[name] = torch.from_numpy(np.where(choices, outputs['E3'].numpy(), low.numpy()))
        calls[name] = int(active.sum())
        functions[name] = lambda raw, _, name=name, setting=setting: service.routed(name, setting, raw)
    for name, forward in functions.items():
        torch.testing.assert_close(forward(raw[:1024], None), outputs[name][:1024], rtol=2e-5, atol=3e-5)
    loss_e1 = routing.bce(labels, low.numpy())
    loss_e3 = routing.bce(labels, outputs['E3'].numpy())
    oracle_unconstrained = np.minimum.reduce([loss_e1, loss_e3, routing.bce(labels, outputs['E2'].numpy())]).mean()
    for name, predictions in outputs.items():
        result, losses = routing.report_quality(labels, predictions.numpy(), loss_e1.mean())
        delta_rows[name] = (losses - loss_e3).mean(axis=1)
        oracle = None
        if name in ROUTERS and calls[name]:
            gain = loss_e1 - loss_e3
            gain = gain.clip(min=0).mean(1) if selected[name]['mode'] == 'taskwise' else gain.mean(1).clip(min=0)
            oracle = float(np.partition(gain, -calls[name])[-calls[name]:].sum() / len(gain))
            if result['bce_saved_vs_E1'] > oracle + 1e-9:
                raise ValueError('Measured gain exceeds the constrained label-aware ceiling.')
        results.append(dict(seed=seed, cohort=cohort, policy=name, attention_fraction=calls[name] / len(raw),
                            oracle_gain=oracle, oracle_recovery=result['bce_saved_vs_E1'] / oracle if oracle else None,
                            unconstrained_oracle_macro_bce=float(oracle_unconstrained), **result))
    for size, count in ((1, 480), (1024, 64)):
        perf = routing.profile(functions, sample_batches(raw, size, count, seed + size), seed)
        for name, times in perf.items():
            timings.append(dict(seed=seed, cohort=cohort, policy=name, batch_size=size, stage='full', **times))
    decision_batches = sample_batches(raw, 1024, 64, seed + 1024)
    decision_batches = [(part, timed_features(service, part)) for part, _ in decision_batches]
    functions = {name: (lambda raw, features, name=name, setting=setting: service.decisions(name, setting, raw, features))
                 for name, setting in selected.items()}
    perf = routing.profile(functions, decision_batches, seed)
    for name, times in perf.items():
        timings.append(dict(seed=seed, cohort=cohort, policy=name, batch_size=1024, stage='decision', **times))
    return results, timings, delta_rows


def main(args):
    sys.path.insert(0, str(args.exp002.resolve()))
    import collect_predictions as collector
    contexts = import_file('exp003_context', args.exp003 / 'run_experiment.py')
    routing = import_file('exp004_routing', args.exp004 / 'run_experiment.py')
    config = collector.yaml.safe_load((args.exp002 / 'configs/experiment.yaml').read_text())
    manifest = json.loads((args.exp002 / 'results/prediction_manifest.json').read_text())
    early, standard, random = collector.read_events(args.early, outcomes=True), collector.read_events(args.standard), collector.read_events(args.random)
    fresh = test_cohort(random, standard, manifest['roles']['final_test']['first_ms'], args, collector)
    columns = ['seed', 'role', *KEYS, *collector.TASKS, 'known_user', 'known_video']
    columns += [f'{expert}_{task}_logit' for expert in ('E1', 'E3') for task in collector.TASKS]
    aligned = pd.read_csv(args.exp002 / 'results/aligned_predictions.csv.gz', usecols=columns)
    results, cpu, grid, settings, differences, user_ids = [], [], [], [], {}, {}
    torch.set_num_threads(4)
    with threadpool_limits(limits=4):
        for seed in config['seeds']:
            provenance = json.loads((args.baseline_results / f'seed{seed}.json').read_text())
            source, users, videos, cutoff = collector.reconstruct_source(early, seed, config, provenance)
            store = FrozenStore(source, users, videos, cutoff, collector)
            frame = aligned.loc[aligned.seed == seed]
            train, val = [frame.loc[frame.role == role] for role in ('controller_train', 'controller_validation')]
            def stored(frame):
                low = frame[[f'E1_{task}_logit' for task in collector.TASKS]].to_numpy()
                high = frame[[f'E3_{task}_logit' for task in collector.TASKS]].to_numpy()
                features = np.column_stack((low, frame[['known_user','known_video']])).astype(np.float32)
                labels = frame[list(collector.TASKS)].to_numpy()
                return features, labels, low, high, routing.bce(labels, low) - routing.bce(labels, high)
            train_x, _, _, _, train_gain = stored(train)
            valid_x, valid_labels, valid_low, valid_high, valid_gain = stored(val)
            heads = {name: contexts.fit_head(kind, train_x, train_gain, valid_x, valid_gain, seed)[0]
                     for name, kind in [('boosted', 'boosted_5'), ('tiny', 'tiny_5')]}
            models = {name: load_model(name, kind, store, seed, args, manifest, collector)
                      for name, kind in config['experts'].items()}
            service = Service(store, models, heads, np.median(-np.abs(valid_low), axis=0), seed, contexts, routing)
            valid_raw = val[KEYS].to_numpy()
            with torch.inference_mode():
                _, ref, _, ref_videos, ref_signals, *rest = collector.prepare_later(source, users, videos, cutoff, val.iloc[:4096])
                torch.testing.assert_close(store.rich(valid_raw[:4096]), ref, rtol=0, atol=0)
                torch.testing.assert_close(store.event_videos, ref_videos, rtol=0, atol=0)
                torch.testing.assert_close(store.signals, ref_signals, rtol=0, atol=0)
                selected, candidates, static = validation_policies(
                    service, valid_raw, torch.from_numpy(valid_x), valid_labels, valid_low, valid_high, seed, routing)
                grid.extend(dict(seed=seed, **row) for row in candidates)
                settings.append(dict(seed=seed, routers=selected, static={name: weight.tolist() for name, weight in static.items()}))
                for cohort, targets in (('standard_reused', frame.loc[frame.role == 'final_test']), ('random_new', fresh)):
                    reports, timings, deltas = evaluate(service, selected, static, cohort, targets, seed, routing)
                    results.extend(reports)
                    cpu.extend(timings)
                    user_ids[cohort] = targets.user_id.to_numpy()
                    for name, values in deltas.items():
                        differences.setdefault((cohort, name), []).append(values)
                    print(f'Seed {seed}: {cohort} complete.', flush=True)
    intervals = [dict(cohort=cohort, policy=name, delta_bce_vs_E3_ci95=routing.cluster_ci(values, user_ids[cohort], 806))
                 for (cohort, name), values in differences.items()]
    args.output.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(grid).to_csv(args.output / 'validation_candidates.csv', index=False)
    pd.DataFrame(cpu).to_csv(args.output / 'cpu.csv', index=False)
    summary = dict(fresh_fingerprint=collector.fingerprint(fresh), fresh_rows=len(fresh),
                   fresh_prevalence=fresh[list(collector.TASKS)].mean().to_dict(),
                   selected_policies=settings, quality=results, intervals=intervals, cpu=cpu)
    (args.output / 'summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    for option in ('early', 'standard', 'random', 'exp002', 'exp003', 'exp004', 'checkpoints', 'baseline-results', 'output'):
        parser.add_argument('--' + option, type=Path, required=True)
    main(parser.parse_args())
