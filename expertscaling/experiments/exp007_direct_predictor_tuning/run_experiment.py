import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score
from threadpoolctl import threadpool_limits


ROUTERS = ('retuned_11', 'task_11', 'embedding_59')
CAP = .70
FIXED_FRACTION = .20
COVERAGES = (0, .05, .10, .15, .20, .25, .30, .40, .50, .60, .75, 1.0)


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def index(frame, keys):
    return pd.MultiIndex.from_frame(frame[keys])


def fresh_test(random, standard, manifest, collector, serving, previous, args):
    start = manifest['roles']['final_test']['first_ms']
    newest = previous.heldout(random, standard, manifest, args, collector, serving)
    checks = json.loads((args.exp006 / 'results/summary.json').read_text())
    if collector.fingerprint(newest) != checks['fresh_fingerprint']:
        raise ValueError('Could not reproduce the Experiment 006 sample before excluding it.')
    fifth = serving.test_cohort(random, standard, start, args, collector)
    random = random.loc[random.time_ms >= start]
    keys = serving.KEYS
    random = random.loc[~index(random, keys).isin(index(standard, keys))]
    third = random.sample(n=60000, random_state=2026)
    random = random.loc[~index(random, keys).isin(index(third, keys))].drop_duplicates(keys)
    fourth = random.sample(n=90000, random_state=704)
    excluded = index(pd.concat([fourth, fifth, newest]), keys)
    return random.loc[~index(random, keys).isin(excluded)].sample(n=60000, random_state=907).sort_values('time_ms', kind='stable')


def features(service, raw, embedding=None):
    encoded, cheap = service.cheap(raw)
    if embedding is not None:
        user, video = embedding[0][encoded[:, 0]], embedding[1][encoded[:, 1]]
        cheap = np.column_stack((cheap, user, video, user * video))
    return encoded, cheap


def score(head, encoded_features, like_weight):
    gains = head(torch.from_numpy(encoded_features))
    if like_weight == 1:
        return gains.mean(1)
    return (gains[:, 0] + like_weight * gains[:, 1] + gains[:, 2]) / (like_weight + 2)


def gate(scores, cutoff):
    return scores > cutoff if cutoff is not None else np.zeros(len(scores), dtype=bool)


def dispatch(service, raw, encoded, upgrade):
    if not upgrade.any():
        return service.models['E1'](torch.from_numpy(encoded))
    if upgrade.all():
        return service.models['E3'](service.store.rich(raw, encoded))
    high, low = np.flatnonzero(upgrade), np.flatnonzero(~upgrade)
    output = torch.empty((len(raw), 3))
    output[low] = service.models['E1'](torch.from_numpy(encoded[low]))
    output[high] = service.models['E3'](service.store.rich(raw[high], encoded[high]))
    return output


def forward(service, raw, head, embedding, weight, cutoff):
    encoded, values = features(service, raw, embedding)
    return dispatch(service, raw, encoded, gate(score(head, values, weight), cutoff))


def locked_choices(service, heads, embeddings, raw, val_y, low, high, serving, routing, seed):
    e3_likes = routing.bce(val_y[:, 1], high[:, 1]).mean()
    e3_ap = average_precision_score(val_y[:, 1], high[:, 1])
    e3 = service.models['E3']
    functions = {'E3': lambda raw, _: e3(service.store.rich(raw))}
    records = []
    for name in ROUTERS:
        _, val_x = features(service, raw, embeddings[name])
        for weight in ((1,) if name == 'retuned_11' else (1, 2, 4, 8)):
            values = score(heads[name], val_x, weight)
            for coverage in COVERAGES:
                cutoff = float(np.quantile(values, 1 - coverage)) if coverage else None
                active = gate(values, cutoff)
                predictions = np.where(active[:, None], high, low)
                loss = routing.bce(val_y, predictions)
                like_bce = float(loss[:, 1].mean())
                like_ap = float(average_precision_score(val_y[:, 1], predictions[:, 1]))
                key = f'{name}_{weight}_{coverage}'
                row = dict(seed=seed, name=name, key=key, weight=weight, cutoff=cutoff, target=coverage,
                           coverage=float(active.mean()), macro_bce=float(loss.mean()), like_bce=like_bce, like_ap=like_ap,
                           guarded=bool(like_bce <= e3_likes + .001 and like_ap >= e3_ap - .005))
                records.append(row)
                functions[key] = lambda raw, _, name=name, weight=weight, cutoff=cutoff: forward(
                    service, raw, heads[name], embeddings[name], weight, cutoff)
    timings = routing.profile(functions, serving.sample_batches(raw, 1024, 18, seed + 14), seed)
    for row in records:
        row['p50_fraction_of_E3'] = timings[row['key']]['p50_us'] / timings['E3']['p50_us']
    selected = {}
    for name in ROUTERS:
        family = [row for row in records if row['name'] == name]
        feasible = [row for row in family if row['p50_fraction_of_E3'] <= CAP]
        guarded = [row for row in feasible if row['guarded']]
        winner = min(guarded or feasible, key=lambda row: row['macro_bce']) if feasible else min(
            family, key=lambda row: row['p50_fraction_of_E3'])
        selected[name] = {**winner, 'found_guarded_under_cap': bool(guarded), 'found_under_cap': bool(feasible)}
    viable = [row for row in selected.values() if row['found_guarded_under_cap']]
    capped = [row for row in selected.values() if row['found_under_cap']]
    best = min(viable or capped, key=lambda row: row['macro_bce']) if viable or capped else min(
        selected.values(), key=lambda row: row['p50_fraction_of_E3'])
    return selected, best, records


def fixed_budget(scores, gains, fraction):
    count = int(len(gains) * fraction)
    chosen = np.argsort(-scores, kind='stable')[:count]
    oracle = np.partition(np.maximum(gains, 0), -count)[-count:].sum()
    selected = gains[chosen]
    return dict(calls=count, precision=float(np.mean(selected > 0)),
                recall=float(np.sum(selected > 0) / np.sum(gains > 0)),
                gain=float(selected.sum() / len(gains)), recovered=float(selected.sum() / oracle))


def main(args):
    sys.path.insert(0, str(args.exp005.resolve()))
    from feature_store import FrozenStore, lookup
    sys.path.insert(0, str(args.exp002.resolve()))
    import collect_predictions as collector
    serving = load('serving', args.exp005 / 'run_experiment.py')
    routing = load('routing', args.exp004 / 'run_experiment.py')
    context = load('context', args.exp003 / 'run_experiment.py')
    previous = load('direct', args.exp006 / 'run_experiment.py')
    config = collector.yaml.safe_load((args.exp002 / 'configs/experiment.yaml').read_text())
    manifest = json.loads((args.exp002 / 'results/prediction_manifest.json').read_text())
    report006 = json.loads((args.exp006 / 'results/summary.json').read_text())
    report005 = json.loads((args.exp005 / 'results/summary.json').read_text())
    early = collector.read_events(args.early, True)
    standard, random = collector.read_events(args.standard), collector.read_events(args.random)
    fresh = fresh_test(random, standard, manifest, collector, serving, previous, args)
    if int(fresh.time_ms.min()) <= manifest['roles']['controller_validation']['last_ms']:
        raise ValueError('Test interactions must follow controller validation.')
    columns = ['seed', 'role', *serving.KEYS, *collector.TASKS, 'known_user', 'known_video']
    columns += [f'{expert}_{task}_logit' for expert in previous.EXPERTS for task in collector.TASKS]
    aligned = pd.read_csv(args.exp002 / 'results/aligned_predictions.csv.gz', usecols=columns)
    quality, timings, grids, choices, matched = [], [], [], [], []
    differences, test_users = {}, {}
    torch.set_num_threads(4)
    with threadpool_limits(limits=4):
        for seed in config['seeds']:
            baseline = json.loads((args.baseline_results / f'seed{seed}.json').read_text())
            source, users, videos, cutoff = collector.reconstruct_source(early, seed, config, baseline)
            store = FrozenStore(source, users, videos, cutoff, collector)
            models = {name: serving.load_model(name, config['experts'][name], store, seed, args, manifest, collector)
                      for name in ('E1', 'E3')}
            direct = previous.DirectService(store, models, lookup)
            cache = (models['E1'].user.weight.detach().numpy(), models['E1'].video.weight.detach().numpy())
            embeddings = {name: cache if name == 'embedding_59' else None for name in ROUTERS}
            records = aligned.loc[aligned.seed == seed]
            train, val = (records.loc[records.role == role] for role in ('controller_train', 'controller_validation'))
            train_raw, val_raw = train[serving.KEYS].to_numpy(), val[serving.KEYS].to_numpy()
            _, _, _, train_y = previous.array(train, collector, routing)
            val_labels, val_logits, _, val_y = previous.array(val, collector, routing)
            train11, val11 = [features(direct, raw)[1] for raw in (train_raw, val_raw)]
            direct.head = previous.fit(train11, val11, train_y, val_y, seed, context)
            heads = {'retuned_11': lambda values: direct.head(values).numpy().reshape(-1, 3, 2)[:, :, 1]}
            for name in ('task_11', 'embedding_59'):
                train_x, val_x = [features(direct, raw, embeddings[name])[1] for raw in (train_raw, val_raw)]
                heads[name] = context.fit_head('tiny_5', train_x, train_y[:, 1::2], val_x, val_y[:, 1::2], seed)[0]
            cheap_columns = [f'E1_{task}_logit' for task in collector.TASKS] + ['known_user', 'known_video']
            cascade_head = context.fit_head('tiny_5', train[cheap_columns].to_numpy(dtype=np.float32), train_y[:, 1::2],
                                            val[cheap_columns].to_numpy(dtype=np.float32), val_y[:, 1::2], seed)[0]
            cascade = serving.Service(store, models, {'tiny': cascade_head}, None, seed, context, routing)
            cascade_choice = next(row['routers']['tiny'] for row in report005['selected_policies'] if row['seed'] == seed)
            original = next(row for row in report006['selected_policies'] if row['seed'] == seed and row['family'] == 'binary')
            cost = next(row['union_us_per_interaction'] for row in report006['validation_union_costs'] if row['seed'] == seed)
            locked_cutoff = original['penalty'] * (cost['4'] - cost['1'])
            with torch.inference_mode():
                locked, best, grid = locked_choices(direct, heads, embeddings, val_raw, val_labels,
                                                    val_logits[:, :, 0], val_logits[:, :, 2], serving, routing, seed)
                choices.append(dict(seed=seed, choices=locked, best=best, original_cutoff=locked_cutoff))
                grids.extend(grid)
                for cohort, targets in [('standard_reused', records.loc[records.role == 'final_test']), ('random_new', fresh)]:
                    raw = targets[serving.KEYS].to_numpy()
                    labels = targets[list(collector.TASKS)].to_numpy()
                    e1_features = torch.cat([serving.timed_features(cascade, part) for part in np.array_split(raw, len(raw) // 4096 + 1)])
                    low = e1_features[:, :3].numpy()
                    high = torch.cat([cascade.fixed('E3', part) for part in np.array_split(raw, len(raw) // 4096 + 1)]).numpy()
                    gain_by_task = routing.bce(labels, low) - routing.bce(labels, high)
                    gain = gain_by_task.mean(1)
                    all_scores = {name: score(heads[name], features(direct, raw, embeddings[name])[1], locked[name]['weight']) for name in ROUTERS}
                    all_scores['original_simple_dispatch'] = score(heads['retuned_11'], features(direct, raw)[1], 1)
                    all_scores['cascade_score'] = cascade_head(e1_features).mean(1)
                    matched.extend(dict(seed=seed, cohort=cohort, policy=name, **fixed_budget(scores, gain, FIXED_FRACTION))
                                   for name, scores in all_scores.items())
                    active, cascade_mask = cascade.decisions('tiny', cascade_choice, raw, e1_features)
                    scored = {'E1': (low, 0), 'E3': (high, len(raw)),
                              'cascade': (np.where(cascade_mask, high, low), int(active.sum()))}
                    methods = {'E1': lambda raw, _: cascade.fixed('E1', raw),
                               'E3': lambda raw, _: cascade.fixed('E3', raw),
                               'cascade': lambda raw, _: cascade.routed('tiny', cascade_choice, raw)}
                    cached = [('original_simple_dispatch', 'retuned_11', 1, locked_cutoff)]
                    cached += [(name, name, policy['weight'], policy['cutoff']) for name, policy in locked.items()]
                    cached += [('selected_on_validation', best['name'], best['weight'], best['cutoff'])]
                    for name, model, weight, cutoff in cached:
                        selected = gate(all_scores[model] if name != 'original_simple_dispatch' else all_scores[name], cutoff)
                        scored[name] = (np.where(selected[:, None], high, low), int(selected.sum()))
                        methods[name] = lambda raw, _, model=model, weight=weight, cutoff=cutoff: forward(
                            direct, raw, heads[model], embeddings[model], weight, cutoff)
                    original_route = direct.route(raw[:1024], previous.FAMILIES['binary'], np.array([cost['1'], cost['4']]),
                                                  original['penalty'])
                    torch.testing.assert_close(methods['original_simple_dispatch'](raw[:1024], None), original_route,
                                               rtol=1e-5, atol=2e-5)
                    baseline_loss = routing.bce(labels, low).mean()
                    old_loss = routing.bce(labels, scored['original_simple_dispatch'][0])
                    e3_loss = routing.bce(labels, high)
                    test_users[cohort] = targets.user_id.to_numpy()
                    for name, (output, count) in scored.items():
                        torch.testing.assert_close(methods[name](raw[:1024], None), torch.from_numpy(output[:1024]),
                                                   rtol=2e-5, atol=3e-5)
                        result, loss = routing.report_quality(labels, output, baseline_loss)
                        quality.append(dict(seed=seed, cohort=cohort, policy=name, attention_fraction=count / len(raw), **result))
                        for reference, comparator in [('original', old_loss), ('E3', e3_loss)]:
                            differences.setdefault((cohort, name, reference), []).append((loss - comparator).mean(1))
                    for size, trials in [(1, 400), (1024, 64)]:
                        timed = {name: method for name, method in methods.items() if name != 'selected_on_validation'}
                        points = routing.profile(timed, serving.sample_batches(raw, size, trials, seed + size), seed)
                        timings.extend(dict(seed=seed, cohort=cohort, policy=name, batch_size=size, **point) for name, point in points.items())
                    print(f'Seed {seed}: locked thresholds, dispatch equivalence, and {cohort} evaluation complete.', flush=True)
    paired = [dict(cohort=cohort, policy=policy, reference=reference,
                   ci95_diff=routing.cluster_ci(values, test_users[cohort], 908))
              for (cohort, policy, reference), values in differences.items()]
    args.output.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(timings).to_csv(args.output / 'cpu.csv', index=False)
    pd.DataFrame(grids).to_csv(args.output / 'validation.csv', index=False)
    pd.DataFrame(matched).to_csv(args.output / 'matched_budget.csv', index=False)
    summary = dict(fresh_rows=len(fresh), fresh_fingerprint=collector.fingerprint(fresh),
                   prevalence=fresh[list(collector.TASKS)].mean().to_dict(), fixed_budget=FIXED_FRACTION,
                   quality=quality, timings=timings, chosen=choices, paired=paired, matched=matched)
    (args.output / 'summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    for flag in ('early','standard','random','exp002','exp003','exp004','exp005','exp006','checkpoints','baseline-results','output'):
        parser.add_argument('--' + flag, required=True, type=Path)
    main(parser.parse_args())
