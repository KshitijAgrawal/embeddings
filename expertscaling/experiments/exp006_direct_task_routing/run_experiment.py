import argparse
import copy
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score
from threadpoolctl import threadpool_limits
from torch import nn


EXPERTS = ('E1', 'E2', 'E3')
FAMILIES = {
    'binary': np.array([(0, 0, 0), (2, 2, 2)]),
    'three_way': np.array([(0, 0, 0), (1, 1, 1), (2, 2, 2)]),
    'task_aware': np.array(list(itertools.product(range(3), repeat=3))),
}
PENALTIES = np.r_[0, np.geomspace(0.00005, 0.15, 14)]
CAP = .70
LIKE_BCE_MARGIN = .001
LIKE_AP_MARGIN = .005


def union_code(action):
    return sum(1 << int(expert) for expert in np.unique(action))


def choose(gains, actions, cost, penalty):
    scores = gains[:, np.arange(3), actions].mean(axis=-1)
    return actions[(scores - penalty * cost).argmax(axis=1)]


class DirectService:
    def __init__(self, store, models, lookup):
        self.store, self.models, self.lookup = store, models, lookup
        self.history_length = np.count_nonzero(store.events, axis=1).astype(np.float32) / 40

    def cheap(self, raw):
        encoded = self.store.ids(raw)
        users = self.lookup(self.store.history_users, raw[:, 0])
        videos = self.lookup(self.store.history_videos, raw[:, 1])
        features = np.empty((len(raw), 11), dtype=np.float32)
        features[:, 0] = encoded[:, 0] != len(self.store.train_users)
        features[:, 1] = encoded[:, 1] != len(self.store.train_videos)
        features[:, 2:6], features[:, 6:10] = self.store.user_stats[users], self.store.video_stats[videos]
        features[:, 10] = self.history_length[users]
        return encoded, features

    def execute(self, raw, assignment, encoded=None):
        encoded = self.store.ids(raw) if encoded is None else encoded
        output = torch.zeros((len(raw), 3))
        rich_rows = np.flatnonzero((assignment != 0).any(1))
        rich = self.store.rich(raw[rich_rows], encoded[rich_rows]) if len(rich_rows) else None
        for index, name in enumerate(EXPERTS):
            rows = np.flatnonzero((assignment == index).any(1))
            if len(rows) == 0:
                continue
            if index == 0:
                inputs = torch.from_numpy(encoded[rows])
            else:
                inputs = rich if len(rows) == len(rich_rows) else rich[np.searchsorted(rich_rows, rows)]
            predictions = self.models[name](inputs)
            mask = torch.from_numpy(assignment[rows] == index)
            output[rows] = torch.where(mask, predictions, output[rows])
        return output

    def gains(self, features):
        values = self.head(torch.from_numpy(features)).numpy().reshape(-1, 3, 2)
        gains = np.zeros((*values.shape[:2], 3), dtype=np.float32)
        gains[:, :, 1:] = values
        return gains

    def route(self, raw, actions, cost, penalty):
        encoded, features = self.cheap(raw)
        allocation = choose(self.gains(features), actions, cost, penalty)
        return self.execute(raw, allocation, encoded)


def fit(train, validation, y, val_y, seed, context):
    torch.manual_seed(seed)
    center, scale = context.normalize_features(train)
    mean, spread = y.mean(0).astype(np.float32), y.std(0).clip(min=1e-6).astype(np.float32)
    inputs, val_inputs = map(lambda x: torch.from_numpy((x - center) / scale), (train, validation))
    labels, val_labels = map(lambda x: torch.from_numpy(((x - mean) / spread).astype(np.float32)), (y, val_y))
    head = nn.Sequential(nn.Linear(11, 16), nn.ReLU(), nn.Linear(16, 6))
    optimizer = torch.optim.AdamW(head.parameters(), lr=.002, weight_decay=.01)
    best = float('inf')
    for epoch in range(12):
        for rows in torch.randperm(len(inputs)).split(2048):
            loss = nn.functional.mse_loss(head(inputs[rows]), labels[rows])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        with torch.no_grad():
            loss = float(nn.functional.mse_loss(head(val_inputs), val_labels))
        if loss < best:
            best, best_epoch, state = loss, epoch, copy.deepcopy(head.state_dict())
        if epoch - best_epoch >= 3:
            break
    head.load_state_dict(state)
    context.fold_input(head[0], center, scale)
    with torch.no_grad():
        factor = torch.from_numpy(spread)
        head[-1].weight.mul_(factor[:, None])
        head[-1].bias.mul_(factor).add_(torch.from_numpy(mean))
    return head.eval()


def constrained_oracle(losses, actions, costs, budget):
    columns = np.arange(3)
    available = np.column_stack([losses[:, columns, action].mean(1) for action in actions])
    low, high = 0.0, 1.0
    def evaluate(penalty):
        scores = available + penalty * costs
        indices = scores.argmin(axis=1)
        return float(scores[np.arange(len(scores)), indices].mean() - penalty * budget), costs[indices].mean()
    lower_bound, cost = evaluate(0)
    if cost <= budget + 1e-10:
        return lower_bound
    while evaluate(high)[1] > budget + 1e-10 and high < 1e6:
        high *= 2
    for _ in range(42):
        mid = (high + low) / 2
        value, cost = evaluate(mid)
        lower_bound = max(lower_bound, value)
        if cost > budget + 1e-10:
            low = mid
        else:
            high = mid
    return lower_bound


def heldout(random, standard, manifest, args, collector, serving):
    start = manifest['roles']['final_test']['first_ms']
    previous = serving.test_cohort(random, standard, start, args, collector)
    last = json.loads((args.exp005 / 'results/summary.json').read_text())['fresh_fingerprint']
    if collector.fingerprint(previous) != last:
        raise ValueError('Could not reconstruct Experiment 005 evaluation cohort.')
    random = random.loc[random.time_ms >= start]
    def keys(frame):
        return pd.MultiIndex.from_frame(frame[serving.KEYS])
    random = random.loc[~keys(random).isin(keys(standard))]
    third = random.sample(n=60000, random_state=2026)
    random = random.loc[~keys(random).isin(keys(third))].drop_duplicates(serving.KEYS)
    fourth = random.sample(n=90000, random_state=704)
    remaining = random.loc[~keys(random).isin(keys(fourth)) & ~keys(random).isin(keys(previous))]
    return remaining.sample(n=90000, random_state=806).sort_values('time_ms', kind='stable')


def array(frame, collector, routing):
    logits = np.stack([frame[[f'{expert}_{task}_logit' for task in collector.TASKS]].to_numpy()
                       for expert in EXPERTS], axis=-1)
    labels = frame[list(collector.TASKS)].to_numpy()
    losses = routing.bce(labels[..., None], logits)
    return labels, logits, losses, (losses[:, :, :1] - losses[:, :, 1:]).reshape(-1, 6)


def main(args):
    sys.path.insert(0, str(args.exp005.resolve()))
    from feature_store import FrozenStore, lookup
    sys.path.insert(0, str(args.exp002.resolve()))
    import collect_predictions as collector
    from importlib.util import spec_from_file_location, module_from_spec
    spec = spec_from_file_location('serving', args.exp005 / 'run_experiment.py')
    serving = module_from_spec(spec)
    spec.loader.exec_module(serving)
    context = serving.import_file('context', args.exp003 / 'run_experiment.py')
    routing = serving.import_file('routing', args.exp004 / 'run_experiment.py')
    config = collector.yaml.safe_load((args.exp002 / 'configs/experiment.yaml').read_text())
    manifest = json.loads((args.exp002 / 'results/prediction_manifest.json').read_text())
    prior = json.loads((args.exp005 / 'results/summary.json').read_text())
    early, standard, random = collector.read_events(args.early, True), collector.read_events(args.standard), collector.read_events(args.random)
    fresh = heldout(random, standard, manifest, args, collector, serving)
    fields = ['seed', 'role', *serving.KEYS, *collector.TASKS, 'known_user', 'known_video']
    fields += [f'{expert}_{task}_logit' for expert in EXPERTS for task in collector.TASKS]
    aligned = pd.read_csv(args.exp002 / 'results/aligned_predictions.csv.gz', usecols=fields)
    quality, timing, validation, selected_records, seed_costs = [], [], [], [], []
    intervals, cohort_users = {}, {}
    torch.set_num_threads(4)
    with threadpool_limits(limits=4):
        for seed in config['seeds']:
            report = json.loads((args.baseline_results / f'seed{seed}.json').read_text())
            source, users, videos, cutoff = collector.reconstruct_source(early, seed, config, report)
            store = FrozenStore(source, users, videos, cutoff, collector)
            models = {name: serving.load_model(name, kind, store, seed, args, manifest, collector)
                      for name, kind in config['experts'].items()}
            direct = DirectService(store, models, lookup)
            frame = aligned.loc[aligned.seed == seed]
            train, val = (frame.loc[frame.role == role] for role in ('controller_train', 'controller_validation'))
            train_raw, val_raw = train[serving.KEYS].to_numpy(), val[serving.KEYS].to_numpy()
            train_labels, train_logits, train_loss, train_gain = array(train, collector, routing)
            val_labels, val_logits, val_loss, val_gain = array(val, collector, routing)
            train_x, val_x = [direct.cheap(raw)[1] for raw in (train_raw, val_raw)]
            direct.head = fit(train_x, val_x, train_gain, val_gain, seed, context)
            cheap_columns = lambda frame: frame[[f'E1_{task}_logit' for task in collector.TASKS] + ['known_user', 'known_video']].to_numpy(dtype=np.float32)
            head = context.fit_head('tiny_5', cheap_columns(train), train_gain[:, 1::2],
                                    cheap_columns(val), val_gain[:, 1::2], seed)[0]
            cascade = serving.Service(store, models, {'tiny': head}, None, seed, context, routing)
            prior_choice = next(item['routers']['tiny'] for item in prior['selected_policies'] if item['seed'] == seed)
            with torch.inference_mode():
                unions = {}
                for action in FAMILIES['task_aware']:
                    unions.setdefault(union_code(action), action)
                union_functions = {str(code): (lambda raw, _, action=action: direct.execute(
                    raw, np.broadcast_to(action, (len(raw), 3)))) for code, action in unions.items()}
                fixed_functions = {name: (lambda raw, _, name=name: cascade.fixed(name, raw)) for name in EXPERTS}
                union_timings = routing.profile({**union_functions, **fixed_functions},
                                                serving.sample_batches(val_raw, 1024, 38, seed), seed)
                cost_model = {code: (union_timings[EXPERTS[int(np.log2(code))]] if code in (1, 2, 4)
                                     else union_timings[str(code)])['p50_us'] / 1024 for code in unions}
                seed_costs.append(dict(seed=seed, union_us_per_interaction=cost_model))
                val_scores = direct.gains(val_x)
                functions = {'E3': fixed_functions['E3']}
                candidates = []
                e3_like_bce = float(val_loss[:, 1, 2].mean())
                e3_like_ap = average_precision_score(val_labels[:, 1], val_logits[:, 1, 2])
                for family, choices in FAMILIES.items():
                    prices = np.array([cost_model[union_code(choice)] for choice in choices])
                    for index, penalty in enumerate(PENALTIES):
                        key = f'{family}_{index}'
                        action = choose(val_scores, choices, prices, penalty)
                        output = np.take_along_axis(val_logits, action[..., None], axis=-1).squeeze(-1)
                        losses = routing.bce(val_labels, output)
                        like_ap = float(average_precision_score(val_labels[:, 1], output[:, 1]))
                        guard = losses[:, 1].mean() <= e3_like_bce + LIKE_BCE_MARGIN and like_ap >= e3_like_ap - LIKE_AP_MARGIN
                        row = dict(seed=seed, family=family, key=key, penalty=float(penalty), macro_bce=float(losses.mean()),
                                   like_bce=float(losses[:, 1].mean()), like_ap=like_ap, like_guardrails=bool(guard))
                        candidates.append(row)
                        functions[key] = lambda raw, _, choices=choices, prices=prices, penalty=penalty: direct.route(raw, choices, prices, penalty)
                val_perf = routing.profile(functions, serving.sample_batches(val_raw, 1024, 25, seed + 1), seed)
                for row in candidates:
                    row['p50_fraction_of_E3'] = val_perf[row['key']]['p50_us'] / val_perf['E3']['p50_us']
                validation.extend(candidates)
                locked = {}
                for family in FAMILIES:
                    rows = [row for row in candidates if row['family'] == family]
                    feasible = [row for row in rows if row['p50_fraction_of_E3'] <= CAP]
                    guarded = [row for row in feasible if row['like_guardrails']]
                    winner = min(guarded or feasible, key=lambda row: row['macro_bce']) if feasible else min(
                        rows, key=lambda row: row['p50_fraction_of_E3'])
                    locked[family] = winner
                    selected_records.append(dict(**winner, guarded_candidate_available=bool(guarded)))
                for cohort, examples in [('standard_reused', frame.loc[frame.role == 'final_test']), ('random_new', fresh)]:
                    raw = examples[serving.KEYS].to_numpy()
                    labels = examples[list(collector.TASKS)].to_numpy()
                    outputs = np.stack([torch.cat([cascade.fixed(name, batch) for batch in np.array_split(raw, len(raw) // 4096 + 1)]).numpy()
                                        for name in EXPERTS], axis=-1)
                    if cohort == 'standard_reused':
                        np.testing.assert_allclose(outputs, array(examples, collector, routing)[1], rtol=1e-5, atol=3e-5)
                    losses = routing.bce(labels[..., None], outputs)
                    cheap_loss = losses[:, :, 0].mean()
                    features = torch.cat([serving.timed_features(cascade, batch) for batch in np.array_split(raw, len(raw) // 4096 + 1)])
                    cascade_active, mask = cascade.decisions('tiny', prior_choice, raw, features)
                    assignments = {name: np.full((len(raw), 3), index) for index, name in enumerate(EXPERTS)}
                    assignments['cascade'] = np.where(mask, 2, 0)
                    results_cost = {}
                    scores = direct.gains(direct.cheap(raw)[1])
                    test_functions = dict(fixed_functions, cascade=lambda raw, _: cascade.routed('tiny', prior_choice, raw))
                    for family, winner in locked.items():
                        actions = FAMILIES[family]
                        costs = np.array([cost_model[union_code(action)] for action in actions])
                        assignments[family] = choose(scores, actions, costs, winner['penalty'])
                        results_cost[family] = actions, costs
                        test_functions[family] = lambda raw, _, actions=actions, costs=costs, winner=winner: direct.route(raw, actions, costs, winner['penalty'])
                    for name, assignment in assignments.items():
                        pred = np.take_along_axis(outputs, assignment[..., None], axis=-1).squeeze(-1)
                        torch.testing.assert_close(test_functions[name](raw[:1024], None), torch.from_numpy(pred[:1024]), rtol=2e-5, atol=3e-5)
                        result, model_loss = routing.report_quality(labels, pred, cheap_loss)
                        recovery = oracle_bce = None
                        executed = np.column_stack([(assignment == expert).any(1) for expert in range(3)])
                        codes = executed @ np.array([1, 2, 4])
                        if name == 'cascade':
                            executed[:, 0], executed[:, 2] = True, cascade_active
                            codes = 1 + 4 * cascade_active
                            improvement = losses[:, :, 0] - losses[:, :, 2]
                            if cascade_active.any():
                                gain = improvement.clip(min=0).mean(1) if prior_choice['mode'] == 'taskwise' else improvement.mean(1).clip(min=0)
                                count = int(cascade_active.sum())
                                oracle_bce = float(cheap_loss - np.partition(gain, -count)[-count:].sum() / len(gain))
                        elif name in results_cost:
                            actions, costs = results_cost[name]
                            budget = float(np.mean(np.array([0] + [cost_model[index] for index in range(1, 8)])[codes]))
                            oracle_bce = constrained_oracle(losses, actions, costs, budget)
                        if oracle_bce is not None and cheap_loss > oracle_bce + 1e-10:
                            recovery = float(result['bce_saved_vs_E1'] / (cheap_loss - oracle_bce))
                        quality.append(dict(seed=seed, cohort=cohort, policy=name, oracle_bce=oracle_bce, oracle_recovery=recovery,
                                            expert_execution_fractions=executed.mean(0).tolist(),
                                            mixed_fraction=float((executed.sum(1) > 1).mean()) if name != 'cascade' else float(cascade_active.mean()),
                                            **result))
                        intervals.setdefault((cohort, name), []).append((model_loss - losses[:, :, 2]).mean(1))
                    cohort_users[cohort] = examples.user_id.to_numpy()
                    for size, trials in [(1, 480), (1024, 64)]:
                        test_perf = routing.profile(test_functions, serving.sample_batches(raw, size, trials, seed + size), seed)
                        timing.extend(dict(seed=seed, cohort=cohort, policy=name, batch_size=size, **point)
                                      for name, point in test_perf.items())
                    print(f'Seed {seed}: {cohort} complete.', flush=True)
    paired = [dict(cohort=cohort, policy=name, delta_bce_vs_E3_ci95=routing.cluster_ci(values, cohort_users[cohort], 807))
              for (cohort, name), values in intervals.items()]
    args.output.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(validation).to_csv(args.output / 'validation.csv', index=False)
    pd.DataFrame(timing).to_csv(args.output / 'cpu.csv', index=False)
    summary = dict(fresh_rows=len(fresh), fresh_fingerprint=collector.fingerprint(fresh), quality=quality, timing=timing,
                   paired_intervals=paired, selected_policies=selected_records, validation_union_costs=seed_costs)
    (args.output / 'summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    for flag in ('early','standard','random','exp002','exp003','exp004','exp005','checkpoints','baseline-results','output'):
        parser.add_argument('--' + flag, required=True, type=Path)
    main(parser.parse_args())
