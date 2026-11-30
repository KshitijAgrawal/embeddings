import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, roc_auc_score
from threadpoolctl import threadpool_limits


TASKS = ('is_click', 'is_like', 'long_view')
KEYS = ('user_id', 'video_id', 'time_ms')
COVERAGES = (0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50, 0.60, 0.75, 1.0)
BUDGETS = {'lean_50': 0.50, 'balanced_80': 0.80}


def bce(labels, logits):
    logits = np.asarray(logits, dtype=np.float64)
    return np.logaddexp(0, logits) - labels * logits


def candidate_masks(scores, threshold, mode):
    active = np.maximum(scores, 0).mean(axis=1)
    execute = (active > 0) & (active >= threshold) if threshold is not None else np.zeros(len(scores), bool)
    mask = execute[:, None]
    return execute, mask & (scores > 0) if mode == 'taskwise' else np.broadcast_to(mask, scores.shape)


def route(cheap, attention, head, feature_fn, threshold, mode, ids, rich):
    features = feature_fn(cheap, ids, False)
    prediction = features[:, :3].contiguous()
    scores = torch.from_numpy(head(features))
    if threshold is None:
        return prediction
    value = scores.clamp_min(0).mean(dim=1)
    rows = torch.where((value > 0) & (value >= threshold))[0]
    if len(rows):
        upgrades = attention(rich.index_select(0, rows))
        if mode == 'taskwise':
            upgrades = torch.where(scores.index_select(0, rows) > 0, upgrades, prediction.index_select(0, rows))
        prediction.index_copy_(0, rows, upgrades)
    return prediction


def batches(ids, rich, size, count, seed):
    rng = np.random.default_rng(seed)
    for _ in range(count):
        idx = torch.from_numpy(rng.choice(len(ids), size=size, replace=False))
        yield ids.index_select(0, idx), rich.index_select(0, idx)


def profile(policies, inputs, seed):
    rng = np.random.default_rng(seed)
    timings = {name: [] for name in policies}
    names = list(policies)
    with torch.inference_mode():
        for forward in policies.values():
            for _ in range(5):
                forward(*inputs[0])
        for batch in inputs:
            for name in rng.permutation(names):
                start = time.perf_counter_ns()
                policies[name](*batch)
                timings[name].append((time.perf_counter_ns() - start) / 1000)
    return {name: dict(p50_us=float(np.median(values)), p95_us=float(np.quantile(values, 0.95)))
            for name, values in timings.items()}


def choose_policy(labels, low, high, scores, ids, rich, cheap, attention, head, feature_fn, seed):
    value = np.maximum(scores, 0).mean(axis=1)
    records, functions = [], {'E3': lambda ids, rich: attention(rich)}
    for mode in ('taskwise', 'all_tasks'):
        for target in COVERAGES:
            threshold = float(np.quantile(value, 1.0 - target)) if target else None
            active, mask = candidate_masks(scores, threshold, mode)
            name = f'{mode}_{target:.2f}'
            records.append(dict(seed=seed, name=name, mode=mode, threshold=threshold,
                                target_coverage=target, actual_coverage=float(active.mean()),
                                macro_bce=float(bce(labels, np.where(mask, high, low)).mean())))
            functions[name] = lambda ids, rich, threshold=threshold, mode=mode: route(
                cheap, attention, head, feature_fn, threshold, mode, ids, rich)
    cpu = profile(functions, list(batches(ids, rich, 1024, 30, seed)), seed)
    for row in records:
        row['cpu_p50_us'] = cpu[row['name']]['p50_us']
        row['cpu_fraction_of_E3'] = row['cpu_p50_us'] / cpu['E3']['p50_us']
    selected = {}
    for label, budget in BUDGETS.items():
        feasible = [entry for entry in records if entry['cpu_fraction_of_E3'] <= budget]
        if not feasible:
            raise ValueError(f'No routing candidate met validation CPU budget {budget}.')
        selected[label] = min(feasible, key=lambda x: (x['macro_bce'], x['cpu_p50_us']))
    return selected, records


def oracle_gain(labels, low, high, upgrades):
    margin = (bce(labels, low) - bce(labels, high)).clip(min=0).mean(axis=1)
    if upgrades == 0:
        return 0.0
    return float(np.partition(margin, -upgrades)[-upgrades:].sum() / len(labels))


def report_quality(labels, predictions, starting_loss):
    losses = bce(labels, predictions)
    metrics = [dict(task=task, bce=float(losses[:, index].mean()),
                    auc=float(roc_auc_score(labels[:, index], predictions[:, index])),
                    average_precision=float(average_precision_score(labels[:, index], predictions[:, index])))
               for index, task in enumerate(TASKS)]
    return dict(macro_bce=float(losses.mean()), bce_saved_vs_E1=float(starting_loss - losses.mean()),
                tasks=metrics), losses


def cluster_ci(nonindependent_deltas, user_ids, seed):
    deltas = np.stack(nonindependent_deltas).mean(axis=0)
    _, groups = np.unique(user_ids, return_inverse=True)
    sums = np.bincount(groups, weights=deltas)
    sizes = np.bincount(groups)
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(1500):
        keys = rng.integers(0, len(sizes), size=len(sizes))
        draws.append(float(sums[keys].sum() / sizes[keys].sum()))
    return [float(value) for value in np.quantile(draws, [0.025, 0.975])]


def main(args):
    sys.path.insert(0, str(args.exp003.resolve()))
    from run_experiment import basic_ids, e1_features, fit_head, load_expert
    sys.path.insert(0, str(args.exp002.resolve()))
    import collect_predictions as collector

    config = collector.yaml.safe_load((args.exp002 / 'configs/experiment.yaml').read_text())
    manifest = json.loads((args.exp002 / 'results/prediction_manifest.json').read_text())
    early = collector.read_events(args.early, outcomes=True)
    standard = collector.read_events(args.standard)
    random = collector.read_events(args.random)
    random = random.loc[random.time_ms >= manifest['roles']['final_test']['first_ms']]
    standard_keys = pd.MultiIndex.from_frame(standard[list(KEYS)])
    random = random.loc[~pd.MultiIndex.from_frame(random[list(KEYS)]).isin(standard_keys)]
    prior = random.sample(n=60000, random_state=2026).sort_values('time_ms', kind='stable')
    exp003_summary = json.loads((args.exp003 / 'results/summary.json').read_text())
    if collector.fingerprint(prior) != exp003_summary['fresh_fingerprint']:
        raise ValueError('Could not reconstruct the earlier random holdout to exclude it.')
    earlier_keys = pd.MultiIndex.from_frame(prior[list(KEYS)])
    remaining = random.loc[~pd.MultiIndex.from_frame(random[list(KEYS)]).isin(earlier_keys)]
    random_test = remaining.drop_duplicates(list(KEYS)).sample(n=args.test_rows, random_state=704).sort_values('time_ms', kind='stable')
    columns = ['seed', 'role', 'example_id', *KEYS, *TASKS, 'known_user', 'known_video']
    columns += [f'{expert}_{task}_logit' for expert in ('E1', 'E3') for task in TASKS]
    aligned = pd.read_csv(args.exp002 / 'results/aligned_predictions.csv.gz', usecols=columns)
    if int(random_test.time_ms.min()) <= manifest['roles']['controller_validation']['last_ms']:
        raise ValueError('New randomized evaluation overlaps controller development.')
    review = dict(fingerprint=collector.fingerprint(random_test), rows=len(random_test),
                  prevalence=random_test[list(TASKS)].mean().to_dict(),
                  prior_random_fingerprint=collector.fingerprint(prior), time_min_ms=int(random_test.time_ms.min()),
                  time_max_ms=int(random_test.time_ms.max()))
    all_quality, all_timings, all_selected, all_validation = [], [], [], []
    differences, user_ids = {}, {}
    torch.set_num_threads(4)
    with threadpool_limits(limits=4):
        for seed in config['seeds']:
            baseline = json.loads((args.baseline_results / f'seed{seed}.json').read_text())
            source, users, videos, cutoff = collector.reconstruct_source(early, seed, config, baseline)
            frame = aligned.loc[aligned.seed == seed]
            prior_low = frame[[f'E1_{task}_logit' for task in TASKS]].to_numpy()
            prior_high = frame[[f'E3_{task}_logit' for task in TASKS]].to_numpy()
            prior_labels = frame[list(TASKS)].to_numpy()
            train, valid, reused = [frame.role.to_numpy() == role for role in
                                    ('controller_train', 'controller_validation', 'final_test')]
            def prepared(targets):
                return collector.prepare_later(source, users, videos, cutoff, targets)[:5]
            validation_metadata = prepared(frame.loc[valid])
            cheap, _ = load_expert('small_mlp', seed, args.checkpoints, manifest, validation_metadata, collector)
            attention, _ = load_expert('richer_attention', seed, args.checkpoints, manifest, validation_metadata, collector)
            stored_features = np.column_stack((prior_low, frame[['known_user', 'known_video']])).astype(np.float32)
            gain = bce(prior_labels, prior_low) - bce(prior_labels, prior_high)
            predictor, params = fit_head('tiny_5', stored_features[train], gain[train], stored_features[valid], gain[valid], seed)
            with torch.inference_mode():
                val_ids, val_rich, _, _, _ = validation_metadata
                val_features = torch.cat([e1_features(cheap, chunk, False) for chunk in val_ids.split(8192)])
                np.testing.assert_allclose(val_features.numpy(), stored_features[valid], rtol=1e-5, atol=2e-5)
                val_scores = predictor(val_features)
                selected, candidates = choose_policy(prior_labels[valid], prior_low[valid], prior_high[valid], val_scores,
                                                      val_ids, val_rich, cheap, attention, predictor, e1_features, seed)
                all_validation.extend(candidates)
                all_selected.extend(dict(policy=name, **record) for name, record in selected.items())

                for cohort, targets in (('standard_reused', frame.loc[reused]), ('random_new', random_test)):
                    ids, rich, _, _, _ = prepared(targets)
                    labels = targets[list(TASKS)].to_numpy()
                    features = torch.cat([e1_features(cheap, chunk, False) for chunk in ids.split(8192)])
                    low, high = features[:, :3].numpy(), collector.predict(attention, rich).numpy()
                    if cohort == 'standard_reused':
                        np.testing.assert_allclose(low, prior_low[reused], rtol=1e-5, atol=2e-5)
                        np.testing.assert_allclose(high, prior_high[reused], rtol=1e-5, atol=2e-5)
                    quality = {'E1': (low, 0), 'E3': (high, len(labels))}
                    functions = {'E1': lambda ids, rich: cheap(ids), 'E3': lambda ids, rich: attention(rich),
                                 'E1_plus_head': lambda ids, rich: predictor(e1_features(cheap, ids, False))}
                    scores = predictor(features)
                    for name, record in selected.items():
                        threshold, mode = record['threshold'], record['mode']
                        active, mask = candidate_masks(scores, threshold, mode)
                        quality[name] = (np.where(mask, high, low), int(active.sum()))
                        functions[name] = lambda ids, rich, threshold=threshold, mode=mode: route(
                            cheap, attention, predictor, e1_features, threshold, mode, ids, rich)
                        torch.testing.assert_close(functions[name](ids[:1024], rich[:1024]),
                                                   torch.from_numpy(quality[name][0][:1024]), rtol=2e-5, atol=3e-5)
                    start = bce(labels, low).mean()
                    attention_loss = bce(labels, high)
                    user_ids[cohort] = targets.user_id.to_numpy()
                    for name, (prediction, count) in quality.items():
                        quality_row, loss = report_quality(labels, prediction, start)
                        oracle = oracle_gain(labels, low, high, count) if name in BUDGETS else None
                        if name in BUDGETS:
                            differences.setdefault((cohort, name), []).append((loss - attention_loss).mean(axis=1))
                        all_quality.append(dict(seed=seed, cohort=cohort, policy=name, rows=len(labels),
                                                attention_fraction=count / len(labels), attention_calls=count,
                                                conditional_oracle_gain=oracle,
                                                oracle_fraction=quality_row['bce_saved_vs_E1'] / oracle if oracle else None,
                                                **quality_row))
                    for size, trials in ((1, 480), (1024, 64)):
                        timing = profile(functions, list(batches(ids, rich, size, trials, seed + size)), seed)
                        for name, values in timing.items():
                            all_timings.append(dict(seed=seed, cohort=cohort, policy=name, batch_size=size,
                                                    trials=trials, **values))
                    print(f'Seed {seed}: finished {cohort} with validation-selected routing policies.', flush=True)
    intervals = [dict(cohort=cohort, policy=policy, delta_bce_vs_E3_ci95=cluster_ci(values, user_ids[cohort], 705))
                 for (cohort, policy), values in differences.items()]
    args.output.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(all_timings).to_csv(args.output / 'cpu.csv', index=False)
    pd.DataFrame(all_validation).to_csv(args.output / 'validation_frontier.csv', index=False)
    summary = dict(random_test=review, policy_budgets=BUDGETS, predictor_parameters=params,
                   selected_policies=all_selected, quality=all_quality, cpu=all_timings, intervals=intervals)
    (args.output / 'summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Test validation-selected conditional execution against always-E3.')
    for flag in ('early', 'standard', 'random', 'exp002', 'exp003', 'checkpoints', 'baseline-results', 'output'):
        parser.add_argument(f'--{flag}', type=Path, required=True)
    parser.add_argument('--test-rows', type=int, default=90000)
    main(parser.parse_args())
