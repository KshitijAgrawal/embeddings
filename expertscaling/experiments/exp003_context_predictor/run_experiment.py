import argparse
import copy
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from threadpoolctl import threadpool_limits
from torch import nn


EXPERTS = ('small_mlp', 'richer_attention')
TASKS = ('is_click', 'is_like', 'long_view')
VARIANTS = ('boosted_5', 'linear_5', 'linear_53', 'tiny_5', 'tiny_53')
FRACTION = 0.20


def e1_features(model, ids, contextual):
    user_ids, video_ids = ids[:, 0], ids[:, 1]
    user, video = model.user(user_ids), model.video(video_ids)
    bias = model.user_bias(user_ids) + model.video_bias(video_ids) + model.bias
    logits = model.net(torch.cat((user, video), dim=1)) + bias
    if contextual is None:
        return logits
    flags = ((user_ids != model.user.padding_idx).unsqueeze(1), (video_ids != model.video.padding_idx).unsqueeze(1))
    if contextual:
        return torch.cat((logits, user, video, user * video, *flags), dim=1)
    return torch.cat((logits, *flags), dim=1)


def basic_ids(targets, user_keys, video_keys):
    user, video = user_keys.get_indexer(targets.user_id), video_keys.get_indexer(targets.video_id)
    return torch.from_numpy(np.column_stack((np.where(user < 0, len(user_keys), user),
                                            np.where(video < 0, len(video_keys), video))))


def pair_gains(labels, low, high):
    return (np.logaddexp(0, low) - np.logaddexp(0, high)) - labels * (low - high)


def matrix_features(context, kind):
    return context if kind.endswith('_53') else np.concatenate((context[:, :3], context[:, -2:]), axis=1)


def top_budget(scores, gains):
    count = int(len(scores) * FRACTION)
    order = np.argsort(-scores, axis=0, kind='stable')[:count]
    selected = np.take_along_axis(gains, order, axis=0)
    oracle = np.sort(np.maximum(gains, 0), axis=0)[-count:]
    return selected.sum(axis=0) / len(scores), oracle.sum(axis=0) / len(scores)


def normalize_features(train):
    return train.mean(axis=0), train.std(axis=0).clip(min=1e-5)


def fold_input(layer, centers, scales):
    with torch.no_grad():
        layer.weight.div_(torch.from_numpy(scales))
        layer.bias.sub_(layer.weight @ torch.from_numpy(centers))


def fit_head(kind, train, target, validation, val_target, seed):
    if kind == 'boosted_5':
        heads = [HistGradientBoostingRegressor(max_iter=50, learning_rate=0.08, max_leaf_nodes=7,
                                               min_samples_leaf=300, l2_regularization=1.0,
                                               early_stopping=False).fit(train, column) for column in target.T]
        def predict_boosted(features):
            return np.column_stack([head.predict(features.numpy()) for head in heads])
        return predict_boosted, None
    centers, scales = normalize_features(train)
    normalized = (train - centers) / scales
    if kind.startswith('linear'):
        regression = Ridge(alpha=128).fit(normalized, target)
        head = nn.Linear(train.shape[1], len(TASKS))
        with torch.no_grad():
            head.weight.copy_(torch.from_numpy(regression.coef_))
            head.bias.copy_(torch.from_numpy(regression.intercept_))
        fold_input(head, centers, scales)
    else:
        torch.manual_seed(seed)
        head = nn.Sequential(nn.Linear(train.shape[1], 16), nn.ReLU(), nn.Linear(16, len(TASKS)))
        optimizer = torch.optim.AdamW(head.parameters(), lr=0.002, weight_decay=0.01)
        inputs = torch.from_numpy(normalized)
        scale = target.std(axis=0).clip(min=1e-6)
        mean = target.mean(axis=0)
        labels = torch.from_numpy(((target - mean) / scale).astype(np.float32))
        val_inputs = torch.from_numpy((validation - centers) / scales)
        best = -np.inf
        for epoch in range(1, 13):
            for index in torch.randperm(len(inputs)).split(2048):
                loss = nn.functional.mse_loss(head(inputs[index]), labels[index])
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
            with torch.no_grad():
                val_scores = head(val_inputs).numpy() * scale + mean
            gain, oracle = top_budget(val_scores, val_target)
            quality = float(np.mean(gain / np.maximum(oracle, 1e-9)))
            if quality > best:
                best, best_epoch, weights = quality, epoch, copy.deepcopy(head.state_dict())
            if epoch - best_epoch >= 3:
                break
        head.load_state_dict(weights)
        fold_input(head[0], centers, scales)
        with torch.no_grad():
            output_scale = torch.from_numpy(scale.astype(np.float32))
            head[-1].weight.mul_(output_scale[:, None])
            head[-1].bias.mul_(output_scale).add_(torch.from_numpy(mean.astype(np.float32)))
    head.eval()
    return lambda features: head(features).numpy(), sum(parameter.numel() for parameter in head.parameters())


def score_cohort(seed, variant, cohort, predictions, thresholds, gains):
    fixed, oracle = top_budget(predictions, gains)
    for index, task in enumerate(TASKS):
        selected = predictions[:, index] >= thresholds[index]
        ranking = spearmanr(predictions[:, index], gains[:, index]).statistic
        yield dict(seed=seed, model=variant, cohort=cohort, task=task, interactions=len(gains),
                   rank_correlation=float(ranking),
                   fixed_coverage_bce_gain=float(fixed[index]),
                   fixed_coverage_oracle_gain=float(oracle[index]),
                   fixed_coverage_oracle_fraction=float(fixed[index] / oracle[index]) if oracle[index] else None,
                   validation_threshold_coverage=float(selected.mean()),
                   validation_threshold_bce_gain=float(gains[selected, index].sum() / len(gains)))


def measure(forward, ids, batch_size):
    batch = ids[:batch_size]
    reps = 200 if batch_size == 1 else 80
    for _ in range(15):
        forward(batch)
    durations = []
    for _ in range(reps):
        start = time.perf_counter_ns()
        forward(batch)
        durations.append(time.perf_counter_ns() - start)
    return float(np.median(durations)) / 1000


def load_expert(kind, seed, checkpoints, manifest, metadata, collector):
    basic, rich, sizes, videos, signals = metadata
    model, inputs = collector.create_model(kind, basic, rich, sizes, videos, signals)
    checkpoint = checkpoints / f'seed{seed}' / f'{kind}.pt'
    expert = 'E1' if kind == EXPERTS[0] else 'E3'
    expected = manifest['seeds'][str(seed)]['experts'][expert]['sha256']
    if hashlib.sha256(checkpoint.read_bytes()).hexdigest() != expected:
        raise ValueError(f'Checkpoint differs from Experiment 002: {checkpoint.name}.')
    model.load_state_dict(torch.load(checkpoint, weights_only=True, map_location='cpu'))
    return model.eval(), inputs


def main(args):
    sys.path.insert(0, str(args.exp002.resolve()))
    import collect_predictions as collector

    config = collector.yaml.safe_load((args.exp002 / 'configs/experiment.yaml').read_text())
    manifest = json.loads((args.exp002 / 'results/prediction_manifest.json').read_text())
    early = collector.read_events(args.early, outcomes=True)
    standard = collector.read_events(args.standard)
    random = collector.read_events(args.random)
    start = manifest['roles']['final_test']['first_ms']
    random = random.loc[random.time_ms >= start]
    keys = ['user_id', 'video_id', 'time_ms']
    same = pd.MultiIndex.from_frame(random[keys]).isin(pd.MultiIndex.from_frame(standard[keys]))
    external = random.loc[~same].sample(n=args.fresh_rows, random_state=2026).sort_values('time_ms', kind='stable')
    use = ['seed', 'example_id', 'role', *keys, *TASKS, 'known_user', 'known_video']
    use += [f'{expert}_{task}_logit' for expert in ('E1', 'E3') for task in TASKS]
    aligned = pd.read_csv(args.exp002 / 'results/aligned_predictions.csv.gz', usecols=use)
    if not aligned.loc[aligned.role == 'controller_validation', 'time_ms'].max() < external.time_ms.min():
        raise ValueError('Random holdout must start after controller validation.')
    results, timings = [], []
    torch.set_num_threads(4)
    for seed in config['seeds']:
        report = json.loads((args.baseline_results / f'seed{seed}.json').read_text())
        source, user_keys, video_keys, cutoff = collector.reconstruct_source(early, seed, config, report)
        frame = aligned.loc[aligned.seed == seed]
        standard_rows = standard.loc[frame.example_id.to_numpy()]
        np.testing.assert_array_equal(frame[[*keys, *TASKS]].to_numpy(), standard_rows[[*keys, *TASKS]].to_numpy())
        ids = basic_ids(frame, user_keys, video_keys)
        basic, rich, sizes, videos, signals, _, _ = collector.prepare_later(source, user_keys, video_keys, cutoff, external)
        metadata = (basic, rich, sizes, videos, signals)
        cheap, _ = load_expert(EXPERTS[0], seed, args.checkpoints, manifest, metadata, collector)
        expensive, expensive_x = load_expert(EXPERTS[1], seed, args.checkpoints, manifest, metadata, collector)
        with torch.no_grad():
            std_context = torch.cat([e1_features(cheap, part, True) for part in ids.split(8192)]).numpy()
            fresh_context = torch.cat([e1_features(cheap, part, True) for part in basic.split(8192)]).numpy()
            fresh_attention = collector.predict(expensive, expensive_x).numpy()
            torch.testing.assert_close(e1_features(cheap, basic[:1024], None), cheap(basic[:1024]), rtol=0, atol=0)
        previous = frame[[f'E1_{task}_logit' for task in TASKS]].to_numpy()
        np.testing.assert_allclose(std_context[:, :3], previous, rtol=1e-5, atol=2e-5)
        np.testing.assert_array_equal(std_context[:, -2:], frame[['known_user', 'known_video']].to_numpy())
        std_gain = pair_gains(frame[list(TASKS)].to_numpy(), previous,
                              frame[[f'E3_{task}_logit' for task in TASKS]].to_numpy())
        external_gain = pair_gains(external[list(TASKS)].to_numpy(), fresh_context[:, :3], fresh_attention)
        train, val, old = [frame.role.to_numpy() == name for name in ('controller_train','controller_validation','final_test')]
        with threadpool_limits(limits=4):
            with torch.no_grad():
                for batch in (1, 1024):
                    timings.append(dict(seed=seed, model='E1_only', batch_size=batch,
                                        cpu_us_per_batch=measure(cheap, basic, batch), parameters=0))
            for kind in VARIANTS:
                context = matrix_features(std_context, kind)
                fresh = matrix_features(fresh_context, kind)
                predict, parameters = fit_head(kind, context[train], std_gain[train], context[val], std_gain[val], seed)
                with torch.no_grad():
                    thresholds = np.quantile(predict(torch.from_numpy(context[val])), 1.0 - FRACTION, axis=0)
                    for cohort, features, gains in (('standard_reused', context[old], std_gain[old]),
                                                    ('random_fresh', fresh, external_gain)):
                        scores = predict(torch.from_numpy(features))
                        results.extend(score_cohort(seed, kind, cohort, scores, thresholds, gains))
                    def pipeline(batch_ids):
                        return predict(e1_features(cheap, batch_ids, kind.endswith('_53')))
                    for batch in (1, 1024):
                        timings.append(dict(seed=seed, model=kind, batch_size=batch,
                                            cpu_us_per_batch=measure(pipeline, basic, batch), parameters=parameters))
                print(f'Seed {seed}: {kind} trained and evaluated.', flush=True)
    args.output.mkdir(parents=True, exist_ok=True)
    scores, time_rows = pd.DataFrame(results), pd.DataFrame(timings)
    scores.to_csv(args.output / 'quality.csv', index=False)
    time_rows.to_csv(args.output / 'cpu.csv', index=False)
    by = ['cohort', 'model', 'task']
    quality = scores.groupby(by, as_index=False).mean(numeric_only=True).drop(columns='seed')
    runtime = time_rows.groupby(['model', 'batch_size'], as_index=False).median(numeric_only=True).drop(columns='seed')
    summary = dict(
        fresh_rows=len(external), fresh_first_ms=int(external.time_ms.min()), fresh_last_ms=int(external.time_ms.max()),
        fresh_fingerprint=collector.fingerprint(external), fresh_positive_counts=external[list(TASKS)].sum().to_dict(),
        fresh_overlap_removed_from_eligible_pool=int(same.sum()), development_roles=manifest['roles'],
        quality=json.loads(quality.to_json(orient='records', double_precision=12)),
        cpu=json.loads(runtime.to_json(orient='records', double_precision=12)),
    )
    (args.output / 'summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Compare cheap context-aware gain predictors on matched KuaiRand data.')
    for flag in ('early', 'standard', 'random', 'exp002', 'checkpoints', 'baseline-results', 'output'):
        parser.add_argument(f'--{flag}', type=Path, required=True)
    parser.add_argument('--fresh-rows', type=int, default=60000)
    main(parser.parse_args())
