"""Train a compact summary expert and a matched like-specialized control."""

import argparse
import copy
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score
from threadpoolctl import threadpool_limits
from torch import nn

from like_only_fallback import LIKE, quality
from oracle_diagnostic import load_cohorts, load_script, losses


class SummaryExpert(nn.Module):
    def __init__(self, sizes):
        super().__init__()
        users, known_videos = sizes
        self.user = nn.Embedding(users, 16, padding_idx=users - 1)
        self.video = nn.Embedding(known_videos + 1, 16, padding_idx=known_videos)
        for embedding in (self.user, self.video):
            nn.init.normal_(embedding.weight, std=.15)
            with torch.no_grad():
                embedding.weight[-1].zero_()
        self.trunk = nn.Sequential(nn.Linear(56, 64), nn.ReLU(), nn.Linear(64, 32), nn.ReLU())
        self.head = nn.Linear(32, 3)

    def forward(self, ids, stats, like_only=False):
        u, v = self.user(ids[:, 0]), self.video(ids[:, 1])
        hidden = self.trunk(torch.cat((u, v, u * v, stats), dim=1))
        if like_only:
            return nn.functional.linear(hidden, self.head.weight[LIKE:LIKE+1], self.head.bias[LIKE:LIKE+1])
        return self.head(hidden)


def prepare_training(early, registry, seed, collector, manifest):
    config = manifest['source_config']
    audit = manifest['history_audits'][str(seed)]
    history, users, videos, cutoff = collector.reconstruct_source(
        early, seed, config, {'history_audit': audit})
    sample = early.sample(n=config['early_sample_rows'], random_state=seed).sort_values('time_ms', kind='stable')
    train_end, val_end = int(len(sample) * .70), int(len(sample) * .85)
    eligible = early.loc[(early.time_ms < cutoff) & ~early.index.isin(sample.index)]
    extra = eligible.sample(n=config['extra_training_rows'], random_state=seed)
    training = pd.concat([sample.iloc[:train_end], extra]).sort_values('time_ms', kind='stable')
    validation = sample.iloc[train_end:val_end]
    assert collector.fingerprint(training) == audit['training_fingerprint']
    assert training.time_ms.max() < cutoff <= validation.time_ms.min()
    targets = pd.concat([training, validation])
    raw = targets[['user_id', 'video_id', 'time_ms']].to_numpy(dtype=np.int64)
    stats = [collector.past_statistics(history, targets, entity, cutoff - collector.EMBARGO_MS)
             for entity in ('user_id', 'video_id')]
    ids = registry.store.ids(raw)
    np.testing.assert_array_equal(users, registry.store.train_users)
    np.testing.assert_array_equal(videos, registry.store.train_videos)
    return (torch.from_numpy(ids), torch.from_numpy(np.column_stack(stats)),
            torch.from_numpy(targets[list(collector.TASKS)].to_numpy(dtype=np.float32)), len(training))


def fit(model, data, like_only, seed, epochs):
    ids, stats, labels, split = data
    target = labels[:, LIKE:LIKE+1] if like_only else labels
    optimizer = torch.optim.AdamW(model.parameters(), lr=.003, weight_decay=.01)
    generator = torch.Generator().manual_seed(seed)
    best, chosen, state = float('inf'), 0, None
    history = []
    for epoch in range(1, epochs + 1):
        for batch in torch.randperm(split, generator=generator).split(2048):
            logits = model(ids[batch], stats[batch], like_only)
            value = nn.functional.binary_cross_entropy_with_logits(logits, target[batch]) * logits.shape[1]
            optimizer.zero_grad(set_to_none=True)
            value.backward()
            optimizer.step()
        with torch.no_grad():
            predicted = model(ids[split:], stats[split:], like_only)
            metric = nn.functional.binary_cross_entropy_with_logits(predicted, target[split:]).item()
        history.append(metric)
        if metric < best:
            best, chosen, state = metric, epoch, copy.deepcopy(model.state_dict())
        if epoch - chosen >= 3:
            break
    model.load_state_dict(state)
    return dict(best_epoch=chosen, epochs_run=epoch, validation_bce=best, validation_history=history)


def summary_inputs(registry, raw, ids=None):
    from runtime.feature_store import lookup

    store = registry.store
    if ids is None:
        ids = store.ids(raw)
    users = lookup(store.history_users, raw[:, 0])
    videos = lookup(store.history_videos, raw[:, 1])
    stats = np.column_stack((store.user_stats[users], store.video_stats[videos]))
    return ids, stats


def summary_forward(registry, model, raw, like_only=False, ids=None):
    ids, stats = summary_inputs(registry, raw, ids)
    return model(torch.from_numpy(ids), torch.from_numpy(stats), like_only)


def evaluate(registry, generalist, specialist, frame, keys, tasks, seed, profile):
    raw = frame[list(keys)].to_numpy(dtype=np.int64)
    labels = frame[list(tasks)].to_numpy()

    def hybrid(batch):
        ids = registry.store.ids(batch)
        logits = registry.load('e1_product')(torch.from_numpy(ids))
        logits[:, LIKE] = summary_forward(registry, specialist, batch, True, ids).squeeze(1)
        return logits

    forwards = {name: (lambda part, name=name: registry.predict(name, part)) for name in ('e1_product', 'e2', 'e3')}
    forwards['summary_multitask'] = lambda part: summary_forward(registry, generalist, part)
    forwards['summary_like_only'] = lambda part: summary_forward(registry, specialist, part, True)
    forwards['e1_plus_summary_like'] = hybrid
    parts = np.array_split(raw, (len(raw) + 4095) // 4096)
    predictions = {name: torch.cat([call(part) for part in parts]).numpy() for name, call in forwards.items()}
    specialist_logits = predictions.pop('summary_like_only')
    only_loss = losses(labels[:, LIKE:LIKE+1], specialist_logits).ravel()
    metrics = {name: quality(labels, value, tasks) for name, value in predictions.items()}
    metrics['summary_like_only'] = {'like_bce': float(only_loss.mean()),
                                    'like_ap': float(average_precision_score(labels[:, LIKE], specialist_logits.ravel()))}
    loss_e3 = losses(labels, predictions['e3'])[:, LIKE]
    previous_best = np.minimum.reduce([losses(labels, predictions[name])[:, LIKE] for name in ('e1_product', 'e2', 'e3')])
    with_generalist = np.minimum(previous_best, losses(labels, predictions['summary_multitask'])[:, LIKE])
    with_specialist = np.minimum(previous_best, only_loss)
    oracle = dict(existing_pool_like_bce=float(previous_best.mean()),
                  add_multitask_like_bce=float(with_generalist.mean()), add_specialist_like_bce=float(with_specialist.mean()),
                  specialist_better_than_existing_pool=float((only_loss < previous_best).mean()),
                  specialist_better_than_e3=float((only_loss < loss_e3).mean()))
    timing = {}
    for size, trials in ((1, 400), (1024, 84)):
        rng = np.random.default_rng(seed + size)
        batches = [(raw[rng.choice(len(raw), size=size, replace=False)], None) for _ in range(trials)]
        samples = {name: (lambda part, _, call=call: call(part)) for name, call in forwards.items()}
        timing[str(size)] = profile(samples, batches, seed)
    return dict(rows=len(raw), metrics=metrics, oracle=oracle, timing_us=timing)


def main(args):
    Registry, keys, tasks, aligned, randomized, reference = load_cohorts(args)
    from runtime import collect_predictions as collector

    out = args.outputs.resolve()
    folder = args.output.parent
    folder.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((out / 'models/manifest.json').read_text())
    profile = load_script('routing', out / 'exp004_router_efficiency/run_experiment.py').profile
    early = collector.read_events(args.early, outcomes=True)
    results = []
    torch.set_num_threads(2)
    with threadpool_limits(limits=2):
        for seed in args.seeds:
            registry = Registry(args.early, seed, out / 'models')
            data = prepare_training(early, registry, seed, collector, manifest)
            torch.manual_seed(seed)
            generalist = SummaryExpert(registry.store.sizes)
            specialist = copy.deepcopy(generalist)
            train = {}
            checkpoints = folder / 'summary_checkpoints' / f'seed{seed}'
            checkpoints.mkdir(parents=True, exist_ok=True)
            for name, model, mode in [('multitask', generalist, False), ('like_only', specialist, True)]:
                train[name] = fit(model, data, mode, seed, args.epochs)
                checkpoint = checkpoints / f'{name}.pt'
                torch.save(model.state_dict(), checkpoint)
                train[name]['checkpoint'] = checkpoint.relative_to(folder).as_posix()
                train[name]['sha256'] = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
                print(f'Seed {seed} {name}: selected epoch {train[name]["best_epoch"]}.', flush=True)
            with torch.inference_mode():
                torch.set_num_threads(4)
                with threadpool_limits(limits=4):
                    generalist.eval()
                    specialist.eval()
                    for cohort, frame in [('standard_reused', aligned[aligned.seed == seed]), ('random_new', randomized)]:
                        entry = evaluate(registry, generalist, specialist, frame, keys, tasks, seed, profile)
                        results.append(dict(seed=seed, cohort=cohort, training=train, **entry))
                torch.set_num_threads(2)
    args.output.write_text(json.dumps(dict(training_rows=420000, validation_rows=30000, max_epochs=args.epochs,
                                          randomized_fingerprint=reference['fresh_fingerprint'], rows=results),
                                      indent=2, allow_nan=False) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ('outputs', 'early', 'standard', 'random', 'output'):
        parser.add_argument('--' + flag, required=True, type=Path)
    parser.add_argument('--seeds', type=int, nargs='+', choices=(42, 43, 44), default=[42, 43, 44])
    parser.add_argument('--epochs', type=int, default=12)
    args = parser.parse_args()
    if args.epochs < 1 or len(set(args.seeds)) != len(args.seeds):
        parser.error('Use a positive epoch count and distinct seeds.')
    main(args)
