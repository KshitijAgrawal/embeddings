import argparse
import copy
import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

from kuairand_history_experiment import history_source, load_baseline, target_ids


EMBARGO_MS = 30 * 60 * 1000


def past_statistics(events, targets, entity, tasks, history_outcome_cutoff=None):
    statistics = np.zeros((len(targets), 4), dtype=np.float32)
    statistics[:, 1:] = [0.4, 0.02, 0.3]
    times = events.time_ms.to_numpy()
    target_times = targets.time_ms.to_numpy()
    outcome_limits = target_times - EMBARGO_MS
    if history_outcome_cutoff is not None:
        outcome_limits = np.minimum(outcome_limits, history_outcome_cutoff)
    outcomes = events[list(tasks)].to_numpy(dtype=np.int32)
    groups = events.groupby(entity, sort=False).indices
    for entity_id, positions in targets.groupby(entity, sort=False).indices.items():
        source = groups.get(entity_id)
        if source is None:
            continue
        eligible = np.searchsorted(times[source], outcome_limits[positions], side='left')
        cumulative = np.vstack((np.zeros(3), outcomes[source].cumsum(axis=0)))
        statistics[positions, 0] = np.log1p(eligible) / 8
        statistics[positions, 1:] = (cumulative[eligible] + [4, 0.2, 3]) / (eligible[:, None] + 10)
    return statistics


def load_data(args, tasks):
    columns = ['user_id', 'video_id', 'time_ms', 'play_time_ms', 'duration_ms', *tasks]
    events = pd.read_csv(args.data, usecols=columns).dropna(subset=['user_id', 'video_id', 'time_ms', *tasks])
    for task in tasks:
        events = events[events[task].isin((0, 1))]
    sample = events.sample(n=args.rows, random_state=args.seed).sort_values('time_ms', kind='stable')
    train_end, val_end = int(len(sample) * 0.7), int(len(sample) * 0.85)
    targets = sample
    if args.extra_train:
        earlier = events[(events.time_ms < sample.iloc[train_end].time_ms) & ~events.index.isin(sample.index)]
        extra = earlier.sample(n=min(len(earlier), args.extra_train), random_state=args.seed)
        targets = pd.concat([pd.concat([sample.iloc[:train_end], extra]).sort_values('time_ms', kind='stable'),
                             sample.iloc[train_end:]])
        train_end += len(extra)
        val_end += len(extra)
    users, videos, user_keys, video_keys = target_ids(targets, train_end, args.history_protocol)
    events, audit = history_source(events, targets, train_end, val_end, tasks, args.history_protocol)
    outcome_cutoff = audit['validation_start_ms'] - EMBARGO_MS if args.history_protocol == 'frozen' else None
    audit['history_outcome_cutoff_ms'] = outcome_cutoff
    stats = [past_statistics(events, targets, entity, tasks, outcome_cutoff) for entity in ('user_id', 'video_id')]
    source_times = events.time_ms.to_numpy()
    target_times = targets.time_ms.to_numpy()
    history_rows = np.zeros((len(targets), args.history_size), dtype=np.int32)
    ages = np.zeros_like(history_rows, dtype=np.float32)
    source_groups = events.groupby('user_id', sort=False).indices
    offsets = np.arange(args.history_size, 0, -1)
    for user_id, positions in targets.groupby('user_id', sort=False).indices.items():
        source = source_groups.get(user_id)
        if source is None:
            continue
        indices = np.searchsorted(source_times[source], target_times[positions], side='left')[:, None] - offsets
        history = source[indices.clip(min=0)]
        history_rows[positions] = np.where(indices >= 0, history + 1, 0)
        ages[positions] = np.where(indices >= 0, (target_times[positions, None] - source_times[history]) / 60000, 0)
    watch = events.play_time_ms.fillna(0).clip(lower=0) / events.duration_ms.fillna(0).clip(lower=1)
    event_signals = np.column_stack([events[list(tasks)].to_numpy(), watch.clip(upper=2) / 2])
    eligible_outcomes = np.ones(len(events), dtype=bool) if outcome_cutoff is None else source_times < outcome_cutoff
    event_signals = np.column_stack((event_signals * eligible_outcomes[:, None], eligible_outcomes))
    signals = torch.from_numpy(np.vstack([np.zeros(5), event_signals]).astype(np.float32))
    event_videos = torch.from_numpy(np.r_[0, video_keys.get_indexer(events.video_id) + 2])
    users = np.where(users < 0, len(user_keys), users)
    features = torch.from_numpy(np.column_stack([users, videos, *stats, history_rows, ages]).astype(np.float32))
    labels = torch.from_numpy(targets[list(tasks)].to_numpy(dtype=np.float32))
    user_size = len(user_keys) + int(args.history_protocol == 'frozen')
    return features, labels, (train_end, val_end), (user_size, len(video_keys)), event_videos, signals, audit


class BehavioralExpert(nn.Module):
    def __init__(self, users, videos, event_videos, signals, dim, history_size, pooling, frozen=False):
        super().__init__()
        self.user = nn.Embedding(users, dim)
        self.video = nn.Embedding(videos + 1, dim)
        nn.init.normal_(self.user.weight, std=0.15)
        nn.init.normal_(self.video.weight, std=0.15)
        if frozen:
            self.user.padding_idx = users - 1
            with torch.no_grad():
                self.user.weight[-1].zero_()
        self.register_buffer('event_videos', event_videos, persistent=False)
        self.register_buffer('signals', signals, persistent=False)
        self.history_size = history_size
        self.pooling = pooling
        self.dim = dim
        self.event_projection = nn.Linear(6, dim)
        self.query = nn.Linear(2 * dim, 3 * dim)
        self.key = nn.Linear(dim, dim)
        self.shared = nn.Sequential(nn.Linear(4 * dim + 8, 64), nn.SiLU(), nn.Dropout(0.15),
                                    nn.Linear(64, 32), nn.SiLU())
        self.head_weight = nn.Parameter(torch.empty(3, 32 + dim))
        self.head_bias = nn.Parameter(torch.tensor([0.0, -4.0, -0.7]))
        nn.init.uniform_(self.head_weight, -0.05, 0.05)
        self.embedding_dropout = nn.Dropout(0.2)

    def encode_history(self, row_ids, ages, user, video):
        valid = row_ids.ne(0)
        signals = self.signals[row_ids]
        observed = (ages > EMBARGO_MS / 60000).unsqueeze(-1) & signals[..., 4:].bool()
        outcomes = signals[..., :4] * observed
        age_signal = ages.log1p().unsqueeze(-1) / 10
        history = self.video((self.event_videos[row_ids] - 1).clamp_min(0))
        history = history + self.event_projection(torch.cat((outcomes, age_signal, observed), dim=-1))
        history = history * valid.unsqueeze(-1)
        if self.pooling == 'mean':
            average = history.sum(dim=1) / valid.sum(dim=1, keepdim=True).clamp_min(1)
            return average.unsqueeze(1).expand(-1, 3, -1)
        queries = self.query(torch.cat((user, video), dim=1)).reshape(-1, 3, self.dim)
        keys = self.key(history)
        scores = queries.bmm(keys.transpose(1, 2)) / math.sqrt(self.dim)
        scores = scores.masked_fill(~valid.unsqueeze(1), torch.finfo(scores.dtype).min)
        return scores.softmax(dim=-1).bmm(history)

    def forward(self, features):
        ids = features[:, :2].long()
        user = self.embedding_dropout(self.user(ids[:, 0]))
        video = self.embedding_dropout(self.video(ids[:, 1] + 1))
        history_end = 10 + self.history_size
        history = self.encode_history(features[:, 10:history_end].long(), features[:, history_end:], user, video)
        interaction = torch.cat((user, video, user * video, (user - video).abs(), features[:, 2:10]), dim=1)
        shared = self.shared(interaction).unsqueeze(1).expand(-1, 3, -1)
        return (torch.cat((shared, history), dim=-1) * self.head_weight).sum(-1) + self.head_bias


def run(args):
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    baseline = load_baseline(args.project)
    features, labels, splits, sizes, event_videos, signals, audit = load_data(args, baseline.TASKS)
    train_end, val_end = splits
    if not args.extra_train:
        baseline_x, baseline_y, _, _, _ = baseline.make_real(args.data, args.rows, args.seed)
        if args.history_protocol == 'rolling':
            np.testing.assert_array_equal(features[:, :2].numpy(), baseline_x)
        np.testing.assert_array_equal(labels.numpy(), baseline_y)
    print(f'{args.pooling} seed {args.seed}: {train_end}/{val_end - train_end}/{len(labels) - val_end} rows', flush=True)
    model = BehavioralExpert(*sizes, event_videos, signals, args.dim, args.history_size, args.pooling,
                             args.history_protocol == 'frozen')
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.01)
    started = time.perf_counter()
    best_score = float('inf')
    for epoch in range(1, args.epochs + 1):
        model.train()
        for indices in torch.randperm(train_end).split(args.batch):
            logits = model(features[indices])
            loss = nn.functional.binary_cross_entropy_with_logits(logits, labels[indices]) * logits.shape[1]
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        validation = baseline.evaluate(model, features[train_end:val_end], labels[train_end:val_end])
        score = sum(metrics['bce'] for metrics in validation.values())
        if score < best_score:
            best_score, best_epoch = score, epoch
            best_state = copy.deepcopy(model.state_dict())
        print(f'epoch {epoch}: validation BCE {score:.6f}', flush=True)
        if epoch - best_epoch >= 3:
            break
    seconds = time.perf_counter() - started
    model.load_state_dict(best_state)
    test = baseline.evaluate(model, features[val_end:], labels[val_end:])
    latency, latency_batch = baseline.latency(model, features[val_end:])
    result = dict(kind=args.pooling, train_rows=train_end, val_rows=val_end - train_end,
                  test_rows=len(features) - val_end, heldout_fingerprint=audit['heldout_fingerprint'],
                  best_epoch=best_epoch, epochs_run=epoch, test=test, train_seconds=seconds,
                  latency_ms_per_batch=latency, latency_batch_size=latency_batch,
                  parameters=sum(parameter.numel() for parameter in model.parameters()))
    args.output.write_text(json.dumps(dict(config=vars(args), outcome_embargo_ms=EMBARGO_MS,
                                           history_audit=audit,
                                           results=[result]), default=str, indent=2))
    print(result, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Benchmark candidate attention with behavioral histories.')
    parser.add_argument('--project', type=Path, required=True)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--rows', type=int, default=200000)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--epochs', type=int, default=20)
    parser.add_argument('--dim', type=int, default=16)
    parser.add_argument('--history-size', type=int, default=40)
    parser.add_argument('--history-protocol', choices=['frozen', 'rolling'], default='frozen')
    parser.add_argument('--batch', type=int, default=2048)
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--extra-train', type=int, default=0)
    parser.add_argument('--pooling', choices=['attention', 'mean'], default='attention')
    run(parser.parse_args())
