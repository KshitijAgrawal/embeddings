import argparse
import copy
import importlib.util
import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn


def load_baseline(project):
    source = project / 'src/training/benchmark_expert_complexity.py'
    spec = importlib.util.spec_from_file_location('expert_baseline', source)
    baseline = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(baseline)
    return baseline


def load_data(path, tasks, rows, seed, history_size):
    columns = ['user_id', 'video_id', 'time_ms', *tasks]
    events = pd.read_csv(path, usecols=columns).dropna(subset=columns)
    for task in tasks:
        events = events[events[task].isin((0, 1))]
    targets = events.sample(n=rows, random_state=seed).sort_values('time_ms', kind='stable')
    users, user_keys = pd.factorize(targets.user_id, sort=True)
    videos, video_keys = pd.factorize(targets.video_id, sort=True)
    events = events[events.user_id.isin(user_keys)].sort_values('time_ms', kind='stable')
    events = events.assign(history_id=video_keys.get_indexer(events.video_id) + 2)
    histories = np.zeros((rows, history_size), dtype=np.int64)
    source_groups = events.groupby('user_id').indices
    source_times = events.time_ms.to_numpy()
    source_videos = events.history_id.to_numpy()
    target_times = targets.time_ms.to_numpy()
    offsets = np.arange(history_size, 0, -1)
    for user_id, target_positions in targets.groupby('user_id').indices.items():
        source_positions = source_groups[user_id]
        earlier_counts = np.searchsorted(
            source_times[source_positions], target_times[target_positions], side='left'
        )
        indices = earlier_counts[:, None] - offsets
        histories[target_positions] = np.where(
            indices >= 0, source_videos[source_positions[indices.clip(min=0)]], 0
        )
    features = np.column_stack((users, videos, histories))
    labels = targets[list(tasks)].to_numpy('float32')
    return torch.from_numpy(features), torch.from_numpy(labels), len(user_keys), len(video_keys)


class HistoryExpert(nn.Module):
    def __init__(self, baseline, users, videos, dim, kind):
        super().__init__()
        self.expert = baseline.Expert(users, videos, dim, 'high')
        self.expert.net[0] = nn.Linear(5 * dim, 128)
        self.unknown = nn.Parameter(torch.zeros(dim))
        self.kind = kind
        self.scale = math.sqrt(dim)

    def forward(self, features):
        user_ids, video_ids = features[:, 0], features[:, 1]
        history_ids = features[:, 2:]
        user = self.expert.u(user_ids)
        video = self.expert.v(video_ids)
        valid = history_ids.ne(0)
        known = history_ids.ge(2)
        history = self.expert.v((history_ids - 2).clamp_min(0))
        history = torch.where(known.unsqueeze(-1), history, self.unknown)
        history = history * valid.unsqueeze(-1)
        if self.kind == 'attention':
            scores = torch.bmm(history, video.unsqueeze(-1)).squeeze(-1) / self.scale
            scores = scores.masked_fill(~valid, torch.finfo(scores.dtype).min)
            summary = torch.bmm(scores.softmax(dim=1).unsqueeze(1), history).squeeze(1)
        else:
            summary = history.sum(dim=1) / valid.sum(dim=1, keepdim=True).clamp_min(1)
        inputs = torch.cat((user, video, user * video, (user - video).abs(), summary), dim=1)
        return self.expert.net(inputs) + self.expert.ub(user_ids) + self.expert.vb(video_ids) + self.expert.bias


def run(args):
    baseline = load_baseline(args.project)
    torch.set_num_threads(args.threads)
    features, labels, users, videos = load_data(
        args.data, baseline.TASKS, args.rows, args.seed, args.history_size
    )
    train_end, val_end = int(len(features) * 0.7), int(len(features) * 0.85)
    history_coverage = float(features[val_end:, 2:].ne(0).any(dim=1).float().mean())
    print(f'Test rows with prior history: {history_coverage:.2%}', flush=True)
    results = []
    for kind in ('pooled', 'attention'):
        torch.manual_seed(args.seed)
        model = HistoryExpert(baseline, users, videos, args.dim, kind)
        optimizer = torch.optim.Adam(model.parameters(), lr=0.003, weight_decay=1e-5)
        best_score = float('inf')
        started = time.perf_counter()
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
            print(f'{kind} epoch {epoch} validation BCE {score:.6f}', flush=True)
        seconds = time.perf_counter() - started
        model.load_state_dict(best_state)
        test = baseline.evaluate(model, features[val_end:], labels[val_end:])
        latency, latency_batch = baseline.latency(model, features[val_end:])
        macs = baseline.dense_macs(args.dim, 'high') + 128 * args.dim
        if kind == 'attention':
            macs += 2 * args.history_size * args.dim
        results.append(dict(kind=kind, best_epoch=best_epoch, test=test, train_seconds=seconds,
                            latency_ms_per_batch=latency, latency_batch_size=latency_batch,
                            parameters=sum(parameter.numel() for parameter in model.parameters()),
                            macs_per_example=macs))
        args.output.write_text(json.dumps(dict(config=vars(args), history_coverage=history_coverage,
                                               train_rows=train_end, val_rows=val_end - train_end,
                                               test_rows=len(features) - val_end, results=results),
                                          default=str, indent=2))
        print(results[-1], flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Compare pooled and candidate-aware KuaiRand histories.')
    parser.add_argument('--project', type=Path, required=True)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--rows', type=int, default=200000)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--epochs', type=int, default=20)
    parser.add_argument('--dim', type=int, default=16)
    parser.add_argument('--history-size', type=int, default=20)
    parser.add_argument('--batch', type=int, default=2048)
    parser.add_argument('--threads', type=int, default=4)
    run(parser.parse_args())
