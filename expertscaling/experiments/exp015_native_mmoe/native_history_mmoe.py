"""Train native MMoEs with the same input data available to E3."""

import argparse
import copy
import json
import sys
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits
from torch import nn
from torch.nn import functional as F

from expert_bank import TASKS, ExpertBank
from frozen_references import build_references
from confidence import write_confidence


TARGET = .40
ARMS = {
    'native_dense_history_always': (True, False),
    'native_sparse_history_always': (False, False),
    'native_sparse_history_on_demand': (False, True),
}


def request_order(raw):
    """Stable unsigned tie key for a request, without outcome information."""
    keys = raw.astype(np.uint64, copy=False)
    value = (keys[:, 0] * np.uint64(0x9e3779b97f4a7c15)
             ^ keys[:, 1] * np.uint64(0xbf58476d1ce4e5b9) ^ keys[:, 2])
    value = (value ^ (value >> 30)) * np.uint64(0xbf58476d1ce4e5b9)
    value = (value ^ (value >> 27)) * np.uint64(0x94d049bb133111eb)
    return value ^ (value >> 31)


def cutoff_for(raw, scores):
    keys = request_order(raw)
    scores = scores.numpy()
    index = np.lexsort((keys, scores))[len(raw) - int(len(raw) * TARGET) - 1]
    return float(scores[index]), int(keys[index])


def choose_history(raw, scores, cutoff):
    score, key = cutoff
    scores = scores.numpy()
    selected = scores > score
    tied = scores == score
    if tied.any():
        selected[tied] = request_order(raw[tied]) > np.uint64(key)
    return selected


class NativeMMoE(nn.Module):
    """Encode the request once and let each task gate mix homogeneous experts.

    The early arm has a separate fetch gate that sees only the cheap encoding.
    Expert gates receive the final encoding, including history when fetched.
    """
    def __init__(self, store, dense, early, prevalence):
        super().__init__()
        users, videos = store.sizes
        self.user = nn.Embedding(users, 16, padding_idx=users - 1)
        self.video = nn.Embedding(videos + 1, 16)
        with torch.no_grad():
            nn.init.normal_(self.user.weight, std=.15)
            nn.init.normal_(self.video.weight, std=.15)
            self.user.weight[-1].zero_()
        self.register_buffer('event_videos', store.event_videos, persistent=False)
        self.register_buffer('signals', store.signals, persistent=False)
        self.cheap_encoder = nn.Sequential(nn.Linear(72, 64), nn.SiLU(), nn.Linear(64, 64), nn.SiLU())
        self.events = nn.Linear(22, 32)
        self.query = nn.Linear(64, 32)
        self.key = nn.Linear(32, 32)
        self.value = nn.Linear(32, 32)
        self.history_output = nn.Linear(32, 64, bias=False)
        self.fuse = nn.LayerNorm(64)
        self.fetch_gate = nn.Sequential(nn.Linear(64, 32), nn.SiLU(), nn.Linear(32, 1)) if early else None
        self.mmoe = ExpertBank(gate_width=64, representation_width=64, dense=dense)
        with torch.no_grad():
            for head, bias in zip(self.mmoe.heads, torch.logit(prevalence.clamp(.001, .999)), strict=True):
                head.bias.fill_(bias)

    def cheap(self, ids, stats):
        user = self.user(ids[:, 0])
        video = self.video(ids[:, 1] + 1)
        return self.cheap_encoder(torch.cat((user, video, user * video, (user - video).abs(), stats), dim=1))

    def history(self, base, rows, ages):
        """Read the same frozen event rows and availability signals as E3."""
        valid = rows.ne(0)
        signals = self.signals[rows]
        observed = (ages > 30).unsqueeze(-1) & signals[..., 4:].bool()
        event = self.video((self.event_videos[rows] - 1).clamp_min(0))
        events = self.events(torch.cat((event, signals[..., :4] * observed,
                                       ages.log1p().unsqueeze(-1) / 10, observed), dim=-1))
        query = self.query(base).reshape(-1, 4, 1, 8)
        key = self.key(events).reshape(len(base), -1, 4, 8).transpose(1, 2)
        value = self.value(events).reshape(len(base), -1, 4, 8).transpose(1, 2)
        weights = (query @ key.transpose(-1, -2)) / (8 ** .5)
        weights = weights.masked_fill(~valid[:, None, None, :], torch.finfo(weights.dtype).min).softmax(-1)
        summary = (weights @ value).reshape(-1, 32)
        return self.history_output(summary * valid.any(-1)[:, None])

    def output(self, base, history):
        representation = self.fuse(base + history)
        return self.mmoe.predict(representation, self.mmoe.decision(representation))

    def training_step(self, rich):
        base = self.cheap(rich[:, :2].long(), rich[:, 2:10])
        history = self.history(base, rich[:, 10:50].long(), rich[:, 50:])
        if self.fetch_gate is None:
            return self.output(base, history), base.new_zeros(())
        probability = self.fetch_gate(base).sigmoid()
        hard = (probability > .5).to(probability.dtype)
        # A binary forward decision with a sigmoid gradient. Training reads both inputs.
        mask = hard + (probability - probability.detach())
        return self.output(base, mask * history), (mask.mean() - TARGET).square()


def fit(model, train, labels, valid_logits, seed, epochs):
    optimizer = torch.optim.AdamW(model.parameters(), lr=.002, weight_decay=.01)
    order = torch.Generator().manual_seed(seed)
    best = float('inf')
    for epoch in range(1, epochs + 1):
        model.train()
        for batch in torch.randperm(len(labels), generator=order).split(2048):
            logits, penalty = model.training_step(train[batch])
            loss = F.binary_cross_entropy_with_logits(logits, labels[batch]) + penalty
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.inference_mode():
            value = valid_logits()
        if not np.isfinite(value):
            raise ValueError('Nonfinite validation BCE.')
        if value < best:
            best, chosen, state = value, epoch, copy.deepcopy(model.state_dict())
    model.load_state_dict(state)
    return chosen


def run(args):
    sys.path[:0] = [str(args.repo / name) for name in ('models', 'experiments/exp010_expert_heterogeneity',
          'experiments/exp011_smes_fidelity', 'experiments/exp013_kuaisar_transfer')]
    from reporting import TIMING, aggregate_measures, evaluate, flatten, pieces, write_csv
    from run_transfer import load_cohorts, make_store
    from summary_expert import summary_inputs

    manifest = json.loads((args.cohorts / 'manifest.json').read_text(encoding='utf-8'))
    archive = json.loads((args.source / 'report.json').read_text(encoding='utf-8'))
    if archive['cohort_manifest'] != manifest:
        raise ValueError('Archived and prepared cohorts differ.')
    replay_runs = {}
    if args.replay:
        previous = json.loads((args.replay / 'report.json').read_text(encoding='utf-8'))
        if previous['test_sha256'] != manifest['splits']['test']['sha256'] or previous['epochs'] != args.epochs:
            raise ValueError('Replay must use the original test cohort and training budget.')
        replay_runs = {row['seed']: row for row in previous['runs']}
        if not set(args.seeds) <= replay_runs.keys():
            raise ValueError('The replay report lacks a requested seed.')
    args.output.mkdir(parents=True, exist_ok=True)
    if any(args.output.iterdir()):
        raise ValueError('Choose a new or empty output directory.')
    cohorts = load_cohorts(args.cohorts, manifest)
    store = make_store(cohorts, manifest)
    registry = SimpleNamespace(store=store)

    def cheap_inputs(raw):
        ids, stats = summary_inputs(registry, raw)
        mapped = torch.from_numpy(ids.copy())
        mapped[:, 1].masked_fill_(mapped[:, 1] == store.sizes[1], -1)
        return ids, mapped, torch.from_numpy(stats)

    train_raw, train_y, _ = cohorts['model_train']
    val_raw, val_y, _ = cohorts['model_validation']
    cal_raw, cal_y, _ = cohorts['calibration']
    router_raw = cohorts['router_validation'][0]
    test_raw, test_y, _ = cohorts['test']
    train = store.rich(train_raw)
    labels = torch.from_numpy(train_y)
    # Verify inference reconstructs exactly the non-history columns used for training.
    for raw in (val_raw[:1024], test_raw[:1024]):
        _, ids, stats = cheap_inputs(raw)
        torch.testing.assert_close(torch.cat((ids, stats), 1), store.rich(raw)[:, :10], rtol=0, atol=0)

    rows, metadata, hashes, confidence_logits = [], [], {}, {}
    for seed in args.seeds:
        record = next(row for row in archive['runs'] if row['seed'] == seed)
        references = build_references(args, store, record, hashes)
        policies = {name: dict(forward=forward, family=name, workload='archived_ref')
                    for name, forward in references.items()}
        fit_details = {}
        for name, (dense, early) in ARMS.items():
            torch.manual_seed(seed)
            model = NativeMMoE(store, dense, early, labels.mean(0))

            def rank(raw, model=model):
                return torch.cat([model.fetch_gate(model.cheap(*cheap_inputs(batch)[1:])).reshape(-1)
                                  for batch in pieces(raw)])

            def serve(raw, threshold, model=model, early=early):
                ids, mapped, stats = cheap_inputs(raw)
                base = model.cheap(mapped, stats)
                if not early:
                    rich = store.rich(raw, ids)
                    return model.output(base, model.history(base, rich[:, 10:50].long(), rich[:, 50:])), len(raw)
                selected = np.flatnonzero(choose_history(raw, model.fetch_gate(base).reshape(-1), threshold))
                history = torch.zeros_like(base)
                if len(selected):
                    rich = store.rich(raw[selected], ids[selected])
                    history[selected] = model.history(base[selected], rich[:, 10:50].long(), rich[:, 50:])
                return model.output(base, history), len(selected)

            def validation():
                # Preserve the original checkpoint-selection rule. The separate
                # controller validation cutoff below uses deterministic tie-breaking.
                threshold = ((torch.quantile(rank(val_raw), 1 - TARGET).item(), np.iinfo(np.uint64).max)
                             if early else None)
                logits = torch.cat([serve(batch, threshold)[0] for batch in pieces(val_raw)])
                return F.binary_cross_entropy_with_logits(logits, torch.from_numpy(val_y)).item()

            if args.replay:
                replay_path = args.replay / f'seed{seed}_{name}.pt'
                model.load_state_dict(torch.load(replay_path, weights_only=True, map_location='cpu'))
                model.eval()
                chosen = replay_runs[seed]['training'][name]['epoch']
            else:
                chosen = fit(model, train, labels, validation, seed, args.epochs)
            with torch.inference_mode():
                if args.confidence:
                    saved = replay_runs[seed]['training'][name]
                    threshold, val_rate = saved['threshold'], saved['validation_rate']
                    offset, scale = (torch.tensor(saved[key], dtype=torch.float32) for key in ('offset', 'scale'))
                else:
                    router_ranks = rank(router_raw) if early else None
                    threshold = cutoff_for(router_raw, router_ranks) if early else None
                    val_rate = float(choose_history(router_raw, router_ranks, threshold).mean()) if early else 1.
                    cal = torch.cat([serve(batch, threshold)[0] for batch in pieces(cal_raw)]).numpy()
                    calibrators = [LogisticRegression(C=1., max_iter=500, tol=1e-9).fit(cal[:, i:i+1], cal_y[:, i])
                                   for i in range(3)]
                    offset = torch.tensor([item.intercept_[0] for item in calibrators], dtype=torch.float32)
                    scale = torch.tensor([item.coef_[0, 0] for item in calibrators], dtype=torch.float32)
                sample = test_raw[:1024]
                expected = int(choose_history(sample, rank(sample), threshold).sum()) if early else len(sample)
                if serve(sample, threshold)[1] != expected:
                    raise ValueError('History assembly does not match routing mask.')

            def forward(raw, serve=serve, threshold=threshold, offset=offset, scale=scale):
                return serve(raw, threshold)[0] * scale + offset

            def coverage(raw, rank=rank, threshold=threshold):
                return 1. if threshold is None else float(choose_history(raw, rank(raw), threshold).mean())

            policies[name] = dict(forward=forward, coverage=coverage, family=name, workload='native_mmoe')
            fit_details[name] = dict(epoch=chosen, threshold=threshold, validation_rate=val_rate,
                                     offset=offset.tolist(), scale=scale.tolist(),
                                     parameter_count=sum(p.numel() for p in model.parameters()))
            if not args.confidence:
                torch.save(model.state_dict(), args.output / f'seed{seed}_{name}.pt')
            stage = 'loaded' if args.replay else 'trained'
            print(f'Seed {seed}: {stage} {name}, epoch {chosen}, validation reads {val_rate:.4f}.', flush=True)

        if args.confidence:
            with torch.inference_mode():
                confidence_logits[seed] = {name: torch.cat([policy['forward'](batch)
                                                             for batch in pieces(test_raw)]).numpy()
                                           for name, policy in policies.items()}
            continue
        scores, _ = evaluate(test_raw, test_y, TASKS, policies, seed, TIMING, 'always_heavy')
        for name in references:
            expected = record['scores'][name]
            np.testing.assert_allclose(scores[name]['macro_bce'], expected['macro_bce'], atol=1e-9, rtol=0)
            scores[name]['e3_fraction'] = expected['e3_fraction']
        rows.extend(dict(seed=seed, **flatten(score)) for score in scores.values())
        metadata.append(dict(seed=seed, training=fit_details, scores=scores))
        write_csv(args.output / 'per_seed.csv', rows)
        print(f'Seed {seed}: completed same-session benchmarking.', flush=True)
    if args.confidence:
        archived = {seed: replay_runs[seed]['scores'] for seed in args.seeds}
        write_confidence(args, test_raw, test_y, confidence_logits, archived, manifest)
        return
    write_csv(args.output / 'summary.csv', [dict(policy=name, **aggregate_measures([row for row in rows
                                              if row['policy'] == name])) for name in scores])
    report = dict(exploratory=True, epochs=args.epochs, target=TARGET, threads=args.threads,
                  cutoff_ties='outcome-independent request key', recalibrated_saved_heads=bool(args.replay),
                  test_sha256=manifest['splits']['test']['sha256'], reference_checkpoint_sha256=hashes, runs=metadata)
    (args.output / 'report.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n', encoding='utf-8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('repo', 'cohorts', 'source', 'output'):
        parser.add_argument('--' + name, required=True, type=lambda path: Path(path).resolve())
    parser.add_argument('--seeds', type=int, nargs='+', choices=(42, 43, 44), default=[42, 43, 44])
    parser.add_argument('--epochs', type=int, default=8)
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--replay', type=lambda path: Path(path).resolve(),
                        help='Rescore and recalibrate saved native MMoE checkpoints without retraining')
    parser.add_argument('--confidence', action='store_true', help='Bootstrap frozen replay scores instead of retiming')
    parser.add_argument('--ranking-draws', type=int, default=2000)
    parser.add_argument('--bce-draws', type=int, default=10000)
    parser.add_argument('--bootstrap-seed', type=int, default=15043)
    args = parser.parse_args()
    if min(args.threads, args.epochs) < 1 or len(set(args.seeds)) != len(args.seeds):
        parser.error('Use positive epochs and threads and distinct seeds.')
    if min(args.ranking_draws, args.bce_draws) < 1 or (args.confidence and args.replay is None):
        parser.error('Confidence mode requires a replay directory and positive draw counts.')
    torch.set_num_threads(args.threads)
    with threadpool_limits(limits=args.threads):
        run(args)
