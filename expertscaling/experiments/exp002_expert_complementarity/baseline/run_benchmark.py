import argparse
import copy
import json
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score
from torch import nn

from features import TASKS, prepare
from models import MACS, BasicExpert, BehavioralExpert


def create_model(kind, basic, rich, sizes, event_videos, signals):
    if kind.startswith('richer_'):
        return BehavioralExpert(*sizes, event_videos, signals, kind == 'richer_pooling'), rich
    return BasicExpert(*sizes, kind), basic if kind.startswith('original_') else basic[:, :2].contiguous()


def predict(model, rows):
    model.eval()
    with torch.inference_mode():
        return torch.cat([model(batch) for batch in rows.split(8192)])


def test_metrics(logits, labels):
    probabilities = logits.sigmoid().numpy()
    outcomes = labels.numpy()
    losses = nn.functional.binary_cross_entropy_with_logits(logits, labels, reduction='none').mean(0)
    return {
        task: dict(auc=float(roc_auc_score(outcomes[:, index], probabilities[:, index])),
                   average_precision=float(average_precision_score(outcomes[:, index], probabilities[:, index])),
                   bce=float(losses[index]), prevalence=float(outcomes[:, index].mean()))
        for index, task in enumerate(TASKS)
    }


def train(model, features, labels, train_end, val_end, epochs):
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.01)
    started = time.perf_counter()
    best_score = float('inf')
    for epoch in range(1, epochs + 1):
        model.train()
        for indices in torch.randperm(train_end).split(2048):
            logits = model(features[indices])
            loss = nn.functional.binary_cross_entropy_with_logits(logits, labels[indices]) * logits.shape[1]
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        validation = predict(model, features[train_end:val_end])
        score = float(nn.functional.binary_cross_entropy_with_logits(
            validation, labels[train_end:val_end], reduction='none'
        ).mean(dim=0).sum())
        if score < best_score:
            best_score, best_epoch = score, epoch
            state = copy.deepcopy(model.state_dict())
        print(f'  epoch {epoch}: validation BCE {score:.6f}', flush=True)
        if epoch - best_epoch >= 3:
            break
    seconds = time.perf_counter() - started
    model.load_state_dict(state)
    return dict(best_epoch=best_epoch, epochs_run=epoch, validation_bce_sum=best_score, train_seconds=seconds)


def profile(model, features):
    model.eval()
    batch = features[:1024]
    durations = []
    with torch.inference_mode():
        for _ in range(10):
            model(batch)
        for _ in range(60):
            started = time.perf_counter()
            model(batch)
            durations.append((time.perf_counter() - started) * 1000)
    return dict(cpu_ms_per_batch=float(np.median(durations)), inference_batch_size=len(batch),
                inference_threads=torch.get_num_threads())


def main(args):
    torch.set_num_threads(args.threads)
    basic, rich, labels, bounds, sizes, event_videos, signals, audit = prepare(
        args.data, args.seed, args.sampled_rows, args.extra_train
    )
    train_end, val_end = bounds
    split = dict(train=train_end, validation=val_end - train_end, test=len(labels) - val_end)
    print(f'Seed {args.seed}: {split}', flush=True)
    if args.phase == 'profile':
        report = json.loads(args.output.read_text())
        if report['history_audit'] != audit:
            raise ValueError('Feature preparation differs from the training run.')
    else:
        report = dict(seed=args.seed, config=dict(sampled_rows=args.sampled_rows, extra_train=args.extra_train,
                                                  epochs=args.epochs, optimizer='AdamW', lr=0.003, weight_decay=0.01,
                                                  training_batch_size=2048, patience=3, training_threads=args.threads),
                      split=split, history_audit=audit, models={})
        args.checkpoints.mkdir(parents=True, exist_ok=True)
        args.output.parent.mkdir(parents=True, exist_ok=True)
    for kind in args.experts:
        macs = MACS[kind]
        print(f'{kind}', flush=True)
        torch.manual_seed(args.seed)
        model, features = create_model(kind, basic, rich, sizes, event_videos, signals)
        checkpoint = args.checkpoints / f'{kind}.pt'
        if args.phase == 'train':
            result = train(model, features, labels, train_end, val_end, args.epochs)
            result.update(parameters=sum(parameter.numel() for parameter in model.parameters()),
                          estimated_macs_per_example=macs,
                          test=test_metrics(predict(model, features[val_end:]), labels[val_end:]))
            torch.save(model.state_dict(), checkpoint)
            report['models'][kind] = result
            args.output.write_text(json.dumps(report, indent=2) + '\n')
        else:
            model.load_state_dict(torch.load(checkpoint, weights_only=True, map_location='cpu'))
            report['models'][kind].update(profile(model, features[val_end:]))
            print(f"  {report['models'][kind]['cpu_ms_per_batch']:.3f} ms per batch", flush=True)
    args.output.write_text(json.dumps(report, indent=2) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Run the matched frozen-history KuaiRand CPU benchmark.')
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--checkpoints', type=Path, required=True)
    parser.add_argument('--phase', choices=('train', 'profile'), default='train')
    parser.add_argument('--threads', type=int, default=2)
    parser.add_argument('--sampled-rows', type=int, default=200000)
    parser.add_argument('--extra-train', type=int, default=280000)
    parser.add_argument('--epochs', type=int, default=20)
    parser.add_argument('--experts', nargs='+', choices=tuple(MACS), default=list(MACS))
    main(parser.parse_args())
