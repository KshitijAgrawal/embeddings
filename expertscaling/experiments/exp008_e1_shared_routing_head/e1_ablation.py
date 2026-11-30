import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from threadpoolctl import threadpool_limits
from torch import nn


SEEDS = (42, 43, 44)
VARIANTS = ('original', 'product', 'wide_no_product')
UPGRADE_FRACTION = .20


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def variant_class(basic_expert):
    class InteractionE1(basic_expert):
        def __init__(self, users, videos, variant):
            super().__init__(users, videos, 'small_mlp')
            self.variant = variant
            training_rng = torch.random.get_rng_state()
            if variant != 'original':
                input_width = 48 if variant == 'product' else 32
                width = 64 if variant == 'product' else 80
                self.net = nn.Sequential(nn.Linear(input_width, width), nn.ReLU(),
                                         nn.Linear(width, 32), nn.ReLU(), nn.Linear(32, 3))
            torch.random.set_rng_state(training_rng)

        def forward(self, features):
            if self.variant != 'product':
                return super().forward(features)
            user_ids, video_ids = features[:, 0], features[:, 1]
            user, video = self.user(user_ids), self.video(video_ids)
            bias = self.user_bias(user_ids) + self.video_bias(video_ids) + self.bias
            return self.net(torch.cat((user, video, user * video), dim=1)) + bias
    return InteractionE1


def train_variants(args, prepared, benchmark, model_class, prior):
    basic, _, labels, (train_end, val_end), sizes, _, _, audit = prepared
    ids = basic[:, :2].contiguous()
    args.checkpoints.mkdir(parents=True, exist_ok=True)
    results = {}
    for name in VARIANTS[1:]:
        print(f'Seed {args.seed}: training {name}.', flush=True)
        torch.manual_seed(args.seed)
        model = model_class(*sizes, name)
        torch.set_num_threads(prior['config']['training_threads'])
        report = benchmark.train(model, ids, labels, train_end, val_end, prior['config']['epochs'])
        torch.save(model.state_dict(), args.checkpoints / f'{name}.pt')
        results[name] = report
    (args.checkpoints / 'training.json').write_text(json.dumps(results, indent=2, allow_nan=False) + '\n')


def lookup(keys, ids):
    positions = np.searchsorted(keys, ids)
    at = np.minimum(positions, len(keys) - 1)
    return np.where((positions < len(keys)) & (keys[at] == ids), positions, len(keys))


def evaluation_ids(raw, user_keys, video_keys):
    return np.column_stack((lookup(user_keys, raw[:, 0]), lookup(video_keys, raw[:, 1])))


def verify_reference_metrics(metrics, reference):
    for task, values in metrics.items():
        for metric in ('bce', 'auc', 'average_precision'):
            if abs(values[metric] - reference[task][metric]) > 1e-6:
                raise ValueError(f'Original checkpoint differs from its recorded {task} {metric}.')


def evaluate(args, prepared, benchmark, model_class, prior, collector, context, routing):
    basic, _, labels, (_, val_end), sizes, _, _, _ = prepared
    ids = basic[:, :2].contiguous()
    training = json.loads((args.checkpoints / 'training.json').read_text())
    models = {}
    for name in VARIANTS:
        model = model_class(*sizes, name)
        state = args.original_checkpoint if name == 'original' else args.checkpoints / f'{name}.pt'
        model.load_state_dict(torch.load(state, weights_only=True, map_location='cpu'))
        models[name] = model.eval()
    early = collector.read_events(args.early, outcomes=True)
    config = yaml.safe_load((args.exp002 / 'configs/experiment.yaml').read_text())
    _, user_keys, video_keys, _ = collector.reconstruct_source(early, args.seed, config, prior)
    user_keys, video_keys = user_keys.to_numpy(), video_keys.to_numpy()
    columns = ['seed','role','user_id','video_id', *collector.TASKS]
    columns += [f'{expert}_{task}_logit' for expert in ('E1','E3') for task in collector.TASKS]
    chunks = pd.read_csv(args.exp002 / 'results/aligned_predictions.csv.gz', usecols=columns, chunksize=100000)
    aligned = pd.concat([part.loc[part.seed == args.seed] for part in chunks], ignore_index=True)
    raw = aligned[['user_id','video_id']].to_numpy()
    late_ids = torch.from_numpy(evaluation_ids(raw, user_keys, video_keys))
    late_y = aligned[list(collector.TASKS)].to_numpy()
    late_e3 = aligned[[f'E3_{task}_logit' for task in collector.TASKS]].to_numpy()
    train, valid, test = (aligned.role.to_numpy() == name for name in
                          ('controller_train','controller_validation','final_test'))
    e3_losses = routing.bce(late_y, late_e3)
    test_raw = raw[test]
    positives = late_y[test].sum(0)
    models_for_timing = {name: (lambda raw, _, model=model: model(
        torch.from_numpy(evaluation_ids(raw, user_keys, video_keys)))) for name, model in models.items()}
    rng = np.random.default_rng(args.seed + 901)
    latency = {}
    for size, count in ((1, 480), (1024, 84)):
        batches = [(test_raw[rng.choice(len(test_raw), size=size, replace=False)], None) for _ in range(count)]
        latency[size] = routing.profile(models_for_timing, batches, args.seed + size)
    option_metrics, clusters = {}, {}
    late_users, cluster_index = np.unique(test_raw[:, 0], return_inverse=True)
    clusters['user_id'] = late_users
    clusters['rows'] = np.bincount(cluster_index)
    for name, model in models.items():
        early_logits = benchmark.predict(model, ids[val_end:])
        early_metrics = benchmark.test_metrics(early_logits, labels[val_end:])
        logits = benchmark.predict(model, late_ids).numpy()
        if name == 'original':
            verify_reference_metrics(early_metrics, prior['models']['small_mlp']['test'])
            archived = aligned[[f'E1_{task}_logit' for task in collector.TASKS]].to_numpy()
            np.testing.assert_allclose(logits, archived, rtol=1e-5, atol=2e-5)
        late_loss = routing.bce(late_y, logits)
        base, losses = routing.report_quality(late_y[test], logits[test], late_loss[test].mean())
        clusters[name] = np.bincount(cluster_index, weights=losses.mean(1))
        known = late_ids.numpy() != np.array([len(user_keys), len(video_keys)])
        routing_inputs = np.column_stack((logits, known)).astype(np.float32)
        signed = late_loss - e3_losses
        model_head, _ = context.fit_head('tiny_5', routing_inputs[train], signed[train],
                                         routing_inputs[valid], signed[valid], args.seed)
        with torch.no_grad():
            scores = model_head(torch.from_numpy(routing_inputs[test])).mean(1)
        count = int(test.sum() * UPGRADE_FRACTION)
        chosen = np.argsort(-scores, kind='stable')[:count]
        gain = signed[test].mean(1)
        oracle = float(np.partition(gain.clip(min=0), -count)[-count:].sum())
        picked = logits[test].copy()
        picked[chosen] = late_e3[test][chosen]
        policy, routed_losses = routing.report_quality(late_y[test], picked, late_loss[test].mean())
        clusters[f'{name}_cascade'] = np.bincount(cluster_index, weights=routed_losses.mean(1))
        router = dict(calls=count, upgrade_precision=float(np.mean(gain[chosen] > 0)),
                      oracle_gain_recovered=float(gain[chosen].sum() / oracle), **policy)
        option_metrics[name] = dict(dense_parameters=sum(parameter.numel() for parameter in model.net.parameters()),
                                    total_parameters=sum(parameter.numel() for parameter in model.parameters()),
                                    early_test=early_metrics, later_standard=base, fixed_budget_cascade=router,
                                    training=prior['models']['small_mlp'] if name == 'original' else training[name],
                                    cpu={str(size): timings[name] for size, timings in latency.items()})
        print(f'Seed {args.seed}: {name} evaluated on both matched cohorts.', flush=True)
    args.output.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(clusters).to_csv(args.checkpoints / 'late_user_clusters.csv', index=False)
    result = dict(seed=args.seed, split=prior['split'], history_audit=prior['history_audit'],
                  late_test_rows=int(test.sum()), late_positive_counts=dict(zip(collector.TASKS, map(int, positives))),
                  late_always_e3=routing.report_quality(late_y[test], late_e3[test], e3_losses[test].mean())[0],
                  cascade_budget=UPGRADE_FRACTION, variants=option_metrics)
    (args.output / f'seed{args.seed}.json').write_text(json.dumps(result, allow_nan=False, indent=2) + '\n')


def main(args):
    sys.path.insert(0, str(args.baseline.resolve()))
    import features
    import models
    import run_benchmark as benchmark
    prior = json.loads((args.baseline / f'results/seed{args.seed}.json').read_text())
    prepared = features.prepare(args.early, args.seed, prior['config']['sampled_rows'], prior['config']['extra_train'])
    if prior['history_audit'] != prepared[-1]:
        raise ValueError('Prepared split differs from Experiment 001.')
    model_class = variant_class(models.BasicExpert)
    if args.phase == 'train':
        train_variants(args, prepared, benchmark, model_class, prior)
        return
    sys.path.insert(0, str(args.exp002.resolve()))
    import collect_predictions as collector
    context = load('context', args.exp003 / 'run_experiment.py')
    routing = load('routing', args.exp004 / 'run_experiment.py')
    torch.set_num_threads(4)
    with threadpool_limits(limits=4):
        evaluate(args, prepared, benchmark, model_class, prior, collector, context, routing)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    for flag in ('early','baseline','exp002','exp003','exp004','checkpoints','original-checkpoint','output'):
        parser.add_argument('--' + flag, required=True, type=Path)
    parser.add_argument('--seed', type=int, choices=SEEDS, required=True)
    parser.add_argument('--phase', choices=('train','evaluate'), required=True)
    main(parser.parse_args())
