import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits
from torch.nn import functional as nnf


def trunk(model, features):
    ids = features[:, :2].long()
    user, video = model.user(ids[:, 0]), model.video(ids[:, 1] + 1)
    rows, ages = features[:, 10:50].long(), features[:, 50:]
    valid = rows.ne(0)
    signals = model.signals[rows]
    observed = (ages > 30).unsqueeze(-1) & signals[..., 4:].bool()
    event_features = torch.cat((signals[..., :4] * observed, ages.log1p().unsqueeze(-1) / 10, observed), dim=-1)
    history = model.video((model.event_videos[rows] - 1).clamp_min(0)) + model.event_projection(event_features)
    history = history * valid.unsqueeze(-1)
    keys = model.key(history)
    shared = model.shared(torch.cat((user, video, user * video, (user - video).abs(), features[:, 2:10]), dim=1))
    return user, video, history, keys, valid, shared


def subset(model, indices):
    dimension = model.user.embedding_dim
    query_weights = model.query.weight.reshape(3, dimension, -1)[indices].reshape(len(indices) * dimension, -1)
    query_bias = model.query.bias.reshape(3, dimension)[indices].reshape(-1)
    head_weights, head_bias = model.head_weight[indices], model.head_bias[indices]
    def forward(features):
        user, video, history, keys, valid, shared = trunk(model, features)
        query = nnf.linear(torch.cat((user, video), dim=1), query_weights, query_bias).reshape(-1, len(indices), dimension)
        scores = (query.bmm(keys.transpose(1, 2)) / math.sqrt(dimension)).masked_fill(
            ~valid.unsqueeze(1), torch.finfo(keys.dtype).min)
        summary = scores.softmax(dim=-1).bmm(history)
        shared = shared.unsqueeze(1).expand(-1, len(indices), -1)
        return (torch.cat((shared, summary), dim=-1) * head_weights).sum(-1) + head_bias
    return forward


def main(args):
    sys.path.insert(0, str(args.exp005.resolve()))
    from feature_store import FrozenStore
    sys.path.insert(0, str(args.exp002.resolve()))
    import collect_predictions as collector
    from importlib.util import spec_from_file_location, module_from_spec
    spec = spec_from_file_location('serving', args.exp005 / 'run_experiment.py')
    serving = module_from_spec(spec)
    spec.loader.exec_module(serving)
    routing = serving.import_file('routing', args.exp004 / 'run_experiment.py')
    config = collector.yaml.safe_load((args.exp002 / 'configs/experiment.yaml').read_text())
    manifest = json.loads((args.exp002 / 'results/prediction_manifest.json').read_text())
    early = collector.read_events(args.early, outcomes=True)
    later = collector.read_events(args.random)
    later = later.loc[later.time_ms >= manifest['roles']['final_test']['first_ms']]
    raw = later.sample(n=12000, random_state=926)[serving.KEYS].to_numpy()
    result = []
    torch.set_num_threads(4)
    with threadpool_limits(limits=4), torch.inference_mode():
        for seed in config['seeds']:
            provenance = json.loads((args.baseline_results / f'seed{seed}.json').read_text())
            source, users, videos, cutoff = collector.reconstruct_source(early, seed, config, provenance)
            store = FrozenStore(source, users, videos, cutoff, collector)
            model = serving.load_model('E3', 'richer_attention', store, seed, args, manifest, collector)
            variants = {'full': model, 'like_only': subset(model, [1]), 'click_and_view': subset(model, [0, 2]),
                        'trunk_only': lambda features: trunk(model, features)}
            prepared = store.rich(raw)
            differences = {}
            for name, indices in [('like_only', [1]), ('click_and_view', [0, 2])]:
                max_diff = 0.0
                for part in prepared.split(1024):
                    expected = model(part)[:, indices]
                    measured = variants[name](part)
                    torch.testing.assert_close(measured, expected, rtol=1e-5, atol=1e-6)
                    max_diff = max(max_diff, float((measured - expected).abs().max()))
                differences[name] = max_diff
            functions = {name: (lambda raw, _, compute=compute: compute(store.rich(raw))) for name, compute in variants.items()}
            for size, count in [(1, 600), (256, 80), (1024, 80)]:
                profile = routing.profile(functions, serving.sample_batches(raw, size, count, seed + size), seed)
                result.append(dict(seed=seed, batch_size=size, max_logit_error=differences, timing=profile))
            print(f'Seed {seed}: verified requested scores and timed all four E3 execution modes.', flush=True)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / 'e3_task_profile.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    for flag in ('early','random','exp002','exp004','exp005','checkpoints','baseline-results','output'):
        parser.add_argument('--' + flag, required=True, type=Path)
    main(parser.parse_args())
