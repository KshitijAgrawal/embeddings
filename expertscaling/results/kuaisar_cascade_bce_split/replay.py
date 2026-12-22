"""Break down calibrated test loss by each saved 40%-target router's decision."""

import argparse
import csv
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from threadpoolctl import threadpool_limits
from torch import nn


def read_report(directory):
    return json.loads((directory / 'report.json').read_text(encoding='utf-8'))


def load(module, path):
    module.load_state_dict(torch.load(path, weights_only=True, map_location='cpu'))
    return module.eval()


def run(args):
    sys.path[:0] = [str(path) for path in (
        args.exp015, args.exp017, args.repo / 'models',
        args.repo / 'experiments/exp010_expert_heterogeneity',
        args.repo / 'experiments/exp011_smes_fidelity',
        args.repo / 'experiments/exp013_kuaisar_transfer',
    )]
    from compact_e3_fusion import Fusion
    from native_history_mmoe import NativeMMoE, choose_history
    from reporting import pieces, write_csv
    from run_sparse_cascade import native_forward
    from run_transfer import load_cohorts, make_store
    from runtime.baseline.models import BehavioralExpert
    from summary_expert import SummaryExpert, summary_inputs
    from task_aware_upgrade import TaskAware

    tasks = ('is_click', 'is_like', 'long_view')
    manifest = json.loads((args.cohorts / 'manifest.json').read_text(encoding='utf-8'))
    e3_run, dense_run, sparse_run = map(read_report, (args.exp013_run, args.exp016_run, args.exp017_run))
    if any(record != manifest for record in (e3_run['cohort_manifest'], dense_run['cohort_manifest'],
                                               sparse_run['cohorts'])):
        raise ValueError('The three runs must use the same prepared cohorts.')
    cohorts = load_cohorts(args.cohorts, manifest)
    raw, labels, _ = cohorts['test']
    store = make_store(cohorts, manifest)
    registry = SimpleNamespace(store=store)
    prevalence = torch.from_numpy(cohorts['model_train'][1]).mean(0)
    with (args.exp017_run / 'per_seed.csv').open(newline='', encoding='utf-8') as handle:
        sparse_scores = {(int(row['seed']), row['policy']): row for row in csv.DictReader(handle)}
    rows = []

    def record(name, seed, predictions, expected, expected_rate):
        low, high, served, upgraded = (
            np.concatenate(values, axis=0) for values in zip(*predictions, strict=True)
        )
        np.testing.assert_equal(upgraded.mean(), expected_rate)
        logits = np.stack((low, high, served)).astype(np.float64)
        bce = np.logaddexp(0, logits) - labels * logits
        np.testing.assert_allclose(bce.mean(axis=1), expected, atol=1e-8, rtol=0)
        np.testing.assert_allclose(bce[2], np.where(upgraded[:, None], bce[1], bce[0]), atol=2e-6, rtol=0)
        for group, mask in (('retained', ~upgraded), ('upgraded', upgraded)):
            means = bce[:, mask].mean(axis=1)
            for task, (compact_bce, heavy_bce, cascade_bce) in zip(
                    ('macro', *tasks), np.column_stack((means.mean(axis=1), means)).T, strict=True):
                rows.append(dict(fallback=name, seed=seed, group=group, task=task,
                                 requests=int(mask.sum()), fraction=float(mask.mean()), compact_bce=compact_bce,
                                 heavy_bce=heavy_bce, cascade_bce=cascade_bce,
                                 heavy_minus_compact=heavy_bce - compact_bce,
                                 bce_saved_vs_always_heavy=mask.mean() * (heavy_bce - cascade_bce),
                                 bce_saved_vs_always_compact=mask.mean() * (compact_bce - cascade_bce)))

    for e3, dense, sparse in zip(e3_run['runs'], dense_run['runs'], sparse_run['runs'], strict=True):
        seed = e3['seed']
        if seed != dense['seed'] or seed != sparse['seed']:
            raise ValueError('The seed order must agree across runs.')
        e3_dir, dense_dir, sparse_dir = (path / f'seed{seed}' for path in
                                         (args.exp013_run, args.exp016_run, args.exp017_run))
        fusion = Fusion.__new__(Fusion)
        fusion.registry, fusion.store = registry, store
        fusion.compact = load(SummaryExpert(store.sizes), e3_dir / 'compact.pt')
        fusion.e3 = load(BehavioralExpert(*store.sizes, store.event_videos, store.signals, pooling=False),
                         e3_dir / 'heavy.pt')
        weights = {key: torch.tensor(e3['calibration'][key]) for key in ('compact_calibrated', 'e3_calibrated')}
        wider = TaskAware(fusion, weights)
        wider.heads['tiny13'] = load(nn.Sequential(nn.Linear(13, 42), nn.ReLU(), nn.Linear(42, 3)),
                                    e3_dir / 'wider_shared.pt')
        threshold = e3['thresholds']['wider_shared_0.40']['threshold']

        def e3_batch(batch):
            ids, stats = summary_inputs(registry, batch)
            low = wider.low(ids, stats)
            gains = wider.raw_gains(wider.input_features(batch, low.numpy(), ids, stats))
            high = fusion.predict(batch, 'e3_calibrated', weights)
            served = wider.serve(batch, 'max_full', threshold)
            return low.numpy(), high.numpy(), served.numpy(), gains.max(1) > threshold

        e3_keys = ('always_compact', 'always_heavy', 'wider_shared_0.40')
        record('E3', seed, map(e3_batch, pieces(raw)),
               [[e3['scores'][key]['task_bce'][task] for task in tasks] for key in e3_keys],
               e3['scores'][e3_keys[2]]['e3_fraction'])

        compact = load(SummaryExpert(store.sizes), dense_dir / 'compact.pt')
        low_offset, _, low_scale = torch.tensor(dense['calibration']['compact_calibrated'])
        dense_offset, dense_scale, _ = torch.tensor(dense['calibration']['e3_calibrated'])
        for name, is_dense, model_path, router_path, offset, scale, cutoff, policies in (
            ('Dense native MMoE', True, dense_dir / 'native_mmoe.pt', dense_dir / 'router.pt',
             dense_offset, dense_scale, dense['cutoff'], ('always_dense', 'cascade_dense')),
            ('Sparse native MMoE', False, sparse_dir / 'native_sparse.pt', sparse_dir / 'sparse_router.pt',
             torch.tensor(sparse['sparse_offset']), torch.tensor(sparse['sparse_scale']),
             sparse['sparse_cutoff'], ('always_sparse', 'cascade_sparse')),
        ):
            model = load(NativeMMoE(store, dense=is_dense, early=False, prevalence=prevalence), model_path)
            router = load(nn.Sequential(nn.Linear(13, 42), nn.ReLU(), nn.Linear(42, 3)), router_path)

            def native_batch(batch):
                ids, stats = summary_inputs(registry, batch)
                stats = torch.from_numpy(stats)
                low = compact(torch.from_numpy(ids), stats) * low_scale + low_offset
                flags = torch.from_numpy(ids != np.array(store.sizes) - [1, 0]).to(stats.dtype)
                features = torch.cat((low, flags, stats), dim=1)
                accept = choose_history(batch, router(features).amax(1), cutoff)
                high = native_forward(model, store.rich(batch)) * scale + offset
                served = low.clone()
                if accept.any():
                    selected = native_forward(model, store.rich(batch[accept], ids[accept]))
                    served[accept] = selected * scale + offset
                return low.numpy(), high.numpy(), served.numpy(), accept

            expected = [[dense['scores']['always_compact']['task_bce'][task] for task in tasks]]
            expected += [[float(sparse_scores[seed, key][f'task_bce_{task}']) for task in tasks]
                         for key in policies]
            record(name, seed, map(native_batch, pieces(raw)), expected,
                   float(sparse_scores[seed, policies[1]]['history_rate']))
        print(f'Seed {seed}: verified saved BCE and call rates for all three fallbacks.', flush=True)

    groups = {}
    for row in rows:
        key = tuple(row[field] for field in ('fallback', 'group', 'task'))
        groups.setdefault(key, []).append(row)
    summary = []
    for (fallback, group, task), entries in groups.items():
        means = {key: float(np.mean([entry[key] for entry in entries])) for key in
                 ('requests', 'fraction', 'compact_bce', 'heavy_bce', 'cascade_bce', 'heavy_minus_compact',
                  'bce_saved_vs_always_heavy', 'bce_saved_vs_always_compact')}
        summary.append(dict(fallback=fallback, group=group, task=task, **means))
    args.output.mkdir(parents=True, exist_ok=True)
    write_csv(args.output / 'by_seed.csv', rows)
    write_csv(args.output / 'summary.csv', summary)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for path in ('repo', 'cohorts', 'exp013-run', 'exp015', 'exp016-run', 'exp017', 'exp017-run', 'output'):
        parser.add_argument('--' + path, required=True, type=lambda value: Path(value).resolve())
    args = parser.parse_args()
    torch.set_num_threads(4)
    with threadpool_limits(limits=4), torch.inference_mode():
        run(args)
