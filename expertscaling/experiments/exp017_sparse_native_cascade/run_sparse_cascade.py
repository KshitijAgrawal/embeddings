"""Compare conditional history and expert sparsity in one timing session per seed."""

import argparse
import hashlib
import json
import platform
import sys
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from threadpoolctl import threadpool_limits
from torch import nn


ALWAYS_DENSE, ALWAYS_SPARSE = 'always_dense', 'always_sparse'
CASCADE_DENSE, CASCADE_SPARSE = 'cascade_dense', 'cascade_sparse'
CONTRASTS = ((CASCADE_SPARSE, ALWAYS_SPARSE), (CASCADE_SPARSE, CASCADE_DENSE),
             (ALWAYS_SPARSE, ALWAYS_DENSE), (CASCADE_DENSE, ALWAYS_DENSE))
# Dot products for Compact, its router, and a single native expert. Multiply-add = 2 FLOPs.
COMPACT_FLOPS = 2 * (56 * 64 + 64 * 32 + 32 * 3)
ROUTER_FLOPS = 2 * (13 * 42 + 42 * 3)
BLOCK_FLOPS = 2 * (64 * 64 + 64 * 32)
# Native cheap encoder, event projections for all padded slots, query, history output,
# four-head attention products, expert gate, and output heads.
NATIVE_FIXED_FLOPS = 2 * (72 * 64 + 64 * 64 + 40 * (22 * 32 + 2 * 32 * 32)
                          + 64 * 32 + 32 * 64 + 2 * 40 * 32 + 64 * 42 + 42 * 24 + 3 * 32)
# Both policies mix the executed union into three task vectors. Sparse dispatch
# multiplies by each task's weight (also when zero) and scatter-adds each vector.
MIX_FLOPS_PER_BLOCK = 2 * 3 * 32


def load_state(model, path, checksum):
    with path.open('rb') as handle:
        if hashlib.file_digest(handle, 'sha256').hexdigest() != checksum:
            raise ValueError(f'Checkpoint checksum mismatch: {path}')
    model.load_state_dict(torch.load(path, weights_only=True, map_location='cpu'))
    return model.eval()


def native_forward(model, rich, count=False):
    base = model.cheap(rich[:, :2].long(), rich[:, 2:10])
    history = model.history(base, rich[:, 10:50].long(), rich[:, 50:])
    representation = model.fuse(base + history)
    decision = model.mmoe.decision(representation)
    if count:
        selected = decision[1]
        return len(rich) * 8 if selected is None else int(selected.any(1).sum())
    return model.mmoe.predict(representation, decision)


def run(args):
    sys.path[:0] = [str(args.exp016), str(args.exp015), *(str(args.repo / name) for name in (
        'models', 'experiments/exp010_expert_heterogeneity', 'experiments/exp011_smes_fidelity',
        'experiments/exp013_kuaisar_transfer'))]
    from bootstrap_bce import bootstrap
    from compact_e3_fusion import fit as fit_calibration
    from native_history_mmoe import NativeMMoE, choose_history, fit as fit_native, request_order
    from reporting import TIMING, aggregate_measures, evaluate, flatten, pieces, write_csv
    from run_cascade import TARGET, TASKS, cutoff, fit_router, loss
    from run_transfer import load_cohorts, make_store
    from summary_expert import SummaryExpert, summary_inputs

    manifest = json.loads((args.cohorts / 'manifest.json').read_text(encoding='utf-8'))
    archived = json.loads((args.dense_run / 'report.json').read_text(encoding='utf-8'))
    if manifest != archived['cohort_manifest']:
        raise ValueError('Prepared cohorts must match the dense reference run.')
    args.output.mkdir(parents=True, exist_ok=True)
    if any(args.output.iterdir()):
        raise ValueError('Choose an empty output directory.')
    cohorts = load_cohorts(args.cohorts, manifest)
    store = make_store(cohorts, manifest)
    registry = SimpleNamespace(store=store)
    train_raw, train_y, _ = cohorts['model_train']
    valid_raw, valid_y, _ = cohorts['model_validation']
    cal_raw, cal_y, _ = cohorts['calibration']
    router_raw, router_y, _ = cohorts['router_train']
    cutoff_raw, cutoff_y, _ = cohorts['router_validation']
    test_raw, test_y, _ = cohorts['test']
    train_rich, valid_rich = store.rich(train_raw), store.rich(valid_raw)
    train_labels, valid_labels = torch.from_numpy(train_y), torch.from_numpy(valid_y)
    prevalence = train_labels.mean(0)
    cutoff_picker = partial(cutoff, request_order=request_order)

    rows, records, all_deltas = [], [], []
    for record in archived['runs']:
        seed = record['seed']
        folder = args.dense_run / f'seed{seed}'

        def reference(model, filename):
            return load_state(model, folder / filename, record['checkpoints'][filename])

        dense = reference(NativeMMoE(store, dense=True, early=False, prevalence=prevalence), 'native_mmoe.pt')
        compact = reference(SummaryExpert(store.sizes), 'compact.pt')
        dense_router = reference(nn.Sequential(nn.Linear(13, 42), nn.ReLU(), nn.Linear(42, 3)), 'router.pt')
        dense_offset, dense_scale, _ = torch.tensor(record['calibration']['e3_calibrated'])
        compact_offset, _, compact_scale = torch.tensor(record['calibration']['compact_calibrated'])
        dense_cutoff = tuple(record['cutoff'])

        torch.manual_seed(seed)
        sparse = NativeMMoE(store, dense=False, early=False, prevalence=prevalence)

        def validation():
            logits = torch.cat([native_forward(sparse, rich) for rich in valid_rich.split(4096)])
            return nn.functional.binary_cross_entropy_with_logits(logits, valid_labels).item()

        chosen = fit_native(sparse, train_rich, train_labels, validation, seed, archived['native_epochs'])
        print(f'Seed {seed}: trained sparse native MMoE, selected epoch {chosen}.', flush=True)

        def cheap(raw):
            ids, stats = summary_inputs(registry, raw)
            stats = torch.from_numpy(stats)
            logits = compact(torch.from_numpy(ids), stats) * compact_scale + compact_offset
            flags = torch.from_numpy(ids != np.array(store.sizes) - [1, 0]).to(stats.dtype)
            return ids, logits, torch.cat((logits, flags, stats), dim=1)

        def heavy(raw, model, offset, scale, ids=None):
            return native_forward(model, store.rich(raw, ids)) * scale + offset

        with torch.inference_mode():
            sparse_cal = torch.cat([native_forward(sparse, store.rich(batch)) for batch in pieces(cal_raw)]).numpy()
            compact_cal = torch.cat([cheap(batch)[1] for batch in pieces(cal_raw)]).numpy()
            sparse_offset, sparse_scale, _ = fit_calibration(sparse_cal, compact_cal, cal_y)['e3_calibrated']

            def development(raw, labels):
                features, gains = [], []
                for start in range(0, len(raw), 4096):
                    batch = raw[start:start + 4096]
                    ids, low, feature = cheap(batch)
                    high = heavy(batch, sparse, sparse_offset, sparse_scale, ids)
                    targets = labels[start:start + len(batch)]
                    features.append(feature)
                    gains.append(loss(low.numpy(), targets) - loss(high.numpy(), targets))
                return torch.cat(features), np.concatenate(gains)

            train_x, gains = development(router_raw, router_y)
            val_x, val_gains = development(cutoff_raw, cutoff_y)
        sparse_router, router_fit = fit_router(train_x, gains, val_x, val_gains, cutoff_raw,
                                               cutoff_picker, choose_history, seed)
        with torch.inference_mode():
            sparse_rank = sparse_router(val_x).amax(1)
            sparse_cutoff = cutoff_picker(cutoff_raw, sparse_rank.numpy())
            validation_rate = float(choose_history(cutoff_raw, sparse_rank, sparse_cutoff).mean())
        if abs(validation_rate - TARGET) > 1 / len(cutoff_raw):
            raise ValueError('Sparse router does not meet the validation history target.')

        def routed(raw, model, offset, scale, router, threshold):
            ids, low, features = cheap(raw)
            selected = np.flatnonzero(choose_history(raw, router(features).amax(1), threshold))
            if len(selected):
                low[selected] = heavy(raw[selected], model, offset, scale, ids[selected])
            return low

        configurations = {
            ALWAYS_DENSE: (dense, dense_offset, dense_scale, None, None),
            ALWAYS_SPARSE: (sparse, sparse_offset, sparse_scale, None, None),
            CASCADE_DENSE: (dense, dense_offset, dense_scale, dense_router, dense_cutoff),
            CASCADE_SPARSE: (sparse, sparse_offset, sparse_scale, sparse_router, sparse_cutoff),
        }
        policies, compute = {}, {}
        with torch.inference_mode():
            for name, (model, offset, scale, router, threshold) in configurations.items():
                fetched, blocks = 0, 0
                for batch in pieces(test_raw):
                    if router is None:
                        rich = store.rich(batch)
                    else:
                        ids, _, features = cheap(batch)
                        select = choose_history(batch, router(features).amax(1), threshold)
                        if not select.any():
                            continue
                        rich = store.rich(batch[select], ids[select])
                    fetched += len(rich)
                    blocks += native_forward(model, rich, count=True)
                n = len(test_raw)
                fixed = COMPACT_FLOPS + ROUTER_FLOPS if router is not None else 0
                compute[name] = dict(history_requests=fetched, history_rate=fetched / n,
                                     expert_blocks_per_request=blocks / n,
                                     expert_flops_per_request=blocks * BLOCK_FLOPS / n,
                                     active_model_flops_per_request=fixed + (
                                         fetched * NATIVE_FIXED_FLOPS + blocks * (BLOCK_FLOPS + MIX_FLOPS_PER_BLOCK)) / n)
                forward = (partial(heavy, model=model, offset=offset, scale=scale) if router is None else
                           partial(routed, model=model, offset=offset, scale=scale, router=router, threshold=threshold))
                policies[name] = dict(forward=forward, family=name,
                                      workload='history_always' if router is None else 'conditional_history',
                                      coverage=lambda raw, rate=fetched / n: rate)
        scores, losses = evaluate(test_raw, test_y, TASKS, policies, seed, TIMING, ALWAYS_DENSE)
        for current, original in ((ALWAYS_DENSE, 'always_native'), (CASCADE_DENSE, 'compact_to_native_0.40')):
            reference_score = record['scores'][original]
            np.testing.assert_allclose(scores[current]['macro_bce'], reference_score['macro_bce'], atol=1e-10, rtol=0)
            np.testing.assert_equal(compute[current]['history_rate'], reference_score['e3_fraction'])
        for name, point in scores.items():
            row = flatten(point)
            # Guardrail in this test compares each cascade with its own always-on arm.
            baseline = scores[ALWAYS_SPARSE if name in (ALWAYS_SPARSE, CASCADE_SPARSE) else ALWAYS_DENSE]
            row['like_guardrails_pass'] = (point['task_bce']['is_like'] <= baseline['task_bce']['is_like'] + .001
                                           and point['task_ap']['is_like'] >= baseline['task_ap']['is_like'] - .005)
            rows.append(dict(seed=seed, **row, **compute[name]))
        all_deltas.append(np.column_stack([losses[a] - losses[b] for a, b in CONTRASTS]))
        out_seed = args.output / f'seed{seed}'
        out_seed.mkdir()
        torch.save(sparse.state_dict(), out_seed / 'native_sparse.pt')
        torch.save(sparse_router.state_dict(), out_seed / 'sparse_router.pt')
        records.append(dict(seed=seed, epoch=chosen, router_training=router_fit,
                            validation_rate=validation_rate, sparse_cutoff=sparse_cutoff,
                            sparse_scale=sparse_scale.tolist(), sparse_offset=sparse_offset.tolist()))
        write_csv(args.output / 'per_seed.csv', rows)
        print(f'Seed {seed}: four policies timed, sparse validation history {validation_rate:.2%}.', flush=True)

    summary = []
    for name in configurations:
        group = [row for row in rows if row['policy'] == name]
        counters = {key: float(np.mean([row[key] for row in group])) for key in compute[name]}
        summary.append(dict(policy=name, **aggregate_measures(group), **counters,
                            like_passes=sum(row['like_guardrails_pass'] for row in group)))
    deltas = np.mean(all_deltas, axis=0)
    user_count, bounds = bootstrap(test_raw[:, 0], deltas[:, None, :], 10000, 17043)
    intervals = [dict(metric='macro_bce', policy=a, reference=b, delta=float(deltas[:, j].mean()),
                      ci95_low=float(bounds[0, 0, j]), ci95_high=float(bounds[1, 0, j]), users=user_count)
                 for j, (a, b) in enumerate(CONTRASTS)]
    write_csv(args.output / 'paired_intervals.csv', intervals)
    write_csv(args.output / 'summary.csv', summary)
    report = dict(exploratory=True, cohorts=manifest, target=TARGET, threads=args.threads, timing=TIMING,
                  platform=platform.platform(), pytorch=torch.__version__, quality_bootstrap_draws=10000,
                  flops=dict(compact=COMPACT_FLOPS, router=ROUTER_FLOPS, block=BLOCK_FLOPS,
                             native_fixed=NATIVE_FIXED_FLOPS, mix_per_block=MIX_FLOPS_PER_BLOCK),
                  runs=records, dense_reference_checkpoint_hashes={r['seed']: r['checkpoints'] for r in archived['runs']})
    (args.output / 'report.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for path in ('repo', 'cohorts', 'dense-run', 'output', 'exp015', 'exp016'):
        parser.add_argument('--' + path, required=path not in ('exp015', 'exp016'), type=Path)
    parser.add_argument('--threads', type=int, default=4)
    args = parser.parse_args()
    args.exp015 = args.exp015 or args.repo / 'experiments/exp015_native_mmoe'
    args.exp016 = args.exp016 or args.repo / 'experiments/exp016_compact_native_cascade'
    torch.set_num_threads(args.threads)
    with threadpool_limits(limits=args.threads):
        run(args)
