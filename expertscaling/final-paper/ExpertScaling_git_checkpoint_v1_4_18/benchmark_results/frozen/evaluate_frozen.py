"""Benchmark saved KuaiSAR cascades on one or more June 2023 days."""

import argparse
import csv
import hashlib
import json
import platform
import sys
from datetime import date, timedelta
from pathlib import Path
from statistics import median
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits
from torch import nn


DAYS = ('2023-06-01', '2023-06-02')
TASKS = ('is_click', 'is_like', 'long_view')
SAMPLE_PER_DAY = 30_000
SAMPLE_SEED = 23142
MATCH_FIELDS = ['timestamp', 'click', 'like', 'playing_time', 'duration_ms']


def read_report(folder):
    return json.loads((folder / 'report.json').read_text(encoding='utf-8'))


def old_frame(cohort):
    raw, labels, watch = cohort
    return pd.DataFrame(dict(old_user=raw[:, 0], old_item=raw[:, 1], timestamp=raw[:, 2],
                             click=labels[:, 0], like=labels[:, 1], playing_time=watch[:, 0],
                             duration_ms=watch[:, 1]))


def crosswalk(matches, new_id, old_id):
    pairs = matches[[new_id, old_id]].drop_duplicates()
    pairs = pairs.drop_duplicates(new_id, keep=False).drop_duplicates(old_id, keep=False)
    return pd.Series(pairs[old_id].to_numpy(dtype=np.int64), index=pairs[new_id].to_numpy(dtype=np.int64))


def new_test(path, boundary, read_chunks, cohorts, require_overlap, days, same_release):
    stop = (date.fromisoformat(days[-1]) + timedelta(days=1)).isoformat()
    bounds = [boundary(day) for day in (*days, stop)]
    rng = np.random.default_rng(SAMPLE_SEED)
    candidates = [[] for _ in days]
    counts = [0 for _ in days]
    latest = [None for _ in days]
    if not same_release:
        training = pd.concat((old_frame(cohorts['history']), old_frame(cohorts['model_train'])),
                             ignore_index=True).drop_duplicates(MATCH_FIELDS, keep=False)
        old_test = old_frame(cohorts['test']).drop_duplicates(MATCH_FIELDS, keep=False)
        old_timestamps = np.unique(np.concatenate((training.timestamp.to_numpy(), old_test.timestamp.to_numpy())))
    pre_june = []
    for frame in read_chunks(path):
        valid = (np.isfinite(frame.timestamp) & frame.user_id.notna() & frame.item_id.notna()
                 & frame.click.isin((0, 1)) & frame.like.isin((0, 1))
                 & np.isfinite(frame.playing_time) & (frame.playing_time >= 0))
        if not same_release:
            old = frame.loc[valid & frame.timestamp.isin(old_timestamps)]
            if len(old):
                pre_june.append(old)
        for i in range(len(days)):
            rows = frame.loc[valid & frame.timestamp.ge(bounds[i]) & frame.timestamp.lt(bounds[i+1])].copy()
            counts[i] += len(rows)
            if len(rows):
                end_ms = int(rows.timestamp.max())
                latest[i] = end_ms if latest[i] is None else max(latest[i], end_ms)
                rows['priority'] = rng.random(len(rows))
                candidates[i].append(rows.nsmallest(SAMPLE_PER_DAY, 'priority'))
    maps, id_audit = {}, {}
    if not same_release:
        overlap = pd.concat(pre_june, ignore_index=True).drop_duplicates(MATCH_FIELDS, keep=False)
        matches = training.merge(overlap, on=MATCH_FIELDS, validate='one_to_one')
        validation = old_test.merge(overlap, on=MATCH_FIELDS, validate='one_to_one')
        for new_id, old_id, column in (('user_id', 'old_user', 0), ('item_id', 'old_item', 1)):
            mapping = crosswalk(matches, new_id, old_id)
            known = np.union1d(cohorts['history'][0][:, column], cohorts['model_train'][0][:, column])
            comparable = validation[validation[old_id].isin(known)]
            translated = comparable[new_id].map(mapping)
            correct = translated.eq(comparable[old_id])
            if not len(comparable) or translated.notna().ne(correct).any() or correct.mean() < .99:
                raise ValueError(f'The ID crosswalk failed the May test overlap audit for {new_id}.')
            maps[new_id] = mapping
            id_audit[new_id] = dict(mapped_ids=len(mapping), serving_ids=len(known),
                                    validation_known_requests=len(comparable), validation_correct=int(correct.sum()))
        print(f'Pre-June overlap: {len(matches):,} fitting and {len(validation):,} validation records. {id_audit}',
              flush=True)

    data, audit = {}, {}
    for day, frames, count, end_ms in zip(days, candidates, counts, latest, strict=True):
        if count < SAMPLE_PER_DAY:
            raise ValueError(f'{day} has only {count:,} eligible requests.')
        sample = pd.concat(frames).nsmallest(SAMPLE_PER_DAY, 'priority').sort_values('timestamp', kind='stable')
        audit[day] = dict(sampled=len(sample), last_eligible_ms=end_ms)
        if maps:
            overlap = sample.user_id.isin(maps['user_id'].index) & sample.item_id.isin(maps['item_id'].index)
            audit[day]['both_ids_mapped'] = int(overlap.sum())
            for column, mapping in maps.items():
                identifiers = sample[column].astype(np.int64)
                mapped = identifiers.map(mapping)
                audit[day][f'mapped_{column}_fraction'] = float(mapped.notna().mean())
                sample[column] = mapped.fillna(-identifiers - 1).astype(np.int64)
            if require_overlap:
                sample = sample.loc[overlap]
        raw = sample[['user_id', 'item_id', 'timestamp']].to_numpy(dtype=np.int64)
        labels = np.column_stack((sample.click, sample.like, sample.playing_time >= 18_000)).astype(np.float32)
        data[day] = raw, labels
        audit[day].update(eligible=count, evaluated=len(raw), first_ms=int(raw[0, 2]), last_ms=int(raw[-1, 2]),
                          data_sha256=hashlib.sha256(raw.tobytes() + labels.tobytes()).hexdigest())
    data['pooled'] = tuple(np.concatenate(arrays) for arrays in zip(*data.values(), strict=True))
    return data, audit, id_audit


def run(args):
    sys.path[:0] = [str(path) for path in (
        args.exp015, args.exp017, args.repo / 'models',
        args.repo / 'experiments/exp010_expert_heterogeneity',
        args.repo / 'experiments/exp011_smes_fidelity',
        args.repo / 'experiments/exp013_kuaisar_transfer',
    )]
    from audit_data import read_chunks
    from compact_e3_fusion import Fusion
    from native_history_mmoe import NativeMMoE, choose_history
    from prepare_data import boundary
    from reporting import FIELDS, TIMING, pieces, time_policies, write_csv
    from run_sparse_cascade import native_forward
    from run_transfer import load_cohorts, make_store
    from runtime.baseline.models import BehavioralExpert
    from summary_expert import SummaryExpert, summary_inputs
    from task_aware_upgrade import TaskAware

    manifest = json.loads((args.cohorts / 'manifest.json').read_text(encoding='utf-8'))
    e3_run, dense_run, sparse_run = map(read_report, (args.exp013_run, args.exp016_run, args.exp017_run))
    if any(saved != manifest for saved in (e3_run['cohort_manifest'], dense_run['cohort_manifest'],
                                            sparse_run['cohorts'])):
        raise ValueError('Saved runs do not use the same prepared cohorts.')
    days = tuple((date.fromisoformat(DAYS[0]) + timedelta(days=offset)).isoformat()
                 for offset in range(args.june_days))
    if any(split['last_ms'] >= boundary(days[0]) for split in manifest['splits'].values()):
        raise ValueError('The new test overlaps a previous cohort.')
    cohorts = load_cohorts(args.cohorts, manifest)
    old_raw, old_labels, _ = cohorts['test']
    if args.same_release and args.recommendations.stat().st_size != manifest['source_bytes']:
        raise ValueError('The benchmark CSV differs in size from the fitting source.')
    data, audit, id_audit = new_test(args.recommendations, boundary, read_chunks, cohorts,
                                   args.require_overlap, days, args.same_release)
    print(f'New test sampling: {audit}', flush=True)
    quality = None
    if args.quality_reference:
        from june_quality import QualityReplay

        quality = QualityReplay(args.quality_reference, args.output, data, audit, days)
    store = make_store(cohorts, manifest)
    registry = SimpleNamespace(store=store)
    prevalence = torch.from_numpy(cohorts['model_train'][1]).mean(0)
    with (args.exp017_run / 'per_seed.csv').open(newline='', encoding='utf-8') as handle:
        native_scores = {(int(row['seed']), row['policy']): row for row in csv.DictReader(handle)}
    hashes = {}

    def restore(module, path, expected=None):
        with path.open('rb') as handle:
            digest = hashlib.file_digest(handle, 'sha256').hexdigest()
        if expected is not None and digest != expected:
            raise ValueError(f'Checkpoint hash mismatch: {path}')
        hashes[str(path)] = digest
        module.load_state_dict(torch.load(path, weights_only=True, map_location='cpu'))
        return module.eval()

    def loss_for(forward, batch, labels):
        logits = forward(batch).numpy().astype(np.float64)
        return np.logaddexp(0, logits) - labels * logits

    def score(forward, raw, labels):
        return np.concatenate([loss_for(forward, batch, target)
                               for batch, target in zip(pieces(raw), pieces(labels), strict=True)])

    rows = []
    args.output.mkdir(parents=True, exist_ok=True)
    for e3, dense, sparse in zip(e3_run['runs'], dense_run['runs'], sparse_run['runs'], strict=True):
        seed = e3['seed']
        if seed != dense['seed'] or seed != sparse['seed']:
            raise ValueError('Saved seed order differs.')
        e3_dir, dense_dir, sparse_dir = (path / f'seed{seed}' for path in
                                         (args.exp013_run, args.exp016_run, args.exp017_run))
        fusion = Fusion.__new__(Fusion)
        fusion.store, fusion.registry = store, registry
        fusion.compact = restore(SummaryExpert(store.sizes), e3_dir / 'compact.pt')
        fusion.e3 = restore(BehavioralExpert(*store.sizes, store.event_videos, store.signals, pooling=False),
                            e3_dir / 'heavy.pt')
        weights = {key: torch.tensor(e3['calibration'][key]) for key in ('compact_calibrated', 'e3_calibrated')}
        wider = TaskAware(fusion, weights)
        router = nn.Sequential(nn.Linear(13, 42), nn.ReLU(), nn.Linear(42, 3))
        wider.heads['tiny13'] = restore(router, e3_dir / 'wider_shared.pt')
        e3_cutoff = e3['thresholds']['wider_shared_0.40']['threshold']

        def always_e3(batch):
            return fusion.predict(batch, 'e3_calibrated', weights)

        def compact_e3(batch):
            return fusion.predict(batch, 'compact_calibrated', weights)

        def cascade_e3(batch):
            return wider.serve(batch, 'max_full', e3_cutoff)

        def route_e3(batch):
            ids, stats = summary_inputs(registry, batch)
            low = wider.low(ids, stats)
            features = wider.input_features(batch, low.numpy(), ids, stats)
            return wider.raw_gains(features).max(1) > e3_cutoff

        compact = restore(SummaryExpert(store.sizes), dense_dir / 'compact.pt', dense['checkpoints']['compact.pt'])
        low_offset, _, low_scale = torch.tensor(dense['calibration']['compact_calibrated'])
        dense_offset, dense_scale, _ = torch.tensor(dense['calibration']['e3_calibrated'])

        def native_policy(model, router, offset, scale, cutoff):
            def heavy(batch, ids=None):
                return native_forward(model, store.rich(batch, ids)) * scale + offset

            def decide(batch):
                ids, stats = summary_inputs(registry, batch)
                stats = torch.from_numpy(stats)
                low = compact(torch.from_numpy(ids), stats) * low_scale + low_offset
                flags = torch.from_numpy(ids != np.array(store.sizes) - [1, 0]).to(stats.dtype)
                features = torch.cat((low, flags, stats), dim=1)
                return ids, low, choose_history(batch, router(features).amax(1), cutoff)

            def light(batch):
                ids, stats = summary_inputs(registry, batch)
                return compact(torch.from_numpy(ids), torch.from_numpy(stats)) * low_scale + low_offset

            def cascade(batch):
                ids, low, chosen = decide(batch)
                if chosen.any():
                    low[chosen] = heavy(batch[chosen], ids[chosen])
                return low

            return heavy, cascade, lambda batch: decide(batch)[2], light

        e3_points = [e3['scores'][name] for name in ('always_heavy', 'wider_shared_0.40')]
        e3_expected = [point['macro_bce'] for point in e3_points]
        families = [('E3', always_e3, cascade_e3, route_e3, compact_e3, e3_expected, e3_points[1]['e3_fraction'])]
        for family, directory, is_dense, model_name, router_name, offset, scale, cutoff in (
            ('dense', dense_dir, True, 'native_mmoe.pt', 'router.pt', dense_offset, dense_scale, dense['cutoff']),
            ('sparse', sparse_dir, False, 'native_sparse.pt', 'sparse_router.pt',
             torch.tensor(sparse['sparse_offset']), torch.tensor(sparse['sparse_scale']), sparse['sparse_cutoff']),
        ):
            model = restore(NativeMMoE(store, dense=is_dense, early=False, prevalence=prevalence),
                            directory / model_name, dense['checkpoints'].get(model_name))
            router = restore(nn.Sequential(nn.Linear(13, 42), nn.ReLU(), nn.Linear(42, 3)),
                             directory / router_name, dense['checkpoints'].get(router_name))
            expected = [float(native_scores[seed, f'{mode}_{family}']['macro_bce']) for mode in ('always', 'cascade')]
            rate = float(native_scores[seed, f'cascade_{family}']['history_rate'])
            families.append((family, *native_policy(model, router, offset, scale, cutoff), expected, rate))

        policies = {}
        per_day = {}
        for family, heavy, cascade, route, light, expected, rate in families:
            np.testing.assert_allclose([score(heavy, old_raw, old_labels).mean(),
                                        score(cascade, old_raw, old_labels).mean()], expected, atol=1e-8, rtol=0)
            np.testing.assert_equal(np.concatenate([route(batch) for batch in pieces(old_raw)]).mean(), rate)
            if quality is not None:
                quality.score(seed, family, heavy, cascade, route, light, pieces)
                if family == 'E3':
                    quality.compact_timing(seed, light, time_policies, TIMING)
                continue
            for mode, forward in (('always', heavy), ('cascade', cascade)):
                name = f'{family}_{mode}'
                policies[name] = forward
                per_day[name] = {}
                for day in days:
                    raw, labels = data[day]
                    rates = np.concatenate([route(batch) for batch in pieces(raw)]) if mode == 'cascade' else np.ones(len(raw))
                    per_day[name][day] = (score(forward, raw, labels), rates)
        print(f'Seed {seed}: reproduced May BCE and call rates for all six policies.', flush=True)
        if quality is not None:
            continue

        for window, (raw, _) in data.items():
            timings = time_policies(raw, policies, seed, TIMING)
            for name in policies:
                if window == 'pooled':
                    losses, routed = (np.concatenate(arrays) for arrays in zip(*per_day[name].values(), strict=True))
                else:
                    losses, routed = per_day[name][window]
                rows.append(dict(window=window, partial_day=window == '2023-06-10',
                                 seed=seed, policy=name, requests=len(raw),
                                 macro_bce=float(losses.mean()), history_rate=float(routed.mean()),
                                 **{f'bce_{task}': float(value) for task, value in zip(TASKS, losses.mean(0), strict=True)},
                                 **timings[name]))
            print(f'Seed {seed}: timed six policies on {window}.', flush=True)
        write_csv(args.output / 'per_seed.csv', rows)

    if quality is not None:
        from bootstrap_bce import bootstrap

        quality.finish(hashes, write_csv, bootstrap)
        return
    summary = []
    for window in data:
        for name in policies:
            selected = [row for row in rows if row['window'] == window and row['policy'] == name]
            summary.append(dict(window=window, partial_day=window == '2023-06-10',
                                policy=name, requests=selected[0]['requests'],
                                **{key: float(np.mean([row[key] for row in selected]))
                                   for key in ('macro_bce', 'history_rate', *(f'bce_{task}' for task in TASKS))},
                                **{key: median(row[key] for row in selected) for key in FIELDS}))
    write_csv(args.output / 'summary.csv', summary)
    metadata = dict(dates=days, timezone='Asia/Shanghai', sample_seed=SAMPLE_SEED, source=str(args.recommendations),
                    require_overlap=args.require_overlap, same_release=args.same_release,
                    partial_days=['2023-06-10'] if '2023-06-10' in days else [],
                    history_store_cutoff_ms=manifest['history_cutoff_ms'], sample=audit, id_crosswalk=id_audit, checkpoints=hashes,
                    time_trials=TIMING, threads=torch.get_num_threads(), torch=torch.__version__, platform=platform.platform())
    (args.output / 'report.json').write_text(json.dumps(metadata, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('repo', 'recommendations', 'cohorts', 'exp013-run', 'exp015', 'exp016-run', 'exp017',
                 'exp017-run', 'output'):
        parser.add_argument(f'--{name}', required=True, type=lambda value: Path(value).resolve())
    parser.add_argument('--require-overlap', action='store_true',
                        help='Keep requests with both IDs mapped to the original history or training data.')
    parser.add_argument('--june-days', type=int, default=2, choices=range(1, 11))
    parser.add_argument('--same-release', action='store_true',
                        help='Use the original IDs when fitting and benchmark use the same source CSV.')
    parser.add_argument('--quality-reference', type=Path,
                        help='Replay an existing benchmark for BCE intervals, guardrails, and random controls.')
    args = parser.parse_args()
    if args.same_release and args.require_overlap:
        parser.error('--require-overlap is for the cross-release comparison.')
    torch.set_num_threads(4)
    with threadpool_limits(limits=4), torch.inference_mode():
        run(args)
