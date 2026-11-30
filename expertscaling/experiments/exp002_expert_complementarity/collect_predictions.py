import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml


sys.path.insert(0, str(Path(__file__).resolve().parent / 'baseline'))
from features import EMBARGO_MS, TASKS, fingerprint, past_statistics
from run_benchmark import create_model, predict


def read_events(path, outcomes=False):
    columns = ['user_id', 'video_id', 'time_ms', *TASKS]
    feedback = ['play_time_ms', 'duration_ms'] if outcomes else []
    events = pd.read_csv(path, usecols=columns + feedback).dropna(subset=columns)
    return events.loc[events[list(TASKS)].isin((0, 1)).all(axis=1)]


def reconstruct_source(events, seed, config, baseline_report):
    sample = events.sample(n=config['early_sample_rows'], random_state=seed).sort_values('time_ms', kind='stable')
    train_end = int(len(sample) * 0.7)
    cutoff = int(sample.iloc[train_end].time_ms)
    eligible = events[(events.time_ms < cutoff) & ~events.index.isin(sample.index)]
    extra = eligible.sample(n=config['extra_training_rows'], random_state=seed)
    training = pd.concat([sample.iloc[:train_end], extra]).sort_values('time_ms', kind='stable')
    source = events.loc[events.time_ms < cutoff].sort_values('time_ms', kind='stable')
    audit = baseline_report['history_audit']
    if (cutoff != audit['validation_start_ms'] or len(training) != config['expert_training_rows']
            or fingerprint(training) != audit['training_fingerprint']
            or fingerprint(sample.iloc[train_end:]) != audit['heldout_fingerprint']
            or len(source) != audit['history_source_rows'] or source.time_ms.max() != audit['history_source_max_ms']):
        raise ValueError(f'Expert training fingerprint or history source mismatch for seed {seed}.')
    return source, pd.Index(training.user_id.unique()).sort_values(), pd.Index(training.video_id.unique()).sort_values(), cutoff


def prepare_later(source, user_keys, video_keys, cutoff, targets):
    times = source.time_ms.to_numpy()
    target_times = targets.time_ms.to_numpy()
    if times.max() >= cutoff or cutoff >= target_times.min():
        raise ValueError('Expected frozen source before every later target.')
    user_index = user_keys.get_indexer(targets.user_id)
    video_index = video_keys.get_indexer(targets.video_id)
    users = np.where(user_index < 0, len(user_keys), user_index)
    videos = np.where(video_index < 0, len(video_keys), video_index)
    basic = torch.from_numpy(np.column_stack((users, videos)))
    id_known = np.column_stack((user_index >= 0, video_index >= 0))
    outcome_cutoff = cutoff - EMBARGO_MS
    statistics = [past_statistics(source, targets, entity, outcome_cutoff) for entity in ('user_id', 'video_id')]
    rows = np.zeros((len(targets), 40), dtype=np.int32)
    ages = np.zeros_like(rows, dtype=np.float32)
    groups = source.groupby('user_id', sort=False).indices
    offsets = np.arange(40, 0, -1)
    for user_id, positions in targets.groupby('user_id', sort=False).indices.items():
        known = groups.get(user_id)
        if known is None:
            continue
        indices = np.searchsorted(times[known], target_times[positions], side='left')[:, None] - offsets
        history = known[indices.clip(min=0)]
        rows[positions] = np.where(indices >= 0, history + 1, 0)
        ages[positions] = np.where(indices >= 0, (target_times[positions, None] - times[history]) / 60000, 0)
    rich = torch.from_numpy(np.column_stack((users, video_index, *statistics, rows, ages)).astype(np.float32))
    event_videos = torch.from_numpy(np.r_[0, video_keys.get_indexer(source.video_id) + 2])
    watch = source.play_time_ms.fillna(0).clip(lower=0) / source.duration_ms.fillna(0).clip(lower=1)
    signals = np.column_stack((source[list(TASKS)], watch.clip(upper=2) / 2))
    available = times < outcome_cutoff
    signals = np.column_stack((signals * available[:, None], available))
    signals = torch.from_numpy(np.vstack((np.zeros(5), signals)).astype(np.float32))
    return basic, rich, (len(user_keys) + 1, len(video_keys)), event_videos, signals, id_known, statistics


def assign_roles(targets, config):
    times = targets.time_ms.to_numpy()
    training_end = times[int(len(times) * config['late_train_fraction'])]
    validation_end = times[int(len(times) * config['late_validation_end_fraction'])]
    roles = np.where(times < training_end, 'controller_train',
                     np.where(times < validation_end, 'controller_validation', 'final_test'))
    return roles


def main(args):
    torch.set_num_threads(4)
    config = yaml.safe_load(args.config.read_text())
    early = read_events(args.early, outcomes=True)
    later_log = read_events(args.late)
    early_max = int(early.time_ms.max())
    late = later_log.loc[later_log.time_ms > early_max].sort_values('time_ms', kind='stable')
    if late.empty:
        raise ValueError('No eligible later targets strictly after the early log.')
    roles = assign_roles(late, config)
    manifest = dict(early_max_ms=early_max, excluded_later_rows_at_or_before_early_max=len(later_log) - len(late),
                    later_fingerprint=fingerprint(late),
                    roles={}, seeds={})
    for role in ('controller_train', 'controller_validation', 'final_test'):
        times = late.time_ms.to_numpy()[roles == role]
        manifest['roles'][role] = dict(rows=len(times), first_ms=int(times.min()), last_ms=int(times.max()))

    args.output.mkdir(parents=True, exist_ok=True)
    matrices = args.output / 'aligned_predictions.csv.gz'
    for seed in config['seeds']:
        report = json.loads((args.baseline_results / f'seed{seed}.json').read_text())
        source, user_keys, video_keys, cutoff = reconstruct_source(early, seed, config, report)
        basic, rich, sizes, videos, signals, known, statistics = prepare_later(source, user_keys, video_keys, cutoff, late)
        frame = late[['user_id', 'video_id', 'time_ms', *TASKS]].copy()
        frame.insert(0, 'example_id', late.index.to_numpy())
        frame.insert(0, 'seed', seed)
        frame['role'] = roles
        frame['known_user'], frame['known_video'] = known.T.astype(np.int8)
        frame['user_prior_log_count'], frame['video_prior_log_count'] = statistics[0][:, 0], statistics[1][:, 0]
        info = dict(history_audit=report['history_audit'], experts={})
        for expert, kind in config['experts'].items():
            model, features = create_model(kind, basic, rich, sizes, videos, signals)
            checkpoint = args.checkpoints / f'seed{seed}' / f'{kind}.pt'
            model.load_state_dict(torch.load(checkpoint, weights_only=True, map_location='cpu'))
            timing = report['models'][kind]
            if sum(parameter.numel() for parameter in model.parameters()) != timing['parameters']:
                raise ValueError('Checkpoint model parameter count differs from the baseline report.')
            digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
            checkpoint_id = f'{expert}-seed{seed}-{digest[:12]}'
            logits = predict(model, features)
            probs = logits.sigmoid()
            for index, task in enumerate(TASKS):
                frame[f'{expert}_{task}_logit'] = logits[:, index].numpy()
                frame[f'{expert}_{task}_probability'] = probs[:, index].numpy()
            frame[f'{expert}_checkpoint'] = checkpoint_id
            info['experts'][expert] = dict(architecture=kind, checkpoint_id=checkpoint_id, sha256=digest,
                                          forward_us_per_example=timing['cpu_ms_per_batch'] * 1000 / timing['inference_batch_size'])
        manifest['seeds'][seed] = info
        first = seed == config['seeds'][0]
        frame.to_csv(matrices, mode='w' if first else 'a', header=first, index=False,
                     float_format='%.9g', compression={'method': 'gzip', 'compresslevel': 3, 'mtime': 0})
        print(f'Seed {seed}: wrote {len(frame):,} aligned out-of-sample interactions.', flush=True)
    (args.output / 'prediction_manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Score a disjoint later KuaiRand log with matched 420k checkpoints.')
    parser.add_argument('--early', type=Path, required=True)
    parser.add_argument('--late', type=Path, required=True)
    parser.add_argument('--checkpoints', type=Path, required=True)
    parser.add_argument('--baseline-results', type=Path, required=True)
    parser.add_argument('--config', type=Path, default=Path('configs/experiment.yaml'))
    parser.add_argument('--output', type=Path, default=Path('results'))
    main(parser.parse_args())
