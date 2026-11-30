import hashlib

import numpy as np
import pandas as pd
import torch


TASKS = ('is_click', 'is_like', 'long_view')
EMBARGO_MS = 30 * 60 * 1000


def fingerprint(rows):
    hashes = pd.util.hash_pandas_object(rows[['user_id', 'video_id', 'time_ms', *TASKS]])
    return hashlib.sha256(hashes.to_numpy().tobytes()).hexdigest()


def past_statistics(events, targets, entity, cutoff):
    statistics = np.zeros((len(targets), 4), dtype=np.float32)
    statistics[:, 1:] = [0.4, 0.02, 0.3]
    times = events.time_ms.to_numpy()
    limits = np.minimum(targets.time_ms.to_numpy() - EMBARGO_MS, cutoff)
    outcomes = events[list(TASKS)].to_numpy(dtype=np.int32)
    groups = events.groupby(entity, sort=False).indices
    for entity_id, positions in targets.groupby(entity, sort=False).indices.items():
        source = groups.get(entity_id)
        if source is None:
            continue
        eligible = np.searchsorted(times[source], limits[positions], side='left')
        cumulative = np.vstack((np.zeros(3), outcomes[source].cumsum(axis=0)))
        statistics[positions, 0] = np.log1p(eligible) / 8
        statistics[positions, 1:] = (cumulative[eligible] + [4, 0.2, 3]) / (eligible[:, None] + 10)
    return statistics


def prepare(path, seed, sampled_rows, extra_train):
    columns = ['user_id', 'video_id', 'time_ms', 'play_time_ms', 'duration_ms', *TASKS]
    events = pd.read_csv(path, usecols=columns).dropna(subset=['user_id', 'video_id', 'time_ms', *TASKS])
    for task in TASKS:
        events = events[events[task].isin((0, 1))]
    sample = events.sample(n=sampled_rows, random_state=seed).sort_values('time_ms', kind='stable')
    train_end, val_end = int(len(sample) * 0.7), int(len(sample) * 0.85)
    validation_start = int(sample.iloc[train_end].time_ms)
    test_start = int(sample.iloc[val_end].time_ms)
    if sample.iloc[train_end - 1].time_ms >= validation_start or sample.iloc[val_end - 1].time_ms >= test_start:
        raise ValueError('Expected strict temporal separation at both split boundaries.')
    earlier = events[(events.time_ms < validation_start) & ~events.index.isin(sample.index)]
    extra = earlier.sample(n=extra_train, random_state=seed)
    training = pd.concat([sample.iloc[:train_end], extra]).sort_values('time_ms', kind='stable')
    targets = pd.concat([training, sample.iloc[train_end:]])
    heldout = targets.iloc[len(training):]
    train_end += len(extra)
    val_end += len(extra)
    if not training.index.intersection(heldout.index).empty:
        raise ValueError('Training and holdout targets overlap.')
    events = events.loc[events.time_ms < validation_start].sort_values('time_ms', kind='stable')
    overlap = len(events.index.intersection(heldout.index))
    if events.empty or overlap:
        raise ValueError('Expected a nonempty history source disjoint from the holdout.')
    outcome_cutoff = validation_start - EMBARGO_MS
    audit = dict(protocol='frozen', validation_start_ms=validation_start, test_start_ms=test_start,
                 history_source_max_ms=int(events.time_ms.max()), history_source_rows=len(events),
                 heldout_source_overlap=overlap, heldout_fingerprint=fingerprint(heldout),
                 history_outcome_cutoff_ms=outcome_cutoff, training_fingerprint=fingerprint(training))

    user_keys = pd.Index(training.user_id.unique()).sort_values()
    video_keys = pd.Index(training.video_id.unique()).sort_values()
    user_ids = user_keys.get_indexer(targets.user_id)
    video_ids = video_keys.get_indexer(targets.video_id)
    user_ids = np.where(user_ids < 0, len(user_keys), user_ids)
    event_video_ids = np.r_[0, video_keys.get_indexer(events.video_id) + 2]
    stats = [past_statistics(events, targets, entity, outcome_cutoff) for entity in ('user_id', 'video_id')]

    source_times = events.time_ms.to_numpy()
    target_times = targets.time_ms.to_numpy()
    history_rows = np.zeros((len(targets), 40), dtype=np.int32)
    ages = np.zeros_like(history_rows, dtype=np.float32)
    groups = events.groupby('user_id', sort=False).indices
    offsets = np.arange(40, 0, -1)
    for user_id, positions in targets.groupby('user_id', sort=False).indices.items():
        source = groups.get(user_id)
        if source is None:
            continue
        indices = np.searchsorted(source_times[source], target_times[positions], side='left')[:, None] - offsets
        history = source[indices.clip(min=0)]
        history_rows[positions] = np.where(indices >= 0, history + 1, 0)
        ages[positions] = np.where(indices >= 0, (target_times[positions, None] - source_times[history]) / 60000, 0)

    watch = events.play_time_ms.fillna(0).clip(lower=0) / events.duration_ms.fillna(0).clip(lower=1)
    event_signals = np.column_stack([events[list(TASKS)].to_numpy(), watch.clip(upper=2) / 2])
    available = source_times < outcome_cutoff
    event_signals = np.column_stack((event_signals * available[:, None], available))
    signals = torch.from_numpy(np.vstack([np.zeros(5), event_signals]).astype(np.float32))
    rich = np.empty((len(targets), 90), dtype=np.float32)
    rich[:, :2] = np.column_stack((user_ids, video_ids))
    rich[:, 2:10] = np.column_stack(stats)
    rich[:, 10:50] = history_rows
    rich[:, 50:] = ages
    basic = np.column_stack((user_ids, np.where(video_ids < 0, len(video_keys), video_ids),
                             event_video_ids[history_rows[:, -20:]]))
    return (torch.from_numpy(basic), torch.from_numpy(rich),
            torch.from_numpy(targets[list(TASKS)].to_numpy(dtype=np.float32)),
            (train_end, val_end), (len(user_keys) + 1, len(video_keys)),
            torch.from_numpy(event_video_ids), signals, audit)
