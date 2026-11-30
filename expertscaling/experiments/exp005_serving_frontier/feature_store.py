import numpy as np
import pandas as pd
import torch


def lookup(keys, values):
    positions = np.searchsorted(keys, values)
    covered = (positions < len(keys)) & (keys[np.minimum(positions, len(keys) - 1)] == values)
    return np.where(covered, positions, len(keys))


class FrozenStore:
    def __init__(self, source, user_keys, video_keys, cutoff, collector):
        self.train_users = user_keys.to_numpy()
        self.train_videos = video_keys.to_numpy()
        self.history_users = np.sort(source.user_id.unique())
        self.history_videos = np.sort(source.video_id.unique())
        self.cutoff = cutoff
        self.times = np.r_[0, source.time_ms.to_numpy()]
        self.events = np.zeros((len(self.history_users) + 1, 40), dtype=np.int32)
        for entity, positions in source.groupby('user_id', sort=False).indices.items():
            last = positions[-40:] + 1
            self.events[np.searchsorted(self.history_users, entity), -len(last):] = last
        outcome_cutoff = cutoff - collector.EMBARGO_MS
        self.user_stats = self.statistics(source, self.history_users, 'user_id', outcome_cutoff, collector)
        self.video_stats = self.statistics(source, self.history_videos, 'video_id', outcome_cutoff, collector)
        watch = source.play_time_ms.fillna(0).clip(lower=0) / source.duration_ms.fillna(0).clip(lower=1)
        available = source.time_ms.to_numpy() < outcome_cutoff
        outcomes = np.column_stack((source[list(collector.TASKS)], watch.clip(upper=2) / 2))
        signals = np.column_stack((outcomes * available[:, None], available))
        self.signals = torch.from_numpy(np.vstack((np.zeros(5), signals)).astype(np.float32))
        self.event_videos = torch.from_numpy(np.r_[0, video_keys.get_indexer(source.video_id) + 2])
        self.sizes = len(user_keys) + 1, len(video_keys)

    def statistics(self, source, keys, name, outcome_cutoff, collector):
        targets = pd.DataFrame({name: keys, 'time_ms': self.cutoff})
        values = collector.past_statistics(source, targets, name, outcome_cutoff)
        return np.vstack((values, np.array([0, 0.4, 0.02, 0.3], dtype=np.float32)))

    def ids(self, raw):
        return np.column_stack((lookup(self.train_users, raw[:, 0]), lookup(self.train_videos, raw[:, 1])))

    def rich(self, raw, encoded=None):
        if encoded is None:
            encoded = self.ids(raw)
        if np.any(raw[:, 2] <= self.cutoff):
            raise ValueError('Serving records must be after the frozen feature cutoff.')
        user = lookup(self.history_users, raw[:, 0])
        video = lookup(self.history_videos, raw[:, 1])
        rows = self.events[user]
        ages = np.where(rows > 0, (raw[:, 2, None] - self.times[rows]) / 60000, 0)
        features = np.empty((len(raw), 90), dtype=np.float32)
        features[:, 0] = encoded[:, 0]
        features[:, 1] = np.where(encoded[:, 1] == len(self.train_videos), -1, encoded[:, 1])
        features[:, 2:6], features[:, 6:10] = self.user_stats[user], self.video_stats[video]
        features[:, 10:50], features[:, 50:] = rows, ages
        return torch.from_numpy(features)
