"""Build fixed, chronological recommendation cohorts from KuaiSAR-small."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from audit_data import read_chunks


TASKS = ('is_click', 'is_like', 'long_view')
KEYS = ('user_id', 'video_id', 'time_ms')
# Each boundary is in the Beijing timezone used by the data documentation.
WINDOWS = {
    'history': ('2023-05-22', '2023-05-24', None),
    'model_train': ('2023-05-24', '2023-05-27', 120_000),
    'model_validation': ('2023-05-27', '2023-05-27 12:00', 20_000),
    'calibration': ('2023-05-27 12:00', '2023-05-28', 20_000),
    'router_train': ('2023-05-28', '2023-05-29', 30_000),
    'router_validation': ('2023-05-29', '2023-05-30', 30_000),
    'test': ('2023-05-30', '2023-06-01', 60_000),
}
EMBARGO_MS = 30 * 60 * 1000


def boundary(text):
    return pd.Timestamp(text, tz='Asia/Shanghai').value // 1_000_000


def prepare(path, output):
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise ValueError('Choose a new or empty cohort directory.')
    rng = np.random.default_rng(13042)
    limits = {name: (boundary(start), boundary(end), cap) for name, (start, end, cap) in WINDOWS.items()}
    candidates = {name: [] for name in WINDOWS}
    available = dict.fromkeys(WINDOWS, 0)
    for chunk in read_chunks(path):
        valid = (np.isfinite(chunk.timestamp) & chunk.user_id.notna() & chunk.item_id.notna()
                 & chunk.click.isin((0, 1)) & chunk.like.isin((0, 1))
                 & np.isfinite(chunk.playing_time) & (chunk.playing_time >= 0))
        chunk = chunk.loc[valid].rename(columns=dict(item_id='video_id', timestamp='time_ms',
                                                    click='is_click', like='is_like', playing_time='play_time_ms'))
        chunk['event_id'] = chunk.index.to_numpy(dtype=np.int64)
        chunk['time_ms'] = chunk.time_ms.astype('int64')
        # Playback time is available even on rows whose video duration is zero.
        chunk['long_view'] = (chunk.play_time_ms >= 18_000).astype('int8')
        chunk['priority'] = rng.random(len(chunk))
        for name, (start, end, cap) in limits.items():
            # The router and model receive outcome labels only before the embargo ends.
            stop = end if name in ('history', 'test') else end - EMBARGO_MS
            selected = chunk.loc[chunk.time_ms.ge(start) & chunk.time_ms.lt(stop)]
            available[name] += len(selected)
            if cap is None:
                candidates[name].append(selected)
            elif not selected.empty:
                pool = pd.concat([*candidates[name], selected.nsmallest(cap, 'priority')])
                candidates[name] = [pool.nsmallest(cap, 'priority')]

    manifest = dict(source_bytes=path.stat().st_size, selection_seed=13042,
                    long_view='playing_time >= 18000 milliseconds', embargo_ms=EMBARGO_MS,
                    history_cutoff_ms=limits['history'][1], splits={})
    previous_end = None
    for name, (start, end, cap) in limits.items():
        if not candidates[name] or (cap and available[name] < cap):
            raise ValueError(f'Insufficient eligible examples for {name}: {available[name]}')
        rows = pd.concat(candidates[name]).drop(columns='priority').sort_values(['time_ms', 'event_id'])
        first, last = int(rows.time_ms.iloc[0]), int(rows.time_ms.iloc[-1])
        if first < start or last >= end or (previous_end is not None and first <= previous_end):
            raise ValueError(f'Split dates overlap at {name}.')
        previous_end = last
        with (output / f'{name}.npz').open('wb') as handle:
            np.savez_compressed(handle, raw=rows[list(KEYS)].to_numpy(dtype=np.int64),
                                labels=rows[list(TASKS)].to_numpy(dtype=np.int8),
                                watch=rows[['play_time_ms', 'duration_ms']].to_numpy(dtype=np.float32),
                                event_id=rows.event_id.to_numpy(dtype=np.int64))
        with (output / f'{name}.npz').open('rb') as handle:
            digest = hashlib.file_digest(handle, 'sha256').hexdigest()
        manifest['splits'][name] = dict(window=WINDOWS[name][:2], available=available[name],
                                        rows=len(rows), first_ms=first, last_ms=last, sha256=digest)
        print(f'{name}: {len(rows):,} of {available[name]:,} eligible rows', flush=True)
    (output / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('recommendations', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    prepare(args.recommendations, args.output)
