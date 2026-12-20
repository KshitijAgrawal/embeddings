"""Audit a KuaiSAR recommendation export before model development."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


FIELDS = ['user_id', 'item_id', 'timestamp', 'click', 'like', 'duration_ms', 'playing_time']
TEST_DAYS = ('2023-05-30', '2023-05-31')


def read_chunks(path):
    return pd.read_csv(path, usecols=FIELDS, chunksize=250_000)


def audit(path):
    daily = []
    time_bounds = []
    for chunk in read_chunks(path):
        timestamp = pd.to_datetime(chunk.timestamp, unit='ms', utc=True, errors='coerce')
        day = timestamp.dt.tz_convert('Asia/Shanghai').dt.strftime('%Y-%m-%d')
        valid = (timestamp.notna() & chunk.user_id.notna() & chunk.item_id.notna()
                 & chunk.click.isin((0, 1)) & chunk.like.isin((0, 1)))
        valid_duration = np.isfinite(chunk.duration_ms) & (chunk.duration_ms > 0)
        valid_play = np.isfinite(chunk.playing_time) & (chunk.playing_time >= 0)
        selected = valid & valid_duration & valid_play
        local_start, local_end = timestamp.min(), timestamp.max()
        time_bounds.append((local_start, local_end))
        daily.append(pd.DataFrame(dict(day=day.fillna('invalid_timestamp'), rows=1, valid=valid,
                                       valid_duration=valid_duration, valid_play=valid_play,
                                       usable_watch_ratio=selected)).groupby('day').sum())
    days = pd.concat(daily).groupby(level=0).sum()
    missing = set(TEST_DAYS).difference(days.index)
    if missing:
        raise ValueError(f'Expected KuaiSAR-small test dates, missing {sorted(missing)}.')
    start = min(pair[0] for pair in time_bounds if pd.notna(pair[0])).tz_convert('Asia/Shanghai')
    end = max(pair[1] for pair in time_bounds if pd.notna(pair[1])).tz_convert('Asia/Shanghai')
    return dict(bytes=path.stat().st_size, first_local_timestamp=start.isoformat(),
                last_local_timestamp=end.isoformat(), totals=days.sum().to_dict(),
                daily={day: dict(values, role='test' if day in TEST_DAYS else 'development')
                       for day, values in days.to_dict(orient='index').items()})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('recommendations', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    result = audit(args.recommendations)
    args.output.write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
