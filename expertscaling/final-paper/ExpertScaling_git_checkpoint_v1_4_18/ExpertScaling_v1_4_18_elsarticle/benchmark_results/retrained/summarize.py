"""Validate and format the daily and pooled KuaiSAR v2 benchmark scorecards."""

import argparse
import csv
import json
import math
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo


def read_csv(path):
    with path.open(newline='', encoding='utf-8') as source:
        return list(csv.DictReader(source))


def summarize(folder):
    metadata = json.loads((folder / 'report.json').read_text(encoding='utf-8'))
    rows = read_csv(folder / 'summary.csv')
    seeds = read_csv(folder / 'per_seed.csv')
    days = metadata['dates']
    windows = [*days, 'pooled']
    index = {(row['window'], row['policy']): row for row in rows}
    if len(index) != 6 * len(windows) or len(seeds) != 3 * len(index):
        raise ValueError('The benchmark is missing windows, policies, or seeds.')
    zones = ZoneInfo(metadata['timezone'])
    last = datetime.fromtimestamp(metadata['sample'][days[-1]]['last_eligible_ms'] / 1000, zones)

    lines = [
        '# KuaiSAR v2 frozen June benchmark', '',
        'Each arrow shows always-on → cascade using the same heavy checkpoint. All fitting, calibration, '
        'validation, threshold selection, and internal replay used May data. Three seeds use frozen thresholds.', '',
        f'June 10 is a partial day. The last eligible recommendation was at {last:%H:%M:%S} Beijing time. '
        f'Each day contributes the same sample size, including June 10.', '',
        '| Window | Requests | Fallback | Cascade history | Macro BCE | Single p50 (ms) | Single p95 (ms) | '
        'Batch 1,024 p50 (ms) | Batch 1,024 p95 (ms) |',
        '| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    measures = ('macro_bce', 'batch1_p50_ms', 'batch1_p95_ms', 'batch1024_p50_ms', 'batch1024_p95_ms')

    for window in windows:
        for family, label in (('E3', 'E3'), ('dense', 'Dense MMoE'), ('sparse', 'Sparse MMoE')):
            always, cascade = [index[window, f'{family}_{mode}'] for mode in ('always', 'cascade')]
            if always['requests'] != cascade['requests']:
                raise ValueError('A paired comparison has unequal request counts.')
            if window == 'pooled':
                for mode, row in (('always', always), ('cascade', cascade)):
                    daily = [index[day, f'{family}_{mode}'] for day in days]
                    total = sum(int(item['requests']) for item in daily)
                    pooled = sum(int(item['requests']) * float(item['macro_bce']) for item in daily) / total
                    if total != int(row['requests']) or not math.isclose(pooled, float(row['macro_bce'])):
                        raise ValueError('Pooled BCE does not agree with the daily inputs.')
            display = f'June {int(window[-2:])}' if window != 'pooled' else 'Pooled'
            if window in metadata['partial_days']:
                display += ' (partial)'
            values = [display, f'{int(always["requests"]):,}', label, f'{float(cascade["history_rate"]):.2%}']
            for metric in measures:
                digits = 5 if metric == 'macro_bce' else 3
                values.append(f'{float(always[metric]):.{digits}f} → {float(cascade[metric]):.{digits}f}')
            lines.append('| ' + ' | '.join(values) + ' |')

    lines.extend(('', 'BCE and history rates average across seeds. Latencies are the median of the seed-level '
                  'percentiles. Pooled latency was timed on pooled inputs. The [protocol](README.md) describes the dates and sampling. '
                  'The [per-seed CSV](per_seed.csv) includes per-task BCE and the raw seed-level percentiles.', ''))
    (folder / 'RESULTS.md').write_text('\n'.join(lines), encoding='utf-8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    summarize(parser.parse_args().folder)
