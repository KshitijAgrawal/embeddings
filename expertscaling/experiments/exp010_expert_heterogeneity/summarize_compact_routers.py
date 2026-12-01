"""Export mean quality, matched upgrade precision, and CPU overhead."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean, median


def write_csv(path, rows):
    with path.open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def timing(rows, batch, percentile):
    return median(row['timing_us'][batch][percentile + '_us'] for row in rows) / 1000


def aggregate(results):
    policies, overhead = defaultdict(list), defaultdict(list)
    for record in results['rows']:
        cohort = record['cohort']
        for point in record['points']:
            policies[cohort, point['key']].append(point)
        for size, stages in record['overhead'].items():
            for source, measures in stages.items():
                for name, latency in measures.items():
                    overhead[cohort, size, source, name].append(latency)
    rows = []
    for (cohort, key), points in policies.items():
        assert len(points) == 3
        point = points[0]
        row = dict(cohort=cohort, key=key, policy=point['policy'], mode=point['mode'], budget=point['budget'])
        for metric in ('coverage', 'macro_bce', 'like_ap', 'beneficial_precision', 'harmful_fraction',
                       'helpful_recall', 'population_beneficial_fraction', 'mean_gain_per_call',
                       'mean_gain_when_helpful', 'mean_loss_when_harmful', 'oracle_recovery'):
            valid = [p[metric] for p in points if p.get(metric) is not None]
            row[metric] = mean(valid) if valid else None
        for task in ('is_click', 'is_like', 'long_view'):
            row[f'{task}_bce'] = mean(p['task_bce'][task] for p in points)
            row[f'{task}_precision'] = mean(p['task_precision'][task] for p in points) if 'task_precision' in point else None
        for batch in ('1', '1024'):
            for percentile in ('p50', 'p95'):
                row[f'batch{batch}_{percentile}_ms'] = timing(points, batch, percentile) if 'timing_us' in point else None
        row['seeds_passing_both_like_guardrails'] = sum(p['like_guardrails_pass'] for p in points)
        rows.append(row)
    stages = []
    for (cohort, size, source, name), measures in overhead.items():
        assert len(measures) == 3
        paired = overhead[cohort, size, 'raw_stages_us', 'compact_only']
        extra = None
        if name.startswith('compact_plus'):
            extra = median(m['p50_us'] - base['p50_us'] for m, base in zip(measures, paired, strict=True)) / 1000
        stages.append(dict(cohort=cohort, batch_size=int(size), source=source, stage=name,
                           p50_ms=median(p['p50_us'] for p in measures) / 1000,
                           p95_ms=median(p['p95_us'] for p in measures) / 1000,
                           median_seed_p50_difference_vs_compact_ms=extra))
    return rows, stages


def main(path):
    rows, stages = aggregate(json.loads(path.read_text()))
    write_csv(path.parent / 'compact_router_followup.csv', rows)
    write_csv(path.parent / 'compact_router_overhead.csv', stages)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('results', type=Path)
    main(parser.parse_args().results)
