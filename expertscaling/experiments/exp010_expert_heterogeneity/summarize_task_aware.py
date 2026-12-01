"""Export seed-averaged results from the task-aware upgrade benchmark."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean, median


def main(path):
    report = json.loads(path.read_text())
    groups = defaultdict(list)
    for run in report['rows']:
        for point in run['points']:
            groups[run['cohort'], point['key']].append(point)
    rows = []
    for (cohort, key), group in groups.items():
        assert len(group) == 3
        first = group[0]
        row = dict(cohort=cohort, key=key, policy=first['policy'], group=first['group'],
                   target_budget=first.get('target_budget'), e3_fraction=mean(p['e3_fraction'] for p in group),
                   macro_bce=mean(p['macro_bce'] for p in group), like_ap=mean(p['like_ap'] for p in group),
                   seeds_passing_both_like_guardrails=sum(p['like_guardrails_pass'] for p in group))
        for task in ('is_click', 'is_like', 'long_view'):
            row[f'{task}_bce'] = mean(p['task_bce'][task] for p in group)
            row[f'{task}_replacement_fraction'] = (
                mean(p['task_replacement_fraction'][task] for p in group) if 'task_replacement_fraction' in first else None
            )
        for metric in ('beneficial_request_precision', 'beneficial_task_precision'):
            values = [p[metric] for p in group if p.get(metric) is not None]
            row[metric] = mean(values) if values else None
        for count in (1, 2, 3):
            row[f'fraction_of_e3_calls_with_{count}_replacements'] = (
                mean(p['request_counts_by_tasks'][count] / p['e3_calls'] for p in group if p['e3_calls'])
                if 'request_counts_by_tasks' in first and any(p['e3_calls'] for p in group) else None
            )
        for size in ('1', '1024'):
            for stat in ('p50', 'p95'):
                row[f'batch{size}_{stat}_ms'] = median(p['timing_us'][size][f'{stat}_us'] for p in group) / 1000
        rows.append(row)
    out = path.with_suffix('.csv')
    with out.open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('results', type=Path)
    main(parser.parse_args().results)
