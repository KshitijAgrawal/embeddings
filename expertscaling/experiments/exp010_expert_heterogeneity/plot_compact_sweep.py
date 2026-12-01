"""Export the three-seed means and measured quality–latency frontiers."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean, median

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


SERIES = {
    'macro_full': ('Macro rank · all E3 scores', '#176b87', 'o'),
    'like_full': ('Like rank · all E3 scores', '#9a4b26', 's'),
    'like_only': ('Like rank · E3 like score only', '#387553', '^'),
    'random_full': ('Random · all E3 scores', '#767676', 'x'),
    'random_only': ('Random · E3 like score only', '#9b7b90', '+'),
}
REFERENCES = {
    'compact_calibrated': ('Calibrated Compact', '#222222', 'o'),
    'e3_calibrated': ('Calibrated E3', '#574681', 'D'),
    'e3_compact_fusion': ('Static fusion', '#574681', '*'),
}


def aggregate(report):
    buckets = defaultdict(list)
    for record in report['rows']:
        for point in record['points']:
            buckets[record['cohort'], point['key']].append(point)
    rows = []
    for (cohort, key), points in buckets.items():
        assert len(points) == 3
        point = points[0]
        row = dict(cohort=cohort, key=key, policy=point['policy'] if point['mode'] != 'live' else 'validation_selected',
                   mode=point['mode'], budget=mean(p['budget'] for p in points),
                   e3_fraction=mean(p['e3_fraction'] for p in points),
                   macro_bce=mean(p['macro_bce'] for p in points),
                   click_bce=mean(p['task_bce']['is_click'] for p in points),
                   like_bce=mean(p['task_bce']['is_like'] for p in points),
                   long_view_bce=mean(p['task_bce']['long_view'] for p in points),
                   like_ap=mean(p['like_ap'] for p in points),
                   seed_like_guard_passes=sum(p['like_guardrails_pass'] for p in points))
        recovery = [p['oracle_gain_recovered'] for p in points if p.get('oracle_gain_recovered') is not None]
        row['oracle_gain_recovered'] = mean(recovery) if recovery else None
        for batch in ('1', '1024'):
            for percentile in ('p50', 'p95'):
                row[f'batch{batch}_{percentile}_ms'] = median(
                    p['timing_us'][batch][f'{percentile}_us'] for p in points) / 1000 if 'timing_us' in point else None
        rows.append(row)
    for row in rows:
        compact = next(p for p in rows if p['cohort'] == row['cohort'] and p['key'] == 'compact_calibrated')
        e3 = next(p for p in rows if p['cohort'] == row['cohort'] and p['key'] == 'e3_calibrated')
        row['like_guardrails_pass_on_mean'] = (row['like_bce'] <= e3['like_bce'] + .001
                                               and row['like_ap'] >= e3['like_ap'] - .005)
        row['macro_bce_gain_vs_compact'] = compact['macro_bce'] - row['macro_bce']
        if row['batch1024_p50_ms'] is None:
            row['added_batch1024_p50_ms_vs_compact'] = row['macro_bce_saved_per_added_ms'] = None
        else:
            added = row['batch1024_p50_ms'] - compact['batch1024_p50_ms']
            row['added_batch1024_p50_ms_vs_compact'] = added
            row['macro_bce_saved_per_added_ms'] = row['macro_bce_gain_vs_compact'] / added if added > 0 else None
        row['previous_budget'] = row['incremental_macro_bce_gain'] = row['incremental_batch1024_p50_ms'] = None
        row['incremental_macro_bce_saved_per_ms'] = None
    for cohort in {row['cohort'] for row in rows}:
        for policy in SERIES:
            points = sorted((row for row in rows if row['cohort'] == cohort and row['policy'] == policy
                             and row['mode'] == 'matched'), key=lambda row: row['budget'])
            previous = next(row for row in rows if row['cohort'] == cohort and row['key'] == 'compact_calibrated')
            for row in points:
                gain = previous['macro_bce'] - row['macro_bce']
                extra = row['batch1024_p50_ms'] - previous['batch1024_p50_ms']
                row.update(previous_budget=previous['budget'], incremental_macro_bce_gain=gain,
                           incremental_batch1024_p50_ms=extra,
                           incremental_macro_bce_saved_per_ms=gain / extra if extra > 0 else None)
                previous = row
    return rows


def plot(rows, folder):
    fig, axes = plt.subplots(2, 2, figsize=(13.2, 8.2), layout='constrained')
    for column, (cohort, title) in enumerate((('standard_reused', 'Reused standard'), ('random_new', 'Reused randomized'))):
        data = [row for row in rows if row['cohort'] == cohort]
        compact = next(p for p in data if p['key'] == 'compact_calibrated')
        e3 = next(p for p in data if p['key'] == 'e3_calibrated')
        for index, metric in enumerate(('macro_bce', 'like_bce')):
            ax = axes[index, column]
            for name, (label, color, marker) in SERIES.items():
                points = [compact, *sorted((r for r in data if r['mode'] == 'matched'
                                            and r['policy'] == name and r['budget'] <= .40), key=lambda row: row['budget'])]
                ax.plot([r['batch1024_p50_ms'] for r in points], [r[metric] for r in points], label=label,
                        color=color, marker=marker, linestyle='--' if name.startswith('random') else '-', alpha=.88)
                if name == 'macro_full' and index == 0:
                    for point in points[1:]:
                        ax.annotate(f"{point['budget']:.0%}", (point['batch1024_p50_ms'], point[metric]),
                                    xytext=(2, 6), textcoords='offset points', color=color, fontsize=8)
            for name, (label, color, marker) in REFERENCES.items():
                point = next(r for r in data if r['key'] == name)
                ax.scatter(point['batch1024_p50_ms'], point[metric], color=color, marker=marker,
                           s=105 if name == 'e3_compact_fusion' else 55, label=label, zorder=4)
            if index == 1:
                ax.axhline(e3['like_bce'] + .001, color='#b14040', linewidth=1.1, linestyle=':',
                           label='Like BCE guardrail')
            ax.set(title=title, xlabel='CPU p50 per 1,024 requests (ms)',
                   ylabel='Macro BCE' if index == 0 else 'Like BCE')
            ax.grid(alpha=.19)
    handles, labels = axes[1, 1].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=3, loc='outside lower center', frameon=False, fontsize=9)
    fig.suptitle('Exp010 · Calibrated Compact → E3 at matched E3 call counts', fontsize=15)
    fig.savefig(folder / 'compact_routing_frontier.png', dpi=170)


def main(path):
    rows = aggregate(json.loads(path.read_text()))
    with (path.parent / 'compact_routing_frontier.csv').open('w', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    plot(rows, path.parent)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('results', type=Path)
    main(parser.parse_args().results)
