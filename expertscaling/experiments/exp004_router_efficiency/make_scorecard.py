import argparse
import json
import statistics
from pathlib import Path


def select(rows, **keys):
    return [row for row in rows if all(row[key] == value for key, value in keys.items())]


def build(summary):
    scorecards = {}
    for cohort in ('standard_reused', 'random_new'):
        scorecard = {}
        for policy in ('E1', 'E1_plus_head', 'E3', 'lean_50', 'balanced_80'):
            result = dict(cpu={})
            for size in (1, 1024):
                values = select(summary['cpu'], cohort=cohort, policy=policy, batch_size=size)
                result['cpu'][str(size)] = {
                    metric: statistics.median(row[metric] for row in values)
                    for metric in ('p50_us', 'p95_us')
                }
            quality = select(summary['quality'], cohort=cohort, policy=policy)
            if quality:
                for metric in ('macro_bce', 'bce_saved_vs_E1', 'attention_fraction', 'oracle_fraction'):
                    values = [row[metric] for row in quality if row[metric] is not None]
                    result[metric] = statistics.mean(values) if values else None
                result['tasks'] = [
                    {key: task[key] if key == 'task' else statistics.mean(row['tasks'][index][key] for row in quality)
                     for key in task}
                    for index, task in enumerate(quality[0]['tasks'])
                ]
            intervals = select(summary['intervals'], cohort=cohort, policy=policy)
            if intervals:
                result.update(delta_bce_vs_E3_ci95=intervals[0]['delta_bce_vs_E3_ci95'])
            scorecard[policy] = result
        e1 = scorecard['E1']['cpu']['1024']['p50_us']
        e3 = scorecard['E3']['cpu']['1024']['p50_us']
        head = scorecard['E1_plus_head']['cpu']['1024']['p50_us']
        for policy in ('E3', 'lean_50', 'balanced_80'):
            result = scorecard[policy]
            elapsed = result['cpu']['1024']['p50_us']
            added = (elapsed - e1) / 1024
            result['bce_saved_per_added_cpu_us_per_interaction'] = result['bce_saved_vs_E1'] / added if added > 0 else None
            result['batch_cpu_fraction_of_E3'] = elapsed / e3
            result['macro_bce_delta_vs_E3'] = result['macro_bce'] - scorecard['E3']['macro_bce']
        scorecard['predictor_incremental_p50_us_per_1024'] = head - e1
        scorecards[cohort] = scorecard
    return scorecards


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Aggregate the router efficiency metrics across seeds.')
    parser.add_argument('--folder', type=Path, default=Path('results'))
    folder = parser.parse_args().folder
    scorecard = build(json.loads((folder / 'summary.json').read_text()))
    (folder / 'scorecard.json').write_text(json.dumps(scorecard, indent=2, allow_nan=False) + '\n')
