import argparse
import json
from pathlib import Path


def compare(original, product):
    if original['fresh_fingerprint'] != product['fresh_fingerprint'] or original['fresh_rows'] != product['fresh_rows']:
        raise ValueError('Cannot compare E1 architectures on different test requests.')
    rows = []
    for key, record in (('original', original), ('product', product)):
        for cohort in ('standard_reused', 'random_remaining'):
            baseline = [row['macro_bce'] for row in record['quality'] if row['cohort'] == cohort and row['policy'] == 'E1']
            e1_bce = sum(baseline) / len(baseline)
            for family in ('logit_tiny', 'shared_linear'):
                quality = [row for row in record['quality'] if row['cohort'] == cohort and row['policy'] == family]
                matched = [row for row in record['matched'] if row['cohort'] == cohort and row['policy'] == family
                           and row['rule'] == 'equal_tasks']
                gain = sum(row['bce_saved'] for row in matched) / len(matched)
                rows.append(dict(e1_architecture=key, cohort=cohort, router=family,
                                 macro_bce=sum(row['macro_bce'] for row in quality) / len(quality),
                                 attention_fraction=sum(row['attention_fraction'] for row in quality) / len(quality),
                                 same_budget_oracle_gain=sum(row['oracle_recovered'] for row in matched) / len(matched),
                                 same_budget_precision=sum(row['precision'] for row in matched) / len(matched),
                                 same_budget_bce_saved=gain, same_budget_cascade_bce=e1_bce - gain))
    return dict(fresh_fingerprint=original['fresh_fingerprint'], fresh_rows=original['fresh_rows'],
                fixed_coverage=original['fixed_coverage'], comparisons=rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--original', type=Path, required=True)
    parser.add_argument('--product', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    original, product = (json.loads(path.read_text()) for path in (args.original, args.product))
    args.output.write_text(json.dumps(compare(original, product), indent=2, allow_nan=False) + '\n')
