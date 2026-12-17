"""Paired inference measurements and scorecards for Exp011."""

import csv
import json
from statistics import mean, median
from time import perf_counter_ns

import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score


TIMING = ((1, 400), (1024, 84))
FIELDS = tuple(f'batch{size}_{stat}_ms' for size, _ in TIMING for stat in ('p50', 'p95'))
CAPS = (.70, 1.0)


def pieces(raw, size=4096):
    return (raw[start:start + size] for start in range(0, len(raw), size))


def time_policies(raw, policies, seed, trials):
    timings = {name: {} for name in policies}
    names = list(policies)
    for size, repeats in trials:
        if len(raw) < size:
            raise ValueError(f'{len(raw)} requests cannot support batches of {size}')
        rng = np.random.default_rng(seed + size)
        samples = [raw[rng.choice(len(raw), size=size, replace=False)] for _ in range(repeats)]
        for forward in policies.values():
            for _ in range(5):
                forward(samples[0])
        elapsed = {name: [] for name in names}
        order = np.random.default_rng(seed)
        for batch in samples:
            for name in order.permutation(names):
                start = perf_counter_ns()
                policies[name](batch)
                elapsed[name].append((perf_counter_ns() - start) / 1e6)
        for name, values in elapsed.items():
            timings[name][f'batch{size}_p50_ms'] = float(np.median(values))
            timings[name][f'batch{size}_p95_ms'] = float(np.quantile(values, .95))
    return timings


def evaluate(raw, labels, tasks, policies, seed, trials, reference, *, timings=None):
    with torch.inference_mode():
        if timings is None:
            timings = time_policies(raw, {name: point['forward'] for name, point in policies.items()}, seed, trials)
        scores, losses = {}, {}
        for name, policy in policies.items():
            logits = torch.cat([policy['forward'](batch) for batch in pieces(raw)]).numpy().astype(np.float64)
            task_loss = np.logaddexp(0, logits) - labels * logits
            bce = task_loss.mean(axis=0)
            auc, ap = {}, {}
            for idx, task in enumerate(tasks):
                target = labels[:, idx]
                auc[task] = float(roc_auc_score(target, logits[:, idx])) if len(np.unique(target)) == 2 else None
                ap[task] = float(average_precision_score(target, logits[:, idx])) if target.any() else None
            row = dict(policy=name, family=policy['family'], workload=policy['workload'],
                       macro_bce=float(bce.mean()), task_bce=dict(zip(tasks, bce.tolist(), strict=True)),
                       task_ap=ap, task_auc=auc, **timings[name])
            if 'active' in policy:
                active = torch.cat([policy['active'](batch) for batch in pieces(raw)]).numpy()
                counts = active.sum(axis=1)
                row.update(experts_mean=float(counts.mean()), experts_p95=float(np.quantile(counts, .95)),
                           expert_utilization=active.mean(axis=0).tolist())
            if 'coverage' in policy:
                row['e3_fraction'] = float(policy['coverage'](raw))
            scores[name], losses[name] = row, task_loss.mean(axis=1)
    baseline = scores[reference]
    for row in scores.values():
        row['batch1024_p50_fraction_of_reference'] = row['batch1024_p50_ms'] / baseline['batch1024_p50_ms']
        like_ap, baseline_ap = row['task_ap']['is_like'], baseline['task_ap']['is_like']
        row['like_guardrails_pass'] = (
            bool(row['task_bce']['is_like'] <= baseline['task_bce']['is_like'] + .001
                 and like_ap >= baseline_ap - .005)
            if like_ap is not None and baseline_ap is not None else None
        )
    return scores, losses


def select_points(scores, families):
    selected = {}
    for family in families:
        candidates = [row for row in scores.values() if row['family'] == family]
        selected[family] = {}
        for cap in CAPS:
            feasible = [row for row in candidates if row['batch1024_p50_fraction_of_reference'] <= cap]
            guarded = [row for row in feasible if row['like_guardrails_pass']]
            chosen = min(guarded or feasible, key=lambda row: (row['macro_bce'], row['policy']), default=None)
            selected[family][str(cap)] = {
                'policy': chosen['policy'] if chosen else None,
                'status': 'guardrails_pass' if guarded else 'guardrails_missed' if feasible else 'unmet',
            }
    return selected


def paired_interval(records, seed=11042, draws=1500):
    counts, sums = [], []
    users = np.unique(np.concatenate([ids for ids, _ in records]))
    for ids, deltas in records:
        indices = np.searchsorted(users, ids)
        counts.append(np.bincount(indices, minlength=len(users)))
        sums.append(np.bincount(indices, weights=deltas, minlength=len(users)))
    counts, sums = np.stack(counts, axis=1), np.stack(sums, axis=1)
    point = (sums.sum(axis=0) / counts.sum(axis=0)).mean()
    rng = np.random.default_rng(seed)
    sampled = []
    while len(sampled) < draws:
        draw = rng.integers(len(users), size=len(users))
        totals = counts[draw].sum(axis=0)
        if totals.all():
            sampled.append((sums[draw].sum(axis=0) / totals).mean())
    return {'macro_bce_delta': float(point), 'ci95': np.quantile(sampled, [.025, .975]).tolist(),
            'paired_seeds': len(records), 'user_clusters': len(users)}


def write_csv(path, rows):
    if not rows:
        return
    columns = list(dict.fromkeys(key for row in rows for key in row))
    with path.open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def flatten(row):
    values = {}
    for key, value in row.items():
        if isinstance(value, dict):
            values.update({f'{key}_{name}': cell for name, cell in value.items()})
        elif isinstance(value, list):
            values[key] = json.dumps(value)
        else:
            values[key] = value
    return values


def aggregate_measures(group):
    result = {}
    for key in group[0]:
        if key in FIELDS or key == 'batch1024_p50_fraction_of_reference':
            result[key] = median(row[key] for row in group)
        elif key in ('macro_bce', 'experts_mean', 'experts_p95', 'e3_fraction') or key.startswith('task_'):
            values = [row[key] for row in group if row[key] is not None]
            result[key] = mean(values) if values else None
    return result


def write_scorecards(folder, report):
    rows, groups = [], {}
    for run in report['runs']:
        for cohort, points in run['cohorts'].items():
            for point in points.values():
                row = dict(seed=run['seed'], cohort=cohort, **flatten(point))
                rows.append(row)
                if cohort != 'validation':
                    groups.setdefault((cohort, row['policy']), []).append(row)
    write_csv(folder / 'per_seed.csv', rows)
    summary = []
    for (cohort, policy), group in sorted(groups.items()):
        result = dict(cohort=cohort, policy=policy, family=group[0]['family'], seeds=len(group),
                      seeds_passing_like_guardrails=sum(row['like_guardrails_pass'] is True for row in group))
        result.update(aggregate_measures(group))
        summary.append(result)
    write_csv(folder / 'summary.csv', summary)
    selected = []
    for run in report['runs']:
        for family, choices in run['selection'].items():
            for cap, choice in choices.items():
                for cohort, points in run['cohorts'].items():
                    if cohort == 'validation':
                        continue
                    point = points.get(choice['policy'])
                    realized = point['batch1024_p50_fraction_of_reference'] if point is not None else None
                    selected.append(dict(seed=run['seed'], family=family, cohort=cohort, cap=float(cap),
                                         validation_status=choice['status'],
                                         heldout_cap_met=realized <= float(cap) if realized is not None else None, **{
                                             key: value for key, value in flatten(point or {}).items()
                                             if key != 'family'
                                         }))
    write_csv(folder / 'locked_frontier.csv', selected)
    groups = {}
    for row in selected:
        groups.setdefault((row['cohort'], row['family'], row['cap']), []).append(row)
    locked_summary = []
    for (cohort, family, cap), group in sorted(groups.items()):
        available = [row for row in group if row.get('policy') is not None]
        result = dict(cohort=cohort, family=family, cap=cap, seeds=len(group), selected_seeds=len(available),
                      validation_guardrail_passes=sum(row['validation_status'] == 'guardrails_pass' for row in group),
                      heldout_cap_passes=sum(row['heldout_cap_met'] is True for row in group),
                      heldout_guardrail_passes=sum(row.get('like_guardrails_pass') is True for row in group))
        if available:
            result.update(aggregate_measures(available))
        locked_summary.append(result)
    write_csv(folder / 'locked_summary.csv', locked_summary)
    write_csv(folder / 'paired_intervals.csv', [flatten(row) for row in report['paired_intervals']])
