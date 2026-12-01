"""Batch a request's selected E3 tasks together and time matched-mask replay."""

import argparse
import csv
import json
import math
from pathlib import Path
from statistics import mean, median

import numpy as np
import torch
from threadpoolctl import threadpool_limits
from torch.nn.functional import linear

from compact_e3_fusion import Fusion
from compact_routing_sweep import RATES, calibration_weights, select
from oracle_diagnostic import load_cohorts, load_script
from task_aware_upgrade import TaskAware, checked_load, shared_attention_inputs


BITS = np.array([1, 2, 4])
PATHS = ('compact_calibrated', 'e3_calibrated', 'full_e3_then_mask', 'one_task_at_a_time', 'grouped_tasks')


class GroupedAttention:
    """Cache the frozen query and head weights for all seven nonempty task masks."""

    def __init__(self, e3):
        self.width = e3.key.out_features
        self.groups = {}
        query_rows = e3.query.weight.view(3, self.width, -1)
        query_bias = e3.query.bias.view(3, self.width)
        for mask in range(1, 8):
            tasks = np.flatnonzero(mask & BITS)
            self.groups[mask] = (tasks, query_rows[tasks].flatten(0, 1), query_bias[tasks].flatten(),
                                 e3.head_weight[tasks], e3.head_bias[tasks])

    def __call__(self, model, features, marked):
        if marked.all():
            return model(features)
        inputs, keys, valid, history, shared = shared_attention_inputs(model, features)
        masks = marked @ BITS
        output = shared.new_zeros((len(features), len(BITS)))
        for mask in np.unique(masks):
            if mask == 0:
                continue
            rows = np.flatnonzero(masks == mask)
            group = slice(None) if len(rows) == len(features) else rows
            tasks, q_weight, q_bias, head_weight, head_bias = self.groups[mask]
            query = linear(inputs[group], q_weight, q_bias).view(len(rows), len(tasks), self.width)
            scores = query.bmm(keys[group].transpose(1, 2)) / math.sqrt(self.width)
            attention = scores.masked_fill(~valid[group].unsqueeze(1), torch.finfo(scores.dtype).min)
            contexts = attention.softmax(dim=-1).bmm(history[group])
            shared_for_tasks = shared[group, None, :].expand(-1, len(tasks), -1)
            values = (torch.cat((shared_for_tasks, contexts), dim=-1) * head_weight).sum(-1) + head_bias
            output[group if isinstance(group, slice) else rows[:, None], tasks] = values
        return output


def check_patterns(model, grouped, features):
    masks = (np.arange(1, 8)[:, None] & BITS) > 0
    repeated = np.resize(masks, (len(features), 3))
    expected = model(features).numpy()
    error = 0.
    for mask in [repeated, *[np.broadcast_to(row, repeated.shape) for row in masks]]:
        actual = grouped(model, features, mask).numpy()
        np.testing.assert_allclose(actual[mask], expected[mask], rtol=1e-5, atol=3e-6)
        error = max(error, float(np.max(np.abs(actual[mask] - expected[mask]))))
    return error


def evaluate(suite, raw, previous, cohort, seed, profile):
    grouped = GroupedAttention(suite.fusion.e3)
    error = check_patterns(suite.fusion.e3, grouped, suite.fusion.store.rich(raw[:112]))
    _, _, features = suite.offline(raw)
    gain = suite.raw_gains(features)
    top = gain.max(1)
    old = {p['key']: p for p in previous['points']}
    points = []
    for rate in RATES:
        selected = select(top, int(rate * len(raw))) & (top > 0)
        mask = (gain > 0) & selected[:, None]
        old_point = old[f'task_aware_full_execution:{rate}']
        assert mask.any(1).sum() == old_point['e3_calls']
        assert np.bincount(mask.sum(1), minlength=4).tolist() == old_point['request_counts_by_tasks']
        functions = {
            'compact_calibrated': lambda batch, _: suite.serve(batch, 'compact_calibrated'),
            'e3_calibrated': lambda batch, _: suite.serve(batch, 'e3_calibrated'),
            'full_e3_then_mask': lambda batch, idx: suite.serve(batch, 'task_aware_full_execution', override=mask[idx]),
            'one_task_at_a_time': lambda batch, idx: suite.serve(
                batch, 'task_aware_selective_execution', override=mask[idx]),
            'grouped_tasks': lambda batch, idx: suite.serve(
                batch, 'task_aware_selective_execution', override=mask[idx], selective_forward=grouped),
        }
        timing = {}
        for batch_size, trials in ((1, 360), (1024, 84)):
            rng = np.random.default_rng(seed + batch_size)
            indices = [rng.choice(len(raw), size=batch_size, replace=False) for _ in range(trials)]
            batches = [(raw[idx], idx) for idx in indices]
            for batch, idx in batches[:12]:
                reference = functions['full_e3_then_mask'](batch, idx)
                for name in ('one_task_at_a_time', 'grouped_tasks'):
                    compared = functions[name](batch, idx)
                    torch.testing.assert_close(compared, reference, atol=3e-6, rtol=1e-5)
                    error = max(error, float((compared - reference).abs().max()))
            timing[str(batch_size)] = profile(functions, batches, seed)
        quality = {'compact_calibrated': old['compact_calibrated'], 'e3_calibrated': old['e3_calibrated']}
        quality.update({name: old_point for name in PATHS[2:]})
        points.append(dict(seed=seed, cohort=cohort, budget=rate, upgrade_calls=int(selected.sum()),
                           max_checked_logit_difference=error, timing_us=timing,
                           quality={key: {'macro_bce': quality[key]['macro_bce'],
                                         'like_bce': quality[key]['task_bce']['is_like']} for key in PATHS}))
    return points


def write_summary(path, rows):
    summary = []
    for cohort in ('standard_reused', 'random_new'):
        for budget in RATES:
            group = [row for row in rows if row['cohort'] == cohort and row['budget'] == budget]
            assert len(group) == 3
            for name in PATHS:
                entry = dict(cohort=cohort, budget=budget, path=name,
                             macro_bce=mean(row['quality'][name]['macro_bce'] for row in group),
                             like_bce=mean(row['quality'][name]['like_bce'] for row in group))
                for batch in ('1', '1024'):
                    for percentile in ('p50', 'p95'):
                        entry[f'batch{batch}_{percentile}_ms'] = median(
                            row['timing_us'][batch][name][f'{percentile}_us'] for row in group) / 1000
                summary.append(entry)
    with path.with_suffix('.csv').open('w', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)


def main(args):
    Registry, keys, _, aligned, randomized, reference = load_cohorts(args)
    folder = Path(__file__).resolve().parent / 'results'
    pilot = json.loads((folder / 'summary_expert.json').read_text())
    calibration = json.loads((folder / 'compact_e3_fusion.json').read_text())
    followup = json.loads((folder / 'compact_router_followup.json').read_text())
    task_aware = json.loads((folder / 'task_aware_upgrade.json').read_text())
    old = {(row['seed'], row['cohort']): row for row in task_aware['rows']}
    profile = load_script('routing', args.outputs / 'exp004_router_efficiency/run_experiment.py').profile
    rows = []
    torch.set_num_threads(4)
    with threadpool_limits(limits=4), torch.inference_mode():
        for seed in (42, 43, 44):
            registry = Registry(args.early, seed, args.outputs / 'models')
            compact = next(r for r in pilot['rows'] if r['seed'] == seed)['training']['multitask']
            fusion = Fusion(registry, checked_load(folder / compact['checkpoint'], compact['sha256']))
            suite = TaskAware(fusion, calibration_weights(calibration, seed))
            tiny = next(r for r in followup['training'] if r['seed'] == seed)['models']['tiny13']
            head = torch.nn.Sequential(torch.nn.Linear(13, 16), torch.nn.ReLU(), torch.nn.Linear(16, 3)).eval()
            state = checked_load(folder / tiny['path'], tiny['sha256'])
            head.load_state_dict(torch.load(state, weights_only=True, map_location='cpu'))
            suite.heads['tiny13'] = head
            for cohort, frame in [('standard_reused', aligned[aligned.seed == seed]), ('random_new', randomized)]:
                raw = frame[list(keys)].to_numpy(dtype=np.int64)
                rows.extend(evaluate(suite, raw, old[seed, cohort], cohort, seed, profile))
                print(f'Seed {seed}, {cohort}: all mask groups matched; paired timing complete.', flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(dict(rows=rows, randomized_fingerprint=reference['fresh_fingerprint']),
                                      indent=2, allow_nan=False) + '\n')
    write_summary(args.output, rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ('outputs', 'early', 'standard', 'random', 'output'):
        parser.add_argument('--' + flag, required=True, type=Path)
    main(parser.parse_args())
