"""Replay the locked June benchmark for paired quality comparisons."""

import csv
import json
from collections import Counter
from pathlib import PureWindowsPath

import numpy as np
from sklearn.metrics import average_precision_score


RANDOM_DRAWS = 5
RANDOM_SEED = 26124
BOOTSTRAP_DRAWS = 10_000
BOOTSTRAP_SEED = 24124
LIKE_BCE_MARGIN = .001
LIKE_AP_MARGIN = .005
CONTRASTS = ('always', 'random', 'compact')


class QualityReplay:
    def __init__(self, reference, output, data, audit, days):
        self.output, self.data, self.days = output, data, days
        self.reference = json.loads((reference / 'report.json').read_text(encoding='utf-8'))
        if (tuple(self.reference['dates']) != days
                or any(self.reference['sample'][day]['data_sha256'] != audit[day]['data_sha256'] for day in days)):
            raise ValueError('June benchmark samples differ from the original run.')
        with (reference / 'per_seed.csv').open(newline='', encoding='utf-8') as stream:
            self.archived = {(int(r['seed']), r['window'], r['policy']): r for r in csv.DictReader(stream)}
        self.windows = {day: (i,) for i, day in enumerate(days)}
        self.windows['pooled'] = tuple(range(len(days)))
        self.windows['june_03_onward'] = tuple(i for i, day in enumerate(days) if day >= '2023-06-03')
        self.windows = {name: selected for name, selected in self.windows.items() if selected}
        self.rows = []
        self.compact_timings = []
        self.differences = {}

    def compact_timing(self, seed, light, time_policies, trials):
        result = time_policies(self.data['pooled'][0], {'compact': light}, seed, trials)['compact']
        self.compact_timings.append(dict(seed=seed, **result))

    def score(self, seed, family, heavy, cascade, route, light, pieces):
        daily = []
        for day_index, day in enumerate(self.days):
            raw, labels = self.data[day]
            always = np.concatenate([heavy(batch).numpy() for batch in pieces(raw)])
            learned = np.concatenate([cascade(batch).numpy() for batch in pieces(raw)])
            compact = np.concatenate([light(batch).numpy() for batch in pieces(raw)])
            chosen = np.concatenate([route(batch) for batch in pieces(raw)]).astype(bool)
            np.testing.assert_allclose(learned, np.where(chosen[:, None], always, compact), atol=3e-6, rtol=1e-5)
            scores = {}
            for name, logits in (('always', always), ('cascade', learned), ('compact', compact)):
                values = logits.astype(np.float64)
                losses = np.logaddexp(0., values) - labels * values
                scores[name] = (losses.mean(1), losses[:, 1], logits[None, :, 1])
                if name != 'compact':
                    archived = self.archived[seed, day, f'{family}_{name}']
                    np.testing.assert_allclose([losses.mean(), losses[:, 1].mean()],
                                               [float(archived['macro_bce']), float(archived['bce_is_like'])],
                                               rtol=0, atol=1e-8)
            np.testing.assert_equal(chosen.mean(), float(self.archived[seed, day, f'{family}_cascade']['history_rate']))
            rng = np.random.default_rng(np.random.SeedSequence([RANDOM_SEED, seed, day_index]))
            random_macro, random_like, random_logits = [], [], []
            for _ in range(RANDOM_DRAWS):
                mask = np.zeros(len(raw), dtype=bool)
                indices = rng.choice(len(raw), size=int(chosen.sum()), replace=False)
                mask[indices] = True
                random_macro.append(np.where(mask, scores['always'][0], scores['compact'][0]))
                random_like.append(np.where(mask, scores['always'][1], scores['compact'][1]))
                random_logits.append(np.where(mask, always[:, 1], compact[:, 1]))
            scores['random'] = (np.mean(random_macro, 0), np.mean(random_like, 0), np.asarray(random_logits))
            daily.append((labels[:, 1], chosen, scores))

        for name, indices in self.windows.items():
            labels = np.concatenate([daily[i][0] for i in indices])
            rate = np.concatenate([daily[i][1] for i in indices]).mean()
            values = {}
            for policy in ('always', 'compact', 'cascade', 'random'):
                parts = [daily[i][2][policy] for i in indices]
                macro = np.concatenate([p[0] for p in parts])
                like = np.concatenate([p[1] for p in parts])
                logits = np.concatenate([p[2] for p in parts], axis=1)
                ap = np.mean([average_precision_score(labels, draw) for draw in logits])
                values[policy] = (macro, like.mean(), ap)
            always_macro, always_like, always_ap = values['always']
            for policy, (macro, like, ap) in values.items():
                self.rows.append(dict(window=name, seed=seed, fallback=family, policy=policy,
                                      requests=len(labels), history_rate={'always': 1., 'compact': 0.}.get(policy, float(rate)),
                                      macro_bce=float(macro.mean()), like_bce=float(like), like_ap=float(ap),
                                      like_bce_delta=float(like - always_like), like_ap_delta=float(ap - always_ap),
                                      like_pass=bool(like - always_like <= LIKE_BCE_MARGIN
                                                     and ap - always_ap >= -LIKE_AP_MARGIN)))
            if name in ('pooled', 'june_03_onward'):
                learned = values['cascade'][0]
                for control in CONTRASTS:
                    key = name, family, control
                    self.differences.setdefault(key, []).append(learned - values[control][0])
        print(f'Seed {seed}, {family}: reproduced June quality and scored {RANDOM_DRAWS} matched random draws.', flush=True)

    def finish(self, hashes, write_csv, bootstrap):
        def checkpoint_inventory(entries):
            return Counter((PureWindowsPath(path).parent.name, PureWindowsPath(path).name, digest)
                           for path, digest in entries.items())

        if checkpoint_inventory(hashes) != checkpoint_inventory(self.reference['checkpoints']):
            raise ValueError('Benchmark checkpoint checksums differ.')
        groups = {}
        for row in self.rows:
            groups.setdefault((row['window'], row['fallback'], row['policy']), []).append(row)
        summary = []
        for (window, family, policy), rows in groups.items():
            if sorted(row['seed'] for row in rows) != [42, 43, 44]:
                raise ValueError('Expected all three original model seeds.')
            means = {key: float(np.mean([r[key] for r in rows])) for key in
                     ('history_rate', 'macro_bce', 'like_bce', 'like_ap', 'like_bce_delta', 'like_ap_delta')}
            summary.append(dict(window=window, fallback=family, policy=policy, requests=rows[0]['requests'],
                                seeds=len(rows), like_passes=sum(r['like_pass'] for r in rows), **means))
        intervals = []
        for window in ('pooled', 'june_03_onward'):
            if window not in self.windows:
                continue
            users = np.concatenate([self.data[self.days[i]][0][:, 0] for i in self.windows[window]])
            keys = [key for key in self.differences if key[0] == window]
            differences = np.column_stack([np.mean(self.differences[key], axis=0) for key in keys])
            count, bounds = bootstrap(users, differences[:, None, :], BOOTSTRAP_DRAWS, BOOTSTRAP_SEED)
            for i, (_, family, control) in enumerate(keys):
                intervals.append(dict(window=window, fallback=family, comparison=f'cascade_minus_{control}',
                                      requests=len(users), users=count, delta=float(differences[:, i].mean()),
                                      low95=float(bounds[0, 0, i]), high95=float(bounds[1, 0, i])))
            print(f'{window}: paired intervals over {count:,} users.', flush=True)
        write_csv(self.output / 'quality_per_seed.csv', self.rows)
        write_csv(self.output / 'quality_summary.csv', summary)
        write_csv(self.output / 'paired_bce_intervals.csv', intervals)
        write_csv(self.output / 'compact_timing_per_seed.csv', self.compact_timings)
        metadata = dict(dates=self.days, random_draws=RANDOM_DRAWS, random_seed=RANDOM_SEED,
                        bootstrap_draws=BOOTSTRAP_DRAWS, bootstrap_seed=BOOTSTRAP_SEED,
                        like_bce_margin=LIKE_BCE_MARGIN, like_ap_margin=LIKE_AP_MARGIN)
        (self.output / 'quality_report.json').write_text(json.dumps(metadata, indent=2) + '\n', encoding='utf-8')
