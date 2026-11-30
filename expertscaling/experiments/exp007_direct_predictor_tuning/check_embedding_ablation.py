import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

from run_experiment import features, fixed_budget, fresh_test, load, score


def upgrade_breakdown(scores, gain, fraction):
    count = int(len(gain) * fraction)
    selected = gain[np.argsort(-scores, kind='stable')[:count]]
    positive = selected > 0
    negative = selected < 0
    return dict(calls=count, win_fraction=float(positive.mean()), harm_fraction=float(negative.mean()),
                mean_win_bce=float(selected[positive].mean()) if positive.any() else 0.0,
                mean_harm_bce=float(-selected[negative].mean()) if negative.any() else 0.0,
                net_bce_saved_per_request=float(selected.sum() / len(gain)))


def main(args):
    sys.path.insert(0, str(args.exp005.resolve()))
    from feature_store import FrozenStore, lookup
    sys.path.insert(0, str(args.exp002.resolve()))
    import collect_predictions as collector
    context = load('context', args.exp003 / 'run_experiment.py')
    routing = load('routing', args.exp004 / 'run_experiment.py')
    serving = load('serving', args.exp005 / 'run_experiment.py')
    previous = load('direct', args.exp006 / 'run_experiment.py')
    manifest = json.loads((args.exp002 / 'results/prediction_manifest.json').read_text())
    run = json.loads((args.output / 'summary.json').read_text())
    config = collector.yaml.safe_load((args.exp002 / 'configs/experiment.yaml').read_text())
    early, standard, random = collector.read_events(args.early, True), collector.read_events(args.standard), collector.read_events(args.random)
    fresh = fresh_test(random, standard, manifest, collector, serving, previous, args)
    if collector.fingerprint(fresh) != run['fresh_fingerprint']:
        raise ValueError('Ablation cohort differs from the locked routing comparison.')
    columns = ['seed', 'role', *serving.KEYS, *collector.TASKS]
    columns += [f'{expert}_{task}_logit' for expert in previous.EXPERTS for task in collector.TASKS]
    aligned = pd.read_csv(args.exp002 / 'results/aligned_predictions.csv.gz', usecols=columns)
    torch.set_num_threads(4)
    rows, breakdown = [], []
    with threadpool_limits(limits=4):
        for seed in config['seeds']:
            reference = json.loads((args.baseline_results / f'seed{seed}.json').read_text())
            source, users, videos, cutoff = collector.reconstruct_source(early, seed, config, reference)
            store = FrozenStore(source, users, videos, cutoff, collector)
            models = {name: serving.load_model(name, config['experts'][name], store, seed, args, manifest, collector)
                      for name in ('E1', 'E3')}
            direct = previous.DirectService(store, models, lookup)
            embeddings = (models['E1'].user.weight.detach().numpy(), models['E1'].video.weight.detach().numpy())
            data = aligned.loc[aligned.seed == seed]
            train, val, reused = (data.loc[data.role == role] for role in ('controller_train', 'controller_validation', 'final_test'))
            targets = [previous.array(block, collector, routing)[3] for block in (train, val)]
            heads = {}
            options = {'task_11': None, 'embedding_59': embeddings}
            for name, cache in options.items():
                train_x, val_x = [features(direct, block[serving.KEYS].to_numpy(), cache)[1] for block in (train, val)]
                heads[name] = context.fit_head('tiny_5', train_x, targets[0][:, 1::2], val_x, targets[1][:, 1::2], seed)[0]
            train_x, val_x = [features(direct, block[serving.KEYS].to_numpy())[1] for block in (train, val)]
            direct.head = previous.fit(train_x, val_x, targets[0], targets[1], seed, context)
            locked = next(entry['choices']['embedding_59'] for entry in run['chosen'] if entry['seed'] == seed)
            with torch.inference_mode():
                for cohort, block in [('standard_reused', reused), ('random_new', fresh)]:
                    raw = block[serving.KEYS].to_numpy()
                    if cohort == 'standard_reused':
                        _, _, losses, _ = previous.array(reused, collector, routing)
                        gain = (losses[:, :, 0] - losses[:, :, 2]).mean(1)
                    else:
                        partitions = np.array_split(raw, len(raw) // 4096 + 1)
                        low = torch.cat([models['E1'](torch.from_numpy(store.ids(part))) for part in partitions]).numpy()
                        high = torch.cat([models['E3'](store.rich(part)) for part in partitions]).numpy()
                        labels = block[list(collector.TASKS)].to_numpy()
                        gain = (routing.bce(labels, low) - routing.bce(labels, high)).mean(1)
                    for name, cache in options.items():
                        estimates = score(heads[name], features(direct, raw, cache)[1], 1)
                        rows.append(dict(seed=seed, cohort=cohort, policy=name, like_weight=1,
                                         **fixed_budget(estimates, gain, run['fixed_budget'])))
                    original = direct.gains(features(direct, raw)[1])[:, :, 2].mean(axis=1)
                    embedding = score(heads['embedding_59'], features(direct, raw, embeddings)[1], locked['weight'])
                    for name, estimates in [('original', original), ('embedding_59', embedding)]:
                        breakdown.append(dict(seed=seed, cohort=cohort, policy=name,
                                              **upgrade_breakdown(estimates, gain, run['fixed_budget'])))
            print(f'Seed {seed}: fixed-weight feature ablation complete.', flush=True)
    pd.DataFrame(rows).to_csv(args.output / 'embedding_ablation.csv', index=False)
    pd.DataFrame(breakdown).to_csv(args.output / 'upgrade_breakdown.csv', index=False)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    for flag in ('early','standard','random','exp002','exp003','exp004','exp005','exp006','checkpoints','baseline-results','output'):
        parser.add_argument('--' + flag, required=True, type=Path)
    main(parser.parse_args())
