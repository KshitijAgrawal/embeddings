import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

from run_experiment import dispatch, features, fresh_test, gate, load, score


def main(args):
    paths = {number: getattr(args, f'exp00{number}').resolve() for number in range(2, 7)}
    for number in (5, 2):
        sys.path.insert(0, str(paths[number]))
    import collect_predictions as collector
    from feature_store import FrozenStore, lookup

    serving = load('serving', paths[5] / 'run_experiment.py')
    routing = load('routing', paths[4] / 'run_experiment.py')
    context = load('context', paths[3] / 'run_experiment.py')
    direct_experiment = load('direct', paths[6] / 'run_experiment.py')
    manifest = json.loads((paths[2] / 'results/prediction_manifest.json').read_text())
    config = collector.yaml.safe_load((paths[2] / 'configs/experiment.yaml').read_text())
    original = json.loads((paths[5] / 'results/summary.json').read_text())
    tuned = json.loads((args.output / 'summary.json').read_text())
    early = collector.read_events(args.early, True)
    standard = collector.read_events(args.standard)
    random = collector.read_events(args.random)
    fresh = fresh_test(random, standard, manifest, collector, serving, direct_experiment, args)
    if collector.fingerprint(fresh) != tuned['fresh_fingerprint']:
        raise ValueError('Unexpected test cohort.')
    columns = ['seed', 'role', *serving.KEYS, *collector.TASKS, 'known_user', 'known_video']
    columns += [f'{expert}_{task}_logit' for expert in direct_experiment.EXPERTS for task in collector.TASKS]
    aligned = pd.read_csv(paths[2] / 'results/aligned_predictions.csv.gz', usecols=columns)
    torch.set_num_threads(4)
    results = []
    with threadpool_limits(limits=4):
        for seed in config['seeds']:
            baseline = json.loads((args.baseline_results / f'seed{seed}.json').read_text())
            source, users, videos, cutoff = collector.reconstruct_source(early, seed, config, baseline)
            store = FrozenStore(source, users, videos, cutoff, collector)
            models = {name: serving.load_model(name, config['experts'][name], store, seed, args, manifest, collector)
                      for name in ('E1', 'E3')}
            service = direct_experiment.DirectService(store, models, lookup)
            embeddings = (models['E1'].user.weight.detach().numpy(), models['E1'].video.weight.detach().numpy())
            frame = aligned.loc[aligned.seed == seed]
            train, valid = (frame.loc[frame.role == role] for role in ('controller_train','controller_validation'))
            targets = [direct_experiment.array(part, collector, routing)[3][:, 1::2] for part in (train, valid)]
            train_x, valid_x = [features(service, part[serving.KEYS].to_numpy(), embeddings)[1] for part in (train, valid)]
            head = context.fit_head('tiny_5', train_x, targets[0], valid_x, targets[1], seed)[0]
            logit_columns = [f'E1_{task}_logit' for task in collector.TASKS] + ['known_user', 'known_video']
            cascade_head = context.fit_head('tiny_5', train[logit_columns].to_numpy(dtype=np.float32), targets[0],
                                            valid[logit_columns].to_numpy(dtype=np.float32), targets[1], seed)[0]
            cascade = serving.Service(store, models, {'tiny': cascade_head}, None, seed, context, routing)
            original_choice = next(entry['routers']['tiny'] for entry in original['selected_policies'] if entry['seed'] == seed)
            direct_choice = next(entry['choices']['embedding_59'] for entry in tuned['chosen'] if entry['seed'] == seed)

            def direct_stage(raw):
                encoded, values = features(service, raw, embeddings)
                return encoded, gate(score(head, values, direct_choice['weight']), direct_choice['cutoff'])

            def cascade_stage(raw):
                encoded = store.ids(raw)
                values = context.e1_features(models['E1'], torch.from_numpy(encoded), False)
                cascade.decisions('tiny', original_choice, raw, values)
                return encoded, values[:, :3].contiguous()

            def direct_fixed_mask(raw, fixed_mask):
                ids, _ = direct_stage(raw)
                return dispatch(service, raw, ids, fixed_mask)

            def cascade_fixed_mask(raw, fixed_mask):
                ids, result = cascade_stage(raw)
                rows = np.flatnonzero(fixed_mask)
                if len(rows):
                    result[rows] = models['E3'](store.rich(raw[rows], ids[rows]))
                return result

            with torch.inference_mode():
                for cohort, targets_for_time in [('standard_reused', frame.loc[frame.role == 'final_test']), ('random_new', fresh)]:
                    raw = targets_for_time[serving.KEYS].to_numpy()
                    batches = serving.sample_batches(raw, 1024, 84, seed + 881)
                    paired = [(part, direct_stage(part)[1]) for part, _ in batches]
                    for part, mask in paired[:10]:
                        torch.testing.assert_close(direct_fixed_mask(part, mask), cascade_fixed_mask(part, mask),
                                                   rtol=2e-5, atol=3e-5)
                    measures = routing.profile({
                        'E1_alone': lambda part, _: cascade.fixed('E1', part),
                        'direct_before_experts': lambda part, _: direct_stage(part),
                        'cascade_E1_and_decision': lambda part, _: cascade_stage(part),
                        'direct_same_upgrades': direct_fixed_mask,
                        'cascade_same_upgrades': cascade_fixed_mask,
                    }, paired, seed)
                    results.append(dict(seed=seed, cohort=cohort, measured_upgrade_fraction=float(np.mean(
                        [mask.mean() for _, mask in paired])), timing=measures))
                    print(f'Seed {seed}: {cohort} matched-upgrade timing verified.', flush=True)
    (args.output / 'matched_upgrade_timing.json').write_text(json.dumps(results, indent=2, allow_nan=False) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    for flag in ('early','standard','random','exp002','exp003','exp004','exp005','exp006','baseline-results','checkpoints','output'):
        parser.add_argument('--' + flag, required=True, type=Path)
    main(parser.parse_args())
