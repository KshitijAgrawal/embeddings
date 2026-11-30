import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

from run_experiment import DirectService, EXPERTS, FAMILIES, array, choose, fit, heldout, union_code


def main(args):
    sys.path.insert(0, str(args.exp005.resolve()))
    from feature_store import FrozenStore, lookup
    sys.path.insert(0, str(args.exp002.resolve()))
    import collect_predictions as collector
    from importlib.util import spec_from_file_location, module_from_spec
    spec = spec_from_file_location('serving', args.exp005 / 'run_experiment.py')
    serving = module_from_spec(spec)
    spec.loader.exec_module(serving)
    context = serving.import_file('context', args.exp003 / 'run_experiment.py')
    routing = serving.import_file('routing', args.exp004 / 'run_experiment.py')
    config = collector.yaml.safe_load((args.exp002 / 'configs/experiment.yaml').read_text())
    manifest = json.loads((args.exp002 / 'results/prediction_manifest.json').read_text())
    settings = json.loads((args.output / 'summary.json').read_text())
    early, standard, random = collector.read_events(args.early, True), collector.read_events(args.standard), collector.read_events(args.random)
    fresh = heldout(random, standard, manifest, args, collector, serving)
    if collector.fingerprint(fresh) != settings['fresh_fingerprint']:
        raise ValueError('Fresh timing cohort differs from the routing benchmark.')
    fields = ['seed', 'role', *serving.KEYS, *collector.TASKS]
    fields += [f'{expert}_{task}_logit' for expert in EXPERTS for task in collector.TASKS]
    aligned = pd.read_csv(args.exp002 / 'results/aligned_predictions.csv.gz', usecols=fields)
    torch.set_num_threads(4)
    results = []
    with threadpool_limits(limits=4):
        for seed in config['seeds']:
            report = json.loads((args.baseline_results / f'seed{seed}.json').read_text())
            source, users, videos, cutoff = collector.reconstruct_source(early, seed, config, report)
            service = DirectService(FrozenStore(source, users, videos, cutoff, collector), None, lookup)
            frame = aligned.loc[aligned.seed == seed]
            train, valid = (frame.loc[frame.role == role] for role in ('controller_train', 'controller_validation'))
            train_x, valid_x = [service.cheap(block[serving.KEYS].to_numpy())[1] for block in (train, valid)]
            train_y, valid_y = [array(block, collector, routing)[3] for block in (train, valid)]
            service.head = fit(train_x, valid_x, train_y, valid_y, seed, context)
            cost_table = next(row['union_us_per_interaction'] for row in settings['validation_union_costs'] if row['seed'] == seed)
            policy = {row['family']: row for row in settings['selected_policies'] if row['seed'] == seed}
            def controller(raw, options, prices, penalty):
                _, features = service.cheap(raw)
                return choose(service.gains(features), options, prices, penalty)
            functions = {}
            for family, options in FAMILIES.items():
                prices = np.array([cost_table[str(union_code(choice))] for choice in options])
                penalty = policy[family]['penalty']
                functions[family] = lambda raw, _, options=options, prices=prices, penalty=penalty: controller(raw, options, prices, penalty)
            for cohort, records in [('standard_reused', frame.loc[frame.role == 'final_test']), ('random_new', fresh)]:
                raw = records[serving.KEYS].to_numpy()
                performance = routing.profile(functions, serving.sample_batches(raw, 1024, 64, seed + 1024), seed)
                results.extend(dict(seed=seed, cohort=cohort, policy=name, **times) for name, times in performance.items())
    pd.DataFrame(results).to_csv(args.output / 'controller_cpu.csv', index=False)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    for flag in ('early','standard','random','exp002','exp003','exp004','exp005','baseline-results','output'):
        parser.add_argument('--' + flag, required=True, type=Path)
    main(parser.parse_args())
