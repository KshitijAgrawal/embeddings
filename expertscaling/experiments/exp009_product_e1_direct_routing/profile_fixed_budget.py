import hashlib
import json
import sys

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

from run_experiment import FIXED_RATE, NAMES, ProductService, load, parse_args, predictions


PRIOR_NAMES = {'task_11': 'direct_11', 'embedding_59': 'direct_original_embeddings'}


def fit_heads(service, blocks, targets, features, names, context, seed):
    for name in names:
        train, validation = [features(name, block) for block in blocks]
        service.heads[name] = context.fit_head('tiny_5', train, targets[0], validation, targets[1], seed)[0]


def benchmark(raw, labels, services, expected, routing, cohort, seed):
    original, product = services
    high = predictions(product, raw, 'E3')
    settings, masks, functions = {}, {}, {}
    for experiment, service in zip(('exp007', 'exp009'), services, strict=True):
        low = predictions(service, raw, 'E1')
        functions[experiment, 'E1'] = lambda batch, _, service=service: service.fixed('E1', batch)
        gain = (routing.bce(labels, low) - routing.bce(labels, high)).mean(1)
        for name, head in service.heads.items():
            key = experiment, name
            scores = np.asarray(service.exp007.score(head, service.predictor_inputs(name, raw, low), 1))
            count = int(len(raw) * FIXED_RATE)
            ranked = np.argsort(-scores, kind='stable')[:count]
            active = np.zeros(len(raw), dtype=bool)
            active[ranked] = True
            result = service.exp007.fixed_budget(scores, gain, FIXED_RATE)
            for metric in ('calls', 'precision', 'recall', 'gain', 'recovered'):
                np.testing.assert_allclose(result[metric], expected[key][metric], atol=2e-7, rtol=1e-6,
                                           err_msg=f'{seed} {cohort} {key} {metric} differs from saved results')
            masks[key] = active
            settings[key] = dict(weight=1, cutoff=float(scores[ranked[-1]]))
            functions[key] = lambda batch, actual, service=service, name=name, key=key: service.route(
                name, settings[key], batch, override=actual[key])
        for key, active in masks.items():
            if key[0] == experiment:
                np.testing.assert_allclose(functions[key](raw[:1024], {key: active[:1024]}).numpy(),
                                           np.where(active[:1024, None], high[:1024], low[:1024]),
                                           atol=3e-5, rtol=2e-5)
    functions['shared', 'E3'] = lambda batch, _: original.fixed('E3', batch)
    # Use string keys because the common profiler permutes its keys with NumPy.
    names = {f'{experiment}/{policy}': (experiment, policy) for experiment, policy in functions}
    timed = {name: functions[key] for name, key in names.items()}
    rows = []
    for size, trials in ((1, 400), (1024, 84)):
        rng = np.random.default_rng(seed + size)
        indices = [rng.choice(len(raw), size=size, replace=False) for _ in range(trials)]
        batches = [(raw[idx], {key: active[idx] for key, active in masks.items()}) for idx in indices]
        measures = routing.profile(timed, batches, seed)
        for name, values in measures.items():
            key = names[name]
            experiment, policy = key
            sampled_rate = (float(np.mean([batch_masks[key].mean() for _, batch_masks in batches]))
                            if key in masks else float(policy == 'E3'))
            rows.append(dict(seed=seed, cohort=cohort, experiment=experiment, policy=policy, batch_size=size,
                             trials=trials, sampled_upgrade_fraction=sampled_rate, **values))
    return rows


def main(args):
    for path in (args.exp005, args.exp002):
        sys.path.insert(0, str(path.resolve()))
    import collect_predictions as collector
    from feature_store import FrozenStore, lookup

    context = load('context', args.exp003 / 'run_experiment.py')
    routing = load('routing', args.exp004 / 'run_experiment.py')
    serving = load('serving', args.exp005 / 'run_experiment.py')
    direct = load('direct006', args.exp006 / 'run_experiment.py')
    prior = load('direct007', args.exp007 / 'run_experiment.py')
    ablation = load('ablation008', args.exp008 / 'e1_ablation.py')
    config = collector.yaml.safe_load((args.exp002 / 'configs/experiment.yaml').read_text())
    manifest = json.loads((args.exp002 / 'results/prediction_manifest.json').read_text())
    report = json.loads((args.output / 'summary.json').read_text())
    previous = json.loads((args.exp007 / 'results/summary.json').read_text())
    early = collector.read_events(args.early, True)
    standard, random = collector.read_events(args.standard), collector.read_events(args.random)
    fresh = prior.fresh_test(random, standard, manifest, collector, serving, direct, args)
    if not collector.fingerprint(fresh) == report['fresh_fingerprint'] == previous['fresh_fingerprint']:
        raise ValueError('Unexpected randomized cohort.')
    if report['fixed_budget'] != FIXED_RATE or previous['fixed_budget'] != FIXED_RATE:
        raise ValueError('The two runs must have the same fixed budget.')

    columns = ['seed', 'role', *serving.KEYS, *collector.TASKS, 'known_user', 'known_video']
    columns += [f'{expert}_{task}_logit' for expert in direct.EXPERTS for task in collector.TASKS]
    aligned = pd.read_csv(args.exp002 / 'results/aligned_predictions.csv.gz', usecols=columns)
    prior_ranking = pd.read_csv(args.exp007 / 'results/embedding_ablation.csv').query('like_weight == 1').copy()
    prior_ranking['policy'] = prior_ranking['policy'].map(PRIOR_NAMES)
    cascade = pd.DataFrame(previous['matched']).query('policy == "cascade_score"').assign(policy='cascade_5')
    prior_ranking = pd.concat([prior_ranking, cascade])
    product_ranking = pd.DataFrame(report['matched']).query('rule == "equal_tasks"')
    logit_columns = [f'E1_{task}_logit' for task in collector.TASKS] + ['known_user', 'known_video']
    high_columns = [f'E3_{task}_logit' for task in collector.TASKS]

    torch.set_num_threads(4)
    rows = []
    with threadpool_limits(limits=4):
        for seed in config['seeds']:
            baseline = json.loads((args.baseline_results / f'seed{seed}.json').read_text())
            source, users, videos, cutoff = collector.reconstruct_source(early, seed, config, baseline)
            store = FrozenStore(source, users, videos, cutoff, collector)
            low, high = [serving.load_model(name, config['experts'][name], store, seed, args, manifest, collector)
                         for name in ('E1', 'E3')]
            product_model = ablation.variant_class(type(low))(*store.sizes, 'product')
            checkpoint = args.product_checkpoints / f'seed{seed}' / 'product.pt'
            if hashlib.sha256(checkpoint.read_bytes()).hexdigest() != report['product_checkpoint_sha256'][str(seed)]:
                raise ValueError('Unexpected product E1 checkpoint.')
            product_model.load_state_dict(torch.load(checkpoint, weights_only=True, map_location='cpu'))
            original = ProductService(direct.DirectService(store, {'E1': low, 'E3': high}, lookup), low, prior)
            product = ProductService(direct.DirectService(store, {'E1': product_model.eval(), 'E3': high}, lookup),
                                     low, prior)
            frame = aligned.loc[aligned.seed == seed]
            blocks = [frame.loc[frame.role == role] for role in ('controller_train', 'controller_validation')]
            prior_targets = [direct.array(block, collector, routing)[3][:, 1::2] for block in blocks]

            def original_inputs(name, block):
                if name == 'cascade_5':
                    return block[logit_columns].to_numpy(dtype=np.float32)
                return prior.features(original.direct, block[serving.KEYS].to_numpy(), original.caches[name])[1]

            fit_heads(original, blocks, prior_targets, original_inputs, (*PRIOR_NAMES.values(), 'cascade_5'),
                      context, seed)
            with torch.no_grad():
                inputs = [block[serving.KEYS].to_numpy() for block in blocks]
                low_logits = [predictions(product, raw, 'E1') for raw in inputs]
                product_targets = [routing.bce(block[list(collector.TASKS)].to_numpy(), pred) -
                                   routing.bce(block[list(collector.TASKS)].to_numpy(), block[high_columns].to_numpy())
                                   for block, pred in zip(blocks, low_logits, strict=True)]
            fit_heads(product, range(len(blocks)), product_targets,
                      lambda name, i: product.predictor_inputs(name, inputs[i], low_logits[i]), NAMES, context, seed)
            with torch.inference_mode():
                for cohort, block in (('standard_reused', frame.loc[frame.role == 'final_test']), ('random_new', fresh)):
                    expected = {}
                    for experiment, table in (('exp007', prior_ranking), ('exp009', product_ranking)):
                        for row in table.query('seed == @seed and cohort == @cohort').to_dict('records'):
                            expected[experiment, row['policy']] = row
                    rows.extend(benchmark(block[serving.KEYS].to_numpy(), block[list(collector.TASKS)].to_numpy(),
                                          (original, product), expected, routing, cohort, seed))
                    print(f'Seed {seed}, {cohort}: matched the saved ranking and measured batch 1 and 1,024.',
                          flush=True)
    pd.DataFrame(rows).to_csv(args.output / 'aligned_20pct_cpu.csv', index=False)


if __name__ == '__main__':
    main(parse_args())
