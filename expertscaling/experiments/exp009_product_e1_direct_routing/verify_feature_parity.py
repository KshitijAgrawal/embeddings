import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from run_experiment import ProductService, load


def main(args):
    sys.path.insert(0, str(args.exp005.resolve()))
    from feature_store import FrozenStore, lookup
    sys.path.insert(0, str(args.exp002.resolve()))
    import collect_predictions as collector
    serving = load('serving', args.exp005 / 'run_experiment.py')
    direct = load('direct006', args.exp006 / 'run_experiment.py')
    exp007 = load('direct007', args.exp007 / 'run_experiment.py')
    ablation = load('e1_ablation008', args.exp008 / 'e1_ablation.py')
    config = collector.yaml.safe_load((args.exp002 / 'configs/experiment.yaml').read_text())
    manifest = json.loads((args.exp002 / 'results/prediction_manifest.json').read_text())
    product_reference = json.loads((args.exp008 / 'results/product_e1/summary.json').read_text())
    early = collector.read_events(args.early, True)
    first_test = manifest['roles']['final_test']['first_ms']
    samples = [collector.read_events(path) for path in (args.standard, args.random)]
    raw = pd.concat([rows.loc[rows.time_ms >= first_test].sample(n=1024, random_state=709)
                     for rows in samples])[serving.KEYS].to_numpy()
    checks = []
    torch.set_num_threads(4)
    for seed in config['seeds']:
        reference = json.loads((args.baseline_results / f'seed{seed}.json').read_text())
        source, users, videos, cutoff = collector.reconstruct_source(early, seed, config, reference)
        store = FrozenStore(source, users, videos, cutoff, collector)
        original = serving.load_model('E1', config['experts']['E1'], store, seed, args, manifest, collector)
        product = ablation.variant_class(type(original))(*store.sizes, 'product')
        checkpoint = args.product_checkpoints / f'seed{seed}' / 'product.pt'
        if hashlib.sha256(checkpoint.read_bytes()).hexdigest() != product_reference['product_checkpoint_sha256'][str(seed)]:
            raise ValueError('Unexpected product checkpoint.')
        product.load_state_dict(torch.load(checkpoint, weights_only=True, map_location='cpu'))
        old_service = direct.DirectService(store, {'E1': original}, lookup)
        old_cache = original.user.weight.detach().numpy(), original.video.weight.detach().numpy()
        ids, old_features = exp007.features(old_service, raw, old_cache)
        current = ProductService(direct.DirectService(store, {'E1': product}, lookup), original, exp007)
        plain = current.predictor_inputs('direct_11', raw, None)
        original_embeddings = current.predictor_inputs('direct_original_embeddings', raw, None)
        product_embeddings = current.predictor_inputs('direct_product_embeddings', raw, None)
        if (plain.shape[1], original_embeddings.shape[1], product_embeddings.shape[1]) != (11, 59, 59):
            raise ValueError('Unexpected feature dimensions.')
        np.testing.assert_array_equal(original_embeddings, old_features)
        np.testing.assert_array_equal(plain, original_embeddings[:, :11])
        np.testing.assert_array_equal(plain, product_embeddings[:, :11])
        user = product.user.weight.detach().numpy()[ids[:, 0]]
        video = product.video.weight.detach().numpy()[ids[:, 1]]
        np.testing.assert_array_equal(product_embeddings[:, 11:], np.column_stack((user, video, user * video)))
        checks.append(dict(seed=seed, requests=len(raw), direct_11_inputs=11, original_embedding_inputs=59,
                           product_embedding_inputs=59, original_59_exactly_matches_exp007=True,
                           maximum_absolute_difference=float(np.abs(original_embeddings - old_features).max())))
        print(f'Seed {seed}: verified 11/59 feature widths and exact Experiment 007 feature parity.', flush=True)
    args.output.write_text(json.dumps(checks, indent=2) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    for flag in ('early', 'standard', 'random', 'exp002', 'exp005', 'exp006', 'exp007', 'exp008',
                 'checkpoints', 'product-checkpoints', 'baseline-results', 'output'):
        parser.add_argument('--' + flag, type=Path, required=True)
    main(parser.parse_args())
