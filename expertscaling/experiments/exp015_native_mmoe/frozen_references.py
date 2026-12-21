"""Load saved Exp013 CPU comparators at their original calibration and cutoffs."""

import hashlib
from functools import partial
from types import SimpleNamespace

import torch
from torch import nn

REFERENCE = 'always_heavy'


def build_references(args, store, original, hashes):
    from compact_e3_fusion import Fusion
    from compact_router_followup import RouterSuite
    from runtime.baseline.models import BehavioralExpert
    from summary_expert import SummaryExpert
    from task_aware_upgrade import TaskAware

    registry = SimpleNamespace(store=store)
    models = {
        'compact': SummaryExpert(store.sizes),
        'heavy': BehavioralExpert(*store.sizes, store.event_videos, store.signals, pooling=False),
        'wider_shared': nn.Sequential(nn.Linear(13, 42), nn.ReLU(), nn.Linear(42, 3)),
        'direct59': nn.Sequential(nn.Linear(59, 16), nn.ReLU(), nn.Linear(16, 3)),
    }
    for name, model in models.items():
        relative = f"seed{original['seed']}/{name}.pt"
        path = args.source / relative
        with path.open('rb') as stream:
            hashes[relative] = hashlib.file_digest(stream, 'sha256').hexdigest()
        model.load_state_dict(torch.load(path, weights_only=True, map_location='cpu'))
        model.eval()
    weights = {name: torch.tensor(original['calibration'][name], dtype=torch.float32)
               for name in ('compact_calibrated', 'e3_calibrated')}

    def policy_set(heavy):
        fusion = Fusion.__new__(Fusion)
        fusion.registry, fusion.store = registry, store
        fusion.compact, fusion.e3 = models['compact'], heavy
        wide, direct = TaskAware(fusion, weights), RouterSuite(fusion, weights)
        wide.heads['tiny13'], direct.heads['direct59'] = models['wider_shared'], models['direct59']
        thresholds = original['thresholds']
        return {
            REFERENCE: partial(fusion.predict, mode='e3_calibrated', weights=weights),
            'wider_shared_0.40': partial(wide.serve, policy='max_full',
                                         cutoff=thresholds['wider_shared_0.40']['threshold']),
            'direct59_0.40': partial(direct.predict_policy, policy='direct59_macro',
                                     cutoff=thresholds['direct59_0.40']['threshold']),
        }

    return policy_set(models['heavy'])
