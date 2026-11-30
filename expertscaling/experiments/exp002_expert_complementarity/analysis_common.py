import json

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score


TASKS = ('is_click', 'is_like', 'long_view')
EXPERTS = ('E1', 'E2', 'E3')
PAIRS = ((0, 1), (1, 2), (0, 2))


def load_predictions(folder, roles=None, cheap_features=False):
    columns = ['seed', 'example_id', 'role', *TASKS]
    columns += [f'{expert}_{task}_logit' for expert in EXPERTS for task in TASKS]
    if cheap_features:
        columns += ['known_user', 'known_video', 'user_prior_log_count', 'video_prior_log_count']
    chunks = pd.read_csv(folder / 'aligned_predictions.csv.gz', usecols=columns, chunksize=100000)
    return pd.concat([part if roles is None else part.loc[part.role.isin(roles)] for part in chunks], ignore_index=True)


def arrays(frame):
    labels = frame[list(TASKS)].to_numpy(dtype=np.float64)
    logits = np.stack([frame[[f'{expert}_{task}_logit' for task in TASKS]].to_numpy(dtype=np.float64)
                       for expert in EXPERTS], axis=-1)
    losses = np.logaddexp(0, logits) - labels[..., None] * logits
    return labels, logits, losses


def metrics(labels, logits, losses):
    return dict(bce=float(np.mean(losses)), auc=float(roc_auc_score(labels, logits)),
                average_precision=float(average_precision_score(labels, logits)))


def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + '\n')
