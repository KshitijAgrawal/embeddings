"""CPU-friendly MTML training with per-task shared-layer gradient diagnostics on KuaiRand-Pure.

Run from inside multitask/:
    python train_mtml.py --epochs 8 --rows 200000

Requires: torch, pandas, numpy, scikit-learn
Dataset: data/kuairand-pure/data/log_standard_4_08_to_4_21_pure.csv
         (case-insensitive folder names; located recursively if necessary)
"""
import argparse
import copy
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import log_loss, roc_auc_score
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

TASKS = ("is_click", "is_like", "long_view")


def find_log(root: Path) -> Path:
    filename = "log_standard_4_08_to_4_21_pure.csv"
    matches = list(root.rglob(filename))
    if not matches:
        raise FileNotFoundError(
            f"Could not find {filename} under {root}. "
            "Expected it inside data/kuairand-pure/data/."
        )
    return matches[0]


def load_data(path: Path, sample_rows: int, seed: int):
    required = ["user_id", "video_id", "time_ms", *TASKS]
    df = pd.read_csv(path, usecols=required)
    df = df.dropna(subset=required)
    for task in TASKS:
        df = df[df[task].isin([0, 1])]
    if sample_rows and len(df) > sample_rows:
        # Sample across the whole date range, then sort by event time.
        df = df.sample(n=sample_rows, random_state=seed)
    df = df.sort_values("time_ms", kind="stable").reset_index(drop=True)

    # Build ID mappings from the sampled dataset. No labels are used in these mappings.
    df["user_idx"] = pd.factorize(df["user_id"], sort=True)[0]
    df["video_idx"] = pd.factorize(df["video_id"], sort=True)[0]

    X = torch.tensor(df[["user_idx", "video_idx"]].to_numpy(dtype=np.int64))
    y = torch.tensor(df[list(TASKS)].to_numpy(dtype=np.float32))
    return X, y, df["user_idx"].nunique(), df["video_idx"].nunique()


class SharedBottomMTML(nn.Module):
    def __init__(self, num_users: int, num_videos: int, dim: int):
        super().__init__()
        self.user_embedding = nn.Embedding(num_users, dim)
        self.video_embedding = nn.Embedding(num_videos, dim)
        self.shared = nn.Sequential(
            nn.Linear(2 * dim, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
        )
        # The task heads read the same shared representation.
        self.heads = nn.ModuleDict({task: nn.Linear(32, 1) for task in TASKS})

    def forward(self, ids):
        user_vec = self.user_embedding(ids[:, 0])
        video_vec = self.video_embedding(ids[:, 1])
        features = torch.cat([user_vec, video_vec], dim=1)
        shared_representation = self.shared(features)
        return torch.cat(
            [self.heads[task](shared_representation) for task in TASKS], dim=1
        )  # [batch, 3] logits (NOT probabilities)


@torch.no_grad()
def evaluate(model, dataset):
    model.eval()
    ids, labels = dataset.tensors
    logits = model(ids)
    probabilities = torch.sigmoid(logits).numpy()
    targets = labels.numpy()
    losses = nn.functional.binary_cross_entropy_with_logits(
        logits, labels, reduction="none"
    ).mean(dim=0).numpy()
    metrics = {}
    for i, task in enumerate(TASKS):
        unique = np.unique(targets[:, i])
        auc = roc_auc_score(targets[:, i], probabilities[:, i]) if len(unique) == 2 else float("nan")
        metrics[task] = {
            "bce": float(losses[i]),
            "auc": float(auc),
            "positive_rate": float(targets[:, i].mean()),
        }
    return metrics



def diagnose_task_gradients(model, dataset, diagnostic_size=2048):
    """Compare per-task gradients on the SAME fixed training examples.

    Measure only shared MLP weights (not the individual heads).
    This does NOT call optimizer.step() or modify parameters.
    """
    model.eval()
    ids, targets = dataset.tensors
    ids, targets = ids[:diagnostic_size], targets[:diagnostic_size]
    logits = model(ids)
    losses = nn.functional.binary_cross_entropy_with_logits(
        logits, targets, reduction="none"
    ).mean(dim=0)
    shared_params = list(model.shared.parameters())
    gradients = []
    for i in range(len(TASKS)):
        task_gradients = torch.autograd.grad(
            losses[i], shared_params, retain_graph=(i < len(TASKS) - 1)
        )
        gradients.append(torch.cat([g.detach().reshape(-1) for g in task_gradients]))
    norms = [g.norm().item() for g in gradients]
    similarities = {}
    for i in range(len(TASKS)):
        for j in range(i + 1, len(TASKS)):
            similarity = nn.functional.cosine_similarity(
                gradients[i], gradients[j], dim=0, eps=1e-12
            ).item()
            similarities[(TASKS[i], TASKS[j])] = similarity
    return norms, similarities

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, default=200000, help="0 means all rows")
    parser.add_argument("--dim", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=2048)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--weight-decay", type=float, default=1e-5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--diagnostic-size", type=int, default=2048,
                        help="Fixed train examples for gradient diagnostics each epoch")
    args = parser.parse_args()
    if args.rows < 0 or min(args.dim, args.epochs, args.batch_size, args.diagnostic_size) <= 0:
        parser.error("--rows must be nonnegative; --dim, --epochs, --batch-size, and --diagnostic-size positive")

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.set_num_threads(min(4, torch.get_num_threads()))

    data_root = Path(__file__).resolve().parent / "data"
    log_path = find_log(data_root)
    print(f"Reading {log_path}")
    X, y, n_users, n_videos = load_data(log_path, args.rows, args.seed)
    n = len(X)
    if n < 100:
        raise ValueError(f"Too few usable observations: {n}")
    train_end = int(0.8 * n)
    val_end = int(0.9 * n)
    train = TensorDataset(X[:train_end], y[:train_end])
    val = TensorDataset(X[train_end:val_end], y[train_end:val_end])
    test = TensorDataset(X[val_end:], y[val_end:])
    print(f"Rows: {n:,} | users: {n_users:,} | videos: {n_videos:,}")
    print(f"Chronological split: train {len(train):,}, val {len(val):,}, test {len(test):,}")
    for i, task in enumerate(TASKS):
        print(f"Training positive rate {task}: {y[:train_end, i].mean().item():.3%}")

    model = SharedBottomMTML(n_users, n_videos, args.dim)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    loader = DataLoader(train, batch_size=args.batch_size, shuffle=True)
    print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")
    print("Loss: BCE(click) + BCE(like) + BCE(long_view), equal task weighting")

    best_val = float("inf")
    best_state = None
    best_epoch = 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        running = torch.zeros(3)
        count = 0
        for ids, targets in loader:
            logits = model(ids)
            per_task_losses = nn.functional.binary_cross_entropy_with_logits(
                logits, targets, reduction="none"
            ).mean(dim=0)
            loss = per_task_losses.sum()
            optimizer.zero_grad()
            loss.backward()  # All three tasks update shared layers!
            optimizer.step()
            running += per_task_losses.detach() * len(ids)
            count += len(ids)
        val_metrics = evaluate(model, val)
        val_bce = sum(val_metrics[t]["bce"] for t in TASKS)
        if val_bce < best_val:
            best_val = val_bce
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
        print(f"\nEpoch {epoch:2d}: train total BCE {(running.sum()/count).item():.4f} | val total BCE {val_bce:.4f}")
        for task in TASKS:
            m = val_metrics[task]
            print(f"  {task:9s} val BCE {m['bce']:.4f} | AUC {m['auc']:.4f} | positive {m['positive_rate']:.2%}")
        norms, cosines = diagnose_task_gradients(model, train, args.diagnostic_size)
        print("  Shared MLP gradient norms: " + ", ".join(
            f"{task}={norm:.5f}" for task, norm in zip(TASKS, norms)
        ))
        print("  Shared MLP gradient cosines: " + ", ".join(
            f"{a}/{b}={c:+.3f}" for (a, b), c in cosines.items()
        ))

    model.load_state_dict(best_state)
    print(f"\nBest validation epoch: {best_epoch}; total BCE {best_val:.4f}")
    print("Final held-out test metrics:")
    for task, m in evaluate(model, test).items():
        print(f"  {task:9s} BCE {m['bce']:.4f} | AUC {m['auc']:.4f} | positive {m['positive_rate']:.2%}")

    model.eval()
    with torch.no_grad():
        logits = model(test.tensors[0][:3])
        probs = logits.sigmoid()
        print("\nExample [click, like, long_view] probabilities:")
        for row in probs:
            print("  ", [round(v, 3) for v in row.tolist()])


if __name__ == "__main__":
    main()
