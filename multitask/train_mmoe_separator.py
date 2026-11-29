"""MMoE separator experiment: learned, input-independent token between user/video embeddings.

Run from inside multitask/:
    python train_mmoe_separator.py --epochs 16 --rows 200000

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


class MMoEMTML(nn.Module):
    """Three shared experts + one input-dependent gating network per task.

    All experts see the same user/video features. Each task mixes their output
    vectors using task-specific softmax weights, then produces its own logit.
    """

    def __init__(self, num_users: int, num_videos: int, dim: int, num_experts: int = 3, separator_dim: int = 1):
        super().__init__()
        self.num_experts = num_experts
        self.user_embedding = nn.Embedding(num_users, dim)
        self.video_embedding = nn.Embedding(num_videos, dim)
        # A learnable but CONSTANT-across-examples separator. It is not a new
        # signal: its contribution to each Linear layer can be absorbed in bias.
        self.separator = nn.Parameter(torch.zeros(separator_dim))
        input_dim = 2 * dim + separator_dim
        expert_dim = 32

        # All three experts are shared by ALL tasks; they do not belong to tasks.
        self.experts = nn.ModuleList([
            nn.Sequential(
                nn.Linear(input_dim, 64),
                nn.ReLU(),
                nn.Linear(64, expert_dim),
                nn.ReLU(),
            )
            for _ in range(num_experts)
        ])
        # Each task learns its own input-dependent distribution over experts.
        self.gates = nn.ModuleDict({
            task: nn.Linear(input_dim, num_experts) for task in TASKS
        })
        self.heads = nn.ModuleDict({
            task: nn.Linear(expert_dim, 1) for task in TASKS
        })

    def features_from_ids(self, ids):
        user_vec = self.user_embedding(ids[:, 0])
        video_vec = self.video_embedding(ids[:, 1])
        separator = self.separator.unsqueeze(0).expand(user_vec.size(0), -1)
        return torch.cat([user_vec, separator, video_vec], dim=1)  # [batch, 2*dim + separator_dim]

    def forward(self, ids, return_gates=False):
        features = self.features_from_ids(ids)       # [batch, 33] when dim=16 and separator_dim=1
        expert_outputs = torch.stack(
            [expert(features) for expert in self.experts], dim=1
        )                                              # [batch, K, 32]
        logits = []
        all_gate_weights = []
        for task in TASKS:
            gate_weights = torch.softmax(
                self.gates[task](features), dim=1
            )                                          # [batch, K], rows sum to 1
            task_representation = (
                expert_outputs * gate_weights.unsqueeze(-1)
            ).sum(dim=1)                               # [batch, 32]
            logits.append(self.heads[task](task_representation))  # [batch, 1]
            all_gate_weights.append(gate_weights)
        output = torch.cat(logits, dim=1)               # [batch, 3] logits
        if return_gates:
            return output, torch.stack(all_gate_weights, dim=1)  # [batch, 3, K]
        return output


@torch.no_grad()
def print_gate_summary(model, dataset, max_rows=4096):
    """Mean gate assignments on a fixed validation subset; not proof of specialization."""
    model.eval()
    ids = dataset.tensors[0][:max_rows]
    _, gates = model(ids, return_gates=True)  # [rows, tasks, experts]
    mean_weights = gates.mean(dim=0)           # [tasks, experts]
    print("  Mean validation gate weights (each task sums to 1):")
    for task, weights in zip(TASKS, mean_weights):
        print(f"    {task:9s} " + " ".join(
            f"E{i+1}={weight.item():.3f}" for i, weight in enumerate(weights)
        ))
    print("  Example individual gate assignments (first validation example):")
    for task, weights in zip(TASKS, gates[0]):
        print(f"    {task:9s} " + " ".join(
            f"E{i+1}={weight.item():.3f}" for i, weight in enumerate(weights)
        ))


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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, default=200000, help="0 means all rows")
    parser.add_argument("--dim", type=int, default=16)
    parser.add_argument("--experts", type=int, default=3, help="Number of shared experts")
    parser.add_argument("--separator-dim", type=int, default=1, help="Learned separator width")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=2048)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--weight-decay", type=float, default=1e-5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.rows < 0 or min(args.dim, args.epochs, args.batch_size, args.experts, args.separator_dim) <= 0:
        parser.error("--rows must be nonnegative; --dim, --epochs, --batch-size, --experts, and --separator-dim positive")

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

    model = MMoEMTML(n_users, n_videos, args.dim, args.experts, args.separator_dim)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    loader = DataLoader(train, batch_size=args.batch_size, shuffle=True)
    print(f"Architecture: MMoE + {args.separator_dim}D learned constant separator, {args.experts} shared experts and {len(TASKS)} task gates")
    print("Note: a constant separator can be absorbed into Linear biases; this tests optimization effects, not added information.")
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
            loss.backward()  # Each task updates its gate, head, and ALL shared experts (weighted).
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

    model.load_state_dict(best_state)
    print(f"\nBest validation epoch: {best_epoch}; total BCE {best_val:.4f}")
    print_gate_summary(model, val)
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
