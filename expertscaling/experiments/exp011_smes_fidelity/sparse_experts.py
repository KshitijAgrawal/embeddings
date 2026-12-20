"""Matched dense and sparse multi-task expert models for Exp011."""

import copy
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F


@dataclass(frozen=True)
class Spec:
    name: str
    top_k: int
    shared: int = 0
    balance: float = 0.0
    smes: bool = False


def configurations(experts, budgets, balance, *, include_smes=False):
    yield Spec('dense_mmoe', experts)
    for budget in budgets:
        yield Spec(f'independent_k{budget}', budget)
        yield Spec(f'shared_private_k{budget}', budget, shared=budget - 1)
        if balance:
            yield Spec(f'independent_balanced_k{budget}', budget, balance=balance)
            yield Spec(f'shared_private_balanced_k{budget}', budget, budget - 1, balance)
        if include_smes:
            yield Spec(f'smes_k{budget}', budget, shared=budget - 1, smes=True)
            if balance:
                yield Spec(f'smes_balanced_k{budget}', budget, budget - 1, balance, smes=True)


def shared_scores(logits, smes):
    return logits.softmax(dim=-1).sum(dim=1) if smes else logits.mean(dim=1)


def smes_balance(selected, weights, top_k):
    frequency = selected.to(weights.dtype).mean(dim=(0, 1))
    probability = weights.mean(dim=(0, 1))
    return (weights.shape[-1] / top_k) * (frequency * probability).sum()


class MultiTaskExperts(nn.Module):
    def __init__(self, sizes, experts, width, spec, tasks=3):
        super().__init__()
        users, known_videos = sizes
        self.user = nn.Embedding(users, 16, padding_idx=users - 1)
        self.video = nn.Embedding(known_videos + 1, 16, padding_idx=known_videos)
        for embedding in (self.user, self.video):
            nn.init.normal_(embedding.weight, std=.15)
            with torch.no_grad():
                embedding.weight[-1].zero_()
        self.backbone = nn.Sequential(nn.Linear(56, 64), nn.ReLU(), nn.Linear(64, 32), nn.ReLU())
        self.experts = nn.ModuleList(
            nn.Sequential(nn.Linear(32, width), nn.ReLU(), nn.Linear(width, 32), nn.ReLU())
            for _ in range(experts)
        )
        self.gate = nn.Linear(32, tasks * experts)
        self.heads = nn.ModuleList(nn.Linear(32, 1) for _ in range(tasks))
        self.spec = spec

    def routing(self, ids, stats):
        user, video = self.user(ids[:, 0]), self.video(ids[:, 1])
        hidden = self.backbone(torch.cat((user, video, user * video, stats), dim=1))
        logits = self.gate(hidden).view(len(ids), len(self.heads), len(self.experts))
        if self.spec.top_k == len(self.experts):
            return hidden, logits, torch.ones_like(logits, dtype=torch.bool)
        selected = torch.zeros_like(logits, dtype=torch.bool)
        if self.spec.shared:
            shared = shared_scores(logits, self.spec.smes).topk(self.spec.shared, dim=-1).indices
            selected.scatter_(2, shared[:, None, :].expand(-1, len(self.heads), -1), True)
        private = logits.masked_fill(selected, -torch.inf).topk(
            self.spec.top_k - self.spec.shared, dim=-1
        ).indices
        return hidden, logits, selected.scatter_(2, private, True)

    def forward(self, ids, stats, *, masked_reference=False, diagnostics=False):
        hidden, logits, selected = self.routing(ids, stats)
        weights = logits.masked_fill(~selected, -torch.inf).softmax(dim=-1)
        active = selected.any(dim=1)
        dense = self.spec.top_k == len(self.experts)
        if self.training or masked_reference or dense:
            expert_outputs = torch.stack([expert(hidden) for expert in self.experts], dim=1)
            combined = torch.bmm(weights, expert_outputs)
            if self.training and not dense:
                surrogate = torch.bmm(logits.softmax(dim=-1), expert_outputs.detach())
                combined = combined + (surrogate - surrogate.detach())
        else:
            combined = hidden.new_zeros((len(hidden), len(self.heads), hidden.shape[-1]))
            for index, expert in enumerate(self.experts):
                rows = active[:, index].nonzero(as_tuple=True)[0]
                if rows.numel():
                    scores = expert(hidden.index_select(0, rows))
                    contribution = weights[rows, :, index, None] * scores[:, None, :]
                    combined.index_add_(0, rows, contribution)
        predictions = torch.cat([head(combined[:, index]) for index, head in enumerate(self.heads)], dim=1)
        if diagnostics:
            return predictions, active
        if self.training:
            regularizer = logits.new_zeros(())
            if self.spec.balance:
                if self.spec.smes:
                    regularizer = self.spec.balance * smes_balance(selected, weights, self.spec.top_k)
                else:
                    load = active.float().mean(dim=0)
                    load = load / load.sum()
                    importance = logits.softmax(dim=-1).mean(dim=(0, 1))
                    regularizer = self.spec.balance * len(self.experts) * (load * importance).sum()
            return predictions, regularizer
        return predictions


def train_model(model, data, seed, epochs, batch_size):
    ids, stats, labels, split = data
    optimizer = torch.optim.AdamW(model.parameters(), lr=.003, weight_decay=.01)
    generator = torch.Generator().manual_seed(seed)
    history = []
    best, selected_epoch, state = float('inf'), 0, None
    for epoch in range(1, epochs + 1):
        model.train()
        for batch in torch.randperm(split, generator=generator).split(batch_size):
            predictions, regularizer = model(ids[batch], stats[batch])
            objective = F.binary_cross_entropy_with_logits(predictions, labels[batch]) + regularizer
            optimizer.zero_grad(set_to_none=True)
            objective.backward()
            optimizer.step()
        model.eval()
        with torch.inference_mode():
            predictions = torch.cat([
                model(part_ids, part_stats)
                for part_ids, part_stats in zip(ids[split:].split(batch_size), stats[split:].split(batch_size), strict=True)
            ])
            metric = F.binary_cross_entropy_with_logits(predictions, labels[split:]).item()
        if not torch.isfinite(torch.tensor(metric)):
            raise ValueError(f'{model.spec.name} produced nonfinite validation BCE')
        history.append(metric)
        if metric < best:
            best, selected_epoch, state = metric, epoch, copy.deepcopy(model.state_dict())
    model.load_state_dict(state)
    return {'best_epoch': selected_epoch, 'validation_bce_history': history}
