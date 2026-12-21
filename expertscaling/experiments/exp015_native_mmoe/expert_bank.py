"""Homogeneous expert blocks and task gates shared by the Exp015 arms."""

import torch
from torch import nn

TASKS = ('is_click', 'is_like', 'long_view')


class ExpertBank(nn.Module):
    """Eight expert blocks and one output head per prediction task."""

    def __init__(self, gate_width, representation_width, dense):
        super().__init__()
        self.dense = dense
        self.router = nn.Sequential(nn.Linear(gate_width, 42), nn.ReLU())
        self.expert_gate = nn.Linear(42, 24)
        self.experts = nn.ModuleList(nn.Sequential(nn.Linear(representation_width, 64), nn.ReLU(), nn.Linear(64, 32))
                                     for _ in range(8))
        self.heads = nn.ModuleList(nn.Linear(32, 1) for _ in TASKS)
        self.register_buffer('center', torch.zeros(gate_width))
        self.register_buffer('scale', torch.ones(gate_width))

    def decision(self, cheap):
        state = self.router((cheap - self.center) / self.scale)
        logits = self.expert_gate(state).reshape(-1, 3, 8)
        if self.dense:
            return logits, None, logits.softmax(-1)
        # Pool normalized task scores for the shared part of SMES-style routing.
        shared = logits.softmax(-1).sum(1).topk(3).indices
        selected = torch.zeros_like(logits, dtype=torch.bool)
        selected.scatter_(2, shared[:, None, :].expand(-1, 3, -1), True)
        private = logits.masked_fill(selected, -torch.inf).argmax(-1, keepdim=True)
        selected.scatter_(2, private, True)
        weights = logits.masked_fill(~selected, -torch.inf).softmax(-1)
        return logits, selected, weights

    def predict(self, representation, decision):
        logits, selected, weights = decision
        if self.dense:
            outputs = torch.stack([expert(representation) for expert in self.experts], dim=1)
            combined = weights.bmm(outputs)
        elif self.training:
            outputs = torch.stack([expert(representation) for expert in self.experts], dim=1)
            combined = weights.bmm(outputs)
            surrogate = logits.softmax(-1).bmm(outputs.detach())
            combined = combined + (surrogate - surrogate.detach())
        else:
            combined = representation.new_zeros((len(representation), 3, 32))
            # Execute a block once per request and reuse it across selecting tasks.
            active = selected.any(1)
            for index, expert in enumerate(self.experts):
                rows = active[:, index].nonzero(as_tuple=True)[0]
                if rows.numel():
                    hidden = expert(representation.index_select(0, rows))
                    combined.index_add_(0, rows, weights[rows, :, index, None] * hidden[:, None, :])
        return torch.cat([head(combined[:, task]) for task, head in enumerate(self.heads)], dim=1)

