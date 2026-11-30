import math

import torch
from torch import nn


DIM = 16
MACS = {
    'dot_product': 48, 'small_mlp': 4192, 'deep_mlp': 32960,
    'original_pooling': 35008, 'original_attention': 35648,
    'richer_pooling': 10640, 'richer_attention': 26256,
}


class BasicExpert(nn.Module):
    def __init__(self, users, known_videos, kind):
        super().__init__()
        videos = known_videos + 1
        self.kind = kind
        self.user = nn.Embedding(users, DIM, padding_idx=users - 1)
        self.video = nn.Embedding(videos, DIM, padding_idx=videos - 1)
        self.user_bias = nn.Embedding(users, 3, padding_idx=users - 1)
        self.video_bias = nn.Embedding(videos, 3, padding_idx=videos - 1)
        self.bias = nn.Parameter(torch.zeros(3))
        with torch.no_grad():
            for embedding in (self.user, self.video):
                nn.init.normal_(embedding.weight, std=0.15)
                embedding.weight[-1].zero_()
            for embedding in (self.user_bias, self.video_bias):
                embedding.weight.zero_()
        if kind == 'dot_product':
            self.weights = nn.Parameter(torch.ones(3, DIM))
        elif kind == 'small_mlp':
            self.net = nn.Sequential(nn.Linear(32, 64), nn.ReLU(), nn.Linear(64, 32),
                                     nn.ReLU(), nn.Linear(32, 3))
        else:
            width = 64 if kind == 'deep_mlp' else 80
            self.net = nn.Sequential(nn.Linear(width, 128), nn.ReLU(), nn.Linear(128, 128),
                                     nn.ReLU(), nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, 3))
            if kind != 'deep_mlp':
                self.unknown_history = nn.Parameter(torch.zeros(DIM))

    def forward(self, features):
        user_ids, video_ids = features[:, 0], features[:, 1]
        user, video = self.user(user_ids), self.video(video_ids)
        bias = self.user_bias(user_ids) + self.video_bias(video_ids) + self.bias
        if self.kind == 'dot_product':
            return (user[:, None, :] * video[:, None, :] * self.weights[None, :, :]).sum(-1) + bias
        if self.kind == 'small_mlp':
            return self.net(torch.cat((user, video), dim=1)) + bias
        interaction = (user, video, user * video, (user - video).abs())
        if self.kind == 'deep_mlp':
            return self.net(torch.cat(interaction, dim=1)) + bias
        history_ids = features[:, 2:]
        valid = history_ids.ne(0)
        history = self.video((history_ids - 2).clamp_min(0))
        history = torch.where(history_ids.ge(2).unsqueeze(-1), history, self.unknown_history)
        history = history * valid.unsqueeze(-1)
        if self.kind == 'original_attention':
            scores = history.bmm(video.unsqueeze(-1)).squeeze(-1) / math.sqrt(DIM)
            scores = scores.masked_fill(~valid, torch.finfo(scores.dtype).min)
            summary = scores.softmax(dim=1).unsqueeze(1).bmm(history).squeeze(1)
        else:
            summary = history.sum(dim=1) / valid.sum(dim=1, keepdim=True).clamp_min(1)
        return self.net(torch.cat((*interaction, summary), dim=1)) + bias


class BehavioralExpert(nn.Module):
    def __init__(self, users, videos, event_videos, signals, pooling):
        super().__init__()
        self.user = nn.Embedding(users, DIM)
        self.video = nn.Embedding(videos + 1, DIM)
        nn.init.normal_(self.user.weight, std=0.15)
        nn.init.normal_(self.video.weight, std=0.15)
        self.user.padding_idx = users - 1
        with torch.no_grad():
            self.user.weight[-1].zero_()
        self.register_buffer('event_videos', event_videos, persistent=False)
        self.register_buffer('signals', signals, persistent=False)
        self.pooling = pooling
        self.event_projection = nn.Linear(6, DIM)
        self.query = nn.Linear(2 * DIM, 3 * DIM)
        self.key = nn.Linear(DIM, DIM)
        self.shared = nn.Sequential(nn.Linear(4 * DIM + 8, 64), nn.SiLU(), nn.Dropout(0.15),
                                    nn.Linear(64, 32), nn.SiLU())
        self.head_weight = nn.Parameter(torch.empty(3, 32 + DIM))
        self.head_bias = nn.Parameter(torch.tensor([0.0, -4.0, -0.7]))
        nn.init.uniform_(self.head_weight, -0.05, 0.05)
        self.embedding_dropout = nn.Dropout(0.2)

    def encode_history(self, row_ids, ages, user, video):
        valid = row_ids.ne(0)
        signals = self.signals[row_ids]
        observed = (ages > 30).unsqueeze(-1) & signals[..., 4:].bool()
        outcomes = signals[..., :4] * observed
        age_signal = ages.log1p().unsqueeze(-1) / 10
        history = self.video((self.event_videos[row_ids] - 1).clamp_min(0))
        history = history + self.event_projection(torch.cat((outcomes, age_signal, observed), dim=-1))
        history = history * valid.unsqueeze(-1)
        if self.pooling:
            average = history.sum(dim=1) / valid.sum(dim=1, keepdim=True).clamp_min(1)
            return average.unsqueeze(1).expand(-1, 3, -1)
        queries = self.query(torch.cat((user, video), dim=1)).reshape(-1, 3, DIM)
        keys = self.key(history)
        scores = queries.bmm(keys.transpose(1, 2)) / math.sqrt(DIM)
        scores = scores.masked_fill(~valid.unsqueeze(1), torch.finfo(scores.dtype).min)
        return scores.softmax(dim=-1).bmm(history)

    def forward(self, features):
        ids = features[:, :2].long()
        user = self.embedding_dropout(self.user(ids[:, 0]))
        video = self.embedding_dropout(self.video(ids[:, 1] + 1))
        history = self.encode_history(features[:, 10:50].long(), features[:, 50:], user, video)
        interaction = torch.cat((user, video, user * video, (user - video).abs(), features[:, 2:10]), dim=1)
        shared = self.shared(interaction).unsqueeze(1).expand(-1, 3, -1)
        return (torch.cat((shared, history), dim=-1) * self.head_weight).sum(-1) + self.head_bias
