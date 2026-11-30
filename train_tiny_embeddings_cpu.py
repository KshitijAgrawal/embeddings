"""Tiny CPU-only contrastive embedding training (PyTorch).
Run: python train_tiny_embeddings_cpu.py
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(7)
device = 'cpu'
items = ['Nike', 'Adidas', 'Puma', 'NewBalance', 'Sony', 'Bose', 'JBL', 'Sennheiser']
shoes = list(range(4))
audio = list(range(4, 8))
model = nn.Embedding(len(items), 3, device=device)  # Option A: rows ARE learnable embeddings
opt = torch.optim.Adam(model.parameters(), lr=0.04)

def cosine(i, j):
    with torch.no_grad():
        e = F.normalize(model.weight, dim=1)
        return (e[i] @ e[j]).item()

def display(tag):
    print(f'\n{tag}')
    print('Nike–Adidas cosine:', f'{cosine(0,1):.3f}')
    print('Nike–Sony cosine:  ', f'{cosine(0,4):.3f}')
    with torch.no_grad():
        for name, vec in zip(items, model.weight):
            print(f'  {name:12s} [{vec[0].item():+.3f}, {vec[1].item():+.3f}]')

display('BEFORE training')

# Build all ordered positive pairs within each group.
# For each anchor, choose two distinct negatives from the other group.
examples = []
for group, neg_group in [(shoes, audio), (audio, shoes)]:
    for anchor in group:
        for positive in group:
            if positive == anchor:
                continue
            # Deterministic negatives, vary their indices across examples.
            j = (anchor + positive) % 4
            examples.append((anchor, positive, neg_group[j], neg_group[(j+1)%4]))

batch = torch.tensor(examples, dtype=torch.long, device=device)
for epoch in range(301):
    # Shape: [24,4,2] = (anchor, positive, negative1, negative2)
    vectors = F.normalize(model(batch), dim=-1)
    anchor = vectors[:, 0:1, :]                  # [24,1,2]
    candidates = vectors[:, 1:, :]              # [24,3,2]
    logits = (anchor * candidates).sum(-1) / 0.2  # [24,3]
    target = torch.zeros(len(batch), dtype=torch.long, device=device)
    loss = F.cross_entropy(logits, target)  # InfoNCE: positive is candidate 0
    opt.zero_grad()
    loss.backward()
    opt.step() # directly updates nn.Embedding.weight rows
    if epoch in (0, 50, 150, 300):
        print(f'epoch {epoch:3d} | InfoNCE loss {loss.item():.4f}')

display('AFTER training')
