"""Beginner-friendly MovieLens 100K embedding model. CPU only.

Install: python -m pip install torch
Run:     python train_movielens_cpu.py
Optional: python train_movielens_cpu.py --user 101

Data source: GroupLens MovieLens 100K (research use restrictions in README).
"""

import argparse
import csv
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

# Expected layout:
#   your-folder/
#       train_movielens_cpu.py
#       ml-100k/
#           u1.base
#           u1.test
#           u.item
DATA_FOLDER = Path(__file__).resolve().parent / "ml-100k"
NUM_USERS = 943
NUM_MOVIES = 1682


def ensure_data():
    """Use the existing ml-100k folder next to this script; never download."""
    required = ("u1.base", "u1.test", "u.item")
    missing = [name for name in required if not (DATA_FOLDER / name).is_file()]
    if missing:
        raise SystemExit(
            f"MovieLens data not found in: {DATA_FOLDER}\n"
            f"Missing files: {', '.join(missing)}\n"
            "Extract ml-100k next to this Python script so those files are directly inside ml-100k."
        )
    print(f"Using local MovieLens dataset: {DATA_FOLDER}")
    return DATA_FOLDER


def read_ratings(path):
    """Rows are user ID, movie ID, rating, UNIX timestamp (tab-separated)."""
    user_ids, movie_ids, ratings = [], [], []
    with path.open(encoding="ascii") as file:
        reader = csv.reader(file, delimiter="\t")
        for user, movie, stars, timestamp in reader:
            # Dataset IDs are 1-based; PyTorch embeddings use 0-based indices.
            user_ids.append(int(user) - 1)
            movie_ids.append(int(movie) - 1)
            ratings.append(float(stars))
    return (
        torch.tensor(user_ids, dtype=torch.long),
        torch.tensor(movie_ids, dtype=torch.long),
        torch.tensor(ratings, dtype=torch.float32),
    )


def read_titles(path):
    """u.item uses Latin-1 encoding and pipe-separated fields."""
    titles = {i: f"Movie {i + 1}" for i in range(NUM_MOVIES)}
    with path.open(encoding="latin-1") as file:
        for row in csv.reader(file, delimiter="|"):
            if row:
                titles[int(row[0]) - 1] = row[1]
    return titles


class MovieRecommender(nn.Module):
    def __init__(self, embedding_dim=32, average_rating=3.5):
        super().__init__()
        # Option A: one learned vector per user and per movie.
        self.user_embeddings = nn.Embedding(NUM_USERS, embedding_dim)
        self.movie_embeddings = nn.Embedding(NUM_MOVIES, embedding_dim)
        # Biases learn that some users rate high and some films are broadly popular.
        self.user_bias = nn.Embedding(NUM_USERS, 1)
        self.movie_bias = nn.Embedding(NUM_MOVIES, 1)
        self.register_buffer("global_mean", torch.tensor(float(average_rating)))

        nn.init.normal_(self.user_embeddings.weight, std=0.1)
        nn.init.normal_(self.movie_embeddings.weight, std=0.1)
        nn.init.zeros_(self.user_bias.weight)
        nn.init.zeros_(self.movie_bias.weight)

    def forward(self, user_ids, movie_ids):
        user_vectors = self.user_embeddings(user_ids)   # [batch, 32]
        movie_vectors = self.movie_embeddings(movie_ids)  # [batch, 32]
        compatibility = (user_vectors * movie_vectors).sum(dim=1)  # [batch]
        return (
            self.global_mean
            + self.user_bias(user_ids).squeeze(1)
            + self.movie_bias(movie_ids).squeeze(1)
            + compatibility
        )


def rmse(model, dataset):
    model.eval()
    with torch.no_grad():
        users, movies, actual = dataset.tensors
        predicted = model(users, movies)
        return torch.sqrt(torch.mean((predicted - actual) ** 2)).item()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--user", type=int, default=101, help="MovieLens user ID (1–943)")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--dim", type=int, default=32)
    args = parser.parse_args()
    if not 1 <= args.user <= NUM_USERS:
        parser.error("--user must be between 1 and 943")

    torch.manual_seed(42)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    folder = ensure_data()
    train = TensorDataset(*read_ratings(folder / "u1.base"))
    test = TensorDataset(*read_ratings(folder / "u1.test"))
    titles = read_titles(folder / "u.item")

    train_mean = train.tensors[2].mean().item()
    baseline = torch.sqrt(torch.mean((test.tensors[2] - train_mean) ** 2)).item()
    model = MovieRecommender(args.dim, train_mean)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01, weight_decay=0.0001)
    loader = DataLoader(train, batch_size=2048, shuffle=True)

    print(f"Training ratings: {len(train):,}; test ratings: {len(test):,}")
    print(f"Users: {NUM_USERS:,}; movies: {NUM_MOVIES:,}; embedding dimensions: {args.dim}")
    print(f"Trainable parameters: {sum(p.numel() for p in model.parameters()):,}")
    print(f"Baseline test RMSE (always predict {train_mean:.2f}): {baseline:.3f}")
    print("\nEpoch | Train RMSE | Test RMSE")

    for epoch in range(1, args.epochs + 1):
        model.train()
        for user_ids, movie_ids, ratings in loader:
            predicted = model(user_ids, movie_ids)     # Forward pass
            #loss = torch.mean((predicted - ratings) ** 2)  # Mean squared error
            loss = torch.nn.functional.huber_loss(predicted, ratings, delta=1.1) #huber loss
            optimizer.zero_grad()                     # Reset gradients
            loss.backward()                           # Compute gradients
            optimizer.step()                          # Update embeddings and biases

        if epoch == 1 or epoch % 3 == 0 or epoch == args.epochs:
            print(f"{epoch:5d} | {rmse(model, train):10.3f} | {rmse(model, test):9.3f}")

    user_idx = args.user - 1
    seen = set(train.tensors[1][train.tensors[0] == user_idx].tolist())
    model.eval()
    with torch.no_grad():
        candidates = torch.tensor([i for i in range(NUM_MOVIES) if i not in seen])
        users = torch.full_like(candidates, user_idx)
        predictions = model(users, candidates)
        best = torch.topk(predictions, 10).indices.tolist()

        print(f"\nTop 10 predicted movies for user {args.user} (not in their TRAIN ratings):")
        for rank, loc in enumerate(best, 1):
            movie_idx = candidates[loc].item()
            print(f"{rank:2d}. {titles[movie_idx]:45.45s} predicted rating: {predictions[loc].item():.2f}")

        # Cosine similarity is one way to inspect the learned movie vectors.
        # These are unnormalized trained vectors, not hand-authored genre labels.
        movie_vectors = torch.nn.functional.normalize(model.movie_embeddings.weight, dim=1)
        anchor_name = "Star Wars (1977)"
        anchor_idx = next((i for i, t in titles.items() if t == anchor_name), None)
        if anchor_idx is not None:
            similarities = movie_vectors @ movie_vectors[anchor_idx]
            similarities[anchor_idx] = -2
            neighbors = torch.topk(similarities, 5).indices.tolist()
            print(f"\nNearest movie embeddings to {anchor_name} (cosine similarity):")
            for i in neighbors:
                print(f"  {titles[i]:45.45s} {similarities[i].item():+.3f}")

    print("\nNote: This learns ratings from user/movie IDs; it does not learn from movie plots or genres.")
    print("The u1.test split is used for evaluation only (not gradient updates).")


if __name__ == "__main__":
    main()
