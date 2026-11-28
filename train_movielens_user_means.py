"""MovieLens 100K: user-mean-centered matrix factorization vs. MLP (CPU).

Folder layout:
  train_movielens_mlp.py
  ml-100k/u1.base
  ml-100k/u1.test
  ml-100k/u.item

Examples:
  python train_movielens_mlp.py --model mf --dim 16
  python train_movielens_mlp.py --model mlp --dim 16

This experiment uses each user's TRAINING mean rating as the prediction baseline,
and splits the official 80K training records into 72K training and 8K validation records. The official 20K test split is evaluated only once,
after selecting the best epoch with validation RMSE.
"""

import argparse
import copy
import csv
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

DATA_FOLDER = Path(__file__).resolve().parent / "ml-100k"
NUM_USERS = 943
NUM_MOVIES = 1682


def ensure_data():
    required = ("u1.base", "u1.test", "u.item")
    missing = [name for name in required if not (DATA_FOLDER / name).is_file()]
    if missing:
        raise SystemExit(
            f"MovieLens data not found in {DATA_FOLDER}\n"
            f"Missing: {', '.join(missing)}\n"
            "Extract ml-100k next to this Python script."
        )
    print(f"Using local MovieLens dataset: {DATA_FOLDER}")
    return DATA_FOLDER


def read_ratings(path):
    users, movies, ratings = [], [], []
    with path.open(encoding="ascii") as file:
        for user, movie, rating, timestamp in csv.reader(file, delimiter="\t"):
            users.append(int(user) - 1)  # Dataset IDs start at 1
            movies.append(int(movie) - 1)
            ratings.append(float(rating))
    return TensorDataset(
        torch.tensor(users, dtype=torch.long),
        torch.tensor(movies, dtype=torch.long),
        torch.tensor(ratings, dtype=torch.float32),
    )


def read_titles(path):
    titles = {i: f"Movie {i + 1}" for i in range(NUM_MOVIES)}
    with path.open(encoding="latin-1") as file:
        for row in csv.reader(file, delimiter="|"):
            if row:
                titles[int(row[0]) - 1] = row[1]
    return titles


def load_movie_genres(data_dir):
    genre_matrix = torch.zeros(
        (NUM_MOVIES, 19),
        dtype=torch.float32
    )

    with open(
        data_dir / "u.item",
        encoding="latin-1"
    ) as file:
        for line in file:
            fields = line.strip().split("|")

            movie_id = int(fields[0]) - 1
            genres = [int(x) for x in fields[5:24]]

            genre_matrix[movie_id] = torch.tensor(
                genres,
                dtype=torch.float32
            )

    return genre_matrix



class MovieRecommender(nn.Module):
    def __init__(self, dim, mean_rating, model_type, genre_matrix, user_means):
        super().__init__()
        self.model_type = model_type
        self.user_embeddings = nn.Embedding(NUM_USERS, dim)
        self.movie_embeddings = nn.Embedding(NUM_MOVIES, dim)
        self.genre_embeddings = nn.Embedding(19, dim)
        self.movie_bias = nn.Embedding(NUM_MOVIES, 1)
        self.register_buffer("global_mean", torch.tensor(float(mean_rating)))
        self.register_buffer("genre_matrix", genre_matrix)
        self.register_buffer("user_means", user_means)

        nn.init.normal_(self.user_embeddings.weight, std=0.1)
        nn.init.normal_(self.movie_embeddings.weight, std=0.1)
        nn.init.zeros_(self.movie_bias.weight)

        if model_type == "mlp":
            # Concatenate two dim-sized embeddings => 2*dim inputs.
            # The MLP outputs an additional learned scalar interaction score.
            self.mlp = nn.Sequential(
                nn.Linear(2 * dim, 64),
                nn.ReLU(),
                nn.Linear(64, 32),
                nn.ReLU(),
                nn.Linear(32, 1),
            )
            # Initially keep the MLP contribution small so the initial scale
            # resembles the matrix-factorization baseline.
            nn.init.normal_(self.mlp[-1].weight, mean=0.0, std=0.001)
            nn.init.zeros_(self.mlp[-1].bias)

    def forward(self, user_ids, movie_ids):
        user_vec = self.user_embeddings(user_ids)    # [batch, dim]
        movie_vec = self.movie_embeddings(movie_ids) # [batch, dim]

        # Get genre indicators for each movie in the batch
        genres = self.genre_matrix[movie_ids]
        # Get all 19 trainable genre embeddings
        genre_vectors = self.genre_embeddings.weight
        # Sum the genre embeddings for each movie
        genre_sum = genres @ genre_vectors
        # Divide by the number of genres
        genre_count = genres.sum(dim=1, keepdim=True).clamp(min=1)
        genre_mean = genre_sum / genre_count
        # Add genre representation to movie ID embedding
        #movie_vector = movie_vec + genre_mean
        genre_score = (user_vec * genre_mean).sum(dim=1)

        dot_product = (user_vec * movie_vec).sum(dim=1)  # [batch]
        score = dot_product + 0.2*genre_score

        if self.model_type == "mlp":
            combined = torch.cat([user_vec, movie_vec], dim=1)  # [batch, 2*dim]
            mlp_score = self.mlp(combined).squeeze(1)           # [batch]
            score = dot_product + mlp_score
        return (
            self.user_means[user_ids]
            + self.movie_bias(movie_ids).squeeze(1)
            + score
        )


def rmse(model, dataset):
    model.eval()
    with torch.no_grad():
        users, movies, actual = dataset.tensors
        predicted = model(users, movies)
        return torch.sqrt(torch.mean((predicted - actual) ** 2)).item()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["mf", "mlp"], default="mlp")
    parser.add_argument("--dim", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--patience", type=int, default=6)
    parser.add_argument("--delta", type=float, default=1.1)
    parser.add_argument("--weight-decay", type=float, default=0.0001)
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--user", type=int, default=101)
    args = parser.parse_args()
    if args.dim <= 0 or args.epochs <= 0 or args.patience <= 0 or args.delta <= 0:
        parser.error("--dim, --epochs, --patience and --delta must be positive")
    if args.weight_decay < 0 or args.lr <= 0:
        parser.error("--weight-decay must be nonnegative and --lr must be positive")
    if not 1 <= args.user <= NUM_USERS:
        parser.error("--user must be between 1 and 943")

    torch.manual_seed(42)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    folder = ensure_data()
    full_train = read_ratings(folder / "u1.base")
    test = read_ratings(folder / "u1.test")
    titles = read_titles(folder / "u.item")
    genre_matrix = load_movie_genres(folder)

    print("Genre matrix shape:", genre_matrix.shape)
    print("Star Wars genres:", genre_matrix[49])

    # Fixed 90/10 split of the official 80K training records, using a fixed seed.
    generator = torch.Generator().manual_seed(123)
    order = torch.randperm(len(full_train), generator=generator)
    train_idx, val_idx = order[:72000], order[72000:]

    def subset(indices):
        return TensorDataset(*(col[indices] for col in full_train.tensors))

    train, val = subset(train_idx), subset(val_idx)
    train_mean = train.tensors[2].mean().item()

    # Compute user-specific rating means strictly from training data.
    # Validation and test ratings never contribute to these statistics.
    train_users, _, train_ratings = train.tensors
    user_sums = torch.zeros(NUM_USERS, dtype=torch.float32)
    user_counts = torch.zeros(NUM_USERS, dtype=torch.float32)
    user_sums.scatter_add_(0, train_users, train_ratings)
    user_counts.scatter_add_(0, train_users, torch.ones_like(train_ratings))
    user_means = user_sums / user_counts.clamp(min=1)
    user_means = torch.where(
        user_counts > 0, user_means, torch.full_like(user_means, train_mean)
    )
    baseline = torch.sqrt(torch.mean((test.tensors[2] - train_mean) ** 2)).item()
    model = MovieRecommender(args.dim, train_mean, args.model, genre_matrix, user_means)
    optimizer = torch.optim.Adam(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )
    loader = DataLoader(train, batch_size=2048, shuffle=True)

    print(f"Model: {args.model.upper()} | embedding dimension: {args.dim}")
    print(f"Training: {len(train):,}; validation: {len(val):,}; test: {len(test):,}")
    print(f"Users: {NUM_USERS:,}; movies: {NUM_MOVIES:,}")
    print(f"Trainable parameters: {sum(p.numel() for p in model.parameters()):,}")
    print(f"Huber delta: {args.delta}; Adam weight_decay: {args.weight_decay}; lr: {args.lr}")
    print(f"Constant-rating baseline TEST RMSE ({train_mean:.2f} stars): {baseline:.3f}")
    print("\nEpoch | Train RMSE | Validation RMSE")

    best_val = float("inf")
    best_epoch = 0
    best_state = None
    for epoch in range(1, args.epochs + 1):
        model.train()
        for users, movies, ratings in loader:
            predicted = model(users, movies)
            loss = torch.nn.functional.huber_loss(predicted, ratings, delta=args.delta)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        val_error = rmse(model, val)
        if val_error < best_val - 0.0001:
            best_val = val_error
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
        if epoch == 1 or epoch % 3 == 0 or epoch == args.epochs:
            print(f"{epoch:5d} | {rmse(model, train):10.3f} | {val_error:15.3f}")
        if epoch - best_epoch >= args.patience:
            print(f"Early stopping at epoch {epoch} (no validation improvement for {args.patience} epochs)")
            break

    # Restore the model selected using VALIDATION data, not TEST data.
    model.load_state_dict(best_state)
    print(f"\nBest epoch: {best_epoch}; best validation RMSE: {best_val:.3f}")
    print(f"Final TEST RMSE (evaluated once): {rmse(model, test):.3f}")

    user_idx = args.user - 1
    seen = set(full_train.tensors[1][full_train.tensors[0] == user_idx].tolist())
    model.eval()
    with torch.no_grad():
        candidates = torch.tensor([i for i in range(NUM_MOVIES) if i not in seen])
        users = torch.full_like(candidates, user_idx)
        predictions = model(users, candidates)
        best = torch.topk(predictions, min(10, len(candidates))).indices.tolist()
        print(f"\nTop 10 predicted movies for user {args.user} (excluding all u1.base ratings):")
        for rank, loc in enumerate(best, 1):
            movie_idx = candidates[loc].item()
            print(f"{rank:2d}. {titles[movie_idx]:45.45s} predicted rating: {predictions[loc].item():.2f}")

        # Nearest neighbors are an embedding diagnostic, not ranking-model predictions.
        normalized = torch.nn.functional.normalize(model.movie_embeddings.weight, dim=1)
        anchor_idx = next((i for i, title in titles.items() if title == "Star Wars (1977)"), None)
        if anchor_idx is not None:
            similarities = normalized @ normalized[anchor_idx]
            similarities[anchor_idx] = -2
            neighbors = torch.topk(similarities, 5).indices.tolist()
            print("\nNearest raw movie embeddings to Star Wars (1977) (cosine similarity):")
            for i in neighbors:
                print(f"  {titles[i]:45.45s} {similarities[i].item():+.3f}")
    print("\nNote: This is rating prediction, not a click or ranking model.")
    print("Validation and test splits are distinct; no test labels are used for training or checkpoint choice.")


if __name__ == "__main__":
    main()
