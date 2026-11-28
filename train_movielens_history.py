"""MovieLens 100K: user-interaction-history pooling (CPU).

Folder layout:
  train_movielens_mlp.py
  ml-100k/u1.base
  ml-100k/u1.test
  ml-100k/u.item

Examples:
  python train_movielens_history.py --model mf --dim 16 --history-weight 0.2
  python train_movielens_history.py --model mf --dim 16 --history-weight 0

This experiment splits the official 80K training records into 72K training
and 8K validation records. The official 20K test split is evaluated only once,
after selecting the best epoch with validation RMSE.

Positive history: movies rated >= 4 in the 72K training split only.
During training, the target positive interaction is excluded from its own history.
Validation/test use the complete 72K training history (never their labels).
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
    def __init__(self, dim, mean_rating, model_type, genre_matrix, history_users, history_movies, history_weight):
        super().__init__()
        self.model_type = model_type
        self.history_weight = history_weight
        self.user_embeddings = nn.Embedding(NUM_USERS, dim)
        self.movie_embeddings = nn.Embedding(NUM_MOVIES, dim)
        self.genre_embeddings = nn.Embedding(19, dim)
        self.user_bias = nn.Embedding(NUM_USERS, 1)
        self.movie_bias = nn.Embedding(NUM_MOVIES, 1)
        self.register_buffer("global_mean", torch.tensor(float(mean_rating)))
        self.register_buffer("genre_matrix", genre_matrix)

        # These IDs come ONLY from the 72K training examples with ratings >= 4.
        self.register_buffer("history_users", history_users)
        self.register_buffer("history_movies", history_movies)
        counts = torch.bincount(history_users, minlength=NUM_USERS).float()
        self.register_buffer("history_counts", counts)
        positive_mask = torch.zeros((NUM_USERS, NUM_MOVIES), dtype=torch.bool)
        positive_mask[history_users, history_movies] = True
        self.register_buffer("positive_mask", positive_mask)

        nn.init.normal_(self.user_embeddings.weight, std=0.1)
        nn.init.normal_(self.movie_embeddings.weight, std=0.1)
        nn.init.zeros_(self.user_bias.weight)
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

    def forward(self, user_ids, movie_ids, exclude_training_target=False):
        user_vec = self.user_embeddings(user_ids)      # [batch, dim]
        movie_vec = self.movie_embeddings(movie_ids)   # [batch, dim]

        genres = self.genre_matrix[movie_ids]         # [batch, 19]
        genre_mean = (genres @ self.genre_embeddings.weight) / (
            genres.sum(dim=1, keepdim=True).clamp(min=1)
        )
        genre_score = (user_vec * genre_mean).sum(dim=1)
        dot_product = (user_vec * movie_vec).sum(dim=1)
        score = dot_product + 0.2 * genre_score

        # A history vector is the mean of *shared movie-ID embeddings* for
        # movies this user previously rated >=4 in the TRAINING split.
        # No extra history-embedding table is needed.
        if self.history_weight != 0:
            all_history_movies = self.movie_embeddings(self.history_movies)
            history_sums = torch.zeros_like(self.user_embeddings.weight)
            history_sums = history_sums.index_add(
                0, self.history_users, all_history_movies
            )
            history_sum = history_sums[user_ids]       # [batch, dim]
            history_count = self.history_counts[user_ids]  # [batch]

            if exclude_training_target:
                # Remove the current positive training interaction, preventing
                # the model from seeing the target item in its own history.
                target_is_positive = self.positive_mask[user_ids, movie_ids]
                history_sum = history_sum - (
                    target_is_positive.unsqueeze(1) * movie_vec
                )
                history_count = history_count - target_is_positive.float()

            history_vec = history_sum / history_count.clamp(min=1).unsqueeze(1)
            history_score = (history_vec * movie_vec).sum(dim=1)
            score = score + self.history_weight * history_score

        if self.model_type == "mlp":
            combined = torch.cat([user_vec, movie_vec], dim=1)
            mlp_score = self.mlp(combined).squeeze(1)
            score = score + mlp_score  # Keep the genre and history branches.

        return (
            self.global_mean
            + self.user_bias(user_ids).squeeze(1)
            + self.movie_bias(movie_ids).squeeze(1)
            + score
        )


def rmse(model, dataset, exclude_training_target=False):
    model.eval()
    with torch.no_grad():
        users, movies, actual = dataset.tensors
        predicted = model(users, movies, exclude_training_target=exclude_training_target)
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
    parser.add_argument("--history-weight", type=float, default=0.2,
                        help="Coefficient on history-to-candidate dot product; 0 disables history")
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
    baseline = torch.sqrt(torch.mean((test.tensors[2] - train_mean) ** 2)).item()
    # Build history exclusively from the 72K training partition.
    tr_users, tr_movies, tr_ratings = train.tensors
    is_positive = tr_ratings >= 4.0
    history_users = tr_users[is_positive]
    history_movies = tr_movies[is_positive]
    model = MovieRecommender(
        args.dim, train_mean, args.model, genre_matrix,
        history_users, history_movies, args.history_weight
    )
    optimizer = torch.optim.Adam(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )
    loader = DataLoader(train, batch_size=2048, shuffle=True)

    print(f"Model: {args.model.upper()} | embedding dimension: {args.dim}")
    print(f"History: {len(history_movies):,} positive ratings (>=4), weight={args.history_weight}")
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
            predicted = model(users, movies, exclude_training_target=True)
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
            print(f"{epoch:5d} | {rmse(model, train, exclude_training_target=True):10.3f} | {val_error:15.3f}")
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
    print("History comes only from training ratings; positive targets are removed during training.")
    print("Validation and test splits are distinct; no test labels are used for training or checkpoint choice.")


if __name__ == "__main__":
    main()
