"""MovieLens 100K: mean pooling vs. candidate-aware attention (CPU).

Folder layout:
  train_movielens_mlp.py
  ml-100k/u1.base
  ml-100k/u1.test
  ml-100k/u.item

Examples:
  python train_movielens_attention.py --model mf --dim 16 --history-weight 1 --history-mode mean
  python train_movielens_attention.py --model mf --dim 16 --history-weight 1 --history-mode attention

This experiment splits the official 80K training records into 72K training
and 8K validation records. The official 20K test split is evaluated only once,
after selecting the best epoch with validation RMSE.

Positive history: movies rated >= 4 in the 72K training split only.
During training, the target positive interaction is excluded from its own history.
Validation/test use the complete 72K training history (never their labels).
Attention uses candidate embeddings as queries and historical movie embeddings as
keys/values, without additional learned projection matrices.
"""

import argparse
import copy
import csv
import math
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
    def __init__(self, dim, mean_rating, model_type, genre_matrix, history_users, history_movies, history_weight, history_mode="attention"):
        super().__init__()
        self.model_type = model_type
        self.history_weight = history_weight
        self.history_mode = history_mode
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
        self.log_attention_scale = nn.Parameter(torch.tensor(0.0))

        # NEW: padded list of positive-history movie IDs for every user.
        # Shape: [943, max_history_length]. Valid entries are identified by
        # history_valid, so movie ID 0 can safely serve as padding too.
        # This is needed because attention must inspect EACH historical movie.
        per_user = [[] for _ in range(NUM_USERS)]
        for u, m in zip(history_users.tolist(), history_movies.tolist()):
            per_user[u].append(m)
        max_len = max(1, max(len(movies) for movies in per_user))
        padded = torch.zeros((NUM_USERS, max_len), dtype=torch.long)
        valid = torch.zeros((NUM_USERS, max_len), dtype=torch.bool)
        for u, movies in enumerate(per_user):
            if movies:
                padded[u, :len(movies)] = torch.tensor(movies)
                valid[u, :len(movies)] = True
        self.register_buffer("padded_history_movies", padded)
        self.register_buffer("history_valid", valid)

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

        if self.history_weight != 0:
            if self.history_mode == "mean":
                # ORIGINAL CODE: candidate-independent mean of positive movies.
                all_history_movies = self.movie_embeddings(self.history_movies)
                history_sums = torch.zeros_like(self.user_embeddings.weight)
                history_sums = history_sums.index_add(
                    0, self.history_users, all_history_movies
                )
                history_sum = history_sums[user_ids]
                history_count = self.history_counts[user_ids]

                if exclude_training_target:
                    target_is_positive = self.positive_mask[user_ids, movie_ids]
                    history_sum = history_sum - (
                        target_is_positive.unsqueeze(1) * movie_vec
                    )
                    history_count = history_count - target_is_positive.float()

                history_vec = history_sum / history_count.clamp(min=1).unsqueeze(1)
            else:
                # NEW CODE: candidate-aware scaled dot-product attention.
                # Each candidate sees its own user's positive movie history.
                history_ids = self.padded_history_movies[user_ids]  # [B, H]
                valid = self.history_valid[user_ids]                  # [B, H]
                if exclude_training_target:
                    # Prevent the rating being predicted from revealing itself.
                    valid = valid & (history_ids != movie_ids.unsqueeze(1))

                history_items = self.movie_embeddings(history_ids)  # [B, H, D]
                # Query = candidate movie, keys/values = history movies.
                raw_similarity = (
                    history_items * movie_vec.unsqueeze(1)
                ).sum(dim=2)  # math.sqrt(movie_vec.shape[1])        # [B, H]

                scale = self.log_attention_scale.exp()
                similarity = raw_similarity * scale

                # Padding and target items must have zero attention weight.
                similarity = similarity.masked_fill(~valid, -1e9)
                weights = torch.softmax(similarity, dim=1)          # [B, H]
                weights = weights * valid.float()
                # Handles users with zero valid historical positives.
                weights = weights / weights.sum(dim=1, keepdim=True).clamp_min(1e-9)
                history_vec = (
                    weights.unsqueeze(2) * history_items
                ).sum(dim=1)                                      # [B, D]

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
        # Attention creates [batch, history_length, dim] intermediate tensors.
        # Evaluate in chunks so the entire 72K training set fits on a CPU.
        squared_error = 0.0
        for start in range(0, len(users), 512):
            end = start + 512
            predicted = model(users[start:end], movies[start:end],
                              exclude_training_target=exclude_training_target)
            squared_error += ((predicted - actual[start:end]) ** 2).sum().item()
        return math.sqrt(squared_error / len(users))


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
    parser.add_argument("--history-weight", type=float, default=1.0,
                        help="Coefficient on history-to-candidate dot product; 0 disables history")
    parser.add_argument("--history-mode", choices=["mean", "attention"], default="attention",
                        help="Mean pooling (old) or candidate-aware attention (new)")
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
        history_users, history_movies, args.history_weight, args.history_mode
    )
    optimizer = torch.optim.Adam(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )
    loader = DataLoader(train, batch_size=2048, shuffle=True)

    print(f"Model: {args.model.upper()} | embedding dimension: {args.dim}")
    print(f"History: {len(history_movies):,} positive ratings (>=4), weight={args.history_weight}, mode={args.history_mode}")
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
            optimizer.zero_grad()
            # Keep the original 2048-example optimizer batch, but process
            # attention in smaller chunks to reduce peak CPU memory use.
            chunk_size = 256 if args.history_mode == "attention" and args.history_weight != 0 else len(users)
            for start in range(0, len(users), chunk_size):
                end = start + chunk_size
                predicted = model(users[start:end], movies[start:end],
                                  exclude_training_target=True)
                loss = torch.nn.functional.huber_loss(predicted, ratings[start:end],
                                                      delta=args.delta)
                (loss * ((end - start) / len(users))).backward()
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
    print("DEBUG: Running updated script", flush=True)
    print("Learned attention scale:",
      model.log_attention_scale.exp().item(),
      flush=True)
    print(f"\nBest epoch: {best_epoch}; best validation RMSE: {best_val:.3f}")
    print(f"Final TEST RMSE (evaluated once): {rmse(model, test):.3f}")
    print("Learned attention scale:", model.log_attention_scale.exp().item())

    # Inspect attention for User 101
    model.eval()
    user_idx = 100  # User 101, zero-indexed

    with torch.no_grad():
        history_ids = model.padded_history_movies[user_idx]
        history_valid = model.history_valid[user_idx]

        candidates = ["Star Wars (1977)", "Titanic (1997)"]

        for candidate_name in candidates:
            # Find the candidate movie ID
            movie_idx = next(
                i for i, title in titles.items()
                if title == candidate_name
            )

            candidate_vec = model.movie_embeddings.weight[movie_idx]

            # Exclude the candidate itself from history
            valid = history_valid & (history_ids != movie_idx)
            valid_ids = history_ids[valid]

            if len(valid_ids) == 0:
                print("No history for", candidate_name)
                continue

            history_vecs = model.movie_embeddings(valid_ids)

            # Same attention calculation as forward()
            similarity = (
                history_vecs * candidate_vec
            ).sum(dim=1)

            scale = model.log_attention_scale.exp()
            weights = torch.softmax(similarity * scale, dim=0)

            top_weights, top_indices = torch.topk(
                weights, min(5, len(weights))
            )

            print(f"\nCandidate: {candidate_name}")
            print(f"History size: {len(valid_ids)}")
            print(f"Uniform weight: {1 / len(valid_ids):.4f}")
            print(f"Maximum attention: {weights.max().item():.4f}")

            for weight, idx in zip(top_weights, top_indices):
                movie_id = valid_ids[idx].item()
                print(f"  {titles[movie_id]:45s} {weight.item():.4f}")


    user_idx = args.user - 1
    seen = set(full_train.tensors[1][full_train.tensors[0] == user_idx].tolist())
    model.eval()
    with torch.no_grad():
        candidates = torch.tensor([i for i in range(NUM_MOVIES) if i not in seen])
        users = torch.full_like(candidates, user_idx)
        predictions = torch.cat([
            model(users[i:i+256], candidates[i:i+256])
            for i in range(0, len(candidates), 256)
        ])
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
    print("History comes only from training ratings; target items are excluded during training.")
    print("Validation and test splits are distinct; no test labels are used for training or checkpoint choice.")


if __name__ == "__main__":
    main()
