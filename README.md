# Learning Embeddings & Recommendation Models with PyTorch

A hands-on, CPU-friendly learning project exploring how embeddings evolve into recommendation models—from a tiny contrastive-learning example to matrix factorization, behavioral-history pooling, candidate-aware attention, and learned **Query / Key / Value (Q/K/V)** projections.

The objective is **to understand the mathematics, training, and tradeoffs**, not to build a production-ready movie recommendation service.

## What this project covers

1. **Trainable embeddings:** `nn.Embedding`, dot products, cosine similarity, contrastive loss, and gradient updates.
2. **Matrix factorization (MF):** User/movie embeddings, global mean, user/movie biases, and rating prediction.
3. **Neural recommendation:** Compare MF with an MLP interaction branch.
4. **Movie genres:** Encode metadata using shared trainable genre embeddings.
5. **User-mean experiment:** Compare observed per-user mean ratings with learned user biases.
6. **Behavioral histories:** Aggregate embeddings of movies previously rated 4 or 5 stars.
7. **Candidate-aware attention:** Use the candidate movie to assign different weights to items in a user's history.
8. **Learned Q/K/V:** Train separate projection matrices for matching and aggregating historical information.

## Requirements

- Python 3.10+ (recommended)
- [PyTorch](https://pytorch.org/get-started/locally/)
- MovieLens 100K dataset (for the MovieLens scripts)
- CPU is sufficient; no GPU is required

Install PyTorch:

```powershell
python -m pip install torch
```

## Dataset setup

Download **MovieLens 100K** from [GroupLens](https://grouplens.org/datasets/movielens/100k/), and extract the `ml-100k` directory next to the Python scripts.

Expected layout:

```text
embeddings/
├── README.md
├── .gitignore
├── train_tiny_embeddings_cpu.py
├── train_movielens_cpu.py
├── train_movielens_mlp.py
├── train_movielens_user_means.py
├── train_movielens_history.py
├── train_movielens_attention.py
├── train_movielens_qkv.py
└── ml-100k/                  # local dataset; not committed to Git
    ├── u1.base
    ├── u1.test
    └── u.item
```

**Dataset:** MovieLens 100K contains 100,000 movie ratings on a 1–5 scale from 943 users across 1,682 movies. Respect the GroupLens dataset's usage and attribution terms. The dataset is intentionally excluded via `.gitignore`.
We will train a model which predicts the rating of a movie for a particular user.

## Run the experiments

Run commands from the project directory, for example:

```powershell
cd C:\Users\agraw\projects\embeddings
```

### 1. Small contrastive embedding example

```powershell
python train_tiny_embeddings_cpu.py
```

Trains two-dimensional embeddings for a small synthetic set of products, using positive/negative pairs and cross-entropy (InfoNCE-style) loss. A good place to start when learning how embedding rows receive gradients.

### 2. Matrix factorization baseline

```powershell
python train_movielens_cpu.py --dim 16
```

Predicts a user's rating of a movie using learned user and movie embeddings plus bias terms.

### 3. Compare MF and MLP

```powershell
python train_movielens_mlp.py --model mf --dim 16
python train_movielens_mlp.py --model mlp --dim 16
```

The scripts explore dot-product inductive bias versus neural interaction layers. See the source for each specific variant; the scripts are successive learning experiments rather than one unified framework.

### 4. User-mean ratings

```powershell
python train_movielens_user_means.py --model mf --dim 16
```

Tests replacing the global-mean-plus-learned-user-bias component with each user's mean rating, calculated using the training split only.

### 5. User history: mean pooling

```powershell
python train_movielens_history.py --model mf --dim 16 --history-weight 1.0
```

Builds a history vector by averaging embeddings of movies the user rated **4 or 5** in the training split. The rating being predicted is excluded from its own training history.

### 6. Candidate-aware attention

```powershell
python train_movielens_attention.py --model mf --dim 16 --history-weight 1.0 --history-mode mean
python train_movielens_attention.py --model mf --dim 16 --history-weight 1.0 --history-mode attention
```

Instead of averaging each historical movie equally, attention computes candidate-to-history similarities, applies softmax, and takes a weighted sum of history embeddings.

### 7. Learned Q/K/V projections

```powershell
python train_movielens_qkv.py --model mf --dim 16 --history-weight 1.0 --history-mode qkv
```

For an in-script comparison with unprojected attention:

```powershell
python train_movielens_qkv.py --model mf --dim 16 --history-weight 1.0 --history-mode attention
```

The Q/K/V variant uses three shared trainable linear layers (`W_q`, `W_k`, `W_v`) to transform movie embeddings, rather than storing separate Q/K/V embeddings per movie.

## Model intuition

The most developed models build a rating prediction from several scalar terms:

```text
predicted rating
  = global training mean
  + user bias
  + movie bias
  + user · movie embedding (matrix factorization)
  + weighted genre-preference score
  + weighted history-attention score
```

The history term is built in stages:

**Mean pooling:**

\[
h_u = \frac{1}{|H_u^+|}\sum_{j\in H_u^+}e_j
\]

**Candidate-aware attention:**

\[
a_{j\mid u,m} = \operatorname{softmax}_j\left(\mathrm{scale}\cdot e_m^\top e_j\right),\qquad
h_{u,m}=\sum_j a_{j\mid u,m}e_j
\]

**Projected Q/K/V attention:**

\[
q_m=W_Q e_m,\quad k_j=W_K e_j,\quad v_j=W_V e_j
\]

\[
a_{j\mid u,m}=\operatorname{softmax}_j\left(\mathrm{scale}\cdot q_m^\top k_j\right),\qquad
h_{u,m}=\sum_j a_{j\mid u,m}v_j
\]

The resulting history vector is converted to a **scalar** through a dot product with the candidate movie embedding. That scalar is then added to the other rating-prediction components. All trainable embeddings and projection matrices receive gradients through backpropagation.

These are **single-head, candidate-aware history-attention experiments**, not full Transformer models.

## Experimental results

Selected results from local experiments with 16-dimensional embeddings:

| Model / experiment | Best validation RMSE ↓ | Test RMSE ↓ |
|---|---:|---:|
| MF baseline | 0.920 | 0.934 |
| MF + genres (coefficient 0.2) | 0.917 | 0.927 |
| MF + genres + user-mean replacement | 0.924 | 0.938 |
| MF + genres + mean positive-history pooling (weight 1.0) | 0.913 | **0.922** |
| MF + genres + candidate-aware attention (learned scale) | 0.913 | 0.924 |
| MF + genres + learned Q/K/V attention | **0.911** | 0.923 |

**Interpretation:** History-based features improved on the initial MF baseline in these runs. Learned Q/K/V produced the lowest *observed validation* RMSE, while simple mean pooling had the lowest *observed test* RMSE. Differences are small and are **not** evidence that one architecture is reliably superior.

### Evaluation methodology and caveats

- In the later scripts, the official 80K `u1.base` training records are split into **72K training** and **8K validation** examples with a fixed split seed. The official `u1.test` contains **20K** examples.
- Training minimizes **Huber loss**; evaluation reports **RMSE** in rating stars.
- Validation RMSE selects the best checkpoint via early stopping.
- Positive histories are constructed from training examples only; when evaluating a *training* interaction, that target is excluded from its own history.
- Some scripts use `u1.test` throughout the exploratory process. Although each script evaluates its test set only after checkpoint selection, the same test split has been consulted across many experiments. Therefore the reported test numbers are **exploratory, not a fresh unbiased final holdout assessment**.
- Comparisons above are primarily single runs; verify improvements across seeds or an additional untouched holdout before drawing conclusions.
- Rating regression is not the same as click-through-rate prediction, candidate retrieval, or online recommendation evaluation.

## Key takeaways

- **Dot-product MF is a strong baseline** for small explicit-feedback datasets.
- **More neural layers do not automatically help.** Extra flexibility can introduce optimization or generalization issues without adding new information.
- **Metadata and interaction histories introduce useful structure**, but their contribution needs to be evaluated rather than assumed.
- **Attention is candidate-aware:** different candidate movies can attend to different historical movies.
- **Q/K/V projections are shared transformations.** They learn how to match and aggregate embeddings; their outputs are not separate stored movie-ID tables.
- **Autograd handles the entire computation graph**, so training on one user–movie rating can also update the embeddings of historical movies involved in that prediction.

## Future experiments

- Evaluate multiple random seeds and an untouched final holdout.
- Diagnose attention selectivity and inspect which historical items receive the highest weights.
- Try rating-aware histories, time-aware histories, and sequential modeling.
- Explore two-tower retrieval, multi-task learning, and graph-based collaborative filtering.

## Notes

This is a personal educational repository. The scripts are intentionally small and readable, favoring transparency about tensor shapes, loss functions, and gradient flow over production-scale performance.
