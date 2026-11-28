# Multi-Task Learning: Short-Video Engagement Prediction

A hands-on, CPU-friendly PyTorch project exploring **multi-task learning (MTML)** with a **shared-bottom neural network** on the public **KuaiRand-Pure** recommendation dataset.

This folder is part of a larger machine-learning experiments repository. Its learning goal is to understand **how multiple prediction tasks share parameters, exchange useful learning signals, and potentially interfere with one another**—then extend the baseline toward architectures such as MMoE and PLE.

## Tasks and data

The model predicts three binary engagement outcomes for a user–video interaction:

| Target column | Model output | Notes |
| --- | --- | --- |
| `is_click` | Probability of click / valid play | Label interpretation depends on the feed interface in KuaiRand. |
| `is_like` | Probability of a like | Rare positive event (~1.8% in this run's training sample). |
| `long_view` | Probability of a long view | Binary engagement label. |

**Dataset:** [KuaiRand](https://kuairand.com/) / KuaiRand-Pure, using `log_standard_4_08_to_4_21_pure.csv` from the extracted download. The script searches for this CSV recursively under `data/`.

The current experiment uses only **`user_id` and `video_id` as input features**. It reads `time_ms` solely to order records chronologically. **No outcome columns are used as input features.**

## Folder layout

```text
embeddings/
├── multitask/
│   ├── README.md
│   ├── .gitignore
│   ├── train_mtml.py
│   └── data/                         # Downloaded dataset (not committed)
│       └── KuaiRand-Pure/
│           └── data/
│               └── log_standard_4_08_to_4_21_pure.csv
└── ...                              # Earlier MovieLens embedding experiments
```

## Setup (Windows PowerShell)

From the `multitask` directory:

```powershell
cd C:\Users\agraw\projects\embeddings\multitask
python -m pip install torch pandas numpy scikit-learn
python train_mtml.py --rows 200000 --epochs 8
```

The dataset is expected somewhere under `multitask/data/`. Download it from [KuaiRand](https://kuairand.com/) or its [Zenodo archive](https://zenodo.org/records/10439422) and extract it there.

Other options:

```powershell
python train_mtml.py --rows 200000 --epochs 20
python train_mtml.py --rows 200000 --epochs 8 --dim 32
python train_mtml.py --rows 0 --epochs 8  # Load the full available CSV
python train_mtml.py --help
```

> The script runs on CPU, setting PyTorch to at most four threads. Loading the full CSV may require more memory and time than the 200k-row experiment.

## Architecture: shared-bottom MTML

```text
user_id ──> User embedding [D] ────┐
                                    ├── concat [2D]
video_id ─> Video embedding [D] ───┘
                                          │
                                 Linear(2D -> 64) + ReLU
                                          │
                                 Linear(64 -> 32) + ReLU
                                          │
                              Shared representation [32]
                                 /         |          \
                                /          |           \
                       Click head      Like head    Long-view head
                       Linear(32,1)    Linear(32,1) Linear(32,1)
                           |               |             |
                        Click logit     Like logit    Long-view logit
                           |               |             |
                       BCEWithLogits  BCEWithLogits  BCEWithLogits
                                \          |          /
                                 Sum three task losses
                                          │
                                     backward()
                                          │
                                Adam updates shared
                               parameters and all heads
```

### Exact model implementation

`SharedBottomMTML` uses:

- `nn.Embedding(num_users, dim)` and `nn.Embedding(num_videos, dim)`.
- Concatenation of embeddings: `[batch, 2 * dim]`.
- Shared MLP: `Linear(2 * dim, 64)`, ReLU, `Linear(64, 32)`, ReLU.
- Three independent `Linear(32, 1)` heads in `nn.ModuleDict`.
- `forward()` returns **three raw logits** in the order `[is_click, is_like, long_view]`, shape `[batch, 3]`.
- `torch.sigmoid(logits)` is used to turn logits into probabilities for reporting, not before the training loss.

With `dim=16` and the sampled ID vocabulary shown in the initial run, the model has **494,579 trainable parameters**, most of which belong to the embedding tables.

### Multi-task loss and gradients

For each binary target, the model uses binary cross-entropy with logits:

```python
per_task_losses = torch.nn.functional.binary_cross_entropy_with_logits(
    logits, targets, reduction="none"
).mean(dim=0)  # [3]: click BCE, like BCE, long-view BCE

loss = per_task_losses.sum()  # Equal task coefficients of 1
optimizer.zero_grad()
loss.backward()
optimizer.step()
```

Mathematically:

```text
L_total = L_click + L_like + L_long_view
```

Each task head receives gradients from **its own task**. The shared MLP and user/video embeddings receive the **sum of gradients from all three tasks**.

Equal coefficients do **not** guarantee equal gradient magnitudes, equal task difficulty, or equal task performance. In particular, likes are much rarer than the other positive labels.

### Evaluation

The script:

1. Reads the selected columns, drops missing/invalid labels, and optionally samples rows with a fixed seed.
2. Sorts by `time_ms` and splits the resulting rows chronologically: **80% train / 10% validation / 10% test**.
3. Trains with mini-batches using Adam, batch size 2048, learning rate 0.001, weight decay `1e-5` by default.
4. Selects the checkpoint with the **lowest sum of validation BCE** over the epochs requested.
5. Reports per-task **binary cross-entropy (BCE)** and **ROC AUC** on validation and test.

ROC AUC of 0.5 is approximately random ranking; higher values indicate better separation of positive and negative examples. BCE also reflects probability quality. **BCE magnitudes across tasks should not be compared without accounting for their different base rates.**

`--rows 200000` samples across the complete log before sorting; it is not necessarily the first 200k events in chronological order. User/video ID mappings are built from the sampled rows across all splits; target labels are not used to construct mappings. User/video IDs absent from training may therefore have embeddings that were not trained.

## First experiment: 200,000 rows, 8 epochs

Command:

```powershell
python train_mtml.py --rows 200000 --epochs 8
```

Data: 160,000 training rows, 20,000 validation rows, 20,000 test rows; 23,678 unique user IDs and 6,965 video IDs in the sampled data.

Training positive rates:

| Task | Positive rate |
| --- | ---: |
| `is_click` | 45.619% |
| `is_like` | 1.794% |
| `long_view` | 33.211% |

Best validation checkpoint was **epoch 8** (the final epoch tried), with total validation BCE **1.4417**.

| Task | Validation AUC (epoch 8) | Test ROC AUC | Test BCE |
| --- | ---: | ---: | ---: |
| Click / valid play | 0.6126 | 0.6217 | 0.6663 |
| Like | 0.5363 | 0.5349 | 0.0936 |
| Long view | 0.6160 | 0.6279 | 0.6083 |

**Interpretation:** Click and long-view tasks show improving validation AUC across eight epochs. The rare like task is harder to discriminate (test AUC ~0.535). These observations do **not** by themselves establish negative transfer or gradient conflict; further controlled comparisons would be necessary. Since validation continued improving at epoch 8, this run does not identify an optimal stopping epoch.

## What to learn next

1. **Loss weighting:** Try task coefficients, track each task's AUC and BCE, and inspect per-task gradients in the shared MLP.
2. **Gradient alignment:** Calculate per-task gradient norms and cosine similarities on the same batch to see when shared updates reinforce or oppose one another.
3. **MMoE (Multi-gate Mixture-of-Experts):** Replace the single shared bottom with multiple experts and task-specific gates; retain the same three labels and comparable evaluation.
4. **PLE (Progressive Layered Extraction):** Explore a mixture of shared and task-specific expert pathways.
5. **Stronger evaluation:** Compare against short single-task baselines if needed to verify whether multi-task training helps; use repeated seeds and evaluate the impact of richer pre-interaction features.

## Limitations

- Only ID embeddings are used, leaving many potentially useful video/user/context features unused.
- The three outcomes are modeled with separate sigmoids and **no explicit dependencies or consistency constraints** between their probabilities.
- The full sampled set defines ID vocabulary; IDs that appear only after the train cutoff may have untrained embeddings.
- Sampling rows across a date range and then sorting does not reconstruct every user's complete interaction history.
- One run is an exploratory result, not evidence of production-grade accuracy or statistically significant task differences.
- The project is for learning multi-task architectures; it is **not** a production deployment.

## References

- [KuaiRand dataset](https://kuairand.com/)
- [Dataset archive on Zenodo](https://zenodo.org/records/10439422)
- `train_mtml.py` in this folder is the source of truth for the architecture and CLI arguments.
