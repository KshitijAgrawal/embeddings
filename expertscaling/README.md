# ExpertScaling — heterogeneous complexity and adaptive computation for multi-task recommendation

## Research question
When does extra model complexity improve prediction quality for a specific user–item pair and task, and can a low-cost router predict that marginal benefit at materially lower average inference cost?

## Current status
- `exp001_complexity_baseline`: **synthetic** data only. Do not treat these values as KuaiRand results. Three models: weighted task-specific dot product; small MLP; deeper MLP with elementwise product and absolute difference. Click, like, long-view targets.
- Real KuaiRand-Pure CSV is **not bundled**. Run on your own local file before drawing conclusions.
- A richer history-based expensive model is **proposed but not yet implemented**.

## Layout
- `configs/`: versioned experiment YAML/JSON for seeds, model sizes, splits, optimizer and budgets.
- `data/raw/`: external datasets; never commit large source CSVs. `data/processed/`: derived deterministic temporal splits and histories; do not commit large files.
- `src/data/`: leakage-safe data loading, chronological histories; `src/models/`: low, medium, and high experts; `src/training/`: training loops; `src/evaluation/`: metrics, cost, ablations; `src/routing/`: future selective compute policies.
- `experiments/expNNN_name/`: config, seed-level logs and checkpoints/metadata for **one hypothesis**; use a new directory for each protocol change.
- `results/tables/`: merged summary CSV; `results/figures/`: plots; `results/profiles/`: CPU timing and MAC breakdown; `results/predictions/`: out-of-fold logits/losses for future router study (may be very large).
- `papers/`: read research PDFs; `notes/`: hypotheses, paper notes, experiment register; `tests/`: leakage and correctness checks.

## Reproduce synthetic baseline
From repository root (with torch, numpy, pandas, scikit-learn installed):

```powershell
python src/training/benchmark_expert_complexity.py --rows 140000 --synthetic-regime mixed --seed 42 --epochs 12 --output experiments/exp001_complexity_baseline/reproduced.json
```

Run real KuaiRand-Pure, if its source CSV is available locally:

```powershell
python src/training/benchmark_expert_complexity.py --data data/raw/log_standard_4_08_to_4_21_pure.csv --rows 200000 --epochs 20 --output experiments/exp001_complexity_baseline/kuairand_200k_seed42.json
```

**Caution**: the current benchmark randomly subsamples source rows before sorting by timestamp. Before using history as a feature, switch to contiguous chronological event loading and construct histories from events *strictly preceding* each target. The baseline also selects model checkpoints by the sum of task BCEs; rare task PR-AUC should be separately reported.

## Core principles
1. Stage 1 characterizes **quality vs cost**; do **not** force equal inference cost across expert classes.
2. Always use the same train/validation/test records across expert classes, with multiple seeds and equal tuning rigor.
3. Distinguish extra features (e.g. history) from extra computation. Also test low/medium/high models **with the same input information** so improvements can be attributed correctly.
4. In a deployed cascade, costly experts must not execute merely to calculate router decisions. Measure realized latency and the router's own overhead.
5. Router training needs independent out-of-sample expert errors; reserve validation for choosing policies and an untouched temporal test split for final claims.
