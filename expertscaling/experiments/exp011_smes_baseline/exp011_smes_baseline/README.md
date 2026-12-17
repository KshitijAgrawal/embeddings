# Exp011 — Run the SMES-style comparison

Copy this folder into `expertscaling/experiments/`. See [PROTOCOL.md](PROTOCOL.md) for what the experiment tests. The runners can also be launched directly from this folder before copying it.

## What runs

- Dense MMoE, independent per-task top-k, and shared-plus-private selection use the same compact input features, backbone, expert blocks, task heads, initialization seed, minibatch order, and training budget.
- The default comparison sweeps k = 2, 3, and 4 over eight experts. Both sparse gates are trained with and without the same optional cross-task load penalty. Shared-plus-private reserves k−1 shared slots and one private slot per task. The shared selection score is the average of the task gate logits.
- Training evaluates all expert blocks to give the hard gates a straight-through gradient. Serving executes only the union of the selected blocks, with one execution per selected expert/request pair. This experiment measures inference sparsity. It does not measure a sparse training speedup.
- The real-data run loads and checks the Exp010 calibrated Compact and E3 and the wider shared and Direct Embedding 59 checkpoints. It sweeps both routers over six validation call-rate targets and locks the operating point for each measured batch-latency cap. Like-guardrail passers are preferred on validation. A feasible fallback is identified when it misses a guardrail, and an unreachable cap stays empty.
- The Exp011 models train on the Exp010 Compact pilot's early split. Each model fits a separate per-task affine calibration on Exp010 controller-train. Controller-validation selects operating points. The standard and randomized test cohorts get a shared timing session per seed and cohort. Public SMES scores and industrial latency use a different protocol.

## Verify the implementation

Use CPU PyTorch, NumPy, pandas, SciPy, scikit-learn, threadpoolctl, and PyYAML in the ExpertScaling environment. Run these commands from this folder.

```powershell
python -B test_sparse_experts.py
python -B run_experiment.py --smoke --output ./scratch-smoke
```

The focused tests check dense-masked parity, actual execution counts, finite gate gradients, and validation selection. The smoke run trains and calibrates all default local model variants on synthetic data. It exercises scoring, timing, checkpointing, and CSV exports. Its latency is for wiring checks only.

## Run the matched KuaiRand-Pure experiment

Set `$assets` to the existing Exp010 reproduction workspace's `outputs` directory. It needs the `models` bundle, the Exp002 aligned prediction archive and manifest, and the Exp003–007 and Exp009 scripts and cohort artifacts used by Exp010. Keep the original directory layout. The Exp010 source, pilot checkpoints, direct and wider router checkpoints, and calibration reports default to `$assets/exp010_expert_heterogeneity`. Pass `--exp010` with a different folder if necessary.

```powershell
$assets = 'C:/Users/agraw/Documents/Codex/2026-11-28/referenced-chatgpt-conversation-this-is-an/outputs'
$data = 'C:/Users/agraw/projects/embeddings/expertscaling/data/KuaiRand-Pure/data'
python -B -u run_experiment.py --outputs $assets `
  --early "$data/log_standard_4_08_to_4_21_pure.csv" `
  --standard "$data/log_standard_4_22_to_5_08_pure.csv" `
  --random "$data/log_random_4_22_to_5_08_pure.csv" `
  --output ./results/full
```

Use a new or empty output folder for each run. The full design runs 13 trained variants per seed for up to 12 epochs each, across seeds 42–44, with 400 batch-1 and 84 batch-1,024 timing trials. For a wiring pilot, change the output folder and add `--seeds 42 --epochs 1 --top-k 2 --single-trials 10 --batch-trials 4`. Treat abbreviated runs as engineering checks. Run full benchmarks on an otherwise idle machine.

## Read the results

| File | Contents |
|---|---|
| `report.json` | Configuration, environment, checkpoints and hashes, fingerprints, calibration, validation selections, and individual measurements. |
| `per_seed.csv` | Quality and all four latency percentiles for every timed policy and cohort. |
| `summary.csv` | Seed-mean quality, median of each seed-level timing percentile, like guardrail counts, and expert usage. |
| `locked_frontier.csv` | Validation-locked operating points, their held-out latency and guardrails, and realized cap status. |
| `locked_summary.csv` | Aggregate operating points by cohort, family, and cap, with the number of seeds contributing to each point. |
| `paired_intervals.csv` | Paired user-cluster intervals against E3, matched independent and balancing controls, and validation-locked systems where both are available. Negative BCE differences favor the first policy. |
| `checkpoints/` | Per-seed model weights. Read model settings and affine calibration from the report to reload a checkpoint. |

Each comparison uses the same requests within a seed. The user-cluster bootstrap samples users jointly across the paired seed cohorts and reports the number of contributing seeds. A held-out cap miss or absent comparator limits what the selected point can establish.
