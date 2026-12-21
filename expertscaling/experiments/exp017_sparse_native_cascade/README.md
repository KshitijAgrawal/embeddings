# Exp017 — Compact-to-sparse-native-MMoE cascade

This follow-up measures two inference decisions on the same KuaiSAR-small requests. The cascade decides whether to acquire behavioral history. The sparse MMoE selects which expert blocks to run after encoding that history.

| Policy | History acquisition | Expert execution |
| --- | --- | --- |
| Always dense | Every request | All eight blocks |
| Always sparse | Every request | Three shared blocks and one private selection per task, with repeated selections executed once |
| Compact → dense | Validation-locked 40% target | All eight blocks on upgraded requests |
| Compact → sparse | Validation-locked 40% target | Sparse expert selection on upgraded requests |

The benchmark replays the exact Exp016 Compact, dense MMoE, and dense router for seeds 42–44 and verifies their checkpoint hashes, test BCE, and history rates. The sparse MMoE starts from the same seed-specific initialization and uses the same training schedule and chronological data splits as the dense MMoE. Its calibration and gain router are fitted on their designated development windows. Each always-on arm shares its heavy checkpoint and calibration with its corresponding cascade. Thresholds are selected on validation and applied unchanged on test.

## Measurement

All four policies are timed on the same 400 single-request and 84 batch-size-1,024 trials per seed, with the order interleaved. Timing includes in-process feature assembly and lookup, routing, model work and writeback. The measured platform is a four-thread CPU. Each reported timing is the median of the seed-level percentiles. Quality and compute columns average over seeds. Macro BCE pairs each policy on the same 60,000 requests. The 95% intervals are percentile intervals over 10,000 paired whole-user draws, conditional on the three fitted seeds. Earlier experiments inspected this test window.

`active_model_flops_per_request` estimates arithmetic from executed model paths. It includes affine dot products, padded history attention products, and expert output mixing, with two operations per multiply-add. It excludes bias, activations, normalization, calibration, top-k, indexing, lookups, memory traffic, and other runtime work. The sparse count uses the observed union of blocks selected across tasks, including only requests that invoke the MMoE. The expert-only column is a subset of the model estimate. History counts and dispatch overhead are reported through their own measurements.

## Results

| Policy | Test history | Active blocks/request | Active kFLOPs/request | Macro BCE | Single p50/p95 (ms) | Batch 1,024 p50/p95 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Always dense | 100.00% | 8.00 | 358.30 | 0.46184 | 2.04 / 2.51 | 19.08 / 22.51 |
| Always sparse | 100.00% | 5.50 | 327.11 | 0.46191 | 2.65 / 3.22 | 22.42 / 27.24 |
| Compact → dense | 36.74% | 2.94 | 144.45 | 0.46029 | 0.65 / 3.05 | 12.99 / 16.58 |
| Compact → sparse | 36.78% | 1.98 | 132.58 | 0.46052 | 0.64 / 3.63 | 15.38 / 19.61 |

The sparse cascade improved macro BCE by −0.00139 [−0.00251, −0.00032] against always-sparse and passed the like guardrails in three of three seeds. Compared with the dense cascade, it used 8.2% fewer estimated model FLOPs, had 18.4% higher batch p50, and increased macro BCE by +0.00022 [+0.00005, +0.00041].

See the [summary](results/summary.csv), [per-seed results](results/per_seed.csv), [paired intervals](results/paired_intervals.csv), and [run report](results/report.json). The archived reporter field `e3_fraction` denotes the heavy call fraction, which equals the measured native MMoE history rate in this experiment.

## Reproduce

Copy this folder to `expertscaling/experiments/exp017_sparse_native_cascade`, with Exp015 and Exp016 in their corresponding experiment directories. Use the existing CPU Python environment. From this folder, point to the prepared Exp013 cohorts and to a full local run from Exp016 (with its saved checkpoints):

```powershell
$repo = (Resolve-Path ../..).Path
python -B -u run_sparse_cascade.py --repo $repo --cohorts ./prepared --dense-run ./exp016-run --output ./rerun
```

Pass `--exp015` or `--exp016` if the source folders live outside the repository. The companion Exp016 README explains how to prepare the cohorts and train the dense reference. Keep the dataset and model weights local. Each fresh run saves the sparse MMoE, sparse router, cutoff, calibration and scorecards.
