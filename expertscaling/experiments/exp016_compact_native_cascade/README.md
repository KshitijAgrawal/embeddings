# Exp016 — Compact-to-native-MMoE cascade

This experiment tests whether a cascade can benefit from selectively calling a dense native MMoE. The always-on arm and the cascade share the exact same independently trained MMoE checkpoint and per-task calibration within each seed. Upgraded requests use the MMoE's predictions for all three tasks.

| Policy | Inputs and serving path |
| --- | --- |
| Always-on native MMoE | Reads cheap features and event history on every request. A shared attention encoder feeds eight expert MLPs, with dense task-specific gates. |
| Compact-to-native cascade at 40% | Runs Compact on cheap features. A newly trained gain router reads Compact's three calibrated logits, two seen-ID flags, and eight summary statistics. Fetches and encodes history only when the cutoff is exceeded. |
| Random-to-native at 40% | Runs Compact and uses a fixed request hash to decide whether to acquire history and call the same native MMoE. |
| Always Compact | Reads cheap features only and returns Compact's calibrated predictions. |

## Training and evaluation

- This run uses the [Exp013 KuaiSAR-small preparation](../exp013_kuaisar_transfer/README.md) and the [Exp015 native architecture](../exp015_native_mmoe/README.md). Compact and the MMoE start from fresh initializations for seeds 42, 43, and 44. No earlier model weights, calibrators, or routers are loaded.
- Train and select the two predictors using the model-training and model-validation windows. Fit each model's per-task logit calibration on the separate calibration window. On the following router-training window, fit a width-42 gain head on the per-task difference between Compact and native MMoE BCE. Score by the maximum predicted gain, select the router checkpoint by macro BCE gain at the 40% target on router validation, and lock the cutoff before scoring the test window. The hash control's cutoff is also locked on validation.
- Quality uses the same 60,000 test requests for every policy. Macro BCE averages click, like and long-view BCE equally. Like GAUC weights a user's within-user AUC by the number of test requests and includes only users with both likes and non-likes. The paired 95% intervals use 10,000 whole-user draws with both policies aligned on every row and the three fitted seeds held fixed. The test window has been examined in earlier experiments, so this is an exploratory comparison.
- Timing includes local feature assembly, history lookup, model inference and routing as applicable, with four CPU threads. Policies are interleaved on 400 common batch-size-1 trials and 84 common batch-size-1,024 trials per seed. Each timing column is the median of the three seed-level percentiles, in milliseconds per request or per entire batch. These timings describe local execution.
- The like guardrail permits up to +0.001 like BCE and down to −0.005 like AP versus always-on native MMoE. CSV field `e3_fraction` comes from the common reporter and denotes native MMoE call rate here.

## Results

| Policy | Test history | Macro BCE ↓ | Like BCE ↓ | Like AP ↑ | Like GAUC ↑ |
| --- | ---: | ---: | ---: | ---: | ---: |
| Always-on native MMoE | 100.00% | 0.46184 | 0.12390 | 0.12938 | 0.51077 |
| Compact-to-native cascade | 36.74% | 0.46029 | 0.12340 | 0.13674 | 0.51599 |
| Random-to-native | 40.24% | 0.46372 | 0.12586 | 0.11215 | 0.49513 |
| Always Compact | 0.00% | 0.46486 | 0.12717 | 0.12047 | 0.50109 |

| Paired difference (cascade minus always-on) | Estimate | 95% interval |
| --- | ---: | ---: |
| Macro BCE | −0.00155 | [−0.00270, −0.00046] |
| Like GAUC | +0.00522 | [−0.00686, +0.01754] |

The cascade achieved 40.00% on validation in each seed and 36.22–37.76% on test. It lowered macro BCE by 0.34% relative to always-on native MMoE and passed both like guardrails in all three seeds. The like GAUC point estimate was higher and its interval includes zero. The BCE interval covers 7,264 test users. Like GAUC covers 840 users with mixed like labels and 13,400 requests.

| Policy | Single request p50 (ms) | Single request p95 (ms) | Batch 1,024 p50 (ms) | Batch 1,024 p95 (ms) |
| --- | ---: | ---: | ---: | ---: |
| Always-on native MMoE | 2.527 | 3.282 | 23.191 | 26.754 |
| Compact-to-native cascade | 0.806 | 3.721 | 15.855 | 18.738 |
| Random-to-native | 0.698 | 3.613 | 15.994 | 18.914 |
| Always Compact | 0.487 | 0.685 | 3.586 | 4.286 |

On the Intel Core i7-8565U CPU with four threads and PyTorch 2.9.0, the cascade reduced single-request p50 by 68%, batch p50 by 32%, and batch p95 by 30%. Single-request p95 rose 13%. An upgraded request pays for Compact and routing before running the MMoE, and the p95 measure includes such requests. This demonstrates selective history acquisition with native MMoE as the heavy predictor on this KuaiSAR-small test window.

See the [summary CSV](results/summary.csv), [per-seed CSV](results/per_seed.csv), [ranking CSV](results/ranking_summary.csv), [paired intervals](results/paired_intervals.csv), and [run report](results/report.json). The scorecard was verified against the original per-seed timings and checkpoints after correcting the numerical tolerance for the GAUC consistency check.

## Reproduce

Copy this folder to `expertscaling/experiments/exp016_compact_native_cascade` and keep Exp015 at `expertscaling/experiments/exp015_native_mmoe`. Use the existing ExpertScaling CPU Python environment with PyTorch, NumPy, pandas, SciPy, scikit-learn and threadpoolctl. From this experiment directory:

```powershell
$repo = (Resolve-Path ../..).Path
$log = "$repo/data/KuaiSAR/KuaiSAR_final/rec_inter.csv"
python -B -u "$repo/experiments/exp013_kuaisar_transfer/prepare_data.py" $log ./prepared
python -B -u run_cascade.py --repo $repo --cohorts ./prepared --output ./rerun
```

If the exact Exp013 cohorts are already prepared, pass their directory to `--cohorts`. Use an empty directory for `--output`, and pass `--exp015` if Exp015 lives outside the repository. The run verifies prepared-cohort checksums and saves fresh checkpoints, training metadata, validation cutoffs, calibration coefficients, and scorecards. Keep the dataset and trained weights local.
