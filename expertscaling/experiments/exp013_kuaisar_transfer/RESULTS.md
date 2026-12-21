# KuaiSAR-small held-out results

These results use 60,000 recommendation requests from May 30–31, 2023 and three independently trained model seeds (42–44). BCE and realized call rates are means across seeds. Each latency is the median seed-level percentile, in milliseconds. Batch latency covers 1,024 requests.

| Policy | Heavy calls | Macro BCE ↓ | Click BCE | Like BCE | Long-view BCE | Like guardrail | Single p50 | Single p95 | Batch p50 | Batch p95 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Always-heavy | 100.0% | 0.46186 | 0.66848 | 0.12246 | 0.59464 | 3/3 | 1.02 | 1.33 | 8.81 | 10.38 |
| Always-compact | 0.0% | 0.46486 | 0.67007 | 0.12717 | 0.59733 | 0/3 | 0.34 | 0.45 | 2.62 | 3.18 |
| Balanced SMES top-4 | — | 0.46806 | 0.67676 | 0.12789 | 0.59953 | 0/3 | 1.59 | 2.05 | 7.71 | 9.40 |
| Wider cascade, 40% target | 36.9% | 0.46101 | 0.66733 | 0.12223 | 0.59348 | 3/3 | 0.58 | 1.83 | 7.66 | 9.56 |
| Wider cascade, 55% target | 48.9% | 0.46126 | 0.66734 | 0.12256 | 0.59389 | 2/3 | 0.70 | 1.85 | 8.97 | 10.43 |
| Direct-59, 40% target | 37.6% | 0.46152 | 0.66811 | 0.12180 | 0.59466 | 3/3 | 0.66 | 1.57 | 8.15 | 9.95 |
| Direct-59, 55% target | 43.6% | 0.46136 | 0.66790 | 0.12178 | 0.59441 | 3/3 | 0.96 | 1.57 | 8.45 | 10.47 |

- The wider cascade at the 40% validation target had the lowest macro BCE. It improved on always-heavy by 0.00085 and stayed within the like guardrail in all seeds. The realized heavy-call rate was 36.9%. It reduced single p50 and batch p50/p95. Single p95 increased from 1.33 to 1.83 ms.
- Direct-59 at the 40% target also passed the like guardrail in every seed and improved mean macro BCE. Its single p95 was 1.57 ms. At both 40% targets, the batch p50 improvement and the single p95 increase occurred in all three seeds.
- Balanced SMES top-4 ran faster in 1,024-request batches than always-heavy and had higher BCE for all three tasks. Both 40%-target routers had lower macro and per-task BCE than this SMES configuration.
- The wider cascade’s 55% target increased realized calls to 48.9%, with higher macro BCE and slower timing across all four columns relative to its 40% target. These are temporal held-out results on sampled recommendation logs, with the dataset-specific 18-second long-view label and one CPU benchmark configuration.

[Summary CSV](results/summary.csv) · [Per-seed CSV](results/per_seed.csv) · [Run report](results/report.json) · [Reproduction instructions](README.md)

[Paired user-cluster BCE intervals](CONFIDENCE.md) quantify the uncertainty in the wider cascade's macro and task-level differences.
