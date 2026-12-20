# Exp011 follow-up — Published SMES routing equations

This run compares six new SMES variants with the original Exp011 controls on the same KuaiRand-Pure cohorts. The new gate pools task probabilities as in SMES equations 10–11. The balanced variants use per-task selection frequencies and masked probabilities as in equations 16–18. Both model families continue to execute each selected expert block once per request.

We held the compact encoder, eight-block pool, seeds 42–44, feature cutoff, 12-epoch training schedule, straight-through gradient and CPU dispatch fixed. The matched balance strength is .02. This is a check of the routing and balancing equations on our benchmark. The published KuaiRand-1K model scale and optimized GPU kernel are outside this comparison.

## Randomized traffic

Macro BCE is the seed mean. Latencies in ms are medians of seed-level percentiles for the same timed requests within each seed. The two heterogeneous routers use their 40% validation targets.

| Policy | Macro BCE ↓ | Single p50 | Single p95 | Batch 1,024 p50 | Batch 1,024 p95 | Like passes |
|---|---:|---:|---:|---:|---:|---:|
| Always E3 | .35880 | 1.08 | 1.28 | 9.94 | 10.82 | 3/3 |
| Wider cascade | .35733 | 1.21 | 1.86 | 9.22 | 10.45 | 2/3 |
| Direct Embedding 59 | .35781 | 1.04 | 1.52 | 9.61 | 10.77 | 0/3 |
| Original balanced independent top-4 | .35917 | 1.89 | 2.18 | 7.53 | 8.60 | 0/3 |
| Original balanced shared + private top-4 | .35989 | 1.66 | 1.89 | 7.60 | 8.81 | 0/3 |
| Published gate + penalty, top-4 | .36152 | 1.65 | 1.88 | 7.52 | 8.79 | 0/3 |

The published gate plus penalty at top-4 achieved the lowest randomized BCE among the six new variants. Both heterogeneous routers retained lower macro BCE and lower single-request p50 and p95 than that variant. It retained faster batch p50 and p95. None of the six new variants passed both randomized like guardrails in any seed.

At top-4, adding the published penalty lowered randomized macro BCE by .00136 compared with the same published gate without the penalty (paired 95% CI −.00167 to −.00104). The resulting model still had higher BCE than the matched original shared-plus-private top-4 by .00164 (CI +.00132 to +.00196). Its gaps to the wider cascade and direct router were +.00420 (CI +.00364 to +.00473) and +.00371 (CI +.00318 to +.00428), respectively.

On standard traffic, the new variants' best observed macro BCE was .41923 (published gate without the penalty, top-3), versus .41710 for the wider cascade and .41689 for direct. That top-3 setting and both routers passed the like guardrails in all three seeds. The top-3 setting had a faster batch p50 (6.55 ms) than either router (8.02 and 8.56 ms).

The cohorts were reused. Standalone E3, Compact, the original sparse controls and the routers were remeasured along with the newly trained variants. Saved control weights, cohort fingerprints, calibration coefficients and macro BCE were checked against the preceding run.

- [Aggregate results](results/summary.csv)
- [Per-seed results](results/per_seed.csv)
- [Paired user-cluster intervals](results/paired_intervals.csv)
- [Validation-locked operating points](results/locked_summary.csv)
- [Configuration and checkpoint metadata](results/report.json)
