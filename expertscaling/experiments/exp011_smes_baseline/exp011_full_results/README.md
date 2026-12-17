# Exp011 — Full benchmark results

**Bottom line.** On randomized traffic, the wider shared cascade lowered batch latency and improved average prediction quality versus E3. It increased both single-request latencies and passed the like guardrails in two of three seeds. The SMES-style model used fewer expert blocks than independent routing. At top-2 its quality improved on standard traffic and declined on randomized traffic.

## What Each Setup Does

Exp010 trained the Compact and E3 predictors and the two routers between them. Exp011 trained a separate family of dense and sparse models, then timed those alongside the Exp010 policies in the same benchmark. The dataset is KuaiRand-Pure. Standard traffic comes from the standard exposure log. Randomized traffic comes from the random-exposure log. Both test cohorts were reused from Exp010.

| Setup | What executes for a request |
|---|---|
| Always Compact | The cheap predictor runs on every request using IDs and compact behavior summaries. |
| Always E3 | The richer predictor runs on every request using interaction history and attention. This is the quality reference. |
| Wider shared cascade | Runs Compact first. A shared gain head uses Compact's scores and cheap context to decide whether E3 should replace all three scores. |
| Direct Embedding 59 | Uses cheap context and embeddings to choose Compact or E3 before running either predictor. |
| Dense MMoE | Executes all eight internal expert blocks. Each task mixes their outputs. |
| Independent top-k | Each task chooses k blocks independently. A block selected by multiple tasks executes once per request. |
| SMES-style shared + private top-k | All tasks share k−1 selections. Each task chooses one additional block. A block selected by multiple tasks executes once per request. |
| Load-balanced variants | Train either sparse design with an extra penalty for uneven expert use. These variants keep the same inference rule. |

Exp011 tested k = 2, 3, and 4 with and without load balancing for both sparse designs. Together with dense MMoE, that gives 13 newly trained configurations. With two standalone controls and six validation call-rate targets for each Exp010 router, the benchmark timed 27 policies. The tables below show the main comparisons and the strongest randomized BCE setting from each sparse family. [Every timed policy](summary.csv)

## How To Read The Numbers

- **Single-request p50** is the median time for one request with batch size 1. **Single-request p95** is the time within which 95% of those trials finished.
- **Batch p50 and p95** measure how long the whole batch of 1,024 requests took. All four latency columns are in milliseconds. The benchmark measures local CPU inference, including feature lookup, routing, and model execution.
- **Macro BCE** averages prediction error over click, like, and long view. Lower is better. **Like guardrails** require like BCE to rise by at most .001 and like average precision to fall by at most .005 versus calibrated E3 on the same cohort and seed.
- Quality is the mean across seeds 42–44. Each displayed latency is the median of its three seed-level percentiles.
- **BCE improvement vs. E3** is the percentage reduction in mean macro BCE relative to always E3 on the same cohort, using the unrounded values. Positive means lower BCE. Negative means higher BCE.

## Randomized Traffic

| Setup | Macro BCE ↓ | BCE improvement vs. E3 | Single p50 (ms) | Single p95 (ms) | Batch 1,024 p50 (ms) | Batch 1,024 p95 (ms) | Like guardrails |
|---|---:|---:|---:|---:|---:|---:|---:|
| Always Compact | .36719 | -2.34% | 0.26 | 0.40 | 1.35 | 2.00 | 0/3 |
| Always E3 | .35880 | 0.00% | 0.79 | 1.12 | 8.77 | 10.44 | 3/3 |
| Wider cascade, 40% validation target | .35733 | +0.41% | 1.09 | 1.67 | 7.78 | 10.33 | 2/3 |
| Direct router, 40% validation target | .35781 | +0.27% | 0.77 | 1.40 | 7.78 | 10.43 | 0/3 |
| Dense MMoE | .36592 | -1.99% | 0.82 | 1.22 | 3.54 | 5.01 | 0/3 |
| Independent top-2 | .36253 | -1.04% | 1.15 | 1.65 | 5.46 | 7.10 | 0/3 |
| Shared + private top-2 | .36287 | -1.14% | 1.02 | 1.45 | 5.23 | 7.73 | 0/3 |
| Independent top-4, balanced | .35917 | -0.10% | 1.39 | 1.98 | 7.04 | 8.92 | 0/3 |
| Shared + private top-4, balanced | .35989 | -0.30% | 1.24 | 1.77 | 6.24 | 8.53 | 0/3 |

## Standard Traffic

| Setup | Macro BCE ↓ | BCE improvement vs. E3 | Single p50 (ms) | Single p95 (ms) | Batch 1,024 p50 (ms) | Batch 1,024 p95 (ms) | Like guardrails |
|---|---:|---:|---:|---:|---:|---:|---:|
| Always Compact | .42003 | -0.56% | 0.26 | 0.38 | 1.39 | 2.06 | 2/3 |
| Always E3 | .41768 | 0.00% | 0.77 | 1.10 | 8.58 | 10.83 | 3/3 |
| Wider cascade, 40% validation target | .41710 | +0.14% | 0.54 | 1.63 | 7.23 | 9.25 | 3/3 |
| Direct router, 40% validation target | .41689 | +0.19% | 0.61 | 1.37 | 7.04 | 9.36 | 3/3 |
| Dense MMoE | .41975 | -0.50% | 0.81 | 1.17 | 3.70 | 4.52 | 2/3 |
| Independent top-2 | .41931 | -0.39% | 1.14 | 1.63 | 5.78 | 7.20 | 3/3 |
| Shared + private top-2 | .41900 | -0.32% | 1.00 | 1.42 | 5.81 | 7.05 | 3/3 |
| Independent top-4, balanced | .41856 | -0.21% | 1.37 | 1.94 | 6.69 | 8.39 | 2/3 |
| Shared + private top-4, balanced | .41923 | -0.37% | 1.21 | 1.72 | 6.76 | 8.48 | 2/3 |

## Findings

1. **Does shared selection save computation?** Yes. On randomized traffic, shared + private top-2 ran 3.98 blocks per request versus 4.50 for independent top-2, about 12% fewer. Single p50/p95 both improved. Batch p50 improved by 0.23 ms and batch p95 increased by 0.63 ms. Macro BCE worsened by .00035 on randomized traffic (paired 95% CI +.00011 to +.00058) and improved by .00031 on standard traffic.
2. **Did a sparse model match E3?** The strongest sparse variant on randomized macro BCE was balanced independent top-4 at .35917 versus E3 at .35880. It cut batch p50 from 8.77 to 7.04 ms, increased both single-request percentiles, and missed the randomized like guardrails in all three seeds. Every other sparse variant also missed those guardrails in all three seeds.
3. **Did the Exp010 routers beat E3?** At the 40% validation target, both lowered macro BCE and batch p50 on both cohorts. On randomized traffic, the wider cascade improved macro BCE by .00147 (paired 95% CI −.00180 to −.00114) and batch p50 by 11%. Its single p50 rose from 0.79 to 1.09 ms and p95 rose from 1.12 to 1.67 ms. Direct had a slightly lower single p50 than E3 (0.77 ms) and a higher p95 (1.40 ms). On standard traffic both routers passed the like guardrails in all three seeds. On randomized traffic the cascade passed in two and direct passed in zero.
4. **Did the validation budgets hold on randomized traffic?** The 40% E3 call targets realized 53.8% for wider cascade and 52.1% for direct. At the separate 70%-of-E3 batch-p50 cap, the validation-selected wider cascade met the randomized latency cap in all three seeds and passed the like guardrails in zero. At the 100% cap it passed the guardrails in all three and met the cap in one. These results show why the latency budget and like guardrails need to be checked together on held-out traffic.

## Files

| File | What to use it for |
|---|---|
| [summary.csv](summary.csv) | Aggregate metrics by policy and cohort, including all four latency percentiles. |
| [per_seed.csv](per_seed.csv) | Individual seed and cohort measurements, with realized E3 call fractions where applicable. |
| [locked_summary.csv](locked_summary.csv) | Aggregate results for operating points selected on validation, including held-out cap and guardrail counts. |
| [locked_frontier.csv](locked_frontier.csv) | Validation-selected policy and held-out results for each seed and cap. |
| [paired_intervals.csv](paired_intervals.csv) | Paired user-cluster confidence intervals. A negative BCE difference favors the candidate. |
| [report.json](report.json) | Run configuration, cohort fingerprints, checkpoint hashes, calibration, and detailed results. Checkpoint paths are relative to the original run directory recorded in the report. |

## Run provenance

The run trained 13 local models per seed with 12 epochs each and selected checkpoints by validation BCE. It scored and timed 27 policies per seed and cohort with 400 batch-1 and 84 batch-1,024 timing trials. Each policy and its reference used the same timing session within a seed and cohort. Both test cohorts were previously used in Exp010.

A float64 BCE calculation resolved an archive verification mismatch. Quality was recomputed for all three seeds using the saved checkpoints, and the calibrated reference scores were verified against Exp010. The report retains the original timing sessions for seeds 42 and 43 and uses fresh paired timings for seed 44. Seed 44's epoch-level training history is unavailable.
