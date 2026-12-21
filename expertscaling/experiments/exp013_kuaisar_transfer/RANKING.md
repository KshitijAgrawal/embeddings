# KuaiSAR-small ranking metrics

These results use the same 60,000 chronological test requests and frozen policies as Exp013. Values are means across seeds 42–44. Higher is better. AUC pools all requests for a task. GAUC averages within-user AUC, weighted by the request count of each eligible user, following the weighting in the [SMES paper](https://arxiv.org/html/2602.09386v1#S4.SS1.SSS3). Users need both a positive and a negative label for the task.

| Policy | Click AUC | Click GAUC | Like AUC | Like GAUC | Long-view AUC | Long-view GAUC |
|---|---:|---:|---:|---:|---:|---:|
| Always-heavy | 0.62075 | 0.50750 | 0.69156 | 0.50583 | 0.61462 | 0.51476 |
| Always-compact | 0.61991 | 0.50706 | 0.66978 | 0.50094 | 0.60769 | 0.51155 |
| Balanced SMES top-4 | 0.60042 | 0.50433 | 0.68340 | 0.49903 | 0.60537 | 0.50966 |
| Wider cascade, 40% | 0.62456 | 0.50920 | 0.70011 | 0.51454 | 0.61901 | 0.51269 |
| Wider cascade, 55% | 0.62404 | 0.50818 | 0.69369 | 0.51150 | 0.61768 | 0.51298 |
| Direct-59, 40% | 0.62423 | 0.50804 | 0.70383 | 0.50521 | 0.61610 | 0.51200 |
| Direct-59, 55% | 0.62421 | 0.50850 | 0.70395 | 0.50299 | 0.61640 | 0.51177 |

GAUC includes 4,460 users and 54,202 requests for click, 840 users and 13,400 requests for like, and 4,338 users and 53,005 requests for long-view. Like GAUC represents a smaller subset of the test cohort.

- Always-heavy has a higher observed AUC and GAUC than balanced SMES top-4 on all three tasks.
- The 40% wider cascade has higher pooled AUC on all three tasks than always-heavy. It has higher click and like GAUC and slightly lower long-view GAUC. Direct-59 has the highest observed pooled like AUC at the 55% target, and the 40% wider cascade has the highest observed like GAUC.
- On like GAUC, the 40%-target cascade exceeds the equivalent direct router by **0.00933**, with a paired 95% interval of **[0.00143, 0.01838]**. The pooled like AUC difference in the same direction of subtraction is −0.00372 [−0.01123, 0.00362]. Like GAUC intervals against always-heavy span zero for each router.
- We computed pointwise percentile intervals with 2,000 paired user-cluster draws. Each draw uses the same resampled users for all policies, tasks, and model seeds. We recompute pooled AUC and request-weighted GAUC in each seed before averaging. The intervals condition on the trained checkpoints and single logged test window. The models were evaluated on sampled recommendation data.

[Ranking scorecard](confidence/ranking_summary.csv) · [Per-seed ranking scorecard](confidence/ranking_by_seed.csv) · [Paired ranking intervals](confidence/paired_ranking_intervals.csv) · [BCE and latency results](RESULTS.md)
