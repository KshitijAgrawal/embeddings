# KuaiSAR-small paired BCE intervals

We rescored the frozen Exp013 checkpoints with their saved calibration and routing thresholds. Rescored per-task BCE matched the archived benchmark for all five policies in each of the three seeds. The 60,000 test requests contain 7,264 distinct users.

| Policy versus baseline | Macro BCE difference | 95% user-cluster interval |
|---|---:|---:|
| Wider cascade, 40% target vs. always-heavy | −0.000853 | [−0.001537, −0.000151] |
| Direct router, 40% target vs. always-heavy | −0.000342 | [−0.001083, +0.000391] |
| Wider cascade, 40% target vs. balanced SMES top-4 | −0.007051 | [−0.008053, −0.006065] |
| Wider cascade, 55% vs. 40% target | +0.000250 | [−0.000133, +0.000593] |

Negative differences favor the first policy. Against always-heavy, the wider cascade at the 40% target had lower click BCE (−0.001157, interval [−0.002093, −0.000155]) and long-view BCE (−0.001167, interval [−0.001988, −0.000335]). Its like BCE estimate was −0.000236, with an interval spanning zero [−0.001860, +0.001222]. The observed 3/3 like guardrail passes are descriptive and include both BCE and AP. The like BCE interval alone includes an increase above the +0.001 tolerance.

We averaged the paired losses across seeds for each request, then resampled 7,264 whole users with replacement for each of 10,000 draws. Every draw kept the same users and requests across policies and tasks, and weighted BCE by the resulting request count. The intervals are pointwise and conditional on the three trained seeds and this logged test window. They do not account for other time periods or post hoc selection among policies and metrics.

[All macro and per-task intervals](confidence/paired_bce_intervals.csv) · [Per-seed differences](confidence/paired_bce_by_seed.csv) · [Bootstrap record](confidence/bootstrap_report.json) · [Rerun instructions](README.md#paired-bce-intervals)
