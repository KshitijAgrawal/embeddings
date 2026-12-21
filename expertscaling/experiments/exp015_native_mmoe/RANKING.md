# Exp015 ranking and paired uncertainty

We replayed the six saved policies on the same 60,000 KuaiSAR-small test requests with their frozen calibration and cutoffs. The replay matched the archived per-task BCE and pooled AUC for all 18 policy-seed rows. AUC pools requests across users. GAUC averages within-user AUC, weighting each eligible user by request count. Eligibility requires both label classes. For like, that leaves 840 users and 13,400 requests.

| Policy | Click AUC | Click GAUC | Like AUC | Like GAUC | Long-view AUC | Long-view GAUC |
|---|---:|---:|---:|---:|---:|---:|
| Always-E3 | 0.62075 | 0.50750 | 0.69156 | 0.50583 | 0.61462 | 0.51476 |
| Wider cascade, 40% target | 0.62456 | 0.50920 | 0.70011 | 0.51454 | 0.61901 | 0.51269 |
| Direct-59, 40% target | 0.62423 | 0.50804 | 0.70383 | 0.50521 | 0.61610 | 0.51200 |
| Native dense, always history | 0.62005 | 0.50299 | 0.68033 | 0.51077 | 0.61705 | 0.50900 |
| Native sparse, always history | 0.61918 | 0.50371 | 0.68552 | 0.50501 | 0.61726 | 0.50947 |
| Native sparse, on demand | 0.61618 | 0.50493 | 0.65833 | 0.50225 | 0.61277 | 0.50926 |

## On-demand MMoE versus the routers

The values below subtract the router from the native on-demand MMoE. Negative ranking deltas favor the router. Positive BCE deltas favor the router.

| Metric | Versus wider cascade | Versus Direct-59 |
|---|---:|---:|
| Like GAUC | −.01229 [−.02407, −.00176] | −.00296 [−.01357, +.00739] |
| Like pooled AUC | −.04178 [−.06118, −.02218] | −.04550 [−.06325, −.02796] |
| Macro BCE | +.00250 [+.00113, +.00391] | +.00199 [+.00057, +.00344] |
| Like BCE | +.00311 [+.00134, +.00479] | +.00354 [+.00186, +.00524] |

The paired intervals support higher like GAUC for the cascade than native on-demand MMoE. For direct routing, the like GAUC interval spans zero. Both routers have higher pooled like AUC and lower macro and like BCE than native on-demand MMoE. Both always-history variants have macro BCE difference intervals spanning zero versus always-E3. The always-history intervals are not an equivalence test.

Intervals are pointwise 95% percentiles of shared whole-user resamples. Ranking uses 2,000 draws and BCE uses 10,000 draws. The calculations condition on the fitted model seeds and reused KuaiSAR-small test window. They do not account for model selection or multiplicity.

[Ranking means](ranking_confidence/ranking_summary.csv) · [Per-seed ranking](ranking_confidence/ranking_per_seed.csv) · [Paired ranking intervals](ranking_confidence/paired_ranking_intervals.csv) · [Paired BCE intervals](ranking_confidence/paired_bce_intervals.csv) · [Run record](ranking_confidence/confidence_report.json)
