# KuaiSAR v2 May fit and June benchmark

The original E3, dense MMoE, and sparse MMoE cascades are retrained in the full release's ID space. Each cascade uses the saved heavy checkpoint and calibration of its corresponding always-on baseline. Three seeds (42–44) and the original model families, sample budgets, and 40% validation target are retained.

## Cutoff and data use

Dates use Beijing time. Training, model selection, calibration, router fitting, threshold selection, and the internal replay all use May data. Training and development windows use the original 30-minute boundary embargo. June is reserved for benchmarking the locked policies.

| Stage | Window | Requests |
| --- | --- | ---: |
| Frozen history store | May 22–23 | All eligible |
| Predictor fitting | May 24–28 | 120,000 |
| Predictor validation | May 29 morning | 20,000 |
| Calibration | May 29 afternoon | 20,000 |
| Router fitting | May 30 | 30,000 |
| Router validation and thresholds | May 31 morning | 30,000 |
| May-only internal replay | May 31 afternoon | 60,000 |
| Frozen benchmark | June 1–10, with June 10 partial | 30,000 per day |

June daily samples use a fixed seed. The pooled BCE uses all sampled requests, which gives each day equal weight, including partial June 10. The pooled latency benchmark has its own pooled trial set. The timing harness interleaves the six policies on the same CPU inputs at batch sizes 1 and 1,024, and reports the median of the three seed-level percentiles. The reported history rate uses the frozen May thresholds.

The benchmark's `report.json` records the fixed daily sample hashes, saved checkpoint hashes, timing trial counts, and the final usable timestamp on June 10. Keep June separate from future fitting and exploratory selection if using this benchmark to compare releases.

The [quality replay](quality/) verifies the original June sample hashes, checkpoint hashes, learned call rates, and original BCE. For each fallback, day, and seed it draws five uniform random upgrade sets without replacement, each with the same number of upgrades as the learned cascade. It reports like BCE and AP against the same checkpoint's always-on policy. A seed passes when like BCE increases by at most .001 and like AP drops by at most .005. The paired macro-BCE intervals use 10,000 whole-user resamples across days and condition on the fitted seeds and random draws. The replay reports June 1–10 and a June 3–10 sensitivity check, both including partial June 10.

[May split manifest](may_manifest.json) · [Daily and pooled results](RESULTS.md) · [Summary CSV](summary.csv) · [Per-seed CSV](per_seed.csv) · [Benchmark manifest](report.json)

Use `prepare_may.py` to build the May cohorts, then the existing E3 transfer, dense cascade, and sparse cascade runners on that cohort directory. The sparse runner takes the dense run as its reference. Replay the three saved runs with [evaluate_frozen.py](../frozen/evaluate_frozen.py), passing the full-release CSV with `--same-release --june-days 10`. Generate the comparison report with `python -B summarize.py <benchmark-output>`.

For the quality replay, add `--quality-reference <benchmark-output>` and use a separate output directory. This mode leaves the interleaved timing scorecards in place.

The updated replay includes always-Compact using each cascade's light predictor and calibration. The two Compact fitting paths agree to five decimal places on pooled macro BCE. The E3 Compact predictor was timed separately on the same pooled timing inputs. See [Compact timing by seed](quality/compact_timing_per_seed.csv).
