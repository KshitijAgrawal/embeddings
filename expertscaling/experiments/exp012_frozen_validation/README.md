# Exp012 — Frozen-policy validation on later traffic

## Status

The policies and decision criteria are locked. No independent outcome has been measured. The local KuaiRand-Pure release ends with the same logging period already used in the paper.

The historical coverage check reconstructed Exp003–009's randomized cohorts and verified their archived fingerprints before taking the union. There are **zero previously unscored unique requests** in the eligible historical standard test window (57,890 unique requests) or in the eligible randomized pool (433,857 unique requests). Exp008 evaluated the remaining randomized pool after earlier exclusions. These counts apply to requests eligible for the earlier held-out evaluation, using the same raw interaction keys, exclusion rules, and start time. Earlier requests precede the historical test window. They cannot stand in for a future-period evaluation. See [historical coverage](historical_coverage.json).

## Locked decisions

The [frozen protocol](frozen_protocol.json) records exact checkpoints, calibration, and router thresholds for seeds 42–44. The primary policy on standard traffic is Direct Embedding 59 at its 40% validation target. The primary policy on randomized traffic is the wider shared cascade at its 60% validation target. These are the existing live score thresholds selected before receiving later outcomes, with no test-period ranking or recalibration. The other fixed router settings, always-Compact, and the balanced independent and shared-plus-private top-4 sparse models are secondary comparisons.

The primary policy qualifies against always-E3 only if all of the following hold:

- The upper bound of the paired 95% user-cluster interval for macro BCE difference is below zero.
- Like BCE rises by at most .001 and like AP falls by at most .005 in each seed.
- Batch-1,024 p50 is at or below always-E3 in each seed, using the same timed requests and session.

The runner reports single-request p50 and p95, batch p50 and p95, actual E3 call fractions, and all task BCE and AP. It keeps the standard and randomized outcomes separate. The same frozen feature store is used for all models. This tests temporal transfer of the locked pipeline, including any effects of frozen feature staleness.

## Required new data

Provide later standard and/or randomized interaction CSVs in the **same user and video ID namespace**. Each file needs `user_id,video_id,time_ms,is_click,is_like,long_view`. The timestamp is Unix milliseconds. Each file must contain unique request triples and complete binary outcomes, including positives and negatives for each task. The runner rejects timestamps at or before **1652025130564**, the latest timestamp in the historical source logs. It also rejects overlapping keys between supplied cohorts. At least 1,024 valid requests are required for timing. A substantially larger sample is preferable for the rare-like guardrail.

The other official KuaiRand sizes are alternative versions of the same logging period. They cannot supply later-period data for this check.

## Run

From the workspace root, point the runner at the verified Exp011 rerun and the new files. Supply either cohort on its own if the other is unavailable. Use a new destination for each run and keep the frozen protocol fixed.

```powershell
python -B -u outputs/exp012_frozen_validation/evaluate_frozen.py `
  --exp011 outputs/exp011_smes_baseline `
  --source work/exp011-repro `
  --protocol outputs/exp012_frozen_validation/frozen_protocol.json `
  --standard path/to/later_standard.csv `
  --randomized path/to/later_randomized.csv `
  --destination work/exp012-later-results
```

The historical smoke mode checks exact quality replay and the frozen artifact wiring on known data. It uses shortened timing and does not issue a confirmatory decision. The runner automatically verifies the recorded source hashes and policy settings before any formal scoring.
