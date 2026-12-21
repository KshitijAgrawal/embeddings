# Exp013 — KuaiSAR-small transfer check

This experiment refits the ExpertScaling predictors on KuaiSAR-small and checks whether conditional routing lowers inference time at comparable prediction quality on later recommendation traffic. The input is `KuaiSAR_final/rec_inter.csv` from the [official release](https://zenodo.org/records/8181109). The input audit matched all 7,493,101 recommendation records in the [dataset documentation](https://kuaisar.github.io/).

Copy this directory to `expertscaling/experiments/exp013_kuaisar_transfer/`. The [measured results](RESULTS.md) correspond to manuscript checkpoint v1.4.4. The checked-in scorecards and run report accompany the scripts. Obtain the dataset from the official release and recreate the prepared cohorts and model checkpoints locally.

Click and like use the published binary fields. Long-view is a new label defined as playback of at least 18 seconds. This keeps the 279,629 interactions with missing or nonpositive video duration eligible. It defines a threshold on playback time across all videos, so its BCE is specific to this experiment. The recommendation log comes from existing production traffic. The held-out window measures temporal transfer within that traffic, and supports no randomized-exposure inference.

| Role | Beijing time | Rows used |
|---|---|---:|
| Frozen recommendation history | May 22–23 | 1,238,817 |
| Model training | May 24–26 | 120,000 |
| Model validation | May 27 before noon | 20,000 |
| Calibration | May 27 from noon | 20,000 |
| Router training | May 28 | 30,000 |
| Router validation and thresholds | May 29 | 30,000 |
| Held-out test | May 30–31 | 60,000 |

The sampler uses a fixed seed and the same cohorts across model seeds. Each development target window ends 30 minutes before the next begins. History outcomes use the existing 30-minute embargo, and the user and item embedding vocabularies come only from the model-training sample. This keeps feature snapshots independent of the model, router, and held-out target rows. The candidate models reuse the compact summary predictor, the heavy behavioral-attention architecture used for E3, the wider shared cascade and direct-59 gain heads, and balanced SMES top-4. The routers use validation heavy-call targets of 40% and 55% and fixed thresholds on test. The direct router runs the compact predictor only for requests sent to the compact branch.

The scorecards report macro and task BCE, like AP and guardrail passes, realized heavy-model routing, and single-request and batch-size-1,024 p50/p95. The like guardrail allows up to +0.001 BCE and −0.005 AP relative to always-heavy. For routed rows, `e3_fraction` in the CSV is the realized heavy-model call rate. Batch latency covers the entire batch. All policies share 400 single-request trials and 84 batch trials per seed, with interleaved policy order. The timing includes runtime feature assembly.

## Run

Use the existing ExpertScaling CPU Python environment and the repository containing Exp010 and Exp011 SMES fidelity.

```powershell
$repo = 'path/to/expertscaling'
$inputLog = "$repo/data/KuaiSAR/KuaiSAR_final/rec_inter.csv"
python -B audit_data.py $inputLog data_audit.json
python -B -u prepare_data.py $inputLog ./prepared
python -B -u run_transfer.py --repo $repo --cohorts ./prepared --output ./rerun
```

The prepared cohorts and model checkpoints are local outputs. `manifest.json` records cohort counts, temporal bounds, and checksums. The completed run writes `summary.csv`, `per_seed.csv`, and `report.json` with per-seed calibration parameters and thresholds.

## Paired BCE intervals

```powershell
python -B -u bootstrap_bce.py --repo $repo --cohorts ./prepared --source ./rerun --output ./confidence_rerun
```

This rescores the saved checkpoints on the original test cohort, verifies archived per-task BCE, and computes paired intervals using 10,000 resamples of whole users. See [the confidence analysis](CONFIDENCE.md) for the estimates and interpretation.

The replay also verifies the archived pooled AUC and writes [AUC and GAUC results](RANKING.md) for all seven policies. It uses 2,000 shared user-cluster draws for paired AUC and GAUC intervals comparing the two 40%-target routers and always-heavy. Use `--ranking-draws 0` to skip the ranking intervals during a BCE-only replay.
