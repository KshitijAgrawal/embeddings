# Experiment 002 — Expert Complementarity and Marginal Value of Compute

Experiment 002 tests whether three experts make different enough mistakes to justify adaptive execution, then checks whether the gains can be predicted from information available before either richer expert runs. It uses the corrected, matched 420k checkpoints from Experiment 001 on a separate, later KuaiRand-Pure standard-policy log.

## Experts and split

| Expert | Architecture | Role |
|---|---|---|
| E1 | Small ID-only MLP with a training-only vocabulary and unseen-ID fallback | Cheap default |
| E2 | Richer 40-event history with mean pooling | Medium-cost expert |
| E3 | Richer 40-event history with task-specific candidate attention | Expensive expert |

All experts for a given seed fit the same **420,000** early-log targets. The early checkpoint-validation set has 30,000 rows per seed. The original Experiment 001 test set was not used for controller training, validation, or final evaluation. Expert histories and engagement statistics stayed frozen at the original pre-validation cutoff throughout this experiment. The existing 30-minute buffer for historical outcomes remained in force.

The later CSV includes 47 rows at or before the last timestamp of the early CSV. Those rows were excluded to enforce strict chronological separation. The remaining later rows were split chronologically with timestamp ties kept in the same role:

| Role in the later log | Rows per seed | Use |
|---|---:|---|
| Controller training | 177,270 | Fit offline gain regressors from out-of-sample expert losses |
| Controller validation | 59,090 | Set score thresholds using the 20% target upgrade fraction |
| Final test | 59,090 | Evaluate fixed experts, complementarity, oracle curves, and frozen gain scores |

All seeds scored the **same** later interactions. There are 295,450 unique targets and 886,350 seed-by-target records. The final set has 951 positive likes (1.61%). The scores below average seeds 42–44. They are model-seed averages on one shared cohort, not three independent held-out datasets.

## Milestone A — Complementarity

The prediction matrix is wide, with one row per seed and interaction. It contains the example ID (zero-based row index in the later CSV), timestamp in Unix milliseconds, user and video IDs, chronological role, three labels, cheap ID-availability flags, frozen prior-count features, and all expert logits, probabilities, and checkpoint IDs. The prediction manifest records full checkpoint SHA-256 hashes and frozen history boundaries.

For each task and expert pair, signed gain is **first expert BCE minus second expert BCE**. Positive values favor the second expert. BCE is calculated directly from logits. The pairwise output includes wins, harms, ties, gain quantiles, concentration of positive gain, and the Jaccard overlap of the two sets of highest-loss examples (worst 10% for each expert). Likes are analyzed overall and separately by label.

### Fixed experts on the later final test set

Each task cell shows ROC-AUC / average precision / BCE.

| Expert | Click | Like | Long view |
|---|---:|---:|---:|
| E1 | .6861 / .6055 / .6426 | .7846 / .1222 / .0722 | .6942 / .4795 / .5759 |
| E2 | .6960 / .6205 / .6380 | .7648 / .1389 / .0724 | .7033 / .4934 / .5720 |
| E3 | .6971 / .6223 / .6342 | .7962 / .1536 / .0686 | .7050 / .4955 / .5689 |

### Where attention helps relative to pooling

| Task or cohort | E3 wins | Mean BCE gain | Worst-decile error overlap (Jaccard) |
|---|---:|---:|---:|
| Click | 51.2% | .00387 | .869 |
| Likes, all | 85.3% | .00382 | .539 |
| Likes, positive | 45.6% | .10284 | .638 |
| Likes, negative | 85.9% | .00220 | .450 |
| Long view | 54.7% | .00311 | .882 |

Positive likes illustrate why win rate can be misleading. When attention wins, it reduces BCE by .788 on average. When it loses, BCE rises by .496 on average. Its less frequent wins therefore still reduce mean loss on this cohort. All three pairs and the full gain distributions are in the results.

### Label-aware oracle

For a single task, the oracle minimizes per-example BCE plus a cost penalty. For the shared three-task sweep, it enumerates all 27 assignments, minimizes **mean task BCE plus penalized total cost**, and pays once for each distinct expert used on the interaction. The same selected outputs are evaluated on BCE, ROC-AUC, and average precision. Task-level curves and shared execution rates are in the frontier CSV.

| Shared policy | Macro BCE | Macro ROC-AUC | Macro average precision | Estimated expert forward µs / interaction |
|---|---:|---:|---:|---:|
| Always E1 | .43027 | .72163 | .40241 | .537 |
| Always E2 | .42749 | .72138 | .41758 | 7.122 |
| Always E3 | .42389 | .73279 | .42380 | 8.687 |
| Label-aware oracle, penalty 0.01 | .38190 | .81166 | .56083 | 2.419 |
| Label-aware oracle, no penalty | .36909 | .84567 | .62704 | 8.577 |

Cost is the Experiment 001 measured CPU batch-forward latency divided by its 1,024 rows. It is a **per-execution cost proxy**, using absolute expert costs and summing distinct executions in the shared oracle. It excludes feature preparation, controller execution, and routing overhead. The oracle can choose an expert without running another one first because it has access to the true labels. It is a diagnostic ceiling for this loss and cost model.

## Milestone B — Offline gain predictability

A shallow gradient-boosted regressor predicts signed gain for each task and expert pair. Its only inputs are the three E1 logits and training-vocabulary flags for user and video. It does not use E2/E3 outputs, labels, or frozen count features at prediction time. It is fit on controller-training rows. An upgrade threshold targeting 20% is set on controller validation, then applied once to the final test rows. Ties or drift can change final coverage. The comparison score for the simple heuristic is E1 uncertainty, defined as the negative absolute value of its task logit.

The controller experiment is an offline replay. It compares signed BCE gains at the recorded predictions and reports controller CPU time separately. A runnable policy would pay E1 on every interaction using its logits, plus any upgraded expert and policy overhead. Feature assembly and real routing latency were not measured.

### Predicting the gain from E1 to E3

| Task | Test rank correlation, learned / uncertainty | Actual upgrade fraction, learned | Mean BCE gain, learned / uncertainty | Share of same-count oracle gain, learned / uncertainty |
|---|---:|---:|---:|---:|
| Click | .009 / .056 | 19.4% | .00753 / .00003 | 12.2% / 0.1% |
| Like | .148 / .628 | 19.8% | .00318 / .00204 | 19.8% / 12.9% |
| Long view | .055 / .095 | 19.2% | .00573 / .00110 | 10.4% / 2.1% |

The oracle in this table can choose up to the same realized number of upgrades as the corresponding offline method. The learned and heuristic thresholds are both set on validation, so their realized test coverage can differ. The learned scores rank gains poorly across the full cohort, yet their top-ranked subsets show useful net gain. On likes, uncertainty ranks better overall. The learned threshold captured more gain at its realized coverage. Neither recovers most of the available gain. The offline per-task E1-to-E3 regressors took about 1.03–1.30 ms per 1,024 prepared feature rows on average, separate from expert execution. All pairwise predictors, including E2-to-E3 gain estimated solely from E1 features, are in [`gain_predictability.csv`](results/gain_predictability.csv).

## Files

- [`collect_predictions.py`](collect_predictions.py) rebuilds the frozen source and vocabulary, verifies the original training and holdout fingerprints, and scores the aligned later cohort.
- [`analyze_complementarity.py`](analyze_complementarity.py) computes pairwise signed gains and error overlap.
- [`oracle_routing.py`](oracle_routing.py) scores the label-aware per-task and shared-execution sweeps.
- [`predict_gain.py`](predict_gain.py) fits and evaluates the offline gain predictors.
- [`summarize_results.py`](summarize_results.py) checks record alignment, temporal isolation, prediction probabilities, checkpoint IDs, and oracle compute monotonicity, then writes the summary.
- [`configs/experiment.yaml`](configs/experiment.yaml) defines seeds, expert roles, date-cohort fractions, and the oracle and controller settings.
- [`results/summary.json`](results/summary.json) provides the main aggregates, with the full tables and plots under `results/`. The aligned predictions are supplied as `aligned_predictions.csv.gz` because a Parquet writer was not installed.

## Reproduction on Windows

Open PowerShell in the extracted experiment folder. The data remains in the local KuaiRand-Pure directory. This environment used Python 3.13.7 with CPU PyTorch 2.9.0, pandas 2.3.3, NumPy 2.3.4, scikit-learn 1.9.1, SciPy, Matplotlib, PyYAML, and threadpoolctl. Keep checkpoints outside the delivered results. To regenerate them, the bundled baseline code can train and profile only E1–E3:

~~~powershell
$ErrorActionPreference = 'Stop'
$dataRoot = 'C:\Users\agraw\projects\embeddings\expertscaling\data\KuaiRand-Pure\data'
$early = Join-Path $dataRoot 'log_standard_4_08_to_4_21_pure.csv'
$late = Join-Path $dataRoot 'log_standard_4_22_to_5_08_pure.csv'
$python = (Get-Command python -CommandType Application | Select-Object -First 1).Source
if ((Get-FileHash -LiteralPath $early).Hash -ne '5BB6EB0B3D9F47E5436CB5DC82EE1899B845EBF9750A5560B801E929E18BD41C') { throw 'Early CSV differs.' }
if ((Get-FileHash -LiteralPath $late).Hash -ne '429E3B948828942E572F2C3A5BE5A25799FFE75591D22D18CF417B9B534D31FD') { throw 'Later CSV differs.' }
$expertArgs = @('--experts', 'small_mlp', 'richer_pooling', 'richer_attention')
$checkpoints = 'reproduced/checkpoints'
$baselineResults = 'reproduced/baseline_results'
$out = 'reproduced/results'
foreach ($seed in 42,43,44) {
    $checkpoint = Join-Path $checkpoints "seed$seed"
    $report = Join-Path $baselineResults "seed$seed.json"
    & $python -B -u baseline/run_benchmark.py --data $early --seed $seed --threads 2 --phase train --checkpoints $checkpoint --output $report @expertArgs
    if ($LASTEXITCODE -ne 0) { throw "Checkpoint training failed for seed $seed." }
    & $python -B -u baseline/run_benchmark.py --data $early --seed $seed --threads 4 --phase profile --checkpoints $checkpoint --output $report @expertArgs
    if ($LASTEXITCODE -ne 0) { throw "Profiling failed for seed $seed." }
}
& $python -B -u collect_predictions.py --early $early --late $late --checkpoints $checkpoints --baseline-results $baselineResults --output $out
if ($LASTEXITCODE -ne 0) { throw 'Prediction collection failed.' }
foreach ($script in 'analyze_complementarity.py','oracle_routing.py','predict_gain.py','summarize_results.py') {
    & $python -B -u $script --folder $out
    if ($LASTEXITCODE -ne 0) { throw "Experiment step failed: $script" }
}
~~~

If the original checkpoints and Experiment 001 reports are already available, set `$checkpoints` and `$baselineResults` to those directories and skip the training loop. To rerun just the analysis on the delivered prediction matrix, use the last four scripts with `--folder results`. New timings depend on the machine and background workload. The two source CSVs and model weights are not included in the ZIP.
