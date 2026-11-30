# Experiment 003 — Context-aware gain prediction

This experiment asks whether a cheaper predictor can select better upgrades from the small MLP (E1) to richer attention (E3). The scored tasks are click, like, and long view. The predictors learn signed BCE reduction: **E1 BCE minus E3 BCE**. Positive values favor upgrading. Expert weights stay frozen.

## Features and models

The five-input baseline uses E1's three logits and two training-vocabulary flags for the user and video. The proposed 53-input version also uses E1's 16 user embedding values, 16 video embedding values, and their 16 elementwise products. It reuses the same two embedding lookups performed by E1. No history features or E3 outputs are used in the decision.

| ID | Inputs | Head |
|---|---|---|
| `boosted_5` | 5 | Experiment 002's boosted-tree configuration, fit separately for the three E1→E3 task gains |
| `linear_5` | 5 | One ridge-regression head with three outputs |
| `linear_53` | 53 | Same linear architecture with the proposed context |
| `tiny_5` | 5 | Shared 16-unit ReLU hidden layer and three outputs |
| `tiny_53` | 53 | Same tiny MLP with the proposed context |

The 5-versus-53 comparisons test the feature change within the same architecture. The linear and tiny heads fold feature normalization into their weights for inference. Tiny MLPs train on standardized gain targets, and checkpoint selection uses mean validation oracle-gain recovery across tasks at a 20% budget. Ridge uses a fixed penalty. The boosted model uses the Experiment 002 settings.

### What the boosted-tree baseline runs

Experiment 002 fit **nine boosted ensembles per seed**: three tasks × three expert-pair gain targets (E1→E2, E2→E3, E1→E3). Each ensemble uses 50 configured boosting rounds, with up to seven leaves per tree. Experiment 003 isolates E1→E3, so its boosted baseline runs **three** separate ensembles per forward pass, one for each task. The tiny MLP uses one shared head to produce all three gain scores.

The **8.07 ms per 1,024 interactions** measures E1, preparation of the five inputs, and the three separate scikit-learn prediction calls. It excludes E3 execution. The **0.81 ms** for the five-input tiny MLP covers the same forward path and includes its three scores. E1 by itself took **0.52 ms**. These are implementation-level measurements, so they include Python and library-call overhead. We did not time a policy running all nine ensembles.

## Evaluation and cost

- **Development:** Fit on 177,270 interactions and set thresholds on the subsequent 59,090 interactions from Experiment 002. All expert predictions are out of sample relative to expert training, and original checkpoints are identified by SHA-256.
- **Standard test (reused):** Experiment 002's 59,090 final interactions. This is useful for comparison with the previous predictor, but those results informed this experiment.
- **Random test (fresh policy):** A deterministic sample of 60,000 later interactions from KuaiRand's randomized exposure log, drawn from after the last controller-validation timestamp. Exclude any matching standard-log user/video/timestamp key before sampling. This cohort is disjoint from development and has a different exposure policy. It spans the same general time window as the standard final cohort.
- **Matched 20% quality comparison:** Each head scores each evaluation interaction. Select its highest-scoring 20% per task without using labels for the selection. Report net BCE saved across all interactions and the fraction of the gain that a label-aware oracle could have saved at the same budget. Top-20% ranking uses the evaluation cohort's score distribution and is an offline diagnostic.
- **Fixed threshold:** Apply a 20% score threshold obtained from validation without recalibrating on the evaluation cohort. Actual coverage and BCE gain are reported separately. This reveals budget drift.
- **CPU cost:** Measure the combined E1 forward pass, feature assembly, and predictions for all three tasks, at batches of 1 and 1,024 with four CPU threads. This includes the proposed embedding products and feature assembly. E3 execution, request overhead, and upstream feature serving are excluded. Times are medians across three measured seeds.

## Results

The task cells below show mean test BCE saved per interaction relative to always using E1, at a fixed 20% upgrade budget. Higher is better. The CPU columns measure E1 plus the predictor for all three tasks. Quality is averaged over seeds 42–44, which score the same two cohorts.

| Predictor | Standard click | Standard like | Standard long view | Random click | Random like | Random long view | CPU µs, batch 1 | CPU ms, batch 1,024 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Boosted trees, 5 inputs | .00767 | .00319 | .00584 | .02580 | .00566 | .02216 | 4,090 | 8.07 |
| Linear, 5 inputs | .00692 | .00234 | .00473 | .02383 | .00444 | .01644 | 323 | 0.73 |
| Linear, 53 inputs | .00714 | .00238 | .00492 | .02115 | .00312 | .01756 | 352 | 0.92 |
| Tiny MLP, 5 inputs | .00726 | .00303 | .00542 | .02578 | .00582 | .02209 | 379 | 0.81 |
| Tiny MLP, 53 inputs | .00746 | .00223 | .00575 | .01963 | .00345 | .01885 | 392 | 0.92 |

- **Cheaper predictor:** The 147-parameter, five-input tiny MLP retained about 93–95% of the boosted trees' BCE gain on the reused standard cohort and gave similar gains on the fresh randomized cohort. Its measured batch-1,024 forward path was about 10× faster. E1 alone took 0.52 ms per batch in the same benchmark.
- **Embedding context:** The 915-parameter tiny context head improved click and long-view gain on the reused standard cohort, with a drop on likes. It saved less BCE than the five-input tiny head on all three tasks on the randomized cohort. The linear ablation also showed mixed transfer. These comparisons test the proposed context under the measured data and training setup.
- **Fixed-threshold drift:** The five-input tiny head's standard-validation cutoff upgraded 17.4% of random clicks, 24.4% of random likes, and 17.9% of random long-view interactions. Use the fixed-20% columns to compare quality under the same budget. The random cohort contained only 279 positive likes, so its like comparison has limited positive support.

The five-input tiny MLP is the strongest quality–cost candidate in this test. The raw embedding context does not have consistent evidence of improvement across the two exposure policies. No live router was deployed.

## Files and reproduction

- [`run_experiment.py`](run_experiment.py) reconstructs the exact E1 features, trains and compares the five heads, and measures quality and CPU time.
- [`results/summary.json`](results/summary.json) contains averages, randomized cohort provenance, and CPU medians.
- [`results/quality.csv`](results/quality.csv) and [`results/cpu.csv`](results/cpu.csv) contain per-seed comparisons.

From the extracted directory in PowerShell, set the directories to the extracted Experiment 002 bundle, the matching Experiment 001 result files, and the original checkpoint store. The script deliberately rejects checkpoints whose hashes differ from the Experiment 002 prediction manifest. If regenerating expert checkpoints, regenerate the Experiment 002 prediction matrix and manifest from those checkpoints first.

~~~powershell
$data = 'C:\Users\agraw\projects\embeddings\expertscaling\data\KuaiRand-Pure\data'
$exp002 = '..\exp002_expert_complementarity'
$baselineResults = '..\expertscaling_420k_baseline\results'
$checkpoints = 'C:\Users\agraw\Documents\Codex\2026-11-28\referenced-chatgpt-conversation-this-is-an\work\expertscaling_matched_420k'
python -B -u run_experiment.py --early (Join-Path $data 'log_standard_4_08_to_4_21_pure.csv') --standard (Join-Path $data 'log_standard_4_22_to_5_08_pure.csv') --random (Join-Path $data 'log_random_4_22_to_5_08_pure.csv') --exp002 $exp002 --baseline-results $baselineResults --checkpoints $checkpoints --output reproduced --fresh-rows 60000
if ($LASTEXITCODE -ne 0) { throw 'Context-aware predictor experiment failed.' }
~~~
