# ExpertScaling — matched 420k KuaiRand-Pure baseline

This is the standalone baseline for comparing model quality and CPU inference cost. It contains one benchmark protocol, the scripts that implement it, and one result file for each of seeds 42, 43, and 44.

## What is held fixed

- **Data:** The real KuaiRand-Pure April 8–21 standard-policy log, `log_standard_4_08_to_4_21_pure.csv`. One target is a logged user–candidate-video interaction with three binary outcomes: click, like, and long view.
- **Splits:** Per seed, sample 200,000 targets and split them chronologically into 140,000 training, 30,000 validation, and 30,000 test rows. Add a deterministic sample of 280,000 unused interactions strictly before validation. Every expert uses the same **420,000 / 30,000 / 30,000** rows within a seed. The results include fingerprints of the training rows and the combined holdout. The three seeds sample the same logging period and may overlap.
- **History isolation:** Source events stop strictly before validation. Each target also only receives strictly earlier history events. Past outcomes and engagement statistics use a 30-minute availability buffer relative to both the target and the validation cutoff. The user and item vocabularies are fit from training targets, with fallback IDs for unseen users or videos. Earlier unlabeled-at-prediction event IDs and embargoed outcomes are handled separately. Histories can use unsampled interactions from the training period.
- **Training:** Each expert uses 16-dimensional embeddings, AdamW at learning rate 0.003, weight decay 0.01, and batches of 2,048. Select the checkpoint with the lowest summed validation binary cross-entropy across the three tasks, with a 20-epoch cap and three epochs of patience. Training uses two CPU threads per seed. Model-specific layers and dropout are part of the architectures under comparison.
- **Inference profiling:** The saved checkpoint scores a batch of 1,024 prepared test examples, using four CPU threads. The reported run latency is the median of 60 forwards after 10 warm-ups. Profiling runs sequentially after training. Timing includes model lookups, pooling, or attention as applicable. It excludes training and online feature preparation.

## What each row tests

| Expert | Architecture and inputs | Comparison |
|---|---|---|
| Weighted dot product | Task-specific weighted dot products of the 16-wide user and candidate embeddings, with user/video/task biases. | Cheapest ID-only reference. |
| Small MLP | Concatenate user and candidate embeddings. ReLU MLP **32 → 64 → 32 → 3**, with the same bias paths. | Adds nonlinear interactions with the same information. |
| Deep interaction MLP | Concatenate user, candidate, elementwise product, and absolute difference. ReLU MLP **64 → 128 → 128 → 64 → 3**, with the same bias paths. | Adds capacity and explicit interactions while keeping inputs ID-only. |
| Original pooled history | Add the mean embedding of up to 20 earlier video IDs; ReLU MLP **80 → 128 → 128 → 64 → 3**. | Adds history with a simple shared summary. |
| Original candidate attention | Same 20 video IDs and MLP as original pooling. Weight history by scaled dot products with the candidate embedding. | Isolates candidate weighting with basic history. |
| Richer pooled history | Encode up to 40 events with past video ID, prior outcomes, watch behavior, recency and availability. A shared **72 → 64 → 32** SiLU MLP also sees current ID interactions and eight past user/video engagement features. Each **48 → 1** head receives the shared representation and the same mean history vector. | Richer inputs with simple averaging. |
| Richer candidate attention | Same inputs and head dimensions as richer pooling. Use three learned user-and-candidate queries and a shared key projection to create a separate history summary for each task. | Isolates task-specific attention with the richer inputs. |

The original-to-richer comparison changes the feature set and network together. The direct pooling-versus-attention comparisons hold the input information and training data fixed within each pair.

I verified the feature isolation by changing held-out outcomes and embargoed watch signals on a real-data sample. The labels changed, and the prepared model inputs and stored history signal tensors stayed identical. I also verified that both 20-ID models use the latest 20 events from the same history source as the 40-event models.

## Results

Each task cell is **ROC-AUC / average precision** on the test split, averaged over the three seeds. Reported parameter counts and inference times are seed medians. MACs approximate model arithmetic per example at the configured history length and exclude memory traffic, lookups, and operations such as masking and softmax. Parameter counts include the richer pooled implementation's unused attention projections.

| Expert | Click | Like | Long view | Parameters | Est. MACs / example | CPU ms / 1,024 |
|---|---:|---:|---:|---:|---:|---:|
| Weighted dot product | 0.6478 / 0.5948 | 0.7073 / 0.0766 | 0.6485 / 0.4639 | 596,727 | 48 | 0.35 |
| Small MLP | 0.7161 / 0.6706 | 0.8077 / 0.1868 | 0.7204 / 0.5467 | 600,970 | 4,192 | 0.61 |
| Deep interaction MLP | 0.7129 / 0.6670 | 0.7808 / 0.1438 | 0.7171 / 0.5428 | 629,962 | 32,960 | 1.24 |
| Original pooled history | 0.7168 / 0.6726 | 0.7967 / 0.1452 | 0.7197 / 0.5481 | 632,026 | 35,008 | 2.69 |
| Original candidate attention | 0.7167 / 0.6722 | 0.7956 / 0.1447 | 0.7196 / 0.5477 | 632,026 | 35,648 | 4.13 |
| Richer pooled history | 0.7274 / 0.6836 | 0.7828 / 0.2034 | 0.7308 / 0.5624 | 511,331 | 10,640 | 7.48 |
| Richer candidate attention | **0.7284 / 0.6851** | **0.8191 / 0.2205** | **0.7322 / 0.5644** | 511,331 | 26,256 | 9.03 |

- The **small MLP** leads the ID-only experts on all three tasks. The original history models are close to it in quality and have higher measured inference cost.
- **Richer attention** has the highest mean ROC-AUC and average precision across all three tasks. Against richer pooling on the same inputs, its largest gain is on likes, at about **+0.036 AUC**, for roughly **1.55 ms** more per CPU batch.
- The richer models have fewer parameters than the ID-only MLPs because the ID-only models also store separate per-task user and video bias tables. History gathers and per-event computations still make the richer forward passes slower.

The result JSONs also contain per-task binary cross-entropy, outcome prevalence, checkpoint epoch, and timing details.

## Code pointers

- [`features.py`](features.py) builds the matched splits, training-only vocabularies, and frozen histories. Start at `prepare` and `past_statistics`.
- [`models.py`](models.py) defines the three ID-only experts and original history experts in `BasicExpert`. `BehavioralExpert` implements the two richer variants.
- [`run_benchmark.py`](run_benchmark.py) runs training, validation checkpoint selection, test scoring, and CPU inference profiling. Start at `train`, `test_metrics`, and `profile`.
- [`results/seed42.json`](results/seed42.json), [`results/seed43.json`](results/seed43.json), and [`results/seed44.json`](results/seed44.json) each contain all seven experts under `models`.

## Reproduce on Windows

Open PowerShell in the extracted baseline folder. Keep the real dataset CSV outside this folder, and set `$data` to its path. The observed environment was Python 3.13.7, PyTorch 2.9.0+cpu, NumPy 2.3.4, pandas 2.3.3, and scikit-learn 1.9.1. Use an environment with those packages installed.

~~~powershell
$ErrorActionPreference = 'Stop'
$python = (Get-Command python -CommandType Application | Select-Object -First 1).Source
$data = 'C:\Users\agraw\projects\embeddings\expertscaling\data\KuaiRand-Pure\data\log_standard_4_08_to_4_21_pure.csv'
$expectedHash = '5BB6EB0B3D9F47E5436CB5DC82EE1899B845EBF9750A5560B801E929E18BD41C'
if ((Get-FileHash -LiteralPath $data -Algorithm SHA256).Hash -ne $expectedHash) {
    throw 'The CSV does not match the benchmark dataset.'
}
$seeds = @(42, 43, 44)
$common = @('--data', $data, '--sampled-rows', '200000', '--extra-train', '280000', '--epochs', '20')

foreach ($seed in $seeds) {
    $report = "reproduced/results/seed$seed.json"
    $checkpoints = "reproduced/checkpoints/seed$seed"
    & $python -B -u run_benchmark.py @common --phase train --threads 2 --seed $seed --output $report --checkpoints $checkpoints
    if ($LASTEXITCODE -ne 0) { throw "Training failed for seed $seed." }
}

foreach ($seed in $seeds) {
    $report = "reproduced/results/seed$seed.json"
    $checkpoints = "reproduced/checkpoints/seed$seed"
    & $python -B -u run_benchmark.py @common --phase profile --threads 4 --seed $seed --output $report --checkpoints $checkpoints
    if ($LASTEXITCODE -ne 0) { throw "Profiling failed for seed $seed." }
}
~~~

Each seed report should contain seven models and the 420,000 / 30,000 / 30,000 split. Confirm that `history_source_max_ms < validation_start_ms`, `heldout_source_overlap = 0`, and that the training and holdout fingerprints match the corresponding bundled report. The profile phase checks those fingerprints against its training report before loading checkpoints. CPU timing can vary with hardware and background load. This benchmark measures one logging period and batch-forward inference, so it does not directly estimate single-request serving latency.
