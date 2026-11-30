# Experiment 001 — Expert complexity on KuaiRand-Pure

**History isolation:** The maintained history runners default to frozen histories. Treat the earlier rolling-history results below as a separate replay protocol. That protocol used earlier events from the held-out period, which is allowed in a rolling replay but does not satisfy a test-independent history requirement.

## What this experiment tests

We compare recommendation experts on three outcomes for a user and candidate video: click, like, and long view. The goal is to establish how much predictive quality each expert delivers for its inference cost. These are standalone experts that score all three tasks. No routing policy is trained or evaluated here.

The comparisons address four questions:

1. **Does a more complex interaction model help with the same inputs?** Compare weighted dot product, small MLP, and deep interaction MLP. All three receive user and candidate-video IDs.
2. **Does adding viewing history help?** Compare the deep interaction MLP with the original history experts. The original pooled and attention variants also show whether candidate weighting helps when both see the same 20-event window.
3. **What can the expert do with richer history?** Compare richer pooling and attention with 140k training rows on seed 42 and with 420k training rows on seeds 42–44. At a given training size and seed, both get the same behavioral inputs. The main architectural difference is how they summarize history. The richer-versus-original comparison changes inputs, architecture, and training recipe together.
4. **Does the richer expert benefit from more training examples?** Compare the 140k and 420k frozen-history attention fits for each of seeds 42–44. Both fits use the same architecture and history limit, with identical validation and test rows within each seed.

## Data and protocol

- **Source:** `data/KuaiRand-Pure/data/log_standard_4_08_to_4_21_pure.csv`, the April 8–21 standard-policy log. All reported runs use real logged interactions.
- **One data row** is one logged interaction with a user, a candidate video, a timestamp, and three binary labels: `is_click`, `is_like`, and `long_view`. Experts predict all three labels from the information allowed for that interaction.
- **Matched benchmark:** Sample 200,000 eligible interactions for each seed, sort by timestamp, and split into 140,000 train, 30,000 validation, and 30,000 test targets. Experts within a seed share these target rows. The three samples come from the same logging period and can overlap.
- **Frozen history (current default):** The history source stops strictly before the first validation timestamp. Both validation and test use that same source, and each target can only use events strictly earlier than its own timestamp. The richer runners also stop the outcome source 30 minutes before validation and enforce the same 30-minute lag relative to individual targets. ID vocabularies are fit to pre-validation training targets, with a fallback for unseen IDs. Unsampled events from the training period may enter histories. Validation and test events do not.
- **Rolling history (earlier replay):** The source is the full log and each target uses only strictly earlier events. Outcome features still have the 30-minute per-target buffer. Earlier validation- and test-period events can enter later predictions and vocabularies are built from all targets.
- **Larger training runs:** Add 280,000 unsampled interactions dated before each seed's validation boundary. Verify that each 140k/420k pair has identical validation and test rows by fingerprint. The larger training sample expands the user and video embedding vocabulary, so it also increases the parameter count.
- **Checkpointing:** Select the checkpoint with the lowest summed validation binary cross-entropy across tasks. The original runs train for up to 20 epochs. The richer runs use regularization and stop after three epochs without validation improvement. The test metrics use the selected checkpoint.

## What each model row does

| Model | Inputs and computation | Role in the comparison |
|---|---|---|
| Weighted dot product | Looks up user and video embeddings, applies a task-specific weighted dot product, and adds user/video biases. | Cheapest ID-only reference. |
| Small MLP | Concatenates user and video embeddings and passes them through two small hidden layers before scoring the three tasks. | Tests whether a modest nonlinear interaction is worth the additional compute. |
| Deep interaction MLP | Adds elementwise product and absolute difference features and uses a deeper, wider network. | Tests whether additional ID-only interaction capacity improves on the small MLP. |
| Original pooled history | Adds the mean embedding of up to 20 earlier videos to the deep interaction MLP. | Tests how much an unweighted history summary adds. |
| Original candidate attention | Uses the candidate video embedding to weight those same historical video embeddings, then passes the summary to the deep interaction MLP. | Tests candidate weighting with the same original history inputs. |
| Richer pooled history | Encodes up to 40 earlier events using video IDs, recency, prior click/like/long-view outcomes, and watch fraction. Averages the event vectors and also uses historical user/video counts and engagement rates. | Control for richer inputs with simple averaging, measured at 140k on seed 42 and at 420k on all three seeds. |
| Richer candidate attention | Uses the same richer inputs, with separate learned attention queries for click, like, and long view. The queries use the current user and candidate video. | Tests whether task-specific weighting improves on averaging those inputs. |
| Richer attention with 420k training rows | Fits the same richer attention architecture on 420,000 training targets and still processes up to 40 historical events per prediction. | Tests sensitivity to more training data at the same seed and on the same holdout. |

## Model architectures

All runs use 16-dimensional user and video embeddings. Let `u` be the user embedding and `v` the candidate video embedding. Each model emits three logits in click, like, and long-view order. Layer widths below include the input and output.

| Model family | Architecture used in these runs |
|---|---|
| Weighted dot product | For each task, multiply `u` and `v` elementwise, weight the 16 terms with learned task-specific weights, and sum. Add a global task bias and user/video-specific task biases. |
| Small MLP | Concatenate `[u, v]` and apply **32 → 64 → 32 → 3** with ReLU after the hidden layers. Add the same three bias components as the dot-product model. |
| Deep interaction MLP | Concatenate `[u, v, u*v, abs(u-v)]` and apply **64 → 128 → 128 → 64 → 3** with ReLU after the hidden layers. Add the same three bias components. |
| Original history models | Add a 16-wide history summary to the deep MLP's 64 interaction features and apply **80 → 128 → 128 → 64 → 3** with ReLU. Use a masked mean for pooling. For attention, score each of up to 20 past video embeddings by its scaled dot product with `v`, then take a masked softmax-weighted sum. One summary is shared across the three tasks. |
| Richer history models | Encode up to 40 events as 16-wide vectors. Project six event features to 16 dimensions and add the historical video embedding. Separately apply **72 → 64 → 32** to the current user/video interaction features and eight past-engagement features, using SiLU and dropout. Concatenate the 32-wide shared representation with a 16-wide history summary, then use a separate **48 → 1** linear head for each task. |

The richer event encoder's six features are prior click, like, long-view outcome, clipped watch fraction, log-scaled age, and an indicator for whether prior outcomes are available. The eight past-engagement inputs are four per entity for the user and candidate video: log-scaled prior count and three smoothed outcome rates.

The richer pooled model gives all three heads the same masked mean history vector. The richer attention model projects `[u, v]` from 32 to 48 dimensions to create three 16-wide queries. It projects each event vector through a shared **16 → 16** key layer and computes a separate masked attention-weighted sum for each task. The event vectors themselves serve as values. The 140k- and 420k-row versions use this same forward pass.

## Code pointers

Links assume this README is placed in `experiments/exp001_complexity_baseline/`. The function names also make the entry points searchable if line numbers shift.

| To find | Start here |
|---|---|
| ID-only model layers and logits | [`Expert.__init__`](../../src/training/benchmark_expert_complexity.py#L63) and [`Expert.forward`](../../src/training/benchmark_expert_complexity.py#L80) |
| Baseline sampling and chronological split | [`make_real`](../../src/training/benchmark_expert_complexity.py#L49) and [baseline `run`](../../src/training/benchmark_expert_complexity.py#L117) |
| Shared history cutoff, held-out overlap check, and ID vocabulary | [`history_source`](kuairand_history_experiment.py#L24) and [`target_ids`](kuairand_history_experiment.py#L41) |
| Original history construction and pooling or attention | [`load_data`](kuairand_history_experiment.py#L50), [`HistoryExpert`](kuairand_history_experiment.py#L85), and [`HistoryExpert.forward`](kuairand_history_experiment.py#L99) |
| Richer feature construction, 30-minute availability buffer, and additional training rows | [`past_statistics`](kuairand_attention_v2.py#L19) and [`load_data`](kuairand_attention_v2.py#L40) |
| Richer layers, task-specific attention, and prediction heads | [`BehavioralExpert`](kuairand_attention_v2.py#L87), [`encode_history`](kuairand_attention_v2.py#L113), and [`forward`](kuairand_attention_v2.py#L131) |
| History training and checkpoint selection | [original `run`](kuairand_history_experiment.py#L119) and [richer `run`](kuairand_attention_v2.py#L142) |
| Metric calculations and CPU inference timing used by all runs | [`evaluate`](../../src/training/benchmark_expert_complexity.py#L95) and [`latency`](../../src/training/benchmark_expert_complexity.py#L107) |

## Results — frozen history

Use this table for comparisons where history must be independent of validation and test data. Task cells show **ROC-AUC / average precision**. Unless a row says *seed 42*, scores are means across seeds 42–44.

| Expert | Click | Like | Long view |
|---|---:|---:|---:|
| Original pooled history | .6847 / .6338 | .6949 / .0623 | .6863 / .5038 |
| Original candidate attention | .6852 / .6340 | .6947 / .0622 | .6866 / .5040 |
| Richer pooled history, *seed 42* | .7255 / .6854 | .6845 / .1349 | .7280 / .5598 |
| Richer candidate attention | .7215 / .6772 | .7761 / .1726 | .7240 / .5544 |
| Richer candidate attention, *seed 42* | .7218 / .6803 | .7984 / .1955 | .7245 / .5548 |
| Richer pooled history with 420k training rows | .7274 / .6836 | .7828 / .2034 | .7308 / .5624 |
| Richer attention with 420k training rows | **.7284 / .6851** | **.8191 / .2205** | **.7322 / .5644** |
| Richer attention with 420k training rows, *seed 42* | .7305 / .6901 | .8241 / .2302 | .7336 / .5660 |

### Matched pooling versus attention at 420k

Both models used 420,000 training rows, the same frozen history features, and identical validation and test rows within each seed. Attention led in AUC on every task in every seed. Its mean AUC gains over pooling were .0010 for click, .0363 for like, and .0014 for long view. Like average precision rose from .2034 to .2205. Median CPU inference was 6.59 ms per 1,024 prepared examples for pooling and 7.26 ms for attention. Both variants instantiate the same parameter count, but pooling skips the attention computation.

### Matched 140k versus 420k comparison

Each cell shows held-out ROC-AUC with 140k → 420k training targets. Each pair used the same seed's 30,000 validation and 30,000 test rows.

| Seed | Click | Like | Long view |
|---:|---:|---:|---:|
| 42 | .7218 → .7305 | .7984 → .8241 | .7245 → .7336 |
| 43 | .7189 → .7259 | .8156 → .8261 | .7213 → .7314 |
| 44 | .7238 → .7289 | .7143 → .8071 | .7263 → .7317 |
| Mean | **.7215 → .7284** | **.7761 → .8191** | **.7240 → .7322** |

All nine task-by-seed AUC comparisons improved. The 420k runs had a median measured CPU inference latency of 7.26 ms per batch of 1,024 preassembled examples. The two training sizes have the same forward-pass architecture and history limit. Separate timing runs do not establish a change in inference cost due to training-set size.

For the seed-42 pooling control, averaging performed better than 140k-row attention on click and long view. Attention performed better on like. The archived ID-only metrics below remain a separate reference because the original ID-only runner built its ID vocabulary from all sampled splits. No held-out targets are used to construct the frozen history inputs.

All thirteen frozen result files passed the source timestamp, overlap, and matched-holdout checks. In a separate perturbation check, changing held-out outcomes and embargoed watch signals changed the held-out labels but left frozen model inputs and stored history signals identical. The same target holdouts were used in the earlier replay, so the frozen reruns measure the protocol change on a matched sample.

## Earlier results — rolling history

Task cells show **ROC-AUC / average precision**. Higher is better for both. Average precision summarizes precision–recall performance and is especially informative for likes, whose test prevalence was about 2%. Unmarked rows report mean quality and median parameter count and inference latency across seeds 42–44. The rows marked *seed 42* are single runs.

| Expert | Click | Like | Long view | Params | Est. MACs / example | CPU ms / 1,024 |
|---|---:|---:|---:|---:|---:|---:|
| Weighted dot product | .614 / .559 | .648 / .052 | .612 / .427 | 583k | 48 | 0.65 |
| Small MLP | .688 / .638 | .704 / .075 | .690 / .510 | 587k | 4.2k | 0.83 |
| Deep interaction MLP | .674 / .619 | .673 / .048 | .678 / .492 | 616k | 33.0k | 1.90 |
| Original pooled history | .690 / .640 | .695 / .055 | .694 / .514 | 618k | 35.0k | 2.52 |
| Original candidate attention | .690 / .641 | .696 / .056 | .694 / .514 | 618k | 35.6k | 2.84 |
| Richer pooled history, *seed 42* | .740 / .703 | .694 / .134 | .742 / .579 | 499k | 10.6k | 8.10 |
| Richer candidate attention | .733 / .692 | .836 / .237 | .735 / .569 | 499k | 26.3k | 8.92 |
| Richer attention with 420k training rows, *seed 42* | **.744 / .707** | **.847 / .282** | **.747 / .587** | 528k | 26.3k | 8.00 |

### Reading the results

- **ID-only baseline.** The small MLP led the other ID-only experts on all three tasks in every seed. The deep interaction MLP used about 8× the estimated arithmetic and took about 2.3× as long per CPU batch as the small MLP.
- **Original history.** Pooling and attention produced very similar results. Both raised mean long-view AUC from .690 for the small MLP to .694. Mean like average precision fell from .075 to roughly .055–.056.
- **Matched pooling versus attention.** On seed 42 with 140k training rows, richer pooling scored .7405 click and .7418 long-view AUC, compared with .7335 and .7353 for richer attention. Richer attention scored .8244 like AUC versus .6937 for pooling, and raised like average precision from .1336 to .2280. This comparison covers one seed.
- **Matched training-data comparison.** Increasing training rows from 140k to 420k on seed 42 raised richer-attention AUC from .7335 to .7440 for click, .8244 to .8467 for like, and .7353 to .7470 for long view. Like average precision rose from .2280 to .2825. This comparison covers one seed and one logging period.

### Reading the cost columns

- **Params** counts learned parameters, including embedding tables. Richer pooling's count includes the query and key layers instantiated by the shared implementation even though its forward pass skips them.
- **Estimated MACs** counts selected multiply–accumulate operations per example, mainly dense layers and attention products at the configured history length. It excludes embedding and history lookups, memory traffic, and operations such as masking, pooling reductions, and softmax. For example, the richer attention estimate is lower than the original attention estimate, but its actual CPU forward pass is slower.
- **CPU ms / 1,024** is measured inference latency in milliseconds for a batch of 1,024 examples, with four CPU threads and preassembled history inputs. It includes lookups and computation inside the forward pass and excludes training and online feature preparation. The **8.00 ms** number for the **420k-row** model measures inference only. Its **420,000** rows are the training set size. Separate timing runs can vary, so the 8.00 and 8.92 ms measurements do not establish that more training data makes inference faster.

These results characterize logged performance for this standard-policy period. The larger-data and richer-pooling comparisons are single-seed measurements. The table gives batch latency at one batch size and does not measure end-to-end serving latency.

## Files and reproduction

Place this README and the two history scripts at the root of `experiments/exp001_complexity_baseline`. In the updated ZIP, frozen and earlier rolling outputs have separate filenames under `results/kuairand/`. The JSON files contain per-task ROC-AUC, average precision, binary cross-entropy, and class prevalence, along with checkpoint, timing, and run configuration details.

| File or pattern | Contents |
|---|---|
| `src/training/benchmark_expert_complexity.py` (from repository root) | Existing runner for dot product, small MLP, and deep interaction MLP. |
| `kuairand_history_experiment.py` | Runner for original pooled history and original candidate attention. |
| `kuairand_attention_v2.py` | Runner for richer pooling, richer attention, and the larger training set. |
| `results/kuairand/kuairand_200k_seed{42,43,44}.json` | Three ID-only experts, one result file per seed. |
| `results/kuairand/kuairand_200k_history_seed{42,43,44}.json` | Two original history experts, one result file per seed. |
| `results/kuairand/kuairand_attention_v2_seed{42,43,44}.json` | Richer attention with 140,000 training rows. |
| `results/kuairand/kuairand_v2_mean_seed42.json` | Richer pooling control with 140,000 training rows. |
| `results/kuairand/kuairand_attention_v2_moredata_seed42.json` | Richer attention with 420,000 training rows and the matched seed-42 holdout. |
| `results/kuairand/kuairand_frozen_*.json` | Frozen-history results, including the cutoff, overlap check, and holdout fingerprint in `history_audit`. |
| `results/kuairand/kuairand_frozen_mean_moredata_seed{42,43,44}.json` | Richer pooled history with 420,000 training rows on the same splits as the corresponding 420k attention runs. |

### Step 1 — Prepare the experiment folder and Python

Extract the results ZIP into `experiments/exp001_complexity_baseline` so the two history scripts sit beside this README. Keep the existing repository baseline script under `src/training/`. Run the following blocks in order in the **same PowerShell session**. These commands write to `results/kuairand_reproduced/`, leaving the reference JSON files available for comparison.

~~~powershell
Set-Location -LiteralPath 'C:\Users\agraw\projects\embeddings\expertscaling\experiments\exp001_complexity_baseline'
$ErrorActionPreference = 'Stop'
$project = (Resolve-Path ../..).Path
$data = Join-Path $project 'data/KuaiRand-Pure/data/log_standard_4_08_to_4_21_pure.csv'
$baseline = Join-Path $project 'src/training/benchmark_expert_complexity.py'
$out = (New-Item -ItemType Directory -Force 'results/kuairand_reproduced').FullName
$seeds = @(42, 43, 44)
$reproPython = (Get-Command python -CommandType Application | Select-Object -First 1).Source

foreach ($inputFile in @($baseline, $data, 'kuairand_history_experiment.py', 'kuairand_attention_v2.py')) {
    if (-not (Test-Path -LiteralPath $inputFile -PathType Leaf)) { throw "Missing input: $inputFile" }
}
$expectedHash = '5BB6EB0B3D9F47E5436CB5DC82EE1899B845EBF9750A5560B801E929E18BD41C'
if ((Get-FileHash -LiteralPath $data -Algorithm SHA256).Hash -ne $expectedHash) {
    throw 'The KuaiRand-Pure input differs from the exact file used for the reported runs.'
}
& $reproPython -B -c "import sys, torch, numpy, pandas, sklearn; print(sys.version.split()[0], torch.__version__, numpy.__version__, pandas.__version__, sklearn.__version__)"
if ($LASTEXITCODE -ne 0) { throw 'The selected Python cannot import the benchmark dependencies.' }
~~~

The measured setup was Python **3.13.7**, PyTorch **2.9.0+cpu**, NumPy **2.3.4**, pandas **2.3.3**, and scikit-learn **1.9.1**. If these are already installed, continue to Step 2. To make a separate environment with those versions, run this optional block using the same Python version:

~~~powershell
& $reproPython -m venv .venv
if ($LASTEXITCODE -ne 0) { throw 'Could not create the Python environment.' }
$reproPython = (Resolve-Path '.venv/Scripts/python.exe').Path
& $reproPython -m pip install --index-url https://download.pytorch.org/whl/cpu 'torch==2.9.0+cpu'
if ($LASTEXITCODE -ne 0) { throw 'Could not install CPU PyTorch.' }
& $reproPython -m pip install 'numpy==2.3.4' 'pandas==2.3.3' 'scikit-learn==1.9.1' 'scipy==1.18.1' 'joblib==1.6.0' 'threadpoolctl==3.8.0'
if ($LASTEXITCODE -ne 0) { throw 'Could not install the benchmark dependencies.' }
~~~

### Step 2 — Reproduce the three ID-only runs

Each invocation trains dot product, small MLP, and deep interaction MLP. The inline wrapper converts the CSV path in the saved configuration to a JSON string. It leaves training and evaluation unchanged.

~~~powershell
$baselineRunner = 'import functools, json, runpy, sys; json.dumps = functools.partial(json.dumps, default=str); script = sys.argv.pop(1); runpy.run_path(script, run_name="__main__")'
foreach ($seed in $seeds) {
    $destination = Join-Path $out "kuairand_200k_seed$seed.json"
    & $reproPython -B -u -c $baselineRunner $baseline --data $data --rows 200000 --epochs 20 --seed $seed --dim 16 --batch 2048 --threads 4 --lr 0.003 --decay 0.00001 --output $destination
    if ($LASTEXITCODE -ne 0) { throw "ID-only benchmark failed for seed $seed." }
}
~~~

### Step 3 — Reproduce the earlier rolling runs with the original history model

Each invocation trains both mean pooling and candidate attention over the same 20-video history.

~~~powershell
$common = @('--project', $project, '--data', $data, '--rows', '200000',
            '--epochs', '20', '--dim', '16', '--batch', '2048', '--threads', '4')
foreach ($seed in $seeds) {
    $destination = Join-Path $out "kuairand_200k_history_seed$seed.json"
    & $reproPython -B -u kuairand_history_experiment.py @common --history-size 20 --history-protocol rolling --seed $seed --output $destination
    if ($LASTEXITCODE -ne 0) { throw "Original history benchmark failed for seed $seed." }
}
~~~

### Step 4 — Reproduce the earlier rolling runs with the richer history model

The main attention runs use 140,000 training targets per seed. The larger run adds 280,000 earlier training targets while keeping seed 42's validation and test targets fixed. The richer runner applies early stopping within the 20-epoch cap.

~~~powershell
foreach ($seed in $seeds) {
    $destination = Join-Path $out "kuairand_attention_v2_seed$seed.json"
    & $reproPython -B -u kuairand_attention_v2.py @common --history-size 40 --history-protocol rolling --pooling attention --extra-train 0 --seed $seed --output $destination
    if ($LASTEXITCODE -ne 0) { throw "Richer attention failed for seed $seed." }
}

$destination = Join-Path $out 'kuairand_v2_mean_seed42.json'
& $reproPython -B -u kuairand_attention_v2.py @common --history-size 40 --history-protocol rolling --pooling mean --extra-train 0 --seed 42 --output $destination
if ($LASTEXITCODE -ne 0) { throw 'Richer pooling failed.' }

$destination = Join-Path $out 'kuairand_attention_v2_moredata_seed42.json'
& $reproPython -B -u kuairand_attention_v2.py @common --history-size 40 --history-protocol rolling --pooling attention --extra-train 280000 --seed 42 --output $destination
if ($LASTEXITCODE -ne 0) { throw 'The 420k-row attention run failed.' }
~~~

### Step 5 — Verify the outputs

Expect 11 JSON files. This checks the expert counts, split sizes, and that all three richer seed-42 runs used the same validation and test records. For an inference comparison, run the commands sequentially on the same computer with other CPU-heavy jobs stopped. CPU timing varies with hardware and system load.

~~~powershell
$expected = [ordered]@{}
foreach ($seed in $seeds) {
    $expected["kuairand_200k_seed$seed.json"] = 3
    $expected["kuairand_200k_history_seed$seed.json"] = 2
    $expected["kuairand_attention_v2_seed$seed.json"] = 1
}
$expected['kuairand_v2_mean_seed42.json'] = 1
$expected['kuairand_attention_v2_moredata_seed42.json'] = 1
$readback = @{}
foreach ($name in $expected.Keys) {
    $record = Get-Content -LiteralPath (Join-Path $out $name) -Raw | ConvertFrom-Json
    if ($record.results.Count -ne $expected[$name]) { throw "Unexpected expert count in $name" }
    $trainRows = if ($name -like '*moredata*') { 420000 } else { 140000 }
    foreach ($expert in $record.results) {
        $split = if ($null -ne $expert.train_rows) { $expert } else { $record }
        if ($split.train_rows -ne $trainRows -or $split.val_rows -ne 30000 -or $split.test_rows -ne 30000) {
            throw "Unexpected split in $name"
        }
    }
    $readback[$name] = $record
}
$holdout = $readback['kuairand_attention_v2_seed42.json'].results[0].heldout_fingerprint
foreach ($name in @('kuairand_v2_mean_seed42.json', 'kuairand_attention_v2_moredata_seed42.json')) {
    if (-not $holdout -or $readback[$name].results[0].heldout_fingerprint -ne $holdout) {
        throw "Holdout mismatch in $name"
    }
}
Write-Host "Verified $($expected.Count) files, split sizes, and the matched seed-42 holdout."
~~~

### Reproduce and verify the frozen-history benchmark

After Step 1, run this block for the frozen benchmark. It uses separate filenames and does not need any of the rolling-history runs.

~~~powershell
$frozen = @('--project', $project, '--data', $data, '--rows', '200000',
            '--epochs', '20', '--dim', '16', '--batch', '2048', '--threads', '4',
            '--history-protocol', 'frozen')
foreach ($seed in $seeds) {
    & $reproPython -B -u kuairand_history_experiment.py @frozen --history-size 20 --seed $seed --output (Join-Path $out "kuairand_frozen_history_seed$seed.json")
    if ($LASTEXITCODE -ne 0) { throw "Frozen original history failed for seed $seed." }
    & $reproPython -B -u kuairand_attention_v2.py @frozen --history-size 40 --seed $seed --output (Join-Path $out "kuairand_frozen_attention_seed$seed.json")
    if ($LASTEXITCODE -ne 0) { throw "Frozen richer attention failed for seed $seed." }
    & $reproPython -B -u kuairand_attention_v2.py @frozen --history-size 40 --pooling attention --extra-train 280000 --seed $seed --output (Join-Path $out "kuairand_frozen_attention_moredata_seed$seed.json")
    if ($LASTEXITCODE -ne 0) { throw "Frozen 420k-row run failed for seed $seed." }
    & $reproPython -B -u kuairand_attention_v2.py @frozen --history-size 40 --pooling mean --extra-train 280000 --seed $seed --output (Join-Path $out "kuairand_frozen_mean_moredata_seed$seed.json")
    if ($LASTEXITCODE -ne 0) { throw "Frozen 420k-row pooling failed for seed $seed." }
}
& $reproPython -B -u kuairand_attention_v2.py @frozen --history-size 40 --pooling mean --seed 42 --output (Join-Path $out 'kuairand_frozen_mean_seed42.json')
if ($LASTEXITCODE -ne 0) { throw 'Frozen richer pooling failed.' }

$files = @(Get-ChildItem -LiteralPath $out -Filter 'kuairand_frozen_*.json')
if ($files.Count -ne 13) { throw 'Expected thirteen frozen-history result files.' }
$frozenReadback = @{}
foreach ($file in $files) {
    $record = Get-Content -LiteralPath $file.FullName -Raw | ConvertFrom-Json
    $audit = $record.history_audit
    if ($audit.protocol -ne 'frozen' -or $audit.heldout_source_overlap -ne 0 -or $audit.history_source_max_ms -ge $audit.validation_start_ms) {
        throw "History isolation failed: $($file.Name)"
    }
    if ($file.Name -notlike '*frozen_history*' -and $audit.history_outcome_cutoff_ms -ne ($audit.validation_start_ms - 1800000)) {
        throw "Outcome availability cutoff failed: $($file.Name)"
    }
    $frozenReadback[$file.Name] = $record
}
foreach ($seed in $seeds) {
    $original = $frozenReadback["kuairand_frozen_history_seed$seed.json"].history_audit
    $richer = $frozenReadback["kuairand_frozen_attention_seed$seed.json"].history_audit
    $larger = $frozenReadback["kuairand_frozen_attention_moredata_seed$seed.json"]
    $pooled = $frozenReadback["kuairand_frozen_mean_moredata_seed$seed.json"]
    if ($original.heldout_fingerprint -ne $richer.heldout_fingerprint -or
        $larger.history_audit.heldout_fingerprint -ne $richer.heldout_fingerprint -or
        $pooled.history_audit.heldout_fingerprint -ne $richer.heldout_fingerprint) {
        throw "Holdout mismatch for seed $seed"
    }
    foreach ($run in @($larger, $pooled)) {
        if ($run.results[0].train_rows -ne 420000 -or $run.results[0].val_rows -ne 30000 -or
            $run.results[0].test_rows -ne 30000) { throw "Unexpected 420k split for seed $seed" }
    }
    if ($pooled.results[0].kind -ne 'mean') { throw "Unexpected pooling kind for seed $seed" }
}
$seed42 = $frozenReadback['kuairand_frozen_attention_seed42.json'].history_audit.heldout_fingerprint
if ($frozenReadback['kuairand_frozen_mean_seed42.json'].history_audit.heldout_fingerprint -ne $seed42) {
    throw 'Holdout mismatch in the richer pooling control.'
}
Write-Host 'Verified frozen history isolation and matched holdouts for all thirteen runs.'
~~~
