# Experiment 004 — Does selective attention pay for itself?

Test the hypothesis that **small MLP + cheap predictor + selective attention** can match or beat always running the rich attention expert while using less CPU time. E1 is the matched 420k small MLP, E3 is the matched 420k richer attention model, and the predictor is the 147-parameter five-input tiny MLP from Experiment 003.

## Success metrics

1. **Predictor overhead:** measure E1 alone and E1 plus the three-score predictor, including its feature assembly. Report their latency difference. Compare that overhead with the savings from skipping E3.
2. **Recoverable value:** compare the router with an **E1-first, shared-execution oracle** at the same realized number of attention calls. The oracle starts every interaction at E1, then chooses up to that many interactions for E3 using the true outcomes. For an upgraded interaction, it retains E1 for tasks on which E3 increases loss. Report `(BCE(E1) − BCE(router)) / (BCE(E1) − BCE(oracle))`. The budget is matched by E3 calls, and the ceiling excludes actual controller serving overhead.
3. **Quality per compute:** report **BCE saved versus E1 per additional CPU µs per interaction**, with per-interaction cost estimated from the measured batch-1,024 path. Also compare the raw latency and macro BCE with always-E3. The ratio helps explain incremental value, and the raw comparison determines whether the cheaper mixture wins outright.
4. **Quality and serving checks:** report per-task BCE, ROC-AUC and average precision, and batch-1 and batch-1,024 p50/p95. A lower macro BCE and a lower measured latency justify a faster/better claim for that measured setting. For the primary macro BCE comparison, inspect the paired uncertainty interval. No equivalence margin was chosen, and macro gains do not guarantee gains on every task.

## What the router does

E1 runs first and emits three task logits. The predictor reads those logits plus the two known-ID flags and estimates the gain from E3 on each task. It pools the positive predicted gains into one score for the interaction. If that score crosses the validation-selected threshold, E3 runs once. The policy either takes E3 only for tasks with positive predicted gain, or switches all three tasks to E3. Both options are compared on validation.

For each seed, the threshold grid targets 0–100% validation coverage. Select the lowest-validation-BCE policy within each of two batch-median latency ceilings, **50% of E3** and **80% of E3**. Latency is measured on the validation input batches, and the selected policy is fixed before either test cohort is scored. Actual test coverage and cost can differ.

## Data and profiling

- The predictor fits on the 177,270 Experiment 002 controller-training interactions. Checkpoint selection and router policy selection use the following 59,090 validation interactions. Expert checkpoints remain frozen, with checkpoint SHA-256 verified against the original experiment.
- The standard cohort reuses Experiment 002's 59,090 test interactions for historical comparison. The additional randomized cohort contains 90,000 interactions sampled from the random-exposure log after the controller-validation boundary. It excludes exact standard-log keys and exact interaction keys from Experiment 003's randomized cohort. It shares the same general calendar window, and measures a different exposure policy.
- All three seeds score the same evaluation rows. Intervals use 1,500 paired user-cluster bootstrap draws on the per-interaction, seed-averaged **router BCE minus E3 BCE**. Negative values favor routing. The interval reflects cohort variation for these fitted seeds. It does not establish generalization to other periods or policies.
- The CPU runner times actual conditional execution using prepared feature tensors: E1, the predictor, routing masks, selecting upgraded rows, E3 on those rows, and merging outputs. E3 never executes on an unselected row during the timed forward. This excludes upstream construction, retrieval, and serving of history features. It is not end-to-end online service timing.
- The profiling loop interleaves candidate paths on the same sampled inputs, uses four CPU threads, and reports each seed's p50 and p95. The reported aggregate is the median of the seed statistics. Quality runs also verify that the actual conditional output matches applying the same decisions to precomputed expert logits.

## Results and decision

Quality and call rates are means across seeds. CPU timings are medians of the per-seed statistics. Macro BCE is lower-is-better. “Oracle recovered” compares against an E1-first label-aware oracle with the same number of E3 calls as that particular router. “Gain per added µs” divides macro BCE saved over E1 by the measured added batch-forward CPU time per interaction.

| Cohort | Policy | Macro BCE | E3 calls | Oracle recovered | Batch-1,024 p50 | Gain per added µs |
|---|---|---:|---:|---:|---:|---:|
| Standard, reused | E1 | .43027 | 0% | — | 0.78 ms | — |
| Standard, reused | E3 | .42389 | 100% | — | 9.28 ms | .000770 |
| Standard, reused | Lean router | .42549 | 18.6% | 12.0% | 4.21 ms | .001429 |
| Standard, reused | Balanced router | .42369 | 46.3% | 12.2% | 6.79 ms | .001121 |
| Randomized, fresh | E1 | .40195 | 0% | — | 0.74 ms | — |
| Randomized, fresh | E3 | .39498 | 100% | — | 8.88 ms | .000877 |
| Randomized, fresh | Lean router | .38442 | 18.4% | 39.5% | 4.18 ms | .005211 |
| Randomized, fresh | Balanced router | .38316 | 44.4% | 31.0% | 5.91 ms | .003720 |

- **Predictor cost:** Adding the predictor and its feature assembly to E1 took about **0.27–0.30 ms per batch of 1,024**. Those savings and costs refer to the prepared-input model path.
- **Standard result:** The balanced router used **27% less batch-forward CPU time** and scored close to E3 in macro BCE. Its 95% paired interval for router minus E3 was **[−.00088, +.00052]**. This does not establish a quality win or formal equivalence.
- **Fresh randomized result:** The lean router reduced batch-forward time by **53%** and had lower macro BCE than E3, with a paired 95% interval of **[−.01143, −.00971]**. It saved about **5.9× as much macro BCE per added CPU µs** as E3 relative to E1. The balanced router also beat E3 on macro BCE.
- **Task guardrails:** On the fresh cohort, the lean router's BCE improved for click and long view, but like BCE was worse (**.03858 versus .03296** for E3). E3 also had higher ROC-AUC and average precision on all three tasks there. In particular, like average precision was **.04943 for E3 versus .04071 for the lean router**. The scorecard reports each task and metric separately.
- **Single-request tails:** Batch savings did not translate to a single-request p95 win. For the fresh cohort, batch-1 p95 was **1.59 ms for the lean router and 1.55 ms for E3**. An upgraded single request pays for both experts plus routing. On the reused standard cohort, the balanced router's batch-1 p95 was **1.83 ms versus 1.44 ms for E3**.

The data support a **better and cheaper macro-BCE result at batch 1,024 on the randomized cohort**. They do not establish that a cascade is better for every task, for ranking, for single-request tail latency, or for online serving with feature retrieval. Set task and latency guardrails before choosing a deployment policy.

## Files and reproduction

- [`run_experiment.py`](run_experiment.py) trains the tiny head, selects policies on validation, checks conditional outputs, and profiles the comparison.
- [`results/summary.json`](results/summary.json) includes per-seed quality and latency, selected policies, random-cohort provenance, and paired confidence intervals.
- [`results/scorecard.json`](results/scorecard.json) aggregates the three success metrics, per-task guardrails, and the paired intervals. [`make_scorecard.py`](make_scorecard.py) regenerates it.
- [`results/validation_frontier.csv`](results/validation_frontier.csv) contains every validation candidate and its measured batch cost. [`results/cpu.csv`](results/cpu.csv) contains all profiled paths.

Open PowerShell in the experiment directory. Use the matching Experiment 001 checkpoints and reports, plus the extracted Experiment 002 and 003 bundles. The original checkpoint bytes are required to match the Experiment 002 manifest. To use regenerated checkpoints, rebuild the upstream experiment artifacts with those checkpoints first.

~~~powershell
$data = 'C:\Users\agraw\projects\embeddings\expertscaling\data\KuaiRand-Pure\data'
$exp002 = '..\exp002_expert_complementarity'
$exp003 = '..\exp003_context_predictor'
$baseline = '..\expertscaling_420k_baseline\results'
$checkpoints = 'C:\Users\agraw\Documents\Codex\2026-11-28\referenced-chatgpt-conversation-this-is-an\work\expertscaling_matched_420k'
python -B -u run_experiment.py --early (Join-Path $data 'log_standard_4_08_to_4_21_pure.csv') --standard (Join-Path $data 'log_standard_4_22_to_5_08_pure.csv') --random (Join-Path $data 'log_random_4_22_to_5_08_pure.csv') --exp002 $exp002 --exp003 $exp003 --checkpoints $checkpoints --baseline-results $baseline --output reproduced --test-rows 90000
if ($LASTEXITCODE -ne 0) { throw 'Router efficiency experiment failed.' }
python -B make_scorecard.py --folder reproduced
if ($LASTEXITCODE -ne 0) { throw 'Scorecard generation failed.' }
~~~
