# Experiment 006 — Direct and task-aware expert routing

This experiment compares the existing E1-first cascade with routing that chooses experts before E1 runs. It uses the same corrected 420k E1/E2/E3 checkpoints. No expert or existing router was changed.

## Policies

| Policy | Available choices |
|---|---|
| Fixed E1, E2, E3 | One expert for all three tasks. |
| E1-first cascade | The tiny predictor from Experiment 005 reads E1 logits, then conditionally invokes E3 under the previously selected threshold and task mode. |
| Direct binary | Choose E1 or E3 for the entire interaction before either expert runs. |
| Direct three-way | Add E2 as an option for the entire interaction. |
| Task-aware | Choose E1, E2, or E3 separately for click, like, and long view. Evaluate all 27 task assignments and pay once per distinct expert executed. |

All three direct policies share a small 11→16→6 predictor. It reads known-ID flags, frozen user/video count and engagement summaries, and frozen user history length. Its outputs estimate E2 and E3 BCE gains relative to E1 for each task. It does not read an expert's logits. Training and checkpoint selection use the earlier standard controller-training and validation splits. Expert weights and frozen histories are unchanged.

## Cost accounting and validation

The predicted mean task gain is offset by a penalty for the **set of experts required**. The proxy cost table measures the seven possible nonempty expert sets at batch size 1,024 on validation. Mixed E2/E3 routes assemble rich features once for the union of selected rows, then execute each independently trained encoder as needed. For test latency, measure the real conditional path from raw IDs and timestamps, including mask creation, gathering, feature assembly, experts, and logit merging. Report batch-1 and batch-1,024 medians and p95s. Network and service overhead are outside this local benchmark.

Tune the policy penalty on validation under a batch-latency cap of 70% of always-E3. Prioritize candidates within the existing like guardrails: at most +.001 absolute like BCE and at most −.005 absolute like AP relative to E3. If none meet both criteria, report the best candidate under the cost cap as a diagnostic. A shared validation cap does not guarantee identical realized test latencies.

The direct-policy oracle uses the same allowed assignments and expert-set cost table, with the router's realized mean modeled cost as its budget. The reported oracle is a label-aware lower bound on BCE from the cost-constrained relaxation, rather than a claim of matched observed wall time. For the E1-first cascade, match its actual number of E3 calls and retain the same E1-first and task-mode constraints. Oracle recovery therefore measures the available headroom within each family's own action space.

## Data

Report the reused standard holdout and 90,000 previously unscored randomized interactions from the same later logging window. The randomized sample excludes exact interaction keys tested in Experiments 003–005. A genuinely later logging period remains unavailable. Timing decisions use validation before test. Confidence intervals resample users after averaging paired BCE differences over the three fitted seeds.

## E3 task-subset profiling

The separate microbenchmark runs on the same E3 checkpoint: full output, like only, click plus long view, and shared trunk only. The trunk still does raw feature lookup, event encoding, key projection, and the shared representation, stopping before task queries, attention weighting, and prediction heads. The subset variants verify that requested logits match the full model. Time batch sizes 1, 256, and 1,024 so the results cover a smaller upgraded batch as well as the standard batch.

## Results

Macro BCE is the mean across seeds. Local CPU latency is the median of the per-seed batch medians. Lower is better.

| Policy | Standard BCE | Standard ms / 1,024 | Randomized BCE | Randomized ms / 1,024 |
|---|---:|---:|---:|---:|
| Fixed E1 | .43027 | 1.10 | .40478 | 1.13 |
| Fixed E2 | .42749 | 8.11 | .40435 | 8.02 |
| Fixed E3 | .42389 | 9.35 | .39703 | 9.09 |
| E1-first cascade | .42454 | 5.82 | .38580 | 5.97 |
| Direct E1/E3 | .42839 | 6.37 | .40179 | 6.62 |
| Direct E1/E2/E3 | .42986 | 5.95 | .40360 | 6.57 |
| Direct task-aware | .43004 | 4.68 | .40405 | 6.08 |

- **Direct routing reduced single-request tails over the cascade.** On the randomized cohort, the direct binary path had **1.44 ms** p95, compared with **1.73 ms** for the cascade and **1.31 ms** for fixed E3. Direct task-aware fell to **0.88 ms**, while using E1 on **98.5%** of requests and scoring substantially worse on BCE than the cascade and E3.
- **None of the direct policy families met the like guardrails and latency cap on validation in any seed.** The test rows above are cost-capped diagnostics. Adding E2 did not beat binary routing on macro BCE at the selected points. The three-way router used E2 on only **0.8%** of standard and **1.5%** of randomized interactions. The selected task-aware policies almost never mixed experts. These results describe the tested context-only head and operating points. They leave open whether stronger cheap signals or cheaper shared execution would make E2 or mixed assignments worthwhile.
- **Overhead still matters.** The diagnostic controller-only profile, from raw IDs through the choice, took about **0.81–1.19 ms per 1,024** for the direct variants. That is roughly **12–26%** of their measured batch medians, depending on cohort and family. It includes context lookup and assignment scoring and excludes experts. The E1-first reference retains its earlier controller design.
- **Oracle headroom remains.** The direct binary policy recovered **9.3%** of its own modeled-cost oracle gain on standard interactions and **8.6%** on randomized interactions. The E1-first cascade recovered **12.4%** and **36.1%** of its own matched-call oracle gain. These denominators differ because the allowed actions and realized budgets differ. For direct quality–cost comparisons, use the measured points above.

### E3 profiling

| E3 forward path | Batch 1 p50 | Batch 256 p50 | Batch 1,024 p50 |
|---|---:|---:|---:|
| All three tasks | .901 ms | 4.04 ms | 9.51 ms |
| Like only | .827 ms | 3.77 ms | 9.00 ms |
| Click + long view | .849 ms | 4.02 ms | 9.04 ms |
| Shared trunk only | .704 ms | 3.57 ms | 8.16 ms |

Requested scores matched the full checkpoint within `1e-6` logit on all three seeds. Like-only saved about **5–7%** on the two batched measurements. The shared trunk still took about **86%** of full E3 latency at 1,024. Selective heads are a modest optimization with these weights. A jointly trained E2/E3 encoder would be a separate experiment.

**Decision:** Keep E1-first as the quality–cost reference. Focus next on making the direct decision more informative while protecting likes. The measured task subsets do not justify redesigning the experts yet.

### Follow-up: direct dispatch

A controlled follow-up kept the original direct-binary predictor and threshold fixed and changed only how its decisions were executed. The original code uses task-level masks and score merging. The simpler binary path sends each whole request to its chosen expert and restores the three scores in one operation. On the same randomized batches, the original direct path took **6.81 ms**, the simpler path **5.45 ms**, and the E1-first cascade **5.61 ms** per 1,024 requests. Routing decisions and predictions matched on the checked batches. This was a separate timing run, so the table above preserves the originally executed benchmark. It does not change the original BCE or upgrade-ranking results.

Use whole-request dispatch for binary-routing comparisons. Keep generic task-aware dispatch for future tests that actually assign different experts to different tasks. If the simpler path makes more upgrades affordable, retune the upgrade policy on validation and report its new operating point separately. Full retraining of Experiment 006 is unnecessary for the implementation-only comparison.

[Experiment 007](../exp007_direct_predictor_tuning/README.md) records the separate cutoff and gain-predictor comparison using the simpler dispatcher.

## Reproduction

From this experiment folder, point PowerShell to the prior extracted experiment folders and original checkpoints. The programs verify checkpoint SHA-256 against the Experiment 002 manifest. If regenerating weights, regenerate the upstream artifacts with the new checkpoints.

~~~powershell
$data = 'C:\Users\agraw\projects\embeddings\expertscaling\data\KuaiRand-Pure\data'
$common = @('--early', (Join-Path $data 'log_standard_4_08_to_4_21_pure.csv'),
            '--random', (Join-Path $data 'log_random_4_22_to_5_08_pure.csv'),
            '--exp002', '..\exp002_expert_complementarity',
            '--exp004', '..\exp004_router_efficiency',
            '--exp005', '..\exp005_serving_frontier',
            '--baseline-results', '..\expertscaling_420k_baseline\results',
            '--output', 'reproduced')
$checkpoints = 'C:\Users\agraw\Documents\Codex\2026-11-28\referenced-chatgpt-conversation-this-is-an\work\expertscaling_matched_420k'
$standard = Join-Path $data 'log_standard_4_22_to_5_08_pure.csv'
$exp003 = '..\exp003_context_predictor'
python -B -u run_experiment.py @common --standard $standard --exp003 $exp003 --checkpoints $checkpoints
if ($LASTEXITCODE -ne 0) { throw 'Direct routing benchmark failed.' }
python -B -u profile_task_subsets.py @common --checkpoints $checkpoints
if ($LASTEXITCODE -ne 0) { throw 'E3 subset benchmark failed.' }
python -B -u profile_controller.py @common --standard $standard --exp003 $exp003
if ($LASTEXITCODE -ne 0) { throw 'Controller benchmark failed.' }
python -B make_scorecard.py --folder reproduced
if ($LASTEXITCODE -ne 0) { throw 'Scorecard generation failed.' }
~~~

See [the scorecard](results/scorecard.json) for task BCE, ROC-AUC and average precision, confidence intervals, oracle recovery, and BCE saved per added µs. [The quality–cost plot](results/routing_comparison.png) shows the validation-selected operating points, with the complete validation sweep in [the candidate table](results/validation.csv). The raw data and checkpoints remain external.
