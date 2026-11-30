# Experiment 007 — Tuning the direct E1/E3 predictor

Test whether whole-request dispatch frees enough latency to recover predictive quality, and whether a small change to the gain predictor improves upgrade ranking. Every direct policy chooses one expert before either expert runs. The E1-first cascade remains the quality–cost reference. Task-aware execution stays out of this comparison.

## Dispatch control

Experiment 006's generic dispatcher built task masks and merged scores task by task. The simpler E1/E3 path groups whole requests by chosen expert and scatters all three logits at once. In the earlier controlled remeasurement, this reduced randomized batch-1,024 latency from **6.81 to 5.45 ms** with the routing decisions and predictions held fixed. Experiment 007 checks the same output equivalence and uses the simpler path for the old threshold and all new direct policies. The original Experiment 006 results remain as measured.

## What changes

| Policy | Predictor features | What is tuned |
|---|---|---|
| Original cutoff, simple dispatch | Existing Experiment 006 11-feature gain head | Nothing. Replay the original binary choice with simpler dispatch. |
| Retuned 11 | Same head and features | Upgrade cutoff only. |
| Task 11 | Same 11 frozen count, history, and known-ID inputs | Fit a small head to the three E1→E3 task gains. Tune cutoff and like-score weight. |
| Embedding 59 | The same 11 inputs plus two 16-element frozen E1 embedding lookups and their 16 elementwise products | Same head training, cutoff, and like weighting as Task 11. The lookup uses frozen weights in memory without running E1's MLP. |

All models train on out-of-sample expert losses. A router target is E1 BCE minus E3 BCE for the corresponding task. Both new heads have a 16-unit hidden layer and choose a checkpoint on validation by gain capture at fixed upgrade coverage. Weighting the predicted like gain changes ranking. Every actual upgrade still uses all three E3 scores. The validation procedure considers cutoffs at 12 coverage targets and, for the two new heads, like weights of 1, 2, 4, and 8.

## What counts as improvement

- **Same calls:** Rank the final test requests by predicted gain and give each policy exactly the same 20% E3 budget. Also compare the E1-logit predictor using the same all-three-task replacement. Report net BCE saved, precision and recall of beneficial upgrades, and the fraction of the identical label-aware oracle gain recovered. A beneficial upgrade is one where all-task mean BCE falls. Precision is the share of upgrades that help. Recall is the share of helpful opportunities captured. This is an offline ranking diagnostic and matches call count rather than wall time.
- **Locked serving policy:** Select the lowest macro BCE candidate on validation under a measured batch p50 cap of 70% of always-E3. Require like BCE within +.001 and like AP within −.005 of E3 when a qualifying candidate exists. If none qualify, report the best candidate under the latency cap as a diagnostic, and flag the failed guardrail. Use validation only to select a winner across model families and lock every cutoff before scoring.
- **Actual cost:** Time raw ID lookup, predictor features, whole-request dispatch, on-demand rich features, and conditional experts. Report batch-1 and batch-1,024 p50/p95. This is local CPU wall time, excluding network, queues, and external feature serving.
- **Quality intervals:** Use a paired user-cluster bootstrap for macro BCE differences from the original cutoff and from always-E3. Each bootstrap unit averages the three fitted seed outcomes on the same requests.

The standard cohort is the reused Experiment 002 holdout. The randomized cohort has 60,000 previously unscored interactions from the same later logging window, excluding exact interaction keys tested in Experiments 003–006 as well as the standard log. Checkpoints and frozen feature cutoffs are unchanged. A later logging period is still needed for a confirmatory generalization claim.

## Results

Macro BCE is averaged over seeds 42–44, and reported CPU p50 is the median of per-seed timing medians. Each seed selected Embedding 59 on validation. The selected-policy row in the scorecard uses its model family's timing, so duplicate measurements of the same route are not compared as separate variants.

| Policy | Standard macro BCE | Standard ms / 1,024 | Randomized macro BCE | Randomized ms / 1,024 |
|---|---:|---:|---:|---:|
| E1 | .43027 | 1.11 | .40242 | 1.17 |
| E3 | .42389 | 9.67 | .39474 | 9.76 |
| E1-first cascade | .42454 | 5.89 | .38341 | 6.17 |
| Original direct cutoff, simple dispatch | .42839 | 4.68 | .39935 | 5.83 |
| Retuned 11 | .42543 | 7.31 | .39488 | 8.49 |
| Task 11 | .42511 | 6.23 | .39452 | 8.48 |
| Embedding 59 | **.42216** | **6.60** | **.38152** | **7.62** |

- **Cutoff-only retuning recovered some BCE by spending more E3 calls.** On randomized requests, it lowered macro BCE by .00447 relative to the original cutoff. It did not change the ranking at fixed budget and did not clearly beat E3.
- **Embedding 59 improved the decisions.** At the same 20% E3-call count on randomized interactions, the original predictor recovered **9.9%** of oracle gain, Task 11 **10.3%**, Embedding 59 **41.0%**, and the E1-logit score **41.1%**. The embedding head's beneficial-upgrade precision was **67.8%**, compared with **51.7%** for the original predictor.
- **The embedding gain survives equal task weighting.** In a diagnostic with both new heads using a like weight of 1, the randomized recovery rose from **10.3%** with Task 11 to **45.4%** with Embedding 59. On standard it rose from **10.1%** to **19.7%**. This follow-up did not change the locked serving choices.
- **Standard operating point:** Embedding 59 beat E3 on paired macro BCE (difference interval **[−.00240, −.00105]**), reduced batch latency by **31.7%**, and passed the two like guardrails on the aggregate test estimates. This standard cohort was previously used.
- **Randomized operating point:** Embedding 59 beat E3 on paired macro BCE (difference interval **[−.01390, −.01253]**) and reduced batch latency by **21.9%**. The validation latency cap did not hold on this test cohort. Like AP passed, but like BCE was **.03583** versus **.03237** for E3, above the +.001 margin. Compared with the cascade, the embedding router traded higher batch p50 for slightly lower macro BCE on the point estimates.

The E1-first cascade was faster than always-E3 on both cohorts. Its macro BCE was slightly worse on reused standard traffic and better on randomized traffic. Embedding 59 beat always-E3 on macro BCE and batch latency on both cohorts. Its randomized like BCE and realized budget still need attention.

### Why the upgrades saved more loss

At the same 20% E3 budget, the randomized test uses exactly 12,000 E3 calls per seed for both direct predictors. A win means replacing all three E1 scores with E3 scores reduced mean BCE for that interaction.

| Randomized test, fixed E3 budget | Original direct | Embedding 59 |
|---|---:|---:|
| Beneficial upgrades | 51.7% | **67.8%** |
| Average BCE saved when an upgrade helped | .1353 | **.1907** |
| Average BCE added when an upgrade hurt | .0996 | .1273 |
| Net BCE saved per request vs. E1 | .00457 | **.01761** |

**Higher precision explains much of the gain.** A descriptive decomposition splits the randomized net gain difference of .01304 into .00886 from choosing wins more often and harmful upgrades less often, and .00419 from changes in the sizes of those wins and losses. That is about **68% from the improved mix of upgrades**. The calculation holds outcome sizes at the midpoint of the two policies for the rate term, then attributes the remainder to outcome sizes. The wins also became larger, even though the remaining harmful upgrades did more damage on average. On reused standard traffic, precision rose less (49.5% to 52.1%), and changes in gain/loss size accounted for the larger share of the improvement. These are accounting comparisons with the same number of calls.

### Why the embedding path takes longer than the cascade

The embedding prediction head is **59 → 16 → 3** (1,011 trainable parameters). E1's dense predictor is **32 → 64 → 32 → 3** (4,291 dense parameters, excluding embedding and task-bias tables). A narrower router does not imply a cheaper whole decision. The embedding path looks up frozen context and embeddings, multiplies the two vectors, and assembles a feature row before deciding. The cascade already has E1's predictions after its decision. The direct router still needs to run E1 on the requests it leaves with E1.

The following separate timing replay gives both paths the **same set of E3 requests**. Both compute their own decision for timing, then execute the shared mask and use E3 for all three tasks on those rows. The outputs matched on the checked batches. This isolates execution cost from the higher upgrade rate of the original direct policy.

| Stage | Standard p50 / 1,024 | Randomized p50 / 1,024 |
|---|---:|---:|
| E1 alone | .98 ms | 1.01 ms |
| Direct feature lookup and decision, before experts | 1.31 ms | 1.31 ms |
| E1 and cascade decision | 1.34 ms | 1.40 ms |
| Full direct path, shared E3 mask | 6.15 ms | 7.25 ms |
| Full cascade path, shared E3 mask | 5.15 ms | 6.17 ms |

In the randomized replay, about 38% of requests go to E3, so direct routing still pays E1 for the other 62%. Extra E3 calls explained part of the gap in the original operating points, but the same-mask replay shows that equalizing E3 calls does not close it. See [per-seed timing](results/matched_upgrade_timing.json).

## Reproduction

Run from this experiment folder in PowerShell using the prior experiment folders and matching original model weights. The script verifies the checkpoint hashes and the earlier randomized holdout fingerprint.

~~~powershell
$data = 'C:\Users\agraw\projects\embeddings\expertscaling\data\KuaiRand-Pure\data'
$checkpoints = 'C:\Users\agraw\Documents\Codex\2026-11-28\referenced-chatgpt-conversation-this-is-an\work\expertscaling_matched_420k'
$common = @('--early', (Join-Path $data 'log_standard_4_08_to_4_21_pure.csv'),
            '--standard', (Join-Path $data 'log_standard_4_22_to_5_08_pure.csv'),
            '--random', (Join-Path $data 'log_random_4_22_to_5_08_pure.csv'),
            '--exp002', '..\exp002_expert_complementarity', '--exp003', '..\exp003_context_predictor',
            '--exp004', '..\exp004_router_efficiency', '--exp005', '..\exp005_serving_frontier',
            '--exp006', '..\exp006_direct_task_routing', '--checkpoints', $checkpoints,
            '--baseline-results', '..\expertscaling_420k_baseline\results', '--output', 'reproduced')
python -B -u run_experiment.py @common
if ($LASTEXITCODE -ne 0) { throw 'Direct-tuning benchmark failed.' }
python -B -u check_embedding_ablation.py @common
if ($LASTEXITCODE -ne 0) { throw 'Fixed-weight feature comparison failed.' }
python -B -u profile_matched_upgrades.py @common
if ($LASTEXITCODE -ne 0) { throw 'Matched-upgrade timing failed.' }
python -B make_scorecard.py --folder reproduced
if ($LASTEXITCODE -ne 0) { throw 'Scorecard generation failed.' }
~~~

The outputs include [the latency–BCE chart](results/latency_bce.png), [the scorecard](results/scorecard.json), [per-seed quality and confidence intervals](results/summary.json), [the validation sweep](results/validation.csv), [matched-call comparisons](results/matched_budget.csv), [the fixed-weight embedding comparison](results/embedding_ablation.csv), [the breakdown of beneficial and harmful upgrades](results/upgrade_breakdown.csv), and [raw CPU timings](results/cpu.csv). The original timing log includes an extra measurement of the selected model under a duplicate alias. Reported operating points use only the named model.
