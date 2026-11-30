# Experiments 007 and 009 — E1/E3 routing with a matched 20% upgrade budget

Experiment 007 compared direct routing against an E1-first cascade using the original `[u, v] → 64 → 32 → 3` E1. Experiment 009 reran that comparison with the `[u, v, u*v] → 64 → 32 → 3` E1 checkpoint from merged Experiment 008 and refit the routers against the new E1. Both E1 versions use 16-dimensional user and video embeddings. All Experiment 009 policies serve **product E1** or the unchanged attention expert **E3**.

At the matched 20% budget, direct Embedding 59 achieved lower macro BCE than the five-input cascade on both cohorts in both experiments. On randomized requests, moving from Exp007's original-embedding route to Exp009's product-embedding route improved macro BCE from **0.38275 to 0.38108** and upgrade precision from **69.9% to 71.6%**. The within-Exp009 embedding comparison below controls for the change to E1.

**Which row matches Experiment 007?** Use **Embedding 59 (original E1 vectors)**. It uses the same 59 inputs and the same frozen embedding tables as Experiment 007's Embedding 59. Its controller is refit to predict gains relative to **product E1**, so its learned weights and upgrade decisions can differ. **Direct 11 is the no-embedding control.** The new **Embedding 59 (product E1 vectors)** row changes the embedding source while keeping the feature layout and prediction experts fixed.

## Compared policies

| Policy | Information used to decide | Execution |
|---|---|---|
| Direct 11 (no-embedding control) | 11 inputs: frozen user/video aggregates, known-ID flags, and history length | Pick product E1 or E3 before either runs. |
| Embedding 59 (original E1 vectors) | Same 11 inputs plus 16 original-E1 user values, 16 original-E1 video values, and 16 products | The Experiment 007 feature control. Pick product E1 or E3 before either runs. |
| Embedding 59 (product E1 vectors) | Same 59-input layout, with user/video values from the trained product-E1 checkpoint | The new variant. Pick product E1 or E3 before either runs. |
| Product E1 cascade | Product E1's three logits plus the two known-ID flags | Always run E1. Invoke E3 for the chosen requests and use all three E3 scores. |

“Original E1 vectors” describes the router's inputs. If that router chooses E1, the **product** E1 supplies the predictions. Every controller uses the same 16-unit hidden-layer recipe and predicts the three signed E3 BCE reductions. All Experiment 009 gain targets use **product-E1 BCE minus E3 BCE** on out-of-sample interactions. The direct paths use whole-request dispatch. Fixed product E1 and fixed E3 are timed and scored in the same run.

The [feature parity check](results/feature_parity.json) verifies exact equality between Experiment 007's 59-input vectors and Experiment 009's original-embedding control on 2,048 requests per seed. It also checks that Direct 11 is exactly the first 11 columns of both 59-input variants and that the new variant's remaining 48 values come from product E1.

## Comparisons and guardrails

- Both experiments use the Experiment 002 standard holdout of 59,090 later interactions and the same randomized cohort of 60,000 interactions. The randomized fingerprint is checked. Exp009 reuses both evaluated cohorts.
- Rank each full test cohort by mean predicted gain across click, like, and long view. Select exactly **11,818 standard** and **12,000 randomized** requests per seed and use all three E3 scores for each selected request. This is an offline ranking diagnostic with the same E3-call count. The serving cost can differ because direct routing chooses one expert, while the cascade runs E1 for every request and E3 for the selected requests.
- Separately tune thresholds and task weights on validation only, with batch p50 at most 70% of always-E3 and like BCE/AP guardrails of +.001/−.005. If no validation candidate qualifies, keep a flagged cost-capped diagnostic. Do not change the policy on test to meet the target.
- Time local CPU execution from raw interaction keys, including feature lookup and assembly, the decision, actual expert calls, and dispatch. Report batch-1 and batch-1,024 p50/p95. In the 20% benchmark, each route replays its own exact cohort-wide upgrade selections on the same sampled inputs. The separate same-upgrade timing control gives both Exp009 routes an identical set of upgrades. Network and queueing are excluded.
- Report per-task BCE, ROC-AUC, and average precision. Paired intervals in the Exp009 scorecard resample users after averaging the trained seed-level loss differences for each request.

## Results

### Same 20% E3-call budget, equal task weights

Quality metrics are means across seeds 42–44. Macro BCE averages the three task losses across **all** requests, including those kept on E1. Upgrade precision is the share of selected requests on which E3 lowered macro BCE. Upgrade recall is the share of all beneficial upgrades that the router selected. Oracle recovery divides the router's net BCE gain by the best gain possible with up to the same number of E3 calls and knowledge of the true outcomes.

| Run | Router | Standard BCE | Standard precision | Standard oracle recovery | Standard p50 ms / 1,024 | Randomized BCE | Randomized precision | Randomized recall | Randomized oracle recovery | Randomized p50 ms / 1,024 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 007 | Direct 11 (Task 11) | .42632 | 49.8% | 10.1% | 6.75 | .39765 | 52.5% | 21.7% | 10.3% | 7.03 |
| 007 | Embedding 59 (original E1 vectors) | .42258 | 52.1% | 19.7% | 7.15 | .38275 | 69.9% | 29.1% | 45.4% | 7.57 |
| 007 | Five-input cascade | .42548 | 48.3% | 12.3% | 5.48 | .38453 | 66.5% | 27.5% | 41.1% | 5.56 |
| 009 | Direct 11 | .42596 | 49.9% | 8.9% | 6.66 | .39743 | 51.8% | 21.7% | 8.9% | 7.05 |
| 009 | Embedding 59 (original E1 vectors) | .42289 | 52.2% | 16.7% | 7.22 | .38336 | 69.1% | 29.0% | 41.7% | 7.57 |
| 009 | Embedding 59 (product E1 vectors) | **.42200** | **52.5%** | 19.0% | 7.16 | **.38108** | **71.6%** | **30.1%** | **47.0%** | 7.65 |
| 009 | Five-input cascade | .42489 | 49.6% | 11.6% | 5.50 | .38241 | 69.3% | 29.1% | 43.9% | 5.63 |

| Standalone reference | Standard macro BCE | Randomized macro BCE | Standard like BCE | Randomized like BCE |
|---|---:|---:|---:|---:|
| Original E1 (007) | .43027 | .40242 | .07225 | .04136 |
| Product E1 (009) | .42941 | .40157 | .07154 | .04280 |
| Always E3 (both runs) | .42389 | .39474 | .06861 | .03237 |

- **Effect of the router's embedding source.** Within Exp009, both 59-input routers use the same product E1, E3, features outside the embeddings, and call budget. Switching to product embeddings lowered randomized macro BCE by **.00227**, increased precision by **2.55 percentage points**, and raised oracle recovery from **41.7% to 47.0%**. Standard macro BCE fell by **.00089**.
- **Effect across runs.** Standalone product E1 improved macro BCE by about **.00086** on both cohorts, while randomized like BCE rose by **.00144**. The cascade's randomized fixed-budget BCE improved by **.00212** and precision by **2.8 percentage points**. E1 and the fitted routers changed together. Each run's beneficial-upgrade labels and oracle gains are defined against its own E1, so compare oracle recovery most directly within a run.
- **Sensitivity to task weights.** With validation-selected task weights at the same 20% call count, Exp009's randomized BCE was .38424 for product embeddings, .38430 for original embeddings, and .38241 for the cascade. The primary table uses equal weights on both router scores and realized task loss.
- **Batch latency and single-request tails.** At 20% on randomized requests, Exp009's cascade reached **5.63 ms** batch p50 versus **7.65 ms** for direct product embeddings. The direct route had lower macro BCE and a faster single-request p95 (**1.55 vs. 1.81 ms**).

The p50 columns measure local CPU wall time per batch of 1,024. The benchmark reconstructs and checks each route's saved 20% ranking, replays its upgrade mask, and still charges for feature assembly, gain scoring, cutoff evaluation, expert execution, and dispatch. Both runs use the same full-score dispatch implementation. Cohort-wide sorting and mask preparation happen before timing. The sampled batches preserve the cohort's routing choices and can vary in realized upgrade rate. Each seed uses 84 batches of 1,024 and 400 single requests per cohort, with four CPU threads. Reported p50 and p95 values are the medians of the three seed-level percentiles.

The [aligned results CSV](results/aligned_20pct_exp007_exp009.csv) includes batch-1 and batch-1,024 p50 and p95 for both cohorts, plus recall and net BCE gain against each run's E1. The [per-seed CPU measurements](results/aligned_20pct_cpu.csv) also include sampled upgrade rates and always-E1 and always-E3 timing references. Exp007's direct rows come from its equal-weight `embedding_ablation.csv` follow-up. Its cascade comes from the `cascade_score` fixed-call results, which already average the three predicted gains. Exp009 rows come from `equal_tasks` in [matched budget results](results/matched_budget.csv).

### Validation-selected operating points

The serving policies apply cutoffs and task weights chosen on validation. On the randomized cohort, the realized call rates differ, and the Exp007 cascade used task-level score replacement for one seed. CPU timings were collected in separate benchmark runs. Use the shared 20% table for ranking and compare each run's serving latency against its own always-E3 timing.

| Run | Policy | Standard E3 call rate | Standard BCE | Standard p50 ms / 1,024 | Randomized E3 call rate | Randomized BCE | Randomized p50 ms / 1,024 |
|---|---|---:|---:|---:|---:|---:|---:|
| 007 | Embedding 59 (original E1 vectors) | 28.80% | .42216 | 6.60 | 38.25% | .38152 | 7.62 |
| 007 | Five-input cascade | 32.25% | .42454 | 5.89 | 31.33% | .38341 | 6.17 |
| 007 | Always E3 | 100% | .42389 | 9.67 | 100% | .39474 | 9.76 |
| 009 | Embedding 59 (product E1 vectors) | 15.14% | .42397 | 7.51 | 22.43% | .38319 | 9.49 |
| 009 | Five-input cascade | 26.72% | .42442 | 6.66 | 26.18% | .38074 | 7.40 |
| 009 | Always E3 | 100% | .42389 | 11.03 | 100% | .39474 | 12.21 |

The full Exp009 serving scorecard also includes the controls and standard timings.

| Policy | Standard BCE | Standard p50 ms / 1,024 | Randomized BCE | Randomized p50 ms / 1,024 |
|---|---:|---:|---:|---:|
| Always product E1 | .42941 | 1.38 | .40157 | 1.58 |
| Always E3 | .42389 | 11.03 | .39474 | 12.21 |
| Direct 11 (no-embedding control) | .42566 | 7.76 | .39503 | 10.47 |
| Embedding 59 (original E1 vectors) | .42282 | 8.17 | .38132 | 10.05 |
| Embedding 59 (product E1 vectors) | .42397 | 7.51 | .38319 | 9.49 |
| Product E1 cascade | .42442 | 6.66 | **.38074** | **7.40** |

- **Randomized:** The cascade had lower macro BCE and batch p50 than the product-embedding direct route at the locked operating points. The direct route had faster batch-1 p95 (**1.93 vs. 2.41 ms**). It also beat always-E3 on macro BCE and batch time, while missing the 70% latency cap.
- **Reused standard:** The product-embedding direct route passed both like guardrails and reached about **68% of E3 batch latency**. Its macro BCE was close to E3, with paired router-minus-E3 95% interval **[−.00077, +.00094]**. The original-embedding direct route achieved lower BCE at a higher measured cost and did not retain the 70% cap on this test cohort.
- **Matched execution cost:** With both paths sending exactly the same randomized requests to E3, the product-embedding direct path still took **7.82 ms** vs. **6.13 ms** for the cascade per 1,024. This includes both decision paths and confirms the batch gap is not simply about how many requests each chose to upgrade.

**Decision:** Product embeddings improve direct ranking under an equal, fixed E3-call budget. Keep the product-E1 five-input cascade as the current measured randomized batch quality–cost reference. The direct path remains worth testing when single-request tails matter. The like-quality gap remains open.

### Experiment 009 like-BCE guardrail

The like-BCE guardrail allows a policy's BCE to exceed always-E3 by at most **0.00100** on the same cohort. The ceilings are **0.06961 on standard** and **0.03337 on randomized**. The table uses the validation-selected serving policies and reports the BCE component of the like guardrail. Like average precision has its own limit.

| Policy | Standard like BCE | Standard BCE guardrail | Randomized like BCE | Randomized BCE guardrail |
|---|---:|---|---:|---|
| Always E3 | 0.06861 | Reference | 0.03237 | Reference |
| Always product E1 | 0.07154 | Fail | 0.04280 | Fail |
| Direct 11 | 0.06929 | Pass | 0.03841 | Fail |
| Embedding 59 (original E1 vectors) | 0.06924 | Pass | 0.03787 | Fail |
| Embedding 59 (product E1 vectors) | 0.06910 | Pass | 0.03873 | Fail |
| Five-input cascade | 0.06981 | Fail | 0.03890 | Fail |

Every routed policy missed the randomized like-BCE ceiling. Embedding 59 with original vectors was closest, at **0.00550 above always-E3**. The saved [scorecard](results/scorecard.json) contains the per-task results at these operating points. Like BCE at the exact 20% call budget remains unverified.

## Back-pocket experiments

1. **Jointly train E1 and the routing head.** Learn E1's embeddings and trunk with a task-prediction loss plus an auxiliary gain-prediction loss, rather than fitting the head after freezing E1. Start from a frozen-head control, hold E3 fixed, detach the expert-loss difference used as the gain target, and keep head supervision and checkpoint tuning on legitimate chronological splits. Compare both standalone E1 quality and routing quality so a gain in one cannot hide a regression in the other. No joint training was done here.
2. **Task-aware upgrades:** Test keeping E1 click and long-view scores while the cascade upgrades likes to E3. Profile true like-only execution at the selected batch sizes before using a more general dispatcher.
3. **Variable upgrade budgets:** Sweep upgrade precision, recall, and net BCE as budgets vary per batch. Give the router and its oracle the same permitted calls within each batch.
4. **Reuse and intermediate experts:** Test cached E1 projections and reuse of purchased work. Revisit E2 at matched latency, and consider a jointly trained E2/E3 history encoder only if mixed routes show value.
5. **Quality under a fixed compute ceiling:** Compare a learned task-wise mixture, static averaging, and fixed E3 at 100% and 150% of measured E3 cost, charging for every executed expert.
6. **Generalization:** Confirm on a genuinely later standard cohort and report cold and sparse-history subgroups, like guardrails, and single-request tails.

## Reproduction

To regenerate the consolidated table data from saved results, extract `exp007_direct_predictor_tuning_updated.zip` and this Exp009 package as sibling directories and run the following from the Exp009 directory. This step needs Python with pandas and matplotlib. It uses saved summary data and the Exp007 embedding ablation CSV, and checks the randomized cohort fingerprint, per-seed E3 reference BCE, and call counts.

~~~powershell
python -B make_scorecard.py --folder results --exp007 '..\exp007_direct_predictor_tuning'
if ($LASTEXITCODE -ne 0) { throw 'Aligned comparison generation failed.' }
~~~

To rerun Exp009 from raw data, use the commands below. The runner checks the original experts against the prediction manifest and checks product E1's checkpoint hashes against Experiment 008. Raw data, checkpoints, and the preceding experiment directories are external.

~~~powershell
$data = 'C:\Users\agraw\projects\embeddings\expertscaling\data\KuaiRand-Pure\data'
$checkpointRoot = 'C:\Users\agraw\Documents\Codex\2026-11-28\referenced-chatgpt-conversation-this-is-an\work'
$exp007 = '..\exp007_direct_predictor_tuning'
$out = 'reproduced'
$common = @('--early', (Join-Path $data 'log_standard_4_08_to_4_21_pure.csv'),
            '--standard', (Join-Path $data 'log_standard_4_22_to_5_08_pure.csv'),
            '--random', (Join-Path $data 'log_random_4_22_to_5_08_pure.csv'),
            '--exp002', '..\exp002_expert_complementarity', '--exp005', '..\exp005_serving_frontier',
            '--exp006', '..\exp006_direct_task_routing', '--exp007', $exp007,
            '--exp008', '..\exp008_e1_shared_routing_head',
            '--checkpoints', (Join-Path $checkpointRoot 'expertscaling_matched_420k'),
            '--product-checkpoints', (Join-Path $checkpointRoot 'exp009_e1_variants'),
            '--baseline-results', '..\expertscaling_420k_baseline\results')
python -B -u run_experiment.py @common --exp003 '..\exp003_context_predictor' --exp004 '..\exp004_router_efficiency' --output $out
if ($LASTEXITCODE -ne 0) { throw 'Product E1 routing experiment failed.' }
python -B -u verify_feature_parity.py @common --output (Join-Path $out 'feature_parity.json')
if ($LASTEXITCODE -ne 0) { throw 'Feature parity check failed.' }
python -B -u profile_fixed_budget.py @common --exp003 '..\exp003_context_predictor' --exp004 '..\exp004_router_efficiency' --output $out
if ($LASTEXITCODE -ne 0) { throw 'Fixed-budget CPU benchmark failed.' }
python -B make_scorecard.py --folder $out --exp007 $exp007
if ($LASTEXITCODE -ne 0) { throw 'Scorecard generation failed.' }
~~~

See [scorecard](results/scorecard.json), [latency–BCE plot](results/latency_bce.png), [matched calls](results/matched_budget.csv), [validation candidates](results/validation.csv), [CPU measurements](results/cpu.csv), and [per-seed results](results/summary.json).
