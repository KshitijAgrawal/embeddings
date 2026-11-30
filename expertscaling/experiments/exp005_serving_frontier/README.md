# Experiment 005 — Local serving-path quality and cost

Can a lightweight, task-aware controller deliver lower prediction loss and lower CPU cost than running the strongest expert on every interaction? This experiment extends the prepared-input result in Experiment 004. The [recorded protocol](PROTOCOL.md) sets the latency, BCE, and like-task thresholds before the new comparison.

## What runs on an interaction

E1 is the small MLP, E2 is richer pooled history, and E3 is richer candidate attention. All use the matched 420k frozen checkpoints. The main cascade uses E1→E3. It runs E1 first, computes gain scores or a control score, and conditionally looks up and assembles rich history for upgraded rows. A single E3 execution supplies all chosen E3 task outputs on a row. E2 is a fixed reference.

The timed path starts with user ID, video ID, and timestamp. It includes in-memory key lookup, feature construction, expert forwards, routing, gathering and merging. The frozen index is built before the timer. Network, disk, queueing, and feature updates are outside this local serving benchmark. The program verifies that the on-demand feature path reproduces the original frozen feature tensors exactly on a validation sample and that timed policy outputs match the offline comparison.

## Comparison

- **Fixed models:** E1, E2, and E3.
- **Static controls:** Choose E1 or E3 once per task from validation. Also fit a static per-task probability average of E1 and E3 on validation.
- **Routing controls:** Deterministic random scores, E1 logit uncertainty, Experiment 002-style gradient-boosted gain predictors, and the Experiment 003 shared tiny gain predictor. Each family has the same validation coverage grid and execution choices. A family that cannot meet the validation latency cap is flagged.
- **Oracle diagnostics:** The optimistic label-aware reference can choose among E1, E2, and E3 by task. The tighter E1-first oracle pays the same fixed cascade overhead and counts E3 calls with the same rules as the chosen policy. It selects the same number of upgrades at most, and uses the chosen family's either-all-tasks or any-task-subset action space. This is matched by the call-cost model, with wall time measured separately for actual policies.

Policy selection, ensemble weights, and thresholds use validation only. The two held-out cohorts are the reused standard set and 90,000 previously unscored randomized interactions, disjoint by interaction key from Experiments 003 and 004. Both come from the same general test period. A genuinely later logging period is still needed to confirm generalization. The bootstrap resamples users, averaging paired prediction differences across the three fitted seeds before resampling.

## Results against the recorded criteria

The table uses mean macro BCE and median per-seed CPU p50 for 1,024 raw records. Lower is better in both columns.

| Policy | Standard BCE | Standard ms | Randomized BCE | Randomized ms |
|---|---:|---:|---:|---:|
| Fixed E1 | .43027 | 1.46 | .40300 | 1.53 |
| Fixed E2 | .42749 | 11.01 | .40265 | 11.58 |
| Fixed E3 | .42389 | 12.52 | .39561 | 12.79 |
| Fixed by task | .42389 | 12.42 | .39561 | 12.62 |
| Static E1/E3 ensemble | .42192 | 13.64 | .39228 | 13.91 |
| Random routing | .42810 | 8.25 | .40076 | 7.98 |
| Confidence routing | .42841 | 8.56 | .39369 | 9.42 |
| Boosted gain routing | .43027 | 8.76 | .40300 | 9.28 |
| Tiny gain routing | .42454 | **8.17** | **.38403** | **8.38** |

- **Cost:** The tiny router reduced local batch p50 by approximately **35%** on both cohorts. Its decision module accounted for about **5%** of the routed batch latency. Its batch-1 p95 was slower than E3 on both cohorts (standard **2.44 vs. 1.84 ms**, randomized **2.48 vs. 2.10 ms**).
- **Standard quality:** Router-minus-E3 macro BCE was about **+.00066**. Its paired 95% interval **[−.00018, +.00145]** extends past the prespecified +.001 preservation margin. Both like guardrails passed on the point estimates, but Level 1 remained unestablished.
- **Randomized quality:** Router-minus-E3 macro BCE was about **−.01158**, with paired 95% interval **[−.01233, −.01086]**. This met the headline macro-loss and batch-cost targets. Like BCE increased from **.03249 to .03683**, and like average precision fell from **.05969 to .05059**. These changes exceeded both guardrails, so the full Level 2 criterion failed.
- **Value of learning:** The tiny predictor had better measured macro BCE and lower batch latency than confidence routing on both cohorts at the validation-selected operating points. Static averaging improved macro BCE on both cohorts but was slower than always-E3. The boosted controller chose zero upgrades on all three seeds at these validation operating points. Seed 44 had no boosted candidate under the validation cap. The comparison establishes measured operating-point advantages, with a full equal-cost test frontier still open.
- **Diagnostics:** The tiny router recovered **12.4%** of the cascade oracle's matched-call gain on standard interactions and **36.5%** on randomized interactions, using E3 on **32.2%** and **31.5%** of interactions, respectively. Its BCE saved per additional batch-derived µs over E1 was **.000875** on standard interactions and **.002839** on randomized ones. The corresponding E3 figures were **.000591** and **.000673**. Use the raw quality and cost above for the headline claim.

**Decision:** The randomized cohort supplies evidence that learned selection can improve macro BCE while cutting local batched inference cost. The preregistered guardrails prevent a blanket quality claim. Level 3 remains unevaluated because there is no genuinely later logging period in the local dataset.

## Reproduction

Run from the extracted directory in PowerShell with the same Python dependencies as Experiments 002–004. Set paths to the extracted prior experiments, the Experiment 001 result reports, the matching original model checkpoints, and the raw logs.

~~~powershell
$data = 'C:\Users\agraw\projects\embeddings\expertscaling\data\KuaiRand-Pure\data'
$baseline = '..\expertscaling_420k_baseline\results'
$exp002 = '..\exp002_expert_complementarity'
$exp003 = '..\exp003_context_predictor'
$exp004 = '..\exp004_router_efficiency'
$checkpoints = 'C:\Users\agraw\Documents\Codex\2026-11-28\referenced-chatgpt-conversation-this-is-an\work\expertscaling_matched_420k'
python -B -u run_experiment.py --early (Join-Path $data 'log_standard_4_08_to_4_21_pure.csv') --standard (Join-Path $data 'log_standard_4_22_to_5_08_pure.csv') --random (Join-Path $data 'log_random_4_22_to_5_08_pure.csv') --exp002 $exp002 --exp003 $exp003 --exp004 $exp004 --checkpoints $checkpoints --baseline-results $baseline --output reproduced
if ($LASTEXITCODE -ne 0) { throw 'Serving comparison failed.' }
python -B make_scorecard.py --folder reproduced
if ($LASTEXITCODE -ne 0) { throw 'Scorecard generation failed.' }
~~~

The main results are in [`results/scorecard.json`](results/scorecard.json), with each seed, selected policy, and confidence interval in [`results/summary.json`](results/summary.json). The [quality–compute figure](results/serving_frontier.png) shows fixed, static, and validation-selected routing policies. [Validation candidates](results/validation_candidates.csv) and [CPU timing details](results/cpu.csv) are also included. Checkpoint weights and source logs remain external.
