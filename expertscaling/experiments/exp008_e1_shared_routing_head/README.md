# Experiment 008 — E1 interaction features and a shared routing head

Can a routing head attached to E1 choose better upgrades and cost less than the separate five-input router? This folder consolidates the original shared-head comparison, the E1 product-feature ablation, and the shared-head rerun with product E1. Each request either keeps all three E1 scores or upgrades all three to the unchanged E3. Task-selective execution is reserved for a separate experiment.

## E1 architecture

~~~text
16-value user embedding u + 16-value video embedding v
                         │
           concat [u, v, u*v]: 48 → 64 → 32
                   ReLU after each layer
                         │
               shared 32-value hidden state
                    ┌────┴─────┐
     existing 32 → 3 head      new 32 → 3 routing head
     + existing ID/task biases predicts signed E3 BCE gain
     produces E1 scores        for click, like, long view
~~~

The original E1 comparison uses `[u, v]: 32 → 64 → 32`. Both E1 variants still produce a 32-value final hidden state. The new routing head has **99 trainable parameters**. E1's trunk, embeddings, prediction layer and biases, and E3 are frozen during routing-head fitting. The five-input control has **147 parameters**, a 5→16→3 ReLU head, and uses E1's three output logits plus known-user and known-video flags. The shared head reads the existing 32-value activation and requires no extra embedding lookup. The runner verifies that separating the trunk and prediction head leaves each E1's logits unchanged.

## E1 architecture ablation

This is the product-feature test originally packaged separately. Both alternative experts were trained on the exact original 420k/30k/30k splits and seeds with the same optimizer and checkpoint procedure. The wider no-product model separates the product effect from a similar increase in dense compute. The product and wider variants each use 5,216 dense multiply–accumulates per request, excluding the product's 16 additional scalar multiplies.

| E1 architecture | Early macro BCE | Later standard macro BCE | E1 CPU p50 / 1,024 |
|---|---:|---:|---:|
| Original `[u, v] → 64 → 32 → 3` | .42510 | .43027 | .907 ms |
| Product `[u, v, u*v] → 64 → 32 → 3` | **.42410** | **.42941** | .933 ms |
| Wider `[u, v] → 80 → 32 → 3` | .42449 | .42988 | .917 ms |

The product reduced early macro BCE against both controls in all three seeds and raised early like ROC-AUC from .8077 to .8230. On later standard traffic the product's paired BCE difference versus the wider control was [−.00088, −.00007]. With a separately retrained five-input router and exactly 20% E3 calls, the product-E1 cascade lowered BCE from .42548 to .42489. That ablation is a standalone and same-call diagnostic, distinct from the validation-selected serving policies below. See [the full ablation scorecard](results/e1_ablation/scorecard.json) and [its latency–BCE chart](results/e1_ablation/latency_bce.png).

## Training and evaluation

- **Targets:** For each task the supervised target is signed BCE reduction from replacing E1 with E3 on the same interaction. Use Experiment 002's out-of-sample controller-training and controller-validation roles. The linear head uses ridge regression. Choose regularization using macro BCE gain at 20% validation upgrades. The comparator uses the earlier five-input tiny-MLP fitting recipe.
- **Product E1 rerun:** Recompute E1 logits and hidden states with the product checkpoints. Refit both routers against gains from this E1 to the same frozen E3. Match the original shared-head test rows by fingerprint and verify the earlier product checkpoint's standalone BCE. Report each architecture's within-run CPU comparisons. Timings for original and product E1 come from different benchmark sessions.
- **Same-budget ranking:** Each head chooses the highest-scored 20% from a test cohort and replaces all three scores for those requests. The primary ranking uses equal task weights and the secondary comparison uses the validation-selected weight. Precision means the fraction of upgrades that reduced all-task mean BCE. Recall means the fraction of all beneficial opportunities captured. The oracle chooses up to the same count with knowledge of true losses. Rankings are offline diagnostics.
- **Locked policies:** Both heads use the same signed aggregate rule, with like weights 1, 2, 4, and 8 and a 12-point coverage grid. Select the lowest-BCE validation policy with batch p50 at or below 70% of E3 and like guardrails of +.001 BCE and −.005 AP. If the guardrails have no feasible candidate, report the best cost-capped diagnostic. This common policy isolates the head comparison. Earlier cascade experiments allowed some task-level output replacement.
- **Serving cost:** Time the full local pipeline from raw interaction keys, including E1, the decision, and conditional history lookup and full E3. Time the incremental head separately from precomputed E1 state. Also force both heads to use the same upgrade mask to isolate execution costs and verify their predictions are identical. Report p50 and p95 with four CPU threads. Network and queueing are excluded.
- **Cohorts:** Reuse the standard cohort and test on the remaining previously unscored randomized rows, after removing exact keys from the standard log and the randomized tests from Experiments 003–007. The fresh cohort is from the same historic period. It does not establish generalization to a later logging period. Paired confidence intervals resample users after averaging the three seed-level differences for each interaction.

## Original E1 router results

Macro BCE is the mean across seeds. CPU p50 is the median of the per-seed medians. All rows use full E3 predictions wherever E3 runs.

| Policy | Standard BCE | Standard ms / 1,024 | Randomized BCE | Randomized ms / 1,024 |
|---|---:|---:|---:|---:|
| Always E1 | .43027 | 1.30 | .40073 | 1.33 |
| Always E3 | .42389 | 11.29 | .39453 | 11.55 |
| Five-input router | .42492 | 7.20 | **.38463** | 6.84 |
| Shared linear head | **.42421** | 7.08 | .38681 | 7.03 |

### Same E3 budget, equal task weights

| Cohort | Router | Beneficial-upgrade precision | Macro BCE saved per request vs. E1 | Same-call oracle gain recovered |
|---|---|---:|---:|---:|
| Reused standard | Five-input | 48.3% | .00479 | 12.3% |
| Reused standard | Shared linear | 45.0% | .00479 | 12.3% |
| Randomized | Five-input | **65.5%** | **.01742** | **40.2%** |
| Randomized | Shared linear | 56.8% | .01342 | 30.2% |

- **The shared head is cheaper in isolation.** On randomized traffic it took **0.068 ms** per 1,024 from already computed E1 state, versus **0.268 ms** for the five-input router's feature assembly and head. With the same actual requests sent to E3, full p50 was **6.64 vs. 7.01 ms** on randomized traffic and **6.95 vs. 6.97 ms** on standard. These are separate equal-mask timings. The validation-selected end-to-end timings above reflect the policies' different upgrade choices.
- **Quality trade-off:** On reused standard, the shared head's locked policy had lower macro BCE than the five-input policy (paired difference interval **[−.00113, −.00031]**), with more E3 calls (**39.5% vs. 34.2%**). At the same 20% budget it saved essentially the same loss. On randomized traffic, the shared policy's macro BCE was worse than the five-input policy (paired difference **[+.00169, +.00264]**), though both beat always-E3 on macro BCE.
- **Likes:** The shared head did not have a validation candidate that met both the latency limit and like guardrails in any seed. It also missed the like guardrails on both test cohorts. On randomized traffic, like BCE was **.03756** for the shared head, **.03518** for the five-input router, and **.03174** for always-E3. The fresh cohort has **43,857 interactions and 200 positive likes**.

**Decision:** Keep the five-input router as the quality reference. A linear head on the hidden state alone is a cheap way to score gains, but it does not improve upgrade ranking in this test. The comparison changes both the input representation and the head architecture, so it does not show whether the missing logits/known-ID flags or the linear capacity caused the gap.

## Product E1 router rerun

All requests and E3 weights match the original Experiment 008 comparison. Both router heads were refit because the product E1 changes its predictions and the gain targets. Upgrades still replace all three outputs. The randomized set is reused across the original and product head runs.

### Same 20% upgrade budget, equal task weights

BCE here is for the complete prediction after upgrades, including requests that keep E1. Each randomized row in the table averages the same three seeds and exactly **8,771 E3 calls per seed**.

| E1 architecture | Router | Standard BCE | Randomized BCE | Randomized upgrade precision | Randomized oracle gain recovered |
|---|---|---:|---:|---:|---:|
| Original | Five-input | .42548 | .38331 | 65.5% | 40.2% |
| Original | Shared linear | .42548 | .38731 | 56.8% | 30.2% |
| Product | Five-input | **.42489** | **.38125** | **68.7%** | **43.2%** |
| Product | Shared linear | .42497 | .38510 | 59.4% | 33.5% |

The product helped the shared head's randomized ranking as well as final BCE. Its randomized precision rose from **56.8% to 59.4%**, and BCE saved versus its own E1 rose from .01342 to .01482 at the same call count. The five-input router improved with product E1 too, so the hidden-only head still trailed it. Oracle percentages compare each predictor to the ceiling for its particular E1/E3 pair. Absolute post-upgrade BCE is the direct quality comparison across E1 architectures.

### Product E1 at validation-selected operating points

| Product E1 policy | Standard macro BCE | Standard p50 ms / 1,024 | Randomized macro BCE | Randomized p50 ms / 1,024 |
|---|---:|---:|---:|---:|
| Always E3 | .42389 | 10.66 | .39453 | 9.37 |
| Five-input router | .42442 | 5.88 | **.37974** | 5.50 |
| Shared linear head | .42384 | 6.46 | .38371 | 5.97 |

On standard traffic, the shared head's paired interval versus E3 was [−.00086, +.00073], consistent with similar macro BCE. It did not pass the like guardrails. On randomized traffic it improved macro BCE relative to E3, but the five-input router had lower loss and lower measured batch latency at the selected operating points. Neither product-E1 cascade passed the randomized like guardrails. Like BCE was .03911 for the shared head, .03800 for the five-input router, and .03174 for E3.

The shared head remained cheaper on equal work. On randomized batches its incremental readout took **.068 ms vs. .280 ms**. With exactly the same requests sent to E3, the product-E1 full path took **5.39 ms vs. 5.56 ms**. The separately selected operating points above make different upgrades, so their total latency need not preserve that head-only speed advantage.

**Decision:** Keep product E1 with the five-input router as the randomized quality reference. The product makes the shared linear head stronger, with a remaining gap to the five-input control. These reruns use previously evaluated cohorts, so they assess the architecture change on matched data.

## Reproduction

From the extracted directory in PowerShell, point the scripts to the original weights and prior experiment folders. The unchanged E3 and original E1 checkpoints are verified against Experiment 002's manifest. The product checkpoint hashes are recorded with the rerun. The source logs and checkpoint weights remain external to the bundle.

~~~powershell
$ErrorActionPreference = 'Stop'
$data = 'C:\Users\agraw\projects\embeddings\expertscaling\data\KuaiRand-Pure\data'
$early = Join-Path $data 'log_standard_4_08_to_4_21_pure.csv'
$checkpointRoot = 'C:\Users\agraw\Documents\Codex\2026-11-28\referenced-chatgpt-conversation-this-is-an\work\expertscaling_matched_420k'
$productWeights = 'reproduced/product_checkpoints'
$baseline = '..\expertscaling_420k_baseline'
$analysis = @('--early', $early, '--exp002', '..\exp002_expert_complementarity',
              '--exp003', '..\exp003_context_predictor', '--exp004', '..\exp004_router_efficiency')
$arguments = @('--baseline', $baseline, '--output', 'reproduced/e1_ablation')
foreach ($seed in 42,43,44) {
    python -B -u e1_ablation.py @analysis @arguments --phase train --seed $seed --checkpoints "$productWeights/seed$seed" --original-checkpoint "$checkpointRoot/seed$seed/small_mlp.pt"
    if ($LASTEXITCODE -ne 0) { throw "Product E1 training failed for seed $seed." }
    python -B -u e1_ablation.py @analysis @arguments --phase evaluate --seed $seed --checkpoints "$productWeights/seed$seed" --original-checkpoint "$checkpointRoot/seed$seed/small_mlp.pt"
    if ($LASTEXITCODE -ne 0) { throw "E1 ablation evaluation failed for seed $seed." }
}
python -B make_e1_ablation_scorecard.py --folder reproduced/e1_ablation --checkpoints $productWeights
if ($LASTEXITCODE -ne 0) { throw 'Could not generate E1 ablation scorecard.' }

$routing = @('--standard', (Join-Path $data 'log_standard_4_22_to_5_08_pure.csv'),
             '--random', (Join-Path $data 'log_random_4_22_to_5_08_pure.csv'),
             '--exp005', '..\exp005_serving_frontier', '--exp006', '..\exp006_direct_task_routing',
             '--exp007', '..\exp007_direct_predictor_tuning', '--checkpoints', $checkpointRoot,
             '--baseline-results', (Join-Path $baseline 'results'))
python -B -u run_experiment.py @analysis @routing --product-checkpoints $productWeights --output reproduced/product_e1
if ($LASTEXITCODE -ne 0) { throw 'Product E1 routing-head comparison failed.' }
python -B make_scorecard.py --folder reproduced/product_e1
if ($LASTEXITCODE -ne 0) { throw 'Could not generate product routing scorecard.' }
python -B compare_e1_architectures.py --original results/summary.json --product reproduced/product_e1/summary.json --output reproduced/e1_head_comparison.json
if ($LASTEXITCODE -ne 0) { throw 'Could not compare E1 architectures.' }
~~~

If you already have the fitted product E1 checkpoints, point `$productWeights` to their seed directories and skip the ablation block. To rerun the original comparison, omit `--product-checkpoints` and use a separate output directory.

See the [original E1 scorecard](results/scorecard.json), [product E1 scorecard](results/product_e1/scorecard.json), [same-cohort architecture comparison](results/e1_head_comparison.json), [original latency–BCE plot](results/latency_bce.png), and [product latency–BCE plot](results/product_e1/latency_bce.png). Each result directory has the validation sweep, matched-budget metrics, raw CPU measurements, and per-seed summary.
