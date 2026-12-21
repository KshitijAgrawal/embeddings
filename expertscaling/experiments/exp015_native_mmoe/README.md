# Exp015 — Native history-aware MMoE

Copy this folder to `expertscaling/experiments/exp015_native_mmoe/`. It uses the existing Exp013 preparation and feature-store helpers, plus its original frozen checkpoints. Exp013 can remain in place.

This exploratory follow-up matches E3's input data on KuaiSAR-small and trains a separate MMoE from scratch. It reads the same user and item IDs, eight behavioral aggregates, and up to 40 past events with item IDs, outcomes, watch signal, elapsed time, and outcome-availability flags. Both systems use the same historical feature store and 30-minute outcome embargo. The MMoE learns its own embeddings, attention weights, and expert representations.

The shared encoder embeds user and item IDs, combines them with the aggregates, and uses candidate-conditioned four-head attention to summarize the event sequence. It fuses the result into one 64-number representation per request. The task gates and expert blocks both see that same representation. Eight homogeneous expert MLPs transform it, and task-specific gates mix expert outputs before the click, like, and long-view heads. The sparse arms execute three shared experts and one additional expert per task, deduplicating across tasks. The on-demand arm uses a separate cheap gate before history assembly. When it skips history, the shared representation comes from the cheap encoder alone.

| Arm | History | Expert mixing |
|---|---|---|
| Native dense MMoE | Always read | All eight experts per task |
| Native sparse MMoE | Always read | Three shared and one private selection per task |
| Native on-demand sparse MMoE | Read on a learned request-level decision | Same sparse rule after the encoder |

The previous fine-tuning experiment initialized its encoder with a trained E3 checkpoint and updated those weights alongside the MMoE gates, experts, and task heads. Exp015 learns its own encoder from scratch and shares E3's input data and availability rules. The sparse arms implement SMES-style shared-plus-private selection. A separate request-level gate in the on-demand arm uses a hard forward decision and a sigmoid gradient with a history-rate penalty during training. The comparisons are exploratory because this test window has already been inspected.

- `native_history_mmoe.py` defines the cheap encoder, attention encoder, early fetch gate, and calibration and evaluation paths.
- `expert_bank.py` defines the eight shared expert blocks and dense or sparse task mixing. Expert selection happens after the encoder. Its sparse path deduplicates expert calls across tasks.
- `frozen_references.py` loads the original always-E3, wider cascade, and Direct-59 checkpoints and restores their saved cutoffs and calibration.
- `confidence.py` computes pooled and within-user ranking metrics and paired user-cluster intervals.
- `results/` contains the measured same-session scorecards and run record.

## Run

```powershell
$repo = 'path/to/expertscaling'
$cohorts = 'path/to/exp013/prepared'
$checkpoints = 'path/to/exp013/rerun'
python -B -u native_history_mmoe.py --repo $repo --cohorts $cohorts --source $checkpoints --output ./native_mmoe_rerun
```

The runner checks that training and serving agree on the cheap feature columns, validates on-demand history dispatch, and verifies the archived comparators' BCE. It keeps model validation, calibration, and cutoff selection separate. The on-demand cutoff is set at a 40% history target on router validation. It reports per-task BCE/AP/AUC, realized history calls, and paired single-request and batch-1,024 p50/p95. The default is eight epochs at most, selecting a checkpoint on model validation, across seeds 42–44.

## Results

Model checkpoint selection uses the original strict score cutoff on the model-validation split. The separate serving cutoff uses a stable request key to break ties in router-validation scores, which achieved 40% history reads in each seed. The final scorecards come from replaying the saved checkpoints with that serving cutoff and recalibrating on the same Exp013 calibration split. Use `--replay path/to/saved/native_run` to compare saved weights without retraining. An ordinary fresh run uses the same rules for both stages. Raw data and model weights are supplied separately.

| Policy | History reads | Macro BCE ↓ | Like BCE ↓ | Like AP ↑ | Like passes | Single p50 | Single p95 | Batch p50 | Batch p95 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Always-E3 | 100% | .46186 | .12246 | .13999 | 3/3 | 1.15 | 1.62 | 10.00 | 11.68 |
| Wider cascade, 40% target | 36.9% | .46101 | .12223 | .14421 | 3/3 | .73 | 2.22 | 9.18 | 10.77 |
| Direct-59, 40% target | 37.6% | .46152 | .12180 | .15054 | 3/3 | .85 | 1.90 | 9.52 | 10.90 |
| Native dense MMoE, always history | 100% | .46184 | .12390 | .12938 | 0/3 | 2.04 | 2.81 | 19.55 | 23.24 |
| Native sparse MMoE, always history | 100% | .46191 | .12365 | .12862 | 1/3 | 2.67 | 3.52 | 22.95 | 26.68 |
| Native sparse MMoE, on demand | 38.8% | .46351 | .12534 | .11853 | 0/3 | 2.14 | 3.40 | 17.09 | 19.62 |

BCE and AP are means across seeds 42–44. Latencies are median seed-level percentiles in milliseconds. Batch measurements cover all 1,024 requests. Unlike the previous E3-encoder reuse experiment, the always-history native MMoEs come within .00005 macro BCE of always-E3. Their like BCE and AP remain weaker. The on-demand native arm improves on the previous fine-tuned on-demand MMoE by about .00456 macro BCE across these exploratory runs. It remains .00250 above the wider cascade and misses the like guardrail in all three seeds.

[Aggregate scorecard](results/summary.csv) · [Per-seed scorecard](results/per_seed.csv) · [Run report](results/report.json)

## AUC, GAUC, and paired intervals

Use a finished Exp015 run with its checkpoints, calibration coefficients, and serving cutoffs. Confidence mode reuses them without training, recalibrating or timing again.

```powershell
python -B -u native_history_mmoe.py --repo $repo --cohorts $cohorts --source $checkpoints `
  --replay ./native_mmoe_rerun --confidence --output ./ranking_confidence_rerun
```

The analysis reports pooled AUC and request-weighted per-user AUC (GAUC) for all six policies and three tasks. Per task, GAUC includes users with both positive and negative labels. The two ranking contrasts compare native on-demand MMoE with the wider cascade and Direct-59. BCE intervals also compare both native always-history models with always-E3. All contrasts use the same 60,000 requests and fitted seeds. Each bootstrap draw samples whole users and uses the same draw for every policy and seed. The default is 2,000 ranking and 10,000 BCE draws, reported as pointwise 95% percentile intervals. The intervals condition on the fitted seeds and the reused test window.

The v1.4.6 manuscript reports these Exp015 ranking means and highlights the paired like GAUC contrasts. [Ranking results and paired intervals](RANKING.md)
