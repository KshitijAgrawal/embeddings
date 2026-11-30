# Experiment 005 — Serving-frontier protocol

Protocol recorded before the new comparison on November 29, 2026. This extends the completed Experiments 003 and 004. The new primary hypothesis is that a learned E1→E3 cascade can reduce macro BCE and measured CPU serving-path latency relative to always-E3.

## Success criteria

The primary quality endpoint is macro BCE with equal weight for click, like, and long view. The primary compute endpoint is median elapsed time on CPU for 1,024 raw interaction records through local in-memory feature lookup, model execution, routing, and output assembly. Report batch-1 and batch-1,024 p50/p95. The local benchmark excludes network, storage, service queueing, and feature freshness updates. Use measured batch throughput for the batch claim and single-request p95 for a separate serving claim.

| Level | Criteria against always-E3 |
|---|---|
| 1 · Quality preserved | At least 30% lower primary latency, paired 95% interval upper bound for macro BCE difference at most +.001, and the task guardrails below. |
| 2 · Better quality at lower cost | At least 30% lower primary latency, paired 95% interval upper bound for macro BCE difference below zero, and the task guardrails below. |
| 3 · Generalizable | Level 2 on a genuinely later logging period, with favorable task-level differences across temporal blocks and multiple model seeds. |

For this benchmark, like BCE may increase by at most .001 and like average precision may fall by at most .005 absolute. Report all task BCE, ROC-AUC, and AP even when the headline passes. The batch claim does not require a batch-1 p95 win, which must be stated separately. The initial engineering target is decision-module overhead below 10% of routed latency.

## Baselines and policy selection

Run fixed E1, E2, and E3; validation-chosen fixed expert per task (E1 or E3); validation-fitted static E1/E3 probability averaging; deterministic random routing; E1 uncertainty routing; the three boosted E1→E3 gain predictors; and the shared tiny MLP. Train the two learned controllers on the Experiment 002 controller-training split. Use its controller-validation split to fit static rules, choose upgrade thresholds, and select the lowest macro BCE candidate under 70% of always-E3's measured validation batch p50. Use the same candidate coverage grid and the same shared all-task/positive-score-task execution options for the four routing families.

If a family has no candidate under the cap, report its fastest measured candidate as a control and flag it as outside the budget.

Charge for raw key lookup, E1, the controller, dispatch, on-demand rich history assembly for selected rows, one E3 call per upgraded interaction, and merging outputs. Fixed E2/E3 construct richer features for every row. A router may reuse the raw inputs and ID encodings already obtained, and E3 executes once for any number of upgraded tasks.

## Oracle and measurement

Report absolute BCE and latency differences against E3 and BCE saved per added µs over E1. Report the unconstrained label-aware assignment as an optimistic reference separately from the cascade oracle. The cascade oracle pays E1 and the same routing bookkeeping and obeys the tested policy's action set. Match the number of rich executions using the same per-execution accounting. At a given call budget, the oracle chooses the highest positive per-interaction gain, allowing either all tasks or any subset according to the selected policy. This produces a matched-call diagnostic. Actual batch latency is measured for the policy, since timings can depend on which rows are selected.

Compare the learned policy to the routing and ensembling controls on the same cohorts. A system-level win against E3 and a research-level win against simple routing are separate claims.

## Data and limits

Use the corrected frozen 420k checkpoints for seeds 42–44. Keep the previous expert and controller splits. Evaluate a never-scored sample from the randomized log that excludes exact interaction keys used in Experiments 003 and 004. Include the reused standard cohort for continuity. Both evaluations cover the existing late period. No genuinely later standard or randomized log is present locally, so this benchmark cannot establish Level 3. Treat its outcomes as exploratory and hold the above thresholds fixed for a later confirmatory run.
