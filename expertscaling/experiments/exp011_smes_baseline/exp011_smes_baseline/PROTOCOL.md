# Experiment 011 — SMES-style sparse expert baseline

## Research question

Does routing between independently trained Compact and E3 experts offer a better measured quality–latency trade-off than selecting expert blocks inside a jointly trained multi-task model?

[SMES](https://arxiv.org/html/2602.09386v1#S3) combines experts selected jointly for all tasks with private experts selected per task. Its public evaluation uses KuaiRand-1K and AUC/GAUC. Exp011 tests that routing mechanism on ExpertScaling's KuaiRand-Pure protocol. Reproducing the paper's scores would require a separate KuaiRand-1K experiment.

## Data and model selection

- Reuse Exp010's chronological development partitions and its standard and randomized test cohorts. Run seeds 42, 43, and 44. Record the split, request fingerprints, feature configuration, checkpoints, and chosen settings.
- Predict click, like, and long view. Fit any logit calibration on the Exp010 calibration partition using the same procedure for eligible models. Select architecture settings, training checkpoints, and serving operating points on development data. Keep held-out labels out of model and threshold selection.
- Report the two test cohorts separately. Their prior use in Exp010 makes this an exploratory comparison. Freeze the protocol and chosen policies before evaluating on any later independent period.

## Stage 1 — Isolate the routing mechanism

| Model | Routing |
|---|---|
| Dense MMoE | Each task mixes all expert outputs. |
| Independent top-k | Each task selects its own expert blocks. Evaluate the union once per request. |
| Shared plus private | Select shared expert blocks once across tasks and additional blocks per task. Evaluate the union once per request. |

Match the inputs, shared backbone, expert pool size and widths, task heads, optimizer, training budget, and tuning budget. At each sparse operating point match the number of selected experts per task across the two sparse gates. Keep the sparse score normalization and training procedure comparable. Record gate parameter counts separately. Treat global load balancing as a reported ablation so its effect can be distinguished from shared selection.

Use actual conditional execution for both sparse variants. Group requests by expert, run each selected expert once per request, and gather its output for all tasks that selected it. Verify output parity against a dense masked reference at evaluation time. Record the mean and p95 number of distinct executed expert blocks per request and the utilization of each block. A reduction in executed blocks supports the sparsity hypothesis. Measured elapsed time determines the serving result.

## Stage 2 — Compare serving frontiers

Carry forward the validation-selected sparse points, and measure them alongside calibrated always-Compact, calibrated always-E3, and Exp010's wider shared cascade and Direct Embedding 59. Select the cascade and direct operating points on validation. Report any fixed 40% cohort-ranked replay separately as a diagnostic.

Select points on validation at CPU batch-p50 caps of 70% and 100% of calibrated always-E3, where reachable, then report realized latency and E3 invocation rates on each held-out cohort. Mark a budget as unmet if a model has no point under the cap. Match the raw request inputs and timing harness across systems. Charge each system for the features it acquires, and record feature access so the source of any serving difference is visible.

Use equal-weight macro BCE as the primary quality metric. Report per-task BCE and AP and paired 95% user-cluster intervals for macro BCE differences. Apply Exp010's like guardrails per seed against calibrated E3 on the same cohort: at most +.001 like BCE and at most −.005 like AP. A frontier improvement requires lower macro BCE at a common measured latency budget, or comparable macro BCE at lower measured latency, with the like guardrails satisfied. Use an upper bound of +.001 on the paired macro BCE difference for a comparable-quality claim. Report uncertainty and guardrail failures alongside point estimates.

## Latency and reporting

Time local CPU inference from raw interaction keys through feature lookup, gating, dispatch, expert execution, and output assembly. Include every policy and its reference in the same session, using matched requests, sampling seeds, warm-up, thread settings, and timing boundaries. Record the per-seed results and summarize each percentile as the median of its per-seed values. Batch time is elapsed time for the whole batch.

| Cohort / session | Policy | Batch 1 p50 (ms) | Batch 1 p95 (ms) | Batch 1,024 p50 (ms) | Batch 1,024 p95 (ms) |
|---|---|---:|---:|---:|---:|

Use CSV columns `batch1_p50_ms`, `batch1_p95_ms`, `batch1024_p50_ms`, and `batch1024_p95_ms`. Report the batch and single-request trade-offs separately.

## Status

See [README.md](README.md) for the implementation, smoke test, and commands for the matched experiment. Results produced by the smoke test are synthetic. Use the full three-seed run for research comparisons.
