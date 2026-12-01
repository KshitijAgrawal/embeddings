# ExpertScaling — experiment register (2026-11-30)

## Scope and scientific thesis

Investigate whether *predictable conditional error complementarity* between cheap and rich experts can improve the macro-BCE/real-latency frontier compared with the strongest standalone expert. Routing can be direct or cascaded; these are competing design choices, not claims of separate novelty.

## Evidence levels

- **Documented exploratory**: results on repeatedly examined standard / randomized cohorts, with consistent expert treatment and within-session latency comparators.
- **Not confirmed**: independent out-of-time generalization, per-task guardrail success in all seeds, resource billing / deployment, and novelty over competitive gates.
- **Diagnostic only**: label-aware oracles, cohort-wide exact-call selection, and hypothetical E4 designs.

## Historical results (raw predictions)

- Exp007 direct Embedding59: 0.42216 vs E3 0.42389 standard, 0.38152 vs 0.39474 randomized, lower batch times in both comparisons. These are **raw BCE and must not be cited as superiority over calibrated E3**.
- Exp008 product term improves the cheap E1; frozen shared-head routing worse than a separate router. Jointly trained early exit is untested.
- Exp009 product Embedding59 at 20% E3 calls improves oracle gain recovery from 41.7% to 47.0% versus frozen original E1 embeddings. Raw results; like BCE guardrail fails.

## Exp010 findings (calibrated)

1. Calibrated Compact: standard macro BCE .42003, randomized .36719, randomized like .03898.
2. Calibrated E3: standard macro .41768, randomized .35880, randomized like .03223. Matched-calibration flips the apparent raw-model ordering on randomized macro BCE.
3. Linear 13 underfits upgrade selection: at random 20% it has beneficial precision 54.9% vs random 55.1%; 13->16->3 nonlinear head reaches 68.7% at identical budget.
4. Direct Embedding59 and cascades both produce useful but different batch/single-request tradeoffs.
5. Phase7 max-score request ranking with **full E3 score replacement** gets .35824 randomized macro BCE, .03318 like BCE at 40% calls (2/3 seeds pass both like guardrails); task-wise output selection worsens randomized macro BCE on identical selected requests.
6. Phase7 true selective head execution: one-at-a-time 15.21 ms, batched-mask 12.01 ms, full E3 plus score masking 7.52 ms at 40% calls in its benchmark session. Do not optimize this path further without a new fused approach.
7. Phase8 wider shared 13->42->3 (717 params) at 40% full upgrades: .35729 macro BCE, .03333 like BCE, 6.70 ms/1024; calibrated always-E3 .35880 macro, .03223 like, 8.82 ms. Like ceiling .03323 => mean gap .00010; 2/3 seeds pass, so no fully guardrail-respecting claim.
8. Phase8 independent task heads (723 params) improve like gain rank correlation .230 to .290 and positive-sign precision 67.2% to 70.9%, but select less realized gain among top 20%, and underperform the parameter-matched wider shared head on macro BCE.
9. Phase8 standard policy at 40%: independent task-wise selection .41681 at 7.58 ms; wider shared task-wise .41669 at 7.57 ms, versus calibrated E3 .41768 at 9.46 ms in the same session. Results reused; do not pool with randomized values.

## Current active research order

1. **Freeze** calibrated Compact/E3, quality requirements, candidate router architectures and threshold-selection rule on chronological validation.
2. Run a paired user-cluster bootstrap for Phase8 wider shared vs calibrated E3 (macro and each task, separate seed checks); retain all failed guardrails.
3. Confirm a constrained whole-request router on untouched later standard traffic; ideally independently evaluated randomized traffic, documenting logging-policy differences.
4. Benchmark strong conventional gating/classification, simple confidence gating and static fusion using identical cheap inputs and matched real latency.
5. Revisit E2 and feature acquisition only if it adds a Pareto point; record feature-gather costs and batch1 p95 separately.

## Back pocket, not claims

- Jointly train a shared-embedding early-exit router before Compact/E1 MLP, allowing E3-selected requests to skip the cheap prediction network; guard against moving gain labels and in-sample losses.
- Cache/reuse router embeddings, improve whole-request dispatch, and measure consistent per-request CPU time/resources.
- Controlled homogeneous-vs-heterogeneous expert pools and new like specialist with pooled history, plus a matched multitask capacity control.
- Per-task return-score selection only if independent validation justifies it; task-specific head *execution* currently dropped due to negative benchmarks.

## Claim bar

Do **not** write “task-safe Pareto dominates calibrated E3” until all seed-wise guardrails hold on a locked, genuinely untouched evaluation set, paired uncertainty is understood, and latency is established under matched serving conditions. Do **not** say that task-specific gain outputs were trained from macro BCE alone: targets are separate signed per-task loss differences; combining them is a serving decision.
