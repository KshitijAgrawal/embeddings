# Checkpoint changelog

## v1.3 — 2026-11-30

- Rebuilt abstract, main baseline and result claims around **matched calibrated Compact/E3** comparisons rather than earlier raw Experiments 007–009.
- Added Experiment 010 linear versus Tiny5/Tiny13/Embedding59 matched-budget analysis.
- Added 40% random-exposure calibrated quality–latency table, including **per-seed like guardrail counts**.
- Added Phase7 request ranking, task-wise score replacement, and negative selective execution benchmarks, including task-mask batching follow-up.
- Added Phase8 three independent per-task heads versus a parameter-matched wider shared router.
- Preserved observations, failure modes, cross-session caveats, and the difference between exploratory reused cohorts and confirmatory final tests.
- Added reproducible LaTeX project and local Git commit instructions.

## v1.2 — earlier checkpoint

- Product-E1 direct routing and Exp009 matched 20%-call comparisons added. Its raw results are retained as historical context, **not** compared directly with calibrated Exp010 values.

## Provenance

Numerical values for Phases 7 and 8 were provided as pasted experiment summaries; original local paths point to an external Windows workspace not mounted here. This paper is a draft consolidation, not an independent numerical audit. Exact reproduction requires corresponding CSV, JSON, checkpoints, seed fingerprints and profiling scripts from that workspace.

## v1.4 — Evidence-aligned GitHub audit revision (2026-11-30)
- Added the already measured calibrated E3+Compact static-fusion control, including like AP interpretation.
- Explicitly labeled the 40% cohort-ranked test as offline rather than live threshold serving.
- Added batch-1 p95 regression (1.73 ms versus 1.28 ms), and distinct-session caution.
- Documented same-partition calibrator/gain-head fitting and the cross-fitting limitation.
- Corrected E3 feature description and the source-artifact provenance statement.
- Expanded Exp007/009 complementary-expert evidence, including matched-call oracle gain recovery.
- Preserved negative task-wise execution and independent-head findings.
- Added E2 and specialist raw diagnostics without promoting them to calibrated results.
