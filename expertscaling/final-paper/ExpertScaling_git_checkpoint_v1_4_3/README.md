# ExpertScaling — manuscript checkpoint v1.4.3

**Routing Between Heterogeneous Predictors: An Alternative to Sparse Mixtures of Experts for Multi-Task Recommendation**

This checkpoint contains the revised working paper and its compiled PDF. Copy the complete folder to keep the source and figures together. The paper leads with the Exp011 comparison, reports the repeat timing sessions, and discusses feature acquisition and serving trade-offs.

Version 1.4.2 adds the fixed 40% versus 55% E3 quota experiment. Its table reports macro BCE, like BCE and AP, like guardrail pass counts, and batch p50 and p95.

Version 1.4.3 adds the follow-up with the published SMES gate and balancing equations, including the paired BCE comparisons and the single-request versus batch trade-off.

- `paper.pdf` is the compiled manuscript.
- `paper.tex` is the editable LaTeX source.
- `figures/` contains the manuscript figure.
- `notes/` and `ABSTRACT_REVISION.md` preserve earlier research and revision notes.

To rebuild locally, run `make` with `latexmk` and a LaTeX distribution installed. The revised comparison uses a local SMES-inspired baseline and reused KuaiRand-Pure cohorts. Published SMES and production feature-store latency remain outside the comparison.
