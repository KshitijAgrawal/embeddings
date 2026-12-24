# ExpertScaling — v1.4.18 Elsevier layout

**Routing Between Heterogeneous Predictors**  
Selective History Acquisition for Multi-Task Recommendation

This copy uses Elsevier's elsarticle class in its two-column 5p layout and includes the compiled PDF. Copy the complete folder to keep the source and figures together.

Version 1.4.18 adds an always-Compact June baseline and tightens the conclusion and discussion of batch latency.

Version 1.4.17 leads with the full-release refit and adds paired BCE intervals, like guardrails, and matched-rate random controls. The cross-release replay is in the appendix.

Version 1.4.16 adds the two June benchmarks and the known-ID diagnostic. The bundled scorecards contain the daily and pooled results.

Version 1.4.15 puts the existing-heavy-model cascade and its single-request p50/p95 trade-off in the abstract.

Version 1.4.14 makes the practical implication of adding a smaller predictor and learned router in front of a heavy checkpoint explicit.

Version 1.4.13 expands related work, explains the measured arithmetic and latency trade-offs, and links directly to the experiment code and dataset releases. Internal experiment numbers remain useful for navigating the repository.

Version 1.4.12 puts the KuaiSAR-small cascade results in experimental order, moves the supporting KuaiRand-Pure analyses to an appendix, and adds the MMoE component FLOP breakdown and the arithmetic bound for the tested sparse gate.

Version 1.4.11 adds the per-request FLOP breakdown for always-E3, the E3 cascade, and Direct-59 to the KuaiSAR-small results.

Version 1.4.10 adds the observed BCE gap on retained and upgraded requests to Section 7.1.

Version 1.4.9 leads with the cascade's measured quality and latency trade-off. Lower macro BCE, single-request p50, and batch p50/p95 recur across three tested heavy predictors, with higher single-request p95. The discussion explains the conditions for latency savings, quality preservation, and quality improvement.

Version 1.4.8 leads with portability across heavy predictors and reports the learned versus random routing comparison in the abstract. Exp017 compares always-on and cascaded execution for dense and sparse native MMoEs, including actual history-read rates, active model arithmetic, BCE, and single-request and batch wall-clock latency.

Version 1.4.7 adds Exp016, the Compact-to-native-MMoE cascade. It compares the refitted cascade with always-on use of the same native MMoE at a 40% validation history target and reports paired intervals for macro BCE and like GAUC, plus single-request and batch p50/p95. It describes which quality and latency trade-offs recur when switching the heavy predictor from E3 to native MMoE.

Version 1.4.2 adds the fixed 40% versus 55% E3 quota experiment. Its table reports macro BCE, like BCE and AP, like guardrail pass counts, and batch p50 and p95.

Version 1.4.3 adds the follow-up with the published SMES gate and balancing equations, including the paired BCE comparisons and the single-request versus batch trade-off.

Version 1.4.4 adds the chronological KuaiSAR-small experiment. Its table includes macro and per-task BCE, realized heavy-call rates, like guardrails, and single-request and batch p50/p95. The abstract and conclusion report the higher single-request p95 alongside the quality and batch gains.

The practical serving comparison also covers independent hardware placement across device types and accelerator generations. It includes an example with the light model on H100 GPUs and the heavy model on Blackwell B200 GPUs. The measured results use CPU inference.

Version 1.4.5 adds pooled AUC and within-user GAUC for KuaiSAR-small, paired user-cluster intervals for BCE and ranking metrics, and the cascade-versus-direct comparison on like ranking. The companion Exp013 artifacts contain the full per-task intervals and replay code.

Version 1.4.6 leads with the separate Exp015 comparison of selective history acquisition. It describes the native MMoE's joint gate training, feature masking, parameter counts, and fitting budget. It compares whole-predictor routing and native MMoE with access to the same raw inputs, including paired intervals for like ranking and BCE. Compact and E3 are the model pair used to evaluate the routing design. The KuaiRand-Pure systems with different inputs are labeled exploratory, and the original Exp013 results remain in the manuscript.

- `paper.pdf` is the compiled manuscript.
- `paper.tex` is the editable LaTeX source.
- `figures/` contains the manuscript figure.
- `notes/` and `ABSTRACT_REVISION.md` preserve earlier research and revision notes.

To rebuild locally, run `make` with `latexmk` and a LaTeX distribution that provides `elsarticle`, `natbib`, Latin Modern, and AMS fonts. The companion Exp013 folder contains the KuaiSAR-small preparation and benchmark scripts and the measured scorecards.
