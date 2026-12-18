# ExpertScaling — paper checkpoint v1.4

**Working paper, not peer reviewed.** The manuscript is an evidence-aligned revision of v1.3 based on GitHub Experiment 007, 009, and 010 READMEs, results catalogs and selected training code.

- `paper.tex` — editable LaTeX main source
- `paper.pdf` — compiled two-column PDF
- `figures/` — source figure used by the manuscript
- `notes/CHANGELOG.md` — revisions and rationale
- `notes/EXPERIMENT_STATUS.md` — prior research-status notes
- `notes/GITHUB_AUDIT.md` — repository comparison and research caveats

Build locally: `make` (requires `pdflatex` or `latexmk`). No code, experiments, or checkpoints were changed or executed in your GitHub repository.

**Important interpretations:** Phase-8 exact 40% call points rank an entire held-out cohort and are not validation-locked live policies. The current best routed policy fails per-seed randomized like guardrails in one seed; batch-1 p95 regresses versus E3. Expert calibration and gain fitting reuse controller-training examples. Standard and randomized cohorts have been repeatedly examined during development.
