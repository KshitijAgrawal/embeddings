# ExpertScaling — living paper checkpoint v1.3

**Working title:** *You Could Have Your Cake and Eat It Too: Predicting the Value of Heterogeneous Computation for Multi-Task Recommendation*

**Snapshot date:** 2026-11-30. **Status:** exploratory six-page manuscript, not submitted, not peer reviewed.

## Contents

- `paper.tex`: complete editable LaTeX manuscript.
- `paper.pdf`: compiled two-column manuscript.
- `figures/exp010_calibrated_randomized_frontier.pdf`: reproducible plotted points from the user-provided Phase 8 summary.
- `notes/EXPERIMENT_STATUS.md`: findings, limitations, next steps, and back-pocket experiments.
- `notes/CHANGELOG.md`: update history and provenance.
- `Makefile`: build and clean commands.

## Build

Requires a standard TeX Live installation including `latexmk`, `lmodern`, `amsmath`, `booktabs`, `hyperref`, `geometry`, `microtype`, and `graphicx`.

```sh
make
# or: latexmk -pdf -interaction=nonstopmode -halt-on-error paper.tex
```

`make clean` removes auxiliary LaTeX build files. The source figure PDF is versioned intentionally; it is part of the paper and not a generated build auxiliary.

## Intended commit

```sh
git add paper.tex paper.pdf figures/ notes/ README.md Makefile .gitignore
git commit -m "research: checkpoint ExpertScaling manuscript through exp010 phase8"
```

This ZIP is designed to be copied into a `research/paper/` directory within the user's repository. It does **not** include checkpoint weights, datasets, or full Experiment 010 CSV/JSON because those files were not attached here.

## Reproducibility boundary

The calibrated Experiment 010 values are transcribed from the user's provided experiment reports in the current research conversation (Phases 6–8). Phase-7 and Phase-8 referenced Windows-local files and were not independently inspected at the raw-result level for this checkpoint. Earlier experiment archives and manuscript versions were present in the conversation workspace. No training or benchmark replay was executed to produce this version. See provenance in the manuscript and notes. Numerical claims should be revalidated against the actual Experiment 010 outputs prior to submission.
