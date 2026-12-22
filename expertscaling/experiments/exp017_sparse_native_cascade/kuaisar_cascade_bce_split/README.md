# KuaiSAR-small cascade BCE by routing decision

Copy this folder into `expertscaling/experiments/exp017_sparse_native_cascade/` to keep the analysis with the sparse fallback benchmark.

This replay scores both calibrated predictors on both sides of each saved 40%-target cascade. It compares E3, dense native MMoE, and sparse native MMoE using their original validation cutoffs and the same 60,000 test requests. Each router defines its own retained and upgraded subsets. The replay verifies the saved per-task BCE and history-call rates for seeds 42–44.

- [summary.csv](summary.csv) gives seed means for macro BCE and all three tasks.
- [by_seed.csv](by_seed.csv) gives the underlying seed-level splits.
- [replay.py](replay.py) accepts the repository path, prepared cohorts, Exp015 and Exp017 source folders, and full local Exp013, Exp016, and Exp017 runs. Use `python -B replay.py --help` for the argument list. Keep datasets and trained checkpoints local.

In the CSVs, positive `heavy_minus_compact` means Compact has lower BCE. The `bce_saved_vs_always_heavy` and `bce_saved_vs_always_compact` columns weight that subset's contribution by its test-request share within each seed. The results describe a previously inspected test window.
