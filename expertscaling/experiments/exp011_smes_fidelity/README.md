# Exp011 — SMES fidelity follow-up

Copy this folder into `expertscaling/experiments/exp011_smes_fidelity/`. It contains the runner, model code, tests, and [published-equation comparison results](RESULTS.md). It keeps the original Exp011 sparse controls and adds the SMES shared gate and balancing loss.

## Reproduce

Use the ExpertScaling CPU environment with Python 3.13, PyTorch, NumPy, pandas, SciPy, scikit-learn, threadpoolctl and PyYAML. The run used Python 3.13.7 and PyTorch 2.9.0+cpu. Run `python -B test_sparse_experts.py` from this directory for equation and dispatch checks.

Set `$assets` to the existing Exp010 reproduction assets root, with `models/`, `exp002_expert_complementarity/`, `exp003_context_predictor/`, `exp004_router_efficiency/`, `exp005_serving_frontier/`, `exp006_direct_task_routing/`, `exp007_direct_predictor_tuning/`, `exp009_product_e1_direct_routing/`, and `exp010_expert_heterogeneity/`. Include the Exp002 aligned predictions and manifest, the model bundle, and the Exp010 calibration and router checkpoints. Supply KuaiRand-Pure's three interaction logs separately.

```powershell
$assets = 'path/to/exp010-assets'
$data = 'path/to/KuaiRand-Pure/data'
python -B -u run_experiment.py --include-smes --outputs $assets `
  --early "$data/log_standard_4_08_to_4_21_pure.csv" `
  --standard "$data/log_standard_4_22_to_5_08_pure.csv" `
  --random "$data/log_random_4_22_to_5_08_pure.csv" `
  --output ./rerun
```

The command retrains all local models. To reproduce the archived execution path, add `--reuse-controls path/to/verified-exp011-run`, pointing to a previous run with `report.json` and its checkpoints. The runner verifies those controls, retrains the six new variants, and times all 33 policies together. Seeds 42–44, 12 epochs, 400 single-request trials, and 84 batch trials are defaults.

The checked-in results include the measured scorecards and checkpoint hashes. The dataset, earlier experiment assets, and binary model weights are supplied separately. Absolute machine paths in the checked-in report are replaced by portable placeholders.
