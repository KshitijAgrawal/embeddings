# KuaiSAR v2 temporal benchmark

This experiment fits the E3, dense native MMoE, and sparse native MMoE cascades on May 2023 data and benchmarks the locked policies on June 1–10. June 10 is partial through 09:29:59 Beijing time. June 1–2 also appear in an earlier cross-release replay, so the quality report includes a June 3–10 sensitivity check.

Place this folder under `expertscaling/experiments/`. Use the existing ExpertScaling CPU Python environment and the full [KuaiSAR v2 download](https://zenodo.org/records/8181109). The commands below assume the recommendation CSV is saved as `data/KuaiSAR_v2/rec_inter.csv` inside ExpertScaling.

```powershell
$repo = (Resolve-Path ../..).Path
$exp = Join-Path $repo 'experiments'
$csv = Join-Path $repo 'data/KuaiSAR_v2/rec_inter.csv'
$work = Join-Path $PWD 'rerun'

python -B prepare_may.py --exp013 "$exp/exp013_kuaisar_transfer" --recommendations $csv --output "$work/cohorts"
python -B "$exp/exp013_kuaisar_transfer/run_transfer.py" --repo $repo --cohorts "$work/cohorts" --output "$work/e3"
python -B "$exp/exp016_compact_native_cascade/run_cascade.py" --repo $repo --cohorts "$work/cohorts" --output "$work/dense"
python -B "$exp/exp017_sparse_native_cascade/run_sparse_cascade.py" --repo $repo --cohorts "$work/cohorts" --dense-run "$work/dense" --output "$work/sparse"

$replay = @(
    '--repo', $repo, '--recommendations', $csv, '--cohorts', "$work/cohorts",
    '--exp013-run', "$work/e3", '--exp015', "$exp/exp015_native_mmoe",
    '--exp016-run', "$work/dense", '--exp017', "$exp/exp017_sparse_native_cascade",
    '--exp017-run', "$work/sparse", '--same-release', '--june-days', '10'
)
python -B evaluate_frozen.py @replay --output "$work/timing"
python -B evaluate_frozen.py @replay --output "$work/quality" --quality-reference "$work/timing"
```

The checked-in results include daily and pooled BCE, latency, like guardrails, and user-cluster confidence intervals for learned routing against always-on, matched random routing, and always-Compact. The bootstrap conditions on the three fitted model seeds. Keep the input dataset and trained checkpoints local.
