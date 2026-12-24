# Frozen KuaiSAR cascade evaluation

This follow-up evaluates the saved E3, dense MMoE, and sparse MMoE cascades at their original 40% validation targets against their corresponding always-on policies. It uses June 1 and June 2, 2023 in Beijing time from the [full KuaiSAR release](https://zenodo.org/records/8181109). The earlier KuaiSAR-small split ends on May 31.

The evaluator samples 30,000 eligible recommendations per day with a fixed seed, using the original click, like, and long-view labels. The 60,000-request pooled BCE concatenates the two days. Weights, calibration, thresholds, and the frozen history store all come from the original runs.

The releases assign different user and item IDs. The evaluator builds a one-to-one ID crosswalk from unique overlapping recommendation records in the original history and model-training samples. A record is matched by timestamp, click, like, playback time, and video duration. The separate May test sample checks the crosswalk before the June outcomes are scored. IDs without a match use the existing unseen-ID path. The replay also verifies archived May BCE and heavy-call rates with the original May inputs.

Timing uses the existing interleaved benchmark with four CPU threads. Each policy sees the same 400 single-request trials and 84 trials at batch size 1,024 per seed and window, including a separate run on the pooled sample. The summary averages BCE and call rates over seeds 42–44 and reports median seed-level p50 and p95 in milliseconds. Batch latencies are for the full batch. The pooled latency percentiles are measured directly on pooled inputs.

Run `python -B evaluate_frozen.py --help` for the inputs. The source file is the full release's `KuaiSAR_v2/rec_inter.csv`. The original run directories must contain their trained checkpoints and reports.

The main summary covers all sampled requests. The `overlap/` results use `--require-overlap` to keep requests for which both IDs map to the original history or model-training data, within the same daily samples. ID translation was fitted from earlier logs and checked on the separate May test sample.
