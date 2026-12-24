# Frozen KuaiSAR evaluation on June 1–2, 2023

Each cell with an arrow shows always-on → cascade with the same heavy checkpoint. All three saved seeds use their original thresholds, calibration, and frozen history store. The overlap cohort requires both IDs to map to the original history or model-training data. Its requests are drawn from the all-request sample.

## All sampled requests

| Window | Requests | Fallback | Cascade history | Macro BCE | Single p50 (ms) | Single p95 (ms) | Batch 1,024 p50 (ms) | Batch 1,024 p95 (ms) |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| June 1 | 30,000 | E3 | 37.73% | 0.45911 → 0.45822 | 1.007 → 0.571 | 1.293 → 1.810 | 9.221 → 8.131 | 14.453 → 12.120 |
| June 1 | 30,000 | Dense MMoE | 38.88% | 0.45791 → 0.45623 | 1.676 → 0.530 | 2.063 → 2.471 | 18.271 → 12.326 | 28.483 → 17.948 |
| June 1 | 30,000 | Sparse MMoE | 39.17% | 0.45795 → 0.45623 | 2.197 → 0.545 | 2.709 → 3.020 | 21.644 → 14.836 | 33.777 → 22.347 |
| June 2 | 30,000 | E3 | 35.98% | 0.46020 → 0.45945 | 1.103 → 0.725 | 1.754 → 2.256 | 8.571 → 7.417 | 10.921 → 8.797 |
| June 2 | 30,000 | Dense MMoE | 36.21% | 0.46054 → 0.45797 | 1.809 → 0.674 | 2.759 → 3.152 | 16.723 → 11.221 | 21.724 → 14.688 |
| June 2 | 30,000 | Sparse MMoE | 36.22% | 0.46078 → 0.45803 | 2.371 → 0.694 | 3.619 → 3.983 | 20.148 → 13.013 | 27.194 → 17.605 |
| Pooled | 60,000 | E3 | 36.86% | 0.45966 → 0.45884 | 1.078 → 0.661 | 1.619 → 2.050 | 8.841 → 7.589 | 13.347 → 10.243 |
| Pooled | 60,000 | Dense MMoE | 37.55% | 0.45923 → 0.45710 | 1.761 → 0.611 | 2.429 → 2.709 | 17.383 → 11.503 | 23.261 → 14.862 |
| Pooled | 60,000 | Sparse MMoE | 37.70% | 0.45936 → 0.45713 | 2.301 → 0.636 | 3.146 → 3.329 | 20.544 → 13.666 | 26.884 → 20.573 |

## Both user and item mapped

| Window | Requests | Fallback | Cascade history | Macro BCE | Single p50 (ms) | Single p95 (ms) | Batch 1,024 p50 (ms) | Batch 1,024 p95 (ms) |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| June 1 | 2,399 | E3 | 73.41% | 0.46259 → 0.46091 | 1.286 → 1.885 | 2.068 → 2.963 | 13.316 → 17.024 | 19.780 → 24.419 |
| June 1 | 2,399 | Dense MMoE | 72.72% | 0.46096 → 0.45814 | 2.065 → 2.560 | 3.078 → 4.011 | 23.897 → 24.633 | 33.768 → 35.268 |
| June 1 | 2,399 | Sparse MMoE | 72.60% | 0.46153 → 0.45862 | 2.775 → 3.209 | 4.055 → 4.758 | 28.688 → 29.015 | 44.356 → 45.037 |
| June 2 | 2,096 | E3 | 71.20% | 0.46040 → 0.46001 | 1.484 → 2.031 | 2.124 → 3.036 | 11.548 → 14.073 | 18.989 → 22.058 |
| June 2 | 2,096 | Dense MMoE | 70.09% | 0.45929 → 0.45811 | 2.400 → 2.726 | 3.242 → 4.047 | 20.779 → 20.004 | 34.821 → 27.212 |
| June 2 | 2,096 | Sparse MMoE | 70.23% | 0.46013 → 0.45838 | 3.159 → 3.468 | 4.379 → 4.926 | 24.860 → 24.291 | 42.747 → 37.500 |
| Pooled | 4,495 | E3 | 72.38% | 0.46157 → 0.46049 | 1.459 → 1.987 | 2.148 → 2.931 | 10.741 → 13.223 | 13.909 → 17.636 |
| Pooled | 4,495 | Dense MMoE | 71.49% | 0.46018 → 0.45813 | 2.387 → 2.635 | 3.483 → 4.177 | 20.049 → 19.049 | 27.068 → 26.273 |
| Pooled | 4,495 | Sparse MMoE | 71.49% | 0.46088 → 0.45851 | 3.170 → 3.439 | 4.457 → 5.375 | 22.926 → 21.932 | 31.310 → 29.169 |

BCE and history rates average across seeds. Latency columns are medians of the seed-level percentiles from interleaved CPU timings. Pooled timing uses its own trial set. See the [protocol and replay instructions](README.md) for sampling and ID translation.
