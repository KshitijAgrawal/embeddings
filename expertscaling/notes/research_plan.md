# Research plan — expert complexity, task heterogeneity, adaptive routing

## Hypotheses (not conclusions)
H1: Increased interaction complexity improves some task/instance distributions, but gains are non-uniform and may turn negative with sparsity.
H2: User-history-aware models can deliver different benefits than shallow ID-based interaction models, at additional per-candidate inference cost.
H3: The marginal out-of-sample gain of expensive computation is predictable from inexpensive features and cheap predictions, enough to improve loss at a fixed average compute budget.

## Architecture progression
- L0: weighted user-video dot product, with shared user/video embeddings and per-task biases.
- M1: small MLP on concatenated user/video embeddings; optional explicit u*v.
- H1: deeper cross-MLP on exactly the same user/video input, separating complexity benefits from information benefits.
- H2: **history-pooling**: use the user's events strictly before target timestamp; build masked mean/recency-weighted pooled history embedding and combine with u,v. More feature/context and computation than H1.
- H3: **candidate-aware attention**: query from candidate video, keys/values from prior watched videos; optionally temporal decay and behavior types, then task-specific heads. Use causal masks, and exclude interactions whose timestamp >= target event.
- H4 optional: multi-head attention or temporal encoder (more compute, only if H3 has headroom).

## Important controls
- Same data, split, optimizer search budget and **same available information** for L0/M1/H1; expose a history feature to small models as an additional control when evaluating H2/H3.
- User-history construction must not incorporate the target row's labels or future events; for same-timestamp ties use stable event order or exclude ties.
- Cold-start user/video IDs not seen in training need a consistent unknown-ID strategy. A full-prefix temporal construction can use historical interactions even outside training, but be explicit about whether these are label-observable at inference time.
- Do not interpret 3-model per-example loss differences on training examples as ground truth for the router; use temporal held-out or out-of-fold expert predictions. Reusing a router-training split for architecture selection contaminates evaluation.
- Individual-example BCE is very noisy; aggregate over repeated examples and inspect shrinkage/regularization.
- Report user-activity/video-activity and history-length diagnostic slices only; do not hard-code these as routing groups.
- Report per-task AUC, PR-AUC, BCE, calibration, sample count, positive rate, and CIs across seeds. Like may be rare: PR-AUC is mandatory.

## Cost profiles
Report per-example dense MACs (including attention O(H*d) and projection costs), active expert MACs, average and p95 history length, CPU p50/p95 batch latency, examples/second, peak process memory, embedding memory, router overhead, cached vs uncached history encoding, and training wall time. The high model may become more expensive from both architecture and longer input sequences.

## Experiment roadmap
1. exp001: baseline 3 independent experts on same ID input; reproduce with 3-5 seeds, real KuaiRand.
2. exp002: H1 vs H2 vs H3 with chronological histories; ablate max history length (10/25/50), recency, candidate-aware vs simple average. Profile actual CPU latency with and without cached history.
3. exp003: save out-of-fold expert predictions and per-task BCE; train an inexpensive task-conditioned controller on [u,v,cheap logits,cheap confidence,history length and low-cost summary] to predict expected loss benefit. At inference avoid evaluating expensive experts before the decision.
4. Evaluate quality–compute frontiers via routing rate budgets (0, 10, 25, 50, 75, 100% escalation) and compare random, uncertainty, static segments, and learned value. Count shared expert execution once across tasks.

## Analysis caution
A history-rich expert may win because it gets extra information, not merely due to extra inference cost. That is a legitimate practical tradeoff but a separate causal explanation. Keep both comparisons.
