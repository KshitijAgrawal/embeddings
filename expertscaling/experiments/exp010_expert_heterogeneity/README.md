# Experiment 010 — Expert heterogeneity and task-aware allocation

**Research question.** When does choosing an expert separately for each recommendation task improve prediction quality at the same measured serving cost? Always-E3 is the primary reference. Exp009's whole-request product-E1/E3 routes are the adaptive baselines.

There are two mechanisms to test. **Selective execution** calls a specialist or computes a subset of an expert's outputs. **Task-wise assignment** combines scores from different experts for click, like, and long view. The first can save compute even with identical returned logits. The second can improve prediction quality and can increase the cost of serving a request.

**Handoff.** The calibrated Compact → E3 sweep, task-aware upgrades, task-mask batching, and independent per-task router ablation are complete. Independent heads improved positive-sign precision for like, while full score replacement still gave better randomized BCE on the same requests. At 40% randomized E3 calls, the wider shared head with full replacement achieved the lowest macro BCE in that ablation. The original shared Tiny 13 had the best like BCE among routed policies. Both full-replacement policies passed the like guardrails in two of three seeds. The E2 intermediate candidate and broader assignment across multiple experts remain open.

## What previous runs established

- Exp006 considered all 27 E1/E2/E3 task assignments. Its context-only router almost never mixed experts, so it did little to test whether mixed assignments are useful with better ranking. Its E3 microbenchmark found like-only execution saved about 5–7% on the batched measurements. At batch 1,024, the shared trunk consumed about 86% of the full E3 time.
- In Exp009, every routed policy missed the randomized like-BCE ceiling of .03337 at its validation-selected operating point. This makes like a concrete task on which to test selective upgrades and a like specialist.

## Phase 1 — Measured headroom

The [diagnostic](oracle_diagnostic.py) scores product E1, E2, and E3 on the same Exp009 cohorts and verifies that product E1 and E3 reproduce the saved macro BCE per seed. It uses 59,090 reused standard and 60,000 randomized requests per seed, for seeds 42–44. Labels are used to compute oracle choices after scoring. There is no router training.

For each expert set, the whole-request oracle chooses one model for all three scores. The task-wise oracle independently chooses the lowest-loss score for each task. The difference is the **extra retrospective headroom attributable to task-wise assignment** for that expert set. Both oracles are unrestricted. The task-wise oracle may call multiple experts per request and has access to the outcomes, so these values are quality ceilings. Oracle assignment counts include choices based on small loss differences.

| Expert pool | Standard whole-request BCE | Standard task-wise BCE | Standard extra gain | Randomized whole-request BCE | Randomized task-wise BCE | Randomized extra gain |
|---|---:|---:|---:|---:|---:|---:|
| Always E3 | .42389 | .42389 | — | .39474 | .39474 | — |
| E2 + E3 | .41405 | .41151 | .00254 | .38658 | .38413 | .00245 |
| Product E1 + E3 | .38103 | .37356 | .00747 | .34725 | .34039 | .00685 |
| Product E1 + E2 + E3 | .37667 | .36820 | .00846 | .34437 | .33659 | .00779 |

The product-E1/E3 pair had about **2.8×** the additional randomized oracle headroom of E2/E3 when switching from whole-request selection to task-wise selection. The corresponding ratios describe these trained pools. Architecture, features, and cost vary together between the pairs.

Adding E2 to product E1/E3 lowered unrestricted randomized task-wise macro BCE by another **.00381**. On randomized likes, standalone E2 reached **.03567** versus **.04280** for product E1 and **.03237** for E3. The three-expert oracle assigned **8.2%** of randomized like predictions to E2 and lowered oracle like BCE from **.02488** for product E1/E3 to **.02190**. This motivates a measured E2 comparison before training E4. Whether a lightweight router can identify these assignments and meet the serving budget is open.

See the [per-seed results](results/oracle_diagnostic.json) for task-level oracle BCE and the expert selection shares.

## Phase 2 — Measured like-only fallback with frozen experts

The Exp009 product-E1 cascade runs E1 and uses the like component of its existing gain head to decide which requests to upgrade. The exact-20% test replays the same requests for every variant. The serving test uses a cutoff chosen on chronological validation from 13 candidate coverages with a 70% batch-p50 target. Selection minimizes macro BCE among candidates meeting the validation like guardrails and cost cap. If none qualify, it uses the lowest like BCE under the cost cap. This experiment refits no router weights.

| Policy for selected requests | What executes | Scores returned | What it tests |
|---|---|---|---|
| Whole-request upgrade | Product E1 and full E3 | All three E3 scores | Existing routing policy on the same requests |
| Like-only replacement | Product E1 and full E3 | E3 like, E1 click and long view | Quality effect of selective replacement |
| Like-only execution | Product E1 and E3's shared trunk plus like head | Same scores as like-only replacement | Inference saving from skipping the other task-specific work |

The two like-only replacement paths agreed to within **1.2 × 10⁻⁶ on logits** across both cohorts and all seeds. The selective implementation executes one query and attention output and one prediction head. History assembly, event and key projections, and the shared representation still run.

### Exact 20% E3-call budget

| Route with the same like-ranked selection | Standard macro BCE | Standard like BCE | Standard batch p50 | Randomized macro BCE | Randomized like BCE | Randomized batch p50 |
|---|---:|---:|---:|---:|---:|---:|
| Always E3 | .42389 | .06861 | 9.31 ms | .39474 | .03237 | 9.23 ms |
| Full E3, replace all three scores | .42747 | .06885 | 4.63 ms | .39011 | .03579 | 4.69 ms |
| Full E3, replace like only | .42851 | .06885 | 4.56 ms | .39923 | .03579 | 4.67 ms |
| Like-only E3, replace like only | .42851 | .06885 | 4.50 ms | .39923 | .03579 | 4.49 ms |
| Full E2, replace like only on the same requests | .42905 | .07046 | 4.23 ms | .39949 | .03657 | 4.27 ms |

Batch p50 is per 1,024 raw requests. Table p50s are medians of seed-level medians. Quality values are seed means. For randomized traffic, true like-only execution reduced the isolated upgraded-sub-batch median from **2.99 to 2.82 ms** and the full cascade median from **4.67 to 4.49 ms**. The paired end-to-end p50 changes varied by seed, from **0.8% slower to 3.9% faster**. This supports modest savings in the E3 sub-batch. Single-request and locked-policy savings varied across seeds.

At the same randomized 20% budget, **84.5%** of E3 upgrades improved like BCE per request, recovering **47.7%** of the net like-BCE gain available to a label-aware oracle at that call count. The randomized like BCE of **.03579** still missed the **.03337** ceiling. Returning all three E3 scores on those same requests improved randomized macro BCE by **.00912** over returning like only. This is the quality cost of retaining E1's click and long-view predictions on those requests. The E2 diagnostic used the E3 ranking, so it does not establish E2's best attainable operating point.

### Validation-selected cutoff on the reused test cohorts

The tuned like-only cascade upgraded about **39.6%** of standard and **49.0%** of randomized requests. It met both held-out standard like guardrails. On randomized, it reached **.03382 like BCE**, within **.00045** of the guardrail ceiling, and **.05542 like AP**, which cleared the AP requirement. Its randomized batch p50 was **7.78 ms** versus **10.05 ms** for always-E3 (about **77%** of E3), above the 70% target. It also had higher macro BCE than always-E3 (**.39858 vs. .39474**). Seed 43 used the validation fallback rule because no measured candidate satisfied both validation like guardrails under the cap.

The main result is a validated selective forward and evidence that the like score can target useful upgrades. The larger opportunity is a less expensive source of competitive like predictions or a hybrid that retains useful E3 click and long-view scores. See the [per-seed results and validation sweep](results/like_only_fallback.json) for full batch-1/batch-1,024 p50 and p95, call counts, and parity checks.

## Phase 3 — Compact multitask expert and matched like specialist

The compact expert combines two 16-dimensional ID embeddings, their elementwise product, and eight causal user/video aggregates in a **56 → 64 → 32** MLP. The four aggregates per entity are the compressed prior count and smoothed click, like, and long-view rates. It skips sequence encoding and attention. Training features use prior outcomes with the same 30-minute embargo. Serving uses the seed-specific frozen store. This tests an inexpensive behavioral feature view between ID-only E1 and sequence-based E2/E3.

For each seed, both variants started from the same initialization, used the same architecture, and trained on the audited 420,000 early interactions with a 30,000-row chronological validation split. The multitask model optimized all three BCE losses. The specialist optimized only like BCE and computes only its like output at inference. Checkpoint selection used the corresponding validation objective, with a 12-epoch limit and three-epoch patience. No later standard or randomized evaluation outcomes were used to train or select these checkpoints.

| Expert | Standard macro BCE | Standard like BCE | Standard batch p50 | Randomized macro BCE | Randomized like BCE | Randomized batch p50 |
|---|---:|---:|---:|---:|---:|---:|
| Product E1 | .42941 | .07154 | 1.21 ms | .40157 | .04280 | 1.12 ms |
| E2 | .42749 | .07243 | 8.63 ms | .40179 | .03567 | 8.15 ms |
| Always E3 | .42389 | .06861 | 9.71 ms | .39474 | .03237 | 9.35 ms |
| Compact multitask expert | .42549 | .06923 | 1.54 ms | .38778 | .03988 | 1.47 ms |
| Matched like-only specialist | — | .07051 | 1.47 ms | — | .04631 | 1.49 ms |
| Product E1 plus specialist like | .42907 | .07051 | 2.30 ms | .40274 | .04631 | 2.20 ms |

Batch p50 is per 1,024 raw requests, measured in the same pilot session for all rows. The raw compact multitask expert lowered randomized macro BCE by **.00696** versus raw E3 at about **16%** of E3's batch p50. It missed the randomized like-BCE ceiling of **.03337**. On standard, it passed the like BCE guardrail, missed the like AP guardrail, and had higher macro BCE than E3. The matched like-only specialist had higher like BCE than the multitask model on both cohorts. In this pilot, single-task training alone failed to produce a stronger standalone like predictor.

The unrestricted randomized like oracle over product E1, E2, and E3 had BCE **.02190**. With the compact multitask model available it reached **.02019**, and with the like specialist available instead it reached **.01971**. The specialist's conditional errors create headroom despite its worse average. The oracle uses true outcomes and places no cost constraint. A learned router would still have to identify those opportunities.

See the [pilot results](results/summary_expert.json) for per-seed quality, CPU p50/p95, selected epochs, and checkpoint hashes. The six checkpoints are under `results/summary_checkpoints/seed{42,43,44}`. To reload a pilot checkpoint, instantiate `SummaryExpert(registry.store.sizes)` from [summary_expert.py](summary_expert.py), load its `state_dict` with `torch.load(..., weights_only=True, map_location="cpu")`, and call `summary_forward(registry, expert.eval(), raw, like_only=True)` for the specialist or omit `like_only` for the multitask model. Use the matching seed's registry and early CSV.

## Phase 4 — Calibrate compact and E3 on the same data

E3 already takes the same eight frozen behavior summaries and the elementwise user/video product. It looks up its own embeddings, also uses the absolute embedding difference, and adds task-conditioned attention over event history. Supplying the eight summaries again would duplicate existing inputs. We tested whether the independently trained compact expert's predictions provide information beyond E3's predictions.

Freeze both checkpoints. For each standalone expert and task, fit a scale and offset on its output logit. This turns the raw score `z` into a probability `sigmoid(scale * z + offset)`. The same procedure and settings are used for both experts. Also fit a two-logit head as a fusion control. All heads use exactly the same 177,270 controller-training requests per seed. Controller validation is reported separately. Neither held-out cohort is used to choose weights. The fusion path reuses ID encoding and the eight statistics already acquired for E3, then runs both networks and applies the fitted head. Calibrated compact runs only compact, and calibrated E3 runs only E3.

| Model | Standard macro BCE | Standard like BCE | Randomized macro BCE | Randomized like BCE | Randomized like AP | Randomized batch p50 |
|---|---:|---:|---:|---:|---:|---:|
| Raw compact | .42549 | .06923 | .38778 | .03988 | .05495 | 1.70 ms |
| Calibrated compact | .42003 | .06870 | .36719 | .03898 | .05495 | 1.91 ms |
| Raw E3 | .42389 | .06861 | .39474 | .03237 | .05583 | 11.67 ms |
| Calibrated E3 | .41768 | .06848 | **.35880** | **.03223** | .05583 | 11.98 ms |
| E3 + compact logit fusion | **.41668** | **.06648** | .36019 | .03467 | **.07005** | 12.82 ms |

Quality averages seeds 42–44, and batch p50 is the median of the seed-level medians per 1,024 raw requests in this benchmark session. Compared with E3-only calibration, compact fusion lowered standard macro BCE by **.00099** and standard like BCE by **.00200**. On randomized, it raised macro BCE by **.00140** and like BCE by **.00244**, while raising like AP by **.01422**. The standard improvement and the randomized BCE regression occurred in all three seeds. The randomized fusion missed the original E3 like-BCE ceiling of **.03337**.

Calibration lowered compact's randomized macro BCE by **.02059** and E3's by **.03594**. Calibrated E3 beat calibrated compact on macro BCE on both cohorts in all three seeds. On randomized, the calibrated gap was **.00839**, and compact used about **16%** of E3's batch latency. Calibrated compact remained above the original randomized like-BCE ceiling. All fitted standalone scales were positive, so the adjustment preserved each task's score order apart from possible floating-point ties. Like AP was unchanged to the precision shown.

These are reused cohorts. Compare future routing against calibrated as well as raw expert baselines with calibration fit on the same development partition. See [the calibration code](compact_e3_fusion.py) and [per-seed results](results/compact_e3_fusion.json) for the fitted coefficients, per-task metrics, and both p50 and p95 inference timings.

## Phase 5 — Calibrated Compact → E3 budget sweep

This phase asks how much calibrated quality each additional E3 call buys. It holds the calibrated expert checkpoints fixed and trains a **42-parameter linear gain head** on the earlier controller-training requests. Its 13 inputs are Compact's three calibrated logits, the two known-ID flags, and the eight behavior summaries already acquired for Compact. For each task, its target is **Compact BCE minus E3 BCE**, computed from the calibrated outputs. Larger predicted gain means an upgrade is expected to help.

| Route | Select requests by | Returned scores on selected requests |
|---|---|---|
| Macro rank, full E3 | Mean predicted gain across the three tasks | All three calibrated E3 scores |
| Like rank, full E3 | Predicted gain for like | All three calibrated E3 scores |
| Like rank, E3 like only | Same predicted like gain and requests as the preceding row | Calibrated E3 like plus calibrated Compact click and long view |
| Random full and random like-only | One seeded random ranking per cohort and seed, shared by the two random routes | The corresponding full or like-only replacement |
| Label-aware full and like-only oracles | Realized gain under the corresponding replacement plan | The corresponding full or like-only replacement |

Exact-call comparisons use **0%, 5%, 10%, 20%, 40%, and 100%**. The 0% endpoint is Compact alone. Both a 100%-upgrade cascade and independent always-E3 are reported because the cascade has already paid for Compact. The 100% like-only cascade is a static per-task assignment. The prior static logit fusion is remeasured on the same batches. Like guardrails are **at most +.001 like BCE and at most −.005 like AP** relative to calibrated always-E3 on the same cohort.

The exact-call tests rank each entire held-out cohort by predicted gain without using outcomes. Offline selection is replayed in timing, which includes Compact, gain scoring, rich-feature lookup, selective E3 execution, and score writeback. The oracle uses outcomes and is excluded from the measured latency frontier. Separately, the validation-locked paths apply thresholds live. The validation grid contains four target call rates and three learned paths. Under a 70% batch-p50 cap, the macro candidate minimizes macro BCE. The like-constrained candidate minimizes macro BCE among guardrail passers or minimizes like BCE if no candidate meets the guardrails.

### Randomized results

| E3 calls | Macro-ranked full E3 BCE | Random full E3 BCE | Full E3 oracle BCE | Macro-ranked like BCE | Macro-ranked batch p50 |
|---:|---:|---:|---:|---:|---:|
| 0% · Compact only | .36719 | — | — | .03898 | 1.85 ms |
| 5% | .36651 | .36680 | .35700 | .03844 | 4.24 ms |
| 10% | .36675 | .36636 | .35084 | .03839 | 4.59 ms |
| 20% | .36588 | .36552 | .34255 | .03741 | 5.77 ms |
| 40% | .36401 | .36366 | .33438 | .03618 | 8.09 ms |
| 100% · Compact-first cascade | .35880 | — | — | .03223 | 12.80 ms |
| 100% · Always E3 | .35880 | — | — | .03223 | 10.89 ms |

At 5%, the macro-ranked router saved **.00068 BCE** over Compact alone for **2.38 ms** more per 1,024, or about **.00029 BCE per added batch millisecond**. It beat random on macro BCE by **.00029** at the same call count, with paired 95% interval for learned minus random of **[−.00046, −.00013]**. At 10%, 20%, and 40%, the same ranker had worse macro BCE than random at each matched call count. At 20%, it recovered about **6.4%** of the same-budget full-score oracle gain.

No learned route through 40% cleared the randomized **.03323** like-BCE ceiling. At 20%, the like-ranked router used the same requests for both execution plans and reached **.03763** like BCE and **.06053** like AP. Its batch p50 was **5.60 ms** with true like-only execution and **5.99 ms** with full E3. Returning all three E3 scores lowered macro BCE from **.36674 to .36617** on those selections. At 100%, the static per-task choice met the like guardrails by using E3 for every like prediction, at **.36494 macro BCE and 12.99 ms**. Static logit fusion reached **.36019 macro BCE, .03467 like BCE, .07005 like AP, and 11.67 ms**. Calibrated always-E3 was cheaper and had lower macro and like BCE than either static combination.

The like-only oracle reached **.03306 like BCE at 5%** and **.03106 at 10%** on seed averages. It passed both randomized like guardrails in two of three seeds at those budgets and in all three at 20%. That headroom shows why the realized randomized results should be attributed to the tested gain predictor and operating points. The experiment does not establish that E3 upgrades have little conditional value.

### Standard and validation-locked results

On reused standard traffic, all learned routes at 5–40% passed both like guardrails in all three seeds. Macro-ranked full E3 beat random full replacement at every matched call count. At 40%, it reached **.41790 macro BCE at 7.61 ms**, compared with **.41768 at 10.64 ms** for calibrated always-E3.

The macro-optimal and like-constrained validation rules selected the same policies for all seeds, so report the macro path's timing once. The locked policy used E3 on **27.3%** of standard requests, reaching **.41816 macro BCE at 6.15 ms** and passing both like guardrails. On randomized traffic it upgraded **43.7%**, reached **.36369 macro BCE and .03602 like BCE**, and took **8.30 ms** versus **10.89 ms** for E3. Its realized randomized latency exceeded the 70% validation target, and the randomized like-BCE ceiling still failed.

The next controlled question is whether a better gain predictor can recover the randomized oracle headroom using cheap information. Keep E2 as a candidate fallback and compare it at matched latency when the selection signal justifies the extra work. All current evaluations reuse Exp009's cohorts.

The [frontier plot](results/compact_routing_frontier.png) shows the observed serving points. The [summary CSV](results/compact_routing_frontier.csv) includes per-budget incremental BCE saved per millisecond, like AP, p50 and p95, and oracle recovery. The [per-seed report](results/compact_routing_sweep.json) contains the validation sweep, guardrail checks, and paired user-cluster intervals. Router checkpoints are in `results/compact_router_checkpoints`.

## Phase 6 — Router overhead, upgrade precision, and direct Compact routing

This comparison uses the same calibrated Compact and E3 checkpoints, controller splits, and evaluation requests as the preceding sweep. A router predicts **three numbers per request**, one for click, like, and long view. Each number estimates how much BCE would be saved by using E3 for that task. During training, the target is the observed loss of calibrated Compact minus the observed loss of calibrated E3. At serving time the router estimates those gains from available inputs. For the full-score tables below, it averages the three predicted gains and ranks requests by that average. A like-ranked route uses only the predicted like gain to rank requests.

| Router | Gain head | What it sees when deciding |
|---|---|---|
| Linear 13 cascade | `13 → 3`, 42 parameters | Compact's three calibrated logits, two known-ID flags, and eight behavior summaries. Each predicted gain is a weighted sum of these inputs plus an intercept. |
| Tiny 5 cascade | `5 → 16 → 3`, 147 parameters | Compact's three calibrated logits and two known-ID flags. This matches the architecture and input types of Exp009's E1-first cascade. The weights are fitted for Compact. |
| Tiny 13 cascade | `13 → 16 → 3`, 275 parameters | The same inputs as Linear 13, with a 16-unit ReLU hidden layer. This lets the head use combinations of signals, such as how a particular output score and a sparse interaction history relate to the benefit of E3. |
| Direct Embedding 59 | `59 → 16 → 3`, 1,011 parameters | Eleven cheap context values, plus two frozen 16-value Compact embeddings and their 16 elementwise products. The cheap values are two known-ID flags, eight behavior summaries, and the fraction of the 40-event history window filled. |

The **three cascades run Compact first**. They can keep Compact's scores or run E3 and replace the selected scores. Tiny 5 relies on what Compact predicts and whether it recognizes the IDs. Tiny 13 also sees the same behavior summaries Compact read, including prior interaction counts and smoothed task rates for the user and video. **Tiny 5 versus Tiny 13** tests the extra inputs with the same MLP recipe. **Linear 13 versus Tiny 13** holds the inputs fixed and compares the linear fit with the nonlinear MLP and its training procedure.

The **direct router scores the request before running either expert network**. It looks up Compact's frozen vectors for the routing decision. It runs Compact only for requests assigned to Compact and runs E3 only for requests assigned to E3. Measured latency includes feature lookup, routing, dispatch, and putting the chosen logits back in request order. The random baseline uses a seeded ranking and the same call budget, then follows the Compact-first path with full E3 replacements.

The linear head uses ridge regression. The MLP heads fit signed task gains on the earlier controller-training split, with checkpoint selection based on validation gain capture. The held-out cohorts are used for evaluation. The expert checkpoints and calibration coefficients stay fixed across all rows.

For a full E3 upgrade, **beneficial precision** is the percentage of selected requests on which E3 lowers mean calibrated BCE across the three tasks. For a like-only upgrade, it is the percentage on which E3 lowers like BCE. Both count strictly positive changes. The report also tracks the average gain on helpful calls and loss on harmful calls. This distinguishes calling E3 on more helpful requests from obtaining a larger net gain. Random uses the same seeded selections as Phase 5.

Exact-call comparisons replay the 5%, 10%, 20%, and 40% cohort-wide selections, while CPU timing still includes live gain scoring and each path's actual expert calls. Separately, the live routes use each head's threshold chosen to target 20% calls on validation. The overhead benchmark excludes E3 and compares calibrated Compact alone with Compact plus feature assembly, gain prediction, and a cutoff. A prepared-input linear-head timing measures scoring and the cutoff alone.

### Overhead of the original Compact router

| CPU path, E3 excluded | Standard batch p50 | Randomized batch p50 | Randomized single-request p50 |
|---|---:|---:|---:|
| Calibrated Compact only | 1.48 ms | 2.53 ms | .284 ms |
| Compact plus Linear 13 decision | 1.73 ms | 3.00 ms | .370 ms |
| Compact plus Tiny 5 decision | 1.84 ms | 3.17 ms | .407 ms |
| Direct Embedding 59 decision before either expert | 1.44 ms | 2.57 ms | .217 ms |
| Linear 13 scoring and cutoff on prepared inputs | .166 ms | .143 ms | .053 ms |

Batch timings are per 1,024. Comparing the same benchmark workloads, the median seed's added Linear 13 p50 was **.25 ms standard, .47 ms randomized**, and **.083 ms per randomized single request**. This includes routing feature assembly, scoring, and the cutoff. Prepared-input timings include the score reduction and cutoff.

### Did the original router beat random on upgrade precision?

| E3 call rate, randomized | Linear 13 macro precision | Random full precision |
|---:|---:|---:|
| 5% | 61.0% | 54.9% |
| 10% | 54.7% | 54.9% |
| 20% | 54.9% | 55.1% |
| 40% | 55.2% | 55.2% |

The linear head separated helpful upgrades at 5%. At 20%, its hit rate was close to random, and its harmful full upgrades lost **.07306 macro BCE per harmful call** on average versus **.05773** for random. Its helpful upgrades also gained more per successful call. Net macro BCE still favored random (**.36552 vs. .36588**). For the distinct like-only objective at 20%, linear's precision was **63.9%** versus **60.1%** for random like-only. The net like BCE difference was only **.00007**.

### Randomized results at matched E3-call budgets

Each table repeats the **0% always-Compact** and **100% always-E3** serving references, measured in this same session. The E3-call budget in each heading applies to random and learned routing rows. The standalone references bracket the cost comparison, and the label-aware oracle remains the quality ceiling for a given call budget. A dash marks precision that is inapplicable to a standalone reference. Lower BCE and latency are better.

#### 5% randomized E3-call budget

| Full-score policy | Beneficial precision | Macro BCE | Like BCE | Batch p50 / 1,024 | Single-request p95 |
|---|---:|---:|---:|---:|---:|
| Calibrated always-Compact | — | .36719 | .03898 | 1.96 ms | 0.51 ms |
| Random | 54.9% | .36680 | .03870 | 4.82 ms | 1.20 ms |
| Linear 13 cascade | 61.0% | .36651 | .03844 | 4.99 ms | 0.82 ms |
| Tiny 5 cascade | 65.4% | .36580 | .03786 | 5.13 ms | 1.04 ms |
| Tiny 13 cascade | 73.9% | .36460 | .03741 | 5.35 ms | 0.90 ms |
| Direct Embedding 59 | 71.8% | .36427 | .03807 | 7.00 ms | 1.19 ms |
| Calibrated always-E3 | — | .35880 | .03223 | 11.90 ms | 1.52 ms |

#### 10% randomized E3-call budget

| Full-score policy | Beneficial precision | Macro BCE | Like BCE | Batch p50 / 1,024 | Single-request p95 |
|---|---:|---:|---:|---:|---:|
| Calibrated always-Compact | — | .36719 | .03898 | 1.96 ms | 0.51 ms |
| Random | 54.9% | .36636 | .03836 | 5.36 ms | 1.45 ms |
| Linear 13 cascade | 54.7% | .36675 | .03839 | 5.50 ms | 1.71 ms |
| Tiny 5 cascade | 63.3% | .36477 | .03694 | 5.87 ms | 1.84 ms |
| Tiny 13 cascade | 71.9% | .36250 | .03637 | 5.75 ms | 1.78 ms |
| Direct Embedding 59 | 70.3% | .36226 | .03733 | 7.59 ms | 1.54 ms |
| Calibrated always-E3 | — | .35880 | .03223 | 11.90 ms | 1.52 ms |

#### 20% randomized E3-call budget

| Full-score policy | Beneficial precision | Macro BCE | Like BCE | Batch p50 / 1,024 | Single-request p95 |
|---|---:|---:|---:|---:|---:|
| Calibrated always-Compact | — | .36719 | .03898 | 1.96 ms | 0.51 ms |
| Random | 55.1% | .36552 | .03770 | 6.71 ms | 1.71 ms |
| Linear 13 cascade | 54.9% | .36588 | .03741 | 6.39 ms | 1.82 ms |
| Tiny 5 cascade | 61.4% | .36326 | .03586 | 7.26 ms | 1.94 ms |
| Tiny 13 cascade | 68.7% | .36007 | .03505 | 7.05 ms | 1.90 ms |
| Direct Embedding 59 | 67.8% | .35973 | .03618 | 8.60 ms | 1.66 ms |
| Calibrated always-E3 | — | .35880 | .03223 | 11.90 ms | 1.52 ms |

#### 40% randomized E3-call budget

| Full-score policy | Beneficial precision | Macro BCE | Like BCE | Batch p50 / 1,024 | Single-request p95 |
|---|---:|---:|---:|---:|---:|
| Calibrated always-Compact | — | .36719 | .03898 | 1.96 ms | 0.51 ms |
| Random | 55.2% | .36366 | .03625 | 8.58 ms | 1.81 ms |
| Linear 13 cascade | 55.2% | .36401 | .03618 | 8.72 ms | 2.00 ms |
| Tiny 5 cascade | 58.4% | .36203 | .03491 | 9.07 ms | 1.99 ms |
| Tiny 13 cascade | 63.0% | .35822 | .03377 | 9.17 ms | 2.11 ms |
| Direct Embedding 59 | 62.7% | .35791 | .03477 | 10.43 ms | 1.70 ms |
| Calibrated always-E3 | — | .35880 | .03223 | 11.90 ms | 1.52 ms |

At 20%, all three new full-score policies beat random on randomized macro BCE with paired user-cluster intervals excluding zero. For Tiny 5 with the like-only objective at 20%, precision rose to **70.9%** versus **60.1%** for random like-only selection. Its **.03622** like BCE remained above the ceiling. At 40%, Tiny 13 and the direct router beat always-E3 on macro BCE at lower batch p50. Tiny 13 came closest to the **.03323** randomized like-BCE ceiling at **.03377**.

### 20% standard E3-call budget

| Full-score policy | Beneficial precision | Macro BCE | Like BCE | Batch p50 / 1,024 | Single-request p95 |
|---|---:|---:|---:|---:|---:|
| Calibrated always-Compact | — | .42003 | .06870 | 1.74 ms | 0.49 ms |
| Random | 52.2% | .41948 | .06854 | 5.65 ms | 1.60 ms |
| Linear 13 cascade | 52.7% | .41845 | .06745 | 5.73 ms | 1.84 ms |
| Tiny 5 cascade | 54.7% | .41883 | .06746 | 6.15 ms | 1.73 ms |
| Tiny 13 cascade | 55.8% | .41768 | .06647 | 5.82 ms | 1.78 ms |
| Direct Embedding 59 | 55.8% | .41733 | .06719 | 7.38 ms | 1.54 ms |
| Calibrated always-E3 | — | .41768 | .06848 | 10.38 ms | 1.55 ms |

Tiny 13 matched calibrated E3 to five decimal places on standard macro BCE and used about **56%** of its batch p50. The direct route recorded lower macro BCE than always-E3. Both passed the standard like guardrails.

Direct Embedding 59 was trained with **Compact as the cheap option and E3 as the expensive option**. Each request runs exactly one expert network, with the cheap feature and frozen-embedding lookup charged before dispatch. It had higher batch p50 than Tiny 13 at 20% randomized coverage, alongside lower batch-1 p95. With its live threshold chosen for 20% on validation, the direct route actually called E3 on **30.3%** of randomized requests and reached **.35850 macro BCE at 8.64 ms**. Its **.03516 like BCE** still missed the guardrail. These held-out cohorts were previously used in Exp009.

See the [router results CSV](results/compact_router_followup.csv), [overhead CSV](results/compact_router_overhead.csv), and [per-seed report](results/compact_router_followup.json) for all coverage points, p95s, and matched-random intervals. New gain-head checkpoints and hashes are recorded in the report under `compact_router_followup_checkpoints`.

## Phase 7 — Task-aware upgrade

Run calibrated Compact and the existing Tiny 13 head. Mark every task with **strictly positive predicted BCE gain**. If any task is marked, invoke E3 once and replace only the marked scores. For example, when E3 is predicted to help click and like while hurting long view, return E3's click and like scores and Compact's long-view score. The experts, calibrators, and router weights are reused.

| Policy | Which requests trigger E3 | Which scores come from E3 |
|---|---|---|
| Macro rank, full upgrade | Highest mean predicted gain | All three scores |
| Max rank, full upgrade | Highest positive gain for any task | All three scores |
| Task-aware replacement, full execution | Same requests as max rank | Only tasks with positive predicted gain. E3 still computes all three. |
| Task-aware replacement, selective execution | Same requests as max rank | Same marked tasks. Compute shared E3 history and trunk once, then run only the marked attention queries and prediction heads for each task. |

The capped diagnostic ranks by the maximum task gain and takes up to 5%, 10%, 20%, or 40% of requests. It uses positive predictions only. The macro control gets the same realized call count. The uncapped live rule calls E3 whenever any task is positive. Another live rule uses a maximum-gain cutoff set on chronological validation to target 20% calls, then replaces every positive task for each selected request. Test labels are used to score the resulting predictions.

The max-ranked full path isolates changes in **which requests** were selected. The two task-aware paths isolate the effects of replacing fewer scores and computing fewer outputs. Timing includes the shared trunk, per-task gathering, and merging. Both standalone references are measured in the same session.

### Matched budgets on randomized traffic

| Policy | E3 calls | Macro BCE | Like BCE | Like AP | CPU p50 / 1,024 | Seeds passing both like guardrails |
|---|---:|---:|---:|---:|---:|---:|
| Calibrated always-Compact | 0% | .36719 | .03898 | .05495 | 1.56 ms | 0/3 |
| Macro rank, full upgrade | 20% | .36007 | .03505 | .05719 | 5.26 ms | 0/3 |
| Max rank, full upgrade | 20% | .36087 | .03486 | .05837 | 4.99 ms | 0/3 |
| Task-aware replacement, full execution | 20% | .36107 | .03565 | .06014 | 5.24 ms | 0/3 |
| Task-aware replacement, selective execution | 20% | .36107 | .03565 | .06014 | 9.11 ms | 0/3 |
| Macro rank, full upgrade | 40% | .35822 | .03377 | .05732 | 6.88 ms | 0/3 |
| Max rank, full upgrade | 40% | .35824 | .03318 | .05746 | 6.89 ms | 2/3 |
| Task-aware replacement, full execution | 40% | .35845 | .03432 | .05974 | 7.05 ms | 0/3 |
| Task-aware replacement, selective execution | 40% | .35845 | .03432 | .05974 | 14.01 ms | 0/3 |
| Calibrated always-E3 | 100% | .35880 | .03223 | .05583 | 9.03 ms | 3/3 |

Quality averages seeds 42–44. Latency is the median of seed-level medians in this session. The like-BCE ceiling on randomized traffic is **.03323**, and the like-AP floor is **.05083**. At 40%, max-ranked full upgrades met both guardrails on the seed averages and in two individual seeds. Its macro BCE was close to the macro-ranked control. Task-aware replacement raised like AP but worsened like BCE on those same requests. Its macro BCE was also worse than both full-upgrade controls at every measured randomized budget through 40%, with paired user-cluster intervals excluding zero.

In **70.6%** of the 40%-budget E3 calls, the task-aware rule marked **all three tasks**. True selective execution matched the retained logits, and the original implementation took **14.01 ms vs. 7.05 ms** for running full E3 and retaining selected scores. It computed shared history and trunk once, then processed click, like, and long view in a loop. A request marked for two or three tasks appeared in two or three separate gathers and attention calls. Full E3 computes all three queries together.

#### Batch tasks that share the same request mask

The follow-up groups E3 requests by the seven possible nonempty task masks. It computes the shared trunk and history once across the E3 batch, then gathers rows for each mask once. For a two-task mask, one projection builds both queries and a batched attention operation computes both contexts. The router, selected requests, replacement masks, and calibration coefficients stay fixed. The paired reprofile compares the original per-task loop, task-mask batching, and full E3 with masked score replacement on identical raw request batches. All supported masks are checked against the corresponding full-E3 scores.

| Randomized policy at 40% E3 calls unless indicated | Macro BCE | Like BCE | Batch p50 / 1,024 | Single-request p95 |
|---|---:|---:|---:|---:|
| Calibrated always-Compact (0%) | .36719 | .03898 | 1.73 ms | .43 ms |
| One task at a time after the shared E3 trunk | .35845 | .03432 | 15.21 ms | 2.00 ms |
| Batch tasks by identical mask | .35845 | .03432 | 12.01 ms | 1.68 ms |
| Full E3, retain only marked scores | .35845 | .03432 | 7.52 ms | 1.60 ms |
| Calibrated always-E3 (100%) | .35880 | .03223 | 9.38 ms | 1.19 ms |

Task-mask batching cut the sequential implementation's randomized batch p50 by **21%** at 40% coverage and was faster in all three seeds. The maximum checked absolute logit difference was **1.1 × 10⁻⁶**. The table uses timings from the paired reprofile. The earlier 14.01 ms came from a separate session.

Full E3 with marked-score replacement had the lowest batch p50 among the three task-aware implementations at all tested budgets. At 40%, about **71%** of E3 calls still needed all three tasks. Grouping also adds gathers, separate kernels for different masks, and scattering. This benchmark measured their combined effect. See [paired timings at 5%, 10%, 20%, and 40%](results/grouped_task_execution.csv) and [per-seed verification](results/grouped_task_execution.json).

### The literal rule and standard traffic

| Randomized serving policy | E3 calls | Macro BCE | Like BCE | CPU p50 / 1,024 |
|---|---:|---:|---:|---:|
| Calibrated always-Compact | 0% | .36719 | .03898 | 1.56 ms |
| Task-aware, cutoff aimed at 20% on validation | 35.9% | .35916 | .03450 | 6.38 ms |
| Task-aware, any positive gain triggers the upgrade | 91.0% | .35791 | .03379 | 11.22 ms |
| Calibrated always-E3 | 100% | .35880 | .03223 | 9.03 ms |

The live rows above compute full E3 and keep only marked scores. The literal rule sent most randomized requests to E3. The cutoff aimed at 20% also exceeded its target under randomized exposure. Both missed the randomized like-BCE ceiling.

| Standard policy at 40% unless indicated | Macro BCE | Like BCE | CPU p50 / 1,024 |
|---|---:|---:|---:|
| Calibrated always-Compact (0%) | .42003 | .06870 | 1.55 ms |
| Macro rank, full upgrade | .41720 | .06629 | 6.94 ms |
| Max rank, full upgrade | .41747 | .06704 | 6.95 ms |
| Task-aware replacement, full execution | .41713 | .06605 | 7.22 ms |
| Calibrated always-E3 (100%) | .41768 | .06848 | 9.37 ms |

On standard traffic, task-aware replacement improved BCE over max-ranked full replacement at all four budgets with paired intervals excluding zero. Versus the existing macro-ranked full-upgrade policy, the standard differences were small and paired intervals included zero.

See [all coverage points and task selection rates](results/task_aware_upgrade.csv) and [per-seed results with paired intervals](results/task_aware_upgrade.json).

## Phase 8 — Independent per-task gain routers

This ablation asks whether giving click, like, and long view their own hidden layers improves the router's estimate of each task's upgrade gain. The gain target remains calibrated Compact BCE minus calibrated E3 BCE for the relevant task and request. Compact, E3, the calibrators, and the 13 router inputs stay fixed.

| Router | Architecture | Parameters | Training objective |
|---|---|---:|---|
| Shared Tiny 13 | `13 → 16 → 3` | 275 | Existing fitted head. All three tasks share a hidden layer. |
| Independent Tiny 13 | Three `13 → 16 → 1` MLPs | 723 | Fit each model on the same requests. Each model trains only against the signed gain for its own task. |
| Wider shared control | `13 → 42 → 3` | 717 | All three tasks still share a hidden layer, with a parameter count within 1% of the independent model total. |

Each gain target is standardized during training, as in the existing Tiny 13 recipe. This puts the tasks on similar scales in the shared objective. Likes can still be difficult to learn because positive outcomes are sparse, and all tasks with an output from a shared head update its hidden layer. The independently trained like head receives gradients only from like gain. No resampling or changes to the loss are used in this ablation.

All new models use the same chronological controller-training and controller-validation partitions, optimizer, epoch cap, and validation gain-capture rule. At **20% and 40%** E3-call budgets, rank requests by the largest positive predicted task gain. Then compare **full E3 replacement** with **replacing only positive-gain tasks on the exact same requests**. Both policies always execute all three E3 outputs once on each selected request. Comparison across routers uses the same call count and can choose different requests. A quality-only diagnostic also holds the shared Tiny 13 call requests fixed across the three replacement heads.

The controller-training set contains **3,227 positive likes out of 177,270 requests** (1.82%), versus **79,107 clicks** and **55,674 long views**. The reused randomized cohort contains **283 positive likes out of 60,000** (0.47%). Each seed trains against its own expert gains using those same request labels.

### Randomized comparison at 20% E3 calls

| Router | E3 scores returned | Macro BCE | Like BCE | Like AP | CPU p50 / 1,024 | Single-request p95 | Like guardrails |
|---|---|---:|---:|---:|---:|---:|---:|
| Calibrated always-Compact | — (0% E3) | .36719 | .03898 | .05495 | 1.50 ms | .44 ms | 0/3 |
| Shared Tiny 13 | All | .36087 | .03486 | .05837 | 4.94 ms | 1.50 ms | 0/3 |
| Shared Tiny 13 | Positive tasks | .36107 | .03565 | .06014 | 5.46 ms | 1.54 ms | 0/3 |
| Independent Tiny 13 | All | .36065 | .03541 | .05926 | 5.39 ms | 1.69 ms | 0/3 |
| Independent Tiny 13 | Positive tasks | .36085 | .03612 | .05854 | 5.17 ms | 1.74 ms | 0/3 |
| Wider shared | All | .35965 | .03516 | .05408 | 5.19 ms | 1.54 ms | 0/3 |
| Wider shared | Positive tasks | .35986 | .03573 | .05664 | 5.08 ms | 1.58 ms | 0/3 |
| Calibrated always-E3 | All (100% E3) | .35880 | .03223 | .05583 | 8.82 ms | 1.28 ms | 3/3 |

### Randomized comparison at 40% E3 calls

| Router | E3 scores returned | Macro BCE | Like BCE | Like AP | CPU p50 / 1,024 | Single-request p95 | Like guardrails |
|---|---|---:|---:|---:|---:|---:|---:|
| Calibrated always-Compact | — (0% E3) | .36719 | .03898 | .05495 | 1.50 ms | .44 ms | 0/3 |
| Shared Tiny 13 | All | .35824 | .03318 | .05746 | 6.89 ms | 1.73 ms | 2/3 |
| Shared Tiny 13 | Positive tasks | .35845 | .03432 | .05974 | 7.00 ms | 1.70 ms | 0/3 |
| Independent Tiny 13 | All | .35825 | .03372 | .05685 | 6.77 ms | 1.83 ms | 1/3 |
| Independent Tiny 13 | Positive tasks | .35843 | .03470 | .05793 | 7.06 ms | 1.83 ms | 0/3 |
| Wider shared | All | .35729 | .03333 | .05900 | 6.70 ms | 1.73 ms | 2/3 |
| Wider shared | Positive tasks | .35747 | .03426 | .05822 | 7.00 ms | 1.74 ms | 0/3 |
| Calibrated always-E3 | All (100% E3) | .35880 | .03223 | .05583 | 8.82 ms | 1.28 ms | 3/3 |

Quality metrics are seed means. Timings are medians of the three seed-level percentiles. Guardrail counts require both like BCE and AP to pass against calibrated E3 within the seed. On the mean, randomized like BCE must be at most **.03323** and like AP at least **.05083**. Wider shared with full replacement improved macro BCE on the reused cohort and missed the mean like-BCE ceiling by about **.00010**.

Independence improved the randomized like-gain **rank correlation from .230 to .290**, and the fraction of positive like-gain predictions that genuinely lowered like BCE rose from **67.2% to 70.9%**. The independently trained like head's top 20% still averaged **.01820 actual like-BCE gain per selected request**, versus **.01956** for the original shared head and **.02018** for the wider shared control. The independent head's positive gain predictions were more often correct, while its highest-ranked calls saved less loss.

On randomized traffic, selective replacement worsened macro BCE compared with full replacement on identical requests for **all three architectures at both budgets**. The paired user-cluster intervals exclude zero in all six comparisons. At 40%, applying all replacement rules to the original shared router's request list also gave the best macro BCE to the original shared replacement head. On standard traffic, selective replacement improved over full replacement on the same requests for all three architectures at both budgets. At 40%, the independently routed selective path reached **.41681 macro BCE at 7.58 ms** and the wider shared selective path **.41669 at 7.57 ms**, alongside calibrated Compact at **.42003 and 1.74 ms** and calibrated E3 at **.41768 and 9.46 ms** in that session. All three routed variants passed both standard like guardrails for selective replacement at 40%.

The capacity control gives us a stronger explanation for macro BCE than task independence on these cohorts. Independence improved like-gain sign prediction, while its serving policy fell short of the shared heads on randomized like BCE. The [results CSV](results/independent_task_routers.csv) includes both cohorts and fixed-request controls. The [per-seed report](results/independent_task_routers.json) includes per-task rank correlations, gain calibration by score decile, numbers of positive outcomes, precision and realized gain, timing, paired intervals, and checkpoint hashes. The learned weights are under `results/independent_router_checkpoints`.

## Phase 9 — Task-wise assignment and controlled heterogeneity

Compare matching-size pools first. Treat the current expert pairs as realistic comparisons that change several attributes together. Add controlled variants to isolate each source of diversity.

| Expert pool | Main comparison |
|---|---|
| E3 + independently initialized E3 replica | Same architecture, features, objective, and training data. Estimates the gains available from seed diversity. |
| E2 + E3 | Shared behavioral inputs, pooled history vs attention. Tests architecture diversity among richer generalists. |
| Product E1 + E3 | ID embeddings vs rich behavior. Tests a larger difference in both feature requirements and cost. |
| Product E1 + E2 + E3 | Tests whether allowing E2 improves over the two-expert adaptive baseline. Report how often E2 contributes distinct task scores. |
| Compact multitask expert + E2 or E3 | Retain compact click and long-view scores and train a like-gain head for each candidate. Compare against whole-request upgrades on the same selections and against always-E3 at a common latency target. |
| Product E1 + E3 + like specialist | Compare the specialist slot against the compact multitask model's like score and against the three-generalist pool at the same latency budget. |

For the intermediate-expert comparison, keep the summary model as the cheap behavioral endpoint. An intermediate step can add short, pooled event history with the same causal cutoffs. Use E2 and E3 as the richer references. For a higher-capacity attention candidate, first increase history or encoder capacity one at a time under the same training split. Test its incremental complementarity before adding it to the live action set. Keep always-E3 as the cost and quality reference even if the candidate costs more per call.

The next like-specialist comparison can use a pooled-history feature view with a matched multitask control. Compare standalone like BCE and AP, then measure errors relative to E3 and the extra oracle gain. Train and test the gate on separate chronological splits. The summary specialist's worse standalone BCE and better relative oracle headroom make both checks necessary.

Fit lightweight per-task loss-difference heads using the same frozen, pre-expert features for each direct pool. The existing 59-feature product-E1 view is a strong starting point. Use one selection rule across pools and include feature lookup and router cost in all timings. Compare whole-request routing, a fixed validation-selected expert for each task, and learned task-wise assignment. Construct the final three scores by selecting one expert's score per task. If testing weighted averaging, charge the measured cost of every expert the combination invokes and use a validation-tuned static blend as a reference.

For task-wise dispatch, group by requested task subset per expert and reuse features within the request. For example, if click and long view come from E3, acquire its rich inputs and execute its shared trunk once. E2 and E3 can share feature assembly and still require two separately trained encoders. Track distinct experts invoked, task masks, upgraded sub-batch sizes, and the cost of grouping and scattering scores. Use a measured execution-plan cost table as a routing proxy and measure actual end-to-end latency for the final policies.

## Success metrics and evidence

- Compare macro BCE and each task's BCE at common measured CPU batch-p50 budgets of **70% and 100% of always-E3** where the policies can reach them. A frontier improvement means matching E3's quality at lower latency, or lowering macro BCE at E3's latency, while meeting the task guardrails. Report batch-1 and batch-1,024 p50 and p95. Measure always-E3 in the same benchmark session. Also report BCE saved per millisecond against a shared reference.
- Keep the like guardrails of **at most +.001 BCE** and **at most −.005 AP** versus always-E3. Report click and long-view BCE and AP so gains from one task are visible alongside trade-offs on the others.
- Compute a label-aware oracle at each policy's matched **modeled execution budget**, with the same feasible assignments and cost accounting. Report absolute BCE gain and percentage of oracle gain recovered. The oracle percentages have different denominators for different expert pools. The actual serving frontier is based on measured policy timings.
- Measure usable heterogeneity through per-task loss differences against E3, the frequency and size of useful expert substitutions, overlap in requests where experts help, and the added oracle gain from allowing mixed assignments. Parameter count, average BCE, and standalone latency describe the pool. They do not establish complementarity on their own.
- Tune on chronological validation and lock budgets and router settings before evaluation. Use these reused cohorts to keep comparisons aligned with Exp009. Confirm the chosen policy on a later independent period when available. Report paired user-cluster intervals over the same requests and the three seeds.

## Reproduce Exp010

Run from the workspace root. It uses the existing model bundle, Exp002 aligned split, Exp003–007 cohort definitions, and Exp009's saved reference metrics. Results contain aggregate metrics and the randomized cohort fingerprint.

```powershell
$data = 'C:\Users\agraw\projects\embeddings\expertscaling\data\KuaiRand-Pure\data'
$exp = 'outputs/exp010_expert_heterogeneity'
python -B -u "$exp/oracle_diagnostic.py" --outputs outputs `
  --early "$data/log_standard_4_08_to_4_21_pure.csv" `
  --standard "$data/log_standard_4_22_to_5_08_pure.csv" `
  --random "$data/log_random_4_22_to_5_08_pure.csv" `
  --output "$exp/results/oracle_diagnostic.json"
python -B -u "$exp/like_only_fallback.py" --outputs outputs `
  --early "$data/log_standard_4_08_to_4_21_pure.csv" `
  --standard "$data/log_standard_4_22_to_5_08_pure.csv" `
  --random "$data/log_random_4_22_to_5_08_pure.csv" `
  --output "$exp/results/like_only_fallback.json"
python -B -u "$exp/summary_expert.py" --outputs outputs `
  --early "$data/log_standard_4_08_to_4_21_pure.csv" `
  --standard "$data/log_standard_4_22_to_5_08_pure.csv" `
  --random "$data/log_random_4_22_to_5_08_pure.csv" `
  --output "$exp/results/summary_expert.json"
python -B -u "$exp/compact_e3_fusion.py" --outputs outputs `
  --early "$data/log_standard_4_08_to_4_21_pure.csv" `
  --standard "$data/log_standard_4_22_to_5_08_pure.csv" `
  --random "$data/log_random_4_22_to_5_08_pure.csv" `
  --output "$exp/results/compact_e3_fusion.json"
python -B -u "$exp/compact_routing_sweep.py" --outputs outputs `
  --early "$data/log_standard_4_08_to_4_21_pure.csv" `
  --standard "$data/log_standard_4_22_to_5_08_pure.csv" `
  --random "$data/log_random_4_22_to_5_08_pure.csv" `
  --output "$exp/results/compact_routing_sweep.json"
python -B "$exp/plot_compact_sweep.py" "$exp/results/compact_routing_sweep.json"
python -B -u "$exp/compact_router_followup.py" --outputs outputs `
  --early "$data/log_standard_4_08_to_4_21_pure.csv" `
  --standard "$data/log_standard_4_22_to_5_08_pure.csv" `
  --random "$data/log_random_4_22_to_5_08_pure.csv" `
  --output "$exp/results/compact_router_followup.json"
python -B "$exp/summarize_compact_routers.py" "$exp/results/compact_router_followup.json"
python -B -u "$exp/task_aware_upgrade.py" --outputs outputs `
  --early "$data/log_standard_4_08_to_4_21_pure.csv" `
  --standard "$data/log_standard_4_22_to_5_08_pure.csv" `
  --random "$data/log_random_4_22_to_5_08_pure.csv" `
  --output "$exp/results/task_aware_upgrade.json"
python -B "$exp/summarize_task_aware.py" "$exp/results/task_aware_upgrade.json"
python -B -u "$exp/profile_grouped_task_execution.py" --outputs outputs `
  --early "$data/log_standard_4_08_to_4_21_pure.csv" `
  --standard "$data/log_standard_4_22_to_5_08_pure.csv" `
  --random "$data/log_random_4_22_to_5_08_pure.csv" `
  --output "$exp/results/grouped_task_execution.json"
python -B -u "$exp/independent_task_routers.py" --outputs outputs `
  --early "$data/log_standard_4_08_to_4_21_pure.csv" `
  --standard "$data/log_standard_4_22_to_5_08_pure.csv" `
  --random "$data/log_random_4_22_to_5_08_pure.csv" `
  --output "$exp/results/independent_task_routers.json"
```
