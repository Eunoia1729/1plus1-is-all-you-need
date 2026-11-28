# Research log

Format: Observation -> Hypothesis -> Test -> Result -> Next. Setup unless noted: d=128, 4 heads, dff=4d, batch 256, AdamW (lr 1e-3, wd 1e-4), 1 epoch, eval on the 30k held-out set.

## 2026-10-18: Eval loss outlier at L=10, and the learning-rate schedule

**Observation.** In the fixed-C sweep (C=1e13, d=128, L=1..14, samples = C/(6N)/12), L=10 had eval loss 1.966 while L=11..14 sat at about 1.717. Its epoch-average *train* loss (1.885) was in line with its neighbors (1.856 to 1.904).

**Hypothesis.** Not a learning-rate spike specific to L=10 (that would hit L>10 too). Instead, constant-LR training leaves the final weights at a noisy point, so the last eval is a random draw.

**Test.** L=10, 70,642 samples (275 steps), eval every 10 steps, 6 init/shuffle seeds, constant LR. Script: `lr_test.py`.

**Result.** Confirmed. Final loss across 6 seeds is 1.69 to 1.73 (about 1.72). 4 of 9 constant-LR runs (L=10 and L=11) had a 0.2 to 0.3 jump in eval loss somewhere in the last 100 steps (e.g. 1.713 ... 1.990 ... 1.728). The 1.966 was an unlucky final eval. Seed 42 did not reproduce 1.966 exactly (got 1.728, with a spike to 1.990 at another step): GPU runs are not bit-repeatable.

**Next.** Use a schedule so the end state is stable; compare against the constant-LR baseline.

### Why the last few batches can change a run's final loss

Concept note, written to explain the result above. The evidence is ours; the mechanism is the standard explanation and our runs did not isolate each piece of it.

- **Training doesn't settle on a point at a constant LR.** Every step moves the weights by about `lr` in a direction computed from one batch of 256 examples. That batch is a noisy sample, so the weights keep jittering around a good region instead of converging. The jitter size scales with the LR (and with how noisy the batch gradients are).
- **The reported number is one snapshot of that jitter.** "Final eval loss" is the loss of whatever weights the last few updates produced. In a constant-LR run, those weights can be a lucky or an unlucky draw: our eval loss moved by 0.2 to 0.3 within the last 100 steps in about half of the constant-LR runs, then came back within tens of steps. A run that happens to end on a bad draw records a bad number even though the model is usually fine.
- **Adam can amplify a bad batch.** Adam divides each step by a running estimate of the gradient size (the second moment). That estimate lags. After a stretch of small gradients, one unusually large gradient is divided by a stale, too-small estimate, so the step is much bigger than intended. That throws the weights off, and it takes a while to recover. Few steps remain in short runs, so a late kick can still be visible at the end.
- **Gradient clipping caps the kick.** Clipping the global gradient norm to 1.0 limits how big any single update can be, so a rare large gradient can't throw the weights far. Consistent with this, clip-only had 0/6 spiky runs against 3/6 for the baseline.
- **LR decay shrinks the jitter.** Decaying the LR toward the end makes the final steps small, so the weights settle (similar in effect to averaging many nearby points). This explains the lower, steadier final loss with the cosine schedule (about 0.08 lower in the first test).
- **Why it matters for scaling-law plots.** At constant LR, a single run's final eval loss has noise of up to 0.3, larger than the differences between model sizes we want to measure. Compare runs only with a decayed LR, clipping on, the last few evals averaged, and several seeds per point.
- **Checks.** The first test showed the jumps directly (eval every 10 steps). The ablation separates clipping from decay. To confirm the Adam-lag part specifically, log the gradient norm and the update size on the steps just before a spike; we haven't done this.

## 2026-10-18: Warmup + cosine decay + gradient clipping

**Change.** Replace `optax.adamw(1e-3)` with
`chain(clip_by_global_norm(1.0), adamw(warmup_cosine_decay_schedule(0 -> 1e-3 over 5% of steps, cosine to 1e-4 at the last step)))`. Schedule length is set from each run's own step count.

**Result (L=10, 4 seeds).** Final eval loss 1.609 / 1.651 / 1.637 / 1.641, against about 1.72 constant-LR. About 0.08 lower, no spikes, loss falls steadily to the end.

**Caveat.** The three changes were made together, so this alone doesn't say which one helps. See the ablation below.

## 2026-10-18: Ablation of warmup / decay / clipping (6 seeds per arm)

Spiky = last-10-eval range > 0.15. Script: `ablate.py`.

| Arm | Final mean ± sd | Worst final | Spiky runs |
|---|---|---|---|
| baseline (const LR) | 1.790 ± 0.158 | 2.137 | 3/6 |
| clip only | 1.663 ± 0.049 | 1.754 | 0/6 |
| warmup only | 1.726 ± 0.027 | 1.765 | 2/6 |
| decay only | 1.684 ± 0.038 | 1.731 | 0/6 |
| warmup + decay | 1.708 ± 0.013 | 1.728 | 1/6 |
| warmup + decay + clip | **1.628 ± 0.007** | 1.639 | 1/6 |

**Result.** Each arm, ranked by mean final loss (lower is better): all three (1.628), clip only (1.663), decay only (1.684), warmup + decay (1.708), warmup only (1.726), baseline (1.790).

- **Clipping** removes the big outliers: baseline's worst run (2.137) disappears, and the std drops from 0.158 to 0.049. Mean loss falls by about 0.13.
- **Decay** lowers the mean by about 0.11 with no spiky runs, and keeps the weights from ending on a noisy draw.
- **Warmup** alone helps least (mean -0.06, still 2/6 spiky; the largest swing seen in any run was 0.917). On top of decay it did not help (1.708 vs 1.684 for decay only); the gap is within noise at n=6, so there is no evidence that warmup matters at this size. Not tested: decay + clip without warmup.
- **Clip and decay add up.** All three together are the best and by far the most reproducible: final loss 1.620 to 1.639 across 6 seeds (std 0.007). The one "spiky" run in that arm swung by 0.2 mid-window but recovered; its final loss was unaffected.
- **Conclusion.** Use decay + clipping (keep the short warmup, it costs nothing). This confirms that the late instability is a gradient-spike problem (clipping) plus end-of-run noise (decay), both needed.
- **Caveats.** 6 seeds, one configuration (L=10, 275 steps). Differences of about 0.02 are within noise. GPU runs aren't bit-repeatable, so reruns can shift individual numbers.

**Observation.** The baseline's seed 2 gave a final 2.137 here but 1.727 in the earlier test with the same seed. Seeds don't pin down a run on GPU, so per-seed numbers vary between repeats. Judge by distributions over several seeds, not single runs.

## 2026-10-18: Ruled out: "the 1.717 plateau is a per-position-marginal predictor"

**Observation.** L=11..14 all landed at about 1.717 (within 0.005).

**Hypothesis.** They all learned only each position's token frequencies, with no arithmetic.

**Test.** Compute the loss of the best per-position-marginal predictor on `Y_eval`.

**Result.** 1.946, not 1.717. The hypothesis is wrong. The models do better than marginals, so they learned some structure from the prompt (format, answer length, possibly leading digits). Which structure is unknown.

**Next.** Break the eval loss down per position (and add answer-only loss and exact-match accuracy) to see what is learned.

## 2026-10-18: Correction: irreducible loss is 1.056, not 1.15

The notebook's loss covers 11 predicted positions and never predicts the first character. The sequence is uniform over (i, j) in 0..999, and the answer and padding are determined by (i, j), so the total entropy is 2·ln(1000) = 13.82 nats. The first character carries 2.20 of that, leaving 11.61 over 11 positions: **1.056**. My earlier estimate of 1.15 assumed 6 random digits instead of about 5.

Reading eval losses: a solved model should sit near 1.056; answer-only loss is about (full - 1.056) · 11 / 4 (assuming about 4 answer tokens). Earlier conversion tables that used 1.15 are off by about 0.1.

## 2026-10-18: Full-data sweep (all 970k samples for every N) is jagged

**Observation.** With the full training set per model (d=128 fixed, L=1..14, constant LR, one seed each), eval loss zigzags between 1.07 and 1.44 and climbs for the deepest models (L=12..14: 1.09 -> 1.44).

**Hypothesis.** Bimodal outcomes: 1.073, 1.074, 1.075 and 1.089 are within 0.02 of the 1.056 floor (essentially solved), and 1.13 to 1.44 are stuck or degraded. Which side a run lands on depends on seed and training stability, which is worst for deep models at constant LR. Not a plotting bug.

**Test / next.** Rerun with the schedule + clipping and 3 or more seeds per size; scale d and L together; log answer-only loss and exact-match accuracy. Note this sweep is not IsoFLOP (compute grows with N), so it can't give a Chinchilla fit by itself.

## 2026-10-18: Is lr=1e-3 too high for deep models? (LR x depth sweep)

**Hypothesis.** The deep models' instability at constant LR 1e-3 means 1e-3 is too high for L around 10 to 14. Prediction: at constant LR, deep models do better at 3e-4 than 1e-3 (and spike more at 1e-3), while L=2 does as well or better at 1e-3.

**Test.** d=128; L in {2, 6, 10, 14}; peak LR in {3e-4, 1e-3, 3e-3}; constant LR vs warmup + cosine (to 10% of peak) + clip 1.0; 3 seeds; 250k samples (976 steps); eval every 50 steps. Metric: mean of the last 3 evals. "Jumps" = runs with an upward eval jump > 0.15 between consecutive evals. Script: `lr_depth.py`.

**Result: constant LR** (mean ± sd over 3 seeds, [runs with jumps]):

| L | 3e-4 | 1e-3 | 3e-3 |
|---|---|---|---|
| 2 | 1.506 ± 0.053 [0] | 1.522 ± 0.007 [0] | 1.605 ± 0.063 [0] |
| 6 | 1.519 ± 0.044 [0] | 1.531 ± 0.010 [1] | 1.647 ± 0.033 [0] |
| 10 | **1.513 ± 0.008** [0] | 1.558 ± 0.017 [1] | 1.721 ± 0.056 [2] |
| 14 | 1.517 ± 0.014 [1] | 1.542 ± 0.018 [0] | 1.666 ± 0.035 [0] |

**Result: warmup + cosine + clip:**

| L | 3e-4 | 1e-3 | 3e-3 |
|---|---|---|---|
| 2 | 1.586 ± 0.028 | 1.515 ± 0.004 | **1.511 ± 0.059** |
| 6 | 1.524 ± 0.004 | **1.486 ± 0.014** | 1.487 ± 0.020 |
| 10 | 1.519 ± 0.005 | **1.487 ± 0.007** | 1.495 ± 0.006 |
| 14 | 1.503 ± 0.008 | **1.472 ± 0.012** | 1.503 ± 0.002 |

**Conclusions.**
- **Constant LR: partly confirmed.** 1e-3 is clearly worse than 3e-4 at L=10 (+0.045, about 3x the seed spread) and marginally at L=14 (+0.025). At L=2 and 6 the gap is within noise. 3e-3 is worst at every depth, and worst at L=10. So higher LR hurts deeper models more, but 1e-3 is only mildly too high.
- **With the schedule + clipping, 1e-3 is not too high.** It's the best LR at L=6, 10 and 14. The depth trend is still there, but small: the penalty for 3e-3 over 1e-3 grows with depth (-0.004, +0.001, +0.008, +0.031 for L=2, 6, 10, 14), and the penalty for 3e-4 shrinks (+0.071, +0.038, +0.032, +0.031). The best LR drifts down with depth by less than a factor of 3 over this range.
- **Practical.** With warmup + cosine + clip, a single peak LR of 1e-3 is fine for L=2..14 at d=128. The constant-LR problems were mostly fixed by the schedule, not by lowering the LR.
- **Spikes.** Jump counts are too sparse (0 to 2 of 3) to show a depth trend. Eval every 50 steps misses short spikes that the 10-step evals caught earlier, so these counts undercount.

**Caveats.** 3 seeds; 976 steps; no run solved the task (best 1.47 against the 1.056 floor), so this is the early-learning regime and the best LR may differ for long runs. One width (d=128) only.

**Next.** Re-check the best LR at the full-data length for the largest and smallest models before the scaling sweep. Optional: test 1/sqrt(L) branch scaling to see if the small depth drift disappears.

## 2026-10-19: Dense Chinchilla IsoFLOP curves

**Result (corrected after review, see below).** `docs/chinchilla_dense.png`. Four budgets have interior minima. Point estimate N_opt ∝ C^0.44, T_opt ∝ C^0.56, but the **uncertainty is large: seed bootstrap 90% interval 0.29 to 0.55**; mean instead of median gives 0.30; dropping 1e13 gives 0.37. Consistent with 0.5, not a precise measurement. Optimal tokens per parameter is in the thousands (order of magnitude robust; the exact range is not). Superseded by the tighter rerun below if it lands.

| C (FLOPs) | N_opt | T_opt (tokens) | T/N | Reducible loss at optimum |
|---|---|---|---|---|
| 3e11 | 5.2k | 9.6M | 1,838 | 0.088 |
| 1e12 | 9.1k | 18M | 1,992 | 0.0083 |
| 3e12 | 12k | 41M | 3,370 | 0.0037 |
| 1e13 | 26k | 64M | 2,438 | 0.0012 |

**Setup.**
- Model: the notebook's `TransformerModel`, unchanged (4 heads, dff = 4d, tied embeddings, sinusoidal positions).
- Family: L >= 2 shapes (d, L) = (8,2) (8,3) (12,2) (16,2) (24,2) (32,2) (40,2) (48,2) (64,2) (80,2) (80,3) (96,4) (128,4) (160,5) (192,6) (256,6) (256,8).
- Accounting: N = 12·L·d², T = steps · 256 · 11 (11 positions processed per example), C = 6·N·T. This undercounts true training FLOPs by up to 35% at d = 8 (attention and unembedding terms); effect on the exponent about ±0.01.
- Training: AdamW (wd 1e-4), batch 256, linear warmup for 5% of steps, cosine decay to 10% of peak, gradient clipping at norm 1.0. Peak LR chosen per (C, N) from only 2 to 3 candidates spaced 3x apart (best median over 3 seeds); the winner was usually an end of the grid, so the optimum was often not bracketed (lowest-always vs highest-always rules give exponents 0.41 vs 0.52). Typical winners: 1e-2 to 3e-2 for d <= 32, 3e-3 to 1e-2 for d = 40 to 96, 1e-3 to 3e-3 for d = 128 to 192, 3e-4 to 1e-3 for d = 256.
- Data: the notebook's 970k/30k split; up to 16 epochs for the tiny models.
- Evaluation: full 30k eval loss; median of 3 seeds per point (bars = min to max); exact eval floor 1.05569 (`floor.py`).
- Fit (Chinchilla approach 2): parabola of log(loss - floor) against log N, on at most 5 points around each minimum, kept only if the minimum is interior.

**How it got there (observations along the way).**
1. **Saturation.** From about 1e13 FLOPs up, every model that fits within a few epochs solves the task (loss at the floor, ~99% accuracy). Those budgets only have right arms. Dropped 1e14 and 3e14; the useful range is about 3e10 to 1e13.
2. **Depth matters more than N at this scale.** One-layer models are much worse than two-layer models of similar or smaller size (e.g. at 3e12: 28k one-layer 1.21 (median) vs 38k two-layer 1.067). Mixing L=1 and L=2 shapes made the curves zigzag. Restricting the family to L >= 2 fixed it.
3. **Plotting reducible loss on a log scale** turns the flat floor near 1.056 into a visible minimum.
4. **The best LR falls with width.** Smallest models: 1e-2 to 3e-2; d = 256: about 3e-4. One fixed LR would bias the curve.
5. **Multi-epoch is safe here.** Runs past 4 epochs: near-floor runs have eval minus end-of-training batch loss of at most +0.0006; the worst gap is +0.024, in a run that got stuck (not memorization). Note the train side is a noisy batch average, not a full train-set eval.
6. **Bimodal runs.** Near each transition, seeds either solve the task or stay stuck. That makes the large bars; the median is more robust than the mean.

**Caveats.**
- Only 4 budgets (1.5 decades). 1e13 sits almost at the floor (reducible 0.0012); its left arm rises less than the seed noise, and the fitted vertex (26k) isn't at the observed minimum (38k). The exponent leans on this budget.
- 3e10 has its minimum at the smallest model. 1e11's median minimum is interior (N = 2.3k) but its fitted vertex falls outside the fit range, so it was excluded (interior in 57% of bootstrap resamples). d = 8 with 4 heads is already degenerate (d_k = 2).
- Chinchilla approach 3 (parametric L = E + A/N^α + B/T^β) does not fit this task: E fixed gives N_opt ∝ C^0.17; with E free, E hits the fit's lower bound (0.5), i.e. no sensible solution. Approach 2 is the trusted result.
- The L >= 2 family was chosen after seeing L = 1 zigzag; including L = 1 gives an exponent of 0.71. Depth also isn't fixed within the family (L = 2, 3, 4 interleaved).
- Optima use up to ~6 epochs (Chinchilla assumes unique tokens). 96.7% of eval problems have their mirrored pair (b+a) in train; not fixed (train-eval gap ~0, so likely harmless for these curves).
- "Thousands of tokens per parameter vs ~20 for Chinchilla" is not like-for-like: about half the tokens per example (answer and padding) carry no information, and data is reused.
- Review (subagent, 2026-10-19) verified as correct: the floor derivation and code, eval/answer losses, the answer mask, exact match (equivalent to greedy decoding), schedule length, reshuffling and seeds.

**No implementation changes.** The model, data and loss code were run verbatim from the notebook. The differences from the notebook are training settings only (schedule + clipping, per-run seeds, per-size LR, multi-epoch reshuffling) and a faster `lax.scan` loop (same math). Nothing in the transformer was found broken.

## 2026-10-19: Tighter IsoFLOP rerun (after review)

**Changes vs the first sweep** (all training/analysis settings; model, data and loss still the notebook's): depth fixed at L = 2, width d = 8..80 varies; exact parameter count and exact training FLOPs (attention + unembedding included); at most 4 epochs; 4 peak LRs spaced 2x per point, extended if the best is at an edge (no chosen LR ended at an edge); LR chosen on seeds 0-2, then seeds 3-4 added (5 seeds per point); 6 budgets 1e11..5e12. Figure: `docs/chinchilla_dense_v2.png`.

**Repetition test** (`rep_test.py`, same config and compute, full vs half data, median of 3 seeds): d=20 @1e12 (1.5 -> 2.9 epochs) 1.0756 vs 1.0832; d=24 @2e12 (2.1 -> 4.1) 1.0624 vs 1.0645; d=32 @5e12 (3.0 -> 5.9) 1.0588 vs 1.0582. All differences within seed noise, no consistent penalty up to ~6 epochs. Supports the 4-epoch cap (only large effects can be ruled out with 3 seeds).

**Result.**

| C | N_opt | T_opt | T/N | epochs at opt | reducible loss |
|---|---|---|---|---|---|
| 1e11 | 3.6k | 4.6M | 1,295 | 0.44 | 0.34 |
| 2e11 | 3.9k | 8.6M | 2,231 | 0.81 | 0.14 |
| 5e11 | 8.9k | 9.4M | 1,063 | 0.88 | 0.045 |
| 1e12 | 9.6k | 17M | 1,808 | 1.63 | 0.020 |
| 2e12 | 12k | 27M | 2,181 | 2.53 | 0.0083 |
| 5e12 | no interior minimum (flat at the floor) | | | | |

- Median-based: **N_opt ∝ C^0.45**. Robust to fit details: window 3/5/7 gives 0.50/0.45/0.48, raw-loss parabola 0.46, matmul-only N 0.47, dropping any one budget 0.41 to 0.49.
- Seed bootstrap (with LR re-selection): median 0.55, **90% interval 0.36 to 0.73**.
- **But mean-based gives 0.16** (fresh seeds 3-4 only: 0.18).

**Why mean and median disagree.** Runs are bimodal (solve vs stuck), and larger models at a fixed budget get stuck more often (e.g. 5e11, d=28: 1.10 1.13 1.24 1.32 1.46; d=12: 1.09 to 1.11). The mean includes that failure probability and pulls N_opt toward small models; the median tracks a typical successful run. They answer different questions ("expected loss" vs "typical loss"). The IsoFLOP minima are also flat: at 5e11 and 1e12 the median loss varies by < 0.005 across a 3 to 4x range of N, so each N_opt is only known to within a factor of ~2.

**Conclusion.** Typical-run (median) compute-optimal size grows as roughly C^0.4 to C^0.5 (bootstrap 0.36 to 0.73), consistent with Chinchilla's ~0.5; optimal data is ~1,000 to 2,000 tokens per parameter. The exponent is not robust to how stochastic training failures are counted (mean gives ~0.16). Fixing that needs either many more seeds per point or a separate model of failure rate vs size; not done.

## 2026-10-22: Dense vs MoE IsoFLOP curves (user's notebook implementation, unmodified)

**Setup.** Implementation cells of `transformer_addition_from_scratch_(2) (1).ipynb` executed verbatim (incl. its own tests, all pass); harness in `experiments/chinchilla_moe/`. L = 2, d = 8..80, 4 heads, dff = 4d; MoE E = 8, k = 2, AUX_ALPHA = 0.01 (notebook defaults). Same optimizer recipe as `generate_train_state` but per-run seed (0-4) and peak LR (4 values 2x apart, extended if best at edge; end LR = 10% of peak). Budgets in ACTIVE training FLOPs (k experts + router): 1e11..5e12 plus 3e11, 7e11, 1.4e12; <= 4 epochs (<= 6 for the added budgets). 861 MoE + 969 dense runs, ~5 GPU-hours. Eval floor (29,952 examples) 1.05569.

**Result.**
- Dense: N_opt(active) ∝ C^0.51 (bootstrap 90% CI 0.38-0.70; 9 interior budgets; sensitivity 0.49-0.62; mean-based 0.57). Agrees with the earlier dense v2 (0.45) and with Chinchilla's ~0.5.
- MoE: N_opt(active) ∝ C^0.60 (CI 0.29-0.80; 5 interior budgets 5e11..2e12). Not distinguishable from dense. At fixed active compute the optimal active size is about the same for both.
- MoE reaches lower loss at most budgets: matching MoE's loss takes ~1.1-1.3x the compute with dense (2e11..2e12); MoE is worse at 1e11 and clearly better at 5e12 (reducible 0.0012 vs 0.0029). Accuracy curves nearly identical.
- Routing stays balanced (largest expert share 0.14-0.20 vs ideal 0.125): the aux loss works.
- Tokens per active parameter at the optimum: ~1,200-2,700 for both.

**Why MoE has fewer interior budgets.** It saturates earlier per active FLOP: below ~3e11 its optimum is at the smallest possible width (d = 8, 4 heads), above ~2e12 the curves are flat at the floor and the small models need > 6 epochs.

**Implementation observations (reported, not changed).**
1. `train_step_transformer` returns ce + 0.01·aux, so logged training losses include the aux term (~+0.02 for 2 layers). Eval is pure CE, so this analysis is unaffected.
2. Softmax over the top-k values only: fine for k = 2; for k = 1 the router gets no gradient from the main loss.
3. All E experts run on every token (correct output, 4x the active FFN FLOPs in wall-clock); FLOPs here are counted as active compute.
4. `route_single_sequence` unused; `dropout_rate` unused; the `metrics` sow is computed every step and discarded by the train step (harmless).
5. Same seed gives different results across runs (GPU non-determinism), hence 5 seeds per point.

## 2026-10-25: MoE with k = 1 (notebook implementation, only k changed)

**Hypothesis.** The notebook's gating takes the softmax over the top-k values; with k = 1 the gate is always 1.0, so the router gets no gradient from the cross-entropy and can't learn which expert suits which token. It should underperform k = 2.

**Router check** (`router_diag.py`, d=24, L=2, one batch / one run): router |grad| from CE = 0.000 for k=1 (1.92 for k=2); from aux 0.47 vs 0.30. After training at 1e12: router weights still move (0.67x vs 1.72x relative change, driven by the aux loss and weight decay); routing-vs-input-token mutual information 0.35 -> 0.60 bits (k=2: 0.35 -> 0.70).

**Sweep** (`sweep_k1.py`, 253 runs, 68 min): budgets 5e11, 1e12, 2e12 active FLOPs, d = 12..40, 3-4 LRs, 5 seeds. Best reducible loss per budget:

| C | dense | MoE k=2 | MoE k=1 |
|---|---|---|---|
| 5e11 | 0.0447 | 0.0317 | 0.0395 |
| 1e12 | 0.0146 | 0.0094 | 0.0305 |
| 2e12 | 0.0046 | 0.0043 | 0.0109 |

**Result.** Confirmed. k = 1 is worse than k = 2 at every budget (1.2x, 3.2x, 2.5x higher reducible loss) and worse than dense at 1e12 and 2e12 (2.1x, 2.4x), even though at k = 1 its active compute matches dense and it has 8x the FFN parameters. Routing is perfectly balanced (largest expert share 0.125-0.126): with no task signal, the router's only objective is the aux loss, so it learns an even split that ignores which expert is useful. Each expert then sees ~1/8 of the tokens without specialising, which costs more than the extra parameters give.

**Fix (not applied; implementation unchanged).** For k = 1, gate with the softmax over all experts and keep the top probability (Switch Transformer). For k >= 2 the current gating is equivalent to that and fine.
