> **Baseline benchmark (earlier work).** Individual pruning / quantization / distillation techniques evaluated
> without a quality controller. Kept verbatim for provenance; results live in `results/baselines/`. These numbers
> are **not** directly comparable to the guided-compression results (different split and evaluation negatives).

# Deep Learning Model Acceleration for Real-Time Recommendation

A full, working reimplementation of the model- and system-level acceleration
techniques described in *"Deep Learning Model Acceleration and Optimization
Strategies for Real-Time Recommendation Systems"* (Shao et al.), evaluated
on an Alibaba-Taobao-style behavior dataset.

Every number in `results/baselines/*.csv` comes from actually running the code below
— real gradient training (3 random seeds), real pruning (unstructured and
structured, plus a 5-point ratio sweep), real INT8 quantized kernels, real
wall-clock timers, real isolated-subprocess memory measurement, real paired
significance tests. Nothing is copied from the paper, and we report
results that cut against our own hypotheses, not just the ones that
confirm them (see "Honest / surprising results" below).

## What's implemented

| Paper technique | This repo |
|---|---|
| Self-attention sequential recommender (Fig. 1/2) | `recaccel/models/recommender.py` — custom multi-head attention (not `nn.MultiheadAttention`, so heads/neurons can be physically removed, not just masked) → mean-pooled user vector → dot-product scoring vs. a candidate set |
| Grouped/depthwise lightweight projections (III-A) | `GroupedLinear` / `LightweightFeedForward`, used in the student architecture |
| Unstructured dynamic-threshold magnitude pruning, Formulas 5–7 (III-B) | `recaccel/models/prune.py::iterative_prune` |
| **Structured pruning**, incl. a **keep-ratio sweep** | `recaccel/models/prune.py::structured_prune_model` rebuilds physically smaller attention/FFN matrices; `STRUCT_SWEEP_RATIOS = [0.25, 0.4, 0.5, 0.65, 0.8]` in `run_all.py` sweeps keep-ratio and reports a full accuracy/FLOPs/throughput Pareto curve |
| Dynamic-range weight quantization, Formulas 8–9 (III-B) | `recaccel/models/quantize.py` — formula-faithful fake-quantization (accuracy) + real `torch.ao.quantization.quantize_dynamic` INT8 kernels (latency) |
| Knowledge distillation, Formula 3 (III-A) | `recaccel/training.py::train_model(..., teacher=...)` — output-distribution KD + an attention-map KD variant |
| **A combined variant** stacking distillation + structured pruning + quantization, matching the paper's own framing that these techniques compose | `run_one_seed()` in `run_all.py`: distilled student → structurally pruned → quantized |
| Hardware-independent FLOPs, paper's own Formula-2-style accounting | `recaccel/models/flops.py::count_dense_flops` / `count_effective_flops` |
| Heterogeneous deployment / TensorRT / elastic scheduling (Section IV) | **Not reproduced** — CPU-only sandbox, no GPU/TensorRT. |

**Also included:**
- **Leakage-free train/test split.** Sequential-rec "leave-last-interaction-out"
  per user (`recaccel/data/dataset.py::build_leave_one_out_examples`), not a random
  split over sliding-window examples — see "Why the split changed" below.
- **Multi-batch-size benchmarking** (`batch ∈ {1, 32, 128}`).
- **Peak memory**, measured per-variant in an isolated forked subprocess via `resource.getrusage().ru_maxrss`.
- **3-seed training + evaluation**, every accuracy metric as mean ± std.
- **Paired significance testing** (`scipy.stats.ttest_rel`, paired by seed) of every variant against the baseline (`results/significance_tests.csv`).

## Data

The real Alibaba Taobao **UserBehavior** dataset lives behind Alibaba
Cloud's Tianchi platform (login required, unreachable from this sandbox).
`recaccel/data/taobao_synthetic.py` generates synthetic data with the **identical
schema and statistical shape** instead — same 5 columns, same
`pv/cart/fav/buy` taxonomy at roughly the real ~89/5/3/3% split, Zipfian
item popularity, variable-length per-user sequences. Swap
`generate_synthetic_taobao()` for `pd.read_csv()` on the real file and
nothing else changes.

### Why the train/test split changed

The previous version of this pipeline built a sliding window of
`(history, target)` examples over each user's full sequence, then randomly
split *examples* into train/test. That's a real leakage bug: it put
`(history up to t, target at t)` and `(history up to t+1, target at t+1)`
for the *same user* on opposite sides of the split. Those two examples
share almost all their history and are highly correlated, so the model
could partly "solve" a test example from having trained on its
near-duplicate neighbor — inflating every accuracy number.

The fix (`build_leave_one_out_examples`) is the standard sequential-rec
protocol: each user contributes many training examples from strictly
earlier positions, and **exactly one** test example — their final
interaction, using everything before it as context. No training target
ever shares a position with the held-out test target, so there's no
duplicate-task leakage; a test user's earlier history legitimately
appearing as *context* is expected and correct (that's exactly what a
real deployed model would know when predicting someone's next action).

## Running it

```bash
pip install torch pandas numpy scipy matplotlib
python experiments/run_baselines.py     # trains all 8 variants + a 5-point structured-pruning sweep, x3 seeds; benchmarks + significance tests
python experiments/plot_baselines.py  # writes results/baselines/fig5_*.png .. fig8_*.png
```

Full run (3 seeds, 8 variants, 5-point sweep, multi-batch-size latency +
memory + FLOPs + significance testing) takes **~133 seconds** on a single
CPU core. Config is at the top of `experiments/run_baselines.py`.

## Results (this run, 3 seeds, leakage-free split)

| Method | Params (K) | Dense FLOPs (K) | Peak Mem (MB) | Latency bs=1 (ms) | Throughput bs=128 (req/s) | HitRate@10 | NDCG@10 | MRR |
|---|---|---|---|---|---|---|---|---|
| Baseline | 58.6 | 2,560 | 481.6 | 1.015 | 7,323 | 0.676 ± 0.011 | 0.472 ± 0.011 | 0.427 ± 0.011 |
| Quantized | 58.6 | 2,560 | 485.2 | 2.096 | 6,562 | 0.674 ± 0.010 | 0.478 ± 0.009 | 0.436 ± 0.009 |
| Pruned (unstructured) | 35.8 | 2,560 (1,194 effective) | 481.6 | 1.121 | 5,983 | **0.710 ± 0.015** | 0.505 ± 0.011 | 0.457 ± 0.010 |
| Pruned (unstructured) + Quantized | 35.8 | 2,560 (1,194 effective) | 485.2 | 1.530 | 5,712 | **0.712 ± 0.015** | 0.506 ± 0.005 | 0.458 ± 0.001 |
| Pruned (structured) | 39.9 | **1,282** | 481.6 | 1.181 | **12,545** | 0.691 ± 0.003 | 0.483 ± 0.005 | 0.435 ± 0.006 |
| Distilled (output KD) | 9.1 | 181 | 481.6 | 0.581 | 31,295 | 0.594 ± 0.021 | 0.381 ± 0.014 | 0.338 ± 0.015 |
| Distilled (output + attention KD) | 9.1 | 181 | 481.6 | 0.964 | 31,341 | **0.615 ± 0.014** | 0.402 ± 0.022 | 0.359 ± 0.026 |
| Combined (distill+struct-prune+quant) | 8.3 | 103 | 485.4 | 0.805 | 36,656 | 0.600 ± 0.016 | 0.397 ± 0.015 | 0.357 ± 0.017 |

Paired t-test vs. Baseline, `results/significance_tests.csv` (df=2, 3 seeds — treat as indicative, not conclusive):

| Method | Mean Δ HitRate@10 | p-value | Significant (p<0.05)? |
|---|---|---|---|
| Quantized | -0.002 | 0.560 | No |
| Pruned (unstructured) | **+0.033** | **0.014** | **Yes** |
| Pruned (unstructured) + Quantized | **+0.036** | **0.014** | **Yes** |
| Pruned (structured) | +0.015 | 0.186 | No |
| Distilled (output KD) | **-0.082** | **0.007** | **Yes** |
| Distilled (output + attention KD) | **-0.061** | **0.003** | **Yes** |
| Combined | **-0.076** | **0.006** | **Yes** |

See `results/baselines/fig5`–`fig8` for the full charts, and
`results/structured_pruning_sweep.csv` for the 5-point keep-ratio sweep.

## Honest / surprising results

1. **Structured pruning is confirmed again as the only pruning method that
   actually gets faster** — now with a full 5-point sweep
   (`fig8_structured_pruning_sweep.png`) instead of one data point. The
   result is a genuine Pareto curve: **keeping only 25% of heads/neurons
   cuts dense FLOPs by 75% (2,560K → 642K) for essentially no accuracy
   cost** (0.678 vs. baseline's 0.676 HitRate@10), and throughput at
   batch=128 goes from 7,323 to 18,463 req/s. Accuracy actually peaks
   around keep=0.65 (0.692), above baseline — plausibly the same
   extra-fine-tuning-as-regularization effect discussed in point 3 below,
   not evidence that pruning inherently improves accuracy.
2. **Unstructured pruning's dense FLOPs are exactly unchanged** (2,560K,
   identical to baseline) while its *effective* (sparsity-adjusted,
   hardware-would-need-to-support-it) FLOPs drop to 1,194K — the FLOPs
   counter makes the same point the latency numbers did: zeroing weights
   in a matrix that stays the same shape doesn't reduce the work ordinary
   dense kernels do.
3. **Unstructured pruning's accuracy gain over baseline is now
   statistically significant** (p=0.014, paired across 3 seeds) — but we
   don't read this as "pruning improves accuracy." The pruning fine-tune
   rounds are *additional optimization steps* on the same training data
   the baseline already saw, so some (plausibly most) of the measured
   gain is just more training/mild regularization, not a benefit
   attributable to sparsity itself. A clean ablation would fine-tune an
   *unpruned* copy for the same number of extra steps and compare against
   that, not against the original baseline checkpoint.
4. **Attention-map KD flipped from underperforming to outperforming
   plain output-KD** once the leakage bug was fixed (0.615 vs. 0.594
   HitRate@10, both now significantly below baseline but attention-KD
   less so). This reversal itself is a useful reminder: a leakage bug
   doesn't just inflate numbers uniformly, it can change the *ranking*
   between methods, because different methods are affected differently by
   which near-duplicate examples happen to leak across the split.
5. **Peak memory is still dominated by framework overhead, not model
   size** — all 8 variants land within ~4MB of each other (~482–485MB),
   despite parameter counts spanning 8K–59K and FLOPs spanning
   100K–2,560K. This would invert at real production model scale.
6. **The combined variant (distill + structured-prune + quantize) is the
   most compressed model (8.3K params, 103K FLOPs, 0.008MB) and the
   fastest at scale (36,656 req/s @ batch=128)**, at a cost of -0.076
   HitRate@10 vs. baseline (p=0.006, significant) — a legitimate
   accuracy/efficiency trade-off point, not a free lunch, which is the
   honest version of what the paper's own "Distilled + RT" result claims.

## Other honest caveats (systems limits of this sandbox)

- **No GPU / TensorRT**: the paper's Section IV hardware-sparse-kernel
  results aren't reproducible here; structured pruning's measured latency
  win is a real CPU analogue of the same mechanism (smaller dense
  matrices ⇒ less work), not a reproduction of the paper's exact numbers.
- **`torch.ao.quantization.quantize_dynamic`'s per-call overhead**
  outweighs its INT8 matmul savings at every batch size tested here
  (quantized latency is consistently higher than FP32) — expected to flip
  at larger model/candidate-set sizes or with real INT8 hardware.
- **3 seeds is enough to see an effect, not enough to fully trust a
  p-value** — `scipy.stats.ttest_rel` with df=2 is correctly computed but
  low-powered; treat the significance table as "worth investigating
  further with more seeds," not as a final word.
- **This sandbox is a single-core, ~4GB container**: dataset size and
  step counts are scaled down to finish in ~2 minutes instead of the
  hours/GPU-time the paper's full 50M-log experiment would take. The
  qualitative trends are genuine measurements; the absolute numbers aren't
  comparable to the paper's Table I.
