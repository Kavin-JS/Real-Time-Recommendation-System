# Accuracy-Guided Compression with Fast Model Recovery

All numbers below were produced by actually running the code in this repository
(`results/guided/`, 3 seeds, CPU-only sandbox). The earlier tables in `README.md`
come from `scripts/run_all.py` and are **untouched**; they are *not* directly comparable to
these (this workflow holds out a validation split, so it trains on slightly less data, and it
scores every model on one fixed set of candidate negatives).

## TL;DR (what the measurements actually say)

* The controller works end to end: 8 of 10 compression candidates satisfied the pre-configured
  quality constraints (validation loss ≤ 0.02 on both Hit Rate@10 and NDCG@10) in all 3 seeds;
  the distilled and combined students were rejected in all 3 seeds, even after recovery.
* **Recovery fine-tuning does recover lost quality** (e.g. `struct@0.25` test Hit Rate 0.613 → 0.659),
  but **most of the apparent gain is explained by extra training, not by compression.** The baseline
  is under-trained (200 steps); fine-tuning the *uncompressed* baseline for the same budget raises its test
  Hit Rate from 0.669 to ~0.690. Compressed+recovered models land at or slightly *below* that matched-budget
  baseline. Nothing here shows that pruning improves accuracy.
* Best accepted efficiency point by the pre-declared rule: `struct@0.25` — **−75 % dense FLOPs**
  (2,560K → 642K) and −48 % parameters, at a held-out test loss of 0.010 Hit Rate / 0.014 NDCG versus the
  original baseline (0.011 / 0.018 versus the matched-budget baseline). Its NDCG margin is thin
  (validation loss 0.0156 vs threshold 0.02) and within validation noise.
* Wall-clock timings on this machine are very noisy (see below); the analytic FLOPs are the reliable
  efficiency signal here.

## What was added (files)

| File | Purpose |
|---|---|
| `scripts/guided_compression.py` | Core, model-agnostic logic: `QualityThresholds`, `RecoveryConfig`, `GuidedConfig` (validated), `check_constraints`, `run_recovery`, `CheckpointStore`, `AccuracyGuidedController` (accept / recover / reject / rollback), `pareto_front`, `select_models` |
| `scripts/guided_experiment.py` | Driver: per-seed train, candidate sweep, fair fine-tuning ablation, seed-0 benchmark, aggregation, paired tests. Resumable. |
| `scripts/make_guided_plots.py` | Five figures read from the machine-readable outputs |
| `configs/guided_default.json`, `configs/guided_smoke.json` | Experiment + threshold/recovery configuration |
| `tests/test_guided_unit.py` (33), `tests/test_guided_integration.py` (11) | Tests |
| `data/dataset.py` (+`build_leave_two_out_examples`) | Adds a validation split; the original `build_leave_one_out_examples` is unchanged |
| `scripts/train_utils.py` (+optional `optimizer=` arg) | Lets recovery keep one Adam optimizer across chunks; default behaviour unchanged |

Reused rather than re-implemented: `structured_prune_model`, `iterative_prune`, `fake_quantize_weights`,
`quantize_dynamic_linear`, `count_dense_flops`/`count_effective_flops`, `train_model`, `evaluate_ranking`,
and the latency/throughput/memory harness in `scripts/benchmark.py`.

## Method as implemented

* **A. Baseline** — trained per seed, checkpointed (never overwritten; reused when the config fingerprint
  matches), evaluated on validation and test.
* **B. Compress** — structured pruning at keep ratios {0.25, 0.4, 0.5, 0.65, 0.8}; structured+INT8
  (`struct@0.5+quant`); INT8 only (`quant`); 40 % unstructured magnitude pruning; distilled student;
  combined (distilled → structured → quant). Compression only; no fine-tuning is done at this stage.
* **C. Quality loss** — `loss = baseline − candidate` (absolute) and `loss / baseline` (relative, optional).
  **Thresholds were fixed in the config before the first run and are recorded in every output file:**
  `hit_abs = 0.02`, `ndcg_abs = 0.02` (relative thresholds disabled). They were chosen as a round two-point
  tolerance, not tuned to results.
* **D/E. Decide, recover, re-evaluate** — if a candidate violates a constraint, a *copy* is fine-tuned in
  chunks of 25 steps (lr 5e-4, budget 100 steps, patience 2, stop when acceptable), validating after each
  chunk. The best **validation** snapshot is returned (preferring snapshots that satisfy the constraints; the
  step-0 state is included so recovery can never return something worse than its start). The original
  compressed checkpoint (`*__pre.pt`) is kept separately from the recovered one (`*__recovered.pt`).
* **Rollback** — a failed recovery rejects the candidate and reports the last acceptable candidate as the
  rollback target (or `None`); it can never displace it. A diverging run is discarded.
* **Selection** — among candidates whose *aggregate* validation loss satisfies the constraints, report the
  Pareto set of (validation quality vs dense FLOPs) and a second set that also counts model size; the default
  rule `min_flops` picks the cheapest Pareto point, `max_quality` the most accurate. If nothing is acceptable the
  thresholds are **not** relaxed; the closest candidates are listed instead.
* **Quantization** — accuracy is evaluated with fake 8-bit quantization applied *after* FP32 recovery
  (post-training quantization, not QAT). Deployment timing uses real PyTorch dynamic INT8 kernels. The two are
  kept separate.

### Protocol / reliability
* Leave-two-out split per user: test = last interaction, validation = second to last, train = earlier
  positions only. Tested for target disjointness.
* **Decisions, early stopping and checkpoint selection use validation only.** Test metrics are stored for
  reporting; a unit test shows decisions are unchanged when test metrics are replaced by arbitrary values.
* Every model and every recovery check is scored on one cached set of candidate negatives.
* Seeds 0, 1, 2; mean ± std reported; paired t-tests (n = 3 pairs, df = 2) are **indicative only** and
  uncorrected for multiple comparisons.

## Results (measured; baseline test Hit Rate@10 0.669, NDCG@10 0.474; baseline val 0.689 / 0.498)

Decision metric = validation loss vs baseline (mean of 3 seeds). Test shown for reporting only.

| Candidate | Seeds accepted | Needed recovery | Val HR loss pre → final | Val NDCG loss pre → final | Test HR final | Test NDCG final | Dense FLOPs (K) | Params (K) | Model size (MB) |
|---|---|---|---|---|---|---|---|---|---|
| struct@0.25 | 3/3 | 3 | 0.066 → 0.004 | 0.083 → 0.016 | 0.659 ± 0.008 | 0.459 ± 0.009 | 642 | 30.6 | 0.117 |
| struct@0.4 | 3/3 | 3 | 0.036 → −0.004 | 0.055 → 0.003 | 0.669 ± 0.006 | 0.469 ± 0.009 | 1,166 | 38.0 | 0.145 |
| struct@0.5 | 3/3 | 3 | 0.027 → −0.002 | 0.042 → 0.003 | 0.674 ± 0.005 | 0.472 ± 0.004 | 1,282 | 39.9 | 0.152 |
| struct@0.65 | 3/3 | 1 | 0.002 → 0.001 | 0.020 → 0.010 | 0.661 ± 0.015 | 0.459 ± 0.016 | 1,806 | 47.3 | 0.181 |
| struct@0.8 | 3/3 | 0 | 0.006 → 0.006 | 0.012 → 0.012 | 0.659 ± 0.010 | 0.462 ± 0.011 | 1,979 | 50.2 | 0.192 |
| struct@0.5+quant | 3/3 | 3 | 0.027 → 0.000 | 0.041 → 0.005 | 0.674 ± 0.007 | 0.471 ± 0.004 | 1,282 | 39.9 | 0.038 |
| quant | 3/3 | 0 | 0.002 → 0.002 | 0.000 → 0.000 | 0.666 ± 0.010 | 0.473 ± 0.007 | 2,560 | 58.6 | 0.056 |
| unstructured@0.4 | 3/3 | 3 | 0.015 → −0.004 | 0.023 → 0.002 | 0.686 ± 0.019 | 0.477 ± 0.009 | 2,560 (1,194 effective) | 35.8 | 0.137 |
| distilled | **0/3** | 3 | 0.087 → **0.028** | 0.104 → **0.056** | 0.639 ± 0.008 | 0.427 ± 0.015 | 181 | 9.1 | 0.035 |
| combined | **0/3** | 3 | 0.094 → **0.033** | 0.120 → **0.061** | 0.640 ± 0.008 | 0.425 ± 0.013 | 103 | 8.3 | 0.008 |

Baseline: 2,560K dense FLOPs, 58.6K parameters, 0.224 MB. Selection (`results/guided/guided_selection.json`):
acceptable = 8 candidates; 2-D Pareto set = {struct@0.25, struct@0.4, unstructured@0.4}; with model size also
counted = {struct@0.25, struct@0.4, struct@0.5+quant, quant, unstructured@0.4}; recommended by `min_flops`:
**struct@0.25**. Note `unstructured@0.4` is on the 2-D front only because it has the highest validation quality
(it received extra training) at *no* dense-FLOPs saving — read the front with that in mind. The distilled and
combined models are far cheaper but fail the constraints, so they are not selectable; no threshold was relaxed.

### Fair fine-tuning ablation (test; mean ± std over 3 seeds)

Same optimizer, learning rate and step budget in both arms; the uncompressed baseline is continued for the
number of steps at which each compressed model's best-validation checkpoint occurred.

| Keep ratio | Original baseline | Baseline + same extra training (no compression) | Compressed, no recovery | Compressed + recovery |
|---|---|---|---|---|
| 0.25 | HR 0.669 / NDCG 0.474 | 0.690 / 0.495 | 0.613 / 0.407 | 0.680 / 0.477 |
| 0.4 | same | 0.691 / 0.496 | 0.630 / 0.428 | 0.687 / 0.489 |
| 0.5 | same | 0.692 / 0.498 | 0.644 / 0.437 | 0.691 / 0.487 |
| 0.65 | same | 0.691 / 0.496 | 0.655 / 0.452 | 0.696 / 0.497 |
| 0.8 | same | 0.690 / 0.495 | 0.659 / 0.462 | 0.692 / 0.493 |

* Extra training alone moved the uncompressed baseline by about +0.021 HR / +0.022 NDCG, but the effect is
  seed-dependent (full-budget test HR change: +0.044, −0.003, +0.026 for seeds 0/1/2) and not significant
  (p ≈ 0.14–0.25).
* Recovered vs no-recovery: clear at aggressive pruning (`struct@0.25`: +0.067 HR, p = 0.010; +0.070 NDCG,
  p = 0.015); `struct@0.4` NDCG +0.061 (p = 0.033); not significant elsewhere.
* Recovered vs matched-budget baseline: differences are ≈ 0 (−0.001 to +0.006 HR) except `struct@0.25`
  (−0.011 HR, p = 0.054; −0.018 NDCG, p = 0.014) and `struct@0.5` NDCG (−0.010, p = 0.037). These come from 30 ablation tests (50 paired tests in total in
  `guided_significance.csv`), uncorrected for multiple comparisons, so treat them as exploratory.
* **Conclusion:** recovery repairs the damage from compression, but the gain over the *original* baseline
  that some rows show comes from the added training. Do not read these results as "pruning improves accuracy."

### Efficiency measurements and their limits
* **FLOPs are analytic and deterministic**; structured pruning's dense FLOPs fall in proportion to the keep
  ratio. Unstructured pruning leaves dense FLOPs unchanged (2,560K); its 1,194K "effective" FLOPs only apply to
  hardware that exploits sparsity, which this sandbox does not.
* **Wall-clock timing is noisy here.** Repeating the identical seed-0 benchmark gave: baseline batch-1 latency
  1.579 ms vs 0.907 ms; distilled throughput at batch 128 24,369 vs 43,472 req/s (`results/guided/efficiency_seed0.json`
  and `efficiency_seed0_repeat_run.json`). Batch-1 latency is not even monotonic in keep ratio. Only large effects
  (e.g. `struct@0.25` at about 2.3× baseline throughput at batch 128 in both runs; INT8 not faster than FP32 in either run)
  should be trusted.
* INT8 dynamic quantization did **not** speed up inference on this single core (`quant` batch-128 throughput
  5,874 / 6,438 req/s vs baseline 7,897 / 7,445 in the two runs).
* Peak memory (forked-process RSS) was 379–386 MB for every model: it measures framework overhead, not model
  memory, and the differences are within noise.
* One CPU core, no GPU/TensorRT; nothing here supports GPU or production-scale claims.

## Limitations, unsuccessful results, and things to be careful about
1. **Under-trained baseline** (200 steps ≈ 0.4 epoch). Acceptance is judged against this original baseline as
   specified, which is lenient because recovery supplies extra training the baseline did not get. The ablation
   quantifies this; a better-trained baseline would likely make fewer candidates pass.
2. **Distillation / combined failed** in all seeds: recovery cut their validation Hit-Rate loss from ~0.09 to ~0.03
   but not below 0.02 within the 100-step budget. A longer budget or KD-based recovery was not tried.
3. **Noise vs threshold:** with 900 validation users the standard error of Hit Rate is ≈ 0.016, comparable to the
   0.02 threshold; decisions near the boundary (e.g. `struct@0.25` NDCG margin) are not robust.
4. Three seeds, one synthetic Taobao-schema dataset (the real dataset is not reachable from this sandbox).
5. Aggregate acceptance uses the mean validation loss over seeds; per-seed acceptance is also in the CSV.
6. A pre-existing quirk: the stock `NextItemDataset` resamples negatives on every pass, so the original
   `run_all.py` evaluations are not scored on identical candidate sets. It was left unchanged to preserve existing
   results; the guided workflow caches its evaluation batches.
7. Torch version differs from the original results (this run used torch 2.15.0, the originals 2.14.x), which
   can affect timings.

## Reproduce
```bash
pip install torch pandas numpy scipy matplotlib pytest
python -m pytest                                            # 44 tests (~25 s)
python scripts/guided_experiment.py --stage train --seeds 0 # one seed ≈ 40 s; resumable
python scripts/guided_experiment.py --stage train --seeds 1 2
python scripts/guided_experiment.py --stage benchmark       # seed-0 checkpoints
python scripts/guided_experiment.py --stage aggregate
python scripts/make_guided_plots.py
# fast end-to-end check:
python scripts/guided_experiment.py --stage all --config configs/guided_smoke.json --out /tmp/guided_smoke
```
Outputs: `results/guided/{seed*.json, guided_candidates.csv, guided_ablation.csv, guided_significance.csv,
guided_summary.json, guided_selection.json, efficiency_seed0*.json, guided_fig1..5_*.png}`; checkpoints under
`results/guided/checkpoints/<fingerprint>/seed*/`.

## Not executed
Other threshold settings, more than 3 seeds, a better-trained baseline, longer or KD-based recovery for the
distilled students, QAT, the real Taobao dataset, and any GPU/TensorRT run.
