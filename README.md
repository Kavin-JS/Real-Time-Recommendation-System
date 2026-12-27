<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset=".github/readme/dark/hero.svg">
    <img src=".github/readme/light/hero.svg" alt="RecAccel: Compress a recommender without breaking its quality budget." width="100%">
  </picture>
</p>

**Accuracy-Guided Compression with Fast Model Recovery for Sequential Recommendation**

[![Python](https://img.shields.io/badge/python-3.10%2B-blue)](pyproject.toml)
[![PyTorch](https://img.shields.io/badge/PyTorch-CPU%20only-orange)](requirements.txt)
[![Tests](https://img.shields.io/badge/tests-44%20passing-brightgreen)](tests)
[![License: MIT](https://img.shields.io/badge/license-MIT-lightgrey)](LICENSE)

This is my reproducible research codebase for compressing self-attention sequential recommenders **under an explicit
quality budget**. A controller applies a compression method, measures quality loss on a *validation* split,
and — if a configured constraint is violated — attempts *fast fine-tuning recovery* before accepting,
rejecting, or rolling back. Accepted candidates are compared on an accuracy–efficiency Pareto front.

<p align="center">
  <img src="figures/fig1_workflow.png" width="860" alt="Workflow of accuracy-guided compression with fast model recovery">
</p>

> **Status: research code.** Results are measured on a *synthetic* Taobao-schema dataset, 3 seeds, one CPU
> core. See [Limitations](#limitations-read-this-before-citing-numbers). I independently
> re-implemented ideas from Shao et al., *"Deep Learning Model Acceleration and Optimization Strategies
> for Real-Time Recommendation Systems"*; this is my code, not theirs, and my absolute numbers are not
> comparable to that paper's.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset=".github/readme/dark/stats.svg">
    <img src=".github/readme/light/stats.svg" alt="-75% dense FLOPs, best accepted; 0.010 test Hit@10 lost; 8 of 10 candidates accepted; 44 tests" width="100%">
  </picture>
</p>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset=".github/readme/dark/flow.svg">
    <img src=".github/readme/light/flow.svg" alt="The controller loop: Baseline, then Compress, then Validate, then Recover, then Accept / reject" width="100%">
  </picture>
</p>

<a id="key-findings-all-measured-see-docsresultsmddocsresultsmd"></a>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset=".github/readme/dark/h-01.svg">
    <img src=".github/readme/light/h-01.svg" alt="Key findings (all measured; see [docs/RESULTS.md](docs/RESULTS.md))" width="100%">
  </picture>
</p>

1. **The controller works end to end.** With thresholds fixed *before* any run (validation loss ≤ 0.02 on
   Hit Rate@10 and NDCG@10), 8 of 10 compression candidates were accepted in all 3 seeds; the distilled and
   combined students were rejected in all 3 seeds even after recovery.
2. **Recovery repairs compression damage** — e.g. structured pruning keeping 25 % of heads/neurons goes from
   0.613 to 0.659 test Hit Rate@10 — **but most of the apparent gain over the original baseline comes from
   the extra training, not from compression.** Fine-tuning the *uncompressed* baseline for the same budget
   lifts it from 0.669 to ≈ 0.690; compressed + recovered models land at or slightly *below* that matched
   baseline ([Fig. 3](#fair-fine-tuning-ablation)). Nothing here shows that pruning improves accuracy.
3. **Best accepted efficiency point** (pre-declared rule `min_flops`): structured pruning with keep ratio 0.25 —
   **−75 % dense FLOPs** (2,560K → 642K) and −48 % parameters, for a held-out test loss of 0.010 Hit Rate /
   0.014 NDCG vs. the original baseline (0.011 / 0.018 vs. the matched-budget baseline). Its NDCG margin is thin
   and within validation noise.
4. **Wall-clock timings are noisy on this machine** (the same checkpoint measured 1.58 ms and 0.91 ms at batch 1);
   analytic FLOPs are the reliable efficiency signal here ([Fig. 7](#measurement-reliability)).

<a id="method-in-one-paragraph"></a>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset=".github/readme/dark/h-02.svg">
    <img src=".github/readme/light/h-02.svg" alt="Method in one paragraph" width="100%">
  </picture>
</p>

*(A)* train and checkpoint a baseline; *(B)* apply a compression candidate (structured/unstructured pruning,
INT8 quantization, distillation, or combinations); *(C)* compute absolute (and optionally relative) quality
loss vs. the baseline on the **validation** split; *(D)* if every constraint holds, accept; otherwise *(E)*
fine-tune a **copy** of the compressed model in short chunks, validating after each chunk with early stopping
and best-validation snapshot selection, keeping the original compressed checkpoint; re-evaluate and accept the
recovered model, or reject the candidate and report a rollback to the last acceptable one; *(F)* select among
accepted candidates on a validation-quality-vs-efficiency Pareto set. The held-out **test** split is used for
reporting only (a unit test verifies decisions do not change when test metrics are replaced by arbitrary values).

<a id="results"></a>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset=".github/readme/dark/h-03.svg">
    <img src=".github/readme/light/h-03.svg" alt="Results" width="100%">
  </picture>
</p>

Baseline: 58.6K parameters, 2,560K dense FLOPs, held-out test Hit Rate@10 0.669 ± 0.010 / NDCG@10 0.474 ± 0.006
(mean ± std over 3 seeds). Acceptance is decided on validation; test numbers are for reporting.

| Candidate | Accepted (seeds) | Needed recovery (seeds) | Dense FLOPs (K) | Params (K) | Size (MB) | Test Hit@10 | Test NDCG@10 |
|---|:-:|:-:|--:|--:|--:|:-:|:-:|
| Struct, keep 0.25 | 3/3 | 3 | **642** | 30.6 | 0.117 | 0.659 ± 0.008 | 0.459 ± 0.009 |
| Struct, keep 0.4 | 3/3 | 3 | 1,166 | 38.0 | 0.145 | 0.669 ± 0.006 | 0.469 ± 0.009 |
| Struct, keep 0.5 | 3/3 | 3 | 1,282 | 39.9 | 0.152 | 0.674 ± 0.005 | 0.472 ± 0.004 |
| Struct, keep 0.65 | 3/3 | 1 | 1,806 | 47.3 | 0.181 | 0.661 ± 0.015 | 0.459 ± 0.016 |
| Struct, keep 0.8 | 3/3 | 0 | 1,979 | 50.2 | 0.192 | 0.659 ± 0.010 | 0.462 ± 0.011 |
| Struct 0.5 + INT8 | 3/3 | 3 | 1,282 | 39.9 | 0.038 | 0.674 ± 0.007 | 0.471 ± 0.004 |
| INT8 only | 3/3 | 0 | 2,560 | 58.6 | 0.056 | 0.666 ± 0.010 | 0.473 ± 0.007 |
| Unstructured 40 % | 3/3 | 3 | 2,560 (1,194 effective¹) | 35.8 | 0.137 | 0.686 ± 0.019 | 0.477 ± 0.009 |
| Distilled student | **0/3** | 3 | 181 | 9.1 | 0.035 | 0.639 ± 0.008 | 0.427 ± 0.015 |
| Combined (distill + struct + INT8) | **0/3** | 3 | 103 | 8.3 | 0.008 | 0.640 ± 0.008 | 0.425 ± 0.013 |

¹ Effective FLOPs assume hardware that exploits unstructured sparsity; ordinary dense kernels (and this repo's
benchmark) do not, so dense FLOPs are unchanged. Model sizes assume FP32 = 4 bytes, INT8 = 1 byte, no sparse
storage overhead.

### Quality vs. keep ratio and the acceptance band

<p align="center"><img src="figures/fig2_quality_vs_keep.png" width="860" alt="Validation quality versus structured-pruning keep ratio"></p>

### Fair fine-tuning ablation

Same optimizer, learning rate and step budget for both arms. The orange line (uncompressed baseline given the same
extra training) sits at or above the blue line (compressed + recovery): the improvement over the *original* baseline
is explained by additional training.

<p align="center"><img src="figures/fig3_finetuning_ablation.png" width="860" alt="Fair fine-tuning ablation"></p>

### Accuracy–efficiency trade-off and acceptance

<p align="center"><img src="figures/fig4_tradeoff.png" width="780" alt="Accuracy versus dense FLOPs, accepted and rejected candidates"></p>
<p align="center"><img src="figures/fig5_acceptance.png" width="860" alt="Quality loss before and after recovery versus thresholds"></p>

### Recovery dynamics

<p align="center"><img src="figures/fig6_recovery_curves.png" width="860" alt="Validation quality during recovery"></p>

### Measurement reliability

<p align="center"><img src="figures/fig7_timing_noise.png" width="860" alt="Repeated benchmark of identical models"></p>

All figures are also available as vector PDFs in [`figures/`](figures) and are regenerated from
[`results/guided/`](results/guided) by `make figures` (no training needed).

<a id="quick-start"></a>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset=".github/readme/dark/h-04.svg">
    <img src=".github/readme/light/h-04.svg" alt="Quick start" width="100%">
  </picture>
</p>

```bash
git clone https://github.com/Kavin-JS/Real-Time-Recommendation-System.git && cd Real-Time-Recommendation-System
python -m venv .venv && source .venv/bin/activate
pip install torch                      # CPU build is enough
pip install -e ".[dev]"

make test        # 44 tests, ≈ 20 s on one CPU core
make smoke       # tiny end-to-end guided run, ≈ 15 s
make figures     # rebuild all figures from the shipped measured results
make reproduce   # full experiment: train → benchmark → aggregate → figures (≈ 5 min)
```

Run `make help` for all targets. Details, runtimes and determinism notes: [docs/REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md).

### Configuring the quality budget

Thresholds and recovery settings live in [`configs/guided_default.json`](configs/guided_default.json) and are
copied verbatim into every result file:

```jsonc
"guided": {
  "k": 10,
  "thresholds": {"hit_abs": 0.02, "ndcg_abs": 0.02, "hit_rel": null, "ndcg_rel": null},
  "recovery":   {"lr": 5e-4, "max_steps": 100, "eval_every": 25, "patience": 2, "stop_when_acceptable": true},
  "continue_after_accept": true,
  "selection_rule": "min_flops"          // or "max_quality"
}
```

The defaults were chosen a priori (a round two-point tolerance), **not** tuned to the results. If no candidate
satisfies the constraints the controller reports the closest candidates and never relaxes the thresholds.

### Using the controller programmatically

```python
from recaccel.guided import AccuracyGuidedController, CheckpointStore, GuidedConfig

cfg   = GuidedConfig.from_dict({"thresholds": {"hit_abs": 0.02, "ndcg_abs": 0.02}})
ctrl  = AccuracyGuidedController(cfg, CheckpointStore("ckpts/"), baseline_val_metrics)
record = ctrl.process("my_candidate", model, eval_val, eval_test, finetune_chunk, {"dense_flops": 6.4e5})
record["status"]      # accepted | accepted_after_recovery | rejected  (+ rollback target)
```

The controller is model-agnostic: it only needs `eval_val`, `eval_test` and `finetune_chunk` callables.

<a id="repository-layout"></a>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset=".github/readme/dark/h-05.svg">
    <img src=".github/readme/light/h-05.svg" alt="Repository layout" width="100%">
  </picture>
</p>

```
recaccel/                     installable package
  models/                     recommender, structured/unstructured pruning, INT8 quantization, FLOPs counter
  data/                       synthetic Taobao-schema generator; leakage-free leave-one/two-out splits
  training.py  benchmark.py   training/evaluation (HitRate, NDCG, MRR) and latency/throughput/memory harness
  guided/controller.py        thresholds, decision rule, recovery, checkpoint store, rollback, Pareto selection
  guided/experiment.py        per-seed runs, fair ablation, benchmark, aggregation, paired tests (CLI)
experiments/
  run_guided.py               guided-compression CLI          make_figures.py   publication figures
  run_baselines.py            original pruning/quant/distill benchmark (results/baselines)
configs/                      default + smoke configurations (thresholds, recovery, data, architecture)
tests/                        33 unit + 11 integration tests
results/guided/               measured results of the guided experiment (JSON/CSV)  → see results/README.md
results/baselines/            earlier benchmark of individual techniques (untouched)
figures/                      publication figures (PDF + PNG)
docs/                         RESULTS.md (full report), REPRODUCIBILITY.md, BASELINES.md
```

<a id="limitations-read-this-before-citing-numbers"></a>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset=".github/readme/dark/h-06.svg">
    <img src=".github/readme/light/h-06.svg" alt="Limitations (read this before citing numbers)" width="100%">
  </picture>
</p>

* **Synthetic data.** The real Alibaba Taobao UserBehavior dataset is not used (login-gated); a generator with the
  same schema and long-tail statistics stands in. Nothing here is evidence about production recommendation quality.
* **Under-trained baseline** (200 steps). Acceptance is judged against it as specified, which is lenient because
  recovery adds training the baseline did not get — the ablation above quantifies this.
* **3 seeds.** Paired t-tests (df = 2) are indicative only and uncorrected for multiple comparisons.
* **Validation noise ≈ threshold.** With 900 validation users the standard error of Hit Rate is ≈ 0.016, comparable
  to the 0.02 threshold; borderline decisions (e.g. NDCG for keep 0.25) are not robust.
* **Timing.** One shared CPU core: batch-1 latency is dominated by noise, INT8 dynamic quantization was *not*
  faster than FP32, and peak memory reflects framework overhead. No GPU/TensorRT/production-scale claims are made.
* **Failures are reported, not hidden.** Distillation and the combined pipeline did not meet the constraints within
  the 100-step recovery budget; longer or KD-based recovery was not tried.

Full list and the experiments that were *not* run: [docs/RESULTS.md](docs/RESULTS.md#limitations-unsuccessful-results-and-things-to-be-careful-about).

<a id="citation"></a>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset=".github/readme/dark/h-07.svg">
    <img src=".github/readme/light/h-07.svg" alt="Citation" width="100%">
  </picture>
</p>

If my code or findings are useful to you, please cite:

```bibtex
@misc{guided_compression_recsys,
  title  = {Accuracy-Guided Compression with Fast Model Recovery for Sequential Recommendation},
  author = {Kavin J S},
  year   = {2026},
  note   = {Software and measured results, version 0.1.0},
  url    = {https://github.com/Kavin-JS/Real-Time-Recommendation-System}
}
```

Please also cite the work whose techniques I re-implemented: J. Shao et al., *Deep Learning Model
Acceleration and Optimization Strategies for Real-Time Recommendation Systems*.

<a id="license"></a>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset=".github/readme/dark/h-08.svg">
    <img src=".github/readme/light/h-08.svg" alt="License" width="100%">
  </picture>
</p>

MIT — see [LICENSE](LICENSE).

---

<p align="center">
  Because you read this far, we recommend: <a href="https://github.com/Kavin-JS">Kavin J S</a>.<br>
  <a href="https://kavinjs.me">Portfolio</a> · <a href="https://www.linkedin.com/in/kavinjs/">LinkedIn</a> · <a href="https://leetcode.com/u/kavinjs/">LeetCode</a> · <a href="mailto:kavinjs.dev@gmail.com">Email</a>
</p>
