# Changelog

## 0.1.0 — 2026-12-13
* Restructured into an installable package (`recaccel`), CLI entry points (`experiments/`), configs, tests, docs.
* Added **Accuracy-Guided Compression with Fast Model Recovery** (`recaccel/guided/`): configurable quality thresholds,
  validation-only decisions, chunked recovery with early stopping, checkpoint preservation, rollback, Pareto selection.
* Added a validation split (`build_leave_two_out_examples`); the original `build_leave_one_out_examples` is unchanged.
* Added a fair fine-tuning ablation, paired tests, repeated benchmark for timing reliability.
* Added publication figures (`experiments/make_figures.py`, vector PDF + PNG) replacing the earlier quick plots.
* Result JSONs now store checkpoint paths relative to the results directory (previously absolute paths from a
  since-reset container); **no measured value was changed** (verified by round-trip comparison).
* `results/baselines/` holds the earlier benchmark byte-identical to the first delivery.
