.PHONY: install test smoke train benchmark aggregate figures reproduce baselines clean help
PY ?= python

help:           ## list targets
	@grep -E '^[a-z_]+:.*##' $(MAKEFILE_LIST) | sed 's/:.*##/ -/'

install:        ## install the package (editable) with test dependencies
	$(PY) -m pip install -e ".[dev]"

test:           ## run the full test suite (~20 s on one CPU core)
	$(PY) -m pytest

smoke:          ## tiny end-to-end run of the whole guided workflow (~15 s)
	$(PY) experiments/run_guided.py --stage all --config configs/guided_smoke.json --out /tmp/guided_smoke

train:          ## guided experiment: train + sweep + ablation for seeds 0 1 2 (~3 min; resumable)
	$(PY) experiments/run_guided.py --stage train

benchmark:      ## wall-clock latency/throughput/memory for seed-0 checkpoints (needs `make train`)
	$(PY) experiments/run_guided.py --stage benchmark

aggregate:      ## mean/std, decisions, Pareto selection, paired tests -> results/guided/*.csv|json
	$(PY) experiments/run_guided.py --stage aggregate

figures:        ## regenerate all publication figures from results/guided (no training needed)
	$(PY) experiments/make_figures.py

reproduce: train benchmark aggregate figures   ## full pipeline

baselines:      ## original pruning/quantization/distillation benchmark (results/baselines, ~2 min)
	$(PY) experiments/run_baselines.py && $(PY) experiments/plot_baselines.py

clean:
	rm -rf .pytest_cache build dist *.egg-info && find . -name __pycache__ -type d -exec rm -rf {} +
