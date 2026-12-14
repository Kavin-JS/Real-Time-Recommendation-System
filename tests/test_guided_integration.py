"""Integration tests: split hygiene, full train->benchmark->aggregate workflow on a tiny config,
resume / interruption safety, and that the original pipeline still runs."""
import json
import os
import time

import pytest

from recaccel.data.dataset import build_leave_one_out_examples, build_leave_two_out_examples
from recaccel.guided.experiment import (
    ExperimentConfig, run_aggregate, run_benchmark, run_seed, make_data,
)

SMOKE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "configs", "guided_smoke.json")


def smoke_cfg(**over):
    cfg = ExperimentConfig.from_json(SMOKE)
    for k, v in over.items():
        setattr(cfg, k, v)
    return cfg


# ---------------------------------------------------------------- data hygiene
def test_leave_two_out_split_has_no_target_overlap():
    seqs = [(u, list(range(100 * u, 100 * u + 12))) for u in range(5)]      # unique item per position
    tr, va, te = build_leave_two_out_examples(seqs, seq_len=8, min_seq_len=3)
    assert len(va) == len(te) == 5
    tr_t, va_t, te_t = {t for _, t in tr}, {t for _, t in va}, {t for _, t in te}
    assert not (tr_t & va_t) and not (tr_t & te_t) and not (va_t & te_t)
    for u in range(5):
        base = 100 * u
        assert (base + 11 + 1) in te_t and (base + 10 + 1) in va_t        # +1 padding shift
    for hist, tgt in va:                                                  # val history never contains test target
        assert tgt not in hist


def test_legacy_leave_one_out_builder_unchanged():
    seqs = [(0, list(range(10)))]
    tr, te = build_leave_one_out_examples(seqs, seq_len=6, min_seq_len=3)
    assert len(te) == 1 and te[0][1] == 10 and len(tr) == 10 - 1 - 3


# ---------------------------------------------------------------- end-to-end workflow
@pytest.fixture(scope="module")
def smoke_run(tmp_path_factory):
    out = str(tmp_path_factory.mktemp("guided_smoke"))
    cfg = smoke_cfg()
    data = make_data(cfg)
    for s in cfg.seeds:
        run_seed(cfg, s, out, data=data)
    run_benchmark(cfg, out)
    summary = run_aggregate(cfg, out)
    return cfg, out, summary, data


def test_workflow_outputs_exist_and_record_thresholds(smoke_run):
    cfg, out, summary, _ = smoke_run
    for f in ["seed0.json", "seed1.json", "efficiency_seed0.json", "guided_candidates.csv", "guided_ablation.csv",
              "guided_significance.csv", "guided_summary.json", "guided_selection.json"]:
        assert os.path.exists(os.path.join(out, f)), f
    s0 = json.load(open(os.path.join(out, "seed0.json")))
    assert s0["config"]["thresholds_recorded"] == {"hit_abs": 0.02, "ndcg_abs": 0.02, "hit_rel": None, "ndcg_rel": None}
    assert s0["config"]["recovery_recorded"]["max_steps"] == 20
    assert summary["thresholds"]["hit_abs"] == 0.02
    names = [c["name"] for c in s0["candidates"]]
    assert {"struct@0.5", "struct@0.8", "quant", "distilled", "combined"} <= set(names)
    for c in s0["candidates"]:
        assert c["status"] in ("accepted", "accepted_after_recovery", "rejected")
        assert os.path.exists(os.path.join(out, c["checkpoint_pre"]))
        assert set(c["pre"]) == {"val", "test", "decision"} and "efficiency" in c
        if c["recovery"]["attempted"]:
            assert c["checkpoint_recovered"] != c["checkpoint_pre"] and os.path.exists(os.path.join(out, c["checkpoint_recovered"]))
            assert c["recovery"]["history"][0]["step"] == 0
        if c["status"] == "rejected":
            assert c["final"]["acceptable"] is False
    assert s0["ablation"]["rows"], "fine-tuning ablation rows missing"
    assert {"baseline_original", "baseline_extra_at_best_step", "compressed_no_recovery",
            "compressed_recovered"} <= set(s0["ablation"]["rows"][0])


def test_selection_consistent_with_constraints(smoke_run):
    _, out, summary, _ = smoke_run
    sel = summary["selection"]
    assert sel["any_acceptable"] == (len(sel["acceptable"]) > 0)
    if sel["any_acceptable"]:
        assert sel["recommended"] in sel["acceptable"] and sel["recommended"] in sel["pareto"]
    else:
        assert sel["recommended"] is None and sel["closest"]


def test_resume_skips_complete_seed_and_never_overwrites_baseline(smoke_run):
    cfg, out, _, data = smoke_run
    p = os.path.join(out, "seed0.json")
    m0 = os.path.getmtime(p)
    time.sleep(0.05)
    run_seed(cfg, 0, out, data=data, resume=True)
    assert os.path.getmtime(p) == m0


def test_interrupted_run_reuses_baseline_checkpoint(smoke_run):
    cfg, out, _, data = smoke_run
    s1 = json.load(open(os.path.join(out, "seed1.json")))
    assert not os.path.isabs(s1["baseline"]["checkpoint"]), "stored checkpoint paths must be relative"
    ck = os.path.join(out, s1["baseline"]["checkpoint"])
    m_before = os.path.getmtime(ck)
    os.remove(os.path.join(out, "seed1.json"))               # simulate crash before the result was written
    time.sleep(0.05)
    again = run_seed(cfg, 1, out, data=data, resume=True)
    assert os.path.getmtime(ck) == m_before, "baseline checkpoint must not be overwritten"
    assert again["baseline"]["val"] == s1["baseline"]["val"], "reloaded baseline must evaluate identically"


def test_every_model_scored_on_identical_candidates(smoke_run):
    import torch
    _, out, _, data = smoke_run
    again = make_data(smoke_cfg())
    for a, b in zip(data[1], again[1]):
        assert all(torch.equal(x, y) for x, y in zip(a, b))


def test_aggregate_missing_results_is_clear_error(tmp_path):
    with pytest.raises(FileNotFoundError):
        run_aggregate(smoke_cfg(), str(tmp_path))


def test_impossible_thresholds_reject_and_report_closest(tmp_path):
    cfg = smoke_cfg(seeds=[0], candidates=["struct@0.5", "struct@0.8"], ablation_families=[])
    cfg.guided = {"k": 10, "thresholds": {"hit_abs": 0.0, "ndcg_abs": 0.0},
                  "recovery": {"max_steps": 10, "eval_every": 5, "patience": 1, "lr": 1e-3}}
    out = str(tmp_path)
    run_seed(cfg, 0, out)
    summary = run_aggregate(cfg, out)
    sel = summary["selection"]
    assert summary["thresholds"]["hit_abs"] == 0.0           # never silently relaxed
    assert sel["any_acceptable"] == bool(sel["acceptable"])
    if not sel["any_acceptable"]:
        assert sel["recommended"] is None and len(sel["closest"]) >= 1


def test_invalid_experiment_config_fails_fast(tmp_path):
    bad = json.load(open(SMOKE))
    bad["guided"]["thresholds"]["hit_abs"] = -0.5
    p = tmp_path / "bad.json"
    p.write_text(json.dumps(bad))
    with pytest.raises(ValueError):
        ExperimentConfig.from_json(str(p))


# ---------------------------------------------------------------- original workflow untouched
def test_original_pipeline_still_runs_without_touching_results(tmp_path):
    import experiments.run_baselines as ra
    res_dir = ra.RESULTS_DIR
    snapshot = {f: os.path.getmtime(os.path.join(res_dir, f)) for f in os.listdir(res_dir)
                if os.path.isfile(os.path.join(res_dir, f))}
    names = ["RESULTS_DIR", "STEPS_BASELINE", "STEPS_UNSTRUCT_FINETUNE", "UNSTRUCT_PRUNE_ROUNDS", "STEPS_STRUCT_FINETUNE",
             "STEPS_SWEEP_FINETUNE", "STEPS_DISTILL", "STEPS_COMBINED_FINETUNE", "SEEDS", "STRUCT_SWEEP_RATIOS", "N_USERS"]
    saved = {k: getattr(ra, k) for k in names}
    try:
        ra.RESULTS_DIR = str(tmp_path)
        ra.STEPS_BASELINE, ra.STEPS_UNSTRUCT_FINETUNE, ra.UNSTRUCT_PRUNE_ROUNDS = 3, 2, 2
        ra.STEPS_STRUCT_FINETUNE, ra.STEPS_SWEEP_FINETUNE, ra.STEPS_DISTILL, ra.STEPS_COMBINED_FINETUNE = 2, 2, 3, 2
        ra.SEEDS, ra.STRUCT_SWEEP_RATIOS, ra.N_USERS = [0, 1], [0.5], 200
        results_df, sweep_df, sig_df, meta = ra.main()
    finally:
        for k, v in saved.items():
            setattr(ra, k, v)
    assert len(results_df) == 8 and (tmp_path / "benchmark_results.csv").exists()
    for f, m in snapshot.items():
        assert os.path.getmtime(os.path.join(res_dir, f)) == m, f"{f} was modified by the legacy smoke run"
