"""Unit tests for the accuracy-guided controller using tiny fake 'models' whose quality is a
single parameter, so decisions / recovery / rollback / selection are fully deterministic."""
import math
import pytest
import torch
import torch.nn as nn

from scripts.guided_compression import (
    AccuracyGuidedController, CheckpointStore, GuidedConfig, QualityThresholds, RecoveryConfig,
    check_constraints, pareto_front, quality_loss, run_recovery, select_models,
)

BASE = {"HitRate@10": 0.70, "NDCG@10": 0.50}


class Dummy(nn.Module):
    def __init__(self, q):
        super().__init__()
        self.q = nn.Parameter(torch.tensor(float(q)))

    def forward(self, x):
        return x


def metrics(m):                       # quality is a deterministic function of the parameter
    return {"HitRate@10": float(m.q), "NDCG@10": float(m.q) - 0.2}


def cfg(**kw):
    rec = kw.pop("recovery", RecoveryConfig(max_steps=40, eval_every=10, patience=2))
    thr = kw.pop("thresholds", QualityThresholds(hit_abs=0.02, ndcg_abs=0.02))
    return GuidedConfig(k=10, thresholds=thr, recovery=rec, **kw)


def improving(per_step):
    def ft(m, n):
        m.q.data += per_step * n
    return ft


def noop(m, n):
    pass


# ---------------------------------------------------------------- thresholds / decision rule
def test_quality_loss_abs_and_rel():
    a, r = quality_loss(0.7, 0.6)
    assert a == pytest.approx(0.1) and r == pytest.approx(0.1 / 0.7)
    assert quality_loss(0.0, 0.1)[1] is None


def test_boundary_loss_exactly_at_threshold_is_acceptable():
    d = check_constraints(BASE, {"HitRate@10": 0.68, "NDCG@10": 0.48}, cfg())
    assert d.acceptable and d.violations == []


def test_separate_thresholds_per_metric():
    c = cfg(thresholds=QualityThresholds(hit_abs=0.05, ndcg_abs=0.01))
    d = check_constraints(BASE, {"HitRate@10": 0.66, "NDCG@10": 0.48}, c)   # hit loss .04 ok, ndcg loss .02 bad
    assert not d.acceptable
    assert d.per_metric["hit"]["ok"] and not d.per_metric["ndcg"]["ok"]
    assert len(d.violations) == 1 and "NDCG" in d.violations[0]


def test_relative_threshold_enforced():
    c = cfg(thresholds=QualityThresholds(hit_abs=0.05, ndcg_abs=0.05, hit_rel=0.01))
    d = check_constraints(BASE, {"HitRate@10": 0.68, "NDCG@10": 0.48}, c)   # abs ok, rel .0286 > .01
    assert not d.acceptable and any("rel" in v for v in d.violations)


def test_quality_improvement_is_negative_loss_and_acceptable():
    d = check_constraints(BASE, {"HitRate@10": 0.75, "NDCG@10": 0.55}, cfg())
    assert d.acceptable and d.per_metric["hit"]["loss_abs"] < 0


def test_nonfinite_candidate_metric_never_accepted():
    d = check_constraints(BASE, {"HitRate@10": float("nan"), "NDCG@10": 0.5}, cfg())
    assert not d.acceptable


@pytest.mark.parametrize("bad", [-0.1, float("nan"), float("inf"), True])
def test_invalid_thresholds_rejected(bad):
    with pytest.raises(ValueError):
        QualityThresholds(hit_abs=bad).validate()


def test_invalid_config_rejected():
    with pytest.raises(ValueError):
        GuidedConfig.from_dict({"thresholds": {"ndcg_abs": -1}})
    with pytest.raises(ValueError):
        GuidedConfig.from_dict({"selection_rule": "smallest_is_best"})
    with pytest.raises(ValueError):
        GuidedConfig.from_dict({"recovery": {"lr": 0}})
    with pytest.raises(ValueError):
        GuidedConfig.from_dict({"recovery": {"eval_every": 0}})


def test_config_defaults_documented_and_roundtrip():
    c = GuidedConfig.from_dict({})
    assert c.thresholds.hit_abs == 0.02 and c.thresholds.ndcg_abs == 0.02
    assert c.hit_key == "HitRate@10" and c.ndcg_key == "NDCG@10"


# ---------------------------------------------------------------- recovery
def test_recovery_success_stops_when_acceptable_and_leaves_input_untouched():
    m = Dummy(0.60)
    rr = run_recovery(m, BASE, metrics, improving(0.004), cfg())
    assert rr.success and rr.stop_reason == "acceptable"
    assert rr.steps_used == 20 and rr.best_step == 20
    assert float(rr.model.q) == pytest.approx(0.68)
    assert float(m.q) == pytest.approx(0.60), "input model must not be modified"
    assert [h["step"] for h in rr.history] == [0, 10, 20]


def test_recovery_failure_returns_best_snapshot_and_flags_failure():
    m = Dummy(0.60)
    rr = run_recovery(m, BASE, metrics, noop, cfg())
    assert not rr.success and rr.stop_reason == "patience"
    assert rr.steps_used == 20            # patience=2 non-improving checks
    assert rr.best_step == 0 and float(rr.model.q) == pytest.approx(0.60)


def test_recovery_max_steps_when_slowly_improving():
    rr = run_recovery(Dummy(0.50), BASE, metrics, improving(0.001), cfg())
    assert not rr.success and rr.stop_reason == "max_steps" and rr.steps_used == 40
    assert rr.best_step == 40


def test_recovery_prefers_acceptable_snapshot_over_later_better_monitor_state():
    seq = iter([0.69, 0.50, 0.50, 0.50])

    def ft(m, n):
        m.q.data.fill_(next(seq))

    rr = run_recovery(Dummy(0.60), BASE, metrics, ft, cfg(), stop_when_acceptable=False, use_patience=False)
    assert rr.success and rr.best_step == 10 and float(rr.model.q) == pytest.approx(0.69)


def test_recovery_never_worse_than_start_on_monitor():
    seq = iter([0.40, 0.30, 0.20, 0.10])

    def ft(m, n):
        m.q.data.fill_(next(seq))

    rr = run_recovery(Dummy(0.60), BASE, metrics, ft, cfg(), use_patience=False)
    assert rr.best_step == 0 and float(rr.model.q) == pytest.approx(0.60)


def test_recovery_divergence_is_discarded():
    def ft(m, n):
        m.q.data.fill_(float("nan"))

    rr = run_recovery(Dummy(0.60), BASE, metrics, ft, cfg())
    assert rr.stop_reason == "diverged" and not rr.success
    assert rr.best_step == 0 and math.isfinite(float(rr.model.q))


def test_recovery_disabled():
    rr = run_recovery(Dummy(0.6), BASE, metrics, improving(1), cfg(recovery=RecoveryConfig(enabled=False)))
    assert not rr.attempted and rr.model is None


def test_recovery_already_acceptable_start_stops_immediately():
    rr = run_recovery(Dummy(0.69), BASE, metrics, improving(1), cfg())
    assert rr.success and rr.steps_used == 0 and rr.stop_reason == "acceptable"


# ---------------------------------------------------------------- controller / checkpoints / rollback
def make_ctrl(tmp_path, **kw):
    return AccuracyGuidedController(cfg(**kw), CheckpointStore(str(tmp_path / "ck")), BASE)


def run(ctrl, name, q, ft=noop, flops=100.0, test_fn=None):
    return ctrl.process(name, Dummy(q), metrics, test_fn or metrics, ft, {"dense_flops": flops})


def test_accept_without_recovery(tmp_path):
    c = make_ctrl(tmp_path)
    r = run(c, "A", 0.69)
    assert r["status"] == "accepted" and not r["recovery"]["attempted"] and r["post"] is None
    assert c.last_acceptable["name"] == "A"


def test_accept_after_recovery_keeps_original_and_saves_recovered(tmp_path):
    c = make_ctrl(tmp_path)
    r = run(c, "A", 0.60, improving(0.004))
    assert r["status"] == "accepted_after_recovery" and r["final_stage"] == "recovered"
    assert r["checkpoint_pre"] != r["checkpoint_recovered"]
    pre, _ = c.store.load(r["checkpoint_pre"])
    rec, _ = c.store.load(r["checkpoint_recovered"])
    assert float(pre.q) == pytest.approx(0.60), "original compressed checkpoint must be preserved"
    assert float(rec.q) == pytest.approx(0.68)
    assert c.last_acceptable["path"] == r["checkpoint_recovered"]


def test_failed_recovery_without_prior_acceptable_is_rejected_no_rollback(tmp_path):
    c = make_ctrl(tmp_path)
    r = run(c, "bad", 0.50)
    assert r["status"] == "rejected" and r["rollback"] is None
    assert c.last_acceptable is None
    assert c.events[-1]["event"] == "rejected" and c.events[-1]["rolled_back_to"] is None


def test_failed_recovery_rolls_back_to_last_acceptable_and_never_replaces_it(tmp_path):
    c = make_ctrl(tmp_path)
    ok = run(c, "ok", 0.69)
    bad = run(c, "bad", 0.50)
    assert bad["status"] == "rejected"
    assert bad["rollback"]["name"] == "ok" and bad["rollback"]["path"] == ok["checkpoint_pre"]
    assert c.last_acceptable["name"] == "ok"
    m, _ = c.store.load(bad["rollback"]["path"])
    assert float(m.q) == pytest.approx(0.69), "rollback target must still be the acceptable model"


def test_dominated_acceptable_candidate_does_not_displace_last_acceptable(tmp_path):
    c = make_ctrl(tmp_path)
    run(c, "A", 0.69, flops=100)
    run(c, "C", 0.68, flops=200)            # worse quality AND more flops -> dominated
    assert c.last_acceptable["name"] == "A"
    assert c.events[-1]["event"] == "kept_previous_acceptable"
    run(c, "D", 0.685, flops=50)            # more compressed, trade-off -> becomes last acceptable
    assert c.last_acceptable["name"] == "D"


def test_decisions_do_not_depend_on_test_metrics(tmp_path):
    good_test = lambda m: {"HitRate@10": 0.99, "NDCG@10": 0.99}
    bad_test = lambda m: {"HitRate@10": 0.0, "NDCG@10": 0.0}
    r1 = run(make_ctrl(tmp_path / "a"), "X", 0.60, improving(0.004), test_fn=good_test)
    r2 = run(make_ctrl(tmp_path / "b"), "X", 0.60, improving(0.004), test_fn=bad_test)
    assert (r1["status"], r1["recovery"]["steps_used"], r1["recovery"]["best_step"]) == \
           (r2["status"], r2["recovery"]["steps_used"], r2["recovery"]["best_step"])
    r3 = run(make_ctrl(tmp_path / "c"), "Y", 0.50, test_fn=good_test)
    assert r3["status"] == "rejected"      # great test numbers cannot rescue a validation failure


def test_continue_after_accept_false_stops_search(tmp_path):
    c = make_ctrl(tmp_path, continue_after_accept=False)
    assert c.should_continue()
    run(c, "A", 0.69)
    assert not c.should_continue()
    assert make_ctrl(tmp_path / "x", continue_after_accept=True).should_continue()


def test_checkpoint_store_refuses_overwrite_and_reports_missing(tmp_path):
    s = CheckpointStore(str(tmp_path))
    s.save(Dummy(0.7), "baseline", "trained")
    with pytest.raises(FileExistsError):
        s.save(Dummy(0.1), "baseline", "trained")
    m, _ = s.load(s.path("baseline", "trained"))
    assert float(m.q) == pytest.approx(0.7)
    s.save(Dummy(0.2), "baseline", "trained", overwrite=True)      # only when explicitly requested
    with pytest.raises(FileNotFoundError):
        s.load(str(tmp_path / "nope.pt"))


# ---------------------------------------------------------------- selection
def row(name, acc, score, flops, margin=0.0):
    return dict(name=name, accepted=acc, val_score=score, dense_flops=flops, max_margin=margin)


def test_pareto_front_excludes_dominated():
    pts = [dict(q=0.6, c=100), dict(q=0.5, c=100), dict(q=0.6, c=50), dict(q=0.7, c=200)]
    assert sorted(pareto_front(pts, ["q"], ["c"])) == [2, 3]


def test_selection_min_flops_vs_max_quality():
    rows = [row("big", True, 0.60, 1000), row("mid", True, 0.58, 500), row("small", True, 0.55, 100),
            row("dominated", True, 0.50, 600), row("rejected", False, 0.40, 10, 0.1)]
    s = select_models(rows, cfg(selection_rule="min_flops"))
    assert s["recommended"] == "small" and "dominated" not in s["pareto"] and "rejected" not in s["acceptable"]
    s2 = select_models(rows, cfg(selection_rule="max_quality"))
    assert s2["recommended"] == "big"


def test_selection_none_acceptable_reports_closest_and_does_not_relax():
    rows = [row("a", False, 0.5, 10, 0.05), row("b", False, 0.4, 5, 0.01), row("c", False, 0.3, 1, 0.20)]
    s = select_models(rows, cfg())
    assert not s["any_acceptable"] and s["recommended"] is None
    assert s["closest"][0] == "b" and "NOT relaxed" in s["message"]


def test_selection_does_not_assume_smallest_is_best():
    rows = [row("tiny_rejected", False, 0.1, 1, 0.5), row("ok", True, 0.6, 300)]
    assert select_models(rows, cfg())["recommended"] == "ok"


def test_second_pareto_view_keeps_smaller_model_visible():
    # same quality and dense FLOPs, but 'int8' is 4x smaller: invisible to the 2-D front, visible with size
    rows = [dict(row("fp32", True, 0.60, 100), model_size_mb=4.0), dict(row("int8", True, 0.60, 100), model_size_mb=1.0)]
    s = select_models(rows, cfg())
    assert set(s["pareto"]) == {"fp32", "int8"}                  # tie in 2-D
    assert s["pareto_with_model_size"] == ["int8"]               # size breaks the tie
