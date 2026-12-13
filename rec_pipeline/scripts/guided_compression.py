"""
Accuracy-Guided Compression with Fast Model Recovery -- core logic.

This module is deliberately model-agnostic: it only needs callables

    eval_val(model)  -> {"HitRate@10": ..., "NDCG@10": ..., ...}   (validation split)
    eval_test(model) -> same keys                                   (held-out test split; REPORTING ONLY)
    finetune_chunk(model, n_steps) -> None                          (trains in place for n_steps)

so every decision/recovery/rollback/selection behaviour can be unit-tested
without training real models. `scripts/guided_experiment.py` wires these
callables to the repo's existing training (`train_model`), evaluation
(`evaluate_ranking`), pruning, quantization and benchmark utilities.

Protocol guarantees
-------------------
* Acceptance decisions, recovery early-stopping, and recovery-checkpoint
  selection use ONLY validation metrics. Test metrics are computed and
  stored for reporting but never feed back into any decision.
* The original compressed checkpoint ("pre" stage) is never overwritten by
  the recovered one ("recovered" stage); the baseline checkpoint is never
  overwritten (CheckpointStore refuses unless overwrite=True).
* A failed recovery never replaces the last acceptable model: the candidate
  is rejected and the controller reports a rollback target (or None).
* Thresholds are fixed by configuration *before* any candidate is
  evaluated and are written verbatim into the experiment output.
"""
from __future__ import annotations

import copy
import json
import math
import os
import tempfile
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence

import torch
import torch.nn as nn

Metrics = Dict[str, float]


# ----------------------------------------------------------------------------
# Configuration
# ----------------------------------------------------------------------------
@dataclass
class QualityThresholds:
    """
    Maximum tolerated quality loss relative to the baseline, per metric.

    loss_abs = baseline - candidate        (metrics are higher-is-better)
    loss_rel = loss_abs / baseline         (None when baseline == 0)

    A metric constraint is satisfied when loss_abs <= *_abs AND (if a
    relative threshold is configured) loss_rel <= *_rel. Defaults are
    absolute-only: 0.02 on Hit Rate@10 and 0.02 on NDCG@10, i.e. "lose at
    most two points". They were chosen a priori as a round, conventional
    tolerance (~3% of the baseline Hit Rate) and are NOT tuned to results.
    """
    hit_abs: float = 0.02
    ndcg_abs: float = 0.02
    hit_rel: Optional[float] = None
    ndcg_rel: Optional[float] = None

    def validate(self) -> None:
        for name in ("hit_abs", "ndcg_abs", "hit_rel", "ndcg_rel"):
            v = getattr(self, name)
            if v is None:
                continue
            if not isinstance(v, (int, float)) or isinstance(v, bool) or not math.isfinite(v):
                raise ValueError(f"threshold {name}={v!r} must be a finite number")
            if v < 0:
                raise ValueError(f"threshold {name}={v!r} must be >= 0")
        if self.hit_abs is None or self.ndcg_abs is None:
            raise ValueError("hit_abs and ndcg_abs are required (use a large value to disable)")


@dataclass
class RecoveryConfig:
    enabled: bool = True
    lr: float = 5e-4
    max_steps: int = 100          # total fine-tuning budget (optimizer steps)
    eval_every: int = 25          # validation check interval; budget is chunked by this
    patience: int = 2             # consecutive non-improving validation checks tolerated
    min_delta: float = 1e-4       # minimum improvement of the monitor to reset patience
    stop_when_acceptable: bool = True

    def validate(self) -> None:
        if self.lr <= 0 or not math.isfinite(self.lr):
            raise ValueError(f"recovery.lr={self.lr!r} must be positive and finite")
        if self.max_steps < 0 or self.eval_every <= 0:
            raise ValueError("recovery.max_steps must be >= 0 and eval_every > 0")
        if self.patience < 1:
            raise ValueError("recovery.patience must be >= 1")
        if self.min_delta < 0:
            raise ValueError("recovery.min_delta must be >= 0")


@dataclass
class GuidedConfig:
    k: int = 10
    thresholds: QualityThresholds = field(default_factory=QualityThresholds)
    recovery: RecoveryConfig = field(default_factory=RecoveryConfig)
    continue_after_accept: bool = True   # keep searching candidates after one is accepted
    selection_rule: str = "min_flops"    # "min_flops" | "max_quality" (among acceptable candidates)

    @property
    def hit_key(self) -> str:
        return f"HitRate@{self.k}"

    @property
    def ndcg_key(self) -> str:
        return f"NDCG@{self.k}"

    def validate(self) -> None:
        self.thresholds.validate()
        self.recovery.validate()
        if self.k <= 0:
            raise ValueError("k must be positive")
        if self.selection_rule not in ("min_flops", "max_quality"):
            raise ValueError(f"unknown selection_rule {self.selection_rule!r}")

    @staticmethod
    def from_dict(d: Dict[str, Any]) -> "GuidedConfig":
        d = dict(d)
        cfg = GuidedConfig(
            thresholds=QualityThresholds(**d.pop("thresholds", {})),
            recovery=RecoveryConfig(**d.pop("recovery", {})),
            **d,
        )
        cfg.validate()
        return cfg


# ----------------------------------------------------------------------------
# Quality loss + decision rule (Steps C / D)
# ----------------------------------------------------------------------------
def quality_loss(baseline: float, candidate: float):
    """Absolute and relative loss for a higher-is-better metric."""
    abs_loss = baseline - candidate
    rel_loss = abs_loss / baseline if baseline > 0 else None
    return abs_loss, rel_loss


@dataclass
class Decision:
    acceptable: bool
    per_metric: Dict[str, Dict[str, Any]]
    violations: List[str]
    max_margin: float  # max over metrics of (abs_loss - abs_threshold); <= 0 means within budget

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def check_constraints(baseline: Metrics, candidate: Metrics, cfg: GuidedConfig) -> Decision:
    thr = cfg.thresholds
    spec = {
        "hit": (cfg.hit_key, thr.hit_abs, thr.hit_rel),
        "ndcg": (cfg.ndcg_key, thr.ndcg_abs, thr.ndcg_rel),
    }
    per_metric: Dict[str, Dict[str, Any]] = {}
    violations: List[str] = []
    margins: List[float] = []
    eps = 1e-12
    for tag, (key, t_abs, t_rel) in spec.items():
        if key not in baseline or key not in candidate:
            raise KeyError(f"metric {key!r} missing from baseline/candidate metrics")
        b, c = float(baseline[key]), float(candidate[key])
        if not (math.isfinite(b) and math.isfinite(c)):
            # A non-finite candidate metric can never be accepted.
            per_metric[tag] = dict(metric=key, baseline=b, candidate=c, loss_abs=float("inf"), loss_rel=None,
                                   threshold_abs=t_abs, threshold_rel=t_rel, ok=False)
            violations.append(f"{key}: non-finite metric")
            margins.append(float("inf"))
            continue
        l_abs, l_rel = quality_loss(b, c)
        ok_abs = l_abs <= t_abs + eps
        ok_rel = True if t_rel is None else (l_rel is not None and l_rel <= t_rel + eps)
        ok = bool(ok_abs and ok_rel)
        per_metric[tag] = dict(metric=key, baseline=b, candidate=c, loss_abs=l_abs, loss_rel=l_rel,
                               threshold_abs=t_abs, threshold_rel=t_rel, ok=ok)
        if not ok_abs:
            violations.append(f"{key}: abs loss {l_abs:.4f} > {t_abs:.4f}")
        if not ok_rel:
            violations.append(f"{key}: rel loss {l_rel} > {t_rel}")
        margins.append(l_abs - t_abs)
    return Decision(acceptable=not violations, per_metric=per_metric, violations=violations,
                    max_margin=max(margins))


def monitor_score(m: Metrics, cfg: GuidedConfig) -> float:
    """Scalar used to rank checkpoints during recovery: mean of Hit Rate and NDCG."""
    return 0.5 * (float(m[cfg.hit_key]) + float(m[cfg.ndcg_key]))


# ----------------------------------------------------------------------------
# Checkpoint store
# ----------------------------------------------------------------------------
class CheckpointStore:
    """Whole-module checkpoints (structured pruning changes layer shapes, so a
    plain state_dict can't be reloaded without the architecture). Writes are
    atomic, and existing files are never overwritten unless overwrite=True."""

    def __init__(self, root: str):
        self.root = root
        os.makedirs(root, exist_ok=True)

    def path(self, name: str, stage: str) -> str:
        safe = name.replace("/", "_").replace("@", "_at_").replace(" ", "_")
        return os.path.join(self.root, f"{safe}__{stage}.pt")

    def exists(self, name: str, stage: str) -> bool:
        return os.path.exists(self.path(name, stage))

    def save(self, model: nn.Module, name: str, stage: str, overwrite: bool = False,
             extra: Optional[Dict[str, Any]] = None) -> str:
        p = self.path(name, stage)
        if os.path.exists(p) and not overwrite:
            raise FileExistsError(f"refusing to overwrite existing checkpoint {p}")
        fd, tmp = tempfile.mkstemp(dir=self.root, suffix=".tmp")
        os.close(fd)
        try:
            torch.save({"model": model, "extra": extra or {}}, tmp)
            os.replace(tmp, p)
        finally:
            if os.path.exists(tmp):
                os.remove(tmp)
        return p

    def load(self, path: str):
        if not os.path.exists(path):
            raise FileNotFoundError(f"checkpoint not found: {path}")
        blob = torch.load(path, map_location="cpu", weights_only=False)
        return blob["model"], blob.get("extra", {})


# ----------------------------------------------------------------------------
# Recovery (Steps D / E)
# ----------------------------------------------------------------------------
@dataclass
class RecoveryResult:
    attempted: bool
    success: bool
    stop_reason: str
    steps_used: int
    best_step: int
    history: List[Dict[str, Any]]
    model: Optional[nn.Module]
    val_metrics: Optional[Metrics]
    decision: Optional[Decision]

    def summary(self) -> Dict[str, Any]:
        return dict(attempted=self.attempted, success=self.success, stop_reason=self.stop_reason,
                    steps_used=self.steps_used, best_step=self.best_step, history=self.history,
                    val_metrics=self.val_metrics,
                    decision=self.decision.to_dict() if self.decision else None)


def _params_finite(model: nn.Module) -> bool:
    return all(bool(torch.isfinite(p).all()) for p in model.parameters())


def run_recovery(
    model: nn.Module,
    baseline_val: Metrics,
    eval_val: Callable[[nn.Module], Metrics],
    finetune_chunk: Callable[[nn.Module, int], None],
    cfg: GuidedConfig,
    stop_when_acceptable: Optional[bool] = None,
    use_patience: bool = True,
) -> RecoveryResult:
    """
    Fine-tune a copy of `model` in chunks of `recovery.eval_every` steps,
    validating after each chunk. The input model is never modified.

    Returned model = the best *validation* snapshot (step 0 = the pre-recovery
    starting point is included, so recovery can never return something worse
    than where it began on the monitor). Among snapshots that satisfy the
    quality constraints the best monitor wins; if none satisfy them, the
    best-monitor snapshot overall is returned with success=False.
    """
    rc = cfg.recovery
    if stop_when_acceptable is None:
        stop_when_acceptable = rc.stop_when_acceptable
    if not rc.enabled:
        return RecoveryResult(False, False, "disabled", 0, 0, [], None, None, None)

    work = copy.deepcopy(model)
    history: List[Dict[str, Any]] = []
    best_any = None   # (monitor, step, state, metrics, decision)
    best_ok = None

    def record(step: int):
        nonlocal best_any, best_ok
        m = eval_val(work)
        d = check_constraints(baseline_val, m, cfg)
        mon = monitor_score(m, cfg)
        history.append(dict(step=step, val=dict(m), acceptable=d.acceptable, monitor=mon,
                            max_margin=d.max_margin))
        snap = (mon, step, copy.deepcopy(work), m, d)
        if best_any is None or mon > best_any[0]:
            best_any = snap
        if d.acceptable and (best_ok is None or mon > best_ok[0]):
            best_ok = snap
        return mon, d

    mon0, d0 = record(0)
    best_monitor = mon0
    no_improve = 0
    steps_done = 0
    reason = "max_steps"
    if stop_when_acceptable and d0.acceptable:
        reason = "acceptable"
    else:
        while steps_done < rc.max_steps:
            n = min(rc.eval_every, rc.max_steps - steps_done)
            finetune_chunk(work, n)
            steps_done += n
            if not _params_finite(work):
                reason = "diverged"
                history.append(dict(step=steps_done, val=None, acceptable=False, monitor=None, max_margin=None,
                                    note="non-finite parameters; chunk discarded"))
                break
            mon, d = record(steps_done)
            if mon > best_monitor + rc.min_delta:
                best_monitor, no_improve = mon, 0
            else:
                no_improve += 1
            if stop_when_acceptable and d.acceptable:
                reason = "acceptable"
                break
            if use_patience and no_improve >= rc.patience:
                reason = "patience"
                break

    chosen = best_ok if best_ok is not None else best_any
    _, step, state, m, d = chosen
    return RecoveryResult(attempted=True, success=d.acceptable, stop_reason=reason, steps_used=steps_done,
                          best_step=step, history=history, model=state, val_metrics=m, decision=d)


# ----------------------------------------------------------------------------
# Controller: ties Steps B-E together with rollback semantics
# ----------------------------------------------------------------------------
def _dominates(a: Dict[str, float], b: Dict[str, float]) -> bool:
    """a dominates b: quality >= and cost <= with at least one strict."""
    ge = a["score"] >= b["score"] and a["flops"] <= b["flops"]
    strict = a["score"] > b["score"] or a["flops"] < b["flops"]
    return bool(ge and strict)


class AccuracyGuidedController:
    """
    Processes compression candidates one at a time against a fixed baseline.

    `last_acceptable` is the most recent acceptable candidate that is not
    Pareto-dominated (validation quality vs dense FLOPs) by the previous
    `last_acceptable`. A candidate that fails -- even after recovery -- is
    rejected and can never displace it; the controller reports the rollback
    target (or None when no acceptable candidate exists yet).
    """

    def __init__(self, cfg: GuidedConfig, store: CheckpointStore, baseline_val: Metrics):
        cfg.validate()
        self.cfg = cfg
        self.store = store
        self.baseline_val = dict(baseline_val)
        self.last_acceptable: Optional[Dict[str, Any]] = None
        self.events: List[Dict[str, Any]] = []
        self._accepted_once = False

    def should_continue(self) -> bool:
        return self.cfg.continue_after_accept or not self._accepted_once

    def process(
        self,
        name: str,
        model: nn.Module,
        eval_val: Callable[[nn.Module], Metrics],
        eval_test: Callable[[nn.Module], Metrics],
        finetune_chunk: Callable[[nn.Module, int], None],
        efficiency: Dict[str, float],
        ckpt_extra: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        cfg = self.cfg
        pre_path = self.store.save(model, name, "pre", overwrite=True, extra=ckpt_extra)  # original compressed ckpt, kept
        pre_val = eval_val(model)
        pre_test = eval_test(model)          # reporting only
        pre_dec = check_constraints(self.baseline_val, pre_val, cfg)

        rec_summary = dict(attempted=False)
        post_val = post_test = post_dec = None
        rec_path = None
        final_stage = "pre"
        final_val, final_dec = pre_val, pre_dec

        if pre_dec.acceptable:
            status = "accepted"
        else:
            rr = run_recovery(model, self.baseline_val, eval_val, finetune_chunk, cfg)
            rec_summary = rr.summary()
            if rr.attempted and rr.model is not None:
                # Persist the recovered snapshot in a separate file; "pre" is untouched.
                rec_path = self.store.save(rr.model, name, "recovered", overwrite=True, extra=ckpt_extra)
                post_val = rr.val_metrics
                post_test = eval_test(rr.model)   # reporting only
                post_dec = rr.decision
                final_stage, final_val, final_dec = "recovered", post_val, post_dec
            status = "accepted_after_recovery" if (rr.attempted and rr.success) else "rejected"

        rollback = None
        score = monitor_score(final_val, cfg)
        cand_point = dict(name=name, score=score, flops=float(efficiency.get("dense_flops", math.inf)))
        if status == "rejected":
            if self.last_acceptable is not None:
                rollback = dict(name=self.last_acceptable["name"], path=self.last_acceptable["path"])
            self.events.append(dict(event="rejected", candidate=name,
                                    rolled_back_to=rollback["name"] if rollback else None,
                                    violations=final_dec.violations))
        else:
            self._accepted_once = True
            path = rec_path if final_stage == "recovered" else pre_path
            if self.last_acceptable is None or not _dominates(self.last_acceptable["point"], cand_point):
                self.last_acceptable = dict(name=name, path=path, stage=final_stage, point=cand_point,
                                            val_metrics=dict(final_val))
                self.events.append(dict(event="new_last_acceptable", candidate=name, stage=final_stage))
            else:
                self.events.append(dict(event="kept_previous_acceptable", candidate=name,
                                        reason="candidate Pareto-dominated by previous acceptable"))

        return dict(
            name=name, status=status, final_stage=final_stage,
            pre=dict(val=dict(pre_val), test=dict(pre_test), decision=pre_dec.to_dict()),
            recovery=rec_summary,
            post=None if post_val is None else dict(val=dict(post_val), test=dict(post_test),
                                                    decision=post_dec.to_dict()),
            final=dict(stage=final_stage, val=dict(final_val), decision=final_dec.to_dict(),
                       acceptable=bool(final_dec.acceptable)),
            checkpoint_pre=pre_path, checkpoint_recovered=rec_path,
            rollback=rollback, efficiency=dict(efficiency),
        )


# ----------------------------------------------------------------------------
# Model selection over (aggregated) candidates
# ----------------------------------------------------------------------------
def pareto_front(points: Sequence[Dict[str, float]], maximize: Sequence[str], minimize: Sequence[str]) -> List[int]:
    """Indices of non-dominated points."""
    def dominates(a, b):
        ge = all(a[k] >= b[k] for k in maximize) and all(a[k] <= b[k] for k in minimize)
        strict = any(a[k] > b[k] for k in maximize) or any(a[k] < b[k] for k in minimize)
        return ge and strict
    front = []
    for i, p in enumerate(points):
        if not any(dominates(q, p) for j, q in enumerate(points) if j != i):
            front.append(i)
    return front


def select_models(rows: List[Dict[str, Any]], cfg: GuidedConfig, top_closest: int = 3) -> Dict[str, Any]:
    """
    rows: one dict per candidate with at least
        name, accepted (bool), val_score (float), dense_flops (float), max_margin (float)
        (optional) model_size_mb -> enables the second Pareto view that includes model size
    Selection is based on the *explicit quality constraints* (accepted) first,
    then the configured efficiency rule among the Pareto-optimal accepted
    candidates (validation quality vs dense FLOPs). Thresholds are never relaxed.
    """
    accepted = [r for r in rows if r["accepted"]]
    if not accepted:
        closest = sorted(rows, key=lambda r: r["max_margin"])[:top_closest]
        return dict(any_acceptable=False, acceptable=[], pareto=[], pareto_with_model_size=[], recommended=None,
                    rule=cfg.selection_rule, closest=[r["name"] for r in closest],
                    message="No configuration satisfied the configured quality constraints; "
                            "thresholds were NOT relaxed. Closest candidates listed.")
    idx = pareto_front([dict(q=r["val_score"], c=r["dense_flops"]) for r in accepted], ["q"], ["c"])
    front = [accepted[i] for i in idx]
    # Second view: also treat model size as a cost, so e.g. a quantized model that ties its FP32 twin on
    # dense FLOPs/quality but is 4x smaller is not hidden. (Reported only; the rule below uses `front`.)
    pareto_with_size: List[str] = []
    if all("model_size_mb" in r for r in accepted):
        i2 = pareto_front([dict(q=r["val_score"], c=r["dense_flops"], s=r["model_size_mb"]) for r in accepted],
                          ["q"], ["c", "s"])
        pareto_with_size = [accepted[i]["name"] for i in i2]
    if cfg.selection_rule == "min_flops":
        rec = min(front, key=lambda r: (r["dense_flops"], -r["val_score"]))
    else:
        rec = max(front, key=lambda r: (r["val_score"], -r["dense_flops"]))
    return dict(any_acceptable=True, acceptable=[r["name"] for r in accepted],
                pareto=[r["name"] for r in front], pareto_with_model_size=pareto_with_size,
                recommended=rec["name"], rule=cfg.selection_rule,
                closest=[], message=f"recommended by rule '{cfg.selection_rule}' among Pareto-optimal acceptable candidates")


# ----------------------------------------------------------------------------
# Small IO helpers
# ----------------------------------------------------------------------------
def to_jsonable(o: Any) -> Any:
    if isinstance(o, dict):
        return {str(k): to_jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [to_jsonable(v) for v in o]
    if isinstance(o, float):
        return o if math.isfinite(o) else (None if math.isnan(o) else ("inf" if o > 0 else "-inf"))
    if hasattr(o, "item") and not isinstance(o, (str, bytes)):
        try:
            return to_jsonable(o.item())
        except Exception:
            pass
    return o


def write_json_atomic(obj: Any, path: str) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=os.path.dirname(path) or ".", suffix=".tmp")
    with os.fdopen(fd, "w") as f:
        json.dump(to_jsonable(obj), f, indent=2)
    os.replace(tmp, path)
