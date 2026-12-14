"""
Accuracy-Guided Compression with Fast Model Recovery -- experiment driver.

Stages (each is resumable and writes machine-readable output under --out):

  train      per-seed: train/load baseline, run the controller over every
             compression candidate, run the fair fine-tuning ablation
             -> <out>/seed{S}.json, checkpoints under <out>/checkpoints/<fingerprint>/seed{S}/
  benchmark  seed-0 only: wall-clock latency/throughput at several batch sizes + peak
             memory for the baseline and each candidate's evaluated checkpoint
             -> <out>/efficiency_seed0.json
  aggregate  mean/std across seeds, aggregate acceptance decision, Pareto selection,
             paired tests -> guided_*.csv / guided_*.json
  all        train (all seeds) -> benchmark -> aggregate

Examples
  python experiments/run_guided.py --stage train --seeds 0
  python experiments/run_guided.py --stage benchmark
  python experiments/run_guided.py --stage aggregate
  python experiments/run_guided.py --stage all --config configs/guided_smoke.json --out /tmp/guided_smoke

Reuses (does not re-implement): data.dataset, models.prune.{structured_prune_model,iterative_prune},
models.quantize, models.flops, scripts.train_utils.{train_model,evaluate_ranking}, scripts.benchmark.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import platform
import sys
import time
import warnings
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Dict, List, Optional

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, PROJECT_ROOT)
os.environ["PYTHONPATH"] = PROJECT_ROOT + os.pathsep + os.environ.get("PYTHONPATH", "")

import numpy as np
import pandas as pd
import torch
from scipy import stats
from torch.utils.data import DataLoader

from recaccel.data.dataset import NextItemDataset, build_leave_two_out_examples
from recaccel.data.taobao_synthetic import build_sequences, generate_synthetic_taobao
from recaccel.models.flops import count_dense_flops, count_effective_flops
from recaccel.models.prune import apply_masks, iterative_prune, register_grad_hooks, structured_prune_model
from recaccel.models.quantize import fake_quantize_weights, quantize_dynamic_linear
from recaccel.models.recommender import SelfAttentionRecommender
from recaccel.benchmark import (
    count_nonzero_params, count_params, measure_latency_throughput_multi, measure_peak_memory_mb, model_size_mb,
)
from recaccel.guided.controller import (
    AccuracyGuidedController, CheckpointStore, GuidedConfig, check_constraints, run_recovery,
    select_models, write_json_atomic,
)
from recaccel.training import evaluate_ranking, train_model

DEVICE = "cpu"


# ----------------------------------------------------------------------------
# Experiment configuration
# ----------------------------------------------------------------------------
@dataclass
class ExperimentConfig:
    # data
    n_users: int = 900
    n_items: int = 400
    avg_events_per_user: int = 40
    max_seq_len: int = 60
    min_seq_len: int = 4
    seq_len: int = 30
    n_candidates: int = 30
    data_seed: int = 42
    # baseline / student architecture
    baseline_hidden: int = 48
    baseline_layers: int = 2
    baseline_heads: int = 4
    student_hidden: int = 16
    student_layers: int = 1
    student_heads: int = 2
    # training
    batch_size: int = 64
    steps_baseline: int = 200
    steps_distill: int = 200
    # candidates
    keep_ratios: List[float] = field(default_factory=lambda: [0.25, 0.4, 0.5, 0.65, 0.8])
    quant_struct_keep: float = 0.5
    combined_keep: float = 0.7
    unstructured_sparsity: float = 0.4
    unstructured_rounds: int = 3
    candidates: Optional[List[str]] = None            # None = all
    ablation_families: List[str] = field(default_factory=lambda: ["structured"])
    # seeds / benchmarking
    seeds: List[int] = field(default_factory=lambda: [0, 1, 2])
    bench_batch_sizes: List[int] = field(default_factory=lambda: [1, 32, 128])
    # guided controller (thresholds + recovery) -- recorded verbatim in outputs
    guided: Dict[str, Any] = field(default_factory=dict)

    def guided_config(self) -> GuidedConfig:
        return GuidedConfig.from_dict(self.guided)

    @staticmethod
    def from_json(path: str) -> "ExperimentConfig":
        with open(path) as f:
            d = json.load(f)
        cfg = ExperimentConfig(**d)
        cfg.guided_config()  # validates thresholds/recovery eagerly
        return cfg

    def fingerprint(self, seed: int) -> str:
        """Identifies everything a *baseline checkpoint* depends on."""
        keys = ["n_users", "n_items", "avg_events_per_user", "max_seq_len", "min_seq_len", "seq_len",
                "n_candidates", "data_seed", "baseline_hidden", "baseline_layers", "baseline_heads",
                "batch_size", "steps_baseline"]
        blob = json.dumps({k: getattr(self, k) for k in keys} | {"seed": seed}, sort_keys=True)
        return hashlib.sha1(blob.encode()).hexdigest()[:12]


def log(msg: str) -> None:
    print(f"[guided {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def to_plain(d):
    return json.loads(json.dumps(d))


def _rel(out_dir: str, p: Optional[str]) -> Optional[str]:
    """Checkpoint paths are stored relative to the output directory so result files are portable."""
    return None if p is None else (os.path.relpath(p, out_dir) if os.path.isabs(p) else p)


def _abs(out_dir: str, p: str) -> str:
    return p if os.path.isabs(p) else os.path.join(out_dir, p)


def hardware_info() -> Dict[str, Any]:
    return dict(platform=platform.platform(), processor=platform.processor() or "unknown",
                cpu_count=os.cpu_count(), torch_version=torch.__version__, torch_threads=torch.get_num_threads(),
                python=platform.python_version(), device=DEVICE,
                note="CPU-only sandbox; no GPU/TensorRT. Timings are specific to this machine.")


# ----------------------------------------------------------------------------
# Data (leakage-free leave-two-out: train / validation / test)
# ----------------------------------------------------------------------------
def make_data(cfg: ExperimentConfig):
    df = generate_synthetic_taobao(n_users=cfg.n_users, n_items=cfg.n_items,
                                   avg_events_per_user=cfg.avg_events_per_user, seed=cfg.data_seed)
    sequences = build_sequences(df, max_seq_len=cfg.max_seq_len, min_seq_len=5)
    tr, va, te = build_leave_two_out_examples(sequences, seq_len=cfg.seq_len, min_seq_len=cfg.min_seq_len)
    train_ds = NextItemDataset(tr, cfg.n_items, cfg.n_candidates, seed=1)
    val_ds = NextItemDataset(va, cfg.n_items, cfg.n_candidates, seed=2)
    test_ds = NextItemDataset(te, cfg.n_items, cfg.n_candidates, seed=3)
    # Candidate sets are materialised ONCE, so every configuration (and every
    # recovery check) is scored on the identical negatives -- the stock
    # NextItemDataset would otherwise resample negatives on each pass.
    val_batches = list(DataLoader(val_ds, batch_size=128, shuffle=False))
    test_batches = list(DataLoader(test_ds, batch_size=128, shuffle=False))
    return train_ds, val_batches, test_batches, dict(n_events=len(df), n_sequences=len(sequences),
                                                      n_train=len(train_ds), n_val=len(val_ds), n_test=len(test_ds))


# ----------------------------------------------------------------------------
# Candidates
# ----------------------------------------------------------------------------
@dataclass
class Candidate:
    name: str
    family: str
    model: torch.nn.Module                 # FP32 model that is fine-tuned during recovery
    bytes_per_param: float = 4.0
    quantize_eval: bool = False            # accuracy evaluated after 8-bit fake quantization (PTQ)
    masks: Optional[Dict[str, torch.Tensor]] = None

    def eval_model(self, m: torch.nn.Module) -> torch.nn.Module:
        return fake_quantize_weights(m, bit_width=8) if self.quantize_eval else m


def make_finetuner(train_loader, lr: float, masks=None) -> Callable[[torch.nn.Module, int], None]:
    """Chunked fine-tuning that keeps one Adam optimizer alive across chunks."""
    opts: Dict[int, torch.optim.Optimizer] = {}

    def chunk(model: torch.nn.Module, n_steps: int) -> None:
        opt = opts.get(id(model))
        if opt is None:
            opt = opts[id(model)] = torch.optim.Adam(model.parameters(), lr=lr)
        hooks = register_grad_hooks(model, masks) if masks is not None else []
        try:
            train_model(model, train_loader, epochs=10_000, max_steps=n_steps, device=DEVICE, verbose=False,
                        optimizer=opt)
        finally:
            for h in hooks:
                h.remove()
        if masks is not None:
            apply_masks(model, masks)

    return chunk


def build_candidates(cfg: ExperimentConfig, baseline, train_loader, seed: int) -> List[Candidate]:
    """Ordered most-aggressive first, so with continue_after_accept=False the
    first accepted candidate is the most compressed acceptable one."""
    wanted = set(cfg.candidates) if cfg.candidates else None
    out: List[Candidate] = []

    def want(name: str) -> bool:
        return wanted is None or name in wanted

    for r in sorted(cfg.keep_ratios):
        name = f"struct@{r:g}"
        if want(name):
            out.append(Candidate(name, "structured",
                                 structured_prune_model(copy.deepcopy(baseline), r, r)))
    name = f"struct@{cfg.quant_struct_keep:g}+quant"
    if want(name):
        out.append(Candidate(name, "structured+quant",
                             structured_prune_model(copy.deepcopy(baseline), cfg.quant_struct_keep,
                                                    cfg.quant_struct_keep), 1.0, True))
    if want("quant"):
        out.append(Candidate("quant", "quantization", copy.deepcopy(baseline), 1.0, True))
    if want(f"unstructured@{cfg.unstructured_sparsity:g}"):
        # Compression only (no-op "fine-tune"): any fine-tuning happens in the controller's recovery stage.
        um, masks = iterative_prune(copy.deepcopy(baseline), lambda m: None,
                                    target_sparsity=cfg.unstructured_sparsity, rounds=cfg.unstructured_rounds)
        out.append(Candidate(f"unstructured@{cfg.unstructured_sparsity:g}", "unstructured", um, 4.0, False, masks))
    if want("distilled") or want("combined"):
        student = SelfAttentionRecommender(cfg.n_items, cfg.student_hidden, cfg.student_layers,
                                           cfg.student_heads, cfg.seq_len)
        # Distillation is how the small architecture is *obtained* (training from scratch with a
        # teacher); it is not the post-compression recovery stage.
        train_model(student, train_loader, epochs=10_000, max_steps=cfg.steps_distill, device=DEVICE,
                    teacher=baseline, kd_weight=0.5, kd_temp=2.0, kd_attn_weight=0.0, verbose=False)
        if want("distilled"):
            out.append(Candidate("distilled", "distillation", copy.deepcopy(student)))
        if want("combined"):
            cm = structured_prune_model(copy.deepcopy(student), cfg.combined_keep, cfg.combined_keep)
            out.append(Candidate("combined", "combined", cm, 1.0, True))
    return out


def efficiency_of(cfg: ExperimentConfig, cand_model, bytes_per_param: float, masks) -> Dict[str, float]:
    n_params = count_nonzero_params(cand_model, masks) if masks else count_params(cand_model)
    dense = count_dense_flops(cand_model, cfg.seq_len, cfg.n_candidates)
    eff = count_effective_flops(cand_model, cfg.seq_len, cfg.n_candidates, masks) if masks else dense
    return dict(params=float(n_params), params_k=n_params / 1e3,
                model_size_mb=model_size_mb(n_params, bytes_per_param),
                dense_flops=float(dense), effective_flops=float(eff))


# ----------------------------------------------------------------------------
# Per-seed run
# ----------------------------------------------------------------------------
def run_seed(cfg: ExperimentConfig, seed: int, out_dir: str, data=None, resume: bool = True) -> Dict[str, Any]:
    t0 = time.time()
    gcfg = cfg.guided_config()
    result_path = os.path.join(out_dir, f"seed{seed}.json")
    fp = cfg.fingerprint(seed)
    if resume and os.path.exists(result_path):
        with open(result_path) as f:
            prev = json.load(f)
        ck_ok = os.path.exists(_abs(out_dir, prev.get("baseline", {}).get("checkpoint", "")))
        if ck_ok and prev.get("fingerprint") == fp and prev.get("config", {}).get("guided") == to_plain(cfg.guided):
            log(f"seed {seed}: complete result with matching config found -> skipping (use --no-resume to redo)")
            return prev

    train_ds, val_batches, test_batches, data_info = data if data is not None else make_data(cfg)
    torch.manual_seed(seed)
    np.random.seed(seed)
    train_loader = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True,
                              generator=torch.Generator().manual_seed(seed))
    ckpt_root = os.path.join(out_dir, "checkpoints", fp, f"seed{seed}")
    store = CheckpointStore(ckpt_root)
    K = gcfg.k

    # ---- Step A: baseline (reuse checkpoint when the fingerprint matches; never overwrite it) ----
    if store.exists("baseline", "trained"):
        baseline, _ = store.load(store.path("baseline", "trained"))
        log(f"seed {seed}: loaded existing baseline checkpoint (not retraining, not overwriting)")
    else:
        baseline = SelfAttentionRecommender(cfg.n_items, cfg.baseline_hidden, cfg.baseline_layers,
                                            cfg.baseline_heads, cfg.seq_len)
        train_model(baseline, train_loader, epochs=10_000, max_steps=cfg.steps_baseline, device=DEVICE,
                    verbose=False)
        store.save(baseline, "baseline", "trained", overwrite=False)
    base_val = evaluate_ranking(baseline, val_batches, k=K)
    base_test = evaluate_ranking(baseline, test_batches, k=K)   # reporting only
    base_eff = efficiency_of(cfg, baseline, 4.0, None)
    log(f"seed {seed}: baseline val HR@{K}={base_val[gcfg.hit_key]:.3f} NDCG@{K}={base_val[gcfg.ndcg_key]:.3f} | "
        f"test HR={base_test[gcfg.hit_key]:.3f} NDCG={base_test[gcfg.ndcg_key]:.3f}")

    # ---- Steps B-E ----
    controller = AccuracyGuidedController(gcfg, store, base_val)
    cands = build_candidates(cfg, baseline, train_loader, seed)
    records: List[Dict[str, Any]] = []
    cand_by_name = {c.name: c for c in cands}
    for c in cands:
        if not controller.should_continue():
            log(f"seed {seed}: continue_after_accept=False and a candidate was accepted -> stopping search")
            break
        ev_val = lambda m, c=c: evaluate_ranking(c.eval_model(m), val_batches, k=K)
        ev_test = lambda m, c=c: evaluate_ranking(c.eval_model(m), test_batches, k=K)
        ft = make_finetuner(train_loader, gcfg.recovery.lr, c.masks)
        eff = efficiency_of(cfg, c.model, c.bytes_per_param, c.masks)
        rec = controller.process(c.name, c.model, ev_val, ev_test, ft, eff,
                                 ckpt_extra=dict(masks=c.masks, quantize_eval=c.quantize_eval,
                                                 bytes_per_param=c.bytes_per_param, family=c.family))
        rec["family"] = c.family
        rec["checkpoint_pre"] = _rel(out_dir, rec["checkpoint_pre"])
        rec["checkpoint_recovered"] = _rel(out_dir, rec["checkpoint_recovered"])
        if rec["rollback"]:
            rec["rollback"]["path"] = _rel(out_dir, rec["rollback"]["path"])
        records.append(rec)
        post = rec["post"]
        log(f"seed {seed}: {c.name:<22} status={rec['status']:<24} pre val HR={rec['pre']['val'][gcfg.hit_key]:.3f}"
            + (f" -> post {post['val'][gcfg.hit_key]:.3f} (steps={rec['recovery']['steps_used']}, "
               f"{rec['recovery']['stop_reason']})" if post else ""))

    # ---- Fair fine-tuning ablation ----
    ablation = run_ablation(cfg, gcfg, seed, baseline, base_val, base_test, cand_by_name, train_loader,
                            val_batches, test_batches) if cfg.ablation_families else None

    la = controller.last_acceptable
    out = dict(
        fingerprint=fp, seed=seed, data=data_info,
        config=dict(experiment={k: v for k, v in asdict(cfg).items() if k != "guided"},
                    guided=to_plain(cfg.guided),
                    thresholds_recorded=asdict(gcfg.thresholds), recovery_recorded=asdict(gcfg.recovery),
                    k=gcfg.k, continue_after_accept=gcfg.continue_after_accept,
                    selection_rule=gcfg.selection_rule),
        baseline=dict(val=base_val, test=base_test, efficiency=base_eff,
                      checkpoint=_rel(out_dir, store.path("baseline", "trained"))),
        candidates=records, controller_events=controller.events,
        last_acceptable=None if la is None else dict(name=la["name"], path=_rel(out_dir, la["path"]), stage=la["stage"],
                                                     val_metrics=la["val_metrics"]),
        ablation=ablation, runtime_sec=time.time() - t0, hardware=hardware_info(),
        provenance="Actual measured results from this execution (not the pre-existing README tables).",
    )
    write_json_atomic(out, result_path)
    log(f"seed {seed}: wrote {result_path} in {time.time()-t0:.1f}s")
    return out


def run_ablation(cfg, gcfg, seed, baseline, base_val, base_test, cand_by_name, train_loader,
                 val_batches, test_batches) -> Dict[str, Any]:
    """
    Same optimizer settings and step budget for both arms:
      (1) original baseline            (step 0 of the curve)
      (2) baseline + extra fine-tuning, NO compression   (curve over the recovery budget)
      (3) compressed model, no recovery   ("pre")
      (4) compressed model + fixed-budget recovery (best-validation checkpoint, no early stopping)
    Arm (2) is read off at the step where arm (4)'s best-validation checkpoint occurred, so both
    received the same additional optimization budget. Test metrics are reporting-only.
    """
    rc, K = gcfg.recovery, gcfg.k
    work = copy.deepcopy(baseline)
    ft = make_finetuner(train_loader, rc.lr)
    curve = [dict(step=0, val=evaluate_ranking(work, val_batches, k=K), test=evaluate_ranking(work, test_batches, k=K))]
    steps = 0
    while steps < rc.max_steps:
        n = min(rc.eval_every, rc.max_steps - steps)
        ft(work, n)
        steps += n
        curve.append(dict(step=steps, val=evaluate_ranking(work, val_batches, k=K),
                          test=evaluate_ranking(work, test_batches, k=K)))
    by_step = {c["step"]: c for c in curve}

    rows = []
    for name, c in cand_by_name.items():
        if c.family not in cfg.ablation_families:
            continue
        ev_val = lambda m, c=c: evaluate_ranking(c.eval_model(m), val_batches, k=K)
        ev_test = lambda m, c=c: evaluate_ranking(c.eval_model(m), test_batches, k=K)
        rr = run_recovery(c.model, base_val, ev_val, make_finetuner(train_loader, rc.lr, c.masks), gcfg,
                          stop_when_acceptable=False, use_patience=False)
        pre_val, pre_test = ev_val(c.model), ev_test(c.model)
        rows.append(dict(
            name=name, family=c.family, budget_steps=rr.steps_used, best_step=rr.best_step,
            baseline_original=dict(val=base_val, test=base_test),
            baseline_extra_at_best_step=dict(val=by_step[rr.best_step]["val"], test=by_step[rr.best_step]["test"]),
            baseline_extra_full_budget=dict(val=curve[-1]["val"], test=curve[-1]["test"]),
            compressed_no_recovery=dict(val=pre_val, test=pre_test),
            compressed_recovered=dict(val=rr.val_metrics, test=ev_test(rr.model)),
            recovery_history=rr.history,
        ))
    return dict(baseline_extra_curve=curve, rows=rows,
                protocol="fixed-budget recovery (no early stop) vs baseline continued with identical optimizer settings")


# ----------------------------------------------------------------------------
# Benchmark stage (seed 0): wall-clock, identical conditions for every model
# ----------------------------------------------------------------------------
def run_benchmark(cfg: ExperimentConfig, out_dir: str, seed: Optional[int] = None) -> Dict[str, Any]:
    seed = cfg.seeds[0] if seed is None else seed
    with open(os.path.join(out_dir, f"seed{seed}.json")) as f:
        res = json.load(f)
    store = CheckpointStore(os.path.dirname(_abs(out_dir, res["baseline"]["checkpoint"])))
    bs = tuple(cfg.bench_batch_sizes)

    def bench(model, label):
        t = measure_latency_throughput_multi(model, cfg.seq_len, cfg.n_candidates, batch_sizes=bs, device=DEVICE)
        try:
            mem = measure_peak_memory_mb(model, cfg.n_items, cfg.seq_len, cfg.n_candidates)
        except Exception as e:   # memory probe is best-effort
            log(f"peak-memory probe failed for {label}: {e}")
            mem = float("nan")
        row = dict(name=label, peak_memory_mb=mem)
        for b in bs:
            row[f"latency_ms_bs{b}"], row[f"throughput_bs{b}"] = t[b]
        return row

    rows = []
    base_model, _ = store.load(_abs(out_dir, res["baseline"]["checkpoint"]))
    rows.append(bench(base_model, "baseline"))
    log(f"bench baseline: bs1 {rows[-1]['latency_ms_bs1']:.3f} ms")
    for rec in res["candidates"]:
        path = rec["checkpoint_recovered"] if rec["final_stage"] == "recovered" else rec["checkpoint_pre"]
        model, extra = store.load(_abs(out_dir, path))
        # Deployment-kernel timing uses real INT8 dynamic quantization for quantized candidates;
        # accuracy was evaluated separately with fake quantization (conceptually distinct).
        timed = quantize_dynamic_linear(model) if extra.get("quantize_eval") else model
        row = bench(timed, rec["name"])
        row["timed_with"] = "int8_dynamic" if extra.get("quantize_eval") else "fp32"
        rows.append(row)
        log(f"bench {rec['name']:<22} bs1 {row['latency_ms_bs1']:.3f} ms  bs{bs[-1]} {row[f'throughput_bs{bs[-1]}']:.0f} req/s")
    out = dict(seed=seed, batch_sizes=list(bs), rows=rows, hardware=hardware_info(),
               caveats=["Wall-clock on this machine only; architecture-driven, so the same for pre/post-recovery weights.",
                        "Peak memory is peak RSS of a forked child that inherits the parent's loaded libraries; it is "
                        "dominated by framework overhead at this model size and not a measure of model memory.",
                        "Dynamic INT8 on one CPU core carries per-call overhead; no claim is made about GPU/TensorRT."])
    write_json_atomic(out, os.path.join(out_dir, f"efficiency_seed{seed}.json"))
    return out


# ----------------------------------------------------------------------------
# Aggregation
# ----------------------------------------------------------------------------
def _ms(x):
    x = np.asarray(x, dtype=float)
    return float(x.mean()), float(x.std())


def _ttest(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) < 2 or np.allclose(a - b, (a - b)[0]):
        return float("nan"), float("nan")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        t, p = stats.ttest_rel(a, b)
    return float(t), float(p)


def run_aggregate(cfg: ExperimentConfig, out_dir: str) -> Dict[str, Any]:
    gcfg = cfg.guided_config()
    seeds = [s for s in cfg.seeds if os.path.exists(os.path.join(out_dir, f"seed{s}.json"))]
    if not seeds:
        raise FileNotFoundError(f"no seed*.json under {out_dir}; run --stage train first")
    results = {s: json.load(open(os.path.join(out_dir, f"seed{s}.json"))) for s in seeds}
    hk, nk = gcfg.hit_key, gcfg.ndcg_key
    eff_path = os.path.join(out_dir, f"efficiency_seed{seeds[0]}.json")
    timing = {r["name"]: r for r in json.load(open(eff_path))["rows"]} if os.path.exists(eff_path) else {}

    names = [r["name"] for r in results[seeds[0]]["candidates"]]
    base = {k: [results[s]["baseline"][k] for s in seeds] for k in ("val", "test")}
    base_val_mean = {m: float(np.mean([v[m] for v in base["val"]])) for m in (hk, nk)}
    rows, sel_rows, sig_rows = [], [], []
    for n in names:
        recs = [next(r for r in results[s]["candidates"] if r["name"] == n) for s in seeds
                if any(r["name"] == n for r in results[s]["candidates"])]
        if len(recs) != len(seeds):
            log(f"candidate {n} missing in some seeds (search stopped early?) -> skipped in aggregate")
            continue
        pre_val = {m: [r["pre"]["val"][m] for r in recs] for m in (hk, nk)}
        pre_test = {m: [r["pre"]["test"][m] for r in recs] for m in (hk, nk)}
        fin_val = {m: [r["final"]["val"][m] for r in recs] for m in (hk, nk)}
        fin_test = {m: [(r["post"]["test"] if r["post"] else r["pre"]["test"])[m] for r in recs] for m in (hk, nk)}
        agg_dec = check_constraints(base_val_mean, {m: float(np.mean(fin_val[m])) for m in (hk, nk)}, gcfg)
        val_score = 0.5 * (np.mean(fin_val[hk]) + np.mean(fin_val[nk]))
        eff = recs[0]["efficiency"]
        tm = timing.get(n, {})
        row = dict(
            candidate=n, family=recs[0]["family"], n_seeds=len(recs),
            seeds_accepted=int(sum(r["final"]["acceptable"] for r in recs)),
            seeds_needed_recovery=int(sum(r["recovery"]["attempted"] for r in recs)),
            statuses="|".join(r["status"] for r in recs),
            aggregate_accepted=bool(agg_dec.acceptable), aggregate_max_margin=agg_dec.max_margin,
            aggregate_violations="; ".join(agg_dec.violations),
            val_score_mean=float(val_score),
            params_k=eff["params_k"], model_size_mb=eff["model_size_mb"],
            dense_flops_k=eff["dense_flops"] / 1e3, effective_flops_k=eff["effective_flops"] / 1e3,
            latency_ms_bs1=tm.get(f"latency_ms_bs{cfg.bench_batch_sizes[0]}"),
            throughput_bs_max=tm.get(f"throughput_bs{cfg.bench_batch_sizes[-1]}"),
            peak_memory_mb=tm.get("peak_memory_mb"), timed_with=tm.get("timed_with"),
            mean_recovery_steps=float(np.mean([r["recovery"].get("steps_used", 0) for r in recs])),
        )
        for tag, (v, t) in dict(pre=(pre_val, pre_test), final=(fin_val, fin_test)).items():
            for m, mk in ((hk, "hit"), (nk, "ndcg")):
                row[f"{tag}_val_{mk}_mean"], row[f"{tag}_val_{mk}_std"] = _ms(v[m])
                row[f"{tag}_test_{mk}_mean"], row[f"{tag}_test_{mk}_std"] = _ms(t[m])
                bt = [b[m] for b in base["test"]]
                bv = [b[m] for b in base["val"]]
                row[f"{tag}_val_{mk}_loss_mean"] = float(np.mean(bv) - np.mean(v[m]))
                row[f"{tag}_test_{mk}_loss_mean"] = float(np.mean(bt) - np.mean(t[m]))
        rows.append(row)
        sel_rows.append(dict(name=n, accepted=bool(agg_dec.acceptable), val_score=float(val_score),
                             dense_flops=float(eff["dense_flops"]), max_margin=float(agg_dec.max_margin),
                             model_size_mb=float(eff["model_size_mb"])))
        for m, mk in ((hk, "HitRate"), (nk, "NDCG")):
            tt, pp = _ttest(fin_test[m], [b[m] for b in base["test"]])
            sig_rows.append(dict(comparison=f"{n} (final) vs baseline", metric=f"{mk}@{gcfg.k} (test)",
                                 mean_diff=float(np.mean(fin_test[m]) - np.mean([b[m] for b in base["test"]])),
                                 t_stat=tt, p_value=pp, n_pairs=len(seeds)))

    # Ablation aggregation
    abl_rows = []
    abl_names = [r["name"] for r in results[seeds[0]]["ablation"]["rows"]] if results[seeds[0]].get("ablation") else []
    for n in abl_names:
        rs = [next(r for r in results[s]["ablation"]["rows"] if r["name"] == n) for s in seeds]
        arms = ["baseline_original", "baseline_extra_at_best_step", "compressed_no_recovery", "compressed_recovered"]
        row = dict(candidate=n, n_seeds=len(seeds), mean_best_step=float(np.mean([r["best_step"] for r in rs])))
        for arm in arms:
            for m, mk in ((hk, "hit"), (nk, "ndcg")):
                for split in ("val", "test"):
                    mean, std = _ms([r[arm][split][m] for r in rs])
                    row[f"{arm}_{split}_{mk}_mean"], row[f"{arm}_{split}_{mk}_std"] = mean, std
        abl_rows.append(row)
        for m, mk in ((hk, "HitRate"), (nk, "NDCG")):
            for a, b, label in (("compressed_recovered", "compressed_no_recovery", "recovered vs no-recovery"),
                                ("compressed_recovered", "baseline_extra_at_best_step",
                                 "recovered vs baseline+same extra fine-tuning"),
                                ("baseline_extra_at_best_step", "baseline_original",
                                 "baseline+extra fine-tuning vs original baseline")):
                av = [r[a]["test"][m] for r in rs]
                bv = [r[b]["test"][m] for r in rs]
                tt, pp = _ttest(av, bv)
                sig_rows.append(dict(comparison=f"{n}: {label}", metric=f"{mk}@{gcfg.k} (test)",
                                     mean_diff=float(np.mean(av) - np.mean(bv)), t_stat=tt, p_value=pp,
                                     n_pairs=len(seeds)))

    selection = select_models(sel_rows, gcfg)
    sig_df = pd.DataFrame(sig_rows)
    sig_df["note"] = ("indicative only: paired t-test over %d seeds (df=%d), uncorrected for multiple comparisons"
                      % (len(seeds), len(seeds) - 1))
    pd.DataFrame(rows).to_csv(os.path.join(out_dir, "guided_candidates.csv"), index=False)
    pd.DataFrame(abl_rows).to_csv(os.path.join(out_dir, "guided_ablation.csv"), index=False)
    sig_df.to_csv(os.path.join(out_dir, "guided_significance.csv"), index=False)
    summary = dict(
        provenance="Actual measured results of this run. Pre-existing results (results/benchmark_results.csv etc.) "
                   "were produced earlier by scripts/run_all.py and are untouched; numbers are NOT directly comparable "
                   "because this workflow trains on a slightly smaller train split (a validation split is held out) and "
                   "scores every model on one fixed set of candidate negatives.",
        seeds=seeds, thresholds=asdict(gcfg.thresholds), recovery=asdict(gcfg.recovery),
        selection_rule=gcfg.selection_rule, continue_after_accept=gcfg.continue_after_accept,
        baseline_mean=dict(val=base_val_mean, test={m: float(np.mean([b[m] for b in base["test"]])) for m in (hk, nk)}),
        selection=selection, hardware=results[seeds[0]]["hardware"],
        efficiency_measured_on_seed=seeds[0] if timing else None,
        controller_events={s: results[s]["controller_events"] for s in seeds},
        last_acceptable_per_seed={s: (results[s]["last_acceptable"] or {}).get("name") for s in seeds},
    )
    write_json_atomic(summary, os.path.join(out_dir, "guided_summary.json"))
    write_json_atomic(selection, os.path.join(out_dir, "guided_selection.json"))
    return summary


# ----------------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------------
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", choices=["train", "benchmark", "aggregate", "all"], default="all")
    ap.add_argument("--config", default=None, help="JSON ExperimentConfig (default: configs/guided_default.json)")
    ap.add_argument("--out", default=os.path.join(PROJECT_ROOT, "results", "guided"))
    ap.add_argument("--seeds", type=int, nargs="*", default=None, help="subset of seeds for --stage train")
    ap.add_argument("--no-resume", action="store_true", help="redo seeds even if a matching result exists")
    args = ap.parse_args(argv)

    cfg_path = args.config or os.path.join(PROJECT_ROOT, "configs", "guided_default.json")
    cfg = ExperimentConfig.from_json(cfg_path) if os.path.exists(cfg_path) else ExperimentConfig(guided={})
    torch.set_num_threads(1)
    os.makedirs(args.out, exist_ok=True)
    write_json_atomic(dict(config_path=cfg_path, experiment=asdict(cfg)), os.path.join(args.out, "run_config.json"))

    if args.stage in ("train", "all"):
        data = make_data(cfg)
        log(f"data: {data[3]}")
        for s in (args.seeds if args.seeds is not None else cfg.seeds):
            run_seed(cfg, s, args.out, data=data, resume=not args.no_resume)
    if args.stage in ("benchmark", "all"):
        run_benchmark(cfg, args.out)
    if args.stage in ("aggregate", "all"):
        summary = run_aggregate(cfg, args.out)
        log(f"selection: {summary['selection']}")


if __name__ == "__main__":
    main()
