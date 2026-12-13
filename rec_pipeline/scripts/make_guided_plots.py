"""
Plots for the accuracy-guided compression experiment. Reads only the machine-readable outputs
written by scripts/guided_experiment.py (--stage aggregate) -- nothing is hardcoded.

  guided_fig1_quality_vs_keep_ratio.png   validation quality vs keep ratio, decision boundary, pass/fail
  guided_fig2_before_after_recovery.png   held-out test quality: baseline / compressed / after recovery
  guided_fig3_efficiency_vs_quality.png   efficiency (FLOPs, throughput, latency) vs quality + Pareto set
  guided_fig4_acceptance_map.png          validation quality loss vs thresholds, pre- and post-recovery
  guided_fig5_finetuning_ablation.png     fair ablation: is the gain from recovery or just more training?

Usage: python scripts/make_guided_plots.py [--out results/guided]
"""
import argparse
import json
import os
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GREEN, RED, BLUE, GREY, ORANGE = "#2a9d4b", "#d1495b", "#3b6fb6", "#8a8a8a", "#e08a1e"
STAMP = "measured in this run"


def _keep(name):
    m = re.fullmatch(r"struct@([0-9.]+)", name)
    return float(m.group(1)) if m else None


def main(out_dir):
    summ = json.load(open(os.path.join(out_dir, "guided_summary.json")))
    cand = pd.read_csv(os.path.join(out_dir, "guided_candidates.csv"))
    abl_path = os.path.join(out_dir, "guided_ablation.csv")
    abl = pd.read_csv(abl_path) if os.path.exists(abl_path) and os.path.getsize(abl_path) > 5 else pd.DataFrame()
    thr = summ["thresholds"]
    base_val, base_test = summ["baseline_mean"]["val"], summ["baseline_mean"]["test"]
    hk = [k for k in base_val if k.startswith("HitRate")][0]
    nk = [k for k in base_val if k.startswith("NDCG")][0]
    n_seeds = len(summ["seeds"])
    sel = summ["selection"]
    accepted = set(sel["acceptable"])
    pareto = set(sel["pareto"])
    cand["accepted"] = cand["candidate"].isin(accepted)
    cand["on_pareto"] = cand["candidate"].isin(pareto)
    os.makedirs(out_dir, exist_ok=True)

    # ---------------- Fig 1: quality vs keep ratio (structured sweep) ----------------
    s = cand[cand["candidate"].map(_keep).notna()].copy()
    s["keep"] = s["candidate"].map(_keep)
    s = s.sort_values("keep")
    if len(s):
        fig, axes = plt.subplots(1, 2, figsize=(13, 5))
        for ax, mk, key, t_abs, title in ((axes[0], "hit", hk, thr["hit_abs"], "Hit Rate"),
                                          (axes[1], "ndcg", nk, thr["ndcg_abs"], "NDCG")):
            ax.axhline(base_val[key], color="k", lw=1, label="baseline (val)")
            ax.axhspan(base_val[key] - t_abs, base_val[key], color=GREEN, alpha=0.12,
                       label=f"acceptable region (loss ≤ {t_abs})")
            ax.axhline(base_val[key] - t_abs, color=GREEN, ls="--", lw=1)
            ax.errorbar(s["keep"], s[f"pre_val_{mk}_mean"], yerr=s[f"pre_val_{mk}_std"], marker="o", capsize=3,
                        color=GREY, label="after compression (no recovery)")
            ax.errorbar(s["keep"], s[f"final_val_{mk}_mean"], yerr=s[f"final_val_{mk}_std"], marker="s", capsize=3,
                        color=BLUE, label="final (recovery applied if needed)")
            for _, r in s.iterrows():
                ax.scatter([r["keep"]], [r[f"final_val_{mk}_mean"]], s=140, facecolors="none",
                           edgecolors=GREEN if r["accepted"] else RED, linewidths=2)
            ax.set_xlabel("structured-pruning keep ratio (heads & FFN neurons)")
            ax.set_ylabel(f"validation {key}")
            ax.set_title(f"{title} vs keep ratio  (green ring = passes, red = fails)")
            ax.legend(fontsize=7, loc="lower right")
        fig.suptitle(f"Quality vs structured-pruning keep ratio — validation split, mean ± std over {n_seeds} seeds "
                     f"({STAMP})")
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, "guided_fig1_quality_vs_keep_ratio.png"), dpi=150)
        plt.close(fig)

    # ---------------- Fig 2: before / after recovery (test) ----------------
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    x = np.arange(len(cand))
    w = 0.38
    for ax, mk, key, title in ((axes[0], "hit", hk, "Hit Rate"), (axes[1], "ndcg", nk, "NDCG")):
        ax.bar(x - w / 2, cand[f"pre_test_{mk}_mean"], w, yerr=cand[f"pre_test_{mk}_std"], capsize=2, color=GREY,
               label="compressed, no recovery")
        ax.bar(x + w / 2, cand[f"final_test_{mk}_mean"], w, yerr=cand[f"final_test_{mk}_std"], capsize=2,
               color=[GREEN if a else RED for a in cand["accepted"]], label="final (after recovery if attempted)")
        ax.axhline(base_test[key], color="k", lw=1.2, label="baseline (test)")
        ax.set_xticks(x)
        ax.set_xticklabels(cand["candidate"], rotation=30, ha="right", fontsize=8)
        ax.set_ylabel(f"held-out test {key}")
        ax.set_title(title)
        lo = min(cand[f"pre_test_{mk}_mean"].min(), cand[f"final_test_{mk}_mean"].min())
        ax.set_ylim(max(0, lo - 0.08), max(base_test[key], cand[f"final_test_{mk}_mean"].max()) + 0.06)
        ax.legend(fontsize=7)
    fig.suptitle("Quality before vs after recovery — held-out TEST (reporting only; decisions used validation); "
                 f"bar colour = aggregate acceptance — mean ± std, {n_seeds} seeds ({STAMP})", fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "guided_fig2_before_after_recovery.png"), dpi=150)
    plt.close(fig)

    # ---------------- Fig 3: efficiency vs quality ----------------
    panels = [("dense_flops_k", "dense FLOPs (thousands)", True),
              ("throughput_bs_max", "throughput @ largest batch (req/s)", False),
              ("latency_ms_bs1", "latency @ batch 1 (ms/request)", True)]
    panels = [p for p in panels if p[0] in cand.columns and cand[p[0]].notna().any()]
    fig, axes = plt.subplots(1, len(panels), figsize=(5.6 * len(panels), 5.2), squeeze=False)
    for ax, (col, label, lower_better) in zip(axes[0], panels):
        d = cand.dropna(subset=[col])
        for _, r in d.iterrows():
            ax.errorbar(r[col], r["final_test_hit_mean"], yerr=r["final_test_hit_std"], fmt="o" if r["accepted"] else "X",
                        color=GREEN if r["accepted"] else RED, capsize=2, ms=8,
                        mec="k" if r["on_pareto"] else "none", mew=1.8)
            ax.annotate(r["candidate"], (r[col], r["final_test_hit_mean"]), textcoords="offset points", xytext=(5, 5),
                        fontsize=7)
        ax.axhline(base_test[hk], color="k", lw=1, ls=":", label="baseline test HR")
        ax.set_xlabel(label + ("  (lower = more efficient)" if lower_better else "  (higher = more efficient)"))
        ax.set_ylabel(f"final held-out test {hk}")
        if col == "dense_flops_k":
            ax.set_xscale("log")
        ax.legend(fontsize=7)
    fig.suptitle("Efficiency vs recommendation quality — green ● accepted, red ✕ rejected (validation constraints), "
                 f"black outline = Pareto-optimal accepted (val quality vs FLOPs); {STAMP}", fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "guided_fig3_efficiency_vs_quality.png"), dpi=150)
    plt.close(fig)

    # ---------------- Fig 4: acceptance map ----------------
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5), sharey=True)
    y = np.arange(len(cand))
    for ax, mk, t_abs, title in ((axes[0], "hit", thr["hit_abs"], "Hit Rate loss"),
                                 (axes[1], "ndcg", thr["ndcg_abs"], "NDCG loss")):
        ax.barh(y, cand[f"final_val_{mk}_loss_mean"], color=[GREEN if a else RED for a in cand["accepted"]], alpha=0.85,
                label="final")
        ax.scatter(cand[f"pre_val_{mk}_loss_mean"], y, facecolors="none", edgecolors="k", s=60, zorder=3,
                   label="before recovery")
        ax.axvline(t_abs, color="k", ls="--", label=f"threshold = {t_abs}")
        ax.axvline(0, color=GREY, lw=0.8)
        ax.set_xlabel(f"validation {title} vs baseline (baseline − candidate; lower is better)")
        ax.set_title(title)
        ax.legend(fontsize=7)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels(cand["candidate"])
    fig.suptitle(f"Which configurations pass the quality constraints? (mean over {n_seeds} seeds, validation; {STAMP})")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "guided_fig4_acceptance_map.png"), dpi=150)
    plt.close(fig)

    # ---------------- Fig 5: fair fine-tuning ablation ----------------
    if len(abl):
        a = abl.copy()
        a["keep"] = a["candidate"].map(_keep)
        a = a.sort_values("keep")
        fig, axes = plt.subplots(1, 2, figsize=(13, 5))
        for ax, mk, key, title in ((axes[0], "hit", hk, "Hit Rate"), (axes[1], "ndcg", nk, "NDCG")):
            ax.axhline(base_test[key], color="k", lw=1, ls=":", label="original baseline")
            for arm, color, label, marker in (
                    ("baseline_extra_at_best_step", ORANGE, "baseline + same extra fine-tuning (NO compression)", "D"),
                    ("compressed_no_recovery", GREY, "compressed, no recovery", "o"),
                    ("compressed_recovered", BLUE, "compressed + fixed-budget recovery", "s")):
                ax.errorbar(a["keep"], a[f"{arm}_test_{mk}_mean"], yerr=a[f"{arm}_test_{mk}_std"], marker=marker,
                            capsize=3, color=color, label=label)
            ax.set_xlabel("keep ratio")
            ax.set_ylabel(f"held-out test {key}")
            ax.set_title(title)
            ax.legend(fontsize=7)
        fig.suptitle("Fair fine-tuning ablation: extra training alone vs compression + recovery — "
                     f"mean ± std over {n_seeds} seeds ({STAMP})")
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, "guided_fig5_finetuning_ablation.png"), dpi=150)
        plt.close(fig)
    print("saved guided figures to", out_dir)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(PROJECT_ROOT, "results", "guided"))
    main(ap.parse_args().out)
