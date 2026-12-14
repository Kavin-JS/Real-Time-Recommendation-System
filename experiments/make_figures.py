#!/usr/bin/env python
"""
Publication figures for "Accuracy-Guided Compression with Fast Model Recovery".

Every data-driven figure is generated from the machine-readable result files in results/guided/
(nothing is hard-coded). Outputs go to figures/ as vector PDF + 220-dpi PNG.

  fig1_workflow            method overview (schematic)
  fig2_quality_vs_keep     validation quality vs structured-pruning keep ratio, acceptance band
  fig3_finetuning_ablation fair ablation: extra training alone vs compression + recovery
  fig4_tradeoff            accuracy-efficiency trade-off, acceptance + Pareto set
  fig5_acceptance          quality loss before/after recovery vs thresholds (dumbbell)
  fig6_recovery_curves     validation quality during recovery fine-tuning
  fig7_timing_noise        repeated benchmark of identical models (measurement reliability)

Usage: python experiments/make_figures.py [--results results/guided] [--out figures]
"""
import argparse
import glob
import json
import os

import matplotlib as mpl
import matplotlib.ticker  # noqa: F401

mpl.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import FancyBboxPatch, Polygon  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Okabe-Ito colour-blind-safe palette, with fixed semantic roles used consistently in every figure.
C = dict(base="#1b1b1b", pre="#9a9a9a", rec="#0072B2", extra="#E69F00", ok="#009E73", bad="#D55E00",
         purple="#CC79A7", sky="#56B4E9", band="#009E73")
PRETTY = {
    "struct@0.25": "Struct 0.25", "struct@0.4": "Struct 0.4", "struct@0.5": "Struct 0.5",
    "struct@0.65": "Struct 0.65", "struct@0.8": "Struct 0.8", "struct@0.5+quant": "Struct 0.5+INT8",
    "quant": "INT8 only", "unstructured@0.4": "Unstruct. 40%", "distilled": "Distilled", "combined": "Combined",
    "baseline": "Baseline",
}
MARK = {"structured": "o", "structured+quant": "s", "quantization": "D", "unstructured": "^",
        "distillation": "P", "combined": "X"}

RC = {
    "font.family": "DejaVu Sans", "font.size": 8.5, "axes.titlesize": 9, "axes.labelsize": 8.5,
    "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7.5, "legend.frameon": False,
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.8,
    "axes.grid": True, "grid.alpha": 0.22, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "lines.linewidth": 1.6, "lines.markersize": 5.5, "figure.dpi": 130, "savefig.dpi": 220,
    "pdf.fonttype": 42, "ps.fonttype": 42, "figure.constrained_layout.use": True,
    "savefig.bbox": "tight", "savefig.pad_inches": 0.04,
}


def panel(ax, letter, dx=-0.02, dy=1.04):
    ax.text(dx, dy, f"({letter})", transform=ax.transAxes, fontweight="bold", fontsize=9.5, va="bottom", ha="right")


def save(fig, out, name):
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(out, f"{name}.{ext}"))
    plt.close(fig)
    print("saved", name)


# ------------------------------------------------------------------------------------------------ data
class Data:
    def __init__(self, res):
        self.res = res
        self.summary = json.load(open(os.path.join(res, "guided_summary.json")))
        self.cand = pd.read_csv(os.path.join(res, "guided_candidates.csv")).set_index("candidate", drop=False)
        self.abl = pd.read_csv(os.path.join(res, "guided_ablation.csv"))
        self.seeds = {}
        for p in sorted(glob.glob(os.path.join(res, "seed*.json"))):
            d = json.load(open(p))
            self.seeds[d["seed"]] = d
        self.thr = self.summary["thresholds"]
        self.hk = [k for k in self.summary["baseline_mean"]["val"] if k.startswith("HitRate")][0]
        self.nk = [k for k in self.summary["baseline_mean"]["val"] if k.startswith("NDCG")][0]
        self.base_val = self.summary["baseline_mean"]["val"]
        self.base_test = self.summary["baseline_mean"]["test"]
        self.accepted = set(self.summary["selection"]["acceptable"])
        self.pareto = set(self.summary["selection"]["pareto"])
        self.n_seeds = len(self.seeds)

    def per_seed(self, name, stage, split, metric):
        """values over seeds for candidate `name`; stage in {'pre','final'}."""
        out = []
        for s in sorted(self.seeds):
            r = next(c for c in self.seeds[s]["candidates"] if c["name"] == name)
            if stage == "pre":
                out.append(r["pre"][split][metric])
            else:
                src = r["post"] if r["post"] else r["pre"]
                out.append(r["final"]["val"][metric] if split == "val" else src["test"][metric])
        return np.array(out)

    def keep_of(self, name):
        return float(name.split("@")[1]) if name.startswith("struct@") and "+" not in name else None


# ------------------------------------------------------------------------------------------------ fig 1
def fig_workflow(out):
    fig, ax = plt.subplots(figsize=(7.2, 3.95))
    ax.set_xlim(-1.2, 101.2)
    ax.set_ylim(-4, 55)
    ax.axis("off")
    ax.grid(False)
    DARK = "#333333"

    def box(x0, x1, y0, y1, text, fc="#ffffff", ec=DARK, fs=7.2, bold=False):
        ax.add_patch(FancyBboxPatch((x0, y0), x1 - x0, y1 - y0, boxstyle="round,pad=0.0,rounding_size=1.6",
                                    fc=fc, ec=ec, lw=1.0))
        ax.text((x0 + x1) / 2, (y0 + y1) / 2, text, ha="center", va="center", fontsize=fs,
                fontweight="bold" if bold else "normal", linespacing=1.3)

    def diamond(cx, cy, w, h, text, fc="#fff6dc", fs=6.9):
        ax.add_patch(Polygon([(cx - w / 2, cy), (cx, cy + h / 2), (cx + w / 2, cy), (cx, cy - h / 2)], closed=True,
                             fc=fc, ec=DARK, lw=1.0))
        ax.text(cx, cy, text, ha="center", va="center", fontsize=fs, linespacing=1.25)

    def arrow(p, q, label=None, lp=(0, 0), color=DARK):
        ax.annotate("", xy=q, xytext=p, arrowprops=dict(arrowstyle="-|>", color=color, lw=1.1, shrinkA=0, shrinkB=0))
        if label:
            ax.text((p[0] + q[0]) / 2 + lp[0], (p[1] + q[1]) / 2 + lp[1], label, fontsize=7.2, fontweight="bold",
                    color=color, ha="center", va="center")

    blue, green_f, orange_f, red_f = "#eef3fb", "#e3f4ec", "#fdf1e6", "#fbe9e1"
    # ---- row 1
    box(0, 15, 37, 50, "A  Baseline\ntrained and\nvalidated", blue)
    box(18.5, 35.5, 37, 50, "B  Compress\nstructured · INT8\nunstructured · KD", blue)
    box(39, 56, 37, 50, "C  Quality loss\non validation\nsplit vs. baseline", blue)
    diamond(71, 43.5, 24, 15, "D  loss within\nthresholds?\nΔHit, ΔNDCG ≤ 0.02")
    box(87, 100, 37, 50, "Accept\n(record\nefficiency)", green_f, "#009E73", bold=True)
    arrow((15, 43.5), (18.5, 43.5)); arrow((35.5, 43.5), (39, 43.5)); arrow((56, 43.5), (59, 43.5))
    arrow((83, 43.5), (87, 43.5), "yes", (0, 2.3), C["ok"])
    # ---- row 2 / 3
    arrow((71, 36), (71, 31.2))
    ax.text(73.6, 35.0, "no", fontsize=7.2, fontweight="bold", color=C["bad"], ha="center", va="center")
    box(47, 84, 19, 31, "E  Fast recovery on a COPY of the model\nvalidate every 25 steps · early stop\n"
                        "best-validation snapshot · original kept", orange_f, "#E69F00")
    arrow((65, 19), (65, 16.2))
    diamond(65, 9, 26, 14, "Re-evaluate:\nwithin thresholds\nnow?")
    box(87, 100, 3, 15, "Accept\nrecovered\ncheckpoint", green_f, "#009E73", bold=True)
    arrow((78, 9), (87, 9), "yes", (0, 2.3), C["ok"])
    box(14, 42, 3, 15, "Reject candidate\nroll back to last acceptable\n(never replaces it)", red_f, "#D55E00")
    arrow((52, 9), (42, 9), "no", (0, 2.3), C["bad"])
    box(0, 40, 19, 31, "F  Select among accepted\ncandidates: Pareto set of\nvalidation quality vs efficiency\n(thresholds never relaxed)",
        blue)
    # ---- accepted-set bus (orthogonal connector into F)
    kw = dict(color=C["ok"], lw=1.2, ls=(0, (3, 2)), solid_capstyle="butt")
    ax.plot([93.5, 93.5], [37, 33.5], **kw)
    ax.plot([93.5, 93.5], [15, 33.5], **kw)
    ax.plot([93.5, 20], [33.5, 33.5], **kw)
    ax.annotate("", xy=(20, 31.2), xytext=(20, 33.5),
                arrowprops=dict(arrowstyle="-|>", color=C["ok"], lw=1.2, shrinkA=0, shrinkB=0))
    ax.text(30, 35.0, "accepted set", fontsize=7, color=C["ok"], style="italic", ha="center", va="bottom")
    ax.text(50, -2.6, "The held-out TEST split is used only for reporting — never for acceptance, early stopping "
                      "or checkpoint selection.", ha="center", va="center", fontsize=7.1, style="italic", color="#444444")
    return fig


# ------------------------------------------------------------------------------------------------ fig 2
def fig_quality_vs_keep(D, out):
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.1))
    keeps = sorted(k for k in map(D.keep_of, D.cand.index) if k is not None)
    names = [f"struct@{k:g}" for k in keeps]
    flops = [D.cand.loc[n, "dense_flops_k"] for n in names]
    for ax, key, mk, t, title, letter in ((axes[0], D.hk, "hit", D.thr["hit_abs"], "Hit Rate@10", "a"),
                                          (axes[1], D.nk, "ndcg", D.thr["ndcg_abs"], "NDCG@10", "b")):
        b = D.base_val[key]
        ax.axhspan(b - t, b + 0.03, color=C["band"], alpha=0.10, lw=0)
        ax.axhline(b - t, color=C["ok"], ls="--", lw=1.0)
        ax.axhline(b, color=C["base"], lw=1.0)
        for stage, col, mrk, lab, dx in (("pre", C["pre"], "o", "after compression", -0.006),
                                         ("final", C["rec"], "s", "after recovery (if needed)", 0.006)):
            vals = np.array([D.per_seed(n, stage, "val", key) for n in names])      # (keeps, seeds)
            ax.plot(np.array(keeps) + dx, vals.mean(1), marker=mrk, color=col, label=lab, zorder=3)
            for j in range(vals.shape[1]):
                ax.scatter(np.array(keeps) + dx, vals[:, j], s=9, color=col, alpha=0.35, zorder=2, lw=0)
        ax.set_xlabel("structured-pruning keep ratio")
        ax.set_ylabel(f"validation {title}")
        ax.set_title(title, loc="left", pad=16)
        ax.set_xticks(keeps)
        ax.set_xlim(0.22, 0.83)
        top = ax.twiny()
        top.set_xlim(ax.get_xlim())
        top.set_xticks(keeps)
        top.set_xticklabels([f"{f:,.0f}K" for f in flops], fontsize=6.6)
        top.tick_params(length=2, pad=1.5)
        top.spines["top"].set_visible(False)
        top.grid(False)
        top.set_xlabel("dense FLOPs per request", fontsize=7, labelpad=2)
        panel(ax, letter, dy=1.2)
    h = [Line2D([], [], color=C["pre"], marker="o", label="after compression (no recovery)"),
         Line2D([], [], color=C["rec"], marker="s", label="final (recovery only if a constraint was violated)"),
         Line2D([], [], color=C["pre"], marker="o", ls="", ms=3.5, alpha=0.5, label="individual seeds"),
         Line2D([], [], color=C["base"], lw=1.0, label="baseline (validation mean)"),
         Line2D([], [], color=C["ok"], ls="--", lw=1.0, label="acceptance threshold (baseline − 0.02)")]
    fig.legend(handles=h, loc="outside lower center", ncol=3, fontsize=7.2)
    return fig


# ------------------------------------------------------------------------------------------------ fig 3
def fig_ablation(D, out):
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.15))
    a = D.abl.copy()
    a["keep"] = a["candidate"].map(D.keep_of)
    a = a.sort_values("keep")
    keeps = a["keep"].values
    arms = (("baseline_extra_at_best_step", C["extra"], "D", "uncompressed baseline + same extra fine-tuning", -0.011),
            ("compressed_no_recovery", C["pre"], "o", "compressed, no recovery", 0.0),
            ("compressed_recovered", C["rec"], "s", "compressed + recovery (same budget)", 0.011))
    for ax, key, mk, title, letter in ((axes[0], D.hk, "hit", "Hit Rate@10", "a"), (axes[1], D.nk, "ndcg", "NDCG@10", "b")):
        base = np.array([D.seeds[s]["baseline"]["test"][key] for s in sorted(D.seeds)])
        ax.axhspan(base.mean() - base.std(), base.mean() + base.std(), color=C["base"], alpha=0.07, lw=0)
        ax.axhline(base.mean(), color=C["base"], ls=":", lw=1.2)
        for arm, col, mrk, lab, dx in arms:
            m, s = a[f"{arm}_test_{mk}_mean"].values, a[f"{arm}_test_{mk}_std"].values
            ax.errorbar(keeps + dx, m, yerr=s, color=col, marker=mrk, capsize=2.2, lw=1.4, elinewidth=0.9, label=lab,
                        zorder=3)
            # individual seeds
            for n, kp in zip(a["candidate"], keeps):
                vals = [next(r for r in D.seeds[s]["ablation"]["rows"] if r["name"] == n)[arm]["test"][key]
                        for s in sorted(D.seeds)]
                ax.scatter([kp + dx] * len(vals), vals, s=8, color=col, alpha=0.35, lw=0, zorder=2)
        ax.set_xlabel("keep ratio")
        ax.set_ylabel(f"held-out test {title}")
        ax.set_title(title, loc="left")
        ax.set_xticks(keeps)
        ax.set_xlim(0.2, 0.85)
        panel(ax, letter)
    hh, ll = axes[0].get_legend_handles_labels()
    hh.append(Line2D([], [], color=C["base"], ls=":", lw=1.2))
    ll.append("original baseline (mean ± std over seeds)")
    fig.legend(hh, ll, loc="outside lower center", ncol=2, fontsize=7.2)
    return fig


# ------------------------------------------------------------------------------------------------ fig 4
def repel_labels(fig, ax, items, avoid_xy, fs=6.8):
    """Greedy overlap-free label placement in display space: tries 12 directions at growing radii, adds
    leader lines for displaced labels, and falls back to the least-overlapping spot if nothing is free."""
    from matplotlib.transforms import Bbox
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    pts = ax.transData.transform(np.asarray(avoid_xy))
    rad = 0.0175 * fig.dpi * 7.2       # keep-out half-size around each marker (px)
    blocked = [Bbox([[x - rad, y - rad], [x + rad, y + rad]]) for x, y in pts]
    axbb = ax.get_window_extent(rend)
    angles = [90, 270, 0, 180, 45, 135, 315, 225, 60, 120, 300, 240, 20, 160, 340, 200]
    cands = [(r * np.cos(np.radians(a)), r * np.sin(np.radians(a))) for r in range(12, 112, 7) for a in angles]

    def area(b1, b2):
        w = max(0.0, min(b1.x1, b2.x1) - max(b1.x0, b2.x0))
        h = max(0.0, min(b1.y1, b2.y1) - max(b1.y0, b2.y0))
        return w * h

    # densest points first: they have the fewest free slots
    order = sorted(range(len(items)), key=lambda i: -sum(
        np.hypot(*(pts[i] - pts[j])) < 90 for j in range(len(pts)) if j != i))
    placed = []
    for i in order:
        x, y, label, kw = items[i]
        best = None
        for dx, dy in cands:
            far = np.hypot(dx, dy) > 15
            t = ax.annotate(label, (x, y), textcoords="offset points", xytext=(dx, dy), ha="center", va="center",
                            arrowprops=dict(arrowstyle="-", color="#6f6f6f", lw=0.7, shrinkA=1, shrinkB=5) if far else None,
                            **dict(dict(fontsize=fs), **kw))
            bb = t.get_window_extent(rend).expanded(1.05, 1.2)
            inside = bb.x0 >= axbb.x0 and bb.x1 <= axbb.x1 and bb.y0 >= axbb.y0 and bb.y1 <= axbb.y1
            cost = sum(area(bb, o) for o in placed + blocked) + (0 if inside else 1e6)
            if cost == 0:
                placed.append(bb)
                best = None
                break
            if best is None or cost < best[0]:
                best = (cost, dx, dy, far, bb)
            t.remove()
        if best is not None:               # nothing free: use the least-overlapping candidate
            _, dx, dy, far, bb = best
            ax.annotate(label, (x, y), textcoords="offset points", xytext=(dx, dy), ha="center", va="center",
                        arrowprops=dict(arrowstyle="-", color="#6f6f6f", lw=0.7, shrinkA=1, shrinkB=5) if far else None,
                        **dict(dict(fontsize=fs), **kw))
            placed.append(bb)


def fig_tradeoff(D, out):
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 4.5))
    xoff = {"baseline": 0.93, "quant": 1.0, "unstructured@0.4": 1.08, "struct@0.5": 0.96, "struct@0.5+quant": 1.04}
    base_flops = D.seeds[min(D.seeds)]["baseline"]["efficiency"]["dense_flops"] / 1e3
    h = [Line2D([], [], marker="o", ls="", color=C["ok"], label="accepted"),
         Line2D([], [], marker="o", ls="", color=C["bad"], label="rejected"),
         Line2D([], [], marker="o", ls="", color="white", mec="k", mew=1.5, label="Pareto-optimal (validation quality vs FLOPs)"),
         Line2D([], [], marker="*", ls="", color=C["base"], ms=9, label="baseline"),
         Line2D([], [], color=C["base"], ls=":", lw=1.0, label="baseline test quality")]
    fig.legend(handles=h, loc="outside lower center", ncol=5, fontsize=7.0, columnspacing=1.2, handletextpad=0.4)
    pending = []
    for ax, key, mk, title, letter in ((axes[0], D.hk, "hit", "Hit Rate@10", "a"), (axes[1], D.nk, "ndcg", "NDCG@10", "b")):
        bt = D.base_test[key]
        ax.axhline(bt, color=C["base"], ls=":", lw=1.0, zorder=1)
        ys = [r[f"final_test_{mk}_mean"] for _, r in D.cand.iterrows()] + [bt]
        pad = 0.012 if mk == "hit" else 0.009
        ax.set_ylim(min(ys) - pad, max(ys) + 1.7 * pad)
        ax.set_xscale("log")
        ax.set_xlim(70, 4400)
        ax.set_xlabel("dense FLOPs per request (thousands, log scale)")
        ax.set_ylabel(f"held-out test {title}")
        ax.set_title(title, loc="left")
        panel(ax, letter)
        pts, items = [], []
        for n, r in D.cand.iterrows():
            acc = n in D.accepted
            x, y = r["dense_flops_k"] * xoff.get(n, 1.0), r[f"final_test_{mk}_mean"]
            ax.scatter([x], [y], marker=MARK[r["family"]], s=58, color=C["ok"] if acc else C["bad"],
                       edgecolor="k" if n in D.pareto else "white", linewidth=1.5 if n in D.pareto else 0.6, zorder=3)
            pts.append((x, y))
            items.append((x, y, PRETTY[n], {}))
        bx = base_flops * xoff["baseline"]
        ax.scatter([bx], [bt], marker="*", s=150, color=C["base"], zorder=4)
        pts.append((bx, bt))
        items.append((bx, bt, "Baseline", dict(fontweight="bold")))
        pending.append((ax, items, pts))
    for ax, items, pts in pending:      # layout (incl. legend) is final once every axes is populated
        repel_labels(fig, ax, items, pts)
    return fig


# ------------------------------------------------------------------------------------------------ fig 5
def fig_acceptance(D, out):
    order = D.cand.sort_values("dense_flops_k", ascending=False)["candidate"].tolist()   # cheapest at the top
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.6), sharey=True)
    y = np.arange(len(order))
    for ax, mk, t, title, letter in ((axes[0], "hit", D.thr["hit_abs"], "Hit Rate@10 loss", "a"),
                                     (axes[1], "ndcg", D.thr["ndcg_abs"], "NDCG@10 loss", "b")):
        ax.axvspan(-0.02, t, color=C["band"], alpha=0.10, lw=0)
        ax.axvline(t, color=C["ok"], ls="--", lw=1.0)
        ax.axvline(0, color="#aaaaaa", lw=0.8)
        for i, n in enumerate(order):
            r = D.cand.loc[n]
            pre, fin = r[f"pre_val_{mk}_loss_mean"], r[f"final_val_{mk}_loss_mean"]
            col = C["ok"] if n in D.accepted else C["bad"]
            ax.plot([pre, fin], [i, i], color=col, lw=1.8, alpha=0.65, zorder=2)
            ax.scatter([pre], [i], s=34, facecolor="white", edgecolor=C["pre"], linewidth=1.4, zorder=3)
            ax.scatter([fin], [i], s=40, color=col, zorder=4)
        ax.set_yticks(y)
        ax.set_yticklabels([PRETTY[n] for n in order])
        ax.set_xlim(-0.02, 0.135)
        ax.set_xlabel("validation loss vs baseline (lower is better)")
        ax.set_title(title, loc="left")
        ax.grid(axis="y", alpha=0.0)
        panel(ax, letter, dx=-0.02 if mk == "hit" else -0.02)
    axes[0].invert_yaxis()
    h = [Line2D([], [], marker="o", ls="", mfc="white", mec=C["pre"], mew=1.4, label="after compression"),
         Line2D([], [], marker="o", ls="", color=C["ok"], label="final — accepted"),
         Line2D([], [], marker="o", ls="", color=C["bad"], label="final — rejected"),
         Line2D([], [], color=C["ok"], ls="--", lw=1.0, label="threshold (0.02) · green band = within budget")]
    fig.legend(handles=h, loc="outside lower center", ncol=4, fontsize=7.0, columnspacing=1.2)
    return fig


# ------------------------------------------------------------------------------------------------ fig 6
def fig_recovery_curves(D, out):
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.1), sharex=True)
    rows = {}
    for s in sorted(D.seeds):
        for r in D.seeds[s]["ablation"]["rows"]:
            rows.setdefault(r["name"], []).append(r["recovery_history"])
    names = sorted(rows, key=D.keep_of)
    cmap = plt.get_cmap("viridis")
    cols = {n: cmap(0.08 + 0.78 * i / max(1, len(names) - 1)) for i, n in enumerate(names)}
    for ax, key, title, t, letter in ((axes[0], D.hk, "Hit Rate@10", D.thr["hit_abs"], "a"),
                                      (axes[1], D.nk, "NDCG@10", D.thr["ndcg_abs"], "b")):
        b = D.base_val[key]
        ax.axhspan(b - t, b + 0.06, color=C["band"], alpha=0.09, lw=0)
        ax.axhline(b - t, color=C["ok"], ls="--", lw=1.0)
        ax.axhline(b, color=C["base"], ls=":", lw=1.1)
        for n in names:
            steps = [h["step"] for h in rows[n][0]]
            vals = np.array([[h["val"][key] for h in hist] for hist in rows[n]])
            ax.plot(steps, vals.mean(0), marker="o", ms=3.6, color=cols[n], lw=1.5,
                    label=f"keep {D.keep_of(n):g}")
        ec = np.array([[c["val"][key] for c in D.seeds[s]["ablation"]["baseline_extra_curve"]] for s in sorted(D.seeds)])
        es = [c["step"] for c in D.seeds[min(D.seeds)]["ablation"]["baseline_extra_curve"]]
        ax.plot(es, ec.mean(0), color=C["extra"], ls="--", lw=2.0, marker="D", ms=3.8, label="uncompressed baseline")
        ax.set_xlabel("recovery fine-tuning steps")
        ax.set_ylabel(f"validation {title}")
        ax.set_title(title, loc="left")
        ax.set_xticks(es)
        panel(ax, letter)
    hh, ll = axes[0].get_legend_handles_labels()
    hh += [Line2D([], [], color=C["base"], ls=":", lw=1.1), Line2D([], [], color=C["ok"], ls="--", lw=1.0)]
    ll += ["original baseline (validation)", "acceptance threshold"]
    fig.legend(hh, ll, loc="outside lower center", ncol=4, fontsize=7.0, columnspacing=1.1)
    return fig


# ------------------------------------------------------------------------------------------------ fig 7
def fig_timing(D, out, res):
    p1 = os.path.join(res, "efficiency_seed0.json")
    p2 = os.path.join(res, "efficiency_seed0_repeat_run.json")
    if not (os.path.exists(p1) and os.path.exists(p2)):
        return None
    r1 = {r["name"]: r for r in json.load(open(p1))["rows"]}
    r2 = {r["name"]: r for r in json.load(open(p2))["rows"]}
    names = [n for n in r1 if n in r2]
    bs = json.load(open(p1))["batch_sizes"]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0))
    x = np.arange(len(names))
    for ax, col, title, letter, logy in ((axes[0], f"latency_ms_bs{bs[0]}", f"latency, batch {bs[0]} (ms / request)", "a", False),
                                         (axes[1], f"throughput_bs{bs[-1]}", f"throughput, batch {bs[-1]} (requests / s)", "b", False)):
        a = np.array([r1[n][col] for n in names])
        b = np.array([r2[n][col] for n in names])
        for i in range(len(names)):
            ax.plot([i, i], [a[i], b[i]], color="#bbbbbb", lw=2.2, zorder=1)
        ax.scatter(x, a, marker="o", s=34, color=C["rec"], zorder=3, label="run 1")
        ax.scatter(x, b, marker="^", s=40, color=C["extra"], zorder=3, label="run 2 (identical models)")
        ax.set_xticks(x)
        ax.set_xticklabels([PRETTY.get(n, n) for n in names], rotation=40, ha="right", fontsize=7)
        ax.set_ylabel(title)
        ax.set_ylim(0, None)
        panel(ax, letter)
    axes[1].yaxis.set_major_formatter(mpl.ticker.FuncFormatter(lambda v, _: f"{v:,.0f}"))
    hh, ll = axes[0].get_legend_handles_labels()
    fig.legend(hh, ll, loc="outside lower center", ncol=2, fontsize=7.3)
    fig.suptitle("Wall-clock measurements on a shared single CPU core are noisy: same checkpoints, benchmarked twice",
                 fontsize=8.6, fontweight="bold")
    return fig


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=os.path.join(ROOT, "results", "guided"))
    ap.add_argument("--out", default=os.path.join(ROOT, "figures"))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    mpl.rcParams.update(RC)
    D = Data(args.results)
    save(fig_workflow(args.out), args.out, "fig1_workflow")
    save(fig_quality_vs_keep(D, args.out), args.out, "fig2_quality_vs_keep")
    save(fig_ablation(D, args.out), args.out, "fig3_finetuning_ablation")
    save(fig_tradeoff(D, args.out), args.out, "fig4_tradeoff")
    save(fig_acceptance(D, args.out), args.out, "fig5_acceptance")
    save(fig_recovery_curves(D, args.out), args.out, "fig6_recovery_curves")
    f7 = fig_timing(D, args.out, args.results)
    if f7 is not None:
        save(f7, args.out, "fig7_timing_noise")


if __name__ == "__main__":
    main()
