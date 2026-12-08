#!/usr/bin/env python3
"""Poster v4 figures for 'Crosscoding Through Time' (140 x 90 cm landscape). Sizes are 1:1 with the print.

Run:  uv run --with matplotlib --with numpy python make_figs.py
Data (copied from v3):
  plot_values.csv            camera-ready figure values (figure-sources/main-no-txc-pro/plot_values_without_txc_pro.csv)
  detection_backtracking.csv figs/camera_ready_backtracking/data/detection_matched_scaled_C1.csv (paper Table 3 / Fig. 5b)
"""
import csv, os, statistics as st
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter, FixedLocator, NullLocator

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "figs")
CM = 1 / 2.54
INK, MUTED, RULE = "#14171C", "#4A5360", "#D5D9DF"
BLUE, ORANGE, GREEN, SLATE, GRAY2 = "#2468B4", "#D36A20", "#1F8F6B", "#39424E", "#7C8594"

plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
    "mathtext.fontset": "stixsans", "pdf.fonttype": 42, "font.size": 28,
    "text.color": INK, "axes.labelcolor": INK, "axes.edgecolor": INK, "xtick.color": INK, "ytick.color": INK,
    "axes.linewidth": 2.4, "axes.spines.top": False, "axes.spines.right": False,
    "xtick.major.width": 2.4, "ytick.major.width": 2.4, "xtick.major.size": 10, "ytick.major.size": 10,
    "axes.labelsize": 28, "xtick.labelsize": 27, "ytick.labelsize": 27,
    "legend.fontsize": 27, "legend.frameon": False, "savefig.transparent": True,
})

ROWS = list(csv.DictReader(open(os.path.join(HERE, "plot_values.csv"))))
DET = list(csv.DictReader(open(os.path.join(HERE, "detection_backtracking.csv"))))
BASE_RATE = 0.1257329838122459  # mean held-out-fold prevalence (backtracking_headline.json)

# the four dictionaries compared throughout (key in fig 1c, display name, colour)
ARCHS = [("txc_base", "TXC", BLUE), ("tsae_paper", "T-SAE", ORANGE), ("topk_sae", "TopK SAE", SLATE),
         ("tfa", "TFA", GREEN)]


def sel(fig, panel=None, series=None):
    return [r for r in ROWS if r["figure"] == fig and (panel is None or r["panel"] == panel)
            and (series is None or r["series"] == series)]


def norm1c(arch, task):
    """Paper Fig. 1c min-max normalised score (0 = worst of TopK/T-SAE/TFA/TXC, 1 = best)."""
    r = [r for r in sel("1", "c", arch) if r["x"] == task][0]
    return float(r["y"]), float(r["raw_value"])


def det(arch, view, S=32, d="32768"):
    v = [float(r["mean_fold_average_precision"]) for r in DET
         if r["arch"] == arch and r["view"] == view and int(r["S"]) == S and r["d_sae"] == d]
    assert len(v) == 3, (arch, view, len(v))
    return st.mean(v), st.stdev(v)


def save(fig, name):
    fig.savefig(os.path.join(OUT, name))
    plt.close(fig)
    print("wrote", name)


def axes_cm(fig, W, H, L, R, B, T):
    return fig.add_axes([L / W, B / H, 1 - (L + R) / W, 1 - (B + T) / H])


# ------------------------------------------------------------------ row 3 left: Shamir curves (2/3 of box)
def fig_shamir():
    W, H = 31.6, 21.0
    fig = plt.figure(figsize=(W * CM, H * CM))
    order = [("sae", "TopK SAE", SLATE), ("tsae_paper_stacked", "T-SAE", ORANGE), ("tfa", "TFA", GREEN),
             ("txc", "TXC", BLUE)]
    panels = [("h=1", "secret needs 2 tokens"), ("h=2", "secret needs 3 tokens")]
    pw, gap, L, B, T = 12.2, 2.6, 4.0, 3.4, 4.2
    for i, (panel, title) in enumerate(panels):
        ax = fig.add_axes([(L + i * (pw + gap)) / W, B / H, pw / W, (H - B - T) / H])
        for key, name, c in order:
            rs = sorted(sel("3", panel, key), key=lambda r: float(r["x"]))
            x = np.array([float(r["x"]) for r in rs]); y = np.array([float(r["y"]) for r in rs])
            lo = np.array([float(r["lower"]) for r in rs]); hi = np.array([float(r["upper"]) for r in rs])
            hero = key == "txc"
            ax.fill_between(x, np.clip(lo, 0, 1), np.clip(hi, 0, 1), color=c, alpha=0.18, lw=0)
            ax.plot(x, y, color=c, lw=6 if hero else 3.6, marker="o", ms=13 if hero else 9, zorder=4 if hero else 3,
                    label=name if i == 0 else None)
        ax.axhline(1 / 11, color=INK, lw=2.2, ls=(0, (5, 4)), zorder=2)
        if i == 1:
            ax.text(10.3, 1 / 11 + 0.06, "chance", ha="right", va="bottom", fontsize=24, color=MUTED)
        if False: ax.text(10.3, 1 / 11, "chance", ha="left", va="center", fontsize=24, color=MUTED, clip_on=False)
        ax.set_title(title, fontsize=30, fontweight="bold", pad=14)
        ax.set_xlim(0.6, 10.4); ax.set_ylim(0, 1.05)
        ax.xaxis.set_major_locator(FixedLocator([1, 2, 3, 4, 5, 6, 10]))
        ax.yaxis.set_major_locator(FixedLocator([0, .5, 1]))
        ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
        ax.grid(axis="y", color=RULE, lw=1.8); ax.set_axisbelow(True)
        ax.set_xlabel("positions read by probe", labelpad=8)
        if i == 0:
            ax.set_ylabel("secret recovered", labelpad=6)
    h, l = fig.axes[0].get_legend_handles_labels()
    want = ["TXC", "T-SAE", "TopK SAE", "TFA"]
    h = [h[l.index(w)] for w in want]
    fig.legend(h, want, loc="upper center", bbox_to_anchor=(0.5, 1.0), ncol=4, handlelength=1.4, columnspacing=1.4,
               fontsize=27)
    save(fig, "fig_shamir.pdf")


# ------------------------------------------------------------------ one-number-per-arch summary bars (1/3 of box)
def summary_bars(name, tasks, raw_fmt, raw_label, title):
    W, H = 21.0, 21.0
    fig = plt.figure(figsize=(W * CM, H * CM))
    ax = axes_cm(fig, W, H, L=7.4, R=2.6, B=3.6, T=3.8)
    vals = []
    for key, lab, c in ARCHS:
        ns, raws = zip(*[norm1c(key, t) for t in tasks])
        vals.append((lab, c, float(np.mean(ns)), raws))
    best = max(v[2] for v in vals)
    ys = np.arange(len(vals))[::-1]
    for y, (lab, c, m, raws) in zip(ys, vals):
        top = np.isclose(m, best)
        ax.barh(y, m, height=0.62, color=c, lw=0, zorder=2)
        ax.text(m + 0.03, y, f"{m:.2f}", va="center", ha="left", fontsize=38 if top else 30,
                fontweight="bold" if top else "normal", clip_on=False)
        ax.text(-0.04, y + 0.06, lab, transform=ax.get_yaxis_transform(), ha="right", va="bottom",
                fontsize=31, fontweight="bold")
        ax.text(-0.04, y + 0.02, raw_fmt(raws), transform=ax.get_yaxis_transform(), ha="right", va="top",
                fontsize=21, color=MUTED)
    ax.set_xlim(0, 1.22); ax.spines["bottom"].set_bounds(0, 1); ax.set_ylim(-0.6, len(vals) - 0.4)
    ax.xaxis.set_major_locator(FixedLocator([0, .5, 1]))
    ax.xaxis.set_major_formatter(lambda v, _: f"{v:g}")
    ax.yaxis.set_major_locator(NullLocator()); ax.spines["left"].set_visible(False)
    ax.grid(axis="x", color=RULE, lw=1.8); ax.set_axisbelow(True)
    ax.set_xlabel("mean normalised score", labelpad=8)
    fig.text(0.5, 1 - 1.1 / H, title, ha="center", va="top", fontsize=30, fontweight="bold")
    fig.text(0.5, 1 - 2.45 / H, raw_label, ha="center", va="top", fontsize=22, color=MUTED)
    save(fig, name)


def fig_synth_summary():
    summary_bars("fig_synth_summary.pdf", ["Denoising", "Coupling"],
                 lambda r: f"R² {r[0]:.2f}  ·  AUC {r[1]:.2f}",
                 "denoising R²  ·  coupling AUC", "Held-out synthetic tasks")


def fig_wild_summary():
    summary_bars("fig_wild_summary.pdf", ["Sparse Probing", "RLHF", "EM"],
                 lambda r: f"{r[0]:.2f} · {r[1]:.1f} · {r[2]:.1f}",
                 "probing AUC · RLHF · EM range", "Non-temporal real-model tasks")


# ------------------------------------------------------------------ row 3 right: backtracking detection (2/3 of box)
def fig_bt():
    bars = [("TXC", "one code for the window", "txc_base", "native", BLUE),
            ("TopK SAE", "last token", "topk_sae", "last", SLATE),
            ("T-SAE", "last token", "tsae_paper", "last", ORANGE),
            ("Stacked SAE", "one SAE per position", "stacked_sae", "position_identity", GRAY2)]
    vals = [det(a, v) for _, _, a, v, _ in bars]
    for (n, *_), (m, s) in zip(bars, vals):
        print(f"  {n:12s} AP@32 = {m:.4f} +- {s:.4f}")
    W, H = 42.5, 14.0
    fig = plt.figure(figsize=(W * CM, H * CM))
    ax = axes_cm(fig, W, H, L=11.5, R=1.0, B=3.0, T=2.4)
    ys = np.arange(len(bars))[::-1].astype(float)
    ax.axvline(BASE_RATE, color=INK, lw=2.4, ls=(0, (5, 4)), zorder=5)
    ax.annotate("base rate", (BASE_RATE, 1.0), xycoords=("data", "axes fraction"), xytext=(0, 8),
                textcoords="offset points", ha="center", va="bottom", fontsize=23, color=MUTED, annotation_clip=False)
    for y, (lab, sub, _, _, c), (m, s) in zip(ys, bars, vals):
        hero = lab == "TXC"
        ax.barh(y, BASE_RATE, height=0.66, color=c, alpha=0.38, zorder=2, lw=0)
        ax.barh(y, m - BASE_RATE, left=BASE_RATE, height=0.66, color=c, zorder=2, lw=0)
        ax.plot([m - s, m + s], [y, y], color=INK, lw=3, zorder=3, solid_capstyle="butt")
        ax.text(m + s + 0.004, y, f"{m:.3f}", va="center", ha="left", zorder=4,
                fontsize=40 if hero else 30, fontweight="bold" if hero else "normal")
        ax.text(-0.006, y + 0.04, lab, transform=ax.get_yaxis_transform(), ha="right", va="bottom",
                fontsize=32 if hero else 28, fontweight="bold")
        ax.text(-0.006, y + 0.0, sub, transform=ax.get_yaxis_transform(), ha="right", va="top",
                fontsize=21, color=MUTED)
    m_txc, m_best = vals[0][0], max(v[0] for v in vals[1:])
    ax.annotate("", xy=(m_txc, ys[0] + 0.5), xytext=(m_best, ys[0] + 0.5),
                arrowprops=dict(arrowstyle="<->", lw=3, color=INK, shrinkA=0, shrinkB=0), annotation_clip=False)
    ax.text(m_best - 0.004, ys[0] + 0.5, f"+{(m_txc / m_best - 1) * 100:.0f}%", ha="right", va="center",
            fontsize=32, fontweight="bold")
    ax.set_xlim(0, 0.29); ax.set_ylim(-0.5, len(bars) - 0.25)
    ax.xaxis.set_major_locator(FixedLocator([0, 0.05, 0.10, 0.15, 0.20, 0.25]))
    ax.xaxis.set_major_formatter(lambda v, _: f"{v:.2f}".rstrip("0").rstrip(".") if v else "0")
    ax.yaxis.set_major_locator(NullLocator()); ax.spines["left"].set_visible(False)
    ax.grid(axis="x", color=RULE, lw=1.8); ax.set_axisbelow(True)
    ax.set_xlabel("average precision  ·  sparse probe on 32 features  ·  mean ± s.d., 3 seeds", labelpad=8)
    save(fig, "fig_bt.pdf")


# ------------------------------------------------------------------ row 4 middle: paper rose + backtracking detection
def fig_rose():
    """Paper Fig. 1c radar (plots/2026-05-07_paper_fig1_rose): headline metric per task, min-max normalised across
    the architectures shown. Axis order and styling follow the paper; the Backtracking axis is detection AP@32
    (paper Fig. 5b). TFA has no camera-ready backtracking detection run, so its outline breaks there."""
    archs = [("topk_sae", "TopK SAE", SLATE), ("tsae_paper", "T-SAE", ORANGE), ("tfa", "TFA", GREEN),
             ("txc_base", "TXC", BLUE)]
    raw = {}
    for task in ["Denoising", "Coupling", "Sparse Probing"]:
        raw[task] = {k: norm1c(k, task)[1] for k, *_ in archs}
    raw["Backtracking\ndetection"] = {"topk_sae": det("topk_sae", "last")[0], "tsae_paper": det("tsae_paper", "last")[0],
                                      "txc_base": det("txc_base", "native")[0], "tfa": None}
    for task in ["RLHF", "EM"]:
        raw[task] = {k: norm1c(k, task)[1] for k, *_ in archs}
    axes_ = list(raw)
    # five paper axes: the paper's stored Fig. 1c normalised values; backtracking: min-max over available archs
    bt = [v for v in raw["Backtracking\ndetection"].values() if v is not None]
    norm = {}
    for k, *_ in archs:
        row = []
        for t in axes_:
            if t.startswith("Backtracking"):
                v = raw[t][k]
                row.append(None if v is None else (v - min(bt)) / (max(bt) - min(bt)))
            else:
                row.append(norm1c(k, t)[0])
        norm[k] = row
    for k, lab, _ in archs:
        print(f"  {lab:9s}", "  ".join("  -  " if v is None else f"{v:.2f}" for v in norm[k]))
    W, H = 34.0, 10.4
    fig = plt.figure(figsize=(W * CM, H * CM))
    D = 6.6
    ax = fig.add_axes([6.4 / W, 1.9 / H, D / W, D / H], projection="polar")
    n = len(axes_)
    ang = np.linspace(0, 2 * np.pi, n, endpoint=False)
    for k, lab, c in archs:
        v = norm[k]
        hero = k == "txc_base"
        segs, cur = [], []
        for i in list(range(n)) + [0]:
            if v[i] is None:
                if cur: segs.append(cur); cur = []
            else:
                cur.append((ang[i] if i or not cur else 2 * np.pi, v[i]))
        if cur: segs.append(cur)
        if None not in v:
            ax.fill(np.r_[ang, ang[0]], np.r_[v, v[0]], color=c, alpha=0.10, lw=0)
        for seg in segs:
            th, r = zip(*seg)
            ax.plot(th, r, "-o", color=c, lw=4.2 if hero else 2.6, ms=9 if hero else 7, zorder=4 if hero else 3)
        ax.plot([], [], "-o", color=c, lw=4.2 if hero else 2.6, ms=9 if hero else 7, label=lab)
    ax.set_xticks(ang); ax.set_xticklabels([])
    for th, lab in zip(ang, axes_):
        lab = lab.replace("Sparse Probing", "Concept\nprobing")
        c, sn = np.cos(th), np.sin(th)
        ha = "left" if c > 0.3 else ("right" if c < -0.3 else "center")
        va = "bottom" if sn > 0.3 else ("top" if sn < -0.3 else "center")
        ax.text(th, 1.16, lab, ha=ha, va=va, fontsize=21, clip_on=False)
    ax.set_yticks([0.25, 0.5, 0.75, 1.0]); ax.set_yticklabels([])
    ax.set_ylim(0, 1.05); ax.set_rlabel_position(90)
    ax.grid(True, linestyle=":", color=MUTED, alpha=0.6, lw=1.4); ax.spines["polar"].set_color("#aaaaaa")
    ax.tick_params(axis="x", pad=18)
    fig.legend(loc="center left", bbox_to_anchor=((6.4 + D + 5.6) / W, 0.55), fontsize=25, handlelength=1.6,
               labelspacing=0.5)
    save(fig, "fig_rose.pdf")


# ------------------------------------------------------------------ v4.1: vertical bar charts
def vbars(ax, labels, vals, cols, errs=None, fmt="{:.2f}", hero_idx=0, floor=None, fsz=(34, 28)):
    xs = np.arange(len(vals))
    for i, (x, v, c) in enumerate(zip(xs, vals, cols)):
        hero = i == hero_idx
        if floor is not None:
            ax.bar(x, min(v, floor), width=0.66, color=c, alpha=0.38, lw=0, zorder=2)
            ax.bar(x, v - floor, bottom=floor, width=0.66, color=c, lw=0, zorder=2)
        else:
            ax.bar(x, v, width=0.66, color=c, lw=0, zorder=2)
        top = v
        if errs is not None:
            ax.plot([x, x], [v - errs[i], v + errs[i]], color=INK, lw=3, zorder=3)
            top = v + errs[i]
        ax.text(x, top, fmt.format(v), ha="center", va="bottom", fontsize=fsz[0] if hero else fsz[1],
                fontweight="bold" if hero else "normal")
    ax.set_xticks(xs, labels, fontsize=24)
    ax.set_xlim(-0.6, len(vals) - 0.4)
    for t, i in zip(ax.get_xticklabels(), range(len(labels))):
        t.set_fontweight("bold" if i == hero_idx else "normal")
    ax.tick_params(axis="x", length=0, pad=10)
    ax.grid(axis="y", color=RULE, lw=1.8); ax.set_axisbelow(True)


def synth_overall():
    """One number per architecture: min-max over the 4 dictionaries on each of Denoising, Coupling, Shamir,
    then averaged. Shamir = mean accuracy over h=1,2 with the probe reading 10 positions."""
    shamir_key = {"txc_base": "txc", "tsae_paper": "tsae_paper_stacked", "topk_sae": "sae", "tfa": "tfa"}
    raw = {}
    for k, *_ in ARCHS:
        den, cou = norm1c(k, "Denoising")[1], norm1c(k, "Coupling")[1]
        sh = np.mean([float([r for r in sel("3", h, shamir_key[k]) if float(r["x"]) == 10][0]["y"])
                      for h in ("h=1", "h=2")])
        raw[k] = (den, cou, sh)
    keys = [k for k, *_ in ARCHS]
    score = {k: 0.0 for k in keys}
    for j in range(3):
        col = [raw[k][j] for k in keys]
        lo, hi = min(col), max(col)
        for k in keys:
            score[k] += (raw[k][j] - lo) / (hi - lo) / 3
    return score, raw


def fig_synth_summary():
    """Raw result per synthetic task and architecture. Shamir: 3-token secret, probe on 10 positions (Fig. 3);
    Denoising R^2 and Coupling gAUC: paper Fig. 2a, bars = mean, whiskers = min-max over stored runs."""
    shamir_key = {"txc_base": "txc", "tsae_paper": "tsae_paper_stacked", "topk_sae": "sae", "tfa": "tfa"}
    f2 = {"txc_base": "txc_base", "tsae_paper": "tsae_paper", "topk_sae": "topk_sae", "tfa": "tfa_pos"}
    order = [ARCHS[0], ARCHS[1], ARCHS[2], ARCHS[3]]  # TXC, T-SAE, TopK, TFA
    tasks = []
    sh = [[r for r in sel("3", "h=2", shamir_key[k]) if float(r["x"]) == 10][0] for k, *_ in order]
    tasks.append(("Shamir", "accuracy · dashed = chance", [float(r["y"]) for r in sh],
                  [(float(r["lower"]), float(r["upper"])) for r in sh], (0, 1.0), "{:.0%}"))
    for name, series, metric in [("Denoising", "denoising", "R²"), ("Coupling", "coupling", "global AUC")]:
        rs = [[r for r in sel("2", "a", series) if r["x"] == f2[k]][0] for k, *_ in order]
        tasks.append((name, metric, [float(r["y"]) for r in rs], [(float(r["lower"]), float(r["upper"])) for r in rs],
                      (0, 0.55) if name == "Denoising" else (0, 1.0), "{:.2f}"))
    # all four architectures on every task, grouped by task, each in its own metric
    W, H = 31.6, 21.0
    fig = plt.figure(figsize=(W * CM, H * CM))
    ax = axes_cm(fig, W, H, L=3.6, R=0.6, B=3.4, T=4.2)
    bw = 0.2
    for i, (name, metric, vals, rng, ylim, fmt) in enumerate(tasks):
        print(f"  {name:10s}", "  ".join(f"{o[1]} {v:.3f}" for o, v in zip(order, vals)))
        for j, ((_, lab, c), v, (lo, hi)) in enumerate(zip(order, vals, rng)):
            x = i + (j - 1.5) * bw * 1.06
            ax.bar(x, v, width=bw, color=c, lw=0, zorder=2, label=lab if i == 0 else None)
            if hi > lo:
                ax.plot([x, x], [max(lo, 0), hi], color=INK, lw=2.2, zorder=3)
            txt = (f"{v:.0%}" if name == "Shamir" else f"{v:.2f}").lstrip("0") if name != "Shamir" else f"{v:.0%}"
            ax.text(x, max(v, hi) + 0.015, txt, ha="center", va="bottom", rotation=90,
                    fontsize=21 if j == 0 else 18, fontweight="bold" if j == 0 else "normal")
        ax.text(i, -0.04, name, ha="center", va="top", fontsize=27, fontweight="bold")
        ax.text(i, -0.12, metric, ha="center", va="top", fontsize=21, color=MUTED)
    ax.plot([-0.45, 0.45], [1 / 11, 1 / 11], color=INK, lw=2, ls=(0, (5, 4)), zorder=4)
    ax.set_xlim(-0.55, 2.55); ax.set_ylim(0, 1.18); ax.spines["left"].set_bounds(0, 1)
    ax.yaxis.set_major_locator(FixedLocator([0, .5, 1])); ax.set_xticks([])
    ax.grid(axis="y", color=RULE, lw=1.5); ax.set_axisbelow(True)
    fig.legend(loc="upper center", bbox_to_anchor=(0.5, 1.0), ncol=4, fontsize=27, handlelength=1.0,
               handleheight=1.0, columnspacing=1.0, handletextpad=0.4)
    save(fig, "fig_synth_summary.pdf")


def fig_bt_numbers():
    """Paper (camera-ready) backtracking results: Fig. 5b detection, Fig. 5a steering."""
    det_bars = [("TXC", "txc_base", "native", BLUE), ("TopK", "topk_sae", "last", SLATE),
                ("T-SAE", "tsae_paper", "last", ORANGE), ("Stacked", "stacked_sae", "position_identity", GRAY2)]
    dv = [det(a, v) for _, a, v, _ in det_bars]
    steer_keys = [("TXC", "txc_base", BLUE), ("TopK", "topk_last", SLATE), ("T-SAE", "tsae_last", ORANGE),
                  ("Stacked", "stacked_atoms", GRAY2)]
    sv = [float(sel("5", "a", f"{k}_steered")[0]["y"]) - float(sel("5", "a", f"{k}_unsteered")[0]["y"])
          for _, k, _ in steer_keys]
    print("  detection", [f"{m:.3f}" for m, _ in dv], " steering", [f"{v:+.3f}" for v in sv])
    W, H = 33.0, 17.5
    fig = plt.figure(figsize=(W * CM, H * CM))
    pw, L, gap, B, T = 12.4, 3.4, 4.4, 2.0, 4.2
    ax = fig.add_axes([L / W, B / H, pw / W, (H - B - T) / H])
    vbars(ax, [b[0] for b in det_bars], [m for m, _ in dv], [b[3] for b in det_bars], errs=[s for _, s in dv],
          fmt="{:#.2g}", floor=BASE_RATE)
    ax.axhline(BASE_RATE, color=INK, lw=2.4, ls=(0, (5, 4)), zorder=5)
    ax.set_ylim(0, 0.29); ax.yaxis.set_major_locator(FixedLocator([0, 0.1, 0.2])); ax.spines["left"].set_bounds(0, .25)
    ax.set_ylabel("average precision", labelpad=6)
    ax.set_title("Detection", fontsize=31, fontweight="bold", pad=44)
    ax.text(0.5, 1.02, "32-feature probe · dashed = base rate", transform=ax.transAxes, ha="center", fontsize=23,
            color=MUTED)
    ax2 = fig.add_axes([(L + pw + gap) / W, B / H, pw / W, (H - B - T) / H])
    vbars(ax2, [b[0] for b in steer_keys], sv, [b[2] for b in steer_keys], fmt="+{:#.2g}", hero_idx=0, fsz=(30, 23))
    ax2.set_ylim(0, 0.13); ax2.yaxis.set_major_locator(FixedLocator([0, 0.05, 0.1]))
    ax2.set_ylabel("added backtracks / answer", labelpad=6)
    ax2.set_title("Steering", fontsize=31, fontweight="bold", pad=44)
    ax2.text(0.5, 1.02, "vs. unsteered (0.21)", transform=ax2.transAxes, ha="center", fontsize=23, color=MUTED)
    save(fig, "fig_bt_numbers.pdf")



def fig_real_evals():
    """Held-out real-model evals, raw headline metric per task (paper Fig. 1c sources)."""
    order = ARCHS  # TXC, T-SAE, TopK SAE, TFA
    tasks = [("Concept probing", "mean AUC", "Sparse Probing", (0.7, 0.92), "{:.2f}"),
             ("HH-RLHF", "steering grade", "RLHF", (0, 2.2), "{:.1f}"),
             ("Emergent misalignment", "alignment shift", "EM", (0, 28), "{:.0f}")]
    W, H = 64.0, 8.8
    fig = plt.figure(figsize=(W * CM, H * CM))
    pw, L, gap, B, T = 12.0, 3.0, 4.6, 0.5, 2.6
    for i, (name, metric, key, ylim, fmt) in enumerate(tasks):
        vals = [norm1c(k, key)[1] for k, *_ in order]
        print(f"  {name:22s}", "  ".join(f"{o[1]} {v:.3f}" for o, v in zip(order, vals)))
        ax = fig.add_axes([(L + i * (pw + gap)) / W, B / H, pw / W, (H - B - T) / H])
        for j, ((_, lab, c), v) in enumerate(zip(order, vals)):
            ax.bar(j, v - ylim[0], bottom=ylim[0], width=0.72, color=c, lw=0, zorder=2,
                   label=lab if i == 0 else None)
            ax.text(j, v + (ylim[1] - ylim[0]) * 0.02, fmt.format(v), ha="center", va="bottom",
                    fontsize=23 if j == 0 else 20, fontweight="bold" if j == 0 else "normal")
        ax.set_xlim(-0.6, 3.6); ax.set_ylim(ylim[0], ylim[1] * 1.0 + (ylim[1] - ylim[0]) * 0.12)
        ax.spines["left"].set_bounds(*ylim)
        ax.yaxis.set_major_locator(FixedLocator([ylim[0], ylim[1]])); ax.tick_params(axis="y", labelsize=20)
        ax.set_xticks([]); ax.grid(axis="y", color=RULE, lw=1.5); ax.set_axisbelow(True)
        ax.text(0.5, 1.0 + 1.25 / (H - B - T), name, transform=ax.transAxes, ha="center", va="bottom",
                fontsize=26, fontweight="bold")
        ax.text(0.5, 1.0 + 0.45 / (H - B - T), metric, transform=ax.transAxes, ha="center", va="bottom",
                fontsize=21, color=MUTED)
    fig.legend(loc="center left", bbox_to_anchor=((L + 3 * pw + 2 * gap + 1.4) / W, 0.45), fontsize=25,
               handlelength=1.0, handleheight=1.0, labelspacing=0.45)
    save(fig, "fig_real_evals.pdf")


if __name__ == "__main__":
    fig_shamir()
    fig_synth_summary()
    fig_bt_numbers()
    fig_real_evals()
    fig_rose()
