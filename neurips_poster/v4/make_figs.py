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
    W, H = 42.5, 21.0
    fig = plt.figure(figsize=(W * CM, H * CM))
    order = [("sae", "TopK SAE", SLATE), ("tsae_paper_stacked", "T-SAE", ORANGE), ("tfa", "TFA", GREEN),
             ("txc", "TXC", BLUE)]
    panels = [("h=1", "secret needs 2 tokens"), ("h=2", "secret needs 3 tokens")]
    pw, gap, L, B, T = 17.2, 3.2, 4.4, 3.4, 4.6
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
        ax.set_xlabel("token positions read by the probe", labelpad=8)
        if i == 0:
            ax.set_ylabel("secret recovered", labelpad=6)
    fig.legend(loc="upper center", bbox_to_anchor=(0.5, 1.0), ncol=4, handlelength=1.6, columnspacing=2.0,
               fontsize=29)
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


# ------------------------------------------------------------------ row 4 middle: rose diagram
def rose_scores():
    """Per-axis scores in [0, 1] for TopK SAE, T-SAE, TXC. Normalisations noted in the poster fine print."""
    names = ["txc_base", "tsae_paper", "topk_sae"]
    axes = {}
    # synthetic + non-temporal tasks: paper Fig. 1c min-max scores
    for task, lab in [("Denoising", "Denoising"), ("Coupling", "Coupling"), ("Sparse Probing", "Concept\nprobing"),
                      ("RLHF", "HH-RLHF"), ("EM", "Emergent\nmisalign.")]:
        axes[lab] = [norm1c(n, task)[0] for n in names]
    # Shamir h=2 at 10 positions: (acc - chance) / (best - chance)
    sh = [float([r for r in sel("3", "h=2", k) if float(r["x"]) == 10][0]["y"])
          for k in ["txc", "tsae_paper_stacked", "sae"]]
    axes["Shamir"] = [max(0.0, (v - 1 / 11)) / (max(sh) - 1 / 11) for v in sh]
    # backtracking detection: (AP - base rate) / (best - base rate)
    ap = [float(sel("5", "b", k)[0]["y"]) for k in ["txc_base", "tsae_last", "topk_last"]]
    axes["Backtrack\ndetect"] = [(v - BASE_RATE) / (max(ap) - BASE_RATE) for v in ap]
    # backtracking steering: added events per answer / best
    add = [float(sel("5", "a", f"{k}_steered")[0]["y"]) - float(sel("5", "a", f"{k}_unsteered")[0]["y"])
           for k in ["txc_base", "tsae_last", "topk_last"]]
    axes["Backtrack\nsteer"] = [v / max(add) for v in add]
    order = ["Shamir", "Denoising", "Coupling", "Backtrack\ndetect", "Backtrack\nsteer", "Concept\nprobing",
             "HH-RLHF", "Emergent\nmisalign."]
    return order, np.array([axes[k] for k in order])  # (n_axes, 3)


def fig_rose():
    order, S = rose_scores()
    for k, v in zip(order, S):
        print(f"  {k.replace(chr(10), ' '):20s} TXC {v[0]:.2f}  T-SAE {v[1]:.2f}  TopK {v[2]:.2f}")
    W, H = 27.0, 8.6
    fig = plt.figure(figsize=(W * CM, H * CM))
    D = 6.0
    ax = fig.add_axes([3.4 / W, 1.3 / H, D / W, D / H], projection="polar")
    n = len(order)
    theta = np.linspace(0, 2 * np.pi, n, endpoint=False)
    sector = 2 * np.pi / n
    cols = [(BLUE, "TXC"), (ORANGE, "T-SAE"), (SLATE, "TopK SAE")]
    w = sector / 3.6
    for j, (c, lab) in enumerate(cols):
        ax.bar(theta + (j - 1) * w, 0.12 + 0.88 * S[:, j], width=w * 0.92, bottom=0.0, color=c, lw=0, label=lab)
    ax.set_theta_zero_location("N"); ax.set_theta_direction(-1)
    ax.set_ylim(0, 1.0); ax.set_yticks([0.56, 1.0]); ax.set_yticklabels([])
    ax.set_xticks(theta); ax.set_xticklabels(order, fontsize=21)
    ax.tick_params(axis="x", pad=2)
    ax.grid(color=RULE, lw=1.4); ax.spines["polar"].set_color(RULE)
    fig.legend(loc="center left", bbox_to_anchor=((D + 6.6) / W, 0.64), fontsize=27, handlelength=1.1,
               handleheight=1.1, labelspacing=0.6)
    fig.text((D + 6.6) / W, 0.2, "temporal tasks: first five\nclockwise from top", fontsize=20, color=MUTED,
             va="center")
    save(fig, "fig_rose.pdf")


if __name__ == "__main__":
    fig_shamir()
    fig_synth_summary()
    fig_wild_summary()
    fig_bt()
    fig_rose()
