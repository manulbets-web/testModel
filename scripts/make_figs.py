"""Figures for reports/ (static PNGs)."""
import json
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
REP = ROOT / "reports"
BLUE, ORANGE, INK, INK2, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
                     "axes.axisbelow": True, "figure.dpi": 150, "savefig.bbox": "tight", "font.family": "DejaVu Sans"})


def fig_monthly():
    rb = json.load(open(REP / "robustness.json"))
    bm = rb["beta_by_month_itf"]
    months = sorted(bm)
    ev = pd.read_parquet(ROOT / "data" / "derived" / "kalshi_events.parquet")
    ev = ev[ev.level == "ITF"]
    ev["month"] = pd.to_datetime(ev.start).dt.strftime("%Y-%m")
    vol = ev.groupby("month").vol.median()
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(7.2, 5.6), sharex=True, height_ratios=[3, 1.5])
    x = np.arange(len(months))
    for key, col, lab, off in (("all", BLUE, "all ITF matches", -0.06), ("no_line", ORANGE, "ITF matches with no Pinnacle line", 0.06)):
        xs = [i + off for i, m in enumerate(months) if bm[m][key]]
        b = [bm[m][key]["beta"] for m in months if bm[m][key]]
        s = [1.96 * bm[m][key]["se"] for m in months if bm[m][key]]
        a1.errorbar(xs, b, yerr=s, color=col, lw=2, marker="o", ms=6, capsize=0, elinewidth=1.2, label=lab)
    a1.axhline(0, color=INK2, lw=1)
    a1.set_ylabel("share of the model-vs-price gap\nthat showed up in results")
    a1.set_title("Kalshi ITF match winners: the model's information faded as the market grew", loc="left", color=INK, fontsize=11)
    a1.legend(frameon=False, loc="lower left")
    a2.bar(x, [vol.get(m, np.nan) / 1000 for m in months], color=BLUE, width=0.6)
    a2.set_ylabel("median contracts\nper match (thousands)")
    a2.set_xticks(x)
    a2.set_xticklabels([pd.Timestamp(m + "-01").strftime("%b") for m in months])
    a2.set_xlabel("2026")
    a2.grid(axis="x", visible=False)
    a1.grid(axis="x", visible=False)
    fig.savefig(REP / "fig_itf_information_by_month.png")
    plt.close(fig)


def fig_threshold():
    k = json.load(open(REP / "kalshi_bt.json"))["threshold_curves"]
    thr = [0.0, 0.02, 0.04, 0.06, 0.08, 0.10, 0.15]
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    for mode, col, lab in (("maker", BLUE, "resting orders (maker, no fee)"), ("taker", ORANGE, "taking (fee + 1 cent slippage)")):
        r = [k[f"ITF|{mode}|thr{t:.2f}"] for t in thr]
        y = np.array([v["roi"] for v in r]) * 100
        lo = np.array([v["roi_ci95"][0] for v in r]) * 100
        hi = np.array([v["roi_ci95"][1] for v in r]) * 100
        ax.fill_between(np.array(thr) * 100, lo, hi, color=col, alpha=0.12, lw=0)
        ax.plot(np.array(thr) * 100, y, color=col, lw=2, marker="o", ms=6, label=lab)
    ax.axhline(0, color=INK2, lw=1)
    ax.set_xlabel("minimum model edge before betting (cents per $1 contract)")
    ax.set_ylabel("return on stake, %")
    ax.set_title("Kalshi ITF, Apr-Dec 2026: return by edge threshold (bands: 95% bootstrap interval)", loc="left", color=INK, fontsize=11)
    ax.legend(frameon=False, loc="upper left")
    fig.savefig(REP / "fig_itf_threshold_curves.png")
    plt.close(fig)


def fig_ladder():
    L = json.load(open(REP / "ladder.json"))
    names = list(L)
    labels = {"M0_elo": "M0  Elo", "M1_graphBT_flat": "M1  graph Bradley-Terry, flat prior", "M2_hierarchy": "M2  + hierarchy (entry groups)",
              "M3_market_expdecay": "M3  + closing-line edges, plain decay", "M4_market_drift": "M4  + drift-aware line edges (production)", "M5_surface": "M5  + surface layer"}
    v = [L[n]["periods"]["test_2025_26"]["all"]["ll"] for n in names]
    fig, ax = plt.subplots(figsize=(7.2, 3.2))
    y = np.arange(len(names))[::-1]
    ax.hlines(y, min(v) - 0.002, v, color=GRID, lw=1)
    ax.plot(v, y, "o", color=BLUE, ms=8)
    for xi, yi in zip(v, y):
        ax.text(xi + 0.0006, yi, f"{xi:.4f}", va="center", color=INK, fontsize=9)
    ax.set_yticks(y)
    ax.set_yticklabels([labels.get(n, n) for n in names], color=INK)
    ax.set_xlabel("log loss on match results, 2025-26 hold-out (lower is better)")
    ax.set_title("Each model iteration on the hold-out period", loc="left", color=INK, fontsize=11)
    ax.grid(axis="y", visible=False)
    ax.set_xlim(min(v) - 0.002, max(v) + 0.004)
    fig.savefig(REP / "fig_ladder.png")
    plt.close(fig)


if __name__ == "__main__":
    fig_monthly()
    fig_threshold()
    if (REP / "ladder.json").exists():
        fig_ladder()
