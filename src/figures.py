"""The two interim figures (step 6).

  python -m src.figures --data data/real --results results/interim --out results/interim

Figure 1  H1: how women's and men's ratings relate, and how the gap moves at night.
Figure 2  Model comparison against the noise ceiling, within held-out zones.

Both are built from the development zones only; the sealed test zone is never read.
Colours are the validated categorical pair (blue / orange); day and night are also
distinguished by marker shape, so the figures survive greyscale printing and colour
vision deficiency.
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.io_paths import MANIFEST, find

DAY, NIGHT = "#f47230", "#257de0"          # validated categorical pair
INK, MUTED, GRID = "#191919", "#666666", "#d9d9d9"

plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
    "axes.edgecolor": MUTED, "axes.labelcolor": INK, "text.color": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.linewidth": 0.8,
    "figure.dpi": 200, "savefig.dpi": 200, "savefig.bbox": "tight",
})


def _despine(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(True, color=GRID, linewidth=0.6, alpha=0.8)
    ax.set_axisbelow(True)


def figure1(data: Path, results: Path, out: Path):
    man = pd.read_csv(find(data, *MANIFEST))
    sp = json.loads((data / "splits.json").read_text(encoding="utf-8"))
    man = man[man.zone.isin(sp["dev_zones"])]
    t = pd.read_csv(data / "targets.csv").set_index("image_id").loc[man.image_id]
    rep = json.loads((results / "report.json").read_text(encoding="utf-8"))["h1"]
    night = (man.time_of_day == "night").values
    w, m = t.mean_women.values, t.mean_men.values
    gap = m - w

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.4, 3.3), gridspec_kw={"width_ratios": [1.15, 1]})

    # --- A: women vs men, per image
    lo, hi = min(w.min(), m.min()) - 0.1, max(w.max(), m.max()) + 0.1
    ax1.plot([lo, hi], [lo, hi], color=MUTED, linewidth=1.0, linestyle=(0, (4, 3)), zorder=1)
    ax1.annotate("equal ratings", xy=(lo + 0.08, lo + 0.08), xytext=(6, -2),
                 textcoords="offset points", ha="left", va="top", color=MUTED, fontsize=8)
    for mask, col, mark, lab in [(~night, DAY, "o", "day"), (night, NIGHT, "^", "night")]:
        ax1.scatter(w[mask], m[mask], s=16, c=col, marker=mark, linewidths=0.5,
                    edgecolors="white", alpha=0.85, label=lab, zorder=3)
    ax1.set_xlim(lo, hi); ax1.set_ylim(lo, hi); ax1.set_aspect("equal")
    ax1.set_xlabel("women's mean rating"); ax1.set_ylabel("men's mean rating")
    ax1.set_title("Men rate the same place higher", loc="left")
    ax1.legend(frameon=False, loc="upper left", handletextpad=0.3, borderpad=0.1)
    _despine(ax1)

    # --- B: the gap, day vs night, with bootstrap intervals
    rng = np.random.default_rng(7)
    for i, (mask, col, lab) in enumerate([(~night, DAY, "day"), (night, NIGHT, "night")]):
        vals = gap[mask]
        xs = i + (rng.random(len(vals)) - 0.5) * 0.34
        ax2.scatter(xs, vals, s=9, c=col, alpha=0.30, linewidths=0, zorder=2)
        key = "gap_day" if lab == "day" else "gap_night"
        est, (clo, chi) = rep[key]["estimate"], rep[key]["ci95"]
        ax2.plot([i - 0.26, i + 0.26], [est, est], color=col, linewidth=2.4, zorder=4,
                 solid_capstyle="round")
        ax2.plot([i, i], [clo, chi], color=col, linewidth=1.4, zorder=4, solid_capstyle="round")
        ax2.annotate(f"{est:+.2f}", xy=(i + 0.30, est), fontsize=9, color=INK, va="center")
    ax2.axhline(0, color=MUTED, linewidth=1.0, linestyle=(0, (4, 3)), zorder=1)
    ax2.set_xticks([0, 1], ["day", "night"])
    ax2.set_xlim(-0.55, 1.6)
    ax2.set_ylabel("men's mean − women's mean")
    nd = rep["night_minus_day"]
    ax2.set_title(f"and the gap widens at night by {nd['estimate']:+.2f} "
                  f"[{nd['ci95'][0]:+.2f}, {nd['ci95'][1]:+.2f}]", loc="left")
    _despine(ax2)

    fig.suptitle("Figure 1  H1 on the development zones (504 images, 601 raters)  — PRELIMINARY",
                 x=0.005, ha="left", fontsize=10.5, weight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    p = out / "fig1_h1_gap.png"
    fig.savefig(p); plt.close(fig)
    return p


def figure2(data: Path, results: Path, out: Path):
    lozo = pd.read_csv(results / "lozo_metrics.csv")
    rep = json.loads((results / "report.json").read_text(encoding="utf-8"))
    nc = rep["noise_ceiling"]
    order = [c for c in ["C0", "C1", "C2", "C3", "A1", "A2", "A3"] if c in set(lozo.config)]
    agg = lozo.groupby("config")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.4, 3.4), gridspec_kw={"width_ratios": [1.3, 1]})
    x = np.arange(len(order))

    # --- A: per-group Spearman within held-out zones, against the ceiling
    for off, col, mark, g in [(-0.13, DAY, "o", "women"), (0.13, NIGHT, "^", "men")]:
        means = [agg.get_group(c)[f"spearman_{g}"].mean() for c in order]
        for c_i, c in enumerate(order):
            vals = agg.get_group(c)[f"spearman_{g}"].values
            ax1.plot([x[c_i] + off] * 2, [vals.min(), vals.max()], color=col, linewidth=1.0,
                     alpha=0.55, zorder=2, solid_capstyle="round")
        ax1.scatter(x + off, means, s=34, c=col, marker=mark, linewidths=0.6,
                    edgecolors="white", zorder=4, label=g)
        ax1.axhline(nc[g]["spearman_ceiling"], color=col, linewidth=1.0,
                    linestyle=(0, (5, 3)), alpha=0.9, zorder=1)
        ax1.annotate(f"{g} noise ceiling {nc[g]['spearman_ceiling']:.2f}",
                     xy=(0.985, nc[g]["spearman_ceiling"]), xycoords=("axes fraction", "data"),
                     xytext=(0, 4 if g == "women" else -11), textcoords="offset points",
                     ha="right", fontsize=7.5, color=col)
    ax1.set_xticks(x, order)
    ax1.set_ylim(0, 1.14)
    ax1.set_ylabel("Spearman within held-out zone")
    ax1.set_title("No configuration approaches the ceiling", loc="left")
    ax1.legend(frameon=False, loc="lower right", ncols=2, handletextpad=0.3,
               borderpad=0.1, bbox_to_anchor=(1.0, 0.06))
    ax1.annotate("bars span the 5 held-out zones; marker is the mean",
                 xy=(0.0, 0.015), xycoords="axes fraction", fontsize=7.5, color=MUTED)
    _despine(ax1)

    # --- B: predicting *which* place has the bigger gap
    gmeans = [agg.get_group(c)["gap_spearman"].mean() for c in order]
    drawn = [0.0 if np.isnan(v) else v for v in gmeans]
    ax2.bar(x, drawn, width=0.56, color=NIGHT, linewidth=0, zorder=3)
    ceil = nc["gap"]["spearman_ceiling"]
    ax2.axhline(ceil, color=MUTED, linewidth=1.2, linestyle=(0, (5, 3)), zorder=2)
    ax2.annotate(f"gap noise ceiling {ceil:.2f}", xy=(0.985, ceil), xycoords=("axes fraction", "data"),
                 xytext=(0, 4), textcoords="offset points", ha="right", fontsize=7.5, color=INK)
    ax2.axhline(0, color=MUTED, linewidth=0.9, zorder=4)
    # C2 and A1 give both groups the same score, so their predicted gap is 0 for every
    # image and its rank correlation is undefined. Say so rather than leaving a blank.
    for c_i, (c, v) in enumerate(zip(order, gmeans)):
        if np.isnan(v):
            ax2.annotate("no gap\nby design", xy=(c_i, 0.012), ha="center", va="bottom",
                         fontsize=7, color=MUTED, zorder=5)
    ax2.set_ylim(min(-0.09, min(drawn) - 0.03), ceil + 0.07)
    ax2.set_xticks(x, order)
    ax2.set_ylabel("Spearman on the women−men gap")
    ax2.set_title("…and only the day/night baselines carry gap signal", loc="left")
    _despine(ax2)

    fig.suptitle("Figure 2  Models vs the measurement limit, development zones  — PRELIMINARY",
                 x=0.005, ha="left", fontsize=10.5, weight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    p = out / "fig2_models_vs_ceiling.png"
    fig.savefig(p); plt.close(fig)
    return p


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--results", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    for p in (figure1(Path(a.data), Path(a.results), out), figure2(Path(a.data), Path(a.results), out)):
        print("wrote", p)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
