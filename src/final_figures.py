"""Figures for the final report, read from the generated result files only.

  python -m src.final_figures --dev results/final_dev --test results/final_test --out reports/figures
"""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

ORDER = ["C0", "C1", "C2", "C3", "A1", "A2", "A3", "A4", "A5", "A6", "F1"]
COL = {"women": "#7b3fa0", "men": "#2f7f6f"}


def metric_panel(ax, tab, metric, title, configs):
    for k, g in enumerate(("women", "men")):
        sub = tab[tab.metric == f"{metric}_{g}"].set_index("config").reindex(configs).dropna(subset=["value"])
        x = [configs.index(c) + (k - 0.5) * 0.3 for c in sub.index]
        ax.errorbar(x, sub.value, yerr=[sub.value - sub.ci_lo, sub.ci_hi - sub.value], fmt="o", ms=4,
                    color=COL[g], capsize=2, label=g)
    ax.set_xticks(range(len(configs)), configs)
    ax.set_title(title, fontsize=10)
    ax.spines[["top", "right"]].set_visible(False)


def models(dev, test, out):
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.5))
    for row, (name, tab) in enumerate((("development zones, out-of-fold", dev), ("test zone Z4, single run", test))):
        cfg_e = [c for c in ORDER if c not in ("C1", "C2")]
        metric_panel(axes[row, 0], tab, "emd", f"EMD (lower is better) - {name}", cfg_e)
        metric_panel(axes[row, 1], tab, "spearman", f"Spearman of mean rating - {name}", ORDER)
        c0 = tab[(tab.config == "C0") & (tab.metric == "emd_women")].value.iloc[0]
        axes[row, 0].axhline(c0, color="grey", ls=":", lw=1)
    axes[0, 0].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "fig_models.png", dpi=170)
    plt.close(fig)


def within(dev_dir, out):
    wt = pd.read_csv(dev_dir / "failure" / "within_time_of_day.csv")
    cfg = [c for c in ORDER if c in set(wt.config)]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4), sharey=True)
    for ax, tod in zip(axes, ("day", "night")):
        for k, g in enumerate(("women", "men")):
            s = wt[(wt.time_of_day == tod) & (wt.group == g)].set_index("config").reindex(cfg)
            x = [i + (k - 0.5) * 0.3 for i in range(len(cfg))]
            ax.errorbar(x, s.spearman, yerr=[s.spearman - s.lo, s.hi - s.spearman], fmt="o", ms=4, color=COL[g], capsize=2, label=g)
        ax.axhline(0, color="grey", lw=0.8)
        ax.set_xticks(range(len(cfg)), cfg)
        ax.set_title(f"Spearman within {tod} photos only", fontsize=10)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "fig_within_tod.png", dpi=170)
    plt.close(fig)


def robustness(dev_dir, out):
    rb = pd.read_csv(dev_dir / "failure" / "robustness.csv")
    fig, ax = plt.subplots(figsize=(8, 3.2))
    kinds = ["darker", "brighter", "blur", "jpeg20"]
    cfgs = list(dict.fromkeys(rb.config))
    w = 0.8 / len(cfgs)
    for j, c in enumerate(cfgs):
        s = rb[(rb.config == c)].groupby("perturbation").mean_abs_shift.mean().reindex(kinds)
        ax.bar([i + (j - (len(cfgs) - 1) / 2) * w for i in range(len(kinds))], s.values, w, label=c)
    ax.set_xticks(range(len(kinds)), ["darker x0.6", "brighter x1.4", "blur r=2", "JPEG q=20"])
    ax.set_ylabel("mean |shift| in predicted rating")
    ax.legend(frameon=False, fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out / "fig_robustness.png", dpi=170)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--dev", default="results/final_dev")
    ap.add_argument("--test", default="results/final_test")
    ap.add_argument("--out", default="reports/figures")
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    models(pd.read_csv(Path(a.dev) / "dev_metrics.csv"), pd.read_csv(Path(a.test) / "test_metrics.csv"), out)
    within(Path(a.dev), out)
    robustness(Path(a.dev), out)
    print(f"figures in {out}")


if __name__ == "__main__":
    main()
