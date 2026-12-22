"""Rater-level sensitivity analyses (Amendment 5 item 9), development zones only.

  python -m src.rater_sensitivity --data data --results results/final_dev --out results/final_dev/rater_sensitivity.md

1. Rater-aware bootstrap: raters are resampled with replacement within each gender group,
   per-image targets are rebuilt, and the metrics of the FIXED out-of-fold predictions are
   recomputed. This adds rating noise to the intervals, which the location bootstrap leaves out.
2. Leniency: the spread of rater mean ratings by group, and the H1 gap after centring each
   rater on their own mean (removing who is a generous or harsh rater in general).
The location bootstrap in results.md stays the primary analysis.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

N_BOOT = 1000
GROUPS = {"women": "woman", "men": "man"}


def emd_sq(P, Q):
    return (np.cumsum(P, 1) - np.cumsum(Q, 1)) ** 2


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--results", default="results/final_dev")
    ap.add_argument("--out", default="results/final_dev/rater_sensitivity.md")
    ap.add_argument("--configs", nargs="+", default=["C0", "C3", "A5", "A6", "F1"])
    a = ap.parse_args(argv)
    d = Path(a.data)
    man = pd.read_csv(d / "manifest_public.csv")
    tz = json.loads((d / "splits.json").read_text(encoding="utf-8"))["test_zone"]
    dev = man[man.zone != tz]
    ids = dev.image_id.values
    pos = {k: i for i, k in enumerate(ids)}
    r = pd.read_csv(d / "ratings_long.csv")
    r = r[r.image_id.isin(set(ids))].copy()                  # development ratings only
    r["img"] = r.image_id.map(pos)
    pr = pd.read_csv(Path(a.results) / "dev_oof_predictions.csv")
    rng = np.random.default_rng(7)
    md = ["# Rater-level sensitivity - development zones only", ""]

    rows = {}
    for g, gname in GROUPS.items():
        rg = r[r.gender == gname]
        raters = rg.rater.unique()
        by = {k: v[["img", "rating"]].values for k, v in rg.groupby("rater")}
        preds = {c: pr[(pr.config == c) & (pr.group == g)].set_index("image_id").loc[ids] for c in a.configs}

        def targets(sample):
            arr = np.concatenate([by[k] for k in sample])
            cnt = np.zeros((len(ids), 5))
            np.add.at(cnt, (arr[:, 0], arr[:, 1] - 1), 1)
            n = cnt.sum(1)
            with np.errstate(invalid="ignore"):
                return cnt / n[:, None], n

        stats = {c: {"emd": [], "spearman": []} for c in a.configs}
        for b in range(N_BOOT):
            Q, n = targets(rng.choice(raters, len(raters)))
            ok = n >= 10
            mean = Q @ np.arange(1, 6)
            for c in a.configs:
                p = preds[c]
                stats[c]["spearman"].append(spearmanr(p.pred_mean.values[ok], mean[ok])[0])
                if p.pred_p1.notna().all():
                    P = p[[f"pred_p{k}" for k in range(1, 6)]].values
                    stats[c]["emd"].append(emd_sq(P[ok], Q[ok]).mean())
        rows[g] = stats
    md += ["## 1. Rater-aware bootstrap (fixed predictions, raters resampled within group)", "",
           f"{N_BOOT} resamples. 95% intervals. EMD here is the mean squared-CDF distance used by the training loss.", "",
           "| config | group | Spearman [95% CI] | sq-EMD [95% CI] |", "|---|---|---|---|"]
    for c in a.configs:
        for g in GROUPS:
            s = rows[g][c]
            sp_ = np.array(s["spearman"])
            e = np.array(s["emd"]) if s["emd"] else None
            ecell = f"{e.mean():.4f} [{np.percentile(e, 2.5):.4f}, {np.percentile(e, 97.5):.4f}]" if e is not None else "-"
            md.append(f"| {c} | {g} | {sp_.mean():.3f} [{np.percentile(sp_, 2.5):.3f}, {np.percentile(sp_, 97.5):.3f}] | {ecell} |")
    md.append("")
    # paired C3 vs C0 and A6 vs C3 under rater resampling
    md += ["Paired differences under rater resampling (same resamples):", ""]
    for x, y in [("C3", "C0"), ("A6", "C3"), ("A5", "C3"), ("F1", "C3")]:
        if x in a.configs and y in a.configs:
            parts = []
            for g in GROUPS:
                dd = np.array(rows[g][x]["emd"]) - np.array(rows[g][y]["emd"])
                parts.append(f"{g} sq-EMD {dd.mean():+.4f} [{np.percentile(dd, 2.5):+.4f}, {np.percentile(dd, 97.5):+.4f}]")
            md.append(f"- {x} minus {y}: " + "; ".join(parts))
    md.append("")

    # leniency
    rm = r.groupby(["rater", "gender"]).rating.mean().reset_index()
    md += ["## 2. Rater leniency", "", "| group | raters | mean of rater means | SD of rater means |", "|---|---|---|---|"]
    for g, gname in GROUPS.items():
        s = rm[rm.gender == gname].rating
        md.append(f"| {g} | {len(s)} | {s.mean():.3f} | {s.std():.3f} |")
    r = r.merge(rm.rename(columns={"rating": "rater_mean"}), on=["rater", "gender"])
    r["centred"] = r.rating - r.rater_mean
    img = r.pivot_table(index="image_id", columns="gender", values="centred", aggfunc="mean")
    raw = r.pivot_table(index="image_id", columns="gender", values="rating", aggfunc="mean")
    tod = dev.set_index("image_id").time_of_day
    locs = dev.set_index("image_id").location_id
    def gap_stats(t):
        g = (t["man"] - t["woman"]).dropna()
        return g.mean(), g[tod.loc[g.index] == "night"].mean() - g[tod.loc[g.index] == "day"].mean()
    est_raw, est_c = gap_stats(raw), gap_stats(img)
    lu = locs.loc[img.index].values
    ul = np.unique(lu)
    byl = {l: np.where(lu == l)[0] for l in ul}
    bc = []
    for _ in range(N_BOOT):
        idx = np.concatenate([byl[l] for l in rng.choice(ul, len(ul))])
        bc.append(gap_stats(img.iloc[idx]))
    bc = np.array(bc)
    md += ["", "H1 gap (men minus women) with and without centring each rater on their own mean:", "",
           "| | overall gap | night minus day |", "|---|---|---|",
           f"| raw ratings | {est_raw[0]:+.3f} | {est_raw[1]:+.3f} |",
           f"| rater-centred | {est_c[0]:+.3f} [{np.percentile(bc[:, 0], 2.5):+.3f}, {np.percentile(bc[:, 0], 97.5):+.3f}] | "
           f"{est_c[1]:+.3f} [{np.percentile(bc[:, 1], 2.5):+.3f}, {np.percentile(bc[:, 1], 97.5):+.3f}] |", "",
           "Every rater saw 30 day and 30 night photos, so centring removes general leniency without removing the day/night contrast. "
           "Centring also removes any between-group difference in overall leniency, so the centred overall gap measures only "
           "how the two groups differ across places, not how generous each group is on average.", ""]
    Path(a.out).write_text(encoding="utf-8", newline="\n", data="\n".join(md) + "\n")
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
