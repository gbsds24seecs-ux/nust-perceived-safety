"""L1 learning curves (Amendment 5 item 4), development zones only.

  python -m src.learning_curves --data data --lam 0.01 --out results/final_dev/learning_curves

Curve 1 (locations): inside every LOZO fold, C0 and C3 are retrained on 25/50/75/100% of the
training LOCATIONS (a location's photos move together), 5 seeds; the held-out zone is always
predicted in full.
Curve 2 (raters): all training locations, but each training image's target distribution is
rebuilt from a random 25/50/75/100% of its raters. The validity rule scales with the share
(at least ceil(10 x share) ratings per group). Evaluation targets always use every rater.

A rising curve says more data of that kind would help; a flat one says the limit is elsewhere.
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from src import splits as S
from src.harness import load_data, metrics, avg_preds
from src.models import GROUPS, make
from src.failure_analysis import sp

FRACS = [0.25, 0.5, 0.75, 1.0]


def within_tod_spearman(pred, d):
    out = {}
    for g in GROUPS:
        vals = []
        for n in (0, 1):
            m = (d.night == n) & d.valid[g]
            vals.append(sp(pred.mean[g][m], d.mean[g][m]))
        out[f"within_tod_spearman_{g}"] = float(np.nanmean(vals))
    return out


def rater_targets(ratings, ids, frac, rng):
    """Per-image distributions from a random share of each image's raters."""
    P, valid, mean = {}, {}, {}
    sub = ratings[ratings.image_id.isin(set(ids))]
    keep = sub.groupby("image_id", group_keys=False).apply(lambda x: x.sample(frac=frac, random_state=int(rng.integers(1 << 31))))
    thr = math.ceil(10 * frac)
    for g, gname in (("women", "woman"), ("men", "man")):
        cnt = (keep[keep.gender == gname].groupby(["image_id", "rating"]).size().unstack(fill_value=0)
               .reindex(index=ids, columns=range(1, 6), fill_value=0).values.astype(float))
        n = cnt.sum(1)
        with np.errstate(invalid="ignore", divide="ignore"):
            P[g] = cnt / n[:, None]
        valid[g] = n >= thr
        mean[g] = P[g] @ np.arange(1, 6)
    return P, valid, mean


def run(data_dir: Path, lam: float, out: Path, seeds):
    man = pd.read_csv(data_dir / "manifest_public.csv")
    d_split = S.load(man, data_dir / "splits.json")
    tz = d_split["test_zone"]
    d = load_data(data_dir, "clip", drop_zones=(tz,))
    assert tz not in set(d.zone)
    ratings = pd.read_csv(data_dir / "ratings_long.csv")
    ratings = ratings[ratings.image_id.isin(set(d.ids))]          # development ratings only
    mf = pd.DataFrame({"image_id": d.ids, "zone": d.zone, "location_id": d.loc})
    pos = {i: n for n, i in enumerate(d.ids)}
    rows = []
    for curve in ("locations", "raters"):
        for frac in FRACS:
            for c in ("C0", "C3"):
                factory, *_ = make(c)
                hp = {"lam": lam} if c == "C3" else {}
                seed_preds = []
                for s in seeds:
                    rng = np.random.default_rng(1000 * s + int(frac * 100))
                    mean = {g: np.full(len(d.ids), np.nan) for g in GROUPS}
                    dist = {g: np.full((len(d.ids), 5), np.nan) for g in GROUPS}
                    for z, tr, va in S.lozo_folds(mf, d_split):
                        tri = np.array([pos[i] for i in tr])
                        if curve == "locations" and frac < 1:
                            locs = np.unique(d.loc[tri])
                            pick = set(rng.choice(locs, max(1, int(round(frac * len(locs)))), replace=False))
                            tri = tri[np.isin(d.loc[tri], list(pick))]
                        sub = d.subset(tri)
                        if curve == "raters" and frac < 1:
                            P, valid, mn = rater_targets(ratings, list(sub.ids), frac, rng)
                            for g in GROUPS:
                                sub.P[g], sub.valid[g], sub.mean[g] = P[g], valid[g], mn[g]
                        vai = [pos[i] for i in va]
                        p = factory().fit(sub, seed=s, **hp).predict(d.subset(vai))
                        for g in GROUPS:
                            mean[g][vai] = p.mean[g]
                            dist[g][vai] = p.dist[g]
                    from src.models import Pred
                    seed_preds.append(Pred(mean, dist))
                    if c == "C0":
                        break                               # C0 has no seed randomness beyond sampling
                pr = avg_preds(seed_preds)
                m = metrics(pr, d)
                rows.append({"curve": curve, "fraction": frac, "config": c, **{k: m[k] for k in m if k.startswith(("emd", "spearman"))},
                             **within_tod_spearman(pr, d)})
                print(f"  {curve} {frac} {c}", flush=True)
    df = pd.DataFrame(rows)
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "learning_curves.csv", index=False)
    plot(df, out)
    return df


def plot(df, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 2, figsize=(9, 7), sharex=True)
    for j, curve in enumerate(("locations", "raters")):
        for c, st in (("C0", "s--"), ("C3", "o-")):
            sub = df[(df.curve == curve) & (df.config == c)]
            axes[0, j].plot(sub.fraction * 100, (sub.emd_women + sub.emd_men) / 2, st, label=c)
            axes[1, j].plot(sub.fraction * 100, (sub.within_tod_spearman_women + sub.within_tod_spearman_men) / 2, st, label=c)
        axes[0, j].set_title(f"share of training {curve}")
        axes[1, j].set_xlabel(f"% of training {curve}")
    axes[0, 0].set_ylabel("EMD, mean of groups (lower is better)")
    axes[1, 0].set_ylabel("within day/night Spearman, mean of groups")
    axes[0, 0].legend()
    fig.suptitle("L1 learning curves, development zones, out-of-fold")
    fig.tight_layout()
    fig.savefig(out / "learning_curves.png", dpi=150)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--lam", type=float, required=True, help="C3's lambda chosen by LOZO")
    ap.add_argument("--out", default="results/final_dev/learning_curves")
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    a = ap.parse_args(argv)
    run(Path(a.data), a.lam, Path(a.out), a.seeds)


if __name__ == "__main__":
    main()
