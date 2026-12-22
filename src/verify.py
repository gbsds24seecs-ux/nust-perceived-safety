"""Independent re-computation of the headline numbers by a second path (interim step 7).

Nothing here imports the functions it is checking. Each quantity is recomputed from the
released CSVs with plain numpy, and compared against what the harness and the ratings
pipeline wrote. A disagreement is printed as FAIL and the script exits non-zero.

  python -m src.verify --data data/real --results results/interim --out results/interim/verification.md
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.io_paths import find
from scipy.stats import spearmanr

OUT = []




def say(ok, label, detail):
    OUT.append(f"| {'PASS' if ok else 'FAIL'} | {label} | {detail} |")
    print(f"{'PASS' if ok else 'FAIL'}  {label}: {detail}")
    return ok


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--results", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    d, res = Path(a.data), Path(a.results)
    ok = True

    report = json.loads((res / "report.json").read_text(encoding="utf-8"))
    man = pd.read_csv(find(d, "manifest.csv", "manifest_public.csv"))
    sp = json.loads((d / "splits.json").read_text(encoding="utf-8"))
    dev_zones = sp["dev_zones"]
    dev = man[man.zone.isin(dev_zones)]
    long = pd.read_csv(find(d, "ratings_long.csv", "../release/ratings_long.csv", "ratings_clean.csv")
                       ).rename(columns={"rater_id": "rater"})
    long = long[long.image_id.isin(set(dev.image_id))]

    # ---- 0. the sealed zone really is absent from every output
    test_ids = set(man.image_id[man.zone == sp["test_zone"]])
    preds = pd.read_csv(res / "dev_oof_predictions.csv")
    ok &= say(not (set(preds.image_id) & test_ids), "no test-zone image in predictions",
              f"{len(set(preds.image_id))} images, {len(test_ids)} sealed")
    ok &= say(report.get("test_zone_evaluated") is False, "report marked dev-only",
              f"mode={report.get('mode')}")

    # ---- 1. squared EMD of one config/group, recomputed from the prediction file
    targ = pd.read_csv(d / "targets.csv").set_index("image_id")
    g, cfg = "women", "C3"
    p = preds[(preds.config == cfg) & (preds.group == g)].set_index("image_id").sort_index()
    pcols = [f"pred_p{k}" for k in range(1, 6)]
    if set(pcols).issubset(p.columns):
        obs = targ.loc[p.index, [f"p{k}_{g}" for k in range(1, 6)]].values
        pred = p[pcols].values
        valid = targ.loc[p.index, f"valid_{g}"].values.astype(bool)
        # harness metric emd_{g} uses ground distance |i-j|: sum_k |CDF_p - CDF_q|
        mine = np.abs(np.cumsum(pred, 1) - np.cumsum(obs, 1)).sum(1)[valid].mean()
        theirs = pd.read_csv(res / "dev_metrics.csv").query("config==@cfg and metric=='emd_%s'" % g).value.iloc[0]
        ok &= say(abs(mine - theirs) < 1e-6, f"EMD recomputed ({cfg}, {g})",
                  f"mine {mine:.6f} vs harness {theirs:.6f}")

        # the mean rating implied by the predicted distribution must match pred_mean
        implied = (pred * np.arange(1, 6)).sum(1)
        ok &= say(np.allclose(implied, p.pred_mean.values, atol=1e-5), "predicted mean = E[predicted distribution]",
                  f"max abs diff {np.abs(implied - p.pred_mean.values).max():.2e}")

        # and Spearman of that config/group
        mine_s = spearmanr(p.pred_mean.values[valid], targ.loc[p.index, f"mean_{g}"].values[valid])[0]
        theirs_s = pd.read_csv(res / "dev_metrics.csv").query("config==@cfg and metric=='spearman_%s'" % g).value.iloc[0]
        ok &= say(abs(mine_s - theirs_s) < 1e-6, f"Spearman recomputed ({cfg}, {g})",
                  f"mine {mine_s:.6f} vs harness {theirs_s:.6f}")

    # ---- 2. noise ceiling for one group, recomputed with a different split-half draw
    rng = np.random.default_rng(12345)
    sub = long[long.gender == "woman"]
    raters = sub.rater.unique() if "rater" in sub else sub.rater_id.unique()
    rcol = "rater" if "rater" in sub else "rater_id"
    rels = []
    for _ in range(200):
        half = set(rng.permutation(raters)[: len(raters) // 2])
        h = sub[rcol].isin(half)
        A = sub[h].groupby("image_id").rating.agg(["mean", "size"])
        B = sub[~h].groupby("image_id").rating.agg(["mean", "size"])
        j = A.join(B, lsuffix="_a", rsuffix="_b", how="inner")
        j = j[(j.size_a >= 3) & (j.size_b >= 3)]
        r = spearmanr(j["mean_a"], j["mean_b"])[0]
        rels.append(2 * r / (1 + r))
    mine_c = float(np.sqrt(np.clip(rels, 0, None)).mean())
    theirs_c = report["noise_ceiling"]["women"]["spearman_ceiling"]
    ok &= say(abs(mine_c - theirs_c) < 0.01, "noise ceiling recomputed (women)",
              f"mine {mine_c:.4f} vs pipeline {theirs_c:.4f} (independent draws, tolerance 0.01)")

    # ---- 3. one bootstrap interval, recomputed with a different seed
    loc = man.set_index("image_id").location_id
    pm = preds[(preds.config == "C3") & (preds.group == "women")].set_index("image_id")
    om = targ.loc[pm.index, "mean_women"]
    locs = loc.loc[pm.index]
    by = {l: np.where(locs.values == l)[0] for l in np.unique(locs.values)}
    keys = np.array(list(by))
    rng = np.random.default_rng(999)
    draws = []
    pv, ov = pm.pred_mean.values, om.values
    for _ in range(2000):
        idx = np.concatenate([by[l] for l in rng.choice(keys, len(keys))])
        draws.append(spearmanr(pv[idx], ov[idx])[0])
    lo, hi = np.percentile(draws, [2.5, 97.5])
    row = pd.read_csv(res / "dev_metrics.csv").query("config=='C3' and metric=='spearman_women'").iloc[0]
    close = abs(lo - row.ci_lo) < 0.02 and abs(hi - row.ci_hi) < 0.02
    ok &= say(close, "bootstrap CI recomputed (C3 spearman_women)",
              f"mine [{lo:.3f}, {hi:.3f}] vs harness [{row.ci_lo:.3f}, {row.ci_hi:.3f}] (different seed, tolerance 0.02)")

    # ---- 4. H1 recomputed straight from the long ratings
    w = long[long.gender == "woman"].groupby("image_id").rating.mean()
    m = long[long.gender == "man"].groupby("image_id").rating.mean()
    j = pd.concat([w.rename("w"), m.rename("m")], axis=1).dropna()
    mine_gap = float((j.m - j.w).mean())
    theirs_gap = report["h1"]["gap_all"]["estimate"]
    ok &= say(abs(mine_gap - theirs_gap) < 1e-3, "H1 overall gap recomputed",
              f"mine {mine_gap:+.4f} vs harness {theirs_gap:+.4f}")

    nt = man.set_index("image_id").time_of_day.loc[j.index] == "night"
    gap_n = float((j.m - j.w)[nt.values].mean()); gap_d = float((j.m - j.w)[~nt.values].mean())
    ok &= say(abs((gap_n - gap_d) - report["h1"]["night_minus_day"]["estimate"]) < 1e-3,
              "H1 night-minus-day recomputed", f"mine {gap_n - gap_d:+.4f} vs harness {report['h1']['night_minus_day']['estimate']:+.4f}")

    # ---- 5. exclusion counts against the released long file
    rep = json.loads(find(res, "exclusions.json").read_text(encoding="utf-8"))
    all_long = pd.read_csv(find(d, "ratings_long.csv", "../release/ratings_long.csv"))
    ok &= say(all_long.rater.nunique() == rep["raters_kept"], "rater count matches the exclusion log",
              f"{all_long.rater.nunique()} vs {rep['raters_kept']}")
    ok &= say(len(all_long) == rep["photo_ratings_kept"], "rating count matches the exclusion log",
              f"{len(all_long)} vs {rep['photo_ratings_kept']}")

    head = ["# Verification of the interim numbers (independent recomputation)", "",
            "Every quantity below was recomputed from the released CSVs with plain numpy, without",
            "calling the function that produced it. Bootstrap and split-half checks use different",
            "random seeds from the pipeline, so small differences are expected and bounded.", "",
            "| result | check | detail |", "|---|---|---|"]
    Path(a.out).write_text(encoding="utf-8", newline="\n", data="\n".join(head + OUT) + "\n")
    print(f"\n{'ALL CHECKS PASSED' if ok else 'SOME CHECKS FAILED'} -> {a.out}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
