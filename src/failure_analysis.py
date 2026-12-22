"""Failure, robustness and calibration analysis on development zones (Part II, Amendment 5).

  python -m src.failure_analysis --data data --results results/final_dev \
      --images ../nust-safety-survey/images --out results/final_dev/failure

Everything here reads development zones only: the sealed test zone is dropped when the
manifest is read, and the script stops if a test-zone id reaches any table.

Sections written to failure_analysis.md:
  1. Within-day and within-night ranking (Amendment 5 item 5; exploratory in origin)
  2. Where the errors are: residuals stratified by zone, time of day, brightness, orientation,
     estimated-zone flag and rater disagreement
  3. Measurable image properties linked to the failure tags (proxies), tested on all
     development images, not only the worst 50
  4. Robustness: predictions on darker, brighter, blurred and JPEG-degraded copies
  5. Calibration and spread
The tag agreement (kappa) and tag-proxy validation are added by src.failure_tags once both
students' sheets are in.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from scipy.stats import spearmanr

from src import splits as S
from src.harness import load_data, avg_preds
from src.models import GROUPS, make

N_BOOT = 2000


# ---------------------------------------------------------------- helpers
def boot_locs(loc, n=N_BOOT, seed=0):
    rng = np.random.default_rng(seed)
    locs = np.unique(loc)
    by = {l: np.where(loc == l)[0] for l in locs}
    for _ in range(n):
        yield np.concatenate([by[l] for l in rng.choice(locs, len(locs))])


def ci(v):
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    return (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))) if len(v) else (np.nan, np.nan)


def fmt(est, lo, hi, nd=3):
    return f"{est:+.{nd}f} [{lo:+.{nd}f}, {hi:+.{nd}f}]"


def sp(a, b):
    m = np.isfinite(a) & np.isfinite(b)
    return spearmanr(a[m], b[m])[0] if m.sum() > 3 else np.nan


def demean(x, keys):
    s = pd.Series(x)
    return (s - s.groupby(keys).transform("mean")).values


# ---------------------------------------------------------------- image properties
def props_of(im):
    """Cheap, documented measurements of one image (PIL), used as proxies for the failure tags
    and shown as scene cues in the prototype."""
    im = im.convert("L")
    w, h = im.size
    small = np.asarray(im.resize((300, int(300 * h / w))), dtype=np.float32) / 255
    gy, gx = np.gradient(small)
    grad = np.hypot(gx, gy)
    lap = (np.roll(small, 1, 0) + np.roll(small, -1, 0) + np.roll(small, 1, 1) + np.roll(small, -1, 1) - 4 * small)[1:-1, 1:-1]
    return {"portrait": int(h > w),
            "luminance": float(small.mean()),
            "saturated_frac": float((small > 0.96).mean()),          # glare / backlight
            "dynamic_range": float(np.percentile(small, 99) - np.percentile(small, 1)),
            "sharpness": float(lap.var()),                           # low = blur
            "edge_density": float((grad > 0.08).mean())}             # clutter


def image_props(ids, images: Path):
    """props_of for every image id in the published survey images folder."""
    return pd.DataFrame([{"image_id": i, **props_of(Image.open(images / f"{i}.jpg"))} for i in ids])


# ---------------------------------------------------------------- sections
def within_tod(d, preds, configs):
    """Spearman within day and within night, raw and zone-demeaned, with location bootstrap."""
    rows = []
    for c in configs:
        for g in GROUPS:
            y, p = d.mean[g].copy(), preds[c][g].copy()
            y[~d.valid[g]] = np.nan
            for tod, nv in (("day", 0), ("night", 1)):
                m = d.night == nv
                yd, pd_ = y[m], p[m]
                zd = d.zone[m]
                yz, pz = demean(yd, zd), demean(pd_, zd)
                est, est_z = sp(pd_, yd), sp(pz, yz)
                bs, bz = [], []
                for idx in boot_locs(d.loc[m], seed=nv):
                    bs.append(sp(pd_[idx], yd[idx])); bz.append(sp(pz[idx], yz[idx]))
                rows.append({"config": c, "group": g, "time_of_day": tod, "n": int(np.isfinite(yd).sum()),
                             "spearman": est, "lo": ci(bs)[0], "hi": ci(bs)[1],
                             "spearman_zone_demeaned": est_z, "lo_z": ci(bz)[0], "hi_z": ci(bz)[1]})
    return pd.DataFrame(rows)


def residual_test(d, pred):
    """After removing day/night x zone means from both, does the prediction still track ratings?"""
    out = {}
    keys = pd.Series(d.zone).astype(str) + "_" + pd.Series(d.night).astype(str)
    for g in GROUPS:
        m = d.valid[g]
        y = demean(np.where(m, d.mean[g], np.nan), keys)
        p = demean(pred[g], keys)
        est = sp(p, y)
        bs = [sp(p[i], y[i]) for i in boot_locs(d.loc)]
        out[g] = (est, *ci(bs))
    return out


def stratify(d, pred, props, cname):
    err = {g: np.where(d.valid[g], np.abs(pred[g] - d.mean[g]), np.nan) for g in GROUPS}
    e = np.nanmean(np.stack([err[g] for g in GROUPS]), 0)
    sd = np.nanmean(np.stack([np.sqrt(np.nansum(d.P[g] * (np.arange(1, 6) - d.mean[g][:, None]) ** 2, 1)) for g in GROUPS]), 0)
    df = pd.DataFrame({"image_id": d.ids, "zone": d.zone, "time_of_day": np.where(d.night, "night", "day"),
                       "loc": d.loc, "abs_error": e, "rater_sd": sd,
                       "err_women": err["women"], "err_men": err["men"]}).merge(props, on="image_id")
    df["brightness_quartile"] = pd.qcut(df.luminance, 4, labels=["Q1 darkest", "Q2", "Q3", "Q4 brightest"])
    df["disagreement_quartile"] = pd.qcut(df.rater_sd, 4, labels=["Q1 most agreement", "Q2", "Q3", "Q4 most disagreement"])
    tabs = {}
    for col in ["zone", "time_of_day", "brightness_quartile", "portrait", "zone_estimated", "disagreement_quartile"]:
        if col not in df:
            continue
        rows = []
        for lev, sub in df.groupby(col, observed=True):
            bs = [sub.abs_error.values[i].mean() for i in boot_locs(sub["loc"].values, n=1000)]
            rows.append({col: lev, "n": len(sub), "mae": sub.abs_error.mean(), "lo": ci(bs)[0], "hi": ci(bs)[1],
                         "mae_women": sub.err_women.mean(), "mae_men": sub.err_men.mean()})
        tabs[col] = pd.DataFrame(rows)
    return df, tabs


def proxy_tests(df):
    """For each tag proxy: error in the top quartile minus the rest, location bootstrap, plus
    the same within day and night separately so a proxy is not just standing in for darkness."""
    proxies = {"low_illumination": ("luminance", "low"), "harsh_backlighting": ("saturated_frac", "high"),
               "camera_artefact_blur": ("sharpness", "low"), "visual_clutter": ("edge_density", "high"),
               "high_rater_disagreement": ("rater_sd", "high")}
    rows = []
    for tag, (col, side) in proxies.items():
        for scope, sub in [("all", df)] + [(t, df[df.time_of_day == t]) for t in ("day", "night")]:
            q = sub[col].quantile(0.25 if side == "low" else 0.75)
            flag = (sub[col] <= q) if side == "low" else (sub[col] >= q)
            e, loc, f = sub.abs_error.values, sub["loc"].values, flag.values
            est = e[f].mean() - e[~f].mean()
            bs = []
            for i in boot_locs(loc, n=1000):
                fi = f[i]
                if fi.any() and (~fi).any():
                    bs.append(e[i][fi].mean() - e[i][~fi].mean())
            rows.append({"tag": tag, "proxy": f"{col} ({side} quartile)", "scope": scope, "n_flagged": int(f.sum()),
                         "mae_diff": est, "lo": ci(bs)[0], "hi": ci(bs)[1]})
    return pd.DataFrame(rows)


def robustness(data_dir, d, d_split, hp, configs, seeds):
    if not configs:
        return pd.DataFrame(columns=["config", "perturbation", "group", "mean_shift", "mean_abs_shift",
                                     "spearman_orig", "spearman_perturbed", "night_mean_shift", "day_mean_shift"])
    if "A6" in configs:
        from src import models as M
        za = np.load(data_dir / "embeddings" / "emb_clip_b32_aug.npz")
        M.AUX["aug"] = (za["ids"], za["X"])
    z = np.load(data_dir / "embeddings" / "emb_clip_b32_robust.npz")
    pos = {k: i for i, k in enumerate(z["ids"])}
    order = [pos[i] for i in d.ids]
    kinds = ["darker", "brighter", "blur", "jpeg20"]
    man = pd.DataFrame({"image_id": d.ids, "zone": d.zone, "location_id": d.loc})
    p_of = {i: n for n, i in enumerate(d.ids)}
    res = {c: {k: {g: np.full(len(d.ids), np.nan) for g in GROUPS} for k in ["orig"] + kinds} for c in configs}
    for c in configs:
        factory, *_ = make(c)
        for zname, tr, va in S.lozo_folds(man, d_split):
            tri, vai = [p_of[i] for i in tr], [p_of[i] for i in va]
            fits = [factory().fit(d.subset(tri), seed=s, **hp.get(c, {})) for s in seeds]
            va_d = d.subset(vai)
            for k in ["orig"] + kinds:
                dd = va_d if k == "orig" else va_d.subset(np.arange(len(vai)))
                if k != "orig":
                    dd.X = z[k][np.array(order)[vai]]
                p = avg_preds([f.predict(dd) for f in fits])
                for g in GROUPS:
                    res[c][k][g][vai] = p.mean[g]
    rows = []
    for c in configs:
        for k in kinds:
            for g in GROUPS:
                shift = res[c][k][g] - res[c]["orig"][g]
                y = np.where(d.valid[g], d.mean[g], np.nan)
                rows.append({"config": c, "perturbation": k, "group": g, "mean_shift": float(np.nanmean(shift)),
                             "mean_abs_shift": float(np.nanmean(np.abs(shift))),
                             "spearman_orig": sp(res[c]["orig"][g], y), "spearman_perturbed": sp(res[c][k][g], y),
                             "night_mean_shift": float(np.nanmean(shift[d.night == 1])),
                             "day_mean_shift": float(np.nanmean(shift[d.night == 0]))})
    return pd.DataFrame(rows)


def calibration(d, dist, cname, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows, ece = [], {}
    fig, axes = plt.subplots(1, 2, figsize=(9, 4), sharey=True)
    for ax, g in zip(axes, GROUPS):
        m = d.valid[g]
        P, Q = dist[g][m], d.P[g][m]
        bins = np.linspace(0, 1, 11)
        tot, e = 0, 0.0
        for k in range(5):
            b = np.clip(np.digitize(P[:, k], bins) - 1, 0, 9)
            xs, ys = [], []
            for j in range(10):
                s = b == j
                if s.sum() >= 5:
                    xs.append(P[s, k].mean()); ys.append(Q[s, k].mean())
                    e += s.sum() * abs(P[s, k].mean() - Q[s, k].mean()); tot += s.sum()
            ax.plot(xs, ys, "o-", ms=3, label=f"rating {k + 1}")
        ece[g] = e / tot
        ax.plot([0, 1], [0, 1], "k:", lw=1)
        ax.set_title(f"{g}: calibration error {ece[g]:.3f}")
        ax.set_xlabel("predicted share of raters")
        pred_sd = np.sqrt((P * (np.arange(1, 6) - (P @ np.arange(1, 6))[:, None]) ** 2).sum(1))
        obs_sd = np.sqrt((Q * (np.arange(1, 6) - (Q @ np.arange(1, 6))[:, None]) ** 2).sum(1))
        rows.append({"config": cname, "group": g, "calibration_error": ece[g], "pred_sd_mean": pred_sd.mean(),
                     "obs_sd_mean": obs_sd.mean(), "spread_spearman": sp(pred_sd, obs_sd)})
    axes[0].set_ylabel("observed share of raters")
    axes[1].legend(fontsize=8)
    fig.suptitle(f"{cname} calibration on development folds (out-of-fold)")
    fig.tight_layout()
    fig.savefig(out / f"calibration_{cname}.png", dpi=150)
    plt.close(fig)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- main
def load_preds(path, ids):
    p = pd.read_csv(path)
    preds, dists = {}, {}
    for c, sub in p.groupby("config"):
        preds[c], dists[c] = {}, {}
        for g in GROUPS:
            s = sub[sub.group == g].set_index("image_id").loc[ids]
            preds[c][g] = s.pred_mean.values
            if "pred_p1" in s and s.pred_p1.notna().all():
                dists[c][g] = s[[f"pred_p{k}" for k in range(1, 6)]].values
    return preds, dists


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--results", default="results/final_dev")
    ap.add_argument("--images", default=None,
                    help="folder of the published survey images; if omitted, the shipped "
                         "image_properties.csv in --out is reused")
    ap.add_argument("--out", default="results/final_dev/failure")
    ap.add_argument("--reference", default="C3")
    ap.add_argument("--robust-configs", nargs="+", default=["C3", "A6", "F1"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    a = ap.parse_args(argv)
    data_dir, res, out = Path(a.data), Path(a.results), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    man = pd.read_csv(data_dir / "manifest_public.csv")
    d_split = S.load(man, data_dir / "splits.json")
    tz = d_split["test_zone"]
    d = load_data(data_dir, "clip", drop_zones=(tz,))
    assert tz not in set(d.zone)
    preds, dists = load_preds(res / "dev_oof_predictions.csv", d.ids)
    configs = [c for c in ["C0", "C1", "C2", "C3", "A1", "A2", "A3", "A4", "A5", "A6", "F1"] if c in preds]
    hp = {c: {v["param"]: v["chosen"]} for c, v in json.loads((res / "report.json").read_text(encoding="utf-8"))["tuning"].items()}

    md = ["# Failure, robustness and calibration analysis - development zones only", "",
          f"Test zone {tz} is not read. Every prediction is a pooled, seed-averaged out-of-fold prediction "
          "(each image predicted by a model that never trained on its zone). Intervals are 95% location bootstrap.", ""]

    # 1
    # C0 is a constant within each time of day inside a fold, so its within-time ranking would
    # only reflect fold-to-fold offsets; it is left out of this section.
    wt = within_tod(d, preds, [c for c in configs if c != "C0"])
    wt.to_csv(out / "within_time_of_day.csv", index=False, lineterminator="\n")
    md += ["## 1. Ranking within day and within night (exploratory in origin, Amendment 5 item 5)", "",
           "C0 is omitted: it predicts one value per time of day, so it cannot rank images within a time of day.", "",
           "| config | group | day | night | day, zone-demeaned | night, zone-demeaned |", "|---|---|---|---|---|---|"]
    for (c, g), sub in wt.groupby(["config", "group"], sort=False):
        r = {t: sub[sub.time_of_day == t].iloc[0] for t in ("day", "night")}
        md.append(f"| {c} | {g} | " + " | ".join(fmt(r[t].spearman, r[t].lo, r[t].hi, 2) for t in ("day", "night")) + " | "
                  + " | ".join(fmt(r[t].spearman_zone_demeaned, r[t].lo_z, r[t].hi_z, 2) for t in ("day", "night")) + " |")
    md += ["", "Residual test: Spearman between prediction and rating after removing the zone x day/night mean from both.", ""]
    for c in [x for x in ["C2", "C3", "A4", "A5", "A6", "F1"] if x in preds]:
        rt = residual_test(d, preds[c])
        md.append(f"- {c}: " + "; ".join(f"{g} {fmt(*rt[g], 2)}" for g in GROUPS))
    md.append("")

    # 2
    if a.images:
        props = image_props(d.ids, Path(a.images))
        props = props.merge(man[["image_id", "zone_estimated"]], on="image_id")
    else:
        shipped = out / "image_properties.csv"
        if not shipped.exists():
            raise SystemExit("pass --images <survey images folder>: no image_properties.csv to reuse")
        props = pd.read_csv(shipped)
        props = props.set_index("image_id").loc[d.ids].reset_index()
    props.to_csv(out / "image_properties.csv", index=False, lineterminator="\n")
    df, tabs = stratify(d, preds[a.reference], props, a.reference)
    df.to_csv(out / f"residuals_{a.reference}.csv", index=False, lineterminator="\n")
    md += [f"## 2. Where {a.reference} errs (mean absolute error of the predicted mean rating, averaged over groups)", ""]
    for col, t in tabs.items():
        md += [f"**By {col.replace('_', ' ')}**", "", f"| {col} | n | MAE [95% CI] | women | men |", "|---|---|---|---|---|"]
        for _, r in t.iterrows():
            md.append(f"| {r[col]} | {r.n} | {r.mae:.3f} [{r.lo:.3f}, {r.hi:.3f}] | {r.mae_women:.3f} | {r.mae_men:.3f} |")
        md.append("")
    c0df, _ = stratify(d, preds["C0"], props, "C0")
    md += [f"Error correlation between {a.reference} and C0 across images (Spearman): "
           f"{sp(df.abs_error.values, c0df.abs_error.values):.2f}", ""]

    # 3
    pt = proxy_tests(df)
    pt.to_csv(out / "proxy_tests.csv", index=False, lineterminator="\n")
    md += ["## 3. Measurable image properties behind the failure tags", "",
           "Each tag that has a measurable proxy is tested on all development images: MAE of the flagged quartile "
           "minus the rest. Testing within day and within night separately checks the proxy is not just darkness.", "",
           "| tag | proxy | scope | n flagged | MAE difference [95% CI] |", "|---|---|---|---|---|"]
    for _, r in pt.iterrows():
        md.append(f"| {r.tag} | {r.proxy} | {r.scope} | {r.n_flagged} | {fmt(r.mae_diff, r.lo, r.hi)} |")
    md.append("")

    # 4
    rb = robustness(data_dir, d, d_split, hp, [c for c in a.robust_configs if c in preds], a.seeds)
    rb.to_csv(out / "robustness.csv", index=False, lineterminator="\n")
    md += ["## 4. Robustness to image perturbations (diagnostic only, never used in training)", "",
           "Shift = prediction on the perturbed copy minus prediction on the original, in rating points. "
           "C0 uses the recorded day/night label, so its shift is zero by construction.", "",
           "| config | perturbation | group | mean shift | mean abs shift | night shift | day shift | Spearman orig -> perturbed |",
           "|---|---|---|---|---|---|---|---|"]
    for _, r in rb.iterrows():
        md.append(f"| {r.config} | {r.perturbation} | {r.group} | {r.mean_shift:+.3f} | {r.mean_abs_shift:.3f} | "
                  f"{r.night_mean_shift:+.3f} | {r.day_mean_shift:+.3f} | {r.spearman_orig:.3f} -> {r.spearman_perturbed:.3f} |")
    md.append("")

    # 5
    cal = pd.concat([calibration(d, dists[c], c, out) for c in ["C0", "C3", "A6", "F1"] if c in dists and dists[c]])
    cal.to_csv(out / "calibration.csv", index=False, lineterminator="\n")
    md += ["## 5. Calibration and spread", "", "Calibration error = rating-share weighted mean |predicted - observed| over 10 bins x 5 categories.", "",
           "| config | group | calibration error | mean predicted SD | mean observed SD | spread Spearman |", "|---|---|---|---|---|---|"]
    for _, r in cal.iterrows():
        md.append(f"| {r.config} | {r.group} | {r.calibration_error:.3f} | {r.pred_sd_mean:.3f} | {r.obs_sd_mean:.3f} | {r.spread_spearman:.3f} |")
    (out / "failure_analysis.md").write_text(encoding="utf-8", newline="\n", data="\n".join(md) + "\n")
    print(f"wrote {out / 'failure_analysis.md'}")


if __name__ == "__main__":
    main()
