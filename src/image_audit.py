"""Image-quality audit of all 612 photos and a development-zone sensitivity run (exploratory).

  python -m src.image_audit --images ../nust-safety-survey/images --out results/final_dev/image_audit
  python -m src.image_audit --out results/final_dev/image_audit      # no images: reuse the shipped flags

Written after the freeze, in answer to a review that found photos the datasheet said had
been removed. The frozen dataset is not changed. Three kinds of photo are counted:

  barred        portrait photos saved as landscape files with black bars on both sides
                (left and right edges near-black, std < 4, each over 5 % of the width, and
                the two widths within 2 % of each other)
  indoor        found by ranking every photo with CLIP zero-shot ("indoors" vs "outdoors")
                on the shipped embeddings and viewing the top 30 by eye; INDOOR lists the result
  low_sharpness night photos in the lowest quartile of sharpness among night photos (the
                failure analysis's Laplacian measure). Many night photos show some motion blur;
                this is a reproducible rule, not a claim that exactly these are the blurred ones.

The sensitivity run retrains C3 (lambda 0.01, 5 seeds) and C0 by leave-one-zone-out on the
development zones with every flagged photo removed from training and evaluation, and
compares the headline numbers with the same run on all development photos.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from src import splits as S
from src.harness import load_data, metrics, avg_preds, location_bootstrap, ci
from src.models import GROUPS, Pred, make

INDOOR = {"168681e7ba": "indoor lobby", "453970b176": "taken from an open entrance looking into a building"}
SEEDS = [0, 1, 2, 3, 4]
# Measured from the survey images; reused when the images are not available.
SHIPPED_FLAGS = Path(__file__).resolve().parents[1] / "results/final_dev/image_audit/image_flags.csv"


def bar_widths(path):
    a = np.asarray(Image.open(path).convert("L"), dtype=np.float32)
    col, sd = a.mean(0), a.std(0)

    def run(v, s):
        n = 0
        for x, y in zip(v, s):
            if x < 10 and y < 4:
                n += 1
            else:
                break
        return n
    w = a.shape[1]
    return run(col, sd) / w, run(col[::-1], sd[::-1]) / w


def flags(images: Path, man: pd.DataFrame):
    from src.failure_analysis import props_of
    rows = []
    for i in man.image_id:
        p = images / f"{i}.jpg"
        left, right = bar_widths(p)
        rows.append({"image_id": i, "bar_left": left, "bar_right": right,
                     "sharpness": props_of(Image.open(p))["sharpness"]})
    f = man[["image_id", "zone", "time_of_day"]].merge(pd.DataFrame(rows), on="image_id")
    f["barred"] = (f.bar_left > 0.05) & (f.bar_right > 0.05) & ((f.bar_left - f.bar_right).abs() < 0.02)
    f["indoor"] = f.image_id.isin(INDOOR)
    night = f.time_of_day == "night"
    f["low_sharpness"] = night & (f.sharpness <= f.sharpness[night].quantile(0.25))
    return f


def oof(config, d, d_split, hp, seeds):
    factory, *_ = make(config)
    seeds = seeds if config != "C0" else [0]
    n = len(d.ids)
    out = []
    for s in seeds:
        mean = {g: np.zeros(n) for g in GROUPS}; dist = {g: np.zeros((n, 5)) for g in GROUPS}
        for z in d_split["dev_zones"]:
            tr, va = np.where(d.zone != z)[0], np.where(d.zone == z)[0]
            p = factory().fit(d.subset(tr), seed=s, **hp).predict(d.subset(va))
            for g in GROUPS:
                mean[g][va] = p.mean[g]; dist[g][va] = p.dist[g]
        out.append(Pred(mean, dist))
    return avg_preds(out)


def h1(d):
    both = d.valid["women"] & d.valid["men"]
    gap = (d.mean["men"] - d.mean["women"])[both]
    night = d.night[both] == 1
    return float(gap.mean()), float(gap[night].mean() - gap[~night].mean())


def sensitivity(data_dir: Path, f: pd.DataFrame, seeds):
    man = pd.read_csv(data_dir / "manifest_public.csv")
    d_split = S.load(man, data_dir / "splits.json")
    d = load_data(data_dir, "clip", drop_zones=(d_split["test_zone"],))
    flagged = set(f.image_id[f.barred | f.indoor | f.low_sharpness])
    keep = np.array([i not in flagged for i in d.ids])
    res = {}
    for name, sub in (("all development photos", d), ("flagged photos removed", d.subset(np.where(keep)[0]))):
        p = {c: oof(c, sub, d_split, {"lam": 0.01} if c == "C3" else {}, seeds) for c in ("C3", "C0")}
        bs = location_bootstrap(p, sub, n=2000)
        m = {c: metrics(p[c], sub) for c in p}
        row = {"n_photos": int(len(sub.ids))}
        for g in GROUPS:
            row[f"C3_emd_{g}"] = m["C3"][f"emd_{g}"]; row[f"C0_emd_{g}"] = m["C0"][f"emd_{g}"]
            lo, hi = ci(bs["C3"][f"emd_{g}"] - bs["C0"][f"emd_{g}"])
            row[f"C3_minus_C0_{g}"] = [m["C3"][f"emd_{g}"] - m["C0"][f"emd_{g}"], lo, hi]
            row[f"C3_spearman_{g}"] = m["C3"][f"spearman_{g}"]
        row["h1_gap"], row["h1_night_widening"] = h1(sub)
        res[name] = row
    return res


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=Path("data"))
    ap.add_argument("--images", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=Path("results/final_dev/image_audit"))
    ap.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    a = ap.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    man = pd.read_csv(a.data / "manifest_public.csv")
    if a.images is not None and a.images.exists():
        f = flags(a.images, man)
        f.to_csv(a.out / "image_flags.csv", index=False, lineterminator="\n", float_format="%.6f")
    else:
        f = pd.read_csv(SHIPPED_FLAGS)
        f.to_csv(a.out / "image_flags.csv", index=False, lineterminator="\n", float_format="%.6f")
    counts = (f.groupby("time_of_day")[["barred", "indoor", "low_sharpness"]].sum().astype(int))
    by_zone = f.assign(any_flag=f.barred | f.indoor | f.low_sharpness).groupby("zone")[
        ["barred", "indoor", "low_sharpness", "any_flag"]].sum().astype(int)
    res = sensitivity(a.data, f, a.seeds)
    (a.out / "sensitivity.json").write_text(encoding="utf-8", newline="\n", data=json.dumps(res, indent=1))
    md = ["# Image-quality audit (all 612 photos) and sensitivity run (development zones)", "",
          "Exploratory, written after the freeze; the frozen dataset is unchanged. Rules are in the "
          "docstring of `src/image_audit.py`.", "",
          f"- Portrait photos saved with black side bars: **{int(f.barred.sum())}** "
          f"({counts.loc['day', 'barred']} day, {counts.loc['night', 'barred']} night)",
          f"- Indoor: **{int(f.indoor.sum())}** ("
          + "; ".join(f"`{k}` {v}" for k, v in INDOOR.items()) + ")",
          f"- Night photos in the lowest sharpness quartile: **{int(f.low_sharpness.sum())}**",
          f"- Any flag: **{int((f.barred | f.indoor | f.low_sharpness).sum())}** of {len(f)}", "",
          "## By zone", "", "| zone | barred | indoor | low sharpness (night) | any |", "|---|---|---|---|---|"]
    for z, r in by_zone.iterrows():
        md.append(f"| {z} | {r.barred} | {r.indoor} | {r.low_sharpness} | {r.any_flag} |")
    md += ["", "## Sensitivity: development zones, LOZO, C3 at lambda 0.01 (5 seeds) and C0", "",
           "| run | photos | C3 EMD women | C3 EMD men | C0 EMD women | C0 EMD men | C3 - C0 women | C3 - C0 men | "
           "H1 gap | H1 night widening |", "|---|---|---|---|---|---|---|---|---|---|"]
    for name, r in res.items():
        cw, cm = r["C3_minus_C0_women"], r["C3_minus_C0_men"]
        md.append(f"| {name} | {r['n_photos']} | {r['C3_emd_women']:.3f} | {r['C3_emd_men']:.3f} | "
                  f"{r['C0_emd_women']:.3f} | {r['C0_emd_men']:.3f} | {cw[0]:+.3f} [{cw[1]:+.3f}, {cw[2]:+.3f}] | "
                  f"{cm[0]:+.3f} [{cm[1]:+.3f}, {cm[2]:+.3f}] | {r['h1_gap']:+.3f} | {r['h1_night_widening']:+.3f} |")
    (a.out / "image_audit.md").write_text(encoding="utf-8", newline="\n", data="\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
