"""Synthetic NUST-like campus at the real project's scale, for building and testing
the modelling pipeline before real photos and ratings exist. TESTING ONLY.

What it writes (all under --out, default data/synth):
  manifest.csv            same columns the real intake writes (image_id, location_id, zone,
                          time_of_day, brightness_mean, ...)
  manifest.json           public manifest in the survey's format (feeds the real allocation code)
  emb_clip_b32.npz        stub "CLIP" embeddings (ids, X 512-d, L2-normalised)
  emb_dinov2.npz          stub "DINOv2" embeddings (ids, X 768-d), a second view for ablation A4
  sheet_export.csv        Google-Sheet-shaped survey export from ~445 simulated raters
  truth.csv / truth.json  the planted per-image truth, so every analysis can be checked

Planted structure (what a correct pipeline should recover):
  * each location has 4 latent factors: lighting, openness, activity, upkeep; zones shift them,
    so the held-out zone is a genuine distribution shift;
  * men's latent safety  z_m = .35 light + .5 open + .45 activity + .3 upkeep - .8 night + 1.0 (brightness - .5)
  * women's latent safety z_w = z_m - gap, with an image-specific gap
        gap = .15 + .30 night + .25 max(0, -open) + .20 night * max(0, -activity)
    so the women-men gap is larger at night and in isolated, empty places (H1), and is
    predictable from the image (what C3 can exploit and C2 cannot);
  * ratings = ordinal cut of z + rater leniency N(0, .3) + noise N(0, .7);
  * stub embeddings are a fixed random non-linear map of the factors + zone "style" +
    per-photo nuisance + noise, so they carry the signal imperfectly, like real CLIP features.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

from src.simulate_responses import allocate_with_node, make_sheet_rows

ZONES = ["Z1", "Z2", "Z3", "Z4", "Z5", "Z6"]
ZONE_LOCS = [50, 46, 44, 42, 40, 38]            # 260 locations
ZONE_SHIFT = {                                   # mean shift of (light, open, activity, upkeep)
    "Z1": [0.3, 0.2, 0.6, 0.3], "Z2": [0.1, -0.1, 0.2, 0.2], "Z3": [-0.2, 0.3, -0.3, 0.0],
    "Z4": [0.0, -0.4, 0.1, -0.1], "Z5": [-0.4, -0.2, -0.5, -0.3], "Z6": [0.2, 0.4, 0.0, 0.1]}
P_PAIRED = 0.92
CUTS = np.array([-1.5, -0.5, 0.5, 1.5])
LENIENCY_SD, NOISE_SD = 0.3, 0.7


def latent_safety(f, night, bright):
    light, opn, act, upk = f
    zm = 0.35 * light + 0.5 * opn + 0.45 * act + 0.3 * upk - 0.8 * night + 1.0 * (bright - 0.5)
    gap = 0.15 + 0.30 * night + 0.25 * max(0.0, -opn) + 0.20 * night * max(0.0, -act)
    return zm, zm - gap, gap


def rating_probs(z, sd=np.hypot(LENIENCY_SD, NOISE_SD)):
    """P(rating = 1..5) for latent z under the ordinal-cut model (rater leniency integrated out)."""
    c = norm.cdf((CUTS - z) / sd)
    return np.diff(np.concatenate([[0.0], c, [1.0]]))


def stub_embedding(rng_map, factors, dim, noise, name):
    """Fixed random 2-layer map of the factor vectors -> L2-normalised 'embedding'."""
    k = factors.shape[1]
    W1 = rng_map.normal(0, 1, (k, 64)) / np.sqrt(k)
    W2 = rng_map.normal(0, 1, (64, dim)) / 8.0
    h = np.tanh(factors @ W1)
    X = h @ W2 + rng_map.normal(0, noise, (len(factors), dim))
    return (X / np.linalg.norm(X, axis=1, keepdims=True)).astype(np.float32)


def build(out: Path, n_raters=445, per_rater=60, share_women=0.45, seed=0):
    rng = np.random.default_rng(seed)
    out.mkdir(parents=True, exist_ok=True)
    rows, k = [], 0
    for z, n in zip(ZONES, ZONE_LOCS):
        for j in range(n):
            k += 1
            loc = f"L{k:03d}"
            f = rng.normal(ZONE_SHIFT[z], 1.0)
            tods = ["day", "night"] if rng.random() < P_PAIRED else [rng.choice(["day", "night"])]
            for tod in tods:
                night = tod == "night"
                lb = (-1.4 + 0.7 * f[0]) if night else (0.9 + 0.3 * f[0] + 0.2 * f[1])
                bright = float(np.clip(1 / (1 + np.exp(-lb)) + rng.normal(0, 0.05), 0.02, 0.98))
                zm, zw, gap = latent_safety(f, night, bright)
                pm, pw = rating_probs(zm), rating_probs(zw)
                iid = hashlib.sha256(f"synth{seed}-{loc}-{tod}".encode()).hexdigest()[:10]
                rows.append(dict(image_id=iid, location_id=loc, loc_code=hashlib.sha1(loc.encode()).hexdigest()[:8],
                                 zone=z, time_of_day=tod, phone_type=["iphone", "pixel"][k % 2],
                                 brightness_mean=round(bright, 4), f_light=f[0], f_open=f[1], f_activity=f[2],
                                 f_upkeep=f[3], z_men=zm, z_women=zw, true_gap_latent=gap,
                                 **{f"p_men_{i+1}": pm[i] for i in range(5)},
                                 **{f"p_women_{i+1}": pw[i] for i in range(5)},
                                 true_mean_men=float(pm @ np.arange(1, 6)),
                                 true_mean_women=float(pw @ np.arange(1, 6))))
    df = pd.DataFrame(rows)
    df["true_gap"] = df["true_mean_men"] - df["true_mean_women"]

    # embeddings: semantic factors + night + brightness + zone style (3 dims) + per-photo nuisance (6 dims)
    zone_style = {z: rng.normal(0, 1, 3) for z in ZONES}
    sem = np.c_[df[["f_light", "f_open", "f_activity", "f_upkeep"]].values,
                (df.time_of_day == "night").values * 1.0, df.brightness_mean.values * 2 - 1,
                np.stack([zone_style[z] for z in df.zone]), rng.normal(0, 1, (len(df), 6))]
    sem_noisy = sem + np.r_[[0.35] * 4, [0.05, 0.05], [0.0] * 3, [0.0] * 6] * rng.normal(0, 1, sem.shape)
    clip = stub_embedding(np.random.default_rng(1000 + seed), sem_noisy, 512, 0.02, "clip")
    sem_d = sem + np.r_[[0.55] * 4, [0.05, 0.02], [0.0] * 3, [0.0] * 6] * rng.normal(0, 1, sem.shape)
    dino = stub_embedding(np.random.default_rng(2000 + seed), sem_d, 768, 0.02, "dino")
    np.savez_compressed(out / "emb_clip_b32.npz", ids=df.image_id.values, X=clip, encoder="STUB-clip-b32")
    np.savez_compressed(out / "emb_dinov2.npz", ids=df.image_id.values, X=dino, encoder="STUB-dinov2")

    priv_cols = ["image_id", "location_id", "loc_code", "zone", "time_of_day", "phone_type", "brightness_mean"]
    df[priv_cols].assign(notes="SYNTHETIC").to_csv(out / "manifest.csv", index=False, lineterminator="\n")
    df.to_csv(out / "truth.csv", index=False, lineterminator="\n")
    pub = {"version": hashlib.sha256(df.image_id.str.cat().encode()).hexdigest()[:12], "n_images": len(df),
           "images": [dict(id=r.image_id, loc=r.loc_code, zone=r.zone, tod=r.time_of_day, src=f"images/{r.image_id}.jpg")
                      for r in df.itertuples()]}
    (out / "manifest.json").write_text(encoding="utf-8", newline="\n", data=json.dumps(pub, indent=1))

    # survey: the real browser allocation code, then honest + bad raters
    seqs = allocate_with_node(out / "manifest.json", n_raters, per_rater, "SYN")
    by_id = df.set_index("image_id")

    def rate(image_id, g, lenient):
        r = by_id.loc[image_id]
        z = r.z_women if g == "woman" else r.z_men      # 'na' raters behave like men here
        return 1 + int(np.searchsorted(CUTS, z + lenient + rng.normal(0, NOISE_SD)))

    sheet = make_sheet_rows(seqs, rate, rng, share_women, 10, LENIENCY_SD)
    pd.DataFrame(sheet).to_csv(out / "sheet_export.csv", index=False, lineterminator="\n")
    truth = dict(seed=seed, n_images=len(df), n_locations=int(df.location_id.nunique()), n_raters=n_raters,
                 per_rater=per_rater, share_women=share_women, cuts=CUTS.tolist(), leniency_sd=LENIENCY_SD,
                 noise_sd=NOISE_SD, mean_gap_day=float(df[df.time_of_day == "day"].true_gap.mean()),
                 mean_gap_night=float(df[df.time_of_day == "night"].true_gap.mean()))
    (out / "truth.json").write_text(encoding="utf-8", newline="\n", data=json.dumps(truth, indent=1))
    return df, truth


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/synth")
    ap.add_argument("--raters", type=int, default=445)
    ap.add_argument("--per-rater", type=int, default=60)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    df, truth = build(Path(a.out), a.raters, a.per_rater, seed=a.seed)
    print(json.dumps(truth, indent=1))
    print(df.groupby("zone").agg(images=("image_id", "size"), locations=("location_id", "nunique")).T)


if __name__ == "__main__":
    main()
