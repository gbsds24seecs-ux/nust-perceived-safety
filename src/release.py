"""Build the public data release from the private working files (D-K).

  python -m src.release --dir data/real --out data/release

Writes exactly three files and nothing else:

  manifest_public.csv  image_id, zone, time_of_day, location, pair_id, zone_estimated,
                       brightness_mean
  ratings_long.csv     rater, gender, image_id, rating        (one row per rating)
  targets.csv          per image and group: c1..c5, n, mean, sd, p1..p5, valid, gap

What is deliberately left out, and why:

* GPS, compass, capture time, original filename, file hash, loc_code -- these identify a
  real place and a real file, and nothing downstream needs them.
* The rater's survey id -- replaced by a salted pseudonym. The salt lives only in
  data/real/id_salt.txt and is never released, so the pseudonyms cannot be reversed or
  matched against a future release without it.
* loc_code, the human-readable campus spot name -- dropped. location_id is kept as it is
  ("Z4-107": the zone, which is already public, plus an arbitrary index). The grouping is
  needed -- the bootstrap resamples locations, and the day and night photographs of one
  spot must move together -- and keeping the real value rather than a pseudonym means the
  released manifest hashes to exactly the value recorded in the frozen split declaration,
  so anyone can verify the split against it.
* tab_hidden, response times, completion flags -- per-rater behaviour, not needed to
  reproduce any published number.

The released targets include the sealed test zone. Its ratings were collected in the same
sweep and omitting them would make the release incoherent; the interim results never read
them (src/harness.py dev-only mode).
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

PRIVATE_COLUMNS = {"lat", "lon", "compass", "time", "orig_filename", "sha256_orig", "loc_code",
                   "photographer", "phone_logged", "phone_exif", "response_ms", "tab_hidden",
                   "rater_id", "notes"}


def pseudonym(value: str, salt: str, prefix: str, n=10) -> str:
    return prefix + hashlib.sha256((salt + "|" + prefix + "|" + str(value)).encode()).hexdigest()[:n]


def build(d: Path, out: Path):
    out.mkdir(parents=True, exist_ok=True)
    salt = (d / "id_salt.txt").read_text(encoding="utf-8").strip()
    man = pd.read_csv(d / "manifest.csv")

    sizes = man.groupby("location_id").size()
    paired = sorted(sizes[sizes == 2].index)
    pair_map = {l: f"pair_{i + 1:02d}" for i, l in enumerate(paired)}

    pub = pd.DataFrame({
        "image_id": man.image_id,
        "zone": man.zone,
        "time_of_day": man.time_of_day,
        "location_id": man.location_id,
        "pair_id": man.location_id.map(pair_map).fillna(""),
        "zone_estimated": man.notes.fillna("").str.contains("zone_estimated_no_gps").astype(int),
        "tod_by_eye": man.notes.fillna("").str.contains("tod_by_eye").astype(int),
        "brightness_mean": man.brightness_mean.round(6),
    })

    clean = pd.read_csv(d / "ratings_clean.csv")
    long = pd.DataFrame({
        "rater": clean.rater_id.map(lambda r: pseudonym(r, salt, "r_", 10)),
        "gender": clean.gender,
        "image_id": clean.image_id,
        "rating": clean.rating.astype(int),
    }).sort_values(["image_id", "rater"]).reset_index(drop=True)

    # targets with explicit counts, rebuilt from the long file so the release is self-consistent
    rows = []
    groups = {"women": ["woman"], "men": ["man"], "all": sorted(long.gender.dropna().unique())}
    ids = list(pub.image_id)
    for gname, members in groups.items():
        sub = long[long.gender.isin(members)]
        cnt = (sub.groupby(["image_id", "rating"]).size().unstack(fill_value=0)
               .reindex(columns=range(1, 6), fill_value=0).reindex(ids, fill_value=0))
        n = cnt.sum(axis=1)
        p = cnt.div(n.replace(0, np.nan), axis=0)
        mean = (p * np.arange(1, 6)).sum(axis=1).where(n > 0)
        sd = np.sqrt((p * (np.arange(1, 6) - mean.values[:, None]) ** 2).sum(axis=1)).where(n > 0)
        df = pd.DataFrame(index=ids)
        for k in range(1, 6):
            df[f"c{k}_{gname}"] = cnt[k]
        df[f"n_{gname}"] = n
        df[f"mean_{gname}"] = mean.round(6)
        df[f"sd_{gname}"] = sd.round(6)
        df[f"valid_{gname}"] = (n >= 10)
        for k in range(1, 6):
            df[f"p{k}_{gname}"] = p[k].round(6)
        rows.append(df)
    t = pd.concat(rows, axis=1)
    t["gap"] = (t.mean_men - t.mean_women).where(t.valid_men & t.valid_women).round(6)
    t.index.name = "image_id"
    t = t.reset_index()

    for name, df in [("manifest_public.csv", pub), ("ratings_long.csv", long), ("targets.csv", t)]:
        leaked = PRIVATE_COLUMNS & set(df.columns)
        if leaked:
            raise SystemExit(f"{name} would leak private columns: {sorted(leaked)}")
        df.to_csv(out / name, index=False, lineterminator="\n")
        print(f"{name}: {len(df)} rows, {len(df.columns)} columns, "
              f"sha256 {hashlib.sha256((out / name).read_bytes()).hexdigest()[:16]}")

    # sanity: no pseudonym collisions, and the long file reproduces the private targets
    assert long.rater.nunique() == clean.rater_id.nunique(), "rater pseudonym collision"
    from src import splits as S
    h = S.manifest_hash(pub)
    assert h == json.loads((d / "splits.json").read_text(encoding="utf-8"))["manifest_hash"], \
        f"released manifest hashes to {h}, not the value in the frozen split declaration"
    print(f"released manifest hash {h} matches the frozen split declaration")
    priv = pd.read_csv(d / "targets.csv").set_index("image_id")
    chk = t.set_index("image_id")
    for g in ["women", "men", "all"]:
        a, b = priv[f"mean_{g}"], chk.loc[priv.index, f"mean_{g}"]
        both = a.notna() & b.notna()
        assert np.allclose(a[both], b[both], atol=1e-5), f"released mean_{g} differs from the private one"
    print(f"checks passed: {len(pub)} images, {long.rater.nunique()} raters, {len(long)} ratings")
    return pub, long, t


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    build(Path(a.dir), Path(a.out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
