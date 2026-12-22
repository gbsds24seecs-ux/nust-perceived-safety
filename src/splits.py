"""Zone-based splits, the locked test-zone declaration, and leakage checks.

The zone is the split unit: one zone is held out as the test set, the other zones are
the development set, and hyper-parameters are tuned only by leave-one-zone-out (LOZO)
inside the development zones. Day and night photos of a location share a zone, so a
location can never straddle the split.

  # 1. before any ratings exist: look at the zones, then declare the test zone once
  python -m src.splits report  --manifest data/real/manifest.csv
  python -m src.splits declare --manifest data/real/manifest.csv --test-zone Z4 \
         --reason "mixed lighting and activity, mid-size" --out data/real/splits.json
  # 2. any time: verify nothing leaks
  python -m src.splits check   --manifest data/real/manifest.csv --splits data/real/splits.json \
         --emb data/real/emb_clip_b32.npz

The declaration stores the manifest hash; every later step refuses to run if the
manifest has changed since, and `declare` refuses to overwrite an existing declaration
(or to run once ratings exist) unless --force is given, which is logged in the file.
"""
import argparse
import datetime as dt
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd


def manifest_hash(manifest: pd.DataFrame) -> str:
    """Hash of the image list and its zone/location assignment (order-independent)."""
    cols = ["image_id", "location_id", "zone", "time_of_day"]
    s = manifest[cols].astype(str).sort_values("image_id").to_csv(index=False, lineterminator="\n")
    return hashlib.sha256(s.encode()).hexdigest()[:16]


def zone_report(manifest: pd.DataFrame) -> pd.DataFrame:
    g = manifest.groupby("zone")
    rep = pd.DataFrame({
        "images": g.size(), "locations": g.location_id.nunique(),
        "night_share": g.time_of_day.apply(lambda s: (s == "night").mean()).round(2),
        "bright_mean": g.brightness_mean.mean().round(3), "bright_sd": g.brightness_mean.std().round(3)})
    if "phone_type" in manifest:
        rep["phone_types"] = g.phone_type.nunique()
    return rep


def declare(manifest: pd.DataFrame, test_zone: str, reason: str, out: Path, ratings_path=None, force=False):
    if test_zone not in set(manifest.zone):
        raise SystemExit(f"zone {test_zone} not in manifest zones {sorted(set(manifest.zone))}")
    log = []
    if out.exists():
        if not force:
            raise SystemExit(f"{out} already exists; the test zone is locked. Use --force only with a written reason.")
        log = json.loads(out.read_text(encoding="utf-8")).get("history", []) + [json.loads(out.read_text(encoding="utf-8"))]
    if ratings_path and Path(ratings_path).exists() and not force:
        raise SystemExit("ratings already exist: the test zone must be chosen before any ratings are seen")
    dev = sorted(z for z in set(manifest.zone) if z != test_zone)
    d = {"test_zone": test_zone, "dev_zones": dev, "lozo_folds": dev, "reason": reason,
         "manifest_hash": manifest_hash(manifest), "n_images": int(len(manifest)),
         "n_test_images": int((manifest.zone == test_zone).sum()),
         "declared_at": dt.date.today().isoformat(),
         "declared_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
         "forced": bool(force), "history": log}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(encoding="utf-8", newline="\n", data=json.dumps(d, indent=1))
    return d


def load(manifest: pd.DataFrame, splits_path: Path) -> dict:
    d = json.loads(Path(splits_path).read_text(encoding="utf-8"))
    h = manifest_hash(manifest)
    if h != d["manifest_hash"]:
        raise SystemExit(f"manifest changed since the split was declared ({h} != {d['manifest_hash']})")
    return d


def assign(manifest: pd.DataFrame, d: dict) -> pd.Series:
    return np.where(manifest.zone == d["test_zone"], "test", "dev")


def lozo_folds(manifest: pd.DataFrame, d: dict):
    """Yield (held_out_zone, train_ids, val_ids) over development zones only."""
    dev = manifest[manifest.zone.isin(d["dev_zones"])]
    for z in d["lozo_folds"]:
        yield z, dev.image_id[dev.zone != z].tolist(), dev.image_id[dev.zone == z].tolist()


def leakage_checks(manifest: pd.DataFrame, d: dict, emb=None, dup_cos=0.985) -> dict:
    """Returns {check_name: (passed, detail)}; all must pass before any test-set number is reported."""
    m = manifest.assign(split=assign(manifest, d))
    res = {}
    loc_splits = m.groupby("location_id").split.nunique()
    res["location_in_one_split"] = (bool((loc_splits == 1).all()), f"{int((loc_splits > 1).sum())} locations straddle")
    res["image_ids_unique"] = (bool(m.image_id.is_unique), f"{int(m.image_id.duplicated().sum())} duplicate ids")
    if "sha256_orig" in m:
        dup = m.sha256_orig.duplicated(keep=False)
        res["no_duplicate_files"] = (not bool(dup.any()), f"{int(dup.sum())} images share a file hash")
    res["test_zone_not_in_dev"] = (d["test_zone"] not in d["dev_zones"], "")
    res["folds_cover_dev"] = (sorted(d["lozo_folds"]) == sorted(d["dev_zones"]), "")
    if emb is not None:
        ids, X = emb
        pos = {k: i for i, k in enumerate(ids)}
        te = m[m.split == "test"].image_id.map(pos).dropna().astype(int).values
        dv = m[m.split == "dev"].image_id.map(pos).dropna().astype(int).values
        Xn = X / np.linalg.norm(X, axis=1, keepdims=True)
        sims = Xn[te] @ Xn[dv].T if len(te) and len(dv) else np.zeros((0, 0))
        n = int((sims > dup_cos).sum())
        res["no_near_duplicates_across_split"] = (n == 0, f"{n} test-dev pairs with cosine > {dup_cos}; max {sims.max() if sims.size else 0:.3f}")
    return res


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["report", "declare", "check"])
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--test-zone")
    ap.add_argument("--reason", default="")
    ap.add_argument("--out")
    ap.add_argument("--splits")
    ap.add_argument("--ratings", help="path whose existence means ratings have been seen")
    ap.add_argument("--emb")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args(argv)
    man = pd.read_csv(a.manifest)
    if a.cmd == "report":
        print(zone_report(man).to_string()); print("manifest hash:", manifest_hash(man)); return 0
    if a.cmd == "declare":
        d = declare(man, a.test_zone, a.reason, Path(a.out), a.ratings, a.force)
        print(json.dumps({k: v for k, v in d.items() if k != "history"}, indent=1)); return 0
    d = load(man, Path(a.splits))
    emb = None
    if a.emb:
        z = np.load(a.emb, allow_pickle=True); emb = (z["ids"], z["X"])
    res = leakage_checks(man, d, emb)
    for k, (ok, det) in res.items():
        print(f"{'PASS' if ok else 'FAIL'}  {k}  {det}")
    return 0 if all(ok for ok, _ in res.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
