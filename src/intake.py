"""Photo intake: phone photos + photo log -> survey images + manifests.

Same command for placeholders and for the real photos; swapping is just a different
--photos folder.

  python -m src.intake --photos <folder with originals and photo_log.csv> \
      --private-out data/real --site survey_site

What it does
  * checks the log against the files (missing, unlisted, duplicate, bad zone/time values)
  * reads the phone model from EXIF and flags day/night pairs shot on different phones
  * reports per-zone counts, pairs, phone mix per zone x time of day
  * computes brightness statistics from the original pixels
  * writes GPS-free, metadata-free JPEGs (long side 1024 px) under random IDs to the site
  * writes survey_site/manifest.json (public: id, loc code, zone, day/night, file)
    and <private-out>/manifest.csv (everything, incl. original filename and file hash)
  * replaces any previous images in the site folder, so a rerun is a clean swap

Exit code 1 on errors (unless --allow-errors); warnings never stop it.
"""
import argparse
import csv
import hashlib
import json
import secrets
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageOps

try:  # iPhone HEIC support if the package is installed
    from pillow_heif import register_heif_opener
    register_heif_opener()
except Exception:  # noqa: BLE001
    pass

ZONES = {"Z1", "Z2", "Z3", "Z4", "Z5", "Z6"}
TODS = {"day", "night"}
REQUIRED = ["location_id", "zone", "time_of_day", "photographer", "phone", "filename", "notes"]
LONG_SIDE = 900


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def get_salt(private_out: Path) -> str:
    p = private_out / "id_salt.txt"
    if p.exists():
        return p.read_text(encoding="utf-8").strip()
    private_out.mkdir(parents=True, exist_ok=True)
    s = secrets.token_hex(16)
    p.write_text(encoding="utf-8", newline="\n", data=s)
    return s


def brightness(img: Image.Image) -> dict:
    g = np.asarray(img.convert("L").resize((256, 192)), dtype=np.float32) / 255.0
    return {"brightness_mean": round(float(g.mean()), 4),
            "brightness_p10": round(float(np.percentile(g, 10)), 4),
            "brightness_p90": round(float(np.percentile(g, 90)), 4)}


def attention_images(site: Path, cfg_expect=((1, 2), (2, 4))):
    d = site / "attention"; d.mkdir(parents=True, exist_ok=True)
    for k, v in cfg_expect:
        im = Image.new("RGB", (1024, 768), (235, 235, 230))
        dr = ImageDraw.Draw(im)
        dr.text((80, 300), "Attention check", fill=(40, 40, 40), font_size=56)
        dr.text((80, 390), f"Please tap  {v}  for this screen.", fill=(31, 95, 191), font_size=56)
        im.save(d / f"ac{k}.jpg", "JPEG", quality=85)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--photos", required=True)
    ap.add_argument("--log", default=None, help="defaults to <photos>/photo_log.csv")
    ap.add_argument("--private-out", required=True)
    ap.add_argument("--site", default="survey_site")
    ap.add_argument("--report", default=None)
    ap.add_argument("--allow-errors", action="store_true")
    a = ap.parse_args(argv)

    photos = Path(a.photos); site = Path(a.site); priv = Path(a.private_out)
    log_path = Path(a.log) if a.log else photos / "photo_log.csv"
    errors, warnings = [], []

    with open(log_path, newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    missing_cols = [c for c in REQUIRED if c not in (rows[0].keys() if rows else [])]
    if missing_cols:
        sys.exit(f"photo log is missing columns: {missing_cols}")

    for r in rows:
        for c in REQUIRED:
            r[c] = (r.get(c) or "").strip()
        r["zone"] = r["zone"].upper()
        r["time_of_day"] = r["time_of_day"].lower()
        r["location_id"] = r["location_id"].upper()

    # --- log checks
    seen_files = Counter(r["filename"] for r in rows)
    for fn, c in seen_files.items():
        if c > 1:
            errors.append(f"{fn} listed {c} times in the log")
    loc_tod = Counter((r["location_id"], r["time_of_day"]) for r in rows)
    for (loc, tod), c in loc_tod.items():
        if c > 1:
            errors.append(f"{loc} has {c} {tod} photos (one per location per time of day)")
    loc_zone = defaultdict(set)
    for r in rows:
        if r["zone"] not in ZONES:
            errors.append(f"{r['filename']}: zone '{r['zone']}' is not one of Z1-Z6")
        if r["time_of_day"] not in TODS:
            errors.append(f"{r['filename']}: time_of_day '{r['time_of_day']}' must be day or night")
        if not (photos / r["filename"]).exists():
            errors.append(f"{r['filename']}: listed in the log but not found in {photos}")
        loc_zone[r["location_id"]].add(r["zone"])
    for loc, zs in loc_zone.items():
        if len(zs) > 1:
            errors.append(f"{loc} is logged in several zones: {sorted(zs)}")
    exts = {".jpg", ".jpeg", ".png", ".heic", ".heif"}
    listed = set(seen_files)
    for p in photos.iterdir():
        if p.suffix.lower() in exts and p.name not in listed:
            warnings.append(f"{p.name}: file is in the folder but not in the log (ignored)")

    # --- process images
    salt = get_salt(priv)
    out_rows, phone_by_loc = [], defaultdict(set)
    tmp_dir = site / "images.new"
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    tmp_dir.mkdir(parents=True)
    for r in rows:
        src = photos / r["filename"]
        if not src.exists():
            continue
        try:
            img = Image.open(src)
            exif = img.getexif()
            make, model = str(exif.get(271, "")).strip(), str(exif.get(272, "")).strip()
            img = ImageOps.exif_transpose(img).convert("RGB")
        except Exception as e:  # noqa: BLE001
            errors.append(f"{r['filename']}: cannot open ({e}). For HEIC run: pip install pillow-heif")
            continue
        file_hash = sha256(src)
        image_id = hashlib.sha256((salt + file_hash).encode()).hexdigest()[:10]
        loc_code = hashlib.sha256((salt + r["location_id"]).encode()).hexdigest()[:8]
        w, h = img.size
        if h > w:
            warnings.append(f"{r['filename']}: portrait orientation (protocol says landscape)")
        stats = brightness(img)
        scale = LONG_SIDE / max(w, h)
        small = img.resize((round(w * scale), round(h * scale)), Image.LANCZOS) if scale < 1 else img
        small.save(tmp_dir / f"{image_id}.jpg", "JPEG", quality=70, optimize=True)  # no exif= -> no GPS, no metadata
        phone_exif = (model or make or "unknown")
        phone_by_loc[r["location_id"]].add(phone_exif)
        out_rows.append({
            "image_id": image_id, "location_id": r["location_id"], "loc_code": loc_code,
            "zone": r["zone"], "time_of_day": r["time_of_day"], "photographer": r["photographer"],
            "phone_logged": r["phone"], "phone_exif": phone_exif,
            "phone_type": "iphone" if "iphone" in phone_exif.lower() or make.lower() == "apple" else
                          ("pixel" if "pixel" in phone_exif.lower() or make.lower() == "google" else "other"),
            "orig_filename": r["filename"], "sha256_orig": file_hash,
            "width": w, "height": h, **stats, "notes": r["notes"], "split": "",
        })

    for loc, ph in phone_by_loc.items():
        if len(ph) > 1:
            warnings.append(f"{loc}: day and night photos come from different phones {sorted(ph)}")
    by_id = {}
    for o in out_rows:
        if o["image_id"] in by_id:
            errors.append(f"{o['orig_filename']} is an exact copy of {by_id[o['image_id']]}")
        by_id[o["image_id"]] = o["orig_filename"]
    pairs = defaultdict(dict)
    for o in out_rows:
        pairs[o["location_id"]][o["time_of_day"]] = o
    for loc, p in pairs.items():
        if "day" in p and "night" in p and p["night"]["brightness_mean"] >= p["day"]["brightness_mean"]:
            warnings.append(f"{loc}: night photo is not darker than the day photo; check the labels")

    # --- report
    lines = ["# Intake report", "", f"Photos in log: {len(rows)}; processed: {len(out_rows)}; "
             f"locations: {len(pairs)}; pairs: {sum(1 for p in pairs.values() if len(p) == 2)}", "",
             "| Zone | Locations | Pairs | Day | Night | iPhone day | iPhone night | Pixel day | Pixel night |",
             "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for z in sorted(ZONES):
        zr = [o for o in out_rows if o["zone"] == z]
        locs = {o["location_id"] for o in zr}
        npair = sum(1 for l in locs if len(pairs[l]) == 2)
        c = Counter((o["phone_type"], o["time_of_day"]) for o in zr)
        lines.append(f"| {z} | {len(locs)} | {npair} | {sum(o['time_of_day']=='day' for o in zr)} | "
                     f"{sum(o['time_of_day']=='night' for o in zr)} | {c[('iphone','day')]} | {c[('iphone','night')]} | "
                     f"{c[('pixel','day')]} | {c[('pixel','night')]} |")
        for tod in TODS:
            types = {o["phone_type"] for o in zr if o["time_of_day"] == tod}
            if zr and len(types) < 2:
                warnings.append(f"{z} {tod}: all photos from one phone type {sorted(types)}; mix phones (protocol)")
    lines += ["", f"## Errors ({len(errors)})", *[f"- {e}" for e in errors],
              "", f"## Warnings ({len(warnings)})", *[f"- {w}" for w in warnings]]
    report = "\n".join(lines)
    print(report)
    if a.report:
        Path(a.report).parent.mkdir(parents=True, exist_ok=True)
        Path(a.report).write_text(encoding="utf-8", newline="\n", data=report + "\n")

    if errors and not a.allow_errors:
        shutil.rmtree(tmp_dir)
        print("\nIntake stopped: fix the errors above (nothing in the site was changed).")
        return 1

    # --- write outputs (swap images atomically-ish)
    img_dir = site / "images"
    if img_dir.exists():
        shutil.rmtree(img_dir)
    tmp_dir.rename(img_dir)
    attention_images(site)
    out_rows.sort(key=lambda o: o["image_id"])
    version = hashlib.sha256("".join(o["image_id"] for o in out_rows).encode()).hexdigest()[:12]
    public = {"version": version, "n_images": len(out_rows),
              "images": [{"id": o["image_id"], "loc": o["loc_code"], "zone": o["zone"],
                          "tod": o["time_of_day"], "src": f"images/{o['image_id']}.jpg"} for o in out_rows]}
    (site / "manifest.json").write_text(encoding="utf-8", newline="\n", data=json.dumps(public, indent=1))
    priv.mkdir(parents=True, exist_ok=True)
    with open(priv / "manifest.csv", "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=list(out_rows[0].keys())); wr.writeheader(); wr.writerows(out_rows)
    print(f"\nWrote {len(out_rows)} images to {img_dir}, manifest version {version}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
