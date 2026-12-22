"""Make a small set of fake 'raw phone photos' plus a photo log, in the same
format the real fieldwork produces, so the intake -> survey -> parser chain can be
tested end to end. Every image is stamped PLACEHOLDER. Delete the output once real
photos exist; nothing downstream depends on these files.

Usage: python -m src.make_placeholders --out data/placeholder_raw
"""
import argparse
import csv
import random
from pathlib import Path

from PIL import Image, ImageDraw

ZONES = ["Z1", "Z2", "Z3", "Z4", "Z5", "Z6"]
PHONES = ["iPhone 13", "Pixel 7"]


def scene(seed: int, night: bool, w=1200, h=900) -> Image.Image:
    rng = random.Random(seed)  # same seed for a location's day and night shot = same layout
    sky = (25, 30, 60) if night else (150, 190, 230)
    ground = (35, 35, 35) if night else (120, 125, 110)
    im = Image.new("RGB", (w, h), sky)
    d = ImageDraw.Draw(im)
    hz = int(h * rng.uniform(0.35, 0.55))
    d.rectangle([0, hz, w, h], fill=ground)
    # path toward a vanishing point
    vx = int(w * rng.uniform(0.3, 0.7))
    d.polygon([(w * 0.3, h), (w * 0.7, h), (vx + 20, hz), (vx - 20, hz)], fill=(60, 60, 65) if night else (180, 175, 160))
    # buildings / walls
    for _ in range(rng.randint(2, 5)):
        x0 = rng.randint(0, w - 200); bw = rng.randint(120, 320); bh = rng.randint(80, 300)
        col = (50, 50, 55) if night else (rng.randint(150, 210),) * 3
        d.rectangle([x0, hz - bh, x0 + bw, hz], fill=col)
    # trees / bushes (occlusion)
    for _ in range(rng.randint(0, 6)):
        cx = rng.randint(0, w); cy = rng.randint(hz - 120, hz + 60); r = rng.randint(30, 90)
        d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=(15, 30, 15) if night else (60, 110, 60))
    # street lights: lit at night only for some locations
    lit = rng.random() < 0.6
    for _ in range(rng.randint(0, 4)):
        lx = rng.randint(50, w - 50)
        d.line([lx, hz + 80, lx, hz - 160], fill=(90, 90, 90), width=6)
        if night and lit:
            d.ellipse([lx - 60, hz - 220, lx + 60, hz - 100], fill=(230, 210, 140))
    return im


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/placeholder_raw")
    ap.add_argument("--per-zone", type=int, default=6, help="locations per zone")
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(a.seed)
    rows, k, img_no = [], 0, 1000
    for z in ZONES:
        for j in range(a.per_zone):
            k += 1
            loc = f"L{k:03d}"
            phone = PHONES[k % 2]
            kind = "pair" if j < a.per_zone - 2 else ("day" if j == a.per_zone - 2 else "night")
            tods = ["day", "night"] if kind == "pair" else [kind]
            for tod in tods:
                img_no += 1
                fn = f"IMG_{img_no}.jpg"
                im = scene(k * 101 + a.seed, tod == "night")
                d = ImageDraw.Draw(im)
                d.rectangle([0, 0, 520, 70], fill=(255, 255, 255))
                d.text((12, 10), f"PLACEHOLDER {z} {loc} {tod}", fill=(200, 0, 0), font_size=36)
                exif = Image.Exif(); exif[271] = phone.split()[0]; exif[272] = phone
                im.save(out / fn, "JPEG", quality=88, exif=exif)
                rows.append({"location_id": loc, "zone": z, "time_of_day": tod, "photographer": "placeholder",
                             "phone": phone, "filename": fn, "notes": "PLACEHOLDER"})
    with open(out / "photo_log.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    print(f"wrote {len(rows)} placeholder photos for {k} locations to {out}")


if __name__ == "__main__":
    main()
