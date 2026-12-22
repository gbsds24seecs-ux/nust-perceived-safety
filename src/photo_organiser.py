"""Photo organiser: raw phone photos (+ metadata table) -> photo_meta, spot IDs, Photo log.

Inputs (built in the photo chat, private, never published):
  --meta     CSV with one row per unique photo: file, sha256, phone, time, lat, lon, compass,
             brightness, x, y, area, near_border, border_m  (gps_photos.csv)
  --orig     folder holding the originals as <drive_id>.bin
  --zones    area->zone mapping, e.g. "A=Z1,B=Z2,..." (confirmed by the team before the split was declared)
  --pairs    optional CSV day_file,night_file of confirmed pairs (same spot)
  --exclude  optional CSV file,reason of photos to leave out

Outputs under --out (data/real):
  photo_meta.csv       file, phone, time, lat, lon, compass, brightness, zone, time_of_day, flags
  name_mapping.csv     original file -> spot ID (Z3-017) and photo name (Z3-017_night)
  photos_raw/          originals linked under their original names (input for src.intake)
  photos_raw/photo_log.csv   in the format src.intake expects

Day or night: capture time against local sunset/sunrise for Islamabad in December
(sunset about 17:05, civil dusk about 17:31); brightness is a second check and a
disagreement is flagged, not overridden.
"""
import argparse
import csv
import os
from pathlib import Path

import pandas as pd

SUNRISE, SUNSET = "07:00", "17:05"   # Islamabad, early December (PKT)
DUSK_END = "17:35"                    # civil twilight ends ~17:31


def time_of_day(t: pd.Timestamp) -> tuple[str, str]:
    """Any daylight counts as day (team decision 2026-12-11): day until civil dusk ends."""
    hm = t.strftime("%H:%M")
    if SUNRISE <= hm < SUNSET:
        return "day", ""
    if SUNSET <= hm < DUSK_END:
        return "day", "dusk"
    return "night", ""


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--meta", required=True)
    ap.add_argument("--orig", required=True)
    ap.add_argument("--zones", required=True)
    ap.add_argument("--pairs")
    ap.add_argument("--exclude")
    ap.add_argument("--out", default="data/real")
    ap.add_argument("--photographer", default="team")
    a = ap.parse_args(argv)

    zmap = dict(kv.split("=") for kv in a.zones.split(","))
    d = pd.read_csv(a.meta)
    excl = pd.read_csv(a.exclude) if a.exclude else pd.DataFrame(columns=["file", "reason"])
    d = d[~d.file.isin(excl.file)].copy()
    d["t"] = pd.to_datetime(d.time, format="%Y:%m:%d %H:%M:%S", errors="coerce")
    d["zone"] = d.area.map(zmap)
    tod = [time_of_day(t) if pd.notna(t) else ("", "") for t in d.t]
    d["time_of_day"] = [x[0] for x in tod]
    flags = [[f] if f else [] for _, f in tod]
    # photos without usable metadata: day/night and zone judged by eye (flagged)
    if "tod_override" in d:
        for k, o in enumerate(d.tod_override):
            if isinstance(o, str) and o:
                d.iloc[k, d.columns.get_loc("time_of_day")] = o
                flags[k].append("tod_by_eye")
    if "zone_estimated" in d:
        for k, z in enumerate(d.zone_estimated):
            if z is True or z == 1 or str(z).lower() == "true":
                flags[k].append("zone_estimated_no_gps")
    # brightness check: day photos should be bright, night photos dark (thumbnail grey mean, 0-255)
    for k, (td, b) in enumerate(zip(d.time_of_day, d.brightness)):
        if td == "day" and b < 70:
            flags[k].append("day_but_dark")
        if td == "night" and b > 110:
            flags[k].append("night_but_bright")
    for k, nb in enumerate(d.near_border):
        if nb is True or str(nb).lower() == "true":
            flags[k].append("near_zone_border")
    d["flags"] = [";".join(f) for f in flags]

    # spot IDs: pairs share one spot; numbered per zone in capture order
    pairs = pd.read_csv(a.pairs) if a.pairs else pd.DataFrame(columns=["day_file", "night_file"])
    partner = {**dict(zip(pairs.day_file, pairs.night_file)), **dict(zip(pairs.night_file, pairs.day_file))}
    d = d.sort_values("t", na_position="last")
    spot, counters = {}, {}
    for _, r in d.iterrows():
        if r.file in spot:
            continue
        z = r.zone
        counters[z] = counters.get(z, 0) + 1
        sid = f"{z}-{counters[z]:03d}"
        spot[r.file] = sid
        if r.file in partner:
            spot[partner[r.file]] = sid
    d["spot_id"] = d.file.map(spot)
    d["photo_name"] = d.spot_id + "_" + d.time_of_day

    out = Path(a.out)
    (out / "photos_raw").mkdir(parents=True, exist_ok=True)
    cols = ["file", "phone", "time", "lat", "lon", "compass", "brightness", "zone", "time_of_day", "spot_id", "flags"]
    d[cols].to_csv(out / "photo_meta.csv", index=False, lineterminator="\n")
    d[["file", "drive_id", "sha256", "spot_id", "photo_name"]].rename(columns={"file": "original_file"}) \
        .to_csv(out / "name_mapping.csv", index=False, lineterminator="\n")
    for _, r in d.iterrows():
        dst = out / "photos_raw" / r.file
        if dst.exists() or dst.is_symlink():
            dst.unlink()
        os.symlink(os.path.abspath(Path(a.orig) / f"{r.drive_id}.bin"), dst)
    with open(out / "photos_raw" / "photo_log.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["location_id", "zone", "time_of_day", "photographer", "phone", "filename", "notes"])
        for _, r in d.iterrows():
            w.writerow([r.spot_id, r.zone, r.time_of_day, a.photographer, r.phone, r.file, r["flags"]])
    print(f"{len(d)} photos, {d.spot_id.nunique()} spots, {len(pairs)} pairs, excluded {len(excl)}")
    print(d.groupby(["zone", "time_of_day"]).size().unstack(fill_value=0))


if __name__ == "__main__":
    main()
