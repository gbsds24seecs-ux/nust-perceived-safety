"""Build the submission folder and zip from the repository, with a privacy scan.

  python -m src.package_final --out ../submission

The zip has the repository's own layout, with every file in one place, so README.md, the report's
paths and all commands work the same in both. Only files tracked by git are packed. Left out: git
settings, this script, and the Markdown sources and figures of the two PDFs in reports/.
"""
import argparse
import re
import shutil
import subprocess
import zipfile
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
NAME = "520047_GulwarinaMuskaSaleem_504590_FatimaNisar_final"
PRIVATE_COLUMNS = {"gps_lat", "gps_lon", "lat", "lon", "latitude", "longitude", "capture_time", "datetime_original",
                   "original_filename", "filename", "salt", "id_salt", "email", "name", "ip", "user_agent"}
LEAVE_OUT = {".gitattributes", ".gitignore", "src/package_final.py"}
REPORT_PDFS = {"reports/final_report.pdf", "reports/slides.pdf"}      # the only files packed from reports/


def files_to_pack():
    tracked = subprocess.run(["git", "ls-files", "-z"], cwd=ROOT, check=True, capture_output=True).stdout
    names = [n for n in tracked.decode("utf-8").split("\0") if n]
    keep = [n for n in names if n not in LEAVE_OUT and (not n.startswith("reports/") or n in REPORT_PDFS)]
    missing = REPORT_PDFS - set(keep)
    if missing:
        raise SystemExit(f"not tracked by git: {sorted(missing)}")
    return keep


# Public campus landmarks (Google Places names and coordinates) that define the zones and are
# drawn on the prototype's map. They are places, not photo locations, so they are exempt.
PUBLIC_FILES = {"campus_landmarks.csv"}


def privacy_scan(folder: Path):
    problems = []
    for p in folder.rglob("*.csv"):
        if p.name in PUBLIC_FILES:
            continue
        cols = {c.lower() for c in pd.read_csv(p, nrows=0).columns}
        bad = cols & PRIVATE_COLUMNS
        if bad:
            problems.append(f"{p.relative_to(folder)}: private columns {sorted(bad)}")
    pat = re.compile(r"\b3[0-9]\.[0-9]{4,},\s*7[0-9]\.[0-9]{4,}\b")      # lat,lon pairs near Islamabad
    for p in folder.rglob("*"):
        if p.suffix in {".md", ".csv", ".json", ".txt", ".py"} and p.is_file() and p.name not in PUBLIC_FILES:
            if pat.search(p.read_text(encoding="utf-8", errors="ignore")):
                problems.append(f"{p.relative_to(folder)}: looks like a GPS coordinate")
    for p in folder.rglob("*"):
        if p.name.startswith(("name_mapping", "photo_meta", "sheet_export", "id_salt")):
            problems.append(f"{p.relative_to(folder)}: private file")
    return problems


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT.parent / "submission"))
    a = ap.parse_args(argv)
    out = Path(a.out) / NAME
    if out.exists():
        shutil.rmtree(out)
    for n in files_to_pack():
        (out / n).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / n, out / n)
    problems = privacy_scan(out)
    if problems:
        raise SystemExit("privacy scan failed:\n" + "\n".join(problems))
    z = Path(a.out) / f"{NAME}.zip"
    with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as zf:
        for p in sorted(out.rglob("*")):
            if p.is_file():
                zf.write(p, p.relative_to(out.parent))
    print(f"privacy scan passed; wrote {z} ({z.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
