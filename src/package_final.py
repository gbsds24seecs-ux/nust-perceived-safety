"""Build the Part II submission folder and zip, with a privacy scan.

  python -m src.package_final --out ../submission

Layout mirrors the interim zip so a reader finds everything in the same place:
  START_HERE.md, 1_report/, 2_dataset/, 3_splits/, 4_results/, 5_project_record/, 6_prototype/, code/
Inside code/ the repository is copied whole (minus .git), so `make test` and `make reproduce-final`
run from code/ exactly as from the repository root.
"""
import argparse
import re
import shutil
import zipfile
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
NAME = "520047_GulwarinaMuskaSaleem_504590_FatimaNisar_final"
PRIVATE_COLUMNS = {"gps_lat", "gps_lon", "lat", "lon", "latitude", "longitude", "capture_time", "datetime_original",
                   "original_filename", "filename", "salt", "id_salt", "email", "name", "ip", "user_agent"}
SKIP_DIRS = {".git", ".githooks", "__pycache__", ".pytest_cache", "venv", ".venv", "_thumbs"}
SKIP_FILES = {"clip_b32_tokens_pre_last.npz"}
LIGHT_SKIP = {"dev_oof_predictions.csv", "test_predictions.csv", "residuals_C3.csv", "image_properties.csv"}


def copytree(src: Path, dst: Path, light=False):
    """light=True leaves out large machine files (checkpoints, bundles, per-image predictions),
    which stay in code/results/ so the reader-facing folders remain small."""
    for p in src.rglob("*"):
        if any(part in SKIP_DIRS for part in p.relative_to(src).parts) or p.name in SKIP_FILES:
            continue
        if light and ("checkpoints" in p.parts or p.suffix in {".pt", ".npz"} or p.name in LIGHT_SKIP):
            continue
        q = dst / p.relative_to(src)
        if p.is_dir():
            q.mkdir(parents=True, exist_ok=True)
        else:
            q.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(p, q)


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
    out.mkdir(parents=True)
    copytree(ROOT, out / "code")
    r = ROOT
    m = {
        "1_report": ["reports/final_report.pdf", "reports/final_report.md", "reports/slides.pdf"],
        "2_dataset": ["DATASHEET.md", "data/manifest_public.csv", "data/ratings_long.csv", "data/targets.csv",
                      "data/splits.json", "data/splits.sha256"],
        "3_splits": ["data/splits.json", "data/splits.sha256", "results/interim/leakage_checks.md"],
        "5_project_record": ["PREREGISTRATION.md", "DECISIONS.md", "AI_USE.md"],
    }
    for folder, files in m.items():
        (out / folder).mkdir()
        for f in files:
            if (r / f).exists():
                shutil.copy2(r / f, out / folder / Path(f).name)
    (out / "2_dataset" / "EMBEDDINGS.md").write_text(encoding="utf-8", newline="\n", data=
        "The frozen embeddings (CLIP, DINOv2, augmented and robustness copies) are in `code/data/embeddings/`, "
        "where the code reads them. They are not duplicated here to keep the submission small.\n")
    copytree(r / "results", out / "4_results", light=True)
    (out / "4_results" / "FULL_FILES.md").write_text(encoding="utf-8", newline="\n", data=
        "Per-image predictions, checkpoints and the frozen model bundle are in `code/results/` "
        "(same sub-folders), where the code and the prototype read them.\n")
    (out / "6_prototype").mkdir()
    copytree(r / "app", out / "6_prototype" / "app")
    (out / "6_prototype" / "README.md").write_text(encoding="utf-8", newline="\n", data=
        "# Prototype\n\nRun it from `code/` (it needs the repository's `src/`, `data/` and `results/final_model/`). "
        "Python 3.12 or newer. Full step-by-step instructions, including Windows, are in `code/app/USER_GUIDE.md` "
        "(also shown in the app's *How to use* tab).\n\n"
        "Linux / macOS:\n\n```bash\ncd code\npython -m venv venv && . venv/bin/activate\n"
        "python -m pip install -r requirements.txt\npython -m app.app   # http://127.0.0.1:7860\n```\n\n"
        "Windows (Command Prompt; use a short folder path, e.g. C:\\Users\\you\\ssenv, for the venv):\n\n```\ncd code\n"
        "python -m venv C:\\Users\\you\\ssenv\nC:\\Users\\you\\ssenv\\Scripts\\activate\n"
        "python -m pip install -r requirements.txt\npython -m app.app\n```\n\n"
        "The CLIP weights (about 605 MB) download from Hugging Face on first start, before the page opens; after that "
        "it runs offline. If the download stalls, set `HF_HUB_DISABLE_XET=1` first.\n\n"
        "Six tabs: **Rate a photo** (women's and men's predicted distributions from C3, the C0 day/night baseline, "
        "the survey result for survey photos, an unfamiliar-input flag; *Why?* draws an occlusion map and measured "
        "scene cues), **Demo photos** (the rule-chosen test-zone photos beside their survey ratings), **Same place, "
        "day and night** (18 matched pairs, nearby views of the same spot), **Edit the photo** (brightness, contrast, "
        "colour, warmth, blur), **Campus map** (zone-level observed and predicted means over an offline OpenStreetMap "
        "map) and **How to use**. Test photos: the published survey images at "
        "https://github.com/gbsds24seecs-ux/nust-safety-survey/tree/main/images (`<image_id>.jpg`). "
        "The demo set chosen by rule is `4_results/final_model/demo_set.csv`; latency is in "
        "`4_results/final_model/latency.json`.\n")
    shutil.copy2(r / "SUBMISSION.md", out / "START_HERE.md")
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
