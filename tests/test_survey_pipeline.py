"""End-to-end check: placeholders -> intake -> simulated sheet -> parser.
Run: python -m pytest -q tests/test_survey_pipeline.py
"""
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent


def run(*args):
    subprocess.run([sys.executable, "-m", *args], cwd=ROOT, check=True, capture_output=True, text=True)


def test_full_chain(tmp_path):
    raw, priv, site = tmp_path / "raw", tmp_path / "priv", tmp_path / "site"
    site.mkdir()
    run("src.make_placeholders", "--out", str(raw), "--per-zone", "4")
    run("src.intake", "--photos", str(raw), "--private-out", str(priv), "--site", str(site))

    man = json.loads((site / "manifest.json").read_text(encoding="utf-8"))
    priv_man = pd.read_csv(priv / "manifest.csv")
    assert man["n_images"] == len(priv_man) == len(list((site / "images").glob("*.jpg")))
    # public manifest carries no original filenames or location names
    pub = json.dumps(man)
    assert "IMG_" not in pub and "L001" not in pub
    # served images have no metadata (GPS stripped)
    for p in list((site / "images").glob("*.jpg"))[:5]:
        assert len(Image.open(p).getexif()) == 0
    # each location keeps one zone, pairs share a location code
    assert priv_man.groupby("location_id")["zone"].nunique().max() == 1
    assert priv_man.groupby("location_id")["loc_code"].nunique().max() == 1

    sheet = tmp_path / "sheet.csv"
    run("src.simulate_responses", "--manifest", str(site / "manifest.json"), "--private", str(priv / "manifest.csv"),
        "--raters", "50", "--per-rater", "60", "--out", str(sheet))
    out = tmp_path / "parsed"
    run("src.parse_responses", "--csv", str(sheet), "--mode", "test", "--out", str(out))
    r = pd.read_csv(out / "ratings.csv")
    assert "Timestamp" not in r.columns
    assert r["rating"].between(1, 5).all()
    assert set(r["image_id"]) - {"AC1", "AC2"} <= set(priv_man["image_id"])
    # never two photos of the same location for one rater
    m = r[r.is_attention_check == 0].merge(priv_man[["image_id", "location_id"]], on="image_id")
    assert not m.duplicated(["rater_id", "location_id"]).any()

    run("src.parse_responses", "--csv", str(sheet), "--mode", "live", "--out", str(tmp_path / "live"))
    assert len(pd.read_csv(tmp_path / "live" / "ratings.csv")) == 0  # test data never leaks into live
