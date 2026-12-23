"""Worst-50 failure review sheets (Part II, Amendment 5).

Selects the 50 development images with the largest out-of-fold error of the C3 reference
model and writes one blank tagging workbook per rater, so the two students can tag the
same images independently before reconciling.

  python -m src.failure_sheet --data data --preds results/final_dev/dev_oof_predictions.csv \
      --images ../nust-safety-survey/images --out results/final_dev/failure_review

Selection rule (fixed in Amendment 5 before any tag exists):
  error(image) = mean over the groups with valid targets of |predicted mean - observed mean|,
  using C3's pooled, seed-averaged leave-one-zone-out predictions. Ties broken by image id.
Only development zones are read: the sealed test zone is dropped when the manifest is read
and the script stops if a test-zone image reaches it.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.harness import load_data
from src.models import GROUPS

N_WORST = 50
CONFIG = "C3"

# Visual taxonomy, tagged by eye (1 = present, blank = absent). Rater disagreement is not
# tagged: it is computed from the rating distributions when the tags are analysed.
TAGS = [
    ("low_illumination", "Scene is dark or poorly lit"),
    ("harsh_backlighting", "Strong light source or glare against the camera"),
    ("occlusion", "Large objects block the view of the place"),
    ("visual_clutter", "Busy scene, many competing objects"),
    ("sparse_isolated", "Empty, isolated or deserted-looking setting"),
    ("ambiguous_context", "Hard to tell what kind of place this is"),
    ("camera_artefact_blur", "Blur, noise, odd framing or other camera problem"),
    ("cue_mismatch", "Visible cues point one way, raters judged the other way"),
]


def select_worst(data_dir: Path, preds_path: Path, n=N_WORST) -> pd.DataFrame:
    split = json.loads((data_dir / "splits.json").read_text(encoding="utf-8"))
    test_zone = split["test_zone"]
    d = load_data(data_dir, "clip", drop_zones=(test_zone,))
    assert test_zone not in set(d.zone), "test zone reached the failure review"

    p = pd.read_csv(preds_path)
    p = p[p.config == CONFIG]
    rows = []
    for i, img in enumerate(d.ids):
        rec = {"image_id": img, "zone": d.zone[i], "time_of_day": "night" if d.night[i] else "day"}
        errs = []
        for g in GROUPS:
            pm = p[(p.image_id == img) & (p.group == g)].pred_mean
            obs = d.mean[g][i] if d.valid[g][i] else np.nan
            pred = float(pm.iloc[0]) if len(pm) else np.nan
            rec[f"obs_{g}"], rec[f"pred_{g}"] = obs, pred
            if np.isfinite(obs) and np.isfinite(pred):
                errs.append(abs(pred - obs))
        rec["error"] = float(np.mean(errs)) if errs else np.nan
        rows.append(rec)
    df = pd.DataFrame(rows).dropna(subset=["error"])
    df = df.sort_values(["error", "image_id"], ascending=[False, True]).head(n).reset_index(drop=True)
    df.insert(0, "rank", np.arange(1, len(df) + 1))
    return df


def write_workbook(df: pd.DataFrame, images: Path, path: Path, rater: str):
    from openpyxl import Workbook
    from openpyxl.drawing.image import Image as XLImage
    from openpyxl.styles import Alignment, Font, PatternFill
    from PIL import Image

    wb = Workbook()
    ws = wb.active
    ws.title = "tags"
    head = ["rank", "image_id", "photo", "time_of_day", "women: observed", "women: predicted",
            "men: observed", "men: predicted", "model was"] + [t for t, _ in TAGS] + ["notes"]
    ws.append(head)
    for c in ws[1]:
        c.font = Font(bold=True)
        c.alignment = Alignment(wrap_text=True, vertical="top")
    thumbs = path.parent / "_thumbs"
    thumbs.mkdir(parents=True, exist_ok=True)
    for r, row in df.iterrows():
        er = r + 2
        bias = np.nanmean([row[f"pred_{g}"] - row[f"obs_{g}"] for g in GROUPS])
        ws.append([int(row["rank"]), row.image_id, "", row.time_of_day,
                   round(row.obs_women, 2), round(row.pred_women, 2),
                   round(row.obs_men, 2), round(row.pred_men, 2),
                   "too high" if bias > 0 else "too low"] + [None] * (len(TAGS) + 1))
        tp = thumbs / f"{row.image_id}.png"
        if not tp.exists():
            im = Image.open(images / f"{row.image_id}.jpg").convert("RGB")
            im.thumbnail((260, 200))
            im.save(tp)
        for c in ws[er]:
            c.alignment = Alignment(vertical="top", wrap_text=True)
        xi = XLImage(str(tp))
        ws.add_image(xi, f"C{er}")
        ws.row_dimensions[er].height = 155
    widths = {"A": 6, "B": 13, "C": 37, "D": 10}
    for col, w in widths.items():
        ws.column_dimensions[col].width = w
    for i in range(5, len(head) + 1):
        ws.column_dimensions[ws.cell(1, i).column_letter].width = 13
    fill = PatternFill("solid", fgColor="FFF7D6")
    for row in ws.iter_rows(min_row=2, min_col=10, max_col=len(head)):
        for c in row:
            c.fill = fill
    ws.freeze_panes = "C2"

    g = wb.create_sheet("how to tag")
    lines = [
        f"Rater: {rater}",
        "",
        "Tag every photo on your own. Do not look at the other person's sheet until both are finished.",
        "Put 1 in a yellow column when the description fits the photo. Leave it blank when it does not.",
        "A photo can have several tags or none. Use 'notes' for anything the tags miss.",
        "Ratings are mean perceived-safety ratings on a 1-5 scale; predictions are the C3 model's",
        "out-of-fold predictions (the model never trained on the photo's zone).",
        "",
        "Tags:",
    ] + [f"  {t}: {desc}" for t, desc in TAGS]
    for ln in lines:
        g.append([ln])
    g.column_dimensions["A"].width = 100
    wb.save(path)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--preds", default="results/final_dev/dev_oof_predictions.csv")
    ap.add_argument("--images", required=True)
    ap.add_argument("--out", default="results/final_dev/failure_review")
    ap.add_argument("--raters", nargs="+", default=["Fatima", "Gulwarina"])
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    df = select_worst(Path(a.data), Path(a.preds))
    df.to_csv(out / "worst50.csv", index=False, lineterminator="\n")
    for r in a.raters:
        write_workbook(df, Path(a.images), out / f"worst50_tags_{r}.xlsx", r)
    print(f"{len(df)} images, error {df.error.min():.3f}-{df.error.max():.3f}; zones {df.zone.value_counts().to_dict()}")


if __name__ == "__main__":
    main()
