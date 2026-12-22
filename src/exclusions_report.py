"""Build the published exclusions-and-coverage report (replaces the private all-zone one).

The private pipeline writes a ratings report covering all six zones, including the sealed
test zone. That file must not be published beside the interim results: its coverage figures
and its split-half reliability are computed over rating values from the test zone, which the
interim submission is not allowed to look at.

This script writes the published version instead:

* rater-level exclusion counts, carried over verbatim from the exclusion step. These are
  properties of raters, not of any zone, and cannot be recomputed from the published
  ratings file (which contains only the ratings that survived). They are recorded here as
  an input to the submission, with their scope stated.
* image coverage and split-half reliability recomputed over the DEVELOPMENT ZONES ONLY.

  python -m src.exclusions_report --data data --results results/interim \
      --out results/interim/exclusions.json
"""
import argparse
import json
from pathlib import Path

import pandas as pd

from src import ratings as RT
from src.io_paths import MANIFEST, RATINGS, find

# Recorded by `python -m src.ratings` on the private survey export, 2026-12-14.
# Rater-level, so independent of any zone.
RATER_LEVEL = {
    "raters_in": 604,
    "raters_kept": 601,
    "excluded_by_rule": {"R0_research_test_rater": 1, "R2_attention": 2},
    "ratings_dropped_R6_over_60s": 0,
    "ratings_dropped_off_manifest": 0,
    "photo_ratings_kept": 35976,
    "kept_by_gender": {"woman": 336, "man": 265},
    "share_women_of_kept": 0.559,
}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--results", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    d = Path(a.data)

    man = pd.read_csv(find(d, *MANIFEST))
    sp = json.loads((d / "splits.json").read_text(encoding="utf-8"))
    dev_ids = set(man.image_id[man.zone.isin(sp["dev_zones"])])
    long = pd.read_csv(find(d, *RATINGS))
    if "rater_id" not in long.columns:
        long = long.rename(columns={"rater": "rater_id"})
    dev = long[long.image_id.isin(dev_ids)]

    t = RT.image_targets(dev, sorted(dev_ids))
    out = dict(RATER_LEVEL)
    out["rater_level_scope"] = "all raters, all zones (rater-level rules are zone-independent)"
    out["image_level_scope"] = (f"development zones only ({', '.join(sp['dev_zones'])}); the test "
                                f"zone {sp['test_zone']} is sealed and none of its ratings are read here")
    out["images_dev"] = len(dev_ids)
    out["ratings_dev"] = int(len(dev))
    for g in ("women", "men", "all"):
        out[f"images_valid_{g}"] = int(t[f"valid_{g}"].sum())
    out["min_ratings_per_image"] = {g: int(t[f"n_{g}"].min()) for g in ("women", "men", "all")}
    out["median_ratings_per_image"] = {g: float(t[f"n_{g}"].median()) for g in ("women", "men", "all")}
    out["max_ratings_per_image"] = {g: int(t[f"n_{g}"].max()) for g in ("women", "men", "all")}
    out["noise_ceiling"] = RT.noise_ceiling(dev, reps=200)

    Path(a.out).write_text(encoding="utf-8", newline="\n", data=json.dumps(out, indent=1) + "\n")
    print(f"wrote {a.out}")
    print(f"  dev images {out['images_dev']}, dev ratings {out['ratings_dev']}")
    for g in ("women", "men", "all", "gap"):
        v = out["noise_ceiling"][g]
        print(f"  ceiling {g:6s} {v['spearman_ceiling']:.3f} [{v['lo']:.3f}, {v['hi']:.3f}]")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
