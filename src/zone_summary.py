"""Zone-level summaries for the prototype's campus view (built after the single test run).

  python -m src.zone_summary --data data --dev results/final_dev --test results/final_test \
      --config C3 --out results/final_model/zone_summary.csv

Observed: mean of image-level mean ratings per zone and time of day (images with >= 10 ratings
in the group). Predicted: development zones use pooled out-of-fold predictions, the test zone
uses its single final-evaluation predictions. Only zone-level aggregates are written.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--dev", default="results/final_dev")
    ap.add_argument("--test", default="results/final_test")
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", default="results/final_model/zone_summary.csv")
    a = ap.parse_args(argv)
    import json
    man = pd.read_csv(Path(a.data) / "manifest_public.csv")
    tz = json.loads((Path(a.data) / "splits.json").read_text(encoding="utf-8"))["test_zone"]
    t = pd.read_csv(Path(a.data) / "targets.csv")
    pr = pd.concat([pd.read_csv(Path(a.dev) / "dev_oof_predictions.csv"),
                    pd.read_csv(Path(a.test) / "test_predictions.csv")])
    pr = pr[pr.config == a.config].pivot_table(index="image_id", columns="group", values="pred_mean")
    df = man.merge(t, on="image_id").merge(pr, left_on="image_id", right_index=True, how="left")
    rows = []
    for tod in ("all", "day", "night"):
        sub = df if tod == "all" else df[df.time_of_day == tod]
        for zn, g in sub.groupby("zone"):
            role = "test" if zn == tz else "dev"
            ow = g.mean_women.where(g.valid_women).mean()
            om = g.mean_men.where(g.valid_men).mean()
            both = g.valid_women & g.valid_men
            rows.append({"zone": zn, "role": role, "time_of_day": tod, "source": "observed", "n_images": len(g),
                         "women": ow, "men": om, "gap": (g.mean_men - g.mean_women)[both].mean()})
            rows.append({"zone": zn, "role": role, "time_of_day": tod, "source": "predicted", "n_images": len(g),
                         "women": g.women.mean(), "men": g.men.mean(), "gap": (g.men - g.women).mean()})
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).round(4).to_csv(out, index=False, lineterminator="\n")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
