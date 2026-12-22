"""Follow-up comparisons on the saved Z4 predictions (no retraining, no new test run).

  python -m src.z4_followup --out results/final_test/followup_comparisons.md

After the single test-zone run, nothing was changed. This script only reads the saved
predictions (results/final_test/test_predictions.csv) and adds paired intervals that the
original run did not print: the best image models (A6, A5) against the day/night table C0.
Same location bootstrap as src/harness.py (2000 resamples, seed 0).
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.harness import load_data, location_bootstrap, ci, metrics
from src.models import Pred, GROUPS

PAIRS = [("A6", "C0"), ("A5", "C0"), ("C3", "C0")]


def saved_pred(tp, config, ids):
    t = tp[tp.config == config]
    mean, dist = {}, {}
    for g in GROUPS:
        x = t[t.group == g].set_index("image_id").loc[ids]
        mean[g] = x.pred_mean.values
        dist[g] = x[[f"pred_p{k}" for k in range(1, 6)]].values
    return Pred(mean, dist)


def run(data_dir: Path, preds: Path, out: Path, n_boot=2000):
    d = load_data(data_dir, "clip")
    d = d.subset(np.where(d.zone == "Z4")[0])
    tp = pd.read_csv(preds)
    ps = {c: saved_pred(tp, c, d.ids) for c in sorted({c for p in PAIRS for c in p})}
    bs = location_bootstrap(ps, d, n=n_boot, seed=0)
    md = ["# Z4 follow-up comparisons (from the saved predictions; exploratory)", "",
          "Paired location bootstrap, 2000 resamples. Positive EMD difference = the first model is worse.", "",
          "| comparison | EMD women | EMD men |", "|---|---|---|"]
    for a, b in PAIRS:
        cells = []
        for g in GROUPS:
            pt = metrics(ps[a], d)[f"emd_{g}"] - metrics(ps[b], d)[f"emd_{g}"]
            lo, hi = ci(bs[a][f"emd_{g}"] - bs[b][f"emd_{g}"])
            cells.append(f"{pt:+.3f} [{lo:+.3f}, {hi:+.3f}]")
        md.append(f"| {a} - {b} | " + " | ".join(cells) + " |")
    out.write_text(encoding="utf-8", newline="\n", data="\n".join(md) + "\n")
    print("\n".join(md))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=Path("data"))
    ap.add_argument("--preds", type=Path, default=Path("results/final_test/test_predictions.csv"))
    ap.add_argument("--out", type=Path, default=Path("results/final_test/followup_comparisons.md"))
    a = ap.parse_args(argv)
    run(a.data, a.preds, a.out)


if __name__ == "__main__":
    main()
