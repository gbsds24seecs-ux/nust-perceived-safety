"""Demonstration set chosen by the rule fixed in Amendment 5 item 11 (after the single Z4 run).

  python -m src.demo_selection --data data --test results/final_test --config C3 --out results/final_model/demo_set.csv

10 Z4 photos drawn at random (seed 20261220), 5 day and 5 night, plus the 3 best and 3 worst
Z4 predictions of the final model by mean absolute error over groups. Also reports how often
the unfamiliar-input flag fires on Z4 (it was set on development folds only).
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--test", default="results/final_test")
    ap.add_argument("--config", default="C3")
    ap.add_argument("--bundle", default="results/final_model")
    ap.add_argument("--out", default="results/final_model/demo_set.csv")
    a = ap.parse_args(argv)
    man = pd.read_csv(Path(a.data) / "manifest_public.csv")
    tz = json.loads((Path(a.data) / "splits.json").read_text(encoding="utf-8"))["test_zone"]
    t = pd.read_csv(Path(a.data) / "targets.csv")
    p = pd.read_csv(Path(a.test) / "test_predictions.csv")
    p = p[p.config == a.config].pivot_table(index="image_id", columns="group", values="pred_mean")
    z = man[man.zone == tz].merge(t[["image_id", "mean_women", "mean_men"]], on="image_id").merge(p, left_on="image_id", right_index=True)
    z["abs_error"] = ((z.women - z.mean_women).abs() + (z.men - z.mean_men).abs()) / 2
    rng = np.random.default_rng(20261220)
    pick = []
    for tod in ("day", "night"):
        ids = z[z.time_of_day == tod].image_id.sort_values().values
        pick += [(i, f"random {tod}") for i in rng.choice(ids, 5, replace=False)]
    srt = z.sort_values(["abs_error", "image_id"])
    pick += [(i, "best") for i in srt.image_id.head(3)] + [(i, "worst") for i in srt.image_id.tail(3)]
    out = pd.DataFrame(pick, columns=["image_id", "reason"]).merge(
        z[["image_id", "time_of_day", "mean_women", "women", "mean_men", "men", "abs_error"]], on="image_id")
    out.columns = ["image_id", "reason", "time_of_day", "observed_women", "predicted_women", "observed_men", "predicted_men", "abs_error"]
    out.round(3).to_csv(a.out, index=False, lineterminator="\n")
    # unfamiliar flag on Z4 embeddings (inputs only)
    b_unf = json.loads((Path(a.bundle) / "unfamiliar.json").read_text(encoding="utf-8"))
    import torch
    b = torch.load(Path(a.bundle) / "bundle.pt", weights_only=False)
    e = np.load(Path(a.data) / "embeddings" / "emb_clip_b32.npz", allow_pickle=True)
    pos = {k: i for i, k in enumerate(e["ids"])}
    X = e["X"][[pos[i] for i in z.image_id]]
    X = X / np.linalg.norm(X, axis=1, keepdims=True)
    dist = 1 - np.sort(X @ b["train_embeddings"].T, 1)[:, -b_unf["k"]:].mean(1)
    flag = {"z4_images": int(len(dist)), "flagged": int((dist > b_unf["threshold"]).sum()),
            "flag_rate": float((dist > b_unf["threshold"]).mean()), "threshold": b_unf["threshold"],
            "median_distance": float(np.median(dist))}
    Path(a.out).with_name("unfamiliar_on_Z4.json").write_text(encoding="utf-8", newline="\n", data=json.dumps(flag, indent=1))
    print(out.round(2).to_string()); print(flag)


if __name__ == "__main__":
    main()
