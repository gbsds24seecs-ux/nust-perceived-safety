"""Example photos for the slides: one well-matched day/night pair and one daytime failure.

  python -m src.slide_figures --images ../nust-safety-survey/images --out reports/figures/fig_examples.png

Numbers are the survey means and C3's development out-of-fold predictions (both photos are in
development zones), read from the shipped results.
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from PIL import Image  # noqa: E402

PAIR = {"day": "0defcc1a3a", "night": "fd4ffd7a2e"}     # spot 15 in the app (Z5)
FAILURE = "c079d820ae"                                  # a worst daytime error, Z5


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path("reports/figures/fig_examples.png"))
    a = ap.parse_args(argv)
    t = pd.read_csv("data/targets.csv").set_index("image_id")
    p = pd.concat([pd.read_csv("results/final_dev/dev_oof_predictions.csv"),
                   pd.read_csv("results/final_test/test_predictions.csv")])
    p = p[p.config == "C3"].pivot_table(index="image_id", columns="group", values="pred_mean")
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6))
    items = [(PAIR["day"], "Same spot, day"), (PAIR["night"], "Same spot, night"), (FAILURE, "Daytime failure")]
    for ax, (i, title) in zip(axes, items):
        im = Image.open(a.images / f"{i}.jpg").convert("RGB")
        ax.imshow(im); ax.axis("off")
        ax.set_title(f"{title}\nsurvey W {t.loc[i, 'mean_women']:.2f} · M {t.loc[i, 'mean_men']:.2f}   "
                     f"C3 W {p.loc[i, 'women']:.2f} · M {p.loc[i, 'men']:.2f}", fontsize=10)
    fig.tight_layout()
    fig.savefig(a.out, dpi=150)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
