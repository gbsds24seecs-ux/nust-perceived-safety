"""Worst-50 tag agreement, reconciliation and proxy validation (Amendment 5 item 6).

  python -m src.failure_tags --review results/final_dev/failure_review \
      --sheets Fatima=<path.xlsx> Gulwarina=<path.xlsx> \
      --props results/final_dev/failure/image_properties.csv --out results/final_dev/failure

Agreement: Cohen's kappa per tag between the two independent sheets.
Reconciled tag: present when both raters marked it; every disagreement is listed in
tag_disagreements.csv for the reconciliation discussion, and the counts are reported both ways
(both raters, either rater) so the reader can see how much the choice matters.
Proxy validation: for tags with a measurable image property, how well the property separates
tagged from untagged worst-50 images (AUC). A proxy that matches the human tags can then be
tested on all development images (src.failure_analysis section 3).
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu

from src.failure_sheet import TAGS

TAG_NAMES = [t for t, _ in TAGS]
PROXY = {"low_illumination": ("luminance", -1), "harsh_backlighting": ("saturated_frac", 1),
         "camera_artefact_blur": ("sharpness", -1), "visual_clutter": ("edge_density", 1)}


def kappa(a, b):
    a, b = np.asarray(a, int), np.asarray(b, int)
    po = (a == b).mean()
    pe = a.mean() * b.mean() + (1 - a.mean()) * (1 - b.mean())
    return float((po - pe) / (1 - pe)) if pe < 1 else float("nan")


def read_sheet(path):
    x = pd.read_excel(path, sheet_name="tags")
    for t in TAG_NAMES:
        x[t] = pd.to_numeric(x[t], errors="coerce").fillna(0).clip(0, 1).astype(int)
    return x.set_index("image_id")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--review", default="results/final_dev/failure_review")
    ap.add_argument("--sheets", nargs=2, required=True, help="NAME=path.xlsx NAME=path.xlsx")
    ap.add_argument("--props", default="results/final_dev/failure/image_properties.csv")
    ap.add_argument("--out", default="results/final_dev/failure")
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    worst = pd.read_csv(Path(a.review) / "worst50.csv").set_index("image_id")
    (n1, p1), (n2, p2) = [s.split("=", 1) for s in a.sheets]
    s1, s2 = read_sheet(p1).loc[worst.index], read_sheet(p2).loc[worst.index]

    rows, dis = [], []
    for t in TAG_NAMES:
        both, either = s1[t] & s2[t], s1[t] | s2[t]
        rows.append({"tag": t, f"n_{n1}": int(s1[t].sum()), f"n_{n2}": int(s2[t].sum()),
                     "n_both": int(both.sum()), "n_either": int(either.sum()),
                     "agreement": float((s1[t] == s2[t]).mean()), "kappa": kappa(s1[t], s2[t])})
        for i in worst.index[s1[t] != s2[t]]:
            dis.append({"image_id": i, "rank": int(worst.loc[i, "rank"]), "tag": t, n1: int(s1.loc[i, t]), n2: int(s2.loc[i, t])})
    ag = pd.DataFrame(rows)
    ag.to_csv(out / "tag_agreement.csv", index=False, lineterminator="\n")
    pd.DataFrame(dis).to_csv(out / "tag_disagreements.csv", index=False, lineterminator="\n")

    rec = worst.copy()
    for t in TAG_NAMES:
        rec[t] = (s1[t] & s2[t]).astype(int)
    rec.to_csv(out / "worst50_reconciled.csv", lineterminator="\n")

    md = ["# Worst-50 failure tags", "",
          f"Two independent tagging passes ({n1}, {n2}) over the 50 development images with the largest C3 error. "
          "A tag counts as present when both raters marked it; the 'either' column shows the looser count.", "",
          "| tag | " + n1 + " | " + n2 + " | both | either | raw agreement | Cohen's kappa |", "|---|---|---|---|---|---|---|"]
    for _, r in ag.sort_values("n_both", ascending=False).iterrows():
        md.append(f"| {r.tag} | {r[f'n_{n1}']} | {r[f'n_{n2}']} | {r.n_both} | {r.n_either} | {r.agreement:.2f} | {r.kappa:.2f} |")
    md += ["", f"Mean kappa over tags: {np.nanmean(ag.kappa):.2f}. Disagreements listed in tag_disagreements.csv ({len(dis)} cells).", ""]

    # direction and time of day by tag
    bias = np.nanmean(np.stack([rec[f"pred_{g}"] - rec[f"obs_{g}"] for g in ("women", "men")]), 0)
    rec["bias"] = bias
    md += ["## What each tag looks like", "", "| tag | n | night share | model too high | mean error |", "|---|---|---|---|---|"]
    for t in TAG_NAMES:
        sub = rec[rec[t] == 1]
        if len(sub):
            md.append(f"| {t} | {len(sub)} | {(sub.time_of_day == 'night').mean():.2f} | {(sub.bias > 0).mean():.2f} | {sub.error.mean():.2f} |")
    md.append("")

    # proxy validation
    if Path(a.props).exists():
        props = pd.read_csv(a.props).set_index("image_id").loc[worst.index]
        md += ["## Do the image measurements match the human tags?", "",
               "AUC of the measurement for separating tagged from untagged worst-50 images (0.5 = no better than chance).", "",
               "| tag | measurement | n tagged | AUC | p (Mann-Whitney) |", "|---|---|---|---|---|"]
        for t, (col, sign) in PROXY.items():
            y = rec[t].values.astype(bool)
            if 0 < y.sum() < len(y):
                v = sign * props[col].values
                u, p = mannwhitneyu(v[y], v[~y], alternative="two-sided")
                md.append(f"| {t} | {col} | {int(y.sum())} | {u / (y.sum() * (~y).sum()):.2f} | {p:.3f} |")
            else:
                md.append(f"| {t} | {col} | {int(y.sum())} | n/a | n/a |")
        md.append("")
    (out / "failure_tags.md").write_text(encoding="utf-8", newline="\n", data="\n".join(md) + "\n")
    print(f"wrote {out / 'failure_tags.md'}")


if __name__ == "__main__":
    main()
