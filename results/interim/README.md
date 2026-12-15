# results/interim — PRELIMINARY

Produced **15 December 2026** from the closed survey: **601 usable raters (336 women, 265 men), 35,976 ratings, 612 photographs**, of which the **504 development images** are used here. The test zone **Z4 is sealed**: it was not loaded, scored or plotted for any file in this directory.

Everything here is rebuilt by one command from `data/` alone, with no network and no access to the original photographs:

```bash
make reproduce-interim
```

which runs, in order:

```bash
python3 -m src.harness       --data data --configs C0 C1 C2 C3 A1 A2 A3 \
                             --out results/interim --boot 2000 --dev-only
python3 -m src.figures       --data data --results results/interim --out results/interim
python3 -m src.sensitivity   --data data --results results/interim --out results/interim/sensitivity.md
python3 -m src.feature_probe --data data --out results/interim/feature_probe.md
python3 -m src.verify        --data data --results results/interim --out results/interim/verification.md
```

Runtime is about 5 minutes on two CPU cores. Seeds 0–4; 2000 location-level bootstrap resamples.

## What each file is

| File | Contents |
|---|---|
| `results.md` | the generated results tables: pooled metrics with bootstrap intervals, paired comparisons, per-fold numbers, H1 |
| `report.json` | the same numbers machine-readable, plus the tuning trace, the chosen λ, the noise ceiling and the run configuration |
| `dev_metrics.csv` | one row per configuration × metric, with point estimate and 95% interval |
| `dev_oof_predictions.csv` | out-of-fold prediction per image, group and configuration |
| `lozo_metrics.csv` | per-fold (per held-out zone) metrics — the honest within-zone view |
| `verification.md` | eleven headline numbers recomputed independently, with different seeds |
| `feature_probe.md` | ridge diagnostic: does CLIP add anything beyond day/night? |
| `sensitivity.md` | headline numbers with and without the estimated-zone photographs |
| `ratings_report.json` | exclusion counts, coverage per image and group, the noise ceiling |
| `fig1_h1_gap.png` | Figure 1 — the women/men gap, day vs night |
| `fig2_models_vs_ceiling.png` | Figure 2 — every configuration against the noise ceiling |
| `checkpoints/` | the proposed model's weights: C3 for each of 5 development folds × 5 seeds (25 files) |

## How to read the numbers

**Use the per-fold (within held-out zone) column as the headline.** Pooling every held-out prediction into one correlation inflates Spearman for every configuration, because telling zones apart is easy; the final single-zone evaluation will not contain that easy variation. Both views are reported in `results.md`.

These figures are **tuned-on**: λ was chosen by leave-one-zone-out over the same development zones, so they are optimistic relative to the sealed test zone, which is evaluated exactly once for the final submission.

The noise ceiling is a Monte-Carlo estimate from 200 seeded split-half draws; a different draw moves it by about ±0.01.
