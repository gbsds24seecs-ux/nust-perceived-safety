# CS 419 — Part I interim submission

**Team DL-11 · BS Data Science 2024, NUST SEECS · 15 December 2026**

Project: predicting women's and men's perceived safety of NUST campus locations from photographs.

---

## What to read, in order

| # | File | Why |
|---|---|---|
| 1 | `reports/interim_report.pdf` | the progress report (10 pages). Start here. |
| 2 | `DATASHEET.md` | how the dataset was made — the 20-mark item |
| 3 | `README.md` | what the project is, headline results, how to reproduce |
| 4 | `results/interim/results.md` | the generated result tables with intervals |
| 5 | `results/interim/verification.md` | eleven independent recomputations of the headline numbers |
| 6 | `DECISIONS.md` | every non-trivial decision, with alternatives and reasons |
| 7 | `PREREGISTRATION.md` | the pre-registration and amendments 1–4 |
| 8 | `src/losses.py`, `src/models.py`, `src/harness.py` | the loss, the model, the training and evaluation protocol |
| 9 | `AI_USE.md` | disclosure of AI assistance (handout §8) |

## Where each handout requirement is met

| Requirement (handout §4, Part I) | Where |
|---|---|
| Concise progress report | `reports/interim_report.pdf` |
| Curated dataset and documentation | `data/`, `DATASHEET.md` |
| Frozen evaluation splits | `data/splits.json`, `data/splits.sha256`, report §4 |
| Proposed architecture and loss function | report §5, `src/models.py`, `src/losses.py` |
| Baseline code | `src/`, `tests/`, `make test` |
| Preliminary results | `results/interim/`, report §6 |
| Planned ablations | report §7 |
| Configurations, results, checkpoints (§8) | `results/interim/report.json`, `results/interim/`, `results/interim/checkpoints/` (25 files) |
| AI assistance disclosed and verified (§8) | `AI_USE.md`, report §10, `results/interim/verification.md` |

## Reproducing

```bash
pip install -r requirements.txt
make test                 # 15 tests, about 1 minute
make reproduce-interim    # rebuilds results/interim from data/ alone, about 5 minutes
```

`make reproduce-interim` needs no network, no Google Drive and no original photographs.

## The 612 survey images

The images are **not** in this zip, to keep it small. They are published at
<https://github.com/gbsds24seecs-ux/nust-safety-survey> (folder `images/`, with `manifest.json`),
which is the same repository that served them to raters, and are also packaged as a Drive zip
alongside this submission.

## Headline findings, in three lines

1. **Men rate the same campus locations +0.594 points higher than women** (95% CI +0.567 to +0.622) on a 1–5 scale, and the gap is wider at night (+0.087, CI +0.033 to +0.140). H1 holds.
2. **The per-image gap is near the measurement floor.** Split-half reliability gives a noise ceiling of 0.96 for women's means and 0.93 for men's, but only **0.31 for the gap**. No model could do much better than that, and ours do not.
3. **Frozen CLIP does not earn its place at this sample size.** Within a held-out zone, a single day/night indicator ranks locations better (0.66) than the 512-d CLIP model (0.48), and the day/night-mean baseline beats the proposed model on MAE and EMD. We confirmed this is not a training bug by reproducing it with ridge regression.

## A note on honesty

The test zone (Z4) was declared on 12 December from zone counts alone, before any rating existed, and is sealed: no Z4 rating has been loaded, scored or plotted for this submission, and a test in the suite fails if one ever is. Where our own results are unflattering — CLIP underperforming a one-bit baseline, H2 failing half its criterion against A1 — the report says so. `PREREGISTRATION.md` Amendment 4 records every change made after the original pre-registration, including one deviation we could have left unmentioned.
