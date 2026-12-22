# Do women and men read the same campus differently?

What campus photographs add to women's and men's **perceived-safety ratings** of NUST locations beyond time of day, studied with a group-conditional ordinal model.

CS 419 Deep Learning, semester project (DL-11), NUST SEECS. This repository is the **Part II final submission** (tag `v1.0-final`). The Part I interim is tagged `v0.1-interim`.

---

## What this is

We took **612 photographs of 594 campus locations** by day and night and ran our own survey: **601 students (336 women, 265 men), 35,976 ratings** on a 1–5 scale. The proposed model (C3) takes a frozen CLIP embedding through a shared trunk, then a **shared 5-way head plus a zero-initialised residual head per group**, trained with a **squared earth-mover's distance** on the rating distribution and a penalty on the group residuals (partial pooling). Splits are zone-disjoint, and zone **Z4 was sealed** until a single final evaluation.

## Headline results

- **Men rate the same places about 0.59 points higher, and the gap widens at night.** This holds on the development zones and again on the unseen zone Z4 (night minus day +0.20 [0.09, 0.31]). Centring each rater on their own mean removes the overall gap but not the night widening.
- **A four-number day/night baseline (C0) beats every image model** on development zones, and has the best point estimates on Z4. C3 is significantly worse than C0 on EMD on Z4; the best image model, A6, is not significantly worse there (men's interval touches zero).
- **Why:** the models mostly read darkness. Darkening a photo lowers C3's prediction by about 0.2 points (0.27 for daytime photos), and within day or within night the image models rank photos barely above chance. Daytime failures are empty, isolated spots that raters find unsafe.
- **What helped:** training-only augmentation (A6) lowered EMD against C3 on development and **again on Z4** (−0.050 women, −0.068 men), and made the model less sensitive to every perturbation. Fine-tuning the last CLIP block (A5) helped a little. The pre-declared fix F1 missed its adoption rule, so C3 stays the frozen final model. An exploratory check after the freeze showed why: 300 training epochs over-train every head; with the length chosen on held-out zones, F1 matches C0 but does not beat it (`results/final_dev/epochs_check/`).
- **The per-photo gap is near the measurement floor** (noise ceiling 0.31 development, 0.41 Z4).

Full write-up: [`reports/final_report.md`](reports/final_report.md) (PDF alongside). Tables: [`results/final_dev/results.md`](results/final_dev/results.md), [`results/final_test/results.md`](results/final_test/results.md). Failure analysis: [`results/final_dev/failure/failure_analysis.md`](results/final_dev/failure/failure_analysis.md).

## Running

Python 3.12 or newer (tested on 3.13; the pinned packages do not install on 3.11 or older).

```bash
python -m pip install -r requirements.txt
make test                              # 33 tests, under a minute
python -m app.app                      # prototype at http://127.0.0.1:7860
make verify                            # recomputes 68 headline numbers from the saved predictions
make reproduce-final                   # rebuilds every final number into rebuild/ (about 1 hour on 4 CPU cores)
make reproduce-interim                 # rebuilds the Part I numbers
```

**Windows** has no `make`: run `python -m pytest -q tests` for the tests and `python -m src.verify_final` for the verification; the other targets are plain `python -m src...` commands listed in the `Makefile`. In the git repository (not the submission zip), `git config core.hooksPath .githooks` enables the commit-identity hook.

The prototype downloads the CLIP weights (about 605 MB) from Hugging Face on first start, before the page opens, and then works offline; if the download stalls, set `HF_HUB_DISABLE_XET=1`. The 15 rule-chosen demo photos ship in `app/examples/` and appear as clickable examples. `make reproduce-final` writes to a new `rebuild/` folder, so the shipped results and the freeze record are never overwritten, and it skips A5 unless the token cache exists. It rebuilds everything from `data/` except two steps that need the public survey images (clone https://github.com/gbsds24seecs-ux/nust-safety-survey next to this folder): A5 needs a CLIP token cache built once by `make part2-embeddings`, and the failure analysis measures image properties from the images when they are present (otherwise it reuses the shipped `image_properties.csv`).

## Layout

| Path | What it holds |
|---|---|
| `DATASHEET.md` | how the dataset was collected, curated and annotated; what is not released; limitations |
| `PREREGISTRATION.md` | pre-registration and Amendments 1–5 (5 written before any Part II result) |
| `DECISIONS.md` | every non-trivial decision with alternatives and reasons |
| `AI_USE.md` | disclosure of AI assistance |
| `src/` | data pipeline, splits, losses, models (C0–C3, A1–A6, F1), harness, failure and robustness analysis, learning curves, verification |
| `app/` | the Gradio prototype |
| `tests/` | 33 tests, including the EMD identity against a transport LP, the sealed-zone spy, F1 starting at C0, and prototype checks |
| `data/` | public manifest, frozen splits + hash, anonymised ratings, targets, embeddings |
| `results/final_dev/` | development-zone results, failure analysis, learning curves, sensitivity, checkpoints |
| `results/final_model/` | the frozen final model bundle, its hash record, zone summaries, demo set, latency |
| `results/final_test/` | the single Z4 evaluation and the final verification |
| `results/interim/` | Part I results, unchanged |
| `reports/` | final report, slides, figures, interim report |

The 612 survey images are in the public repository [`gbsds24seecs-ux/nust-safety-survey`](https://github.com/gbsds24seecs-ux/nust-safety-survey).

## The split is frozen, and you can check it

Z4 was chosen on 12 December from zone counts alone, before any rating existed, and declared in a file uploaded to Drive on 14 December. The final model was frozen and its hash saved to Drive on 20 December at 12:15 UTC, before the single Z4 run.

```bash
(cd data && sha256sum -c splits.sha256)
python -m src.verify_final      # 68 independent checks, including that nothing changed after the freeze
```

## Authors

Team DL-11, BS Data Science 2024, NUST SEECS: Gulwarina Muska Saleem (520047) and Fatima Nisar (504590). Both authors can explain and modify any part of this work.
