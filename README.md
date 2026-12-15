# Do women and men read the same campus differently?

Predicting women's and men's **perceived safety** of NUST campus locations from photographs, with a group-conditional ordinal model.

CS 419 Deep Learning, semester project (DL-11), NUST SEECS. This repository is the **Part I interim submission**, dated 15 December 2026.

> **Preliminary.** Every number here comes from the five development zones. The test zone (Z4) was declared before any rating existed, and **no Z4 rating has been loaded, scored or plotted**. Its *embeddings* are read in one place only — the cross-split near-duplicate check — which yields no score.

---

## What this is

Perceived safety decides where people actually walk, and it is not the same for everyone. Existing datasets (Place Pulse and successors) are Western and East Asian street imagery rated for a **single pooled** safety score — which makes the group question unanswerable by construction.

So we built our own: **612 photographs of 594 campus locations**, day and night, rated 1–5 for perceived safety by **601 students (336 women, 265 men)** in a survey we ran ourselves — **35,976 ratings**, a median of 32 from women and 26 from men per image.

The model takes a frozen CLIP embedding through a shared trunk, then a **shared 5-way head plus a per-group residual head** initialised at zero, trained with a **squared earth-mover's distance** loss on the rating distribution and a penalty that pulls the group residuals toward each other (partial pooling). Splits are **zone-disjoint**, so no location and no near-identical view can straddle them.

## Headline preliminary results

**The group difference is real and sizeable.** Men rate the same place **+0.594 points higher** on the 1–5 scale (95% CI +0.567 to +0.622), and the gap is wider at night than by day (+0.087, CI +0.033 to +0.140). Our first hypothesis holds.

**But almost nothing about that gap is predictable per image.** Split-half reliability gives a noise ceiling of 0.96 for women's mean ratings and 0.93 for men's — yet only **0.31 for the women-minus-men gap**. Two halves of our own raters barely agree on which places have the bigger gap, so no model trained on these targets could do much better. The CLIP-based models predict it at zero or below; only the day/night baselines carry weak signal, and far under the ceiling. We report that rather than dressing it up.

**And the frozen CLIP features do not earn their place.** Within a held-out zone, a single binary day/night indicator ranks locations better (Spearman 0.66 for women) than the 512-dimensional CLIP model (0.48), and the day/night-mean baseline C0 beats the proposed model on MAE and EMD. We checked this was not a training bug by re-running the comparison as ridge regression — a different model class — and got the same answer. At 594 locations the features, not the head, are the binding constraint.

Full tables, intervals and figures: [`results/interim/results.md`](results/interim/results.md). The written discussion: [`reports/interim_report.pdf`](reports/interim_report.pdf).

## Reproducing

```bash
pip install -r requirements.txt
make test                 # 15 tests, ~1 minute
make reproduce-interim    # rebuilds results/interim from data/ alone, ~5 minutes
```

`make reproduce-interim` needs **no network, no Google Drive and no original photographs** — only the frozen embeddings, the anonymised ratings and the frozen splits in `data/`. `make embeddings` re-extracts the embeddings from the published images, and does need network access.

## Layout

| Path | What it holds |
|---|---|
| `DATASHEET.md` | how the dataset was collected, curated and annotated; what is deliberately not stored; limitations |
| `PREREGISTRATION.md` | the original pre-registration and amendments 1–4 |
| `DECISIONS.md` | every non-trivial decision, with the alternatives and the reason |
| `AI_USE.md` | disclosure of AI assistance, as required by the handout |
| `src/` | intake, zone assignment, survey parsing and exclusions, splits, losses, models, training harness, release builder, verification, figures |
| `tests/` | 15 tests, including the squared-EMD identity against a brute-force transport LP and a leakage spy for the sealed zone |
| `survey/` | the survey site as it was served (no images) |
| `data/` | public manifest, frozen splits + hash, anonymised ratings, per-image targets, frozen CLIP embeddings |
| `results/interim/` | all generated results, figures and per-seed checkpoints — see its own README |
| `reports/` | the interim report, source and PDF |

The 612 survey images live in the public survey repository, [`gbsds24seecs-ux/nust-safety-survey`](https://github.com/gbsds24seecs-ux/nust-safety-survey), and are also packaged as a Drive zip with the public manifest.

## The split is frozen, and you can check it

Test zone **Z4** was chosen on 12 December at 13:55 from zone counts alone, when no rating existed, and recorded in Amendment 3 before the survey went live at 15:05 that day. The machine-readable declaration was generated on 14 December at 12:19:36 PKT and uploaded to Drive at 12:20, so its timestamp is witnessed outside a repository we control.

`data/manifest_public.csv` hashes to exactly the value recorded in `data/splits.json`, so the declaration verifies against the published data:

```bash
python3 -c "import pandas as pd, json; from src import splits as S; \
print(S.manifest_hash(pd.read_csv('data/manifest_public.csv')), \
      json.load(open('data/splits.json'))['manifest_hash'])"
# a975fb2a612c719f a975fb2a612c719f
sha256sum -c data/splits.sha256
```

Dev-only mode is enforced in code rather than by discipline: the harness drops the test zone when it reads the manifest and asserts it never arrives, and a test replaces the data class with a spy that fails if a single test-zone image id is built or written during a development run.

## Authors

Team DL-11, BS Data Science 2024, NUST SEECS. Both authors can explain and modify any part of this work.
