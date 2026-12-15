# Do women and men read the same campus differently?

Predicting women's and men's **perceived safety** of NUST campus locations from
photographs, with a group-conditional ordinal model.

CS 419 Deep Learning, semester project (DL-11), NUST SEECS.

## The question

Perceived safety decides where people actually walk, and it is not the same for
everyone. Existing datasets (Place Pulse and its successors) are Western and East
Asian street imagery rated for a *single pooled* safety score, which makes the
group question unanswerable by construction. So we are building our own: campus
photographs, day and night, rated 1-5 separately by women and by men.

Three hypotheses:

- **H1** women's ratings are lower than men's, with a larger gap at night
- **H2** a group-aware model beats a single pooled score on a held-out zone
- **H3** an ordinal loss helps beyond group conditioning alone

## Approach

Frozen CLIP embeddings, a shared trunk, then a shared 5-way head plus a per-group
residual head, trained with a squared earth-mover's distance loss on the rating
distribution and a partial-pooling penalty on the group residuals. Splits are
zone-disjoint, and the test zone is declared before any rating is collected.

## Layout

```
DATASHEET.md        how the dataset was collected, curated and annotated
PREREGISTRATION.md  the pre-registration and its amendments
DECISIONS.md        every non-trivial decision and why
src/                pipeline, losses, models, training harness
tests/              the test suite
survey/             the survey site as served
data/               public manifest, frozen splits, ratings, embeddings
results/            generated results
reports/            the written report
```

## Status

Work in progress. Results and reproduction instructions are added as they are
produced.
