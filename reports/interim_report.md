---
title: "Do women and men read the same campus differently? A group-conditional ordinal model of perceived safety"
subtitle: "CS 419 Deep Learning — Part I, interim progress report"
author: "Team DL-11 · NUST SEECS, BSDS-2"
date: "15 December 2026"
geometry: margin=2.2cm
fontsize: 10pt
colorlinks: true
header-includes:
  - \sloppy
  - \setlength{\emergencystretch}{4em}
  - \hyphenpenalty=1000
---

> **Preliminary.** Every number in this report comes from the five development zones. The test zone (Z4) was declared before any rating existed. **No Z4 rating has been loaded, scored or plotted.** Z4 *embeddings* are read in exactly one place — the cross-split near-duplicate check in §4 — because that check cannot be made without them; it yields no score. All result files carry the PRELIMINARY marker.

> **Paths.** This report cites repository paths. In the submission zip they map as: `results/interim/` → `4_results/`, `data/` → `2_dataset/` (the frozen splits are also copied to `3_splits/`), and `src/`, `tests/`, `Makefile` → `code/`.

## 1. Problem and research question

Perceived safety decides where people actually walk. It is not the same thing as recorded crime, and it is not the same for everyone: the same underpass can read as fine to one student and as a place to avoid to another. Existing perceived-safety datasets — Place Pulse and its successors — are street-level imagery of large Western and East Asian cities, rated by an international crowd, and they collect **one pooled safety score per image**. That design makes the question we care about unanswerable by construction.

Our research question is therefore not "can a CNN score safety":

> **Does predicting separate rating distributions for women and men, with an ordinal loss, generalise to unseen campus zones better than a single pooled safety score — and is there a group difference worth modelling in the first place?**

Three pre-registered hypotheses follow:

- **H1** — women's ratings are lower than men's, with a larger gap at night.
- **H2** — the group-aware model beats the single-score model on a held-out zone.
- **H3** — the ordinal (squared EMD) loss helps beyond group conditioning alone.

The pre-registration states that if H1 shows no gap beyond noise, the premise fails and that is reported as a negative result. As it turns out H1 holds strongly, and the interesting negative results are elsewhere.

## 2. Dataset and curation

We collected and annotated the dataset ourselves. There is no public dataset of NUST campus imagery rated for perceived safety.

| | |
|---|---|
| Photographs | **612** |
| Distinct locations | 594 |
| Day / night | 325 / 287 |
| Locations with a matched day **and** night photograph | 18 |
| Zones | 6 (see the zone table in §2) |
| Manifest version / hash | `bd6187bb70f4` / `a975fb2a612c719f` |

About 1,070 files were gathered on the team's phones in December 2026 and reduced to 612. Exact duplicates were removed by file hash. **116** photographs were excluded by eye (indoor scenes, an identifiable person in frame, screenshots, edited duplicates, unusable no-GPS frames). On 12 December at about 15:30 we reviewed all 331 night photographs and removed **44** that were motion-blurred, out of focus or entirely black — many were shot through a car window. Dark but sharp photographs were deliberately kept: darkness is signal, blur is not. That removal is what produced the current manifest hash, and it happened before any rating was analysed.

Zones are assigned by nearest campus landmark with a 150 m fallback. **46 photographs carry no GPS** and were placed by eye; 91 more sit near a zone border. Day/night is assigned by capture time against sunset (17:05), with 17:05–17:35 counted as day and image brightness as a second check.

The images raters saw, and the images the model embeds, are the same pixels: 900 px long side, JPEG quality 70, all EXIF and GPS stripped, published in the public survey repository.

`DATASHEET.md` documents all of this in full, including what is deliberately never stored (GPS, capture times, original filenames, the pseudonym salt, the private manifest).

## 3. Survey and annotation quality

A static web page showed one photograph at a time on a 1–5 scale, writing a snapshot every 10 ratings so that a rater who drops out still contributes. The only personal attribute collected is gender. No names, emails, ages, departments, IP addresses, user agents or — by a decision taken on 12 December — response times.

Allocation is stratified within zone so that **every rater is given exactly 30 day and 30 night photographs** (598 of the 601 kept raters finished all 60; three stopped early, at 29, 29 and 38 ratings), and **no rater ever sees both photographs of the same location**, so a rater's own daytime impression cannot anchor their night rating for that spot.

**Exclusions actually applied** (604 raters in, **601 kept**):

| Rule | Dropped |
|---|---|
| R0 research team's own test rater | 1 |
| R2 failed both attention checks | 2 |
| R1 consent · R4 straight-lining · R5 fewer than 10 ratings | 0 each |

R0 is new in Amendment 4: we ran one rater through the live survey ourselves, on the previous manifest, and a member of the research team is not an independent respondent. Rules R3 (speeder) and R6 (slow single rating) are permanently inactive because response times are not recorded — a real loss of a quality check, reported rather than quietly dropped.

Final annotation set: **35,976 ratings from 601 raters — 336 women and 265 men.** Within the development zones the median image has 32.5 ratings from women and 26 from men, and **all 504 development images clear the pre-registered floor of 10 ratings per group**, so no image is dropped for thin coverage.

### The noise ceiling, and why it dominates this project

We split each group's raters at random into halves, correlate per-image means across halves, and apply the Spearman–Brown correction. The square root of that reliability is the highest correlation any model could achieve against our noisy observed means. 200 repetitions, development zones only:

| Target | Split-half reliability | **Noise ceiling** | 95% interval |
|---|---|---|---|
| Women's mean rating | 0.920 | **0.959** | 0.955 – 0.963 |
| Men's mean rating | 0.868 | **0.932** | 0.924 – 0.940 |
| All-rater mean | 0.929 | **0.964** | 0.960 – 0.968 |
| **Women − men gap** | **0.105** | **0.308** | 0.000 – 0.445 |

The per-group means are measured well. The **gap is not**. Two independent halves of our raters barely agree on which images have the larger gap, so no model trained on these targets can correlate above about 0.31 with observed gaps, and the interval reaches zero. This is a property of the measurement — with ~32 women and ~26 men per image, each mean carries enough sampling error that their small difference is dominated by it. We report this ceiling beside every gap metric rather than only beside the flattering ones.

Attention checks behaved sensibly: 3.1% failed the early check (median item 12), 5.3% the late one (median item 41), 2 raters failed both. Of the 47 who failed exactly one, 30 failed the later — leaning toward late-survey fatigue but not conclusive on its own (sign test *p* = 0.079).

## 4. Frozen splits and leakage safeguards

**The split unit is the zone, not the photograph.** A location's day and night photographs always travel together, and whole zones are held out, so neither the same place nor a near-identical view can straddle the split.

Z4 was chosen as the test zone on **12 December at 13:55**, from the zone report alone — counts, night share, brightness — when no survey rating existed, and recorded in Amendment 3 before the survey went live at 15:05 that day. The machine-readable declaration was generated on **14 December at 12:19:36 PKT** against manifest hash `a975fb2a612c719f`, before any rating in this release was parsed, and uploaded to Drive at 12:20 so its timestamp is witnessed outside a repository we control. `data/splits.sha256` is `99b903fe…8643b3e`; the file records `forced: false`.

Every later step rehashes the manifest and refuses to run if it differs from the declaration.

One point of order, stated plainly. The hash in the declaration, `a975fb2a612c719f`, is the manifest *after* the 44 blurry night photographs were removed on 12 December. That removal happened 25 minutes after the survey opened, so the hash recorded in the declaration postdates the survey's opening; the pre-survey hash was `ce416df3659f0957`. The pre-registration asked for a hash recorded before the survey opened, and on a strict reading this is a deviation from it. What it is not is a choice made with sight of results: the zone was fixed on 12 December from counts alone, and the 44 photographs were judged on sharpness, before any rating was analysed.

**Dev-only mode is enforced in code, not by discipline.** `src/harness.py --dev-only` drops the test zone's rows at the moment the manifest is read and asserts that no test-zone image reaches any data object. A test in the suite replaces the `Data` class with a spy that records the ids of every data object built during a run, and fails if a single test-zone id appears in any of them or in any written output. "We were careful" is not evidence; a failing test is.

The one deliberate exception is the last row of the table below. A near-duplicate check must compare the sealed zone's images against the development zones' or it checks nothing, so it reads Z4 *embeddings*. It reads no Z4 rating and produces no Z4 score.

Automated leakage checks, regenerated by `src.leakage_report` and recorded in the results directory as `leakage_checks.md`:

| Check | Result |
|---|---|
| No location in more than one split | PASS — 0 straddle |
| Image ids unique | PASS — 0 duplicates |
| Test zone not among development zones; folds cover them exactly | PASS |
| No test–development pair with embedding cosine > 0.985 | PASS — 0 pairs, max 0.957 |

A fifth check, that no two images share a file hash, runs during intake against the private manifest and passed with 0 shared hashes. It cannot run here because the published manifest carries no file hashes, by design (datasheet §8).

## 5. Architecture and loss

### 5.1 Why a distribution, and why an ordinal loss

The target for image *i* and group *g* is not a number but the **distribution** $q^{(g)}_i$ over the five ratings. Two places can share a mean of 3.0 — one because everyone said 3, another because half said 1 and half said 5 — and those are different places. Modelling the distribution keeps that difference.

Ratings 1–5 are **ordered**. Cross-entropy ignores order: if raters said 5, predicting 4 costs exactly what predicting 1 costs. The earth mover's distance does not. For distributions $p, q$ on the line $1..K$ with ground distance $|i-j|$, optimal transport must move mass monotonically, and the total work telescopes into the gap between the cumulative distributions:

$$\mathrm{EMD}(p,q)=\sum_{k=1}^{K}\bigl|P_k-Q_k\bigr|,\qquad P_k=\sum_{j\le k}p_j,\quad Q_k=\sum_{j\le k}q_j .$$

`tests/test_losses.py` checks this identity against a brute-force transport linear program, so the formula is verified rather than asserted. We train on the **squared** form

$$\mathcal{L}_{\mathrm{sqEMD}}(p,q)=\frac{1}{K}\sum_{k=1}^{K}\bigl(P_k-Q_k\bigr)^2 ,$$

(Hou, Yu & Samaras, 2016) because the absolute value is not differentiable at zero while the square is smooth there and trains more stably. Ablation **A2** replaces it with soft-label cross-entropy to test whether the ordinal structure earns its place.

### 5.2 The group residual and the partial-pooling penalty

The proposed model **C3** takes the frozen 512-d CLIP embedding $x_i$, standardised on the training fold, through one shared trunk $h_i=\mathrm{Dropout}(\mathrm{GELU}(W_t x_i))$ with 128 units, and then emits **one shared 5-way head plus one residual head per group**:

$$\mathrm{logits}^{(g)}_i = \underbrace{W_s h_i + b_s}_{\text{shared}} + \underbrace{W_g h_i + b_g}_{\text{group residual}},\qquad p^{(g)}_i=\mathrm{softmax}\bigl(\mathrm{logits}^{(g)}_i\bigr).$$

The residual heads are **initialised to exactly zero**, so training starts from the position that women and men agree, and the data has to push them apart. The objective adds a penalty on the residual weights only:

$$\mathcal{L}=\sum_{g\in\{\text{w},\text{m}\}} \mathcal{L}_{\mathrm{sqEMD}}\bigl(p^{(g)},q^{(g)}\bigr)\;+\;\lambda\sum_{g}\lVert W_g\rVert_F^2 .$$

This is **partial pooling**, and $\lambda$ is the dial:

- $\lambda \to \infty$ drives $W_g \to 0$: both groups collapse to one shared distribution — complete pooling, which is exactly baseline C2's assumption.
- $\lambda = 0$: the groups move apart freely — no pooling, which is ablation A3's assumption.
- In between, $\lambda$ sets how much evidence the model needs before it claims the groups differ. Equivalently it is a Gaussian prior $\mathcal{N}(0,\,1/2\lambda)$ on the group-difference parameters.

That is the right shape for this problem because the thing being tested *is* the size of the group difference, and because the two groups share most of what makes a place look safe. $\lambda$ is chosen by leave-one-zone-out on the development zones only; the chosen value was **0.01** for C3 (LOZO EMD 0.563 at 0.01, against 0.580 at $\lambda=0$).

Training: AdamW, lr 1e-3, weight decay 1e-4, 300 full-batch epochs, dropout 0.2, 5 seeds, predictions averaged over seeds. The head is small on purpose — there are only ~400 training images per fold.

### 5.4 Why this is not a standard transfer-learning application

The handout lists "standard transfer learning application" among the things that no longer qualify, and a frozen backbone with a small head can look like exactly that. It is worth stating plainly why this is a different kind of work.

**A standard transfer-learning application takes a pretrained backbone, fits a classifier head to a new label set, and reports accuracy.** Four things here are not that.

1. **The prediction target is not a label.** It is a *distribution over an ordinal scale, estimated separately for two groups*. The loss is squared EMD on cumulative distributions, derived in §5.1 from optimal transport on a line and **verified against a brute-force transport linear program in the test suite**, not imported from a library. Ablation A2 shows the ordinal structure earns its place.
2. **The architecture contribution is the partial-pooling group head**, not the backbone. A shared 5-way head plus a per-group residual initialised at exactly zero, with the penalty applied to the residual weights alone, makes λ a continuous dial between complete pooling (which *is* baseline C2) and no pooling (which *is* ablation A3). That is a prior placed directly on the quantity under investigation — the size of the group difference — and C2 and A3 are not rival models we happened to try, they are the two limits of our own design.
3. **The dataset is ours and the evaluation is adversarial to ourselves.** 612 photographs at 594 locations, 601 raters, 35,976 ratings, zone-disjoint splits, and a test zone declared from counts alone before any rating existed and sealed by a test that fails if it is read.
4. **The headline result is a measurement claim, not an accuracy claim.** We establish the noise ceiling *first* (§3) and report every model against it. That is what licenses the finding in §6.4 — that frozen CLIP loses to a one-bit day/night feature — as a statement about the features rather than a disappointing number.

**The backbone is frozen as a control, not as a convenience.** Freezing it is what makes A1, A2 and A3 clean tests of our three additions: remove group conditioning, remove the ordinal loss, remove parameter sharing, and the backbone is unchanged in each. Ablation **A5 then unfreezes the last block and asks the obvious follow-up question** — whether the ceiling in §6.4 belongs to CLIP or to 594 locations. Had we fine-tuned from the start, every comparison in §6.3 would have been confounded by how much the backbone moved.

### 5.3 Embeddings

CLIP ViT-B/32 (OpenAI weights via `open_clip`), L2-normalised, frozen. Non-square photographs are **padded to a square with the image's own mean colour** and then resized, never centre-cropped (pre-registered in Amendment 2): a centre crop of a portrait photograph throws away the top and bottom of the frame, which is often where the lighting and sky are, and black padding would make portrait images measurably darker when brightness is a baseline feature.

One implementation note worth recording. `open_clip` only *warns* when the plain `ViT-B-32` architecture is paired with the OpenAI weights, which were trained with QuickGELU; the embeddings are quietly degraded. We caught the warning and re-extracted with `ViT-B-32-quickgelu`. As a sanity check that the embeddings carry real signal, a zero-shot text probe ("a photo taken at night" vs "…during the day") separates our day and night images with **AUC 0.999** on the development zones (`results/interim/encoder_check.md`) — which also independently corroborates the day/night labels.

## 6. Baselines and preliminary results

Configurations: **C0** per-group mean by day/night · **C1** linear regression on brightness · **C2** CLIP → MLP → one shared score (MSE) · **C3** the proposed model · **A1** no group conditioning · **A2** cross-entropy instead of squared EMD · **A3** fully independent per-group networks.

Protocol: leave-one-zone-out over Z1, Z2, Z3, Z5, Z6; 5 seeds, seed-averaged; each development image predicted by a model that never trained on its zone; 2000 location-level bootstrap resamples; paired comparisons on the same resamples.

### 6.1 Read the within-zone column

| config | Spearman women | Spearman men | MAE women | MAE men | EMD women | gap MAE | gap Spearman |
|---|---|---|---|---|---|---|---|
| **C0** day/night mean | **0.662** | **0.617** | **0.388** | **0.420** | **0.469** | **0.247** | **0.190** |
| C1 brightness | 0.483 | 0.452 | 0.445 | 0.469 | — | 0.247 | 0.134 |
| C2 single score | 0.468 | 0.464 | 0.507 | 0.589 | — | 0.607 | n/a |
| **C3 proposed** | 0.476 | 0.436 | 0.450 | 0.477 | 0.545 | 0.283 | −0.014 |
| A1 no group conditioning | 0.477 | 0.463 | 0.505 | 0.569 | 0.596 | 0.607 | n/a |
| A2 cross-entropy | 0.475 | 0.444 | 0.452 | 0.485 | 0.559 | 0.270 | −0.019 |
| A3 independent heads | 0.498 | 0.434 | 0.451 | 0.496 | 0.551 | 0.334 | −0.050 |
| *noise ceiling* | *0.959* | *0.932* | — | — | — | — | *0.308* |

Mean over the five held-out zones. C2 and A1 give both groups the same score, so their predicted gap is identically zero and its rank correlation is undefined.

Pooling all held-out predictions into a single correlation instead raises Spearman for every configuration that reads the image (C3 0.641 [0.59, 0.68] for women, C1 0.666 [0.62, 0.71]) — but *lowers* it for C0 (0.662 within-zone against 0.619 pooled), which has only two distinct predictions and so gains nothing from the extra between-zone spread. We report the within-zone column as the headline because pooling adds easy between-zone variation that the final single-zone test will not contain. The pooled table with bootstrap intervals is in `results/interim/results.md`.

![Men rate the same campus locations higher than women, and the gap widens at night. Development zones only; 504 images, 601 raters.](../results/interim/fig1_h1_gap.png)

### 6.2 H1 holds, clearly

Across the 504 development images:

| | estimate | 95% CI |
|---|---|---|
| Overall gap (men − women) | **+0.594** | +0.567, +0.622 |
| Daytime gap | +0.554 | +0.515, +0.593 |
| Night-time gap | +0.641 | +0.603, +0.678 |
| **Night − day** | **+0.087** | **+0.033, +0.140** |

Men rate the same place about **0.59 points higher on a 1–5 scale**, and the gap is reliably wider at night. Figure 1 shows almost every image above the equality line. Excluding the 41 development images whose zone was assigned by eye changes nothing (gap +0.595, night − day +0.094; `results/interim/sensitivity.md`).

**H1 is supported.**

### 6.3 H2 and H3 are supported, but modestly

Paired differences on the pooled development set (C3 minus the comparison, 95% location bootstrap):

| comparison | question | gap MAE | EMD women | EMD men | Spearman women | Spearman men |
|---|---|---|---|---|---|---|
| C3 − C2 | group-aware vs single score | **−0.317** [−0.35, −0.28] | — | — | +0.010 [−0.01, +0.03] | −0.017 [−0.04, +0.00] |
| C3 − A1 | group conditioning, same loss | **−0.317** [−0.35, −0.28] | **−0.055** [−0.07, −0.04] | **−0.084** [−0.11, −0.06] | +0.004 [−0.01, +0.02] | **−0.019** [−0.035, −0.004] |
| C3 − A2 | squared EMD vs cross-entropy | +0.014 [+0.00, +0.02] | **−0.017** [−0.02, −0.01] | **−0.015** [−0.02, −0.01] | +0.002 [−0.01, +0.01] | −0.011 [−0.02, +0.00] |
| C3 − A3 | partial pooling vs independent heads | **−0.053** [−0.07, −0.04] | **−0.008** [−0.02, −0.00] | **−0.017** [−0.03, −0.01] | +0.003 [−0.01, +0.02] | +0.000 [−0.01, +0.01] |

**H2 is supported against C2 and fails one half of its own criterion against A1.** The pre-registered test was: gap error improves *and* neither group's Spearman is worse. Against C2 that holds — gap error −0.317 [−0.35, −0.28], and men's Spearman −0.017 [−0.037, +0.001] does not exclude zero. Against A1, the cleaner comparison because it holds the loss fixed and removes only the group conditioning, men's Spearman is **−0.019 [−0.035, −0.004]**, an interval entirely below zero. So conditioning on group buys a large gain in gap error and in distribution fit, at a small but real cost to how well men's ratings are ranked. We report that rather than quoting only the comparison that passes.

We also will not oversell the gap-error gain. C2 and A1 predict one score for both groups, so their gap error is simply the mean absolute observed gap (0.607); C3's advantage largely amounts to learning the constant offset of §6.2 rather than knowing which place has the bigger gap.

**H3** meets its criterion — squared EMD beats cross-entropy on EMD for both groups — but the effect is small, and A2 is slightly *better* on gap error. Within the model family the design choices are coherent: C3 beats A1 (group conditioning helps the distributions), A2 (the ordinal loss helps) and A3 (partial pooling beats independent heads) on EMD.

### 6.4 The honest negative: CLIP does not earn its place

C0 — a table of four numbers, the per-group mean by day and by night — is the best configuration on every metric in §6.1, and C3 is **significantly worse** than it on EMD (C3 − C0: +0.073 [+0.05, +0.09] women, +0.063 [+0.04, +0.08] men). No configuration gets near the per-group noise ceiling (Figure 2). On the gap, the pattern is worth stating precisely rather than sweepingly: **the CLIP-based models predict it at zero or below** (C3 −0.014 within-zone, A2 −0.019, A3 −0.050), while the two feature-free baselines carry weak but non-zero signal — C0 0.190 and C1 0.134 within-zone, and pooled, C1's interval excludes zero (0.119 [0.03, 0.20]). That is not mysterious: §6.2 showed the gap is wider at night, so a model that knows only whether it is dark captures part of it. All of these sit far below the 0.308 ceiling.

We did not take that at face value — it could mean C3 is mis-trained. So we re-ran the question with a different model class entirely: ridge regression with the penalty chosen by inner cross-validation, same LOZO protocol (`results/interim/feature_probe.md`):

| features | women within-zone | men within-zone |
|---|---|---|
| day/night indicator only (1 feature) | **0.662** | **0.617** |
| brightness only (1) | 0.483 | 0.452 |
| day/night + brightness (2) | 0.574 | 0.509 |
| CLIP embedding (512) | 0.504 | 0.478 |
| CLIP + day/night + brightness (514) | 0.497 | 0.474 |

Ridge-on-CLIP (0.504 for women, 0.478 for men) lands close to C3's own scores (0.476 and 0.436), so **C3 is not broken**. The finding is about the features: at this sample size a single binary "is it dark?" out-ranks a 512-dimensional CLIP embedding, and adding CLIP on top of day/night makes things *worse* — the signature of overfitting with ~400 training images per fold. Most of what CLIP contributes here, the model could have got from one bit.

![No configuration approaches the per-group noise ceiling, and only the day/night baselines carry any signal on the women-men gap. C2 and A1 give both groups one score, so their gap is zero by construction.](../results/interim/fig2_models_vs_ceiling.png)

### 6.5 Verification

Eleven checks were run against the released CSVs with plain numpy, without calling the function that produced the value, and with different random seeds for the stochastic ones: nine recomputed numbers (squared EMD, Spearman, the identity between predicted mean and predicted distribution, the noise ceiling, a bootstrap interval, both H1 quantities and the two exclusion counts) and two structural checks (no test-zone image in the predictions; the run is marked dev-only). **All eleven pass** (`results/interim/verification.md`), and the sealed zone is confirmed absent from every output file.

## 7. Planned ablations

| | what it removes | what a result would mean |
|---|---|---|
| **A1** | group conditioning (one head on the all-rater distribution) | if A1 matches C3, the group structure is not worth its parameters |
| **A2** | the ordinal loss (soft-label cross-entropy instead) | if A2 matches C3, order-awareness is decorative here |
| **A3** | parameter sharing (independent per-group networks) | if A3 beats C3, partial pooling is the wrong prior; if worse, the groups genuinely share structure |
| **A4** | CLIP, replaced by DINOv2 ViT-B/14 | separates "CLIP specifically" from "frozen features generally" |
| **A5** | frozen-ness: fine-tune the last block *(final)* | tests whether frozen features are the binding constraint — §6.4 makes this the most informative remaining ablation |
| **A6** | augmentation absent: flip, mild crop/zoom, small rotation *(final)* | tests whether the overfitting in §6.4 is fixable with more effective data |

A1–A3 are reported above. **A4 is deferred**: DINOv2 weights were not reachable from our environment at run time. It is not on the critical path — A1–A3 already satisfy the three-ablation requirement — and it is first in the cut order.

## 8. Risks and the plan to 28 December

**The main risk is that the headline finding is "frozen CLIP adds little".** That is a legitimate result, but a thin project if we stop there. The response is to make §6.4 the thing we investigate rather than the thing we concede.

| Risk | Response |
|---|---|
| CLIP features are the ceiling | **A5** (fine-tune the last block) and **A6** (augmentation) target exactly this. If A5 lifts within-zone Spearman materially above 0.66, the frozen features were the constraint; if not, the constraint is 594 locations. |
| The gap is unpredictable per image | Already established, with the ceiling to prove it is a measurement limit and not a modelling failure. The final will report the gap as an estimated **offset** with intervals, plus the ceiling, rather than claiming per-image gap prediction. |
| Day/night is a shortcut | Figure 2 and §6.4 suggest the models mostly learn darkness. The robustness run (perturbed copies: darker, brighter, blurred, JPEG-degraded) tests how much of each model's score survives brightness manipulation. |
| Small folds (Z2, Z3) distort tuning | Per-fold numbers are reported; the final re-checks $\lambda$ with the small folds down-weighted. |
| Test zone spent too early | It has not been touched. One evaluation, after every choice is fixed. |

Plan to 28 December: failure analysis (residuals by zone, day/night, brightness and group; worst-50 review against a fixed cause list; root causes tested with bootstrap intervals) → robustness and shortcut checks → A4, A5, A6 → one fix chosen from development-zone failures only → the single sealed-zone evaluation → unfamiliar-input flag and prototype.

## 9. Reproducibility and what is submitted

Repository: **<https://github.com/gbsds24seecs-ux/nust-perceived-safety>**, tagged `v0.1-interim` at the state submitted here. It is private; we will grant the instructor access on request.

`make test` runs 15 tests: allocation, losses against a brute-force transport LP, splits, ratings and exclusion rules including R0, models, harness, and the dev-only spy. `make reproduce-interim` rebuilds every reported number from the dataset alone, with no network. Configurations, per-seed checkpoints, frozen embeddings, the splits and their hash, the anonymised ratings and the per-image targets are all included; `DATASHEET.md` and `DECISIONS.md` record how the data was made and why each choice was taken.

## 10. Disclosure of AI assistance

An AI coding assistant helped us polish the prose of this report, write the survey's allocation logic, and build the code for the model configurations. We also used it to think through which designs suited this project, and to check results we found confusing — including catching the preprocessing error in §5.3, where the CLIP encoder had been paired with the wrong activation function, which we then corrected and re-ran.

We collected every photograph ourselves and judged them by eye during curation, designed and ran the survey, and recruited the raters. The research decisions recorded in `DECISIONS.md` are ours: the hypotheses, the choice of test zone, the exclusion rules, and what counts as a result. **No rating, measurement or result in this project was generated by a model** — every number comes from the photographs we collected and the human survey we ran.

Generated components were verified three ways: the 15-test suite, independent recomputation of the headline numbers with different seeds, and a full rebuild from `data/` alone. We are responsible for the correctness, originality and reproducibility of everything submitted; `AI_USE.md` gives the detail.
