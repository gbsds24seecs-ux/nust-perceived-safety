---
title: "What do campus photographs add beyond time of day?"
subtitle: "Women's and men's perceived safety at NUST — CS 419 final presentation"
author: "Team DL-11 · Gulwarina Muska Saleem (520047) · Fatima Nisar (504590)"
date: "28–29 December 2026"
theme: metropolis
aspectratio: 169
fontsize: 10pt
---

# The problem

- Perceived safety decides where people walk; it is **not** crime or danger.
- Existing datasets give one pooled score per image, so "do women and men read a place differently?" cannot be asked.
- **Question:** what do photographs add to women's and men's rating distributions *beyond time of day*, and does a group-aware ordinal model use it better than simpler models on an **unseen zone**?

> We did not aim for high accuracy. We measured what the photographs add, and we can show how.

# Our data

- **612** photos of **594** campus locations, taken by us; 6 zones; 325 day / 287 night
- Survey: **601** raters (336 women, 265 men), **35,976** ratings, 30 day + 30 night each, never both photos of one place
- Zone **Z4 sealed**: chosen from counts before any rating existed; a failing test stops any dev run that reads it
- Noise ceiling: women 0.96, men 0.93, **gap only 0.31** — the per-photo gap is barely measurable

# Model: shared head + group residuals, ordinal loss

$$\mathrm{logits}^{(g)} = \underbrace{W_s h}_{\text{shared}} + \underbrace{W_g h}_{\text{group, starts at 0}},\qquad
\mathcal{L}=\sum_g \tfrac1K\sum_k (P_k-Q_k)^2 + \lambda\sum_g\lVert W_g\rVert^2$$

- Squared EMD on cumulative distributions: predicting 4 for a 5 costs less than predicting 1
- $\lambda$ = partial pooling on $W_g$ only: $\lambda\to\infty$ = shared head + per-group offset, $\lambda=0$ = free group heads on a shared trunk; LOZO picks 0.01
- Backbone frozen **as a control**, so A1–A3 each remove exactly one idea; A5 then unfreezes the last block

# Experiments: 4 configurations, 6 ablations, 1 fix

| | changes vs C3 |
|---|---|
| C0 / C1 / C2 | day/night mean · brightness · single score |
| A1 / A2 / A3 | no group · cross-entropy · independent nets |
| A4 / A5 / A6 | DINOv2 · fine-tune last block · augmentation |
| F1 | anchor on day/night, learn residual (adoption rule fixed in advance) |

Leave-one-zone-out, 5 seeds, paired location bootstrap; every Part II choice in a dated amendment **before** results.

# Results, honestly

![](figures/fig_models.png){height=72%}

C0 (four numbers) beats every image model on EMD, on development **and** on Z4.

# What replicated on the unseen zone

- **H1:** men rate the same places +0.59 higher; the gap widens at night (Z4: +0.20 [0.09, 0.31])
- C3 is significantly worse than C0 (Z4 EMD +0.07 women, +0.10 men)
- **Augmentation (A6) improves C3** on Z4: EMD −0.050 (women), −0.068 (men) — same direction as development
- Fine-tuning (A5) helps a little; F1 is a **null result**, so C3 stays the frozen final model
- Per-group noise ceilings are far above every model: the limit is the features, not the labels

# Failure analysis: why it fails

- Errors are **night-heavy** (MAE 0.54 vs 0.36) and shared with C0 (r = 0.59)
- **Reliance on global brightness:** darken a photo to 60 % → C3 drops 0.19–0.21 points, **daytime** photos 0.27; F1 halves this (−0.09/−0.10)
- **Within** day or night, image models rank barely above chance; DINOv2 does better at night (+0.23)
- **Daytime isolation (hypothesis):** empty, enclosed spots rated ~2 that the model rates ~4; tags do not confirm it
- Rater-centred ratings: the **night widening survives** (+0.09); the overall gap vanishes, as centring implies

# Worst-50 review and the fix

- Both of us tagged the 50 worst errors **independently**: lighting tags agree (kappa 0.51-0.78) and match image brightness (AUC 0.94); interpretive tags (isolation, cue mismatch) do **not** agree
- Tags tested as hypotheses on all development photos via measurable proxies (brightness, sharpness, edge density)
- F1 targeted the darkness pattern: failed its EMD rule but halved the darkening shift; **A6** reduced sensitivity to every perturbation and replicated on Z4

![](figures/fig_robustness.png){height=40%}

# Prototype demo

- Upload any photo + day/night → women's and men's distributions, expected ratings, gap with a reliability warning
- C3 reads only the pixels; the day/night choice shows the C0 baseline beside it (the stronger model on Z4)
- **Why?** occlusion map: hide each 32-px patch, show how the predicted rating moves (explains the model, not raters)
- **Unfamiliar-input flag** (5-NN distance, threshold from dev folds): 0/108 Z4 photos flagged, non-photos flagged
- 58 ms per photo on CPU; clear errors for bad files; zone-level map with minimum support, no locations
- Demo set fixed by rule: 10 random Z4 photos + 3 best + 3 worst; **you can pick any Z4 photo or upload a new one**

# Takeaways and limits

- Photographs add **little beyond time of day** at this scale; frozen CLIP mostly encodes darkness
- The group-aware ordinal design works within its family, but a day/night table is the honest bar
- Limits: one campus, convenience sample, no response times, camera/time confounding, Z4 is one zone
- Perceived safety ratings only — not a route or danger tool
