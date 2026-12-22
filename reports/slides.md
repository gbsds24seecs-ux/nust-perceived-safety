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
- Place Pulse-style datasets give one pooled score per image; SPECS (2025) shows perception differs by gender and other demographics
- Our angle: one Pakistani campus, day **and** night, a separate rating distribution for women and for men
- **Question:** what do photographs add to women's and men's rating distributions *beyond time of day*, and does a group-aware ordinal model use it better than simpler models on an **unseen zone** (a held-out group of campus locations)?

\vspace{0.6em}

**We did not aim for high accuracy. We measured what the photographs add, and we can show how.**

# Our data

- **612** photos of **594** campus locations, taken by us; 6 zones; 325 day / 287 night
- Example: the same spot by day and at night, and a daytime failure (next slide)
- Survey: **601** raters (336 women, 265 men), **35,976** ratings, 30 day + 30 night each, never both photos of one place
- Zone **Z4 sealed**: chosen from counts before any rating existed; a failing test stops any dev run that reads it
- Noise ceiling: women 0.96, men 0.93, **gap only 0.31** — the per-photo gap is barely measurable

# Same spot, day and night · a failure

![](figures/fig_examples.png){width=100%}

- Each rater saw only one photo of a spot. Night lowers women's rating by 0.8 here, men's by 1.4
- Right: an empty, tree-covered daytime spot women rated 2.00; C3 predicted 3.48 (development, out-of-fold)

# Model: shared head + group residuals, ordinal loss

$$\mathrm{logits}^{(g)} = \underbrace{W_s h}_{\text{shared}} + \underbrace{W_g h}_{\text{group, starts at 0}},\qquad
\mathcal{L}=\sum_g \tfrac1K\sum_k (P_k-Q_k)^2 + \lambda\sum_g\lVert W_g\rVert^2$$

- Squared EMD on cumulative distributions: predicting 4 for a 5 costs less than predicting 1
- $\lambda$ = partial pooling on $W_g$ only: $\lambda\to\infty$ = shared head + per-group offset, $\lambda=0$ = free group heads on a shared trunk; LOZO picks 0.01
- Backbone frozen **as a control**, so A1–A3 each test one design change ($\lambda$ retuned per model); A5 then unfreezes the last block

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

C0 (four numbers) has the best EMD on development and on Z4; on Z4 the best image model (A6) is not significantly worse.

# What replicated on the unseen zone

- **H1:** men rate the same places +0.59 higher; the gap widens at night (Z4: +0.20 [0.09, 0.31])
- C3 is significantly worse than C0 (Z4 EMD +0.07 women, +0.10 men)
- **Augmentation (A6) improves C3** on Z4: EMD −0.050 (women), −0.068 (men) — same direction as development
- **H2 holds on Z4** (gap error −0.32 vs C2 and A1, no ranking loss); H3 holds for men
- Fine-tuning (A5) helps a little; F1 missed its adoption rule, so C3 stays the frozen final model
- Per-group noise ceilings are far above every model: the limit is not the labels

# Failure analysis: why it fails

- Errors are **night-heavy** (MAE 0.54 vs 0.36) and shared with C0 (r = 0.59)
- **Reliance on global brightness:** darken a photo to 60 % → C3 drops 0.19–0.21 points, **daytime** photos 0.27 (a quarter of the way to night); F1 halves this
- **Within** day or night, image models rank barely above chance; DINOv2 does better at night (+0.23)
- **Daytime isolation (hypothesis):** empty, enclosed spots women rate about 2 (men about 3) that the model rates 3.5–4; tags do not confirm it
- Among night photos, the darkest quarter is **not** harder: darkness explains day vs night errors, not which night photos fail
- Rater-centred ratings: the **night widening survives** (+0.09); the overall gap vanishes, as centring implies

# Worst-50 review and the fix

- Both of us tagged the 50 worst errors **independently**: lighting tags agree (kappa 0.51-0.78) and match image brightness (AUC 0.94); interpretive tags (isolation, cue mismatch) do **not** agree
- Tags tested as hypotheses on all development photos via measurable proxies (brightness, sharpness, edge density)
- F1 targeted the darkness pattern: failed its EMD rule but halved the darkening shift; **A6** reduced sensitivity to every perturbation and replicated on Z4

![](figures/fig_robustness.png){height=40%}

# Checks after the freeze (exploratory, development zones)

- **Training length:** 300 epochs over-train every head. Length chosen on held-out zones: F1 **matches** C0 (−0.004, interval crosses 0), C3 improves but stays worse than C0. Conclusion unchanged, but F1 failed mainly through over-training
- **Image audit of all 612:** 2 indoor, 46 portrait photos with black side bars, 72 low-sharpness night photos; removing them changes no conclusion
- **Zones** are groups of landmark neighbourhoods that touch: Z4 tests unseen *locations* on the same campus
- C3 stays frozen; Z4 was not re-run

# Prototype demo

- **Rate a photo:** women's and men's predicted ratings, the day/night baseline beside them, and the survey result for survey photos
- **Why?** occlusion map + measured scene cues (explains the model, not raters)
- **Demo photos** (Z4, fixed rule) beside survey ratings · **Same place, day and night** (18 pairs)
- **Edit the photo:** brightness, contrast, colour, warmth, blur → how the model reacts
- **Campus map:** zone averages over OpenStreetMap, no photo locations
- Phone photos turned upright · unfamiliar-input flag · blank images refused · 58 ms per photo on CPU

# The prototype

![](figures/fig_app.png){height=80%}

# Takeaways and limits

- Photographs add **little beyond time of day** at this scale; frozen CLIP mostly encodes darkness, and long training made it worse
- The group-aware ordinal design works within its family, but a day/night table is the honest bar
- Limits: one campus, convenience sample, no response times, camera/time confounding, Z4 is one zone, no early stopping
- Perceived safety ratings only — not a route or danger tool
