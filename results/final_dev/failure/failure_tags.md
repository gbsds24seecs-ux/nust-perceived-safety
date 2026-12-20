# Worst-50 failure tags

Two independent tagging passes (Fatima, Gulwarina) over the 50 development images with the largest C3 error. A tag counts as present when both raters marked it; the 'either' column shows the looser count.

| tag | Fatima | Gulwarina | both | either | raw agreement | Cohen's kappa |
|---|---|---|---|---|---|---|
| low_illumination | 34 | 21 | 21 | 34 | 0.74 | 0.51 |
| harsh_backlighting | 4 | 6 | 4 | 6 | 0.96 | 0.78 |
| camera_artefact_blur | 9 | 7 | 3 | 13 | 0.80 | 0.26 |
| visual_clutter | 3 | 8 | 2 | 9 | 0.86 | 0.30 |
| sparse_isolated | 17 | 13 | 1 | 29 | 0.44 | -0.32 |
| occlusion | 5 | 1 | 0 | 6 | 0.88 | -0.03 |
| ambiguous_context | 1 | 12 | 0 | 13 | 0.74 | -0.04 |
| cue_mismatch | 0 | 14 | 0 | 14 | 0.72 | 0.00 |

Mean kappa over tags: 0.18. Disagreements listed in tag_disagreements.csv (93 cells).

## What each tag looks like

| tag | n | night share | model too high | mean error |
|---|---|---|---|---|
| low_illumination | 21 | 1.00 | 0.52 | 1.28 |
| harsh_backlighting | 4 | 1.00 | 0.75 | 1.16 |
| visual_clutter | 2 | 0.00 | 1.00 | 1.18 |
| sparse_isolated | 1 | 1.00 | 1.00 | 1.23 |
| camera_artefact_blur | 3 | 1.00 | 0.67 | 1.30 |

## Do the image measurements match the human tags?

AUC of the measurement for separating tagged from untagged worst-50 images (0.5 = no better than chance).

| tag | measurement | n tagged | AUC | p (Mann-Whitney) |
|---|---|---|---|---|
| low_illumination | luminance | 21 | 0.94 | 0.000 |
| harsh_backlighting | saturated_frac | 4 | 0.60 | 0.496 |
| camera_artefact_blur | sharpness | 3 | 0.94 | 0.005 |
| visual_clutter | edge_density | 2 | 0.94 | 0.026 |

