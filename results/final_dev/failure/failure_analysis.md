# Failure, robustness and calibration analysis - development zones only

Test zone Z4 is not read. Every prediction is a pooled, seed-averaged out-of-fold prediction (each image predicted by a model that never trained on its zone). Intervals are 95% location bootstrap.

## 1. Ranking within day and within night (exploratory in origin, Amendment 5 item 5)

C0 is omitted: it predicts one value per time of day, so it cannot rank images within a time of day.

| config | group | day | night | day, zone-demeaned | night, zone-demeaned |
|---|---|---|---|---|---|
| C1 | women | +0.16 [+0.05, +0.28] | +0.10 [-0.03, +0.23] | +0.17 [+0.05, +0.28] | +0.16 [+0.03, +0.28] |
| C1 | men | +0.13 [+0.01, +0.24] | +0.07 [-0.07, +0.20] | +0.12 [+0.01, +0.24] | +0.11 [-0.02, +0.24] |
| C2 | women | -0.01 [-0.14, +0.11] | +0.08 [-0.06, +0.21] | -0.01 [-0.13, +0.11] | +0.09 [-0.05, +0.22] |
| C2 | men | +0.04 [-0.09, +0.15] | +0.11 [-0.02, +0.23] | +0.03 [-0.09, +0.14] | +0.11 [-0.02, +0.23] |
| C3 | women | +0.07 [-0.06, +0.19] | +0.08 [-0.06, +0.21] | +0.07 [-0.04, +0.20] | +0.09 [-0.05, +0.22] |
| C3 | men | -0.03 [-0.15, +0.09] | +0.12 [-0.01, +0.25] | -0.03 [-0.15, +0.09] | +0.12 [-0.01, +0.24] |
| A1 | women | +0.03 [-0.10, +0.16] | +0.08 [-0.06, +0.21] | +0.03 [-0.09, +0.15] | +0.08 [-0.05, +0.21] |
| A1 | men | +0.06 [-0.06, +0.17] | +0.11 [-0.02, +0.23] | +0.06 [-0.05, +0.17] | +0.11 [-0.02, +0.23] |
| A2 | women | +0.05 [-0.07, +0.18] | +0.08 [-0.05, +0.21] | +0.07 [-0.06, +0.19] | +0.09 [-0.04, +0.22] |
| A2 | men | +0.02 [-0.10, +0.14] | +0.12 [-0.01, +0.24] | +0.01 [-0.10, +0.12] | +0.12 [-0.01, +0.24] |
| A3 | women | +0.06 [-0.06, +0.19] | +0.10 [-0.04, +0.23] | +0.07 [-0.05, +0.19] | +0.11 [-0.02, +0.24] |
| A3 | men | -0.00 [-0.12, +0.11] | +0.09 [-0.04, +0.21] | -0.02 [-0.13, +0.10] | +0.07 [-0.06, +0.20] |
| A4 | women | +0.10 [-0.02, +0.22] | +0.23 [+0.11, +0.36] | +0.14 [+0.03, +0.25] | +0.23 [+0.10, +0.35] |
| A4 | men | +0.08 [-0.05, +0.20] | +0.22 [+0.09, +0.35] | +0.08 [-0.05, +0.20] | +0.21 [+0.07, +0.34] |
| A5 | women | +0.05 [-0.08, +0.18] | +0.08 [-0.06, +0.20] | +0.08 [-0.04, +0.20] | +0.09 [-0.04, +0.22] |
| A5 | men | -0.05 [-0.17, +0.08] | +0.11 [-0.01, +0.24] | -0.06 [-0.18, +0.06] | +0.11 [-0.02, +0.23] |
| A6 | women | +0.10 [-0.02, +0.22] | +0.10 [-0.03, +0.23] | +0.13 [+0.01, +0.24] | +0.12 [-0.01, +0.25] |
| A6 | men | +0.03 [-0.09, +0.15] | +0.11 [-0.02, +0.24] | +0.03 [-0.09, +0.15] | +0.09 [-0.03, +0.22] |
| F1 | women | +0.03 [-0.10, +0.16] | +0.08 [-0.07, +0.21] | +0.05 [-0.08, +0.17] | +0.09 [-0.05, +0.21] |
| F1 | men | -0.01 [-0.13, +0.11] | +0.09 [-0.03, +0.21] | -0.02 [-0.14, +0.09] | +0.08 [-0.04, +0.20] |

Residual test: Spearman between prediction and rating after removing the zone x day/night mean from both.

- C2: women +0.05 [-0.04, +0.14]; men +0.07 [-0.02, +0.17]
- C3: women +0.09 [-0.00, +0.18]; men +0.06 [-0.03, +0.15]
- A4: women +0.19 [+0.10, +0.28]; men +0.14 [+0.05, +0.24]
- A5: women +0.09 [-0.00, +0.18]; men +0.04 [-0.05, +0.14]
- A6: women +0.14 [+0.05, +0.22]; men +0.07 [-0.02, +0.16]
- F1: women +0.07 [-0.02, +0.16]; men +0.04 [-0.05, +0.13]

## 2. Where C3 errs (mean absolute error of the predicted mean rating, averaged over groups)

**By zone**

| zone | n | MAE [95% CI] | women | men |
|---|---|---|---|---|
| Z1 | 199 | 0.439 [0.398, 0.482] | 0.428 | 0.450 |
| Z2 | 28 | 0.397 [0.295, 0.506] | 0.372 | 0.422 |
| Z3 | 24 | 0.578 [0.411, 0.756] | 0.570 | 0.587 |
| Z5 | 152 | 0.399 [0.350, 0.457] | 0.406 | 0.391 |
| Z6 | 101 | 0.505 [0.441, 0.576] | 0.473 | 0.538 |

**By time of day**

| time_of_day | n | MAE [95% CI] | women | men |
|---|---|---|---|---|
| day | 275 | 0.363 [0.330, 0.396] | 0.381 | 0.345 |
| night | 229 | 0.542 [0.496, 0.592] | 0.498 | 0.586 |

**By brightness quartile**

| brightness_quartile | n | MAE [95% CI] | women | men |
|---|---|---|---|---|
| Q1 darkest | 126 | 0.521 [0.456, 0.588] | 0.487 | 0.555 |
| Q2 | 126 | 0.522 [0.461, 0.582] | 0.490 | 0.554 |
| Q3 | 126 | 0.418 [0.354, 0.475] | 0.423 | 0.413 |
| Q4 brightest | 126 | 0.316 [0.276, 0.356] | 0.335 | 0.297 |

**By portrait**

| portrait | n | MAE [95% CI] | women | men |
|---|---|---|---|---|
| 0.0 | 500.0 | 0.446 [0.415, 0.474] | 0.435 | 0.456 |
| 1.0 | 4.0 | 0.286 [0.134, 0.491] | 0.275 | 0.296 |

**By zone estimated**

| zone_estimated | n | MAE [95% CI] | women | men |
|---|---|---|---|---|
| 0.0 | 463.0 | 0.442 [0.409, 0.475] | 0.432 | 0.453 |
| 1.0 | 41.0 | 0.469 [0.365, 0.577] | 0.461 | 0.477 |

**By disagreement quartile**

| disagreement_quartile | n | MAE [95% CI] | women | men |
|---|---|---|---|---|
| Q1 most agreement | 126 | 0.489 [0.430, 0.549] | 0.477 | 0.501 |
| Q2 | 126 | 0.492 [0.434, 0.551] | 0.474 | 0.510 |
| Q3 | 126 | 0.421 [0.366, 0.478] | 0.427 | 0.415 |
| Q4 most disagreement | 126 | 0.376 [0.325, 0.436] | 0.358 | 0.393 |

Error correlation between C3 and C0 across images (Spearman): 0.59

## 3. Measurable image properties behind the failure tags

Each tag that has a measurable proxy is tested on all development images: MAE of the flagged quartile minus the rest. Testing within day and within night separately checks the proxy is not just darkness.

| tag | proxy | scope | n flagged | MAE difference [95% CI] |
|---|---|---|---|---|
| low_illumination | luminance (low quartile) | all | 126 | +0.102 [+0.027, +0.175] |
| low_illumination | luminance (low quartile) | day | 69 | +0.088 [+0.007, +0.176] |
| low_illumination | luminance (low quartile) | night | 58 | -0.042 [-0.152, +0.065] |
| harsh_backlighting | saturated_frac (high quartile) | all | 126 | -0.095 [-0.161, -0.027] |
| harsh_backlighting | saturated_frac (high quartile) | day | 69 | +0.007 [-0.074, +0.093] |
| harsh_backlighting | saturated_frac (high quartile) | night | 62 | +0.033 [-0.073, +0.159] |
| camera_artefact_blur | sharpness (low quartile) | all | 126 | +0.065 [-0.002, +0.132] |
| camera_artefact_blur | sharpness (low quartile) | day | 69 | -0.018 [-0.091, +0.054] |
| camera_artefact_blur | sharpness (low quartile) | night | 58 | -0.103 [-0.203, +0.001] |
| visual_clutter | edge_density (high quartile) | all | 126 | -0.102 [-0.169, -0.035] |
| visual_clutter | edge_density (high quartile) | day | 69 | -0.025 [-0.094, +0.048] |
| visual_clutter | edge_density (high quartile) | night | 58 | +0.096 [-0.025, +0.228] |
| high_rater_disagreement | rater_sd (high quartile) | all | 126 | -0.092 [-0.156, -0.024] |
| high_rater_disagreement | rater_sd (high quartile) | day | 69 | -0.141 [-0.201, -0.086] |
| high_rater_disagreement | rater_sd (high quartile) | night | 58 | +0.115 [-0.006, +0.225] |

## 4. Robustness to image perturbations (diagnostic only, never used in training)

Shift = prediction on the perturbed copy minus prediction on the original, in rating points. C0 uses the recorded day/night label, so its shift is zero by construction.

| config | perturbation | group | mean shift | mean abs shift | night shift | day shift | Spearman orig -> perturbed |
|---|---|---|---|---|---|---|---|
| C3 | darker | women | -0.191 | 0.227 | -0.094 | -0.272 | 0.641 -> 0.612 |
| C3 | darker | men | -0.209 | 0.242 | -0.138 | -0.268 | 0.595 -> 0.568 |
| C3 | brighter | women | +0.006 | 0.147 | +0.088 | -0.061 | 0.641 -> 0.605 |
| C3 | brighter | men | +0.054 | 0.155 | +0.130 | -0.008 | 0.595 -> 0.576 |
| C3 | blur | women | +0.074 | 0.128 | +0.133 | +0.026 | 0.641 -> 0.655 |
| C3 | blur | men | +0.129 | 0.161 | +0.203 | +0.068 | 0.595 -> 0.612 |
| C3 | jpeg20 | women | +0.081 | 0.192 | +0.102 | +0.064 | 0.641 -> 0.642 |
| C3 | jpeg20 | men | +0.103 | 0.216 | +0.212 | +0.012 | 0.595 -> 0.587 |
| A6 | darker | women | -0.175 | 0.201 | -0.068 | -0.264 | 0.669 -> 0.652 |
| A6 | darker | men | -0.178 | 0.207 | -0.087 | -0.253 | 0.622 -> 0.598 |
| A6 | brighter | women | +0.000 | 0.106 | +0.049 | -0.040 | 0.669 -> 0.655 |
| A6 | brighter | men | +0.040 | 0.111 | +0.079 | +0.008 | 0.622 -> 0.611 |
| A6 | blur | women | +0.039 | 0.085 | +0.059 | +0.023 | 0.669 -> 0.683 |
| A6 | blur | men | +0.066 | 0.095 | +0.100 | +0.038 | 0.622 -> 0.636 |
| A6 | jpeg20 | women | -0.054 | 0.135 | -0.099 | -0.017 | 0.669 -> 0.672 |
| A6 | jpeg20 | men | -0.026 | 0.131 | -0.003 | -0.045 | 0.622 -> 0.642 |
| F1 | darker | women | -0.088 | 0.148 | -0.067 | -0.106 | 0.647 -> 0.636 |
| F1 | darker | men | -0.096 | 0.161 | -0.110 | -0.084 | 0.600 -> 0.591 |
| F1 | brighter | women | -0.047 | 0.138 | +0.007 | -0.091 | 0.647 -> 0.634 |
| F1 | brighter | men | -0.005 | 0.144 | +0.051 | -0.052 | 0.600 -> 0.591 |
| F1 | blur | women | +0.060 | 0.111 | +0.080 | +0.044 | 0.647 -> 0.659 |
| F1 | blur | men | +0.116 | 0.150 | +0.170 | +0.071 | 0.600 -> 0.616 |
| F1 | jpeg20 | women | +0.050 | 0.175 | +0.049 | +0.051 | 0.647 -> 0.647 |
| F1 | jpeg20 | men | +0.046 | 0.203 | +0.107 | -0.004 | 0.600 -> 0.600 |

## 5. Calibration and spread

Calibration error = rating-share weighted mean |predicted - observed| over 10 bins x 5 categories.

| config | group | calibration error | mean predicted SD | mean observed SD | spread Spearman |
|---|---|---|---|---|---|
| C0 | women | 0.006 | 1.169 | 1.043 | -0.030 |
| C0 | men | 0.006 | 1.190 | 1.041 | -0.017 |
| C3 | women | 0.048 | 1.131 | 1.043 | -0.074 |
| C3 | men | 0.048 | 1.131 | 1.041 | 0.005 |
| A6 | women | 0.034 | 1.142 | 1.043 | 0.004 |
| A6 | men | 0.039 | 1.140 | 1.041 | -0.016 |
| F1 | women | 0.052 | 1.124 | 1.043 | -0.073 |
| F1 | men | 0.052 | 1.125 | 1.041 | 0.006 |
