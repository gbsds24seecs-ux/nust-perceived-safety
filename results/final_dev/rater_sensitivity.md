# Rater-level sensitivity - development zones only

## 1. Rater-aware bootstrap (fixed predictions, raters resampled within group)

1000 resamples. 95% intervals. EMD here is the mean squared-CDF distance used by the training loss.

| config | group | Spearman [95% CI] | sq-EMD [95% CI] |
|---|---|---|---|
| C0 | women | 0.605 [0.586, 0.622] | 0.0250 [0.0240, 0.0261] |
| C0 | men | 0.569 [0.545, 0.592] | 0.0279 [0.0266, 0.0292] |
| C3 | women | 0.626 [0.608, 0.645] | 0.0325 [0.0312, 0.0338] |
| C3 | men | 0.575 [0.551, 0.599] | 0.0351 [0.0337, 0.0366] |
| A5 | women | 0.632 [0.615, 0.650] | 0.0311 [0.0299, 0.0324] |
| A5 | men | 0.578 [0.554, 0.602] | 0.0343 [0.0329, 0.0358] |
| A6 | women | 0.654 [0.636, 0.671] | 0.0286 [0.0274, 0.0298] |
| A6 | men | 0.599 [0.575, 0.623] | 0.0322 [0.0308, 0.0336] |
| F1 | women | 0.632 [0.614, 0.650] | 0.0322 [0.0309, 0.0335] |
| F1 | men | 0.581 [0.555, 0.606] | 0.0353 [0.0338, 0.0368] |

Paired differences under rater resampling (same resamples):

- C3 minus C0: women sq-EMD +0.0075 [+0.0068, +0.0082]; men sq-EMD +0.0073 [+0.0064, +0.0081]
- A6 minus C3: women sq-EMD -0.0039 [-0.0043, -0.0035]; men sq-EMD -0.0030 [-0.0034, -0.0025]
- A5 minus C3: women sq-EMD -0.0013 [-0.0015, -0.0012]; men sq-EMD -0.0008 [-0.0010, -0.0006]
- F1 minus C3: women sq-EMD -0.0003 [-0.0006, -0.0001]; men sq-EMD +0.0001 [-0.0002, +0.0004]

## 2. Rater leniency

| group | raters | mean of rater means | SD of rater means |
|---|---|---|---|
| women | 336 | 2.940 | 0.170 |
| men | 265 | 3.544 | 0.176 |

H1 gap (men minus women) with and without centring each rater on their own mean:

| | overall gap | night minus day |
|---|---|---|
| raw ratings | +0.594 | +0.087 |
| rater-centred | -0.012 [-0.041, +0.014] | +0.086 [+0.031, +0.140] |

Every rater saw 30 day and 30 night photos, so centring removes general leniency without removing the day/night contrast. Centring also removes any between-group difference in overall leniency, so the centred overall gap measures only how the two groups differ across places, not how generous each group is on average.

