# Verification of the interim numbers (independent recomputation)

Every quantity below was recomputed from the released CSVs with plain numpy, without
calling the function that produced it. Bootstrap and split-half checks use different
random seeds from the pipeline, so small differences are expected and bounded.

| result | check | detail |
|---|---|---|
| PASS | no test-zone image in predictions | 504 images, 108 sealed |
| PASS | report marked dev-only | mode=dev_only |
| PASS | EMD recomputed (C3, women) | mine 0.531359 vs harness 0.531359 |
| PASS | predicted mean = E[predicted distribution] | max abs diff 1.65e-07 |
| PASS | Spearman recomputed (C3, women) | mine 0.640759 vs harness 0.640759 |
| PASS | noise ceiling recomputed (women) | mine 0.9592 vs pipeline 0.9591 (independent draws, tolerance 0.01) |
| PASS | bootstrap CI recomputed (C3 spearman_women) | mine [0.590, 0.686] vs harness [0.592, 0.685] (different seed, tolerance 0.02) |
| PASS | H1 overall gap recomputed | mine +0.5938 vs harness +0.5938 |
| PASS | H1 night-minus-day recomputed | mine +0.0873 vs harness +0.0873 |
| PASS | rater count matches the exclusion log | 601 vs 601 |
| PASS | rating count matches the exclusion log | 35976 vs 35976 |
