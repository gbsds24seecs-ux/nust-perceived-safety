# Image-quality audit (all 612 photos) and sensitivity run (development zones)

Exploratory, written after the freeze; the frozen dataset is unchanged. Rules are in the docstring of `src/image_audit.py`.

- Portrait photos saved with black side bars: **46** (30 day, 16 night)
- Indoor: **2** (`168681e7ba` indoor lobby; `453970b176` taken from an open entrance looking into a building)
- Night photos in the lowest sharpness quartile: **72**
- Any flag: **117** of 612

## By zone

| zone | barred | indoor | low sharpness (night) | any |
|---|---|---|---|---|
| Z1 | 5 | 1 | 17 | 23 |
| Z2 | 2 | 0 | 6 | 8 |
| Z3 | 4 | 0 | 1 | 5 |
| Z4 | 5 | 1 | 14 | 20 |
| Z5 | 2 | 0 | 11 | 13 |
| Z6 | 28 | 0 | 23 | 48 |

## Sensitivity: development zones, LOZO, C3 at lambda 0.01 (5 seeds) and C0

| run | photos | C3 EMD women | C3 EMD men | C0 EMD women | C0 EMD men | C3 - C0 women | C3 - C0 men | H1 gap | H1 night widening |
|---|---|---|---|---|---|---|---|---|---|
| all development photos | 504 | 0.531 | 0.549 | 0.458 | 0.486 | +0.073 [+0.051, +0.094] | +0.063 [+0.040, +0.085] | +0.594 | +0.087 |
| flagged photos removed | 407 | 0.549 | 0.557 | 0.451 | 0.473 | +0.098 [+0.074, +0.122] | +0.085 [+0.059, +0.108] | +0.592 | +0.104 |
