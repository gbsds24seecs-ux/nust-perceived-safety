# CS 419 Deep Learning — Part II final submission

**Team DL-11 · BS Data Science 2024, NUST SEECS**
520047 Gulwarina Muska Saleem · 504590 Fatima Nisar

**Project:** what campus photographs add to women's and men's perceived-safety ratings of NUST locations beyond time of day.

**Repository:** <https://github.com/gbsds24seecs-ux/nust-perceived-safety>, tagged `v1.0-final` at the state in this folder (private; access on request).

---

## Where each required item is

| Handout §7 (Part II) requires | Folder | File |
|---|---|---|
| Complete report | `1_report/` | `final_report.pdf` (source `final_report.md`), `slides.pdf` |
| Final comparative results | `4_results/` | `final_dev/results.md` (development), `final_test/results.md` (sealed zone, single run) |
| At least three controlled ablations | `4_results/final_dev/` | A1–A6, each changing one thing; F1 fix; L1 learning curves |
| Failure and robustness analysis | `4_results/final_dev/failure/` | `failure_analysis.md`, `failure_tags.md`, `robustness.csv`, calibration plots |
| Improvements | `1_report/` §7.5 | F1 (null, pre-declared rule) and A6 (replicated on Z4) |
| Working prototype | `6_prototype/README.md` (runs from `code/`) | Gradio app with demo photos, occlusion map and unfamiliar-input flag; latency, demo set and unfamiliar-input results in `4_results/final_model/` |
| Interim feedback and dataset changes | `1_report/` last section; `5_project_record/PREREGISTRATION.md` Amendment 5 | |
| Report, dataset docs, code, configurations, results, checkpoints (§8) | all folders | `2_dataset/DATASHEET.md`, `code/`, `code/results/*/checkpoints`, `code/results/final_model/bundle.pt` |
| AI assistance disclosed (§8) | `5_project_record/` | `AI_USE.md`, report §12 |

## Suggested reading order

1. `1_report/final_report.pdf`
2. `4_results/final_test/results.md` — the single sealed-zone evaluation
3. `4_results/final_dev/failure/failure_analysis.md` — where and why the models fail
4. `5_project_record/PREREGISTRATION.md` — Amendment 5, written before any Part II result
5. `4_results/final_test/verification_final.md` — 68 independent recomputations

## Reproducing

```bash
cd code
pip install -r requirements.txt
make test              # 33 tests (Windows, no make: python -m pytest -q tests)
python -m src.verify_final
make reproduce-final   # about 1 hour on 4 CPU cores; writes to rebuild/, never over the shipped results
python -m app.app      # the prototype
```

## The sealed test zone

Z4 was chosen on 12 December from zone counts alone, before any rating existed, and declared in a file uploaded to Drive on 14 December. On 20 December the final model (C3) was frozen and `frozen.json`, with the bundle and input hashes, was uploaded to Drive at 12:15 UTC. The Z4 evaluation ran once afterwards. `src/verify_final.py` checks that the bundle, the development predictions and the split file are byte-identical to the frozen record.
