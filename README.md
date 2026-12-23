# Do women and men read the same campus differently?

What campus photographs add to women's and men's **perceived-safety ratings** of NUST locations beyond time of day.

CS 419 Deep Learning, final project, Team DL-11, NUST SEECS: Gulwarina Muska Saleem (520047) and Fatima Nisar (504590).

We took **612 photographs of 594 campus locations** by day and night and ran our own survey: **601 students (336 women, 265 men), 35,976 ratings** from 1 to 5. The proposed model (C3) predicts a separate rating distribution for women and for men from a frozen CLIP embedding. One zone (Z4) was sealed and evaluated once, after the final model was frozen.

- **Men rate the same places about 0.59 points higher, and the gap widens at night.** Both hold on the unseen zone.
- **A day/night average (C0) beats every image model** on the development zones and has the best EMD and ranking on Z4, because the image models mostly read darkness.
- **Augmentation (A6) is the improvement that held up**: it lowered the error of C3 on the development zones and again on Z4.

**Read [`reports/final_report.pdf`](reports/final_report.pdf) first.** Everything else supports it.

## Run it on Windows

Python 3.12 or 3.13 (these steps use 3.12). In Command Prompt, `cd` into this folder, then:

```
py -3.12 -m venv %USERPROFILE%\ssenv
%USERPROFILE%\ssenv\Scripts\python.exe -m pip install -r requirements.txt
%USERPROFILE%\ssenv\Scripts\python.exe -c "import gradio, torch; print('OK')"
```

The install is about 1 GB and should end with `Successfully installed`; the last line should print `OK`. Then:

| To | Run |
|---|---|
| start the app | `%USERPROFILE%\ssenv\Scripts\python.exe -m app.app` |
| run the 33 tests | `%USERPROFILE%\ssenv\Scripts\python.exe -m pytest -q tests` |
| recompute 68 headline numbers | `%USERPROFILE%\ssenv\Scripts\python.exe -m src.verify_final` |

Install with `python.exe -m pip` as shown, not `pip` on its own: some Windows laptops block `pip.exe` (a "Device Guard" message), and then the packages are never installed and the app stops with `No module named 'gradio'`. Keep the environment in `%USERPROFILE%\ssenv` too, because a long folder path can also break the install.

The app opens at http://127.0.0.1:7860. Its first start downloads the CLIP weights (about 605 MB); after that it works offline. If the download stalls, run `set HF_HUB_DISABLE_XET=1` and start it again.

## Run it on Linux or macOS

```bash
python3 -m venv venv && . venv/bin/activate
python -m pip install -r requirements.txt
python -m app.app        # the app
make test                # 33 tests
make verify              # recomputes 68 headline numbers
make reproduce-final     # rebuilds the final results into rebuild/, about 1 hour on 4 CPU cores
```

`make reproduce-final` never overwrites the shipped results. Two steps need the [public survey images](https://github.com/gbsds24seecs-ux/nust-safety-survey) cloned next to this folder; the `Makefile` explains both.

## Where each required item is

| Handout item | Where |
|---|---|
| Report and slides | `reports/` |
| Dataset documentation | `DATASHEET.md` |
| Dataset, embeddings and frozen splits | `data/` |
| Code | `src/` (pipeline, models, analysis), `survey/` (the survey page), `tests/` |
| Configurations | `src/models.py` (C0 to C3, A1 to A6, F1), `Makefile` (exact commands), `results/final_model/frozen.json` (final settings and hashes) |
| Comparative results and ablations | `results/final_dev/results.md` (development zones), `results/final_test/results.md` (the single Z4 run) |
| Failure and robustness analysis | `results/final_dev/failure/`, with both original worst-50 tag sheets in `results/final_dev/failure_review/` |
| Checkpoints | `results/final_dev/checkpoints/`, `results/final_model/bundle.pt` |
| Prototype | `app/` |
| Hypotheses, rules and dated amendments | `PREREGISTRATION.md` |
| Leakage checks, exclusions, interim diagnostics | `results/interim/` |
