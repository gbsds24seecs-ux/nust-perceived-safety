# DECISIONS

Each entry records what we decided, the alternatives we considered, why, and the rubric criterion it serves (D data, A ablations and baselines, F failure analysis, V viva, P prototype). Entries are kept as written at the time; later changes are marked as superseded rather than rewritten.

## D01 Research question and contribution
Does predicting separate rating distributions for women and men with an ordinal loss generalize to unseen campus zones better than a single mean safety score?
Alternatives: plain safety regression; binary safe/unsafe classifier.
Why: falsifiable, a null result is valid, goes beyond "standard transfer learning" (handout sections 3 and 5). Rubric: A, F, V.

## D02 Scope and sizes (revised 2026-12-09)
Target 500+ photos (instructor requirement), mostly day+night pairs of the same spot, so about 250+ locations over 6 zones. About 445 raters at 60 photos each (335 bare minimum), 2 attention checks each. Earlier target was 120-150 locations.
Why: the survey must close 13 Dec for the 14 Dec interim, so photos are the bottleneck; 120 locations with 300 raters gives about 60 ratings per image (about 28 per group). Rubric: D.

## D03 Wave 3 and the unfamiliar-input flag
Wave 3 (15 fresh photos rated by about 40 raters) was optional and off by default; on 14 Dec we decided not to run it. The flag is built now and validated if data allows.
Why: wave 3 costs two more days of fieldwork; the prototype can be tested on unseen photos without ratings. Rubric: F, P.

## D04 Survey hosting (revised 2026-12-08)
Static page on GitHub Pages; each rater's answers are sent as a JSON snapshot to one long-answer question of a Google Form, which fills a Google Sheet.
Alternatives: Flask container + Postgres on Hugging Face (more setup, more failure points; only worth it below ~150 raters, where least-rated-first allocation matters).
Why: nothing to host or restart, Google stores the data, two minutes of setup. Cost: random allocation instead of least-rated-first, no live counter, duplicates blocked per browser only. Rubric: D.

## D08 Allocation and photo pairing (allocation superseded by Amendment 4 item 2)
60 photos per rater (plus 2 attention checks). A rater never sees both photos of one location. Zones contribute in proportion to their image counts; locations are drawn with weight = number of photos, and paired locations show whichever version evens the rater's day/night split. Tested: 0 clashes, exact day/night balance, paired vs single coverage within 3 percent on a simulated 500-photo campus.
Why: seeing the day and night shot of one spot would anchor the second rating to the first. Rubric: D.
Superseded: the live survey used the allocation recorded in Amendment 4 item 2; the no-clash rule for paired locations was kept.

## D09 What is stored (response time superseded by Amendment 4 item 4)
Per rater: random ID, gender, consent, wave, page version, completed flag. Per rating: image ID, rating, response time in ms (stopwatch from photo painted to tap), position, attention-check flag and result, tab-hidden flag. No names, emails, device details, location or clock times; Google's Timestamp column is dropped by the parser.
Superseded: response time was not recorded in the live survey (Amendment 4 item 4), so exclusion rules R3 and R6 could not be applied.

## D10 Test and live separation
Two forms (TEST and LIVE). config.js LIVE=false sends everything to TEST; the parser also filters by the mode inside each payload. Simulated responses are only ever written to files or the TEST form.

## D05 Embeddings extracted in Colab (superseded by D-G)
On 2026-12-06 the model host (Hugging Face) was not reachable from our machine, so the code was tested with a stub encoder and the real CLIP ViT-B/32 and DINOv2 embeddings were planned for Colab. Rubric: A.

## D06 Timestamps without GitHub
Real local commits, pushed later, never backdated. Hypotheses and analysis plan saved as a Google Doc on Drive before the survey opens; Drive records creation time and revisions. Manifest hash and prediction file hashes are also written to Drive when created.
Why: altered dates look like misconduct (handout section 8). Rubric: D.

## D07 Withdrawn
This entry recorded tooling settings rather than a project decision and was removed. How AI assistance was used is disclosed in `AI_USE.md` and report §12.

## D11 Exclusion rules made explicit (2026-12-09, Amendment 1)
R1 consent, R2 both attention checks failed, R3 mean photo time < 2 s, R4 one rating for everything, R5 fewer than 10 photo ratings, R6 a single rating over 60 s (rating only).
Alternatives: median time instead of mean; dropping tab-switch ratings. Why: R1-R4 are the pre-registered rules; R5 and R6 close gaps the original text left open and were written before any real data. On the synthetic campus the rules removed every planted bad rater and no honest one. Rubric: D.

## D12 Synthetic campus for building (2026-12-09)
src/synth_campus.py makes a 504-photo, 260-location, 6-zone campus with planted factors, an image-specific women-men gap (larger at night and in isolated places), stub embeddings and 445 raters allocated by the real survey code.
Why: every module (splits, ratings, models, harness, failure analysis) is built and tested before real data, so the real run is a data swap. All synthetic numbers are labelled SYNTHETIC and never reported as results. Rubric: A, F, V.

## D13 Model and training choices
C3: standardised frozen embedding -> Linear(D,128) -> GELU -> Dropout .2 -> shared Linear(128,5) + per-group residual Linear(128,5) initialised to zero; loss = sum over groups of masked squared EMD + lambda * ||W_residual||^2. AdamW lr 1e-3, wd 1e-4, 300 full-batch epochs.
Alternatives: residual on the input instead of the trunk; per-group bias only; larger heads. Why: zero-initialised residuals start both groups identical and lambda decides how far they may move apart (partial pooling), which is the hypothesis being tested; the head is small because there are only ~400 training images. Full-batch because the data fits in one batch. Rubric: A, V.

## D14 Evaluation
Seed-averaged predictions on the single test zone; paired location bootstrap for differences; LOZO over dev zones reported as a second view. Noise ceiling = sqrt(reliability) (a perfect model cannot correlate with noisy observed means above that). Rubric: A, F.

## D15 Embeddings from the survey images
The embeddings are computed from the same 900-px images raters saw. A pixel-statistics stub encoder let the pipeline run on real photos before the model weights were available. The extraction itself is in `src/extract_embeddings_local.py` and `src/part2_embed.py`; `notebooks/extract_embeddings.ipynb` is a Colab runner that calls those same scripts (revised 2026-12-21: the first version of the notebook carried its own copy of the preprocessing, which had drifted from the scripts). Rubric: A, F.

---

# Interim run, 2026-12-14 (decisions D-A to D-M)

## D-A Test zone Z4, declared from counts alone
Z4 was chosen on 2026-12-12 at 13:55 PKT from the zone report only (image and location counts, night share, brightness), when no survey rating existed, and was recorded in Amendment 3 on Drive before the survey went live at 15:05 that day. The machine-readable declaration `data/splits.json` was generated on 2026-12-14 at 12:19:36 PKT against manifest hash a975fb2a612c719f, before any rating in this release was parsed, and uploaded to Drive at 12:20 PKT. splits.json sha256 99b903febe18bd8f47492f8acd8f935e436330f2736d8eb1cebb4c0bc8643b3e. `forced: false`.
Why: the choice must be defensible as untainted by outcomes; an independent Drive timestamp is stronger evidence than a repository commit the team controls. Rubric: D.

## D-B The interim reports development zones only
Leave-one-zone-out over Z1, Z2, Z3, Z5, Z6. Z4 is never loaded, scored or plotted until the final run. Per-fold numbers are reported, not just the average, because Z2 (28 locations) and Z3 (24) are small and their folds are noisy.
Why: pre-registered in Amendment 2. Spending the test zone now would leave nothing clean for the final. Rubric: D, A.

## D-C R0, the research team's own test rater
Dropped, as exclusion `R0_research_test_rater` (`src/ratings.py`, with a test). Any rating of an image outside the current manifest is dropped too; all 3 such ratings came from this rater. Result: 604 raters in, 601 kept (336 women, 265 men).
Alternatives: keep the rater and note it; drop only the 3 off-manifest ratings. Why: a researcher rating their own stimuli is not an independent observation, and the rater also saw a different image set. Rubric: D.

## D-D Amendment 4
Written 2026-12-14, never backdated; see PREREGISTRATION.md. Records the 44-photo blur removal, the allocation change, going live without the simulated test, response time not being recorded (R3/R6 permanently off), R0, the final closed-survey counts, a correction to an earlier handoff, and the pooled-reliability disclosure.
Why: handout section 8 requires documented dataset changes; writing them late but honestly is better than not writing them. Rubric: D.

## D-E Day/night estimated across locations
The day/night effect is estimated across locations with zone as a covariate. The 18 matched pairs are a descriptive within-location check only.
Why: 18 of 594 locations are paired, against a planned 75%, so the within-location design is not available. Additionally, **all 18 pairs are cross-device** (the day and night photographs of every pair came from different phones), so the within-pair comparison is confounded with camera and cannot carry weight on its own. Rubric: A, F.

## D-F No-GPS photographs
The main analysis includes all 612 images. One sensitivity analysis repeats the headline H1 and C3-vs-C2 numbers without the photographs whose zone was estimated by eye (46 in all; 41 of them in the development zones, which is what the sensitivity run drops).
Why: dropping 7.5% of the data by default would cost power; zone is the split unit, so these are exactly the images whose split membership is least certain, and the reader deserves both numbers. Rubric: D, F.

## D-G Embeddings and preprocessing
CLIP ViT-B/32 (open_clip, OpenAI weights), 512-d, L2-normalised, on the 612 published 900-px survey images - the same pixels the raters saw. DINOv2 ViT-B/14 is used for ablation A4 only if it runs without trouble. Non-square photographs are **padded to a square with the image's own mean RGB** and then resized, never centre-cropped (pre-registered in Amendment 2).
Why padding rather than cropping: a centre crop of a portrait photograph discards the top and bottom of the frame, which is often where the lighting and sky are. Why mean colour rather than black: black bars would make portrait photographs measurably darker, and brightness is baseline C1's only feature. 8 of 612 images are portrait.
Run locally rather than in Colab once the model host became reachable from our machine; the Colab notebook calls the same scripts. Rubric: A, V.

## D-H Experiments for the interim
C0, C1, C2, C3, plus A1 (no group conditioning), A2 (cross-entropy instead of squared EMD), A3 (independent heads), and A4 (DINOv2) if available. 5 seeds, seed-averaged predictions, lambda chosen by LOZO on development zones, paired location bootstrap with 2000 resamples, noise ceiling reported per group and for the gap. A5 (fine-tune last block) and A6 (augmentation) are for the final.
Why: this covers the handout's "at least three configurations including a simple baseline" and "at least three controlled ablations" while each ablation removes exactly one thing. Rubric: A, B.

## D-I Negative results are reported plainly
If H1 shows no gap, or C3 does not beat C2, that is the finding. No model, metric or exclusion is changed after seeing a result in order to improve it. A genuine bug is fixed, everything is re-run, and the fix is logged here.
Why: handout marking philosophy - a rigorous modest result outscores an unexplained strong one. Rubric: all.

## D-J The report
8-10 pages, plain first-person-plural prose, every number cited from `results/interim`, no synthetic number in any table.

## D-K Dataset release
Released: `manifest_public.csv`, `splits.json` + `splits.sha256`, `ratings_long.csv` (salted rater pseudonyms), `targets.csv` (per image and group counts 1-5), `embeddings/*.npz`. The images stay in the public survey repository, linked from the README, plus a Drive zip.
Never released: original photographs, GPS, capture times, original filenames, `photo_meta`, `name_mapping`, `id_salt`, the private manifest, the raw sheet export, per-rater `tab_hidden`, the team's own rating sheets. `src/release.py` rebuilds the release from private files and refuses to write a file containing any private column. Rubric: D.

## D-L Checkpoints
The C3 `state_dict` for each seed and development fold is saved in `results/interim/checkpoints/` (small), so the handout's "submit checkpoints" requirement is met without shipping large artefacts.

## D-M Internal files stay out of the repository
Planning and working notes, synthetic results and repository backups stay on Drive.
Why: the repository is the submitted artefact and should contain the work, not the scaffolding around it. Rubric: D.

## D-N Dev-only mode is enforced in code, not by discipline
`src/harness.py --dev-only` drops the test zone's rows at the moment the manifest is read, asserts that no test-zone image reaches any data object, and writes `dev_metrics.csv` / `dev_oof_predictions.csv` rather than test files. A test in the suite replaces `Data` with a spy that records the ids of every data object built during a run and fails if a single test-zone id appears in any of them or in any written output.
Why: "we were careful" is not evidence; a failing test is. Rubric: D, A.

## D-O Interim numbers are pooled out-of-fold LOZO predictions
Each development image is predicted by a model that never trained on its zone; predictions are seed-averaged, pooled across folds, and the location bootstrap runs over the pooled development set so comparisons between configurations are paired.
Caveat stated wherever these numbers appear: lambda was tuned by LOZO over the same zones, so they are tuned-on and optimistic relative to the sealed test zone. Rubric: A, F.

---

# Part II, 2026-12-20 (decisions D-P to D-Z)

## D-P Plan and amendment before results
Amendment 5 was written and saved to Drive on 20 Dec before any Part II result existed. It fixes A4-A6 settings, the F1 adoption rule, L1, the within-day/night analysis (stated as exploratory in origin), the failure taxonomy, robustness copies, the single Z4 run and prototype rules. Rubric: A, F.

## D-Q A4 through Hugging Face
`facebook/dinov2-base` CLS embeddings (layer-normed pooler output) with the same mean-RGB padding. torch.hub could not reach the weights in the interim; the Hugging Face copy is the same ViT-B/14 model. Rubric: A.

## D-R A5 from cached tokens
The token activations entering CLIP's last block are computed once; A5 trains the C3 head on frozen features (exactly C3), then trains the last block, final norm, projection and head together for 8 epochs (batch 32, lr 1e-5 block, 1e-3 head), 3 seeds. Alternatives: full fine-tuning (no GPU, and ~400 images per fold would overfit); unfreezing from the start (the head would push random gradients into the block). Rubric: A, V.

## D-S A6 copies precomputed
10 augmented copies per development image, embedded once (seed 20261220): flip, crop/zoom 80-100%, rotation up to 5 degrees, no photometric change (Amendment 2). Copies are added to training folds only and inherit targets, zone and location. Rubric: A.

## D-T F1 null, C3 final
F1 missed its adoption rule (EMD differences -0.003 [-0.01, +0.01] for both groups), so C3 is the final model as declared. A6 performed better than C3 on development and on Z4, but it is an ablation, not the declared fix, so it is not promoted after the fact. Rubric: A, F, V.

## D-U Freeze before Z4
`src/final_model.py` trained C3 (lambda 0.01, 5 seeds) on all development zones and wrote `frozen.json` with input and bundle hashes; it was saved to Drive at 12:15 UTC on 20 Dec. The single Z4 run followed. Rubric: D, A.

## D-V Z4 evaluated once, all configurations
Every configuration was trained on the development zones with its LOZO-chosen setting and scored once on Z4. The Z4-only noise ceiling and H1 were computed afterwards from Z4 ratings. Nothing was changed after the run. Rubric: A, F.

## D-W Learning-curve caveat
Below 100% of locations each seed draws a different subset, so the seed average is a bagged ensemble; this is stated wherever the curves appear. Rubric: F.

## D-X Prototype shows the baseline beside the model, and an occlusion map (2026-12-21)
C3 has no time-of-day input, so the app's day/night choice now selects the C0 day/night baseline (development zones only), shown beside the C3 prediction; on Z4 that baseline was the stronger model and the demo should say so. A "Why?" button draws an occlusion map: each 32-px patch is filled with the photo's mean colour, C3 is re-run, and the change in each group's expected rating is mapped. It explains what the model responds to, not why raters rated as they did. Rubric: P, F.

## D-Y Worst-50 tags: no reconciliation discussion (deviation from Amendment 5)
Amendment 5 said disagreements between the two independent tag sheets would be reconciled by discussion. We did not hold that discussion. Instead the reconciled tag is "both raters marked it", every disagreement is listed in `tag_disagreements.csv`, and counts are reported both ways (both, either). Why this rule instead: it is mechanical and reproducible from the two sheets (`src/failure_tags.py`), and it keeps disagreement visible rather than resolving it by negotiation; the low kappas on interpretive tags are a finding in themselves. Rubric: F.

## D-Z Reproduction needs the public images for two steps
Every number rebuilds from `data/` except A5 (which needs the CLIP token cache, built by `make part2-embeddings` from the public survey images) and the image-property measurements in the failure analysis (which reuse the shipped `image_properties.csv` when the images are absent). Rubric: A.

## D-AA Post-freeze checks after a full review (2026-12-22)
A review of the final package raised three questions that we answered with exploratory analyses on the development zones or on the saved test predictions only; C3 stays frozen and Z4 was not re-run. (1) Training length: every trained model uses 300 epochs without early stopping; `src/epochs_check.py` chooses the length for each held-out zone from the other four zones and shows F1 then matches C0, and C3 improves but stays worse than C0 (report §7.5). We report this rather than re-freeze, because changing the final model after the test run would break the sealed evaluation. (2) Image quality: `src/image_audit.py` counts indoor, black-barred and low-sharpness photos across all 612 and re-runs the headline comparison without them; conclusions are unchanged and the frozen data are not edited. (3) `src/z4_followup.py` adds the A6 − C0 and A5 − C0 intervals on Z4 from the saved predictions. `make reproduce-final` now writes to `rebuild/` so the freeze record cannot be overwritten. Rubric: A, F.
