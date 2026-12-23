# Datasheet — NUST Perceived Safety (v2, final release)

**Manifest version** `bd6187bb70f4` · **manifest hash** `a975fb2a612c719f` · **612 photographs, 594 locations, 35,976 ratings from 601 raters**

This datasheet was written for the interim submission of a CS 419 semester project at NUST SEECS and updated for the final submission (v2). It describes a dataset the team collected and annotated itself. Figures that depend on rating *values* were reported for the five development zones only at the interim; the test zone was sealed until the single final evaluation (see section 7).

---

## 1. Motivation

**What problem does this dataset exist for?** Perceived safety of a public place is not the same as recorded crime, and it is not the same for everyone. Women and men can walk past the same underpass and read it differently. We wanted a dataset that lets us ask a measurable question: *can a model predict, from a photograph alone, how safe women and men separately say a real campus location feels — and do those two judgements actually differ?*

**Why build a new one?** Existing perceived-safety datasets (Place Pulse and its successors) are street-level imagery from large Western and East Asian cities, rated by an international online crowd, and they collect a single pooled safety score rather than per-group scores. Neither the places nor the raters match a Pakistani university campus, and the pooled score makes the group question unanswerable by construction. There is no public dataset of NUST campus imagery rated for perceived safety.

**Who built it?** The two-student project team, for coursework. No funding. No external client.

**Intended use.** Research and teaching on group-conditional ordinal prediction. It is explicitly *not* a tool for deciding where anyone should or should not walk, and not a security product (section 9).

---

## 2. Composition

| | |
|---|---|
| Photographs | 612 |
| Distinct locations | 594 |
| Day photographs | 325 |
| Night photographs | 287 |
| Locations with a matched day **and** night photograph | 18 |
| Ratings (after exclusions) | 35,976 |
| Raters (after exclusions) | 601 — 336 women, 265 men |

Each instance is one photograph of a location on the NUST H-12 campus (all outdoors except one indoor lobby and one view into a building from an open entrance; see *Image-quality audit* below), with a zone label, a day/night label, a location id, an optional pair id, and — as targets — the distribution of 1–5 safety ratings given to it by women and by men separately.

### Zones

Zones are six groups of locations, each defined by its campus landmarks (a photo joins the zone of its nearest landmark within 150 m, otherwise Z6). They are the unit of the train/test split (section 7), so their sizes matter. **They are not separate, contiguous areas:** each zone is a set of patches around its landmarks, and patches of different zones touch. Three of Z4's four landmarks are 100–121 m from a development-zone landmark (the fourth is 232 m away), so some Z4 photos may have been taken close to development photos. Photo-level distances cannot be computed from the released files (GPS is withheld). No copied views cross the split: the highest test–development embedding similarity is 0.957, below the 0.985 duplicate threshold. Z4 is therefore best described as a held-out group of locations, not a geographically separate part of campus.

| Zone | Locations | Photos | Day | Night | Pairs | Role |
|---|---|---|---|---|---|---|
| Z1 | 191 | 199 | 117 | 82 | 8 | development |
| Z2 | 28 | 28 | 5 | 23 | 0 | development |
| Z3 | 24 | 24 | 6 | 18 | 0 | development |
| Z4 | 102 | 108 | 50 | 58 | 6 | **test (sealed)** |
| Z5 | 148 | 152 | 117 | 35 | 4 | development |
| Z6 | 101 | 101 | 30 | 71 | 0 | development |

Development total: 492 locations, 504 photos. The zones are unbalanced on purpose — they are real areas of a real campus, not a designed grid — and Z2 and Z3 are small enough that per-fold results from them are noisy. We report per-fold numbers rather than only the average so this is visible.

### Labels

A rating is an integer 1–5 answering *"If you were walking alone here, how safe would you feel?"*, after the instruction to imagine walking alone through the place at the time shown in the photo. We store, per photograph and per group, the counts of each of the five responses, the mean, the standard deviation, and the normalised distribution. The model's target is the **distribution**, not the mean, which is why the loss is an ordinal distribution loss rather than regression on a single number.

---

## 3. Collection

**Who and when.** The photographs were taken by the project team on their own phones during ordinary campus hours, in December 2026: a night round first, then a daytime round on 11 December between 10:53 and 14:07. The manifest records the photographer field as `team` for all 612 images and does not distinguish which member took which photograph; this is a gap we would close if we repeated the collection.

**Devices.** Two phones, by EXIF: iPhone 16 Pro Max (296 photos) and iPhone 17 (271). A further 45 photographs reached us through a channel that stripped EXIF, so their device is recorded as unknown. Camera is therefore partly confounded with time of day (section 9).

**Zone assignment.** Each photograph is assigned to the zone of the nearest campus landmark, taken from a fixed landmark table, using the photograph's GPS coordinates; anything further than 150 m from every landmark falls back to Z6. **46 photographs carried no GPS** and were placed by eye by the team, flagged `zone_estimated_no_gps`. A further 91 photographs sit near a zone border (flagged `near_zone_border`) — they are assigned by the same rule, but we note them because zone is the split unit, so a borderline assignment is a borderline split decision.

**Day/night labelling.** Primarily by capture time against local sunset, taken as 17:05. The window 17:05–17:35 is counted as **day** (a deliberate choice: in that half hour the campus is still lit and still busy, and calling it night would have mislabelled a handful of ordinary evening photographs). Image brightness was used as a second check, which raised 20 photographs flagged `day_but_dark` and 2 flagged `dusk`; these were reviewed by eye and kept with their time-based label. **46 photographs** have no usable capture time and were labelled by eye (`tod_by_eye`).

---

## 4. Curation and preprocessing

About 1,070 files were gathered from the team's phones and shared folders. Curation reduced that to 612:

| Step | Count | Reason |
|---|---|---|
| Collected | ~1,070 | — |
| Exact duplicates removed | — | identical SHA-256 of file bytes |
| Excluded by eye (`excluded_v5.csv`) | **116** | indoor scenes (two were missed; see the audit below), an identifiable person in frame, screenshots, edited `IMG_E` duplicates, and unusable photographs with no GPS |
| Blurry or black night photographs removed (`removed_blurry_night_v7.csv`) | **44** | 42 motion-blurred or out of focus (many shot through a car window), 2 entirely black |
| **Final dataset** | **612** | — |

The blur removal was done on **12 December at about 15:30**, by eye, over all 331 night photographs then in the set, and **before any survey rating had been analysed**. Dark-but-sharp night photographs were deliberately kept: darkness is signal here, blur is not. The removal took out the clearly unusable frames, not every soft one: **many of the remaining night photos still show some motion blur** (for example `7fa4264651`, `19f0da95fb`, `0ca9e6e3b1`). Removing those 44 images is what changed the manifest hash to `a975fb2a612c719f`; the split was declared against that hash (section 7).

**Identifiers.** Each image id is derived from a hash of the original file, so ids are stable across re-runs. Original filenames, the name mapping, and the salt used for rater pseudonyms stay in private storage and are not released (section 8).

**Published copies.** The images raters saw — and the images the model embeds — are resized to 900 px on the long side and re-encoded as JPEG quality 70 with all EXIF, including GPS, stripped. All 612 are published in the public survey repository. 8 of the 612 files are portrait; the rest are landscape files, but 46 of those are portrait photos saved with black bars on both sides (see below).

**Portrait share** (reported as required by Amendment 2): 8 of 612 photographs are portrait, 1.3%. All 8 are **day** photographs, and they fall in Z4 (4) and Z5 (4); no night photograph is portrait, and Z1, Z2, Z3 and Z6 have none. The protocol asked for landscape framing, so these are eight departures from it. That count is of file shape only: the image-quality audit below found another **46 portrait photos saved as landscape files with black side bars** (30 day, 16 night; 28 of them in Z6, 5 in Z4). Raters saw these bars and the model embeds them.

**Embedding preprocessing.** Photographs are padded to a square with the image's own mean RGB colour before resizing to 224×224, rather than centre-cropped. Centre-cropping a portrait photograph would discard the top and bottom of the frame, which is often exactly where the lighting and the sky are. Padding with the image's mean colour rather than black avoids making portrait photographs look darker than they are, which matters because brightness is one of our baselines. This does not help the 46 photos that already carry black side bars in the file itself (above); for those, the bars are part of what raters saw. Cropping the bars from two demo photos raised C3's predictions by 0.12–0.16, so the bars do affect the model; the sensitivity run below shows they do not change the conclusions.

---

## 5. The annotation survey

**Instrument.** A static web page (published from the project's public survey repository) that shows one photograph at a time with a 1–5 scale, writing snapshots to a Google Form every 10 ratings so that a rater who drops out still contributes what they did.

**Consent.** The first screen states the purpose, that participation is voluntary, that responses are anonymous, and that the data will be used in a course project and released in anonymised form. Only raters who affirmatively consented are included (rule R1).

**What a rater is asked.** Gender (woman / man / prefer not to say) and nothing else. No name, no email, no age, no department, no free text.

**Allocation.** Within each zone, day-only, night-only and paired locations are stratified with randomised rounding; single-photo slots are balanced first and pairs fill the rest. Every rater is given **exactly 30 day and 30 night photographs** (598 of the 601 kept raters finished all 60; three stopped early, at 29, 29 and 38 ratings), and **no rater ever sees both the day and the night photograph of the same location** — otherwise a rater's own day rating would anchor their night rating for that spot. The allocation is deterministic in the rater id, so a rater who reloads resumes the same sequence.

**Attention checks.** Two per rater, each an image carrying a visible instruction to select a specific value, placed at median positions 12 and 41 of 62 items.

**Fieldwork.** The survey ran from 12 December to 14 December 2026 and was closed at about 12:00 on 14 December. Recruitment was by the team's own networks on campus: a convenience sample (section 9).

---

## 6. Annotation quality

### Exclusions actually applied

| Rule | Raters dropped |
|---|---|
| R0 research team's own test rater | 1 |
| R1 consent missing | 0 |
| R2 failed **both** attention checks | 2 |
| R4 same rating on every photograph (straight-lining) | 0 |
| R5 fewer than 10 photo ratings | 0 |
| **Raters in / kept** | **604 / 601** |

R0 is an amendment added for this release: the team ran one rater through the live survey themselves on 12 December, on the previous manifest, and a member of the research team is not an independent respondent. That rater is also the only source of ratings for images no longer in the manifest; such ratings are dropped as a separate rule, which removed 0 further ratings once R0 had taken the rater out.

Rules R3 (speeder) and R6 (single rating over 60 s) are **permanently off**: the team decided on 12 December not to record response times at all, so there is no quantity for them to test. This is a real loss — we cannot detect fast random clicking directly — and we note it as a limitation rather than pretending the rules are active.

Nobody was dropped for straight-lining or for too few ratings. The three raters who did not reach the end still gave 29, 38 and 29 ratings, all above the 10-rating floor, so their partial work is kept.

### Coverage (development zones, 504 images)

| Group | min per image | median | max | images with ≥10 ratings |
|---|---|---|---|---|
| Women | 13 | 32.5 | 55 | 504 / 504 |
| Men | 11 | 26 | 42 | 504 / 504 |
| All | 32 | 58 | 89 | 504 / 504 |

Every image clears the pre-registered floor of 10 ratings per group, so no image is dropped for thin coverage.

### Reliability and the noise ceiling (development zones)

Raters of a group are split at random into halves, per-image means are correlated across halves (Spearman), and Spearman–Brown corrects for the halving. The square root of that reliability is the ceiling a perfect model could reach against our noisy observed means. 200 repetitions, drawn deterministically from a fixed seed; because it is a Monte-Carlo estimate, a different draw moves these figures by about +/-0.01.

| Target | Split-half reliability | Noise ceiling | 95% interval |
|---|---|---|---|
| Women's mean | 0.920 | **0.959** | 0.955 – 0.963 |
| Men's mean | 0.868 | **0.932** | 0.924 – 0.940 |
| All-rater mean | 0.929 | **0.964** | 0.960 – 0.968 |
| **Women-minus-men gap** | **0.105** | **0.308** | 0.000 – 0.445 |

The first three rows say the per-group mean ratings are measured well. **The fourth row is the most important number in this dataset.** The per-image *difference* between women's and men's ratings is largely noise: two independent halves of our raters barely agree on which images have the bigger gap. No model trained on these targets can correlate better than about 0.31 with the observed gaps, and the interval reaches down to zero. Any reported ability to predict the gap must be read against that ceiling, and we report the ceiling beside every gap metric rather than only beside the easy ones.

This is a property of the measurement, not a defect introduced later: with roughly 32 women and 26 men per image, each group's mean carries enough sampling error that their difference — a small quantity — is dominated by it.

### Attention-check behaviour

| | Failed | Share | Median position |
|---|---|---|---|
| Check 1 | 19 / 604 | 3.1% | item 12 |
| Check 2 | 32 / 602 | 5.3% | item 41 |
| Both | 2 / 602 | 0.3% | — |

Of the 47 raters who failed exactly one check, 30 failed the later one and 17 the earlier one. That leans toward late-survey fatigue but is not conclusive on its own (sign test p = 0.079). We checked both screens by hand and the wording is equivalent, so wording does not explain the difference. An earlier project note described check 2 as missed "far more" often; the finished data does not support that strength of claim, and the numbers above supersede it.

---

## 7. Splits and leakage prevention

**The split unit is the zone, not the photograph.** A location's day and night photographs always travel together, and whole zones are held out, so neither the same place nor a near-identical view can appear on both sides of the split.

**Test zone Z4, sealed.** Z4 was chosen on **12 December at 13:55**, from the zone report alone — image and location counts, night share, brightness — at a time when no survey rating existed. It was recorded in Amendment 3 before the survey went live at 15:05 that day. The machine-readable declaration was generated on **14 December at 12:19:36 PKT** against manifest hash `a975fb2a612c719f`, *before any rating in this release was parsed*, and uploaded to the project's Drive at 12:20 the same day so that its timestamp is witnessed independently of the repository.

- `data/splits.json` — the declaration (test zone, development zones, LOZO folds, reason, manifest hash, generation timestamp)
- `data/splits.sha256` — `99b903febe18bd8f47492f8acd8f935e436330f2736d8eb1cebb4c0bc8643b3e`

Every later step reloads the manifest, recomputes its hash, and refuses to run if it differs from the one in the declaration. `declare` refuses to overwrite an existing declaration unless forced, and records any forcing in the file itself. The file in this release records `forced: false`.

**Tuning never touches the test zone.** Hyper-parameters are chosen by leave-one-zone-out over the five development zones only. In every development run (interim and final) the test zone is not merely unscored — it is not loaded; it was read once, for the single final evaluation after the freeze. The harness has a dev-only mode that drops the test zone's rows at the moment the manifest is read, with an assertion that no test-zone image reaches any data object, and a test in the suite that spies on every data object built during a run and fails if a single test-zone id appears in any of them, or in any written output.

**Automated leakage checks**, all passing at the time of writing:

| Check | Result |
|---|---|
| No location appears in more than one split | PASS — 0 locations straddle |
| Image ids unique | PASS — 0 duplicates |
| No two images share a file hash | PASS — 0 shared |
| Test zone not among development zones | PASS |
| LOZO folds exactly cover the development zones | PASS |
| No test–development pair with embedding cosine > 0.985 | PASS — 0 pairs, max 0.957 (`results/interim/leakage_checks.md`) |

**One disclosure.** The first run of the ratings pipeline, before the dev-only switch existed, computed a pooled split-half reliability across all six zones. No model, hyper-parameter, metric or exclusion was chosen using it, and every reliability figure quoted in this datasheet and in the report is recomputed over the development zones alone. We record it here rather than leave it unsaid.

---

## 8. What is deliberately not stored or released

Never placed in any repository, public or private:

- the original photographs, at original resolution, with EXIF
- GPS coordinates, compass headings, and capture times
- original filenames and the mapping from them to image ids
- the salt used to derive rater pseudonyms
- the private manifest (`manifest.csv` with location codes and file hashes)
- the raw survey sheet export
- the per-rater `tab_hidden` flag
- the team's own rating sheets, which are not survey data

Never collected at all: rater names, emails, ages, departments, IP addresses, user agents, screen sizes, platforms, languages, time zones, and — by a decision taken on 12 December — response times. The only rater attribute in the release is gender.

**Released** (see section 10): the public manifest (image id, zone, time of day, pair id, zone-estimated flag), the frozen splits and their hash, ratings in long form under salted pseudonyms, per-image per-group rating counts, the frozen embeddings, and the 612 published images.

---

## 9. Limitations

We would rather state these than have them found.

1. **Convenience sample.** Raters are NUST students recruited through the team's own networks over three days. They are not a random sample of campus, let alone of Pakistan. 55.9% are women.
2. **One campus, one season, one week.** Every photograph is from the NUST H-12 campus in December 2026. Nothing here supports claims about other campuses, other cities, or other times of year.
3. **The gap is near the noise floor.** See section 6. This is the binding constraint on the project's headline question, and it was discovered from the data rather than assumed.
4. **Only 18 matched day/night pairs**, against a planned 75% of locations. Night photographs are mostly car-window shots of places the team did not stop at, with stale GPS and no matching daytime view. The day/night effect is therefore estimated *across* locations with zone as a covariate; the 18 pairs are a descriptive within-location check only.
5. **All 18 pairs are cross-device.** In every one of the 18, the day photograph and the night photograph were taken on different phones. So the within-pair day/night comparison is confounded with camera, and we do not use it as evidence on its own.
6. **Camera and time of day are partly confounded generally**, not just in the pairs, because the two rounds were shot on different phones.
7. **Many night photographs were taken from a moving car**, through glass. This affects framing, reflections and sharpness in a way that is not independent of which places are night-photographed.
8. **46 photographs have a zone assigned by eye** because they carry no GPS, and 91 more sit near a zone border. Since zone is the split unit, these are the images whose split membership is least certain. The main analysis includes all 612; a sensitivity analysis repeats the headline results without them (41 of the 46 fall in the development zones, the other 5 in the sealed test zone).
9. **No response times**, so no direct speeder detection (section 6).
10. **Perceived safety is not safety.** These labels record how a place *looks* to a viewer who has never been given context. A well-lit place can be unsafe and a dark one can be fine. Nothing in this dataset should be used to route people, to allocate policing, or to label any location as dangerous.
11. **Gender is self-reported and binary in the released data.** Raters could choose "prefer not to say"; such raters would count toward the all-rater target but toward neither group, because the project's question is specifically about two groups. In the event, none of the 601 kept raters chose it.

---

## 10. Distribution and maintenance

Released in the project repository under `data/`:

| File | Contents |
|---|---|
| `manifest_public.csv` | image id, zone, time of day, pair id, zone-estimated flag |
| `splits.json`, `splits.sha256` | the frozen split declaration and its hash |
| `ratings_long.csv` | one row per rating: salted rater pseudonym, gender, image id, rating |
| `targets.csv` | per image and group: counts 1–5, n, mean, sd, distribution, validity flag |
| `embeddings/emb_clip_b32.npz` | frozen CLIP ViT-B/32 (quickgelu, OpenAI weights) embeddings, keyed by image id |
| `embeddings/emb_dinov2.npz` | DINOv2 ViT-B/14 (`facebook/dinov2-base`) CLS embeddings, same padding (ablation A4) |
| `embeddings/emb_clip_b32_aug.npz` | 10 augmented CLIP copies per development image (ablation A6; flip, crop/zoom 80-100%, rotation up to 5 degrees) |
| `embeddings/emb_clip_b32_robust.npz` | darker, brighter, blurred and JPEG-20 CLIP copies of development images (robustness diagnostic only) |

The CLIP token cache used by ablation A5 (`clip_b32_tokens_pre_last.npz`, about 45 MB) is not committed; `python -m src.part2_embed --what tokens` rebuilds it from the public images.

The 612 images themselves stay in the public survey repository, which the README links to, and are additionally packaged as a single Drive zip with the public manifest.

**Status.** This is the final release. The photographs, ratings, targets, manifest and split are unchanged since the interim (manifest hash `a975fb2a612c719f`, splits sha256 `99b903fe...8643b3e`); only derived embeddings were added. The test zone Z4 was evaluated once, on 20 December 2026, after the final model was frozen; its results are in `results/final_test/`.

**A check made in Part II.** Some daytime photos have low observed ratings (near 2). We confirmed this is not a data fault: the survey scale reads 1 = very unsafe, 5 = very safe; day photos average higher than night photos (3.49 vs 2.37 for women, development zones); brightness correlates with the mean rating at r = 0.71; and the survey records the id from the same manifest entry as the photo shown. Only 6 of 275 development day photos average below 2.5; 4 of the 6 are empty, tree-covered, isolated spots in one part of Z5 (the others are in Z1 and Z6), and each was rated by 52-69 people (30-44 women, 21-29 men).

**Maintenance.** The dataset is frozen. If an error is found, the fix will be recorded as a dated amendment in `PREREGISTRATION.md`, with a new manifest hash, and results will be re-run rather than patched.

### Image-quality audit (Part II, after the freeze)

A review of the final package found photos that the statements above had said were removed. We counted them across all 612 photos with fixed rules (`src/image_audit.py`; results in `results/final_dev/image_audit/`), and left the frozen dataset unchanged:

| kind | count | rule |
|---|---|---|
| portrait photo saved with black side bars | 46 (30 day, 16 night) | both side edges near-black, each over 5 % of the width |
| indoor | 2 | CLIP zero-shot ranking, top 30 viewed by eye: `168681e7ba` (an indoor lobby, in Z4 and in the demo set) and `453970b176` (a view into a building from an open entrance) |
| night photo in the lowest sharpness quartile | 72 | a reproducible stand-in for "visibly blurred", not an exact list |
| any of the above | 117 of 612 | |

**Sensitivity (development zones).** Removing all 97 flagged development photos and retraining C3 and C0 by leave-one-zone-out leaves every conclusion unchanged: C0 still beats C3 on EMD for both groups (C3 − C0 +0.098 [+0.074, +0.122] women, +0.085 [+0.059, +0.108] men, against +0.073 and +0.063 with all photos), and H1 holds (gap +0.592, night widening +0.104, against +0.594 and +0.087).

**People and number plates.** Photos with an identifiable person were excluded by eye. Small, distant people remain in a few photos (for example the seated people in `3800ee4f70`); faces are not recognisable at the published 900-px size. One display copy in the prototype (`app/examples/pairs/e23ec68c52.jpg`) showed a partly readable car number plate; the plate is blurred in that copy.

