# Pre-registration: hypotheses and analysis plan

Project: Predicting women's and men's perceived safety of NUST campus locations from photos
Saved to Drive: 2026-12-06, before any photos, ratings or models exist.
It measures perceived safety only, not actual safety.

## Research question
Does predicting separate rating distributions for women and men with an ordinal loss generalize to unseen campus zones better than a single mean safety score?

## Hypotheses
- H1: women's ratings are lower than men's, with a larger gap at night.
- H2: the group-aware model beats the single-score model on the held-out zone.
- H3: the ordinal (squared EMD) loss helps beyond group conditioning alone.
If H1 shows no gap beyond noise, the premise fails and that is reported as a negative result.

## Data and exclusion rules (fixed before collection)
- Rater excluded if: fails both attention checks, averages under about 2 seconds per image, or gives the same answer on all images.
- "Prefer not to say" raters are kept for image means but excluded from group analysis.
- A group's metrics use only images with at least 10 valid ratings from that group; the number of dropped images is reported.
- No group is reported below a minimum size.

## Splits
- The zone is the split unit. The test zone is chosen before any ratings exist, with a mix of good and bad spots. The manifest hash is recorded before the survey opens.
- Hyperparameters, including lambda, are tuned only with leave-one-zone-out on the development zones.

## Configurations and ablations
C0 mean by day/night; C1 brightness regression; C2 frozen CLIP single shared head on mean target; C3 proposed (shared head + group residual, squared EMD).
A1 no group conditioning; A2 cross-entropy instead of EMD; A3 independent group heads; A4 DINOv2 instead of CLIP; A5 fine-tune last block.

## Metrics and uncertainty
Per-group Spearman and MAE of the mean rating; error in the female-male gap; EMD and spread correlation for distribution models. 95 percent location-level bootstrap intervals, shown beside the split-half noise ceiling (Spearman-Brown corrected). 5 seeds (3 for A5).

## Failure analysis plan
Residuals by zone, day/night, brightness and group; worst-50 review with a fixed cause list; root causes tested against untagged images with bootstrap intervals; shortcut check by brightness perturbation; one fix chosen from development-zone failures only.

## Amendment 1 (2026-12-09, before any real photo or rating exists)
Written while building the analysis code on synthetic data; no real data had been seen.
- Photo target raised to 500+ images (instructor requirement); about 445 raters at 60 photos each.
- Two exclusion rules made explicit: a rater with fewer than 10 photo ratings is dropped (dropout), and a single rating with response time over 60 s is dropped (that rating only). Tab-switch ratings are kept and reported.
- "Excluded from group analysis" for prefer-not-to-say means they count only in the all-rater target.
- The noise ceiling printed beside Spearman scores is sqrt(rho), where rho is the Spearman-Brown corrected split-half reliability; rho is reported too.
- Lambda is chosen by mean EMD (ground distance |i-j|) over the leave-one-zone-out folds of the development zones, seed 0, grid {0, 0.001, 0.01, 0.1, 1}.
- Test-zone predictions are averaged over the 5 seeds before metrics; the seed-to-seed SD is reported beside each metric. Model differences (C3 minus C2 and the ablations) use paired location-bootstrap intervals (2000 resamples).
- H2 is supported if C3 minus C2 has a 95% interval below zero for gap error and no worse Spearman for either group. H3 is supported if C3 minus A2 has a 95% interval below zero for EMD for at least one group.

## Amendment 2 (2026-12-11, before any real photo or rating has been processed)
Saved to Drive 2026-12-11 09:25 UTC. Full text in the project Drive folder.
- Interim (14 Dec): results are leave-one-zone-out on the development zones only (dev-only mode). The test zone is declared before ratings exist, is not loaded or scored, and stays sealed until the final run.
- New ablation A6, data augmentation, for the final only. Allowed: horizontal flip, mild crop and zoom (80-100%), rotation of a few degrees. Not allowed: brightness, contrast or colour changes, generated or edited images. Augmentation applies to training zones only; a copy stays in its original's zone and location; copies inherit the original's ratings and do not count toward rating counts, the 10-ratings rule, the noise ceiling or the bootstrap; evaluation uses original images only. A6 is C3 plus augmentation, compared with C3 by the same LOZO protocol, 5 seeds and paired location bootstrap. It is reported whether or not it helps.
- Zero-shot ratings from a general-purpose vision-language model are an extra comparison baseline only, produced before any human rating is viewed, from the anonymised survey images, and never entering training data.
- Portrait photos are accepted. Embeddings pad any non-square image to a square (no centre crop) so the model sees the whole photo the rater saw. The portrait share is reported by zone and by day or night.

## Amendment 3 (2026-12-12, before any survey rating exists)
Saved to Drive 2026-12-12 09:30 UTC, before the survey went live at 15:05 PKT the same day. Full text in the project Drive folder.
- Photo set at that time: 656 images at 638 locations; 325 day, 331 night. Only 18 locations have a matched day and night photo (planned: 75%). Manifest hash ce416df3659f0957, manifest version 9cafe128582e.
- Design: the day/night effect is estimated across locations, with zone as a covariate. The 18 pairs are reported only as a descriptive within-location check. H1 and the model comparisons are unchanged. Raters never see both photos of one location.
- Test zone: Z4 (food and social), then 122 images at 116 locations; 6 of the 18 pairs. Chosen on zone-report counts only. Z1 and Z5 rejected as too large, Z2 and Z3 as too small and night-heavy, Z6 for having no pairs. Sealed until the final run; the interim uses development zones only (Amendment 2).
- Zones assigned by nearest campus landmark, with Z6 when no landmark is within 150 m. 46 photos without GPS have estimated zones and are flagged; results are reported with and without them.
- Day means any daylight until civil dusk (17:35 PKT), with a dusk flag after 17:05.
- Per-rater day/night balance is kept by stratifying within each zone.

## Amendment 4 (2026-12-14, written on the day of the interim run)
This amendment is written **after** the survey closed and therefore after rating values existed. Each item below was decided at the time stated in it, before any rating was analysed; what happens on 14 December is only that they are written into the pre-registration. Nothing here is backdated, and nothing here was chosen after seeing a result.

1. **44 night photographs removed (12 December, about 15:30 PKT).** All 331 night photographs then in the set were reviewed by eye; 42 were motion-blurred or out of focus (many shot through a car window) and 2 were entirely black. Dark but sharp photographs were kept, because darkness is signal and blur is not. The set went from 656 images at 638 locations to **612 images at 594 locations**, and the manifest changed from version 9cafe128582e / hash ce416df3659f0957 to **version bd6187bb70f4 / hash a975fb2a612c719f**. Test zone Z4 went from 122 images at 116 locations to 108 at 102; the zone itself was not reconsidered. This happened before any survey rating had been analysed.
2. **Allocation changed to 30 day plus 30 night per rater** (12 December), stratified within zone with randomised rounding, so that each rater's day/night balance is even and no rater sees both photographs of one location. Superseded the earlier unbalanced allocation.
3. **The survey went live on 12 December at 15:05 PKT without the planned simulated-load test**, at the team's direction. The first live response was instead checked by hand and was correct.
4. **Response time is not recorded** (final decision 12 December, 18:28 PKT). The survey sends null for response time and no device data was ever collected. Consequently the pre-registered rules **R3 (speeder, mean under 2 s) and R6 (single rating over 60 s) are permanently inactive**. This removes our only direct check for fast random clicking; it is reported as a limitation rather than quietly dropped.
5. **New exclusion R0, the research team's own test rater.** The team ran one rater through the live survey themselves on 12 December at 15:19-15:21, on the previous manifest. A member of the research team is not an independent respondent, so this rater is excluded. The same rule drops any rating of an image that is no longer in the manifest; in the event, all 3 such ratings came from this rater, so it removed nothing further.
6. **The survey closed on 14 December at about 12:00 PKT.** Final counts: 4,217 snapshot rows, 604 raters, 601 of them finished. After exclusions (R0 one rater, R2 two raters), **601 usable raters - 336 women and 265 men - and 35,976 photo ratings**. No rater was excluded for straight-lining or for fewer than 10 ratings.
7. **Correction to an earlier internal note.** A project handoff stated that one rater was excluded for giving fewer than 10 ratings and that 602 raters were usable. Neither is right for the final export: no rater gave fewer than 10 ratings (the three who did not finish gave 29, 38 and 29), and the usable count is 601. The figures in item 6 are what the code produces from the closed survey and supersede the note.
8. **Disclosure about the noise ceiling.** The first run of the ratings pipeline, before the dev-only switch existed, computed split-half reliability pooled over all six zones, which includes the sealed test zone. No model, hyper-parameter, metric or exclusion was chosen using it. Every reliability and noise-ceiling figure reported in the interim submission is recomputed over the development zones alone.
9. **The test-zone declaration file** was generated on 14 December at 12:19:36 PKT against manifest hash a975fb2a612c719f, before any rating in this release was parsed, and uploaded to Drive at 12:20 PKT so that its time is witnessed outside the repository. It records `forced: false`.

## Amendment 5 (2026-12-20, before any Part II result exists)
Written on 20 December 2026 at about 16:30 PKT and saved to Drive the same day. Every item below is fixed before the result it governs is computed. The interim development results (C0-C3, A1-A3) were already known when this was written; nothing here changes them.

1. **Remaining ablations, unchanged in definition.** A4: DINOv2 ViT-B/14 (`facebook/dinov2-base`) embeddings of the same 900-px images with the same mean-RGB square padding, all else as C3. If it cannot be run it is reported as not completed, never substituted. A5: C3 with the last CLIP ViT-B/32 transformer block and final projection fine-tuned (learning rate 1e-5 for the block, 1e-3 for the head), 3 seeds. A6: C3 plus training-zone augmentation exactly as in Amendment 2 (horizontal flip, crop/zoom 80-100%, rotation up to 5 degrees; no brightness, contrast or colour changes), 10 augmented copies per training image, 5 seeds.
2. **Same protocol for every new configuration.** Lambda from {0, 0.001, 0.01, 0.1, 1} by LOZO mean EMD over the development zones; pooled seed-averaged out-of-fold predictions; paired location bootstrap with 2,000 resamples; per-fold results reported.
3. **F1, one development-driven fix.** C3's output is anchored on the training-fold day/night distribution of each group (C0) and the network learns only a residual on the logits of that anchor; everything else as C3. Adoption rule: F1 replaces C3 as the final model only if its paired-bootstrap EMD difference against C3 has an interval entirely below zero for both groups **and** neither group's Spearman difference has an interval entirely below zero. Otherwise F1 is reported as a null result and C3 stays the final model. C0 is shown beside both.
4. **L1, learning curves.** C0 and C3 retrained on 25, 50, 75 and 100% of each LOZO fold's training locations (sampled by location, seeded), 5 seeds. A second curve keeps all locations and subsamples raters per image to 25, 50 and 75%.
5. **Within-day and within-night ranking (exploratory in origin).** Before this amendment, a check on the saved interim predictions suggested that almost all ranking signal is day versus night. That check is post hoc. It is now made a formal analysis: Spearman within day and within night for every configuration and group, with location-bootstrap intervals; the same after removing zone means; and a residual test of whether CLIP-based predictions correlate with ratings after day/night and zone means are removed.
6. **Failure review.** The 50 development images with the largest C3 out-of-fold error (mean over groups of the absolute error in mean rating) are tagged independently by both students against a fixed list: low illumination, harsh backlighting, occlusion, visual clutter, sparse or isolated setting, ambiguous context, camera artefact or blur, mismatch between visible cues and ratings. Rater disagreement is computed from the rating distributions, not tagged. Agreement is reported as Cohen's kappa per tag; disagreements are reconciled by discussion. Each leading tag is then tested on tagged versus untagged development images with location-bootstrap intervals. A tag is a hypothesis, not a proven cause.
7. **Robustness.** Darker (x0.6), brighter (x1.4), Gaussian-blurred (radius 2) and JPEG quality-20 copies of the development images are embedded and passed through each trained model. These copies are diagnostic only and never enter training.
8. **Calibration and spread.** Predicted against observed rating spread, and a reliability diagram for the predicted distributions, on development folds.
9. **Sensitivity analyses added.** A rater-aware bootstrap (raters resampled within group, predictions fixed) and the H1 gap after centring each rater on their own mean. The location bootstrap stays primary.
10. **The single test-zone run.** After every model, hyper-parameter, preprocessing step and the F1 decision are frozen and committed, and the frozen configuration's hash is saved to Drive, Z4 is evaluated once. Nothing is changed afterwards on the basis of Z4; anything later is labelled exploratory.
11. **Prototype rules.** The unfamiliar-input flag fires when the mean cosine distance to the 5 nearest training embeddings exceeds the 95th percentile of held-out-zone distances across the LOZO folds (development data only). Demonstration images are a seeded random sample of 10 Z4 photographs stratified by day and night, plus the 3 best and 3 worst Z4 predictions, plus any image the examiner chooses. Zone maps suppress any zone-time cell with fewer than 10 images.
12. **Zero-shot vision-language baseline (Amendment 2).** It was never produced before human ratings existed, so under Amendment 2's own condition it cannot be produced now. It is reported as not done.
