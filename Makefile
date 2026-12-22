.PHONY: test reproduce-interim reproduce-final post-freeze-checks verify embeddings release clean

PY ?= python3
DATA ?= data
OUT  ?= results/interim

test:
	$(PY) -m pytest -q tests/
	@if command -v node >/dev/null 2>&1; then node tests/test_allocation.js; else echo "node not found: skipping allocation tests"; fi

# Rebuilds every number in results/interim from data/ alone.
# No network, no Drive, no original photographs. The sealed test zone is never loaded.
reproduce-interim:
	$(PY) -m src.harness --data $(DATA) --configs C0 C1 C2 C3 A1 A2 A3 --out $(OUT) --boot 2000 --dev-only
	$(PY) -m src.figures      --data $(DATA) --results $(OUT) --out $(OUT)
	$(PY) -m src.sensitivity  --data $(DATA) --results $(OUT) --out $(OUT)/sensitivity.md
	$(PY) -m src.feature_probe --data $(DATA) --out $(OUT)/feature_probe.md
	$(PY) -m src.exclusions_report --data $(DATA) --results $(OUT) --out $(OUT)/exclusions.json
	$(PY) -m src.leakage_report    --data $(DATA) --out $(OUT)/leakage_checks.md
	$(PY) -m src.verify       --data $(DATA) --results $(OUT) --out $(OUT)/verification.md

# Re-extracts the frozen embeddings from the published survey images.
# Needs network access and the images; not required to reproduce the results above.
IMAGES ?= ../nust-safety-survey/images
MANIFEST ?= ../nust-safety-survey/manifest.json
embeddings:
	$(PY) -m src.extract_embeddings_local --images $(IMAGES) --manifest $(MANIFEST) \
		--out $(DATA)/embeddings --models clip --expect-manifest bd6187bb70f4

clean:
	rm -rf .pytest_cache **/__pycache__

# Part II: rebuilds every final number (about 1 hour on 4 CPU cores) from data/ into a NEW
# folder, $(R)/ (default rebuild/), so the shipped results and the freeze record
# results/final_model/frozen.json are never overwritten. Compare with: diff -r results $(R)
#   - A5 fine-tunes on a CLIP token cache (43 MB, not shipped). It is skipped automatically
#     unless data/embeddings/clip_b32_tokens_pre_last.npz exists (build it once with
#     `make part2-embeddings`, which needs the public survey images and the CLIP weights).
#   - failure_analysis measures image properties from the images when $(IMAGES) exists;
#     otherwise it reuses the shipped results/final_dev/failure/image_properties.csv.
# Re-running the test-zone step here reproduces the single evaluation; it is not a new one.
# Without make (for example on Windows), run the same commands one by one, or just the tests:
#   python -m pytest -q tests
R ?= rebuild
TOKENS := $(wildcard $(DATA)/embeddings/clip_b32_tokens_pre_last.npz)
CONFIGS ?= C0 C1 C2 C3 A1 A2 A3 A4 $(if $(TOKENS),A5,) A6 F1
reproduce-final:
	$(PY) -m src.harness --data $(DATA) --configs $(CONFIGS) --out $(R)/final_dev --boot 2000 --dev-only
	$(PY) -m src.final_model --data $(DATA) --dev $(R)/final_dev --config C3 --out $(R)/final_model
	$(PY) -m src.harness --data $(DATA) --configs $(CONFIGS) --out $(R)/final_test --boot 2000 --no-lozo
	$(PY) -m src.failure_analysis --data $(DATA) --results $(R)/final_dev $(if $(wildcard $(IMAGES)),--images $(IMAGES),) --out $(R)/final_dev/failure
	$(PY) -m src.failure_tags --review results/final_dev/failure_review --sheets Fatima=results/final_dev/failure_review/worst50_tags_Fatima.xlsx Gulwarina=results/final_dev/failure_review/worst50_tags_Gulwarina.xlsx --out $(R)/final_dev/failure
	$(PY) -m src.learning_curves --data $(DATA) --lam 0.01 --out $(R)/final_dev/learning_curves
	$(PY) -m src.rater_sensitivity --data $(DATA) --results $(R)/final_dev --out $(R)/final_dev/rater_sensitivity.md --configs C0 C3 $(if $(TOKENS),A5,) A6 F1
	$(PY) -m src.sensitivity --data $(DATA) --results $(R)/final_dev --out $(R)/final_dev/sensitivity.md
	$(PY) -m src.zone_summary --data $(DATA) --dev $(R)/final_dev --test $(R)/final_test --config C3 --out $(R)/final_model/zone_summary.csv
	$(PY) -m src.demo_selection --data $(DATA) --test $(R)/final_test --config C3 --bundle $(R)/final_model --out $(R)/final_model/demo_set.csv
	$(PY) -m src.final_figures --dev $(R)/final_dev --test $(R)/final_test --out $(R)/figures
	$(MAKE) post-freeze-checks R=$(R)

# Exploratory checks added after the freeze (development zones and saved predictions only).
post-freeze-checks:
	$(PY) -m src.epochs_check --data $(DATA) --out $(R)/final_dev/epochs_check
	$(PY) -m src.image_audit --data $(DATA) $(if $(wildcard $(IMAGES)),--images $(IMAGES),) --out $(R)/final_dev/image_audit
	$(PY) -m src.z4_followup --data $(DATA) --out $(R)/final_test/followup_comparisons.md

# Recomputes 68 headline numbers from the shipped predictions and raw ratings (no retraining).
verify:
	$(PY) -m src.verify_final --data $(DATA)

# A5 token cache and the other Part II embeddings (DINOv2, augmented and perturbed copies).
# Needs the public survey images and network access for the model weights.
part2-embeddings:
	$(PY) -m src.part2_embed --images $(IMAGES) --manifest $(MANIFEST) --data $(DATA) --out $(DATA)/embeddings --what check dino aug robust tokens

# Prototype latency on this machine (writes results/final_model/latency.json).
latency:
	$(PY) -m src.latency --image $(IMAGES)/7fa4264651.jpg

# Unfamiliar-input flag on the survey's attention-check screens and two synthetic inputs.
ATTENTION ?= ../nust-safety-survey/attention
unfamiliar-checks:
	$(PY) -m src.unfamiliar_checks --attention $(ATTENTION)
