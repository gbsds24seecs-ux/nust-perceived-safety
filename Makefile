.PHONY: test reproduce-interim reproduce-final embeddings release clean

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

# Part II: rebuilds every final number (about 1 hour on 4 CPU cores) from data/ plus, for two
# steps, the public survey images (https://github.com/gbsds24seecs-ux/nust-safety-survey):
#   - A5 fine-tunes on a CLIP token cache (43 MB, not shipped). Build it once with
#     `make part2-embeddings`, which needs the images and the CLIP weights.
#   - failure_analysis measures image properties from the images when IMAGES_DIR exists;
#     otherwise it reuses the shipped results/final_dev/failure/image_properties.csv.
# The sealed test zone is evaluated by the third command only, after the freeze (the second command).
# The tag agreement is recomputed from both students' filled worst-50 workbooks.
reproduce-final:
	$(PY) -m src.harness --data $(DATA) --configs C0 C1 C2 C3 A1 A2 A3 A4 A5 A6 F1 --out results/final_dev --boot 2000 --dev-only
	$(PY) -m src.final_model --data $(DATA) --dev results/final_dev --config C3 --out results/final_model
	$(PY) -m src.harness --data $(DATA) --configs C0 C1 C2 C3 A1 A2 A3 A4 A5 A6 F1 --out results/final_test --boot 2000 --no-lozo
	$(PY) -m src.failure_analysis --data $(DATA) --results results/final_dev $(if $(wildcard $(IMAGES_DIR)),--images $(IMAGES_DIR),) --out results/final_dev/failure
	$(PY) -m src.failure_tags --review results/final_dev/failure_review --sheets Fatima=results/final_dev/failure_review/worst50_tags_Fatima.xlsx Gulwarina=results/final_dev/failure_review/worst50_tags_Gulwarina.xlsx --out results/final_dev/failure
	$(PY) -m src.learning_curves --data $(DATA) --lam 0.01 --out results/final_dev/learning_curves
	$(PY) -m src.rater_sensitivity --data $(DATA) --results results/final_dev --out results/final_dev/rater_sensitivity.md
	$(PY) -m src.sensitivity --data $(DATA) --results results/final_dev --out results/final_dev/sensitivity.md
	$(PY) -m src.zone_summary --data $(DATA) --config C3
	$(PY) -m src.demo_selection --data $(DATA) --config C3
	$(PY) -m src.final_figures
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
