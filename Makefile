.PHONY: test reproduce-interim embeddings release clean

PY ?= python3
DATA ?= data
OUT  ?= results/interim

test:
	$(PY) -m pytest -q tests/
	@command -v node >/dev/null 2>&1 && node tests/test_allocation.js || echo "node not found: skipping allocation tests"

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
