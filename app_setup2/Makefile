# Pipeline stages run in dependency order. Each reads the previous stage's
# artifacts and writes its own — see log_docs/01_ARCHITECTURE.md.
#
# `make` is not installed on the M2; the raw commands are in CLAUDE.md.

PY  ?= python
CFG ?= configs/steam.yaml

.DEFAULT_GOAL := help
.PHONY: help check fmt lint types test prep embed rqvae sasrec sidllm eval ui clean status push pull verify

help:  ## Show this help
	@grep -hE '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) \
	  | awk 'BEGIN{FS=":.*?## "}{printf "  \033[36m%-10s\033[0m %s\n", $$1, $$2}'

# --- quality gate ----------------------------------------------------------
fmt:   ## Auto-format and fix what's fixable
	ruff format .
	ruff check --fix .

lint:  ## Lint without fixing
	ruff check .
	ruff format --check .

types: ## Type-check core/
	mypy

test:  ## Smoke tests — no data, no GPU, seconds
	$(PY) -m pytest -m smoke

check: lint types test  ## What CI runs

# --- pipeline --------------------------------------------------------------
prep:   ## 01 · Steam -> sequences, splits, day-zero holdout
	$(PY) scripts/prep_steam.py --config $(CFG)

embed:  ## 02 · canonical text -> frozen encoder -> item_emb.npy
	$(PY) scripts/build_embeddings.py --config $(CFG)

rqvae:  ## 03 · embeddings -> RQ-VAE -> semantic IDs
	$(PY) scripts/train_rqvae.py --config $(CFG)

sasrec: ## 04 · item-ID SASRec baseline
	$(PY) scripts/train_sasrec.py --config $(CFG)

sidllm: ## 05 · sliding-window SFT -> Qwen3 + LoRA -> trie
	$(PY) scripts/train_sidllm.py --config $(CFG)

eval:   ## 06 · full-catalog metrics for every lane
	$(PY) scripts/evaluate.py --config $(CFG)

# --- artifact sync ---------------------------------------------------------
# Three machines, and /kaggle/working is wiped at session end. `status` is one
# small JSON per stage — run it before pushing, not after wondering.
status: ## Compare local artifacts against the hub
	$(PY) scripts/sync.py status --config $(CFG)

push:   ## Upload artifacts to HF Hub — STAGE=01_prep, or all
	$(PY) scripts/sync.py push $(if $(STAGE),$(STAGE),--all) --config $(CFG)

pull:   ## Download artifacts from HF Hub — STAGE=01_prep, or all
	$(PY) scripts/sync.py pull $(if $(STAGE),$(STAGE),--all) --config $(CFG)

verify: ## Re-hash local artifacts against their manifests (no network)
	$(PY) scripts/sync.py verify --all --config $(CFG)

ui:     ## Streamlit demo (needs artifacts)
	streamlit run ui/app.py

clean:
	find . -type d -name __pycache__ -prune -exec rm -rf {} +
	rm -rf .pytest_cache .ruff_cache .mypy_cache
