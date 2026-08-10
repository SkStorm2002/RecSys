PY := ../vevn_recsys/bin/python
BIN := ../vevn_recsys/bin

.DEFAULT_GOAL := help
.PHONY: help fmt lint types test test-full check ui ui-stub clean

help:  ## Show this help
	@grep -hE '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) \
	  | awk 'BEGIN{FS=":.*?## "}{printf "  \033[36m%-14s\033[0m %s\n", $$1, $$2}'

# --- quality gate ----------------------------------------------------------
fmt:   ## Auto-format
	$(BIN)/ruff format .
	$(BIN)/ruff check --fix .

lint:  ## Lint without fixing
	$(BIN)/ruff check .
	$(BIN)/ruff format --check .

types: ## Type-check (strict on recsys.contracts)
	$(BIN)/mypy

test:  ## Smoke tests only — no artifacts, no GPU, seconds
	$(PY) -m pytest -m smoke

test-full: ## Everything, including tests that need artifacts/ and a GPU
	$(PY) -m pytest

check: lint types test  ## What CI runs

# --- app -------------------------------------------------------------------
ui:       ## Run the Streamlit app against the configured backend
	$(BIN)/streamlit run ui/app.py

ui-stub:  ## Run the UI against the synthetic StubService (no artifacts needed)
	RECSYS_BACKEND=stub $(BIN)/streamlit run ui/app.py

clean:
	find . -type d -name __pycache__ -prune -exec rm -rf {} +
	rm -rf .pytest_cache .ruff_cache .mypy_cache .coverage
