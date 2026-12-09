PYTHON ?= $(shell if [ -x .venv/bin/python ]; then echo .venv/bin/python; elif command -v python3 >/dev/null 2>&1; then echo python3; else echo python; fi)

.PHONY: install dev test lint format api gradio prepare clean

install:            ## Install the full training/audio stack
	$(PYTHON) -m pip install -r requirements-v2.txt

dev:                ## Install the lightweight lint/test environment
	$(PYTHON) -m pip install -r requirements-dev.txt

test:               ## Run the test suite
	$(PYTHON) -m pytest

lint:               ## Static checks (ruff)
	$(PYTHON) -m ruff check src tests scripts

format:             ## Format the code base (ruff)
	$(PYTHON) -m ruff format src tests scripts

api:                ## Start the FastAPI demo on http://127.0.0.1:8000
	$(PYTHON) -m uvicorn src.v2.api:app --reload

gradio:             ## Start the Gradio UI on http://127.0.0.1:7860
	$(PYTHON) -m src.v2.gradio_app

prepare:            ## Audit the corpus and build per-task sub-datasets
	$(PYTHON) -m src.v2.prepare

clean:              ## Remove caches and build artefacts
	rm -rf .pytest_cache .ruff_cache build dist *.egg-info
	find . -type d -name __pycache__ -prune -exec rm -rf {} +
