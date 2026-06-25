# Convenience targets for the Research Paper Q&A project.
# Everything runs against the project venv at .llm/ (see README "Environment notes").

PY  := .llm/bin/python
PIP := .llm/bin/pip
# OMP_NUM_THREADS=1 avoids the faiss-cpu + torch OpenMP segfault on macOS.
PYTEST := OMP_NUM_THREADS=1 .llm/bin/pytest

.PHONY: help install install-dev test lint format precommit hooks index demo clean

help:
	@echo "Targets:"
	@echo "  install      install runtime deps"
	@echo "  install-dev  install runtime + dev deps and pre-commit hooks"
	@echo "  test         run the test suite"
	@echo "  lint         ruff check (no changes)"
	@echo "  format       ruff format (writes changes)"
	@echo "  precommit    run all pre-commit hooks over the repo"
	@echo "  index        build the papers FAISS index"
	@echo "  demo         serve the API + UI on :8000"
	@echo "  clean        remove caches and __pycache__"

install:
	$(PIP) install -r requirements.txt

install-dev:
	$(PIP) install -r requirements-dev.txt
	.llm/bin/pre-commit install

test:
	$(PYTEST)

lint:
	.llm/bin/ruff check src cli tests

format:
	.llm/bin/ruff format src cli tests conftest.py

precommit:
	.llm/bin/pre-commit run --all-files

index:
	$(PY) cli/build_index.py --kb papers

demo:
	.llm/bin/uvicorn src.api.app:app --port 8000

clean:
	find . -path ./.llm -prune -o -name __pycache__ -type d -exec rm -rf {} + 2>/dev/null || true
	rm -rf .pytest_cache .ruff_cache
	@echo "cleaned caches"
