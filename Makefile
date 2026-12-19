SHELL := /bin/sh
PYTHON := .venv/bin/python
RUFF := .venv/bin/ruff
SOURCES := src tests benchmarks scripts hatch_build.py

export OPENBLAS_NUM_THREADS := 1
export OMP_NUM_THREADS ?= 4

.PHONY: setup lint typecheck test check web package demo

setup:
	uv sync --locked
	npm --prefix web ci --ignore-scripts --no-audit --no-fund

lint:
	uv lock --check
	$(RUFF) check $(SOURCES)
	$(RUFF) format --check $(SOURCES)
	sha256sum --check assets.sha256

typecheck:
	npm --prefix web run typecheck

test:
	HF_HUB_OFFLINE=1 $(PYTHON) -m pytest -q
	npm --prefix web test

check: lint typecheck test

web:
	npm --prefix web run build

package: web
	uv build
	$(PYTHON) scripts/check_dist.py

demo: web
	./start --demo
