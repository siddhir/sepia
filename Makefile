.PHONY: help install install-wandb install-scripts install-huggingface install-bench install-ci install-ci-test setup verify-datasets test page page-preview bootstrap her2-robustness pre-commit-checks

# `uv sync --extra X` installs the extras it names and removes the others:
# name all you need in one sync, as install-bench does.

## help: list the targets
help:
	@sed -n 's/^## /  make /p' $(MAKEFILE_LIST)

## install: dev environment (dev group, huggingface extra, Git LFS files, pre-commit hooks)
# git-lfs first: the split manifests under data/in/ are LFS files. The
# huggingface extra too: the model files import timm and transformers.
install:
	@command -v git-lfs >/dev/null 2>&1 || { \
	  echo "ERROR: git-lfs is not installed, and this repo needs it."; \
	  echo "  macOS:  brew install git-lfs"; \
	  echo "  Debian: sudo apt-get install git-lfs"; \
	  echo "  conda:  conda install -c conda-forge git-lfs"; \
	  echo "Then re-run 'make install'."; \
	  exit 1; }
	uv sync --group dev --extra huggingface
	git lfs install --local
	git lfs pull
	uv run pre-commit install

## install-wandb: the wandb extra only
install-wandb:
	uv sync --extra wandb

## install-scripts: the scripts extra only (downloads, preprocessing)
install-scripts:
	uv sync --extra scripts

## install-huggingface: the huggingface extra only
install-huggingface:
	uv sync --extra huggingface

## install-bench: every extra the benchmark needs to run
install-bench:
	uv sync --extra scripts --extra huggingface --extra conch --extra wandb

## install-ci: the dev group (lint)
install-ci:
	uv sync --group dev

## install-ci-test: the dev group and the extras the test suite imports
install-ci-test:
	uv sync --group dev --extra scripts --extra huggingface

## setup: download the datasets, check configs and model access, cache weights, smoke test
setup:
	uv run --extra scripts --extra huggingface python -m scripts.setup_repo all

## verify-datasets: hash the downloads against their pinned Hub revisions
verify-datasets:
	uv run --extra scripts --extra huggingface python -m scripts.setup_repo verify-datasets --rehash

## test: the suite, without the `network` tests
# BENCH_MIN_TESTS fails a run that collects too few tests (tests/conftest.py),
# so a collection error cannot silently empty the suite.
test:
	BENCH_MIN_TESTS=1500 uv run --no-sync pytest -v -m "not network" --continue-on-collection-errors

## page: rebuild docs/leaderboard/ from the committed data/out/results/ (PAGE_FLAGS passes more)
# e.g. PAGE_FLAGS="--include-live-results", --allow-unattributed,
# --allow-unattributed-live.
PAGE_FLAGS ?=
page:
	uv run --no-sync python -m docs.leaderboard.build_data $(PAGE_FLAGS)
	uv run --no-sync python -m docs.leaderboard.build_page

## page-preview: the page as one self-contained file, /tmp/sepia-preview.html
page-preview: page
	uv run --no-sync python -m docs.leaderboard.build_page --embed-assets --out /tmp/sepia-preview.html

## bootstrap: test-set intervals and paired tests for every board column (results_bootstrap/)
# BOOTSTRAP_FLAGS passes more: --jobs 8, --skip-missing, --allow-old-protocol,
# --allow-unattributed. CPU-bound and long: run it on a compute node.
BOOTSTRAP_FLAGS ?=
bootstrap:
	uv run --no-sync python scripts/paired_bootstrap.py --all-columns $(BOOTSTRAP_FLAGS)

## her2-robustness: rebuild the public four-metric HER2 scanner rank table
her2-robustness:
	uv run --no-sync python -m docs.leaderboard.build_her2_robustness

## pre-commit-checks: ruff and mypy, as the pre-commit hooks run them
pre-commit-checks:
	uv run pre-commit run --all-files
