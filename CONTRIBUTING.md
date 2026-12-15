# Contributing

Feeling lazy? [Ask Claude to benchmark your model](.claude/skills/benchmark-model/SKILL.md).

## Getting your model onto the leaderboard

We invite you to run the benchmark yourself with your model and integrate
them in a new PR. We will reproduce your numbers on our side with our hardware,
so that the leaderboard only shows numbers we ran ourselves.

### 1. Score your model

Register the backbone by following
[adding_a_model.md](docs/adding_a_model.md) then run:

```bash
# Start with a cheap dataset, e.g. "endonuke"
uv run python leaderboard/benchmark.py --dataset endonuke --model your_model

# On all datasets at once
uv run python leaderboard/benchmark.py --model your_model
```

Each run writes a new run output:

```bash
<OUTPUT_DIR>/results/<dataset>/<model>/[<extract_mode>/]benchmark/<YYYYMMDD_HHMMSS>/final_results.json
```
`OUTPUT_DIR` defaults to `data/out`, see [results_format.md](docs/results_format.md).
**It is not a committed result: those live in `data/out/results/<dataset>/<model>/` and only the maintainers write them**.


### 2. Open an issue

In which you include:

- **For a model hosted on Hugging Face, the repo id**, and, optionally, the
  snapshot your local Hub cache resolved when you ran it
  (`~/.cache/huggingface/hub/models--<org>--<name>/refs/main`).
- **A link to the paper, preprint or model card**, and the licence of the
  weights.
- **Your `final_results.json` files**, exactly as the runs wrote them, with
  the datasets they cover and the hardware.
- **The diff that registers the model.** A pull request is welcome but not
  required; it must not touch `data/out/results/` or `docs/leaderboard/`, which are
  generated from our runs.

### 3. What happens next

We perform the full run, replicate your results and update the leaderboard.


## Reporting a problem with the benchmark

Open an issue for any problem with the benchmark, a published number you
believe is wrong included: say what you ran, what you expected and what
you got, or name the (dataset, model) pair and why. Each file under
`data/out/results/` records the configuration, code commit and protocol
version that produced it ([results_format.md](docs/results_format.md)).

## Development

```bash
make install           # base dependencies, git-lfs pull, pre-commit hooks
make install-bench     # every extra the benchmark needs at run time
make test              # the suite, excluding tests marked `network`
make pre-commit-checks # ruff (lint and format) and mypy, as the hooks run them
```

Install Git LFS before `make install`: the split manifests under `data/in/`
and the committed results are LFS files.

**A change that alters a benchmark number, a split, a seed or a metric changes the protocol (`sepia.logging.PROTOCOL_VERSION`): state it in the pull request.**

### Synthetic tests

`tests/e2e/test_synthetic_benchmark.py` runs the benchmark CLI on
`master_fake.yaml` with `tiny_backbone`, one dataset per task family, from
an empty tree. Each run must write a `final_results.json` that holds the
family's primary metric and is recorded as a run on synthetic data. The
test is marked `slow`, so `make test` skips it, and
`.github/workflows/synthetic-benchmark.yml` runs it:

```bash
uv run pytest tests/e2e -m slow -v
```

### The documentation

The documentation site is built from `docs/` and `mkdocs.yml`, with the
`docs` dependency group only. `docs/hooks.py` puts the leaderboard on its
Leaderboard page and serves this file as its Contributing page.

```bash
uv run --only-group docs mkdocs serve --livereload  # live preview at http://127.0.0.1:8000/
uv run --only-group docs mkdocs build --strict      # what CI runs; writes site/
```

`.github/workflows/docs.yml` builds the site on every pull request that
touches it and deploys it to GitHub Pages on every push to `main`.

The README copies the dataset and task tables of `docs/datasets.md` and
`docs/tasks.md`, the Models page's table, and the version from
`sepia/__init__.py`. After changing one of them, refresh the README
(`make test` fails until you do):

```bash
uv run python scripts/build_readme.py --write
```

## Licence

The repository is released under CC BY-NC 4.0 license, see [`LICENSE`](LICENSE). Model weights and
datasets keep their own licences, set by their providers.
