---
name: benchmark-model
description: Run the complete Sepia benchmark for one registered model -- every task of the benchmark, then the cross-scanner robustness evaluation, then the results page. Use it whenever someone asks to benchmark, evaluate or score a model on the whole suite, or to reproduce one model's row of the board. Registering a new model is the `add-model` skill; this one starts once the model is registered.
---

# Benchmark one model on the whole suite

The model must already be registered (the `add-model` skill): its
`leaderboard/models/<key>/model.py`, an entry in
`leaderboard/models/__init__.py:MODELS`, a client config under
`leaderboard/configs/models/`, its block in `leaderboard/configs/master.yaml`
(which `leaderboard/registry.py:MODELS` reads) and its entry, with its
`access`, in `docs/leaderboard/content/model_facts.yaml`. A model without a
block is skipped without an error, so check first:

```bash
.venv/bin/python -m pytest tests/scripts/test_setup_models.py tests/leaderboard/models -q
```

## 1. Data and weights

```bash
make install          # once: uv environment, git-lfs objects, pre-commit
make setup            # datasets (pinned Hub mirrors), configs, model access + weights
make verify-datasets  # optional: hash the downloads against their pins
```

`make setup` reads `.env` (copy `.env.example`): `OUTPUT_DIR` is where the
datasets, features and run outputs go (`<repo>/data/out` unset; an exported
one wins over `.env`), `HF_TOKEN` a Hugging Face token whose
account accepted the gates of the gated models you run. The token is also
what the dataset mirrors and `setup_repo models` ask for, a public model
included.

`make setup` fetches every dataset and the weights of every registered
model. For one model:

```bash
.venv/bin/python -m scripts.setup_repo datasets                 # or --datasets <name> ...
.venv/bin/python -m scripts.setup_repo models --models <model>  # read its Status column
```

## 2. A synthetic dry run first

One pair on synthetic data, in minutes, with no dataset download: MIHIC,
a tile-classification cohort, generated on first use. It proves that the
model file, its weights and its transform reach a result file, for that one
task family only. It does need the model's weights (`make setup` fetched
them; a gated model needs its gate accepted on the Hub):

```bash
uv run --no-sync python leaderboard/benchmark.py \
    --config_path leaderboard/configs/master_fake.yaml \
    --dataset mihic --model <model> --device cpu
```

Every task family, still on synthetic data: one dataset per family (the
seven of `tests/e2e/test_synthetic_benchmark.py:TASK_FAMILIES`). A model without
patch-token output cannot run the three dense families (segmentation,
instance segmentation, point detection; see `add-model`). A large
backbone is slow on a CPU: pass `--device cuda` or `--device mps`.

```bash
for d in mihic lysto_256 hancock msk_lung_pdl1 cish lynsec_256_20X endonuke; do
  uv run --no-sync python leaderboard/benchmark.py \
      --config_path leaderboard/configs/master_fake.yaml \
      --dataset "$d" --model <model> --device cpu
done
```

A synthetic result records `use_fake: true` in its config and never
reaches the page, whatever its flags; its numbers measure nothing.

## 3. Every task of the benchmark

Without `--dataset`, the benchmark runs on every registered dataset
(`leaderboard.registry.DATASETS`) for the model, one after the other:

```bash
uv run --no-sync python leaderboard/benchmark.py \
    --config_path leaderboard/configs/master.yaml --model <model>
```

Or one dataset at a time, which is easier to resume and to spread over
GPUs:

```bash
for d in $(uv run --no-sync python -c \
    "from leaderboard.registry import DATASETS; print(' '.join(DATASETS))"); do
  uv run --no-sync python leaderboard/benchmark.py \
      --config_path leaderboard/configs/master.yaml --dataset "$d" --model <model>
done
```

On a Slurm cluster (`docs/running.md`, "On Slurm"),
`scripts/benchmark_model.slurm <model>` runs everything in one job and
`scripts/benchmark_model_array.slurm <model>` one dataset per array index;
`bash scripts/benchmark_model_array.slurm --array <model>` prints the index
range. Pass the site's account, partition and time as `sbatch` flags.
Where the compute nodes have no network and no `git`:

- cache the datasets and the weights from a login node first, and export
  `HF_HUB_OFFLINE=1` (and `WANDB_MODE=offline` when `wandb` is installed);
- export `BENCH_GIT_COMMIT`, `BENCH_GIT_DIRTY` and `BENCH_GIT_TREE`,
  resolved on the login node, at submission (`sepia/logging.py`). Without
  them a result records `git_commit: null`.

`adel` declares three external tests: `her2match` and the two TUM-HER2
scanner views. The views read the HER2 scanner tile set
(`her2_scanner_tiles`); without it the pair stops with `FileNotFoundError:
Real TUM-HER2-TwoScans data not found`. `--dataset adel --external-test
her2match` runs the rest, but the page drops such a run as a "partial
external-test selection", and the model then has no overall rank.

Each pair writes `final_results.json` and its learning curves under
`$OUTPUT_DIR/results/<dataset>/<model>/<run>/`, with its checkpoints (about
4 GB in all for a ViT-S). It is a run output (format:
`docs/results_format.md`), never into the committed results under
`data/out/results/<dataset>/<model>/`, which only the maintainers write. Features are cached under
`$OUTPUT_DIR/features/`; a cache extracted under another pipeline is
refused by its fingerprint, never silently reused. Do not edit
`master.yaml`, a dataset config, a split or a seed to make a model fit:
the protocol is frozen (`sepia.logging.PROTOCOL_VERSION`), and a result run
under changed settings is not comparable with the board.

## 4. HER2 scanner robustness

The robustness table ranks each model on four metrics: ADEL QWK on the
GT450 and on the AT2 scans (the `adel` run of section 3), QWK agreement
between the two scanners' predictions, and own-slide tile retrieval
Recall@1. The last two:

```bash
# Recall@1 on the scanner tile set (her2_scanner_tiles, section 1)
uv run --no-sync python -m scripts.robustness_eval.evaluate_own_slide \
    --dataset-dir "$OUTPUT_DIR/datasets/her2_scanner_tiles" --model-name <model>
# Agreement, from the newest adel run's predictions on both scanners
uv run --no-sync python -m scripts.robustness_eval.score_agreement --model <model>
```

Both write beside the committed ones, in
`data/out/results/her2_scanner_tiles/`. The tiles are
`SchuefflerLab/tum-her2-twoscans` at the revision pinned in
`scripts/hub_revisions.py`; the account of `HF_TOKEN` needs access to it.
See `docs/running.md#her2-cross-scanner-robustness`.

The two ADEL QWK columns take their intervals from the paired bootstrap
reports in `docs/leaderboard/data/bootstrap-her2-scanner-<date>/`. A new
model joins them by a rerun over every board model's ADEL predictions,
which are not public: a maintainer step. With those copies under
`results_predictions/`:

```bash
uv run --no-sync python scripts/copy_run.py \
    "$OUTPUT_DIR/results/adel/<model>/<run>" --dataset adel --model <model>
for c in her2_scanner_gt450 her2_scanner_at2; do
  uv run --no-sync python scripts/paired_bootstrap.py "$c" --all-pairs \
      --json "docs/leaderboard/data/bootstrap-her2-scanner-<date>/$c.json"
done
make her2-robustness
```

A local run also needs `--allow-unattributed` (section 5). Without a
bootstrap result, `make her2-robustness` leaves the model out (`Skipped
<model>: no paired bootstrap result`). All of this writes into the
checkout: for a preview, `git restore docs/leaderboard/data` and
`git clean -fd data/out/results` undo it.

## 5. The page, with your run

```bash
make page PAGE_FLAGS="--allow-old-protocol --include-live-results --allow-unattributed-live"
```

`--include-live-results` also reads the run outputs, `$OUTPUT_DIR/results`,
where the runs above are; the committed results in `data/out/results/` are
always read. A local run has no frozen copy of its code, which the official
build requires of a current-protocol result: `--allow-unattributed-live`
admits the live tree's runs anyway, while the committed results keep that
filter (`--allow-unattributed` would relax both). The robustness tab reads the HER2 score table. Open `docs/leaderboard/index.html`. The
preview rewrites `docs/leaderboard/index.html` and `docs/leaderboard/data/`:
do not commit them. `git restore docs/leaderboard/index.html
docs/leaderboard/data` brings the official page back; restoring the whole
folder would also undo the model's entries under `content/`. A model with
no result at all is absent from the page, and missing pairs show only in
the `N/M pairs` count.

## Before you call it done

- Every dataset of the dataset registry (`leaderboard.registry.DATASETS`) has a `final_results.json` for the
  model (the page lists the pairs it is missing), and the robustness table is rebuilt from the committed HER2 sources.
- `make test` passes, once the preview page is restored (section 5).
- Report the commit you ran from: a result records `git_commit` and the
  extraction fingerprint, and a dirty tree is flagged as unattributed.
