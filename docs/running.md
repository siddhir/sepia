# Running the benchmark

The [quickstart](quickstart.md) runs one pair on synthetic data and four on
real data. This page sets up every dataset and model, runs any pair or the
whole benchmark, and describes the configuration a run is built from. What
a run writes is described in [Results format](results_format.md).

## Setting up

To install the dependencies and setup the benchmark:

```bash
make install-bench
make setup
```

`make setup` executes these five steps in order:

1. `env` checks uv and git-lfs and pulls the Git LFS files (the split
   manifests and the committed results). It creates `.env` if there is
   none, asks for a missing `HF_TOKEN`, and fills in a missing `OUTPUT_DIR`
   (the checkout's `data/out`) and `HF_HOME` (`<OUTPUT_DIR>/hf_home`).
2. `datasets` downloads every dataset into `<OUTPUT_DIR>/datasets/<name>`.
3. `configs` checks that every dataset client config reads what was
   downloaded. It rewrites no dataset config. It sets `use_fake: false` in
   `master.yaml` if it is not already. With `--device cpu` (or `mps`) it
   also sets the device and `pin_memory` of the model client configs, for a
   machine without CUDA.
4. `models` checks your Hugging Face access and caches the weights of
   every model, each repository at its current head (nothing is pinned).
   It reports each gated model it cannot reach and goes on.
5. `smoke-test` runs `tiny_backbone` on a downloaded dataset.

The all-datasets setup includes the TUM-HER2-TwoScans tiles
(`SchuefflerLab/tum-her2-twoscans`), which need access granted to the account
of your `HF_TOKEN`. For an ADEL run with HER2Match only, download ADEL and
HER2Match and select that external set explicitly:

```bash
uv run python -m scripts.setup_repo datasets --datasets adel --datasets her2match
uv run python leaderboard/benchmark.py --dataset adel --model stainnet_b --external-test her2match
```

The benchmark defaults to every external test declared in the master config;
a subset run records both the declared and evaluated external sets. Such a run can be inspected locally. A complete run supplies the leaderboard scores.

Each step is also a subcommand:

```bash
# After adding a missing HF_TOKEN to .env:
uv run python -m scripts.setup_repo models --models uni
# Hashes the downloads against their pinned revisions; downloads nothing.
uv run python -m scripts.setup_repo verify-datasets --rehash
```

## Downloading one dataset

`scripts/download/` holds one module per download. `make setup` runs them
all, and each also runs alone:

```bash
uv run python -m scripts.download.mihic --output-dir <OUTPUT_DIR>/datasets/mihic
uv run python -m scripts.download.cish download --output-dir <OUTPUT_DIR>/datasets/cish
```

- `mihic` and `her2_ihc_40x` download the authors' release from Zenodo
  and check its published md5. The first benchmark run builds
  the `metadata.csv` of these two beside the downloaded images.
- Every other module downloads a Hugging Face mirror at the revision pinned
  in `scripts/hub_revisions.py`. The wearewaiv mirrors' Hub history was
  squashed to one commit on 10 December 2026, with every data file unchanged:
  a download recorded at the commit pinned before is kept and verified as it
  is (`SQUASHED_REVISIONS`), so its features cache stays valid.

Each dataset's source, licence and splits are on the
[Datasets](datasets.md) page.

## Running pairs

To run all pairs of datasets and registered models:

```bash
# Every registered dataset (leaderboard/registry.py) with every registered model
uv run python leaderboard/benchmark.py
```

To run on specific datasets and/or models:

```bash
# One dataset, every registered model
uv run python leaderboard/benchmark.py --dataset mihic

# One (dataset, model) pair
uv run python leaderboard/benchmark.py --dataset mihic --model h0_mini

# Another master config, here the synthetic one
uv run python leaderboard/benchmark.py \
    --config_path leaderboard/configs/master_fake.yaml \
    --dataset her2_ihc_40x --model tiny_backbone
```

All (dataset, model) pairs follow the same 3 steps:

1. **Generation.** On real data it checks that the download is there.
   When the data is missing, it stops with the command that fetches it.
   Under `use_fake: true` it writes synthetic data instead.
2. **Feature extraction**, on the offline entries only. The frozen
   backbone runs once over every tile, and the features are cached in
   `<OUTPUT_DIR>/features/<dataset>/<model>/<extract_mode>/features.h5`
   (see [The feature cache](#the-feature-cache)).
3. **Benchmark.** The heads are trained and scored. Each run writes a new
   directory under `<OUTPUT_DIR>/results/`, described in
   [Results format](results_format.md).

**`OUTPUT_DIR` places the datasets, the features and the run outputs. See [Where the files go](quickstart.md#where-the-files-go) for details.**

### Caching the backbone on evaluation passes

On the online entries, the frozen backbone reruns on the same validation
images at every epoch. To run it once per batch instead, set
`BENCH_EVAL_CACHE_GB` to the host memory the cache may use, in GB:

```bash
BENCH_EVAL_CACHE_GB=20 uv run python leaderboard/benchmark.py --dataset cish --model h0_mini
```

The results do not change. Batches past the cap are recomputed, so a small
cap only saves less. The size needed depends on the backbone: RudolfV-2 on
`cish`'s validation split needs about 155 GB, a ViT-L/14 about a sixth.

### On Slurm

To benchmark one model from the checkout root:

- `scripts/benchmark_model.slurm` runs all 18 trained datasets and their declared external tests in one job.
- `scripts/benchmark_model_array.slurm` runs one parent dataset per index. Its `--array` option prints the range, currently `0-17`.

The [HER2 robustness evaluation](#her2-cross-scanner-robustness) runs separately.

Supply account, partition, CPU, memory and time as `sbatch` flags; `%4`
limits concurrent tasks. Export `SEPIA_PYTHON` to override the default
`<checkout>/.venv/bin/python`.

## Runtime

For one model, allow the following elapsed time to run all 18 trained
datasets and their declared external tests sequentially on one NVIDIA A100.
These rounded planning ranges come from completed A100 jobs and do not
include the GT450 and AT2 scanner evaluations.

| Backbone | Approximate elapsed time for one model |
|---|---|
| ViT-S | 15–25 hours |
| ViT-B | 15–30 hours |
| ViT-L | 15–30 hours |
| ViT-H | 20–40 hours |
| ViT-g | 25–80 hours |

The reference setup is Jean Zay's A100 partition, with **one A100 SXM4
GPU, 80 GB VRAM, approximately 60 GB host RAM and 8 physical CPU cores
per dataset job**. Each node has eight A100s, 512 GB host RAM and two
AMD EPYC 7543 processors, with 64 physical cores in total.
See the [IDRIS hardware guide](https://www.idris.fr/media/eng/ia/guide_nouvel_utilisateur_ia-eng.pdf).

The ranges assume that datasets and model weights have already been
downloaded to shared Lustre storage. They cover the dataset jobs' setup,
feature extraction where needed, learning-rate search, head training and
test scoring. Downloading, queue waiting, retries, the separate
[HER2 cross-scanner robustness evaluation](#her2-cross-scanner-robustness) and bootstrap analysis add
elapsed time. The runs behind these ranges reused some feature caches, so a first
run with empty caches can take longer. Reusing matching cached features
can shorten later runs.

Patch size, feature dimensions, online versus cached extraction, storage
throughput and data-loader workers affect runtime as well as backbone
size. Allow more time for small-patch and high-resolution models. Running
dataset jobs concurrently shortens turnaround according to the available
resources and the longest dataset job.

## HER2 cross-scanner robustness

The robustness table ranks each model on four equally weighted metrics:
ADEL QWK on the GT450 and on the AT2 scans of TUM-HER2-TwoScans, QWK
agreement between the two scanners' predictions, and own-slide tile
retrieval Recall@1. The tiles are `SchuefflerLab/tum-her2-twoscans`; the
account of `HF_TOKEN` needs access to it.

```bash
# 1. Data (skip if `make setup` already ran)
uv run python -m scripts.setup_repo datasets --datasets adel --datasets her2_scanner_tiles

# 2. ADEL run: also scores GT450 and AT2 (metrics 1 and 2)
uv run python leaderboard/benchmark.py --dataset adel --model <model>

# 3. Agreement QWK, from that run's predictions (metric 3)
uv run python -m scripts.robustness_eval.score_agreement --model <model>

# 4. Own-slide retrieval Recall@1 (metric 4)
uv run python -m scripts.robustness_eval.evaluate_own_slide \
    --dataset-dir $OUTPUT_DIR/datasets/her2_scanner_tiles --model-name <model>
```

Steps 3 and 4 write `score_agreement_<model>.json` and
`retrieval_metrics_<model>.json` to `data/out/results/her2_scanner_tiles/`.
The published table (`docs/leaderboard/data/her2_robustness.csv`,
`make her2-robustness`) also needs the model in the paired bootstrap
reports, a maintainer step (section 4 of
`.claude/skills/benchmark-model/SKILL.md`).

ADEL, HER2Match and both scanner columns use the same H100-fitted heads.
Their intervals come from the bootstrap reports in
`docs/leaderboard/data/bootstrap-*-2026-12-08/`, whose `SOURCE.md` give the
runs, the resampling units and the draws. To check
`docs/leaderboard/data/test_intervals.csv` against them:

```bash
uv run python -m docs.leaderboard.build_intervals --check \
  --interval-ledger docs/leaderboard/data/interval-ledger-2026-11-30/intervals.csv \
  docs/leaderboard/data/bootstrap-her2-scanner-2026-12-08 \
  docs/leaderboard/data/bootstrap-adel-her2match-h100-2026-12-08
```

A scanner tile cache is fingerprinted with the model's effective
transform, extraction mode, precision, tile-cache code and HER2 reader
source; a cache without these stamps is refused and must be rebuilt.

## What's next?

To add and benchmark your model, please go to [Adding a model](adding_a_model.md). For further details on the benchmark yaml configuration design, go to the next section.

## Configuration

Every object a run builds is named in YAML by its module (`source`) and its
class (`type`), and `sepia.utils.GenericBuilder` instantiates it. The
builder passes shared objects, such as the device and the task, to the
constructor parameters of the same name. Two YAML tags resolve paths:
`!path` against the directory of the YAML file, and `!output` against
`OUTPUT_DIR`.

### How a pair's config is merged

`leaderboard/benchmark.py` (`_build_dataset_config`,
`_build_pipeline_config`) merges five layers, lowest priority first. Each
layer overrides the ones before it. Dictionaries merge key by key. Every
other value, lists included, is replaced
(`sepia.utils.deep_merge_replacing_lists`).

1. The global sections of `leaderboard/configs/master.yaml`. A top-level
   key there, such as `use_fake` or `benchmark_logger`, applies to every
   pair.
2. The dataset's own block in `master.yaml`, which holds keys such as
   `external_test_dataset`.
3. The files of the dataset's `configs` list, in order:
    - `configs/datasets/<dataset>_1_reference.yaml`, the protocol: the
      dataset class, task, head, metric, optimiser, learning-rate search,
      seeds and read size. Running the benchmark needs no edit to it.
    - `configs/datasets/<dataset>_2_client.yaml`: the data directory, the
      split manifest and the data-loader workers. A protocol setting that
      departs from the reference for one dataset is set here, with its
      reason: ADEL's learning-rate grid and CISH's fallback learning rate,
      at the end of their client configs.
4. The dataset's `enrich_config_fn`, where its registry entry declares one.
   The three that do (`her2_ihc_40x`, `lysto_256` and `mihic`) fill in
   `dataset.metadata_path` when no config sets it.
5. The model's block in `master.yaml` and the files of its `configs` list
   (`configs/models/<model>_client.yaml`): the device, the extraction
   settings, the input transform and the head's shape keys
   ([Update the client config](adding_a_model.md#3-update-the-client-config)). A model
   config may not set the protocol:
   `tests/leaderboard/test_protocol_config_guards.py` refuses an optimiser,
   a schedule, a learning-rate search, epochs, steps, seeds or a training
   batch size there.

```yaml
# leaderboard/configs/master.yaml
use_fake: false  # true generates synthetic data instead of reading the downloads

adel:
  configs:
    - !path datasets/adel_1_reference.yaml
    - !path datasets/adel_2_client.yaml
  external_test_dataset:
    - her2match

h0_mini:
  configs:
    - !path models/h0_mini_client.yaml
```

Two steps follow the merge. `--device` (or `BENCH_DEVICE`), when set, puts
`extract`, `task` and `runner` on that device. The dataset's
`tile_target_size` is then written into every `ResizeToPatchGrid` of the
model's input transform, so the read size the dataset pins wins over the
backbone's own `optimal_size`.

A run's `provenance.config` holds its own pair only: the dataset and model
entries of `master.yaml` are kept under `dataset_entry` and `model_entry`,
and the other entries are left out. A dataset or model named like a section
of the merged config (`task`, `runner`, ...) is refused.

`tiny_backbone` is the one model built from its config, by the
`backbone:` block of `tiny_backbone_client.yaml`. Every other backbone is
built by its `leaderboard/models/<model>/model.py`.

### Subsampling a split

A benchmark run uses every sample of every split:
`dataset_benchmark.transform` is `null` in every client config, and
`tests/leaderboard/test_protocol_config_guards.py` keeps it so. Several
client configs (`mihic_2_client.yaml`, `her2_ihc_40x_2_client.yaml`, ...) define a
`split_transform` anchor for local experiments:

```yaml
split_transform: &split_transform
  source: sepia.splits.transform
  type: SubsampleSplitUniform
  max_samples:
    train: 1000
    val: 100
    test: 200
  seed: 42

dataset_benchmark:
  transform: null  # *split_transform -- local experiments only, never committed
```

Pointing `transform` at the anchor caps each split, with a fixed seed. A
split already smaller than its cap is unchanged. The cap applies to feature
extraction too, which reads the same `dataset_benchmark`.

### The feature cache

The `extract` section of a model config sets how the offline entries
extract and cache features. The online entries ignore it.

```yaml
extract:
  device: *device
  batch_size: 32
  num_workers: 16
  extract_mode: "cls"    # "cls" | "concat"
  resume_mode: "resume"  # "resume" | "skip" | "overwrite"
```

`resume_mode` decides what happens when the cache already holds features:

| Value | Behaviour |
|---|---|
| `resume` (default) | Extracts only the samples the cache lacks, so an interrupted extraction goes on where it stopped. Finding them takes one pass over every sample, which can take several minutes. |
| `skip` | Uses the cache as it is and extracts nothing. An empty cache is extracted. Use it for features computed elsewhere with the same pipeline. |
| `overwrite` | Empties the cache and extracts every sample again. |

The cache carries a fingerprint
(`leaderboard/models/extract_features.py:pipeline_fingerprint`, written by
`CacheStamp`) of everything that changes a feature vector: the model's key
in `leaderboard.models.MODELS`, a digest of the extraction code, the
initial, model and final transforms, the extract mode and
`tile_target_size`, the dataset key and class and which copy of the cohort
was read, the autocast dtype, and a digest of the sample ids (and, in slide
mode, of each slide's tile count). `resume` and `skip` refuse a cache with
another fingerprint, or with none. `overwrite` stamps the fingerprint only
once the extraction has finished, so an extraction that dies halfway leaves
an unstamped cache, which the other two modes refuse.
`BENCH_ALLOW_STALE_FEATURES=1` turns the refusal into a warning, to reuse a
cache on purpose; the cache's `extraction_sessions` records each session
that did.

The code digest is per model (`extraction_code_digest(key)`). It covers the
shared extraction code, the Python files directly under `leaderboard/models/`
but `__init__.py` (the encoders, the extraction and its stamp),
`sepia/features/extract.py`, `sepia/transforms/*.py`, `sepia/datasets/*.py` and
`sepia/utils.py`, and the model's own folder, `leaderboard/models/<key>/`,
each without its comments, docstrings and blank lines. So:

- a code change in a shared file, a split or label edit in a dataset reader
  included, refuses every cache;
- a code change in a model's folder refuses that model's caches only;
- adding a model (its folder and its `MODELS` lines) refuses none.

Re-extract after pulling such a change, or set the override to reuse a
cache knowingly. The override never re-stamps a cache: a cache reused that
way needs `BENCH_ALLOW_STALE_FEATURES=1` on every later run, which also
silences any real refusal for it; `resume_mode: overwrite` is the clean way
to bring a cache up to date. The fingerprint carries the model's key and
code digest, not its Hub revision. Nothing hashes the weights: `make setup`
downloads each repository's current head, and weights that change upstream
under the same Hub name are not detected.
