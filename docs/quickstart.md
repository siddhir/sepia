# Quickstart

We implement two ways to test the pipeline on macOS or Linux:

- [Synthetic data](#synthetic-data): no download or account required, takes seconds on a
  laptop CPU.
- [Real data](#real-data): the StainNet-B backbone on three datasets, MIHIC,
  ADEL and HER2-IHC-40x. **This guide does not run the full benchmark.**

## Synthetic data

The run generates synthetic images, extracts their features with a frozen
backbone, then trains and scores a task head. The images are noise and
`tiny_backbone` is an untrained 8-channel CNN.

### Install and run

You need [uv](https://docs.astral.sh/uv/) and [git-lfs](https://git-lfs.com):

- macOS: `brew install uv git-lfs`
- Linux: `curl -LsSf https://astral.sh/uv/install.sh | sh` for uv, and
  git-lfs from your package manager (`sudo apt-get install git-lfs` on
  Debian and Ubuntu)

Then:

```bash
git clone https://github.com/wearewaiv/sepia.git && cd sepia
make install
uv run python leaderboard/benchmark.py \
    --config_path leaderboard/configs/master_fake.yaml \
    --dataset mihic --model tiny_backbone
```

`make install` stops with install instructions if git-lfs is missing. It
installs the dependencies, including the Hugging Face packages (`timm`,
`transformers`) the model files import, fetches the Git LFS files (the
split manifests under `data/in/`) and sets up the pre-commit hooks. The
synthetic run needs no token and no `.env`.

### What the run does

`leaderboard/configs/master_fake.yaml` is the equivalent of `master.yaml`:

- `use_fake: true`: a dataset's generator writes synthetic data;
- every dataset's `data_dir` moved to `<name>_fake` (for instance
  `data/out/datasets/mihic_fake`) apart from any real download;
- short training on small splits (`fake/_dataset.yaml`: three epochs, one
  model per split, at most 64 training, 16 validation and 16 test samples);
- the CPU for every model, without pinned memory, worker processes or W&B
  (`fake/_model.yaml`).

All (model, dataset) pairs follow the next 3 steps, taking here the example of `(tiny_backbone, mihic)`:

1. **Generate** synthetic images and their `metadata.csv` under
   `data/out/datasets/mihic_fake/`.
2. **Extract**: the frozen backbone runs once over every tile and caches
   the features in
   `data/out/features_fake/mihic/tiny_backbone/cls/features.h5`. Segmentation,
   instance segmentation and point detection skip this step since training
   is done online.
3. **Benchmark**: train the task head and score it. Results go to
   `data/out/results_fake/mihic/tiny_backbone/cls/benchmark/<date>/`.

A second run reuses the data and the feature cache. **To start over, delete
`data/out/datasets/mihic_fake` and `data/out/features_fake/mihic/tiny_backbone`.**

### Other datasets

Every dataset has an entry in `master_fake.yaml`: replace `mihic` with
another key. These run on synthetic data from a fresh clone (times with
`tiny_backbone` on the CPU of an M1 Pro laptop, from nothing generated to
`Benchmark finished.`):

| Task family | Dataset | Time |
|---|---|---|
| Tile classification | `mihic` | 9 s |
| | `her2_ihc_40x` | 19 s |
| Tile regression | `lysto_256` | 8 s |
| WSI classification | `hancock` | 9 s |
| WSI regression | `msk_lung_pdl1` | 15 s |
| Segmentation | `cish` | 79 s |
| Instance segmentation | `lynsec_256_20X` | 18 s |
| Point detection | `endonuke` | 14 s |

The other datasets of the board run the same way in a minute or two
each. A dataset whose split is a manifest under `data/in/` reads, on
synthetic data, the one under `data/in/fake/` that lists the ids its
generator writes (`FAKE_MANIFESTS` in
`leaderboard/configs/build_master_fake.py`).

### Where the files go

**`OUTPUT_DIR` places everything a run writes. Unset, it is
`<repo>/data/out`**:

```
<OUTPUT_DIR>/
├── datasets/<name>/
├── features/<dataset>/<model>/<extract_mode>/features.h5
└── results/<dataset>/<model>/[<extract_mode>/]<experiment_name>/<timestamp>/
```

**To use a disk with room, set `OUTPUT_DIR` in `.env` (`cp .env.example .env`).**

An `OUTPUT_DIR` exported in the shell takes precedence over `.env` for that
command. Either way the datasets, the features and the run outputs move
together, and **a relative path is taken relative to the checkout, not to the
directory you run from (see `sepia/utils.py:resolve_output_dir`)**.

**Run outputs and committed results are different files.** Only the first
kind moves with `OUTPUT_DIR`:

| | What | Where | In git |
|---|---|---|---|
| **Run outputs** | what your runs write, one new directory per run | `<OUTPUT_DIR>/results/<dataset>/<model>/[<extract_mode>/]<experiment_name>/<timestamp>/` | no |
| **Committed results** | the maintainers' records, one per (dataset, model) pair used to build the page | `<repo>/data/out/results/<dataset>/<model>/final_results.json` | yes |

**The committed results are small, so they stay in the checkout whatever
`OUTPUT_DIR` says**, and `make page` builds the same page from them on every
clone. With `OUTPUT_DIR` unset, your run outputs land in the same
`data/out/results/` tree, in subdirectories of each pair's directory, which
`data/out/.gitignore` ignores: a local run never shows in `git status`.


More information about the results format is available here: [docs/results_format.md](results_format.md).

### A real backbone on synthetic data

Any registered model runs on the synthetic data. StainNet-B is public, so it
needs no token:

```bash
uv run python leaderboard/benchmark.py \
    --config_path leaderboard/configs/master_fake.yaml \
    --dataset mihic --model stainnet_b
```

The weights download on first use, into `HF_HOME` when `.env` sets it. A
gated model also needs access granted on its Hugging Face page and
`HF_TOKEN` in `.env` (steps 2 and 3 of [Real data](#real-data)).

### Troubleshooting

- **`ERROR: git-lfs is not installed`** from `make install`: install it
  (see above) and run `make install` again.
- **`... is a Git LFS pointer, not the split manifest it stands for`**: the
  clone was made before git-lfs was set up. Run
  `git lfs install --local && git lfs pull`.
- **`Refusing to resume the features cache`**: the cache was extracted
  under another pipeline (another device, another code version). Delete the
  `features.h5` it names.
- **A run interrupted while generating**: delete
  `data/out/datasets/<name>_fake` and run again.

## Real data

This part runs StainNet-B on three datasets: MIHIC, ADEL and HER2-IHC-40x.
**It is not the full benchmark**. You need a Hugging Face account for the ADEL
download.

### Step 1: Install

```bash
git clone https://github.com/wearewaiv/sepia.git
cd sepia
make install
make install-bench
```

`make install` needs uv and git-lfs ([Install and run](#install-and-run)) and `make install-bench` adds every extra the benchmark and the download
scripts need, in one `uv sync`.

### Step 2: Get a Hugging Face token

Create a read token at <https://huggingface.co/settings/tokens>. The ADEL
download uses it.

### Step 3: Create `.env`

```bash
cp .env.example .env
```

Then set your token in `.env`:

```
HF_TOKEN=hf_your_token_here
```

Leave `OUTPUT_DIR` commented to keep everything under `<repo>/data/out`, or
set it to a disk with room: the datasets, features and run outputs all move
there ([Where the files go](#where-the-files-go)). `.env.example` explains
its other keys; none is needed here.

### Step 4: Download the three datasets

The full benchmark needs every dataset: `make setup` downloads them all in
one command, and also caches every model's weights
([Setting up](running.md#setting-up)). **This guide
downloads its three datasets one by one.**

Run these from the repository root. Each writes to
`data/out/datasets/<name>`, where the dataset configs look. If `.env` sets
another `OUTPUT_DIR`, pass `--output-dir <OUTPUT_DIR>/datasets/<name>`
instead.

**MIHIC** (about 7.6 GB, from [Zenodo](https://zenodo.org/records/10065510)):
downloads the zip and extracts it.

```bash
uv run python -m scripts.download.mihic --output-dir data/out/datasets/mihic
```

**HER2-IHC-40x** (about 1.4 GB, from
[Zenodo](https://zenodo.org/records/15179608)): extracts the nested
train/test archives.

```bash
uv run python -m scripts.download.her2_ihc_40x \
  --output-dir data/out/datasets/her2_ihc_40x
```

**ADEL**: tiles we cut from the original whole-slide regions and published
on Hugging Face (`wearewaiv/adel-her2`, at the revision pinned in
`scripts/hub_revisions.py`). The download resumes where it stopped.

```bash
uv run python -m scripts.download.adel download \
  --output-dir data/out/datasets/adel
```

**HER2Match**, the ADEL external test selected below, downloads from its
pinned Hugging Face dataset:

```bash
uv run python -m scripts.setup_repo datasets --datasets her2match
```

**The first benchmark run builds each dataset's `metadata.csv` from its images. The split manifests (for ADEL, `data/in/adel/splits_nested.json`, its nested cross-validation folds) came with `make install`.**

```bash
uv run python -m scripts.setup_repo datasets --datasets mihic --datasets her2_ihc_40x --datasets adel --datasets her2match
```

runs the same four downloads in one command.
[Downloading one dataset](running.md#downloading-one-dataset) covers the
download of every dataset.

### Step 5: Run the benchmark

```bash
uv run python leaderboard/benchmark.py --dataset mihic --model stainnet_b --device mps
uv run python leaderboard/benchmark.py --dataset her2_ihc_40x --model stainnet_b --device mps
uv run python leaderboard/benchmark.py --dataset adel --model stainnet_b --device mps --external-test her2match
```

The ADEL command explicitly selects HER2Match, so it does not require the
GT450 and AT2 scanner tiles. Remove the `--external-test`
option to attempt all declared external sets, or repeat it for each set in
the subset you want. The run records the selected sets. When live outputs are included on the
leaderboard, only a complete evaluation can supply the result for this pair. The scanner sets read the TUM-HER2-TwoScans tiles
(`SchuefflerLab/tum-her2-twoscans`), which need access granted to the account
of your `HF_TOKEN`; `uv run python -m scripts.setup_repo datasets --datasets
her2_scanner_tiles` downloads them.

`--device mps` is for macOS. On Linux, drop it on a machine with an NVIDIA
GPU (every model config says `cuda`), or use `--device cpu` on one without.
`export BENCH_DEVICE=mps` (or `cpu`) sets it once for the shell.

No config needs an edit. Each dataset config reads
`data_dir: !output datasets/<name>`, which resolves against `OUTPUT_DIR`
(default `<repo>/data/out`; see [Where the files go](#where-the-files-go)), and
`master.yaml` reads real data (`use_fake: false`).

**A data directory a synthetic run filled carries a `.sepia_synthetic` marker, and a real run refuses it.**

Without `--dataset`, `benchmark.py` runs every dataset; without `--model`,
every registered model, most of which need gated access
([Running pairs](running.md#running-pairs)). The run outputs go to
`<OUTPUT_DIR>/results/`, never to the committed results
([Where the files go](#where-the-files-go)).

## What's next?

- The whole benchmark, and the configuration a run is built from:
  [running.md](running.md)
- Every dataset, its source and its licence: [datasets.md](datasets.md)
- How each task is trained and scored: [tasks.md](tasks.md)
- Register a model: [adding_a_model.md](adding_a_model.md)
