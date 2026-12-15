---
name: add-dataset
description: Register a new dataset entry in the benchmark. Use this whenever
  someone wants to add, register or onboard a dataset, or asks why a dataset
  they added never ran or produced implausible numbers. Registration touches
  many places and the worst failures are silent -- an entry that never runs,
  one that scores synthetic data, one whose test split leaks into training.
---

# Adding a dataset

An entry is one column of the board: a cohort, a task, a split and a metric.
`<name>` is its key and `<download>` its download directory (one download
can feed several entries). Start from the closest entry of the same task in
`docs/datasets.md` and copy its files; change only what the cohort requires.
First check that the cohort, or the release it derives from, is not already
in Sepia (grep the source's name in `docs/datasets.md` and in `LICENCES` of
`scripts/build_readme.py`) and state any overlap in the documentation.

## Where to register

| # | Place | If you forget |
|---|---|---|
| 1 | `scripts/download/<download>.py`: a `download` command taking `--output-dir` | nothing fetches the data |
| 2 | `scripts/setup/datasets.py` → `DATASET_SPECS` (`_spec(...)`); for a Hub release, its commit in `scripts/hub_revisions.py` → `HUB_DATASET_REVISIONS` | `make setup` skips it; an unpinned `repo_id` is a `KeyError` at import |
| 3 | `data/in/<download>/splits.json` (Git LFS), unless the reader takes the split from the files | no split |
| 4 | `sepia/datasets/<name>.py`, or an existing reader; its test in `tests/datasets/test_<name>.py` | nothing reads the samples |
| 5 | `leaderboard/datasets/<name>/generate_<name>.py` and `__init__.py` (`<NAME>_ENTRY`) | nothing to materialise |
| 6 | `leaderboard/datasets/__init__.py` → `DATASETS` | `KeyError` at launch |
| 7 | `leaderboard/configs/datasets/<name>_1_reference.yaml` | no task, loss or metric |
| 8 | `leaderboard/configs/datasets/<name>_2_client.yaml` | no data paths |
| 9 | `leaderboard/configs/master.yaml`: the block, then `python -m leaderboard.configs.build_master_fake` | the pair cannot be built; `tests/leaderboard/test_master_fake.py` fails |
| 10 | `leaderboard/registry.py` → `DATASETS` (the dataset registry) | **silently never run by default, never ranked** |
| 11 | `docs/leaderboard/metadata.py` → `TASK_TYPE` | no task-family rank |
| 12 | `leaderboard/ranking.py` → `_PRIMARY_METRIC_OVERRIDES` | the reported metric silently follows `monitor_metric` |
| 13 | `sepia/analysis/units.py` → `RESAMPLING_UNITS`, and `CASES` in `tests/test_resampling_units.py` | **intervals resample tiles, not patients**, and come out too narrow |
| 14 | `docs/leaderboard/content/dataset_facts.yaml`; `docs/datasets.md` (Summary row and Overview entry); `docs/tasks.md` row; `LICENCES` in `scripts/build_readme.py`, then `python -m scripts.build_readme --write` | `tests/docs/` and `tests/scripts/test_build_readme.py` fail |
| 15 | `scripts/smoke/models.py` → `DEFAULT_TILE_SIZES`, when `tile_target_size` is a size no entry uses yet | `tests/scripts/test_smoke_tile_sizes.py` fails; no model is smoke-tested at that size |

**#10 bites.** `leaderboard/benchmark.py` without `--dataset` runs
`leaderboard.registry.DATASETS` only, the pair matrix is `MODELS` × `DATASETS`
(`leaderboard/ranking.py:load_manifest_pairs`) and the board ranks those
columns: no line, no run, no error. The line also adds a column to every
model's mean rank. Order: run the synthetic and the real pair first
(`--dataset <name>` needs no registry line), then add the line, then rebuild
the README and run the tests, since the test behind row 13 and the
README table only see registry entries. An external test set is the
exception: it is listed under its primary's `external_test_dataset:` in
`master.yaml`, has every item above except the registry line, is scored by
the primary's heads in the same run and ranked as its own column.

## Download and split

- The download command writes under `--output-dir` and nothing else.
  `_spec("<download>", "scripts.download.<download>", subcommand="download",
  manifest=True, configs=("<name>",))` registers it; every flag the spec
  passes must be an option of the command
  (`tests/scripts/test_dataset_spec_cli_contract.py`). A Hub release adds
  `repo_id=` and is pinned by commit; another source is verified at download
  (archive checksum) or by `split_counts`.
- After the download, run `git status`: `data/out/.gitignore` lists the file
  types the existing downloads write. Add the release's own (`*.h5`, ...),
  or they show up as untracked files bound for Git LFS.
- `sample_id` must be unique by construction: `BaseDataset` refuses a
  duplicate. A bare file stem often is not unique (releases restart their
  numbering in every split folder); use the path relative to the data
  directory, without suffix. Never drop duplicated rows: they are usually
  distinct files.
- `splits.json` lists the ids of each split, as `JsonSplitProvider`
  (`sepia/splits/provider.py`) reads them; a nested cross-validation
  manifest comes from `scripts/build_nested_splits.py`. Keep the code that
  writes it in the repository (a `manifest` command beside `download`), so
  that it can be regenerated and reviewed. Keep the official split when
  there is one, else assign whole patients, slides or source images, and
  say in `docs/datasets.md` what could not be grouped.
- `assert_splits_disjoint` (`sepia/datasets/benchmark.py`) catches a shared
  id, not two tiles of one specimen. Check that yourself, at the highest
  grouping the release documents; a leak into `val` alone already corrupts
  early stopping and the learning-rate search:

```python
def source(tile_id):            # adapt to the cohort's naming
    return "_".join(tile_id.split("_")[:2])
train = {source(t) for t in splits["train"]}
leaked = [t for t in splits["val"] + splits["test"] if source(t) in train]
```

  When the release records no grouping at all, at least look for identical
  and near-duplicate images across splits (a hash of the decoded pixels,
  then thumbnail correlation), and say that patients cannot be checked.

## The generator and its synthetic data

Model `generate_<name>.py` on the generator of the same task: an offline
tile entry on `leaderboard/datasets/her2_ihc_40x/generate_her2_ihc_40x.py`,
a point-detection entry on `leaderboard/datasets/patherea/generate_patherea.py`.

- resolve the mode with `synthetic_mode(config, data_dir)`
  (`leaderboard/datasets/synthetic.py`): a real run refuses a directory
  carrying the `.sepia_synthetic` marker;
- the fake step calls `mark_synthetic(data_dir)` as its first statement and
  draws from a seeded local generator;
- without real data and without `use_fake: true`, raise `FileNotFoundError`
  naming the download command;
- the entry holds `generate_fn`, an optional `enrich_config_fn`, and, only
  when features are extracted once and cached (tile and slide tasks),
  `image_key` and `extraction_mode` (`image` or `slide`). Dense tasks have
  neither.

`build_master_fake` writes `master_fake.yaml` and
`leaderboard/configs/fake/<name>_fake.yaml`, which moves `data_dir` to
`<download>_fake`. An entry whose client config names a split manifest also
needs a `FAKE_MANIFESTS` line there, so that the synthetic run reads a
manifest of the synthetic ids under `data/in/fake/`. When the fake step
writes parquets with `sample_id` and `usage` columns, pass `usage_splits`
and the manifest is generated. For any other layout, pass no builder and
write `data/in/fake/<download>/splits.json` by hand, with the ids the
generator names in a "keep in step" comment. Add the key to `_FAST` in
`tests/leaderboard/datasets/test_synthetic_marker.py` when the fake step
runs in well under a second.

## Read size, scale and paths

- **`tile_target_size`** (reference config) is the size every model reads,
  floored to its patch grid; without it the models read the column at
  different µm/px. Choose it from the physical scale: about 0.5 µm/px
  (256 px for most; `mihic` 128, `endonuke` 200). When the release
  documents no pixel size, read the native size and say so.
- **`mpp`**: declare the documented value; never present a guess as a
  measurement. Point detection needs a number (`task.mpp` and
  `hit_radius_um` must be positive, and the Summary table's cell must equal
  the config's): when no pixel size is published, fix the matching radius
  in pixels (the release's own evaluation radius, else one derived from the
  measured cell spacing), set `task.mpp` to a nominal or estimated value
  that only expresses that radius in µm, and say so in the config and in
  the entry, as `patherea` does.
- **No absolute path** in the client config:

```yaml
dataset:
  data_dir: !output datasets/<download>
splits_provider:
  path: !path ../../../data/in/<download>/splits.json
```

`!output` resolves against `OUTPUT_DIR` (`.env`), where the download
writes; `!path` against the YAML file.
`tests/leaderboard/test_client_config_paths.py` fails otherwise.

## Task, metric and intervals

- `runner.monitor_metric` and `monitor_mode` drive early stopping, the best
  checkpoint and the learning-rate search. The **reported** metric is the
  `_PRIMARY_METRIC_OVERRIDES` entry: always add one, and necessarily when
  the monitor is `loss`. Keep the task family's metric (`docs/tasks.md`).
- The training recipe is shared across entries of a task
  (`tests/leaderboard/test_hp_search_uniform.py`,
  `test_protocol_config_guards.py`, `test_constant_mpp.py`). Never loosen a
  test to make an entry pass.
- Dense targets move with the augmented image only under the keys the task
  declares in `AUGMENTED_TARGET_KEYS` (`sepia/tasks/`): the heatmap and
  points of point detection, the mask of segmentation, `instance_map` and
  `class_map` in the reader's `EXTRA_SEMANTIC_KEYS` for instance
  segmentation. The runner refuses a reader missing one.
- One `UnitRecipe` in `RESAMPLING_UNITS` gives the bootstrap its
  independent unit: its name, the `sample_id` → unit function
  (`_match(<regex>, "<name>")` raises on an unknown id), its source, and
  `verified=False` for a guess. Test it on real ids in `CASES`.

## Documentation

`tests/docs/test_datasets_table.py` ties each Summary cell of
`docs/datasets.md` to its source: the organ and marker words must appear in
the facts file's `specimen` and `stain_and_markers`; a point-detection row names one class per entry of
`task.class_names`; the tile size is the config's `tile_target_size`, the
mpp the config's. Add the entry to `COUNTS` there to have its counts checked
against the manifest. Then update the entry counts written in prose: the
first line of `docs/datasets.md`, `docs/running.md` (the number of trained
datasets and the array range) and `docs/tasks.md`.

## Before you call it done

```bash
uv run --extra scripts python -m scripts.download.<download> download --output-dir "${OUTPUT_DIR:-data/out}/datasets/<download>"
uv run python -m leaderboard.configs.build_master_fake
uv run python leaderboard/benchmark.py --config_path leaderboard/configs/master_fake.yaml --dataset <name> --model tiny_backbone
uv run python leaderboard/benchmark.py --dataset <name> --model tiny_backbone   # real data, no weights
make test
uv run pre-commit run --all-files
```

`OUTPUT_DIR` comes from `.env` and is not exported to the shell; unset, it
is `data/out`. Without a GPU, add `--device cpu` (or `--device mps` on Apple Silicon) to
the real-data pair. A
dense entry then takes hours under the full recipe: for a cheap real-data
check, copy `master.yaml` outside the repository with its `!path` values
made absolute (they resolve against the YAML's own directory), append one
layer to the entry that subsamples train and validation
(`dataset_benchmark.transform`, `SubsampleSplitUniform`; keep `test` whole)
and sets one `hp_search.lr_values`, `runner.max_epochs: 3` and
`runner.n_models_per_split: 1`, and pass it with `--config_path`. Never
commit that layer. If a test or a hook fails in a file you did not touch,
run it on an untouched checkout before attributing it to the entry.

Then run one real backbone and read its numbers sceptically. A score that
is suspiciously good, at chance, or exactly 0.0 usually means the labels are
not what the task thinks (an ignore class being trained on, a class order
that differs from the release, x and y swapped in point annotations). Check
the sample counts and the class distribution of each split against the
source's own figures before believing any metric.
