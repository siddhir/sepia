# Result files

A benchmark run writes one `final_results.json`. The same content exists in
two shapes, and which one you hold depends on where it came from:

| | Written by | Where | Shape |
|---|---|---|---|
| **Run output** | you, for every run of `leaderboard/benchmark.py` | `<OUTPUT_DIR>/results/<dataset>/<model>/[<extract_mode>/]<experiment_name>/<timestamp>/final_results.json` | flat: metrics and four non-metric blocks at the top level |
| **Committed result** | the maintainers, once per (dataset, model) pair | `data/out/results/<dataset>/<model>/final_results.json` in this repository | the run output, verbatim, under a `metrics` key, plus four fields about the run |

The two live in different trees, and only the run outputs follow
`OUTPUT_DIR`: the committed results stay in `data/out/results/` whatever
`OUTPUT_DIR` says (`sepia.utils.committed_results_dir`), while the run outputs
go to `<OUTPUT_DIR>/results/` (`sepia.utils.run_outputs_dir`). With
`OUTPUT_DIR` unset both are under `data/out/results/<dataset>/<model>/`: the
committed result directly in it, each run output in a subdirectory, which
`data/out/.gitignore` ignores.

The page builder (`docs/leaderboard/build_data.py`) reads the committed shape and
takes the run output from its `metrics` key. If you score a model yourself,
your file is the run output: **attach it as it is** (see
[Contributing](../CONTRIBUTING.md)).

## The run output

### Where it is

```
<OUTPUT_DIR>/results/<dataset>/<model>/[<extract_mode>/]<experiment_name>/<timestamp>/
```

- `<OUTPUT_DIR>` is the data root you configured, `<repo>/data/out` by
  default (see `.env.example` and the quickstart's
  [Where the files go](quickstart.md#where-the-files-go)); the datasets and
  cached features live beside `results/`.
- `<extract_mode>` is the model config's `extract.extract_mode`, `cls` or
  `concat`. The segmentation and CellViT entries have no such level; the
  point-detection entries keep it, although they too run the backbone
  online.
- `<experiment_name>` is the model config's
  `benchmark_logger.experiment_name`, `benchmark` in every shipped config.
- `<timestamp>` is the run's start, `YYYYMMDD_HHMMSS`, with `-2`, `-3`, ...
  appended when two runs of one pair start in the same second. Every run gets
  a new directory and nothing is overwritten.

Beside `final_results.json` the directory holds `benchmark.log`, the
per-epoch `train_metrics.csv` and `val_metrics.csv`, a `predictions/`
directory (per-sample prediction tables, with `manifest.json`,
`metadata.json` and `per_model_metrics.json`), and the trained heads'
checkpoints when the dataset's configs set `runner.save_checkpoint`.

### What is in it

One JSON object. Every top-level key is a metric except four:

| Key | Holds |
|---|---|
| `provenance` | what produced the run: `protocol_version`, `git_commit`, `git_dirty`, `run_kind` (`benchmark` or an ablation), `config_path`, the merged `config` of this (dataset, model) pair, the split manifest's path and sha256, package versions, runtime and `timing` (`started_at`, `finished_at`, `duration_seconds`) |
| `per_model_metrics` | the value of every metric for every trained model (each seed, each fold), which the mean-and-interval keys summarise |
| `task_metadata` | what the task recorded about its scoring, e.g. the per-class thresholds a point-detection run was calibrated at |
| `predictions` | the prediction tables written under `predictions/` |

The metric keys follow one grammar. With `<m>` a metric name (`qwk`,
`balanced_accuracy`, `dice`, `mpq`, `mf1`, `c_index`, ...):

| Key | Meaning |
|---|---|
| `<m>` (`test_<m>` on a cross-validated entry) | **the number the leaderboard reads**: the mean of `<m>` over the trained models (three seeds; on a cross-validated entry every fold × seed, as the mean of the fold means) on the test split |
| `<m>_seed_mean`, `<m>_seed_std`, `<m>_seed_n` | the mean, sample standard deviation (ddof = 1) and number of those models |
| `<m>_seed_ci95` | half-width of the Student-t 95% interval of the mean |
| `<m>_seed_ci95_unit`, `<m>_seed_ci95_n`, `<m>_seed_ci95_std` | what the interval is taken over (`seeds`, `outer_folds`, `folds_fixed_test`, `outer_folds_fixed_test`), the number of those units and their standard deviation, so that `t(n − 1) · std / √n` recomputes the half-width |
| `val_<m>_mean`, `val_<m>_std`, ... | validation-split diagnostics |
| `test_<external>_<m>`, ... | the same keys for an external test set `<external>`, scored by the heads trained on this entry |
| `internal_test_<m>`, ... | an entry that declares external test sets writes its own test split under this prefix instead of bare |

## The committed result

### Where it is

```
data/out/results/<dataset>/<model>/final_results.json
```

These committed files feed `make page`, independently of `OUTPUT_DIR`.

### What is in it

```json
{
  "gpu_class": "a100",
  "metrics": { "...": "the run output above, unchanged" },
  "run_timestamp": "20261010_101500",
  "source": "published",
  "source_run_dir": "/path/of/the/run/directory"
}
```

| Field | Meaning |
|---|---|
| `metrics` | the run output as the run wrote it |
| `run_timestamp` | the run directory's name, i.e. which run of the pair this is |
| `source` | `published` for a committed public copy; the execution platform is not recorded per pair |
| `gpu_class` | the GPU class the pair was scheduled on (`a100`, `h100`, `gh200`), or `null` where it was not recorded |
| `source_run_dir` | the run directory it was copied from, under the model's board key; absent where it was not recorded |

The pair's `train_metrics.csv` and `val_metrics.csv` sit beside it when the
run wrote them. **Prediction tables are not committed**.

## Leaderboard confidence intervals

The Confidence intervals view provides a dataset selector and a plot of each model's score and 95% test-set bootstrap interval. The point is the mean score on the original test data. The bounds are the 2.5th and 97.5th percentiles of the defined bootstrap scores, conditional on the fitted heads. The plot reports the resampling unit, test-unit count and any missing intervals.

The page reads verified bounds from `docs/leaderboard/data/test_intervals.csv`. Each row identifies the dataset, model, metric, point score and run timestamp. A later fitted run needs a matching interval report, even if its score happens to be identical. The page shows a pending interval until one is available. The exporter requires complete coverage by default and rejects a report of another run than the displayed one. Per-sample predictions are not included in this repository.

To export bootstrap reports for the current leaderboard and rebuild the page, use the installed project environment from the repository root.

```sh
python -m docs.leaderboard.build_data
python -m docs.leaderboard.build_intervals \
  --interval-ledger docs/leaderboard/data/interval-ledger-2026-11-30/intervals.csv \
  docs/leaderboard/data/bootstrap-her2-scanner-2026-12-08 \
  docs/leaderboard/data/bootstrap-adel-her2match-h100-2026-12-08
python -m docs.leaderboard.build_page
```

The exporter verifies report provenance and checksums and matches every bound to the displayed metric, point score and exact run timestamp. The 396 intervals of the 18 other board columns (17 trained and one external) come from the interval ledger in `docs/leaderboard/data/interval-ledger-2026-11-30/`, whose index records the ledger's SHA-256 and that of the interval table it was taken from. The other 88 intervals come from the indexed H100 ADEL/HER2Match and scanner GT450/AT2 reports. Their indexes bind raw report checksums and per-model run timestamps. Source reports are kept without modification; their pairwise tests are not used by the leaderboard. The interval plot and matrix use the same verified bounds.
