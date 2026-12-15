"""Run logging and provenance: everything a benchmark run writes to disk.

`BenchmarkLogger` owns a run directory (its docstring lists the files) and
the provenance block of `final_results.json`, which the `_capture_*`
helpers, `capture_split_identity` and `capture_features_file` fill.
Provenance capture is best-effort, a failure logged and recorded as None,
except the frozen-copy and Python-environment checks, which raise rather
than write a result they cannot attribute. Every JSON file writes NaN as
null (`_json_safe`). `PROTOCOL_VERSION` is bumped by hand.
"""

import hashlib
import json
import math
import os
import subprocess
from collections import defaultdict
from datetime import datetime
from typing import Any

import numpy as np
import pandas as pd
from loguru import logger

from sepia.utils import Path

try:
    import wandb

    WANDB_IMPORT_SUCCESS = True
except ImportError:
    WANDB_IMPORT_SUCCESS = False


def ensure_wandb_import():
    """Raise ImportError when wandb is not installed."""
    if not WANDB_IMPORT_SUCCESS:
        raise ImportError(
            "wandb is required when use_wandb=True. "
            "Install it with: make install-wandb."
        )


# `leaderboard.benchmark._run_benchmark` writes each run under
#   $OUTPUT_DIR/results/<dataset_key>/<model_key>[/<extract_mode>]
# and that path is the only place the logger can learn its model key: the
# merged config names the dataset, not the model. Reading the keys back
# after the literal "results" component keeps `sepia.benchmark.run_benchmark`'s
# signature and call site unchanged.
_RUN_DIR_ANCHORS = ("results", "results_fake")


def _runner_defaults() -> dict[str, str]:
    """`RunnerConfig`'s `monitor_metric` and `monitor_mode` defaults.

    Read off the class, so W&B reports the value the runner uses; imported
    lazily because `sepia.runner` imports this module.
    """
    from sepia.runner import RunnerConfig

    return {
        "monitor_metric": RunnerConfig.monitor_metric,
        "monitor_mode": RunnerConfig.monitor_mode,
    }


def _parse_run_identity(
    output_dir: Path,
) -> tuple[str | None, str | None, str | None]:
    """(dataset_key, model_key, extract_mode) read off a run's output_dir.

    Each is None when the path is too short to carry it, and all three when
    *output_dir* has no "results" component (a test's tmp path, any direct
    caller), which must still be loggable: the W&B identity then falls back
    to `experiment_name`. `extract_mode` is absent for segmentation tasks,
    which `_run_benchmark` does not suffix.
    """
    parts = tuple(output_dir.parts)
    anchored = [i for i, part in enumerate(parts) if part in _RUN_DIR_ANCHORS]
    if not anchored:
        return None, None, None

    # The last occurrence: $OUTPUT_DIR itself may contain a "results"
    # component (e.g. /data/sepia-results/results/...).
    idx = anchored[-1]
    tail = parts[idx + 1 :]
    return (
        tail[0] if len(tail) > 0 else None,
        tail[1] if len(tail) > 1 else None,
        tail[2] if len(tail) > 2 else None,
    )


def _series_suffix(fold: int | None, seed: int | None) -> str:
    """The `/f<fold>s<seed>` suffix of a W&B metric key (an unknown part left
    out), or "" when neither is known.

    `Runner._train_seeded_models` restarts `epoch` at 0 for every (fold,
    seed), so each needs its own key for its series to be monotone in
    `epoch`, the x-axis `_init_wandb` declares. Keys read
    `<phase>/<metric>/f<fold>s<seed>`: W&B sections on the first component
    (the phase), and one panel regex (`train/loss/.*`) overlays every fold
    and seed of a metric. A single-shot test or eval pass keeps the plain
    `<phase>/<metric>` key.
    """
    parts = []
    if fold is not None:
        parts.append(f"f{fold}")
    if seed is not None:
        parts.append(f"s{seed}")
    return "/" + "".join(parts) if parts else ""


def _json_safe(obj: Any) -> Any:
    """*obj* with every non-finite float replaced by None, recursively.

    `json.dump` writes a NaN as a bare `NaN`, which is not JSON: strict
    parsers (JavaScript's `JSON.parse`, the results page's) reject the
    whole file, while the readers already treat null as
    a missing metric. Walks exactly the containers `json` encodes (dict,
    list, tuple), so `allow_nan=False` cannot raise on the result. NumPy
    scalars become Python numbers first: `np.float32` is not a `float`
    subclass and would otherwise reach `default=str` as a string ("nan", or
    "0.5").
    """
    if isinstance(obj, np.generic):
        obj = obj.item()
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {k: _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    return obj


# --- Per-sample prediction tables ---------------------------------------------
#
# Kept so a run can be re-scored under another metric, its failing samples
# found, two models compared sample by sample or tested per seed (paired),
# without re-running the GPU time.

# Subdirectory of the run dir holding the prediction parquets and the
# metadata that makes them interpretable.
PREDICTIONS_DIRNAME = "predictions"

# Ceiling on one prediction table's value columns. With the ndim rule of
# `_per_sample_frame`, which refuses a (N, H, W) tensor, it keeps a dense
# task from storing its masks even flattened to (N, H*W): full masks for
# the benchmark matrix were sized at ~92 TB raw. Over it, the columns are
# dropped with a warning.
MAX_PREDICTION_COLUMNS = 512

# zstd beats snappy by ~15% on these tables at comparable speed and is
# bundled with the pinned pyarrow; snappy is the fallback for a build
# without it.
_PARQUET_COMPRESSION = ("zstd", "snappy")


def _per_sample_frame(
    tensors: dict,
    sample_ids: list[str] | None,
) -> "pd.DataFrame | None":
    """One row per sample from a dict of per-sample tensors, or None.

    *tensors* maps names to tensors as `OutputAccumulator.per_sample` holds
    them (concatenated over batches, on CPU). In key order, a `(N,)` tensor
    becomes column `key` (`preds`, `targets`) and a `(N, C)` one columns
    `key_0` .. `key_<C-1>` (a 7-class `probs`, a dense task's per-class
    `tp`/`fp`/`fn`). Anything else, a dense `(N, H, W)` map included, is
    dropped with a warning: that rule alone keeps dense masks out of the
    files, and an unexpected shape costs a column, not a 20-hour job.
    Dropped too: a tensor whose leading dimension is not the modal one (a
    scalar beside per-sample tensors would misalign every column; logged
    at debug level), a `(N, C)` one with more than `MAX_PREDICTION_COLUMNS`
    columns, and the whole table past that many (None).

    The first column is `sample_id`, the join key across models, when
    *sample_ids* has one entry per row; otherwise a positional `row`, with
    a warning when ids were collected but miscounted, since such a table
    cannot be joined to other models'. None when nothing survives.
    """
    import torch

    # Row count = the modal leading dimension over the candidate tensors,
    # so one odd-shaped entry cannot redefine "a row".
    lengths = [
        int(v.shape[0])
        for v in tensors.values()
        if isinstance(v, torch.Tensor) and v.ndim in (1, 2) and v.ndim > 0
    ]
    if not lengths:
        return None
    nb_rows = max(set(lengths), key=lengths.count)
    if nb_rows == 0:
        return None

    columns: dict[str, object] = {}
    for key in sorted(tensors):
        value = tensors[key]
        if not isinstance(value, torch.Tensor):
            continue
        if value.ndim not in (1, 2):
            logger.warning(
                f"Not storing per-sample column '{key}': shape "
                f"{tuple(value.shape)} is not (N,) or (N, C). Dense maps "
                "are deliberately not persisted -- store per-sample counts "
                "instead."
            )
            continue
        if value.shape[0] != nb_rows:
            logger.debug(
                f"Not storing per-sample column '{key}': leading dimension "
                f"{value.shape[0]} != {nb_rows} rows."
            )
            continue

        array = value.detach().cpu().numpy()
        if value.ndim == 1:
            columns[key] = array
        else:
            if array.shape[1] > MAX_PREDICTION_COLUMNS:
                logger.warning(
                    f"Not storing per-sample column '{key}': "
                    f"{array.shape[1]} sub-columns exceeds the "
                    f"{MAX_PREDICTION_COLUMNS} limit."
                )
                continue
            for col in range(array.shape[1]):
                columns[f"{key}_{col}"] = array[:, col]

    if not columns:
        return None
    if len(columns) > MAX_PREDICTION_COLUMNS:
        logger.warning(
            f"Per-sample table has {len(columns)} value columns, over the "
            f"{MAX_PREDICTION_COLUMNS} limit -- not storing it."
        )
        return None

    frame = pd.DataFrame(columns)

    # The join key goes first so the file is readable at a glance.
    if sample_ids is not None and len(sample_ids) == nb_rows:
        frame.insert(0, "sample_id", sample_ids)
    else:
        if sample_ids:
            logger.warning(
                f"Collected {len(sample_ids)} sample_ids for {nb_rows} "
                "prediction rows -- falling back to a positional row index. "
                "These predictions cannot be joined to other models'."
            )
        frame.insert(0, "row", range(nb_rows))
    return frame


#: The benchmark protocol this code runs, recorded in every result's
#: provenance. A git commit identifies code, not comparability: bump this
#: by hand whenever a change moves reported numbers for existing (dataset,
#: model) pairs, so results of two protocols are never averaged together;
#: `leaderboard.ranking` excludes a result recorded under another value
#: (unless `allow_old_protocol`).
#: Under "2026-10-03", ignored CellViT nuclei are void at matching, which
#: affects lynsec_256_20X's mPQ.
PROTOCOL_VERSION = "2026-10-03"


#: The checkout this package was imported from. git runs here, not in the
#: process cwd, so a run launched from another directory still records this
#: checkout.
_REPO_ROOT = Path(__file__).resolve().parents[1]

#: A hung git (a stale lock on a network filesystem) must not hold a job.
_GIT_TIMEOUT_S = 60

#: Where a dirty tree's `git diff HEAD` lands, inside the run directory.
GIT_DIFF_FILENAME = "git_diff.patch"

#: A diff larger than this is summarised by its `--stat` instead: one
#: re-executed notebook adds megabytes, copied into every run directory.
_GIT_DIFF_MAX_BYTES = 2_000_000


def _git(*args: str) -> str:
    """The stdout of `git <args>`, run in the repo root; raises on failure."""
    return subprocess.run(
        ["git", *args],
        capture_output=True,
        text=True,
        check=True,
        cwd=_REPO_ROOT,
        timeout=_GIT_TIMEOUT_S,
    ).stdout


def _env_flag(name: str) -> bool | None:
    """`"1"`/`"0"` in the environment as True/False; None when unset."""
    return {"1": True, "0": False}.get(os.environ.get(name, "").strip())


def _capture_git_state() -> dict[str, Any]:
    """`git_commit`, `git_commit_source`, `git_dirty` and `git_tree`.

    Compute nodes have no git binary, so `BENCH_GIT_COMMIT`, resolved on the
    login node at submit, wins over git; a missing git must not crash a
    benchmark run.

    `BENCH_GIT_COMMIT` is taken verbatim with source "env", so a sha resolved
    at submit reads apart from one read off the tree that ran, source
    "git". A cluster submit script exports `BENCH_GIT_DIRTY` and
    `BENCH_GIT_TREE` beside it for the frozen copy; without
    `BENCH_GIT_DIRTY`, a `-dirty` suffix means dirty and anything else
    unknown (None). Asked, git gives the commit a `-dirty` suffix when the
    tree has local edits; untracked files count, on purpose, since an
    untracked module can be imported. Paths no run reads,
    `sepia.code_identity.CODE_TREE_EXCLUDED`, do not count. `git_tree`
    is the commit's tree sha.
    Any failure logs a warning and returns None for all four.
    """
    from_env = os.environ.get("BENCH_GIT_COMMIT", "").strip()
    if from_env:
        dirty = _env_flag("BENCH_GIT_DIRTY")
        if dirty is None and from_env.endswith("-dirty"):
            dirty = True
        return {
            "git_commit": from_env,
            "git_commit_source": "env",
            "git_dirty": dirty,
            "git_tree": os.environ.get("BENCH_GIT_TREE", "").strip() or None,
        }

    try:
        # A copy of the code that is no checkout of its own but sits inside
        # another repository would otherwise record that repository's
        # commit and edits as this run's.
        toplevel = Path(_git("rev-parse", "--show-toplevel").strip()).resolve()
        if toplevel != _REPO_ROOT:
            raise RuntimeError(
                f"git answers for {toplevel}, not for this checkout "
                f"({_REPO_ROOT})"
            )
        sha = _git("rev-parse", "HEAD").strip()
        tree = _git("rev-parse", "HEAD^{tree}").strip()
        from sepia.code_identity import CODE_TREE_EXCLUDED

        # The marker a cluster submit script appends: a run
        # from an edited tree must not record a clean-looking sha.
        excluded = (f":(exclude){p}" for p in CODE_TREE_EXCLUDED)
        dirty = bool(
            _git("status", "--porcelain", "--", ".", *excluded).strip()
        )
    except Exception as e:
        logger.warning(f"Could not determine git commit SHA: {e}")
        return {
            "git_commit": None,
            "git_commit_source": None,
            "git_dirty": None,
            "git_tree": None,
        }
    return {
        "git_commit": f"{sha}-dirty" if dirty else sha,
        "git_commit_source": "git",
        "git_dirty": dirty,
        "git_tree": tree,
    }


def _capture_code_dir() -> dict[str, Any]:
    """`source_dir`, where `sepia` was imported from, and `frozen_code_dir`.

    A cluster array task can run from a read-only copy of the tracked
    tree made at submit, named in `BENCH_CODE_DIR`. Code imported from
    anywhere else would run under the copy's commit, so a mismatch
    raises rather than write a misattributed result.
    """
    frozen = os.environ.get("BENCH_CODE_DIR", "").strip() or None
    if frozen is not None and Path(frozen).resolve() != _REPO_ROOT:
        raise RuntimeError(
            f"BENCH_CODE_DIR is {frozen}, but sepia was imported from "
            f"{_REPO_ROOT}. The task must run the frozen copy: put it first "
            "on PYTHONPATH."
        )
    return {"source_dir": str(_REPO_ROOT), "frozen_code_dir": frozen}


def _capture_code_tree(git_state: dict[str, Any]) -> str | None:
    """`git_code_tree`: the hash of HEAD's tracked tree less the paths of
    `sepia.code_identity.CODE_TREE_EXCLUDED` (`data/out/results/`, `site/`,
    ...).

    Unlike `git_tree`, it does not move with the results-only commits of
    the results push, so runs on identical code compare equal;
    `leaderboard.ranking` prefers it to `git_tree`. Like
    `git_tree` it is HEAD's: read it with `git_dirty`. From `BENCH_CODE_TREE`
    when the commit came from the environment (hashed at submit; None when
    the submit did not export it), else from git, best-effort;
    None when neither gave the commit.
    """
    if git_state["git_commit_source"] == "env":
        return os.environ.get("BENCH_CODE_TREE", "").strip() or None
    if git_state["git_commit_source"] != "git":
        return None
    try:
        from sepia.code_identity import code_tree_sha256

        return code_tree_sha256(str(_REPO_ROOT), timeout=_GIT_TIMEOUT_S)
    except Exception as e:
        logger.warning(f"Could not hash the code tree: {e}")
        return None


#: `sepia.code_identity.python_env_lines()` of this process, computed once.
_PYTHON_ENV_LINES: list[str] | None = None


def _capture_python_env() -> dict[str, Any]:
    """`python_env_sha256` of this interpreter's installed distributions,
    beside `python_env_sha256_at_submit` and `allow_env_drift`.

    A cluster task runs the live venv, which a `uv sync` or `uv pip
    install` can change mid-array. A submit script
    exports the submit-time digest as `BENCH_PYTHON_ENV_SHA256`; a mismatch
    raises, like a mismatched `BENCH_CODE_DIR`, unless `BENCH_ALLOW_ENV_DRIFT=1`,
    which is recorded. Without the variable (a local run) nothing is
    checked. `package_versions` still names the packages that matter most.
    """
    global _PYTHON_ENV_LINES
    from sepia.code_identity import python_env_lines, python_env_sha256

    at_submit = os.environ.get("BENCH_PYTHON_ENV_SHA256", "").strip() or None
    allow_drift = os.environ.get("BENCH_ALLOW_ENV_DRIFT", "").strip() == "1"
    try:
        if _PYTHON_ENV_LINES is None:
            _PYTHON_ENV_LINES = python_env_lines()
        lines = _PYTHON_ENV_LINES
        digest: str | None = python_env_sha256(lines)
    except Exception as e:
        # Unknown is no match: a submitted run refuses, a local one notes it.
        if at_submit is not None and not allow_drift:
            raise RuntimeError(
                f"Could not check the Python environment against "
                f"BENCH_PYTHON_ENV_SHA256: {e}"
            ) from e
        logger.warning(f"Could not list the installed distributions: {e}")
        lines, digest = [], None
    if at_submit is not None and digest != at_submit:
        listed = Path(os.environ.get("BENCH_CODE_DIR", "").strip() or ".")
        listed = listed / "BENCH_PYTHON_ENV"
        changed = ""
        if listed.is_file() and lines:
            before = set(listed.read_text().splitlines())
            now = set(lines)
            changed = (
                f" Removed: {sorted(before - now)[:10]}; "
                f"added: {sorted(now - before)[:10]}."
            )
        message = (
            f"The Python environment changed since submit: its digest is "
            f"{digest}, BENCH_PYTHON_ENV_SHA256 is {at_submit}.{changed}"
        )
        if not allow_drift:
            raise RuntimeError(
                f"{message} Restore it, or set BENCH_ALLOW_ENV_DRIFT=1 to run "
                "(and record) anyway."
            )
        logger.warning(f"{message} Running anyway: BENCH_ALLOW_ENV_DRIFT=1.")
    return {
        "python_env_sha256": digest,
        "python_env_sha256_at_submit": at_submit,
        "allow_env_drift": allow_drift,
    }


#: Where a dirty submit saves its edited Git LFS files, beside its diff
#: (the submit script's BENCH_DIFF_LFS_DIR).
GIT_DIFF_LFS_DIRNAME = "git_diff_lfs"


def _copy_submit_diff(run_dir: Path) -> str | None:
    """Copy a dirty submit's saved `git diff HEAD` into the run directory.

    A `BENCH_ALLOW_DIRTY=1` submit saves its diff in the frozen copy, because
    the compute node has no git to ask; this puts it where a local run's
    `_write_git_diff` puts its own. The diff of an edited Git LFS file is
    only its pointer, so the files the submit saved under `git_diff_lfs/`
    come along. Best-effort: the file name, or None after
    a warning.
    """
    frozen = os.environ.get("BENCH_CODE_DIR", "").strip()
    source = Path(frozen) / GIT_DIFF_FILENAME if frozen else None
    if source is None or not source.is_file():
        logger.warning(
            "A dirty submit should have saved its git diff at "
            f"{source or '$BENCH_CODE_DIR/' + GIT_DIFF_FILENAME}; none found."
        )
        return None
    try:
        import shutil

        shutil.copyfile(source, run_dir / GIT_DIFF_FILENAME)
        # File by file: copytree would carry the frozen copy's read-only
        # modes into the run directory.
        lfs = source.parent / GIT_DIFF_LFS_DIRNAME
        for saved in sorted(lfs.rglob("*")) if lfs.is_dir() else []:
            if saved.is_file():
                target = run_dir / GIT_DIFF_LFS_DIRNAME / saved.relative_to(lfs)
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(saved, target)
    except OSError as e:
        logger.warning(f"Could not copy the submit-time git diff: {e}")
        return None
    return GIT_DIFF_FILENAME


def _write_git_diff(run_dir: Path) -> str | None:
    """Write a dirty checkout's `git diff HEAD` into the run directory.

    A `-dirty` sha says the tree was edited, not how; the diff is what makes
    such a run reproducible. `git status --porcelain` goes
    first as `#` comment lines, because `git diff HEAD` leaves untracked
    files out and `git apply` skips text before the first diff header; a
    diff over `_GIT_DIFF_MAX_BYTES` is replaced by its `--stat`. Returns
    the file name, relative to *run_dir*, or None after a warning: it never
    fails the run.
    """
    try:
        status = _git("status", "--porcelain")
        diff = _git("diff", "HEAD")
        size = len(diff.encode())
        if size > _GIT_DIFF_MAX_BYTES:
            stat = _git("diff", "HEAD", "--stat")
            diff = (
                f"# git diff HEAD omitted: {size:,} bytes, over the "
                f"{_GIT_DIFF_MAX_BYTES:,}-byte cap. Its --stat:\n"
                + "".join(f"# {line}\n" for line in stat.splitlines())
            )
        header = "".join(f"# {line}\n" for line in status.splitlines())
        (run_dir / GIT_DIFF_FILENAME).write_text(
            f"# git status --porcelain at run start:\n{header}\n{diff}"
        )
    except Exception as e:
        logger.warning(f"Could not write the dirty tree's git diff: {e}")
        return None
    return GIT_DIFF_FILENAME


def _utc_now() -> str:
    """The current time as an ISO 8601 UTC timestamp, to the second."""
    # Its own import, not the module's `datetime`: tests freeze that one to
    # pin the run-directory name, and this clock must keep running.
    from datetime import datetime as clock
    from datetime import timezone

    return clock.now(timezone.utc).isoformat(timespec="seconds")


def _monotonic() -> float:
    """A clock for durations, immune to the wall clock being reset."""
    import time

    return time.monotonic()


def _sha256_file(path: Path | str) -> str:
    """The sha256 of a file, read in chunks; raises OSError like `open`."""
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _capture_split_manifest(config: dict | None) -> dict[str, Any]:
    """`split_manifest_path` and `split_manifest_sha256` of the split or fold
    manifest this run reads.

    A manifest rebuilt between two runs (the adel and msk folds depend on
    PYTHONHASHSEED when rebuilt) changes every number and would leave no
    other trace. The path is the split provider's `path`, else the
    dataset's own `splits_path`, where hancock keeps
    the manifest it hands to a `DatasetSplitProvider`;
    an `AllSamplesTestProvider` (an external test set) reads none, whatever
    its dataset declares. Both None when no manifest is read (the
    metadata-backed cohorts carry their split in `metadata.csv`, which
    `_capture_dataset_metadata` hashes). When the file is unreadable, its
    path is kept and its hash is None.
    """
    empty: dict[str, Any] = {
        "split_manifest_path": None,
        "split_manifest_sha256": None,
    }
    if not isinstance(config, dict):
        return empty
    provider = config.get("splits_provider") or config.get("folds_provider")
    provider = provider if isinstance(provider, dict) else {}
    path = provider.get("path")
    dataset = config.get("dataset")
    if (
        not path
        and isinstance(dataset, dict)
        and provider.get("type") != "AllSamplesTestProvider"
    ):
        path = dataset.get("splits_path")
    if not path:
        return empty
    try:
        digest = _sha256_file(str(path))
    except OSError as e:
        logger.warning(f"Could not hash split manifest {path}: {e}")
        return {"split_manifest_path": str(path), "split_manifest_sha256": None}
    return {"split_manifest_path": str(path), "split_manifest_sha256": digest}


def _capture_dataset_metadata(config: dict | None) -> dict[str, Any]:
    """`dataset_metadata_path` and `dataset_metadata_sha256` of the metadata
    file the dataset reads.

    Five cohorts name no manifest in their split provider:
    her2_ihc_40x, mihic and lysto_256 read their split, labels
    and tile list from this file, hancock its labels
    and tiles (its split is `dataset.splits_path`, see
    `_capture_split_manifest`). Hashed for every cohort that names one: the
    dataset's `metadata_path` (the three whose `enrich_config_fn` resolves
    it), else `data_dir / metadata_name`. Both None when the config names
    neither. When the file is unreadable, its path is kept and its hash is
    None.
    """
    empty: dict[str, Any] = {
        "dataset_metadata_path": None,
        "dataset_metadata_sha256": None,
    }
    dataset = config.get("dataset") if isinstance(config, dict) else None
    if not isinstance(dataset, dict):
        return empty
    path = dataset.get("metadata_path")
    if not path and dataset.get("metadata_name") and dataset.get("data_dir"):
        path = Path(str(dataset["data_dir"])) / str(dataset["metadata_name"])
    if not path:
        return empty
    try:
        digest = _sha256_file(str(path))
    except OSError as e:
        logger.warning(f"Could not hash dataset metadata {path}: {e}")
        return {
            "dataset_metadata_path": str(path),
            "dataset_metadata_sha256": None,
        }
    return {
        "dataset_metadata_path": str(path),
        "dataset_metadata_sha256": digest,
    }


def capture_split_identity(
    dataset: Any, external_test_configs: dict[str, dict] | None = None
) -> dict[str, Any]:
    """The count and sha256 of the sample ids every split of the run holds.

    Hashing the files a split comes from says whether they changed, not
    what the run drew from them after a `split_transform`, a cohort
    restriction (hancock keeps 460 of 722 patients) or a subsample. This
    digests the ids the views of *dataset* (the run's
    `BenchmarkBaseDataset`) hold, per fold: `train`, `val` and the `test`
    that fold is scored on (the shared test set, repeated, on plain folds;
    its outer fold's on nested ones; `internal_test` when external sets are
    attached). Each external set gets its test digest beside the manifest
    and metadata hashes of its own config in *external_test_configs*, keyed
    like `dataset.external_test_keys`. Digests only,
    never the ids.

    The result is `{"folds": [{"fold": <int | None>, "train": {"n",
    "sha256"}, "val": ..., "test": ...}, ...], "external": {<key>:
    {"test": ..., "split_manifest_path", "split_manifest_sha256",
    "dataset_metadata_path", "dataset_metadata_sha256"}}}`, or
    `{"error": repr(e)}` after a warning: provenance must not fail a run.
    """
    from sepia.utils import sample_digest

    try:
        available = dataset.available_splits
        nested = dataset.outer_folds is not None
        test_split = next(
            (s for s in ("internal_test", "test") if s in available), None
        )
        folds: list[int | None] = (
            list(range(dataset.nb_folds)) if dataset.is_kfold else [None]
        )
        entries = []
        for fold in folds:
            entry: dict[str, Any] = {"fold": fold}
            for split in ("train", "val"):
                if split in available:
                    entry[split] = sample_digest(
                        dataset.get_split(split, fold).sample_ids
                    )
            if test_split is not None:
                entry["test"] = sample_digest(
                    dataset.get_split(
                        test_split, fold if nested else None
                    ).sample_ids
                )
            entries.append(entry)

        external: dict[str, Any] = {}
        for key in getattr(dataset, "external_test_keys", []):
            ext_config = (external_test_configs or {}).get(key)
            external[key] = {
                "test": sample_digest(
                    dataset.get_split(f"test_{key}").sample_ids
                ),
                **_capture_split_manifest(ext_config),
                **_capture_dataset_metadata(ext_config),
            }
    except Exception as e:
        logger.warning(f"Could not record the split identity: {e!r}")
        return {"error": repr(e)}
    return {"folds": entries, "external": external}


#: The root attributes of a features file that identify how it was made, as
#: `leaderboard.models.extract_features` stamps them. Named here rather than
#: imported: `sepia` does not import `leaderboard`.
_FEATURES_FILE_ATTRS = (
    "pipeline_fingerprint",
    "created_at",
    "format_version",
    "extraction_library_versions",
    # Which copy of the cohort the vectors came from: its Hub revision, or
    # its metadata.csv digest.
    "dataset_identity",
)

#: The JSON list of per-session stamps the extraction appends, and the
#: summary of the older sessions it no longer keeps (`EXTRACTION_SESSIONS_KEY`
#: and `EXTRACTION_SESSIONS_DROPPED_KEY` in `leaderboard.models.
#: extract_features`).
_FEATURES_FILE_SESSIONS_ATTR = "extraction_sessions"
_FEATURES_FILE_SESSIONS_DROPPED_ATTR = "extraction_sessions_dropped"


def capture_features_file(storage: Any, path: Path | str) -> dict[str, Any]:
    """How the features file at *path* was extracted, as its own stamps say.

    `sepia.benchmark` records it for the primary file and each external
    set's, so a result says which vectors it was trained on. Everything
    is read back from *storage*'s metadata, never
    recomputed here: `path`; each of `_FEATURES_FILE_ATTRS`, None when
    absent, with `extraction_library_versions` and `dataset_identity`
    decoded from their JSON; `extraction_sessions`, the session stamps
    (which commit and GPU wrote how many vectors, under
    which fingerprint), None for a file without stamps, each copied
    without the `host` field some caches carry (the file is not
    rewritten); `extraction_sessions_dropped`, the summary of sessions
    pruned from the kept list, when the file has one.
    `fingerprint_matched` is False when any session, kept or dropped, ran
    under another fingerprint than the stored one or with
    `fingerprint_status` "stale_allowed", and
    `allow_stale_features` True when any ran with
    `BENCH_ALLOW_STALE_FEATURES`; both None without stamps. So a cache
    resumed on another GPU, or reused stale, does not read like a clean
    one. Unreadable metadata logs a warning and leaves every key but
    `path` None.
    """
    record: dict[str, Any] = {"path": str(path)}
    record.update(dict.fromkeys(_FEATURES_FILE_ATTRS))
    record.update(
        dict.fromkeys((
            _FEATURES_FILE_SESSIONS_ATTR,
            "fingerprint_matched",
            "allow_stale_features",
        ))
    )
    try:
        metadata = storage.get_metadata()
    except Exception as e:
        logger.warning(f"Could not read the attributes of {path}: {e!r}")
        return record
    for key in _FEATURES_FILE_ATTRS:
        value = metadata.get(key)
        if isinstance(value, bytes):
            value = value.decode()
        if value is not None and key in (
            "extraction_library_versions",
            "dataset_identity",
        ):
            try:
                value = json.loads(value)
            except (TypeError, ValueError):
                value = str(value)
        elif value is not None:
            value = str(value)
        record[key] = value

    sessions = metadata.get(_FEATURES_FILE_SESSIONS_ATTR)
    if isinstance(sessions, bytes):
        sessions = sessions.decode()
    if sessions is not None:
        try:
            sessions = json.loads(sessions)
        except (TypeError, ValueError):
            logger.warning(f"Unreadable extraction sessions in {path}.")
            sessions = None
    if isinstance(sessions, list) and sessions:
        stored = record["pipeline_fingerprint"]
        # The machine's hostname is not recorded: some caches' stamps name
        # it, so the record copies each one without its `host`.
        record[_FEATURES_FILE_SESSIONS_ATTR] = [
            {k: v for k, v in s.items() if k != "host"}
            if isinstance(s, dict)
            else s
            for s in sessions
        ]
        record["fingerprint_matched"] = all(
            s.get("fingerprint_status") != "stale_allowed"
            and s.get("pipeline_fingerprint") == stored
            for s in sessions
        )
        record["allow_stale_features"] = any(
            bool(s.get("allow_stale_features")) for s in sessions
        )
        # Sessions older than the kept list still count: a stale reuse
        # must not read as clean once 50 newer sessions have pushed it out.
        dropped = metadata.get(_FEATURES_FILE_SESSIONS_DROPPED_ATTR)
        if isinstance(dropped, bytes):
            dropped = dropped.decode()
        if dropped:
            try:
                dropped = json.loads(dropped)
            except (TypeError, ValueError):
                logger.warning(f"Unreadable dropped-session summary in {path}.")
                dropped = None
        if isinstance(dropped, dict):
            record[_FEATURES_FILE_SESSIONS_DROPPED_ATTR] = dropped
            if dropped.get("stale_allowed") or any(
                digest != stored
                for digest in dropped.get("pipeline_fingerprints", [])
            ):
                record["fingerprint_matched"] = False
            if dropped.get("stale_allowed"):
                record["allow_stale_features"] = True
    return record


#: Distributions whose version can move a reported number: the model
#: stack, the numerics that compute the metrics (kappa, AUROC, QWK and the
#: Spearman/Pearson statistics come from scikit-learn and scipy), and the
#: rest of the data path: scikit-image's watershed
#: separates the instances PQ scores, h5py reads the features, Pillow
#: decodes the tiles, pyarrow writes the prediction tables, and xformers
#: (optional, the `midnight` extra) changes the attention kernel when it is
#: installed. An absent one is left out.
_TRACKED_DISTRIBUTIONS = (
    "torch",
    "torchvision",
    "timm",
    "transformers",
    "numpy",
    "scikit-learn",
    "scipy",
    "scikit-image",
    "h5py",
    "pillow",
    "pyarrow",
    "xformers",
)


def _capture_package_versions() -> dict[str, str]:
    """`package_versions`: the installed version of each tracked distribution.

    Read from the distributions' metadata, so an absent optional package
    (transformers, timm, torchvision) is left out and never drops the
    others.
    """
    from importlib import metadata

    versions: dict[str, str] = {}
    for name in _TRACKED_DISTRIBUTIONS:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            pass
        except Exception as e:
            logger.warning(f"Could not determine {name} version: {e}")
    return versions


def _capture_runtime() -> dict[str, Any]:
    """`runtime`: the `python`, `cuda`, `cudnn` and `gpu` a run executed on."""
    import platform

    runtime: dict[str, Any] = {
        "python": platform.python_version(),
        "cuda": None,
        "cudnn": None,
        "gpu": None,
    }
    try:
        import torch

        runtime["cuda"] = torch.version.cuda
        runtime["cudnn"] = torch.backends.cudnn.version()
        if torch.cuda.is_available():
            runtime["gpu"] = torch.cuda.get_device_name(0)
    except Exception as e:
        logger.warning(f"Could not determine the CUDA runtime: {e}")
    return runtime


class BenchmarkLogger:
    """Everything one benchmark run writes, in its own run directory.

    The run directory is `output_dir/experiment_name/<timestamp>[-<n>]/`:
    `final_results.json`, `results.json` and `<phase>_metrics.csv` (the
    epoch history, flushed every epoch), `predictions/` (the per-sample
    tables and their JSON sidecars), `model.pt` and `checkpoints/`,
    `benchmark.log` and, for a dirty tree, `git_diff.patch`; plus one W&B
    run when `use_wandb`.

    Invariant: nothing but metrics in the places read as metrics. Every
    top-level key of `final_results.json` other than the blocks
    `provenance`, `per_model_metrics`, `task_metadata` and `predictions` is
    a scalar metric to `leaderboard/ranking.py` and the site build, and
    every column of `<phase>_metrics.csv` outside `epoch`, `phase`,
    `timestamp` and `fold` is one to the training-curve tooling.

    *config* is the merged config `sepia.benchmark.run_benchmark` builds,
    recorded verbatim as `provenance.config`, where `leaderboard.ranking`
    reads a smoke run's config layers (`is_smoke_result`) and `use_fake`
    to keep both off the board; its `config_path` and `run_kind` (stamped
    by `leaderboard.benchmark.benchmark`) get provenance keys of their
    own. *use_wandb* comes from the master's `benchmark_logger` block; a
    missing wandb or a failed `wandb.init` leaves the run on local logging.
    `WANDB_PROJECT`, when set, overrides *wandb_project*, so one job
    script can route its runs elsewhere.
    """

    def __init__(
        self,
        experiment_name: str,
        output_dir: Path,
        log_interval: int = 10,
        use_wandb: bool = False,
        wandb_project: str | None = None,
        config: dict | None = None,
    ):
        self.experiment_name = experiment_name
        self.output_dir = output_dir
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.log_interval = log_interval
        self._config = config

        # Captured once: the commit, packages and runtime belong to the
        # process, not to one result. `leaderboard.ranking` admits a
        # current-protocol result only when this record shows a frozen copy,
        # a clean, pushed, known commit and the Python environment it was
        # submitted with. Annotated `dict[str, Any]`: mypy
        # would infer a union from the mixed values and reject
        # `_wandb_run_config`'s `["package_versions"].items()`.
        git_state = _capture_git_state()
        code_dir = _capture_code_dir()
        python_env = _capture_python_env()
        run_config = config if isinstance(config, dict) else {}
        self._started_monotonic = _monotonic()
        self._provenance: dict[str, Any] = {
            "git_commit": git_state["git_commit"],
            "git_commit_source": git_state["git_commit_source"],
            "git_dirty": git_state["git_dirty"],
            "git_tree": git_state["git_tree"],
            "git_code_tree": _capture_code_tree(git_state),
            # True when the submit ran with BENCH_ALLOW_UNPUSHED=1: the commit
            # was on no remote branch, so it can vanish with a reset. None
            # for a run not submitted through the frozen path.
            "git_unpushed": _env_flag("BENCH_UNPUSHED"),
            # Set below, once the run directory exists.
            "git_diff": None,
            **code_dir,
            **python_env,
            "protocol_version": PROTOCOL_VERSION,
            # Stamped onto the master by `leaderboard.benchmark.benchmark`:
            # the file that produced the run, and whether
            # it is a benchmark or an ablation run; `leaderboard.ranking`
            # keeps any `run_kind` but "benchmark" off the board.
            "config_path": run_config.get("config_path"),
            "run_kind": run_config.get("run_kind") or "benchmark",
            "package_versions": _capture_package_versions(),
            "runtime": _capture_runtime(),
            # From logger construction, which is after feature extraction,
            # to `log_final_results`.
            "timing": {
                "started_at": _utc_now(),
                "finished_at": None,
                "duration_seconds": None,
            },
            **_capture_split_manifest(self._config),
            **_capture_dataset_metadata(self._config),
            "config": self._config,
        }

        # The timestamp resolves to the second, and array tasks sharing a
        # (dataset, model) can start in the same one: a shared run_dir would
        # have one overwrite the other's final_results.json with both jobs
        # exiting 0. So the directory is claimed exclusively (mkdir is
        # atomic: one racing process wins each name) and a clash steps to
        # the next `-<n>`.
        base = (
            self.output_dir
            / experiment_name
            / datetime.now().strftime("%Y%m%d_%H%M%S")
        )
        run_dir, suffix = base, 2
        while True:
            try:
                run_dir.mkdir(parents=True, exist_ok=False)
                break
            except FileExistsError:
                run_dir = base.with_name(f"{base.name}-{suffix}")
                suffix += 1
        self.run_dir = run_dir
        logger.info(f"Experiment name: {experiment_name}.")
        logger.info(f"Logger initialized at {str(self.run_dir)}.")
        if git_state["git_dirty"]:
            self._provenance["git_diff"] = (
                _copy_submit_diff(self.run_dir)
                if git_state["git_commit_source"] == "env"
                else _write_git_diff(self.run_dir)
            )

        logger.add(
            self.run_dir / "benchmark.log",
            format="{time:YYYY-MM-DD HH:mm:ss} | {level} | {message}",
            level="INFO",
        )

        # wandb is an optional extra (`make install-wandb`) that neither
        # `make install` nor `make install-ci` installs, yet master.yaml,
        # the default config of a bare `leaderboard/benchmark.py` and of
        # `make setup`'s smoke test (scripts/setup/smoke_test.py), sets
        # `use_wandb`. So a missing wandb degrades to local logging instead
        # of refusing to run, and loudly (the warning also lands in
        # benchmark.log): a long array task that silently tracked nothing is
        # the expensive failure. A cluster submit script can preflight
        # `import wandb` to fail at submit instead.
        if use_wandb and not WANDB_IMPORT_SUCCESS:
            logger.warning(
                "use_wandb=True but wandb is not installed -- continuing "
                "with console + JSON/CSV logging only. Install it with "
                "`make install-wandb`, or `uv pip install wandb` in a venv "
                "built with other extras (a `uv sync --extra wandb` "
                "there would prune every other extra)."
            )
            use_wandb = False

        self.use_wandb = use_wandb
        if self.use_wandb:
            # `wandb.init` can fail for reasons unrelated to the benchmark (a
            # full scratch filesystem, an unwritable WANDB_DIR, its service
            # failing to spawn), and a shared cause would fail every task of
            # an array.
            # Carry on locally; clearing `use_wandb` keeps `log_epoch`,
            # `log_final_results` and `close` off the run that was not made.
            try:
                self._init_wandb(wandb_project=wandb_project, config=config)
            except Exception as e:
                logger.warning(
                    f"wandb.init failed ({e!r}) -- continuing with console "
                    "+ JSON/CSV logging only."
                )
                self.use_wandb = False

        # phase -> the `log_epoch` entries `save_results` writes.
        self.history: dict[str, list] = defaultdict(list)
        # (phase, metric, epoch) -> one value per (fold, seed) that reached
        # that epoch. Feeds the mean curves `close()` emits; see `log_epoch`.
        self._epoch_series: dict[tuple[str, str, int], list[float]] = (
            defaultdict(list)
        )

        # The non-metric records of `log_metric_samples`, `log_run_metadata`
        # and `save_predictions`, kept out of `history` (class docstring).
        self.metric_samples: list[dict] = []
        self.run_metadata: dict = {}
        # Every prediction table written this run, for the manifest.
        self._prediction_files: list[dict] = []

    def add_provenance(self, **entries: Any) -> None:
        """Add JSON-serializable blocks to `final_results.json`'s `provenance`.

        For what only the built pipeline knows: `sepia.benchmark.run_benchmark`
        adds `split_identity` and `features_files` here.
        """
        self._provenance.update(entries)

    def _init_wandb(self, wandb_project: str | None, config: dict | None):
        """Start the one W&B run of this (model, dataset) pair.

        The identity comes from `_parse_run_identity`, since every client
        config names its experiment `benchmark`: `name`
        `<dataset>__<model>[__<extract_mode>]`, like the results path;
        `group` the dataset, so the runs a leaderboard column compares sit
        together; `job_type` the model; `tags` `dataset:`, `model:`,
        `extract:` and `task:`. Outside a results tree they fall back to
        `experiment_name` and "benchmark". Fold and seed go into the metric
        keys (`_series_suffix`), not the identity: a run per (pair, fold,
        seed) would make O(10k) offline run directories for
        a sync step to upload one at a time. `config` is
        `_wandb_run_config`'s summary.
        """
        # Unreachable while `__init__` checks WANDB_IMPORT_SUCCESS first.
        ensure_wandb_import()

        dataset, model, extract_mode = _parse_run_identity(self.output_dir)

        # Without --dataset/--model, `leaderboard/benchmark.py` runs every
        # pair in one process, and a pair that raised never reached
        # `close()`. `wandb.init` with a live run returns that run instead
        # of a new one, grafting this pair's metrics onto the previous
        # pair's; finish it first, as failed.
        if wandb.run is not None:
            logger.warning(
                f"A wandb run ({wandb.run.name}) was still open when "
                f"{self.experiment_name} started -- its benchmark must have "
                "raised before close(). Finishing it as failed."
            )
            wandb.finish(exit_code=1)

        # Compute nodes without network: an online `wandb.init` there
        # retries before giving up, burning allocated GPU minutes. Cluster
        # array scripts set WANDB_MODE=offline;
        # as a backstop, HF_HUB_OFFLINE=1, which they all export, selects
        # offline mode when WANDB_MODE is unset; a set WANDB_MODE always wins.
        mode = os.environ.get("WANDB_MODE")
        if mode is None and os.environ.get("HF_HUB_OFFLINE") == "1":
            logger.info(
                "HF_HUB_OFFLINE=1 and WANDB_MODE unset -- forcing wandb "
                "offline; sync later with `wandb sync`."
            )
            mode = "offline"

        name_parts = [p for p in (dataset, model, extract_mode) if p]
        run_name = "__".join(name_parts) if name_parts else self.experiment_name
        task_type = (config or {}).get("task", {}).get("type")

        init_kwargs: dict = {
            # WANDB_PROJECT, then the argument (master.yaml's repo-wide
            # value), then "sepia": the env var is the only per-job lever a
            # job script has.
            "project": os.environ.get("WANDB_PROJECT")
            or wandb_project
            or "sepia",
            "name": run_name,
            "group": dataset or self.experiment_name,
            "job_type": model or "benchmark",
            "tags": [
                f"{label}:{value}"
                for label, value in (
                    ("dataset", dataset),
                    ("model", model),
                    ("extract", extract_mode),
                    ("task", task_type),
                )
                if value
            ],
            "config": self._wandb_run_config(
                dataset=dataset,
                model=model,
                extract_mode=extract_mode,
                config=config,
            ),
        }
        if mode is not None:
            init_kwargs["mode"] = mode

        # `dir=` beats WANDB_DIR, so it is passed only when WANDB_DIR is
        # unset: the array scripts point WANDB_DIR at the one root the sync
        # step reads; elsewhere the offline run
        # sits in the run directory.
        if "WANDB_DIR" not in os.environ:
            init_kwargs["dir"] = str(self.run_dir)

        wandb.init(**init_kwargs)

        # Plot against `epoch`, on which every `_series_suffix` key is
        # monotone, not W&B's `_step`, which counts log calls across all
        # folds and seeds. Guarded apart from `wandb.init`: if only this
        # declaration is rejected (a glob-handling difference between wandb
        # versions, say), the run is still good and falls back to `_step`.
        try:
            wandb.define_metric("epoch")
            wandb.define_metric("*", step_metric="epoch")
        except Exception as e:
            logger.warning(
                f"Could not set `epoch` as the wandb x-axis ({e!r}) -- "
                "charts will use wandb's default step counter."
            )

    def _wandb_run_config(
        self,
        dataset: str | None,
        model: str | None,
        extract_mode: str | None,
        config: dict | None,
    ) -> dict:
        """The scalars worth filtering and grouping by in W&B's runs table.

        Not the merged config, which W&B cannot serialize (Path objects
        from `!path`, built sub-dicts) and which `provenance` already holds.
        None values are left out.
        """
        config = config or {}
        runner = config.get("runner", {})
        _defaults = _runner_defaults()
        optimizer = config.get("optimizer", {})
        dataloader = config.get("dataloader", {})

        summary = {
            "dataset": dataset,
            "model": model,
            "extract_mode": extract_mode,
            "task": config.get("task", {}).get("type"),
            "lr": optimizer.get("lr"),
            "weight_decay": optimizer.get("weight_decay"),
            "batch_size": dataloader.get("batch_size"),
            "max_epochs": runner.get("max_epochs"),
            "nb_steps": runner.get("nb_steps"),
            "n_models_per_split": runner.get("n_models_per_split"),
            # The effective values: a dataset that does not declare them
            # early-stops on `RunnerConfig`'s defaults, and would otherwise
            # get a blank column.
            "monitor_metric": runner.get("monitor_metric")
            or _defaults["monitor_metric"],
            "monitor_mode": runner.get("monitor_mode")
            or _defaults["monitor_mode"],
            "git_commit": self._provenance.get("git_commit"),
        }
        summary.update({
            f"version_{pkg}": version
            for pkg, version in self._provenance["package_versions"].items()
        })
        return {k: v for k, v in summary.items() if v is not None}

    def log_epoch(
        self,
        phase: str,
        epoch: int,
        metrics: dict,
        fold: int | None = None,
        seed: int | None = None,
        verbose: bool = False,
    ):
        """Record one epoch's *metrics* for *phase* ("train", "val", "test").

        The entry (`epoch`, `phase`, `timestamp`, `fold` when given, then
        the metrics) goes to `history`, the log and, under `_series_suffix`
        keys, W&B. *seed*, the per-model seed `Runner._train_seeded_models`
        computes, only names the W&B series: as a `<phase>_metrics.csv`
        column it would read as a metric (class docstring), in
        the training-curve tooling.
        """
        log_entry = {
            "epoch": epoch,
            "phase": phase,
            "timestamp": datetime.now().isoformat(),
            **metrics,
        }

        if fold is not None:
            log_entry["fold"] = fold

        self.history[phase].append(log_entry)

        metrics_str = ", ".join([f"{k}={v:.4f}" for k, v in metrics.items()])
        fold_str = f" [Fold {fold}]" if fold is not None else ""
        seed_str = f" [Seed {seed}]" if seed is not None else ""
        logger.info(
            f"Epoch {epoch}{fold_str}{seed_str} - {phase}: {metrics_str}"
        )

        # One W&B key per (phase, metric, fold, seed); the key carries fold
        # and seed, which are not logged as values of their own.
        if self.use_wandb:
            suffix = _series_suffix(fold=fold, seed=seed)
            log_dict = {f"{phase}/{k}{suffix}": v for k, v in metrics.items()}
            log_dict["epoch"] = epoch
            wandb.log(log_dict)

            # For the across-(fold, seed) mean curve `close()` emits: the
            # (fold, seed) loops run in sequence, so when seed 0 logs epoch
            # 5 the other seeds have not run. Kept out of `history`.
            for name, value in metrics.items():
                if isinstance(value, (int, float)) and not isinstance(
                    value, bool
                ):
                    self._epoch_series[(phase, name, epoch)].append(
                        float(value)
                    )

        # Flushed every epoch, not only in `close()`, so a job killed by its
        # wall-clock limit loses only the epoch in flight. The
        # cost, tens of KB rewritten per epoch, is immaterial next to a
        # forward pass.
        self._flush_results()

    def _flush_results(self) -> None:
        """`save_results()` inside the training loop, best-effort.

        A full or transiently failing filesystem must cost only this
        flush, never a healthy run. `close()` calls `save_results()`
        unguarded, where a failure is worth surfacing.
        """
        try:
            self.save_results()
        except Exception as e:
            logger.warning(f"Incremental save_results failed ({e!r}).")

    def save_results(self):
        """Write `history` to `results.json` and `<phase>_metrics.csv`, and
        the sidecar.
        """
        with open(self.run_dir / "results.json", "w") as f:
            json.dump(_json_safe(self.history), f, indent=2, allow_nan=False)

        for phase, entries in self.history.items():
            if entries:
                df = pd.DataFrame(entries)
                df.to_csv(self.run_dir / f"{phase}_metrics.csv", index=False)

        # Per-(fold, seed) metric values and the label maps needed to read
        # the prediction tables. Written on every flush, so they survive a
        # wall-clock kill like the CSVs above -- `final_results.json` also
        # carries them, but only if the run reaches its end.
        self._write_sidecar()

    def _write_sidecar(self) -> None:
        """Rewrite, whole, the small non-metric files in `predictions/`.

        `metadata.json` (`run_metadata`: label maps, task type),
        `per_model_metrics.json` (`metric_samples`: per scope, one entry per
        model) and `manifest.json` (the prediction tables written so far),
        each once it has content. Kept out of `results.json` and the CSVs
        (class docstring).
        """
        if not (
            self.metric_samples or self.run_metadata or self._prediction_files
        ):
            return
        target = self.run_dir / PREDICTIONS_DIRNAME
        target.mkdir(parents=True, exist_ok=True)

        # NaN as null, as in `final_results.json`, which carries the same
        # per-model values.
        for name, blob in (
            ("metadata.json", self.run_metadata),
            ("per_model_metrics.json", self.metric_samples),
            ("manifest.json", self._prediction_files),
        ):
            if blob:
                with open(target / name, "w") as f:
                    json.dump(
                        _json_safe(blob),
                        f,
                        indent=2,
                        default=str,
                        allow_nan=False,
                    )

    def log_run_metadata(self, metadata: dict) -> None:
        """Merge JSON-serializable *metadata* into the run's `run_metadata`.

        Written to `predictions/metadata.json` now and on every flush, and
        into `final_results.json` as `task_metadata`. It holds what reading
        the prediction tables needs and only the run knows: `idx_to_label`
        (`preds=3` on mihic is "Stroma"), built from the split's own labels
        (`LabelsStatsComputer` -> `TileClassificationTask.setup`), and the
        dense tasks' `class_names`, which name the count columns.
        """
        self.run_metadata.update(metadata)
        self._write_sidecar()

    def log_metric_samples(self, scope: str, entries: list[dict]) -> None:
        """Keep the per-model metric dicts behind one set of aggregates.

        `Runner._aggregate_metrics` reduces them to `mean` and `std(ddof=1)`;
        these summands are what a paired per-seed comparison (same splits,
        same seed, one flag flipped) needs. *scope* names what they
        aggregate, e.g. "val" (the per-fold CV diagnostic) or "test_seed" /
        "internal_test_seed" (the per-seed test report), matching the
        prefix/suffix pair of the aggregate keys. *entries* has one dict per
        trained model, in the order `_aggregate_metrics` saw them, each with
        its `fold` and `seed` where the caller knows them, so two runs line
        up by (fold, seed), not position. Written to
        `predictions/per_model_metrics.json` and `final_results.json`'s
        `per_model_metrics`, never among the aggregates (class docstring);
        an empty list is ignored.
        """
        if not entries:
            return
        self.metric_samples.append({"scope": scope, "entries": entries})
        self._write_sidecar()

    def save_predictions(
        self,
        tensors: dict,
        sample_ids: list[str] | None,
        split: str,
        fold: int | None = None,
        seed: int | None = None,
    ) -> "Path | None":
        """Write one evaluation pass's per-sample table; its path, or None.

        It writes `predictions/<split>[__fold<f>][__seed<s>].parquet`,
        one complete file per pass, never appended: a writer left open at
        the wall clock leaves a footer-less, unreadable file, while a whole
        one is readable as it lands. *split* is "train", "val", "test",
        "test_<key>" or "internal_test"; *fold* is None for a single-split
        dataset; *seed* is as `Runner._train_seeded_models` computes it.
        The columns are
        `_per_sample_frame`'s, from *tensors* (`OutputAccumulator.per_sample`),
        with `split`, then `fold` and `seed` when given, inserted after the
        join key; zstd, else snappy.

        The manifest entry records `file`, `split`, `fold`, `seed`, `tag`
        (always null, kept so every manifest has the same keys),
        `rows`, `columns` and the `sha256` taken right after the write, so
        a later copy can prove it holds these bytes. A
        failed write never raises: it is logged as an error and recorded as
        an entry with `"failed": true` and its `error`, which
        the results push refuses to copy as complete. An empty
        table returns None and records nothing.
        """
        parts = [split]
        if fold is not None:
            parts.append(f"fold{fold}")
        if seed is not None:
            parts.append(f"seed{seed}")
        name = "__".join(parts) + ".parquet"
        try:
            frame = _per_sample_frame(tensors, sample_ids)
            if frame is None:
                return None

            target = self.run_dir / PREDICTIONS_DIRNAME
            target.mkdir(parents=True, exist_ok=True)
            path = target / name

            # Written as columns, not as index metadata, so a consumer can
            # concatenate every file in the directory and still know which
            # pass each row came from.
            frame.insert(1, "split", split)
            if fold is not None:
                frame.insert(2, "fold", fold)
            if seed is not None:
                frame.insert(3 if fold is not None else 2, "seed", seed)

            errors = []
            for compression in _PARQUET_COMPRESSION:
                try:
                    frame.to_parquet(path, index=False, compression=compression)
                    break
                except Exception as e:  # pragma: no cover - build-specific
                    errors.append(f"{compression}: {e!r}")
                    logger.debug(
                        f"parquet compression={compression} unavailable "
                        f"({e!r}); trying the next one."
                    )
            else:
                raise RuntimeError(
                    "no parquet compression worked: " + "; ".join(errors)
                )

            entry = {
                "file": path.name,
                "split": split,
                "fold": fold,
                "seed": seed,
                "tag": None,
                "rows": int(len(frame)),
                "columns": list(frame.columns),
                "sha256": _sha256_file(path),
            }
        except Exception as e:
            # A lost table must not cost the run its metrics, but whoever
            # copies the tables must see the loss, not only the log.
            logger.error(
                f"Could not store {split} predictions "
                f"(fold={fold}, seed={seed}): {e!r}."
            )
            self._record_prediction_file({
                "file": name,
                "split": split,
                "fold": fold,
                "seed": seed,
                "tag": None,
                "failed": True,
                "error": repr(e),
            })
            try:
                self._write_sidecar()
            except Exception as sidecar_error:
                logger.error(
                    "Could not record the failed prediction write in "
                    f"manifest.json either: {sidecar_error!r}."
                )
            return None

        # The table is written and hashed, so a manifest.json that cannot be
        # rewritten now must not mark it failed: the in-memory entry stands,
        # and the next sidecar write (the next table, metrics flush or
        # metadata update) carries it, as does final_results.json's
        # "predictions" block.
        self._record_prediction_file(entry)
        try:
            self._write_sidecar()
        except Exception as sidecar_error:
            logger.error(
                f"Stored {path.name}, but could not rewrite manifest.json "
                f"({sidecar_error!r}); the next sidecar write includes it."
            )
        logger.info(
            f"Stored {entry['rows']} {split} predictions "
            f"(fold={fold}, seed={seed}) to {path.name}."
        )
        return path

    def _record_prediction_file(self, entry: dict) -> None:
        """Add `entry` to the manifest, replacing any earlier entry for the
        same file, so one table never has two (one ok, one failed).
        """
        self._prediction_files[:] = [
            e for e in self._prediction_files if e.get("file") != entry["file"]
        ]
        self._prediction_files.append(entry)

    def log_final_results(self, results: dict):
        """Write `final_results.json`, and report *results* on the console and
        in the W&B summary.

        *results* is the flat dict of aggregate metrics
        (`test_accuracy_mean`, `test_accuracy_std`, ...) and the file's top
        level. Beside it go `provenance`, whose `timing` closes here, and,
        when non-empty, `per_model_metrics`, `task_metadata` and
        `predictions`. A non-finite metric is written as null.
        """
        # When the run ended, and how long it took.
        self._provenance["timing"].update({
            "finished_at": _utc_now(),
            "duration_seconds": round(
                _monotonic() - self._started_monotonic, 1
            ),
        })

        # The non-metric blocks go beside `results`, never into it: the
        # ranking, the site build and the console and W&B loops below take
        # every key of `results` for a scalar metric (class docstring).
        # `per_model_metrics` and `task_metadata` are also in
        # `predictions/*.json`, which survive a run that never gets here.
        payload = {**results, "provenance": self._provenance}
        if self.metric_samples:
            payload["per_model_metrics"] = self.metric_samples
        if self.run_metadata:
            payload["task_metadata"] = self.run_metadata
        if self._prediction_files:
            payload["predictions"] = self._prediction_files
        # NaN is written as null, never as a bare `NaN`, which is not JSON
        # (`_json_safe`). This names the keys a NaN
        # reached; `Runner._record_metric_samples` names the model.
        non_finite = sorted(
            k
            for k, v in results.items()
            if isinstance(v, float) and not math.isfinite(v)
        )
        if non_finite:
            logger.warning(
                f"{len(non_finite)} result(s) not finite, written as null: "
                + ", ".join(non_finite)
            )
        with open(self.run_dir / "final_results.json", "w") as f:
            json.dump(
                _json_safe(payload),
                f,
                indent=2,
                default=str,
                allow_nan=False,
            )

        # Console. Only floats take the fixed-point format: an interval's
        # `_ci95_unit` is a string and `_n` an int.
        logger.info("\n" + "=" * 50)
        logger.success("FINAL BENCHMARK RESULTS")
        logger.info("=" * 50)
        for k, v in results.items():
            logger.info(
                f"{k}: {v:.4f}" if isinstance(v, float) else f"{k}: {v}"
            )
        logger.info("=" * 50)

        # Also guarded on `wandb.run`: an AttributeError here, after the
        # whole run's compute, would fail its exit status over a tracking
        # detail.
        if self.use_wandb and wandb.run is not None:
            for k, v in results.items():
                wandb.run.summary[k] = v

    def save_checkpoint(
        self, state_dict: dict, filename: str = "model.pt"
    ) -> "Path":
        """Save *state_dict* at *filename* in the run directory; the path.

        *filename* may contain `/`, its directories created: the
        per-(fold, seed) checkpoints land under `checkpoints/`. The default,
        `model.pt` at the run root, is the path
        the checkpoint inspection tooling looks for, holding a full
        state_dict that loads with `strict=True`.
        """
        import torch

        path = self.run_dir / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(state_dict, str(path))
        logger.info(f"Checkpoint saved to {str(path)}.")
        return path

    def _log_mean_curves(self) -> None:
        """Log `<phase>/<metric>/mean`, `/n` and `/std` per epoch, across the
        (fold, seed) series.

        W&B aggregates across runs, not across the keys of one run, so its
        UI cannot average the `_series_suffix` curves of a pair's single
        run. Computed at `close()`, because the series run one after
        another. The mean is over every (fold, seed) that reached the
        epoch, a fold-and-seed mean on k-fold data; early stopping leaves
        late epochs on fewer series, which `/n` records so a tail resting
        on one series is visible. `/std` (ddof=1) needs two.
        """
        if not self._epoch_series:
            return

        by_epoch: dict[int, dict[str, float]] = defaultdict(dict)
        for (phase, metric, epoch), values in self._epoch_series.items():
            if not values:
                continue
            key = f"{phase}/{metric}"
            by_epoch[epoch][f"{key}/mean"] = sum(values) / len(values)
            by_epoch[epoch][f"{key}/n"] = float(len(values))
            if len(values) > 1:
                mean = sum(values) / len(values)
                var = sum((v - mean) ** 2 for v in values) / (len(values) - 1)
                by_epoch[epoch][f"{key}/std"] = var**0.5

        # One `wandb.log` per epoch, in epoch order: `define_metric("*",
        # step_metric="epoch")` puts these on the epoch axis, so they line up
        # with the per-seed curves even though `_step` keeps advancing.
        for epoch in sorted(by_epoch):
            payload = dict(by_epoch[epoch])
            payload["epoch"] = epoch
            wandb.log(payload)

    def close(self):
        """Write the results files, then emit the mean curves and finish the
        W&B run.
        """
        self.save_results()
        if self.use_wandb:
            try:
                self._log_mean_curves()
            except Exception as e:  # noqa: BLE001
                # Never let a summary chart cost a finished run its
                # `wandb.finish()`, which is what marks it complete rather
                # than "failed" in the UI.
                logger.warning(f"failed to log mean curves ({e!r})")
            wandb.finish()
