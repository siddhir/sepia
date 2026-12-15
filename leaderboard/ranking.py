"""Ranking logic shared by the leaderboard site, the page and the paper.

* Result selection: which `final_results.json` stands for a (model,
  dataset) pair (`select_final_results`, `result_exclusion_reason`,
  `is_smoke_result`), and which code the published results ran
  (`code_provenance_summary`).
* Metric resolution: each dataset's primary metric (`MasterConfigHelper`,
  `_PRIMARY_METRIC_OVERRIDES`) and one row per internal and external test
  set (`explode_pair_metrics`).
* The board's statistics, here once for the page and the paper: the
  mean rank that orders the board (`rank_complete_models`,
  `board_order`), and the test across tasks behind its top group
  (`across_task_tests`: Friedman, then each model against the leader
  with Wilcoxon's signed-rank test and Holm).
"""

from __future__ import annotations

import json
import math
import statistics
import warnings
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import stats

from sepia.analysis.multiplicity import holm
from sepia.utils import Path


def load_manifest_pairs(repo_root: Path) -> list[tuple[str, str]]:
    """(model, dataset) pairs of the benchmark: `MODELS` x `DATASETS`
    (`leaderboard/registry.py`).
    `repo_root` is kept for the callers' signature.
    """
    from leaderboard.registry import DATASETS, MODELS

    return [(m, d) for m in MODELS for d in DATASETS]


def is_smoke_result(path: Path) -> bool:
    """True when this `final_results.json` came from a SMOKE run.

    A smoke run (from a smoke master, which this repository does not
    ship: synthetic runs are excluded by `use_fake` instead) trains
    one head per split for 3 epochs on
    splits subsampled to at most 512 train, 128 validation and 128 test
    samples (`datasets/_smoke_override.yaml`), so its numbers are not
    results and must never reach the leaderboard, even when it wrote into
    the real results tree. It is recognised by its provenance, not its
    path: the merged config it records lists `datasets/_smoke_override.yaml`
    among a dataset's config layers (`provenance.config.<block>.configs`),
    which no real run's config does.

    Unreadable files are treated as real (returns False) so that a corrupt
    result surfaces downstream instead of being silently skipped.
    """
    try:
        with open(path) as f:
            payload = json.load(f)
    except (OSError, ValueError):
        return False
    config = (payload.get("provenance") or {}).get("config") or {}
    for block in config.values():
        layers = block.get("configs") if isinstance(block, dict) else None
        if isinstance(layers, list) and any(
            isinstance(c, str) and "_smoke_override" in c for c in layers
        ):
            return True
    return False


def _read_result(path: Path) -> dict | None:
    """The JSON payload, or None when it is unreadable or not an object."""
    try:
        with open(path) as f:
            payload = json.load(f)
    except (OSError, ValueError):
        return None
    return payload if isinstance(payload, dict) else None


def _attribution_gaps(provenance: dict) -> list[str]:
    """What keeps a current-protocol result from naming the code it ran,
    one readable reason per gap; empty when it ran from a frozen copy of a
    clean, known, pushed commit in the environment it was submitted with.

    Reads `provenance`'s `frozen_code_dir`, `git_dirty` (must be exactly
    False), `git_commit`, `git_unpushed`, `python_env_sha256` and
    `python_env_sha256_at_submit`.
    """
    gaps = []
    if not provenance.get("frozen_code_dir"):
        gaps.append("no frozen_code_dir (not run from a frozen copy)")
    dirty = provenance.get("git_dirty")
    if dirty is not False:
        gaps.append(
            "git_dirty is True (edited tree)"
            if dirty is True
            else f"git_dirty is {dirty!r}, not False"
        )
    if not provenance.get("git_commit"):
        gaps.append("no git_commit")
    # The two submit-time overrides: an unpushed commit can be reset away,
    # and a venv that changed after submit is not the environment the
    # record names.
    if provenance.get("git_unpushed") is True:
        gaps.append("unpushed commit (BENCH_ALLOW_UNPUSHED)")
    at_submit = provenance.get("python_env_sha256_at_submit")
    if at_submit and provenance.get("python_env_sha256") != at_submit:
        gaps.append(
            "Python environment changed since submit (BENCH_ALLOW_ENV_DRIFT)"
        )
    return gaps


def result_exclusion_reason(
    payload: dict | None,
    allow_old_protocol: bool = False,
    *,
    allow_unattributed: bool = False,
) -> str | None:
    """Why a result may not stand for its pair, or None when it may.

    `payload` is a `final_results.json` payload; only its `provenance` is
    read. The checks, in order (the first that fails names the reason):

    1. An unreadable payload (None) is not excluded here, so a corrupt
       result surfaces downstream instead of being silently skipped.
    2. A `run_kind` other than "benchmark" (an ablation arm; absent counts
       as "benchmark") never stands for a pair.
    3. A run on synthetic data, `provenance.config.use_fake` true, never
       does either; no flag admits it.
    4. A `protocol_version` other than `sepia.logging.PROTOCOL_VERSION`
       (absent included) is excluded unless `allow_old_protocol`, which
       admits it without the attribution check: such a run predates the
       attribution record. Otherwise a rerun pair that crashed would
       surface its old-protocol number beside current ones, which
       `PROTOCOL_VERSION`'s own comment forbids.
    5. A current-protocol run must be attributable (the gaps are
       `_attribution_gaps`') unless `allow_unattributed`.
       `allow_old_protocol` does not admit an unattributed current run.

    Smoke runs are not judged here: `select_final_results` drops them
    first (`is_smoke_result`). There is no config-path check: inside the
    shared results tree only the frozen benchmark arrays run, and they read
    the default master.yaml. Smoke configs are recognised by
    `is_smoke_result`, the ablation masters declare `run_kind: ablation`
    and write to their own tree, and any other config needs a run outside
    the frozen arrays, which the attribution check excludes.
    """
    if payload is None:
        return None
    provenance = payload.get("provenance") or {}
    run_kind = provenance.get("run_kind")
    if run_kind not in (None, "benchmark"):
        return f"run_kind {run_kind!r}"
    config = provenance.get("config")
    if isinstance(config, dict) and config.get("use_fake"):
        return "use_fake: true (synthetic data)"
    if isinstance(config, dict):
        declared = config.get("declared_external_test_datasets")
        evaluated = config.get("evaluated_external_test_datasets")
        selected = config.get("external_test_selection")
        if declared is None:
            if selected is not None:
                return "external-test selection lacks a complete declaration"
        elif set(evaluated or ()) != set(declared):
            return "partial external-test selection"
    from sepia.logging import PROTOCOL_VERSION

    protocol = provenance.get("protocol_version")
    if protocol != PROTOCOL_VERSION:
        if allow_old_protocol:
            return None
        return f"protocol {protocol!r}, not {PROTOCOL_VERSION!r}"
    if allow_unattributed:
        return None
    gaps = _attribution_gaps(provenance)
    if gaps:
        return "unattributed: " + ", ".join(gaps)
    return None


def _run_order_key(path: Path) -> tuple[str, int, str]:
    """Order runs by their timestamp directory, `%Y%m%d_%H%M%S[-n]`.

    Not by the whole path, whose experiment-name directory would sort first
    and let a pair with runs under two names (`concat`, `cls`) take the
    name that sorts last. The `-n` suffix `BenchmarkLogger` adds on a
    same-second clash is compared as a number, so `-10` follows `-9`; the
    path breaks a remaining tie.
    """
    stamp = path.parent.name
    base, _, suffix = stamp.partition("-")
    return (base, int(suffix) if suffix.isdigit() else 0, str(path))


@dataclass
class ResultSelection:
    """The result chosen for one pair, and the candidates passed over."""

    #: The run that stands for the pair; None when no run is eligible.
    path: Path | None = None
    #: (path, reason) for every run, newer or older, that was not eligible.
    excluded: list[tuple[Path, str]] = field(default_factory=list)


def select_final_results(
    results_dir: Path,
    dataset: str,
    model: str,
    allow_old_protocol: bool = False,
    *,
    allow_unattributed: bool = False,
) -> ResultSelection:
    """The `final_results.json` that stands for (`dataset`, `model`) under
    `results_dir`, a run-outputs tree (`sepia.utils.run_outputs_dir`), with
    every ineligible run and its reason.

    Runs are walked newest first (`_run_order_key`); the first that is
    neither a smoke run (`is_smoke_result`) nor excluded by
    `result_exclusion_reason` stands. Every ineligible run, older or newer,
    is listed with its reason, so a caller can report a pair that has only
    ineligible results as missing rather than lose it silently.

    A run writes at least two levels below `<dataset>/<model>/`
    (`<experiment_name>/<timestamp>/`), so a `final_results.json` directly
    in it is the pair's committed result, not a run: with the default
    OUTPUT_DIR the run outputs share `data/out/results/` with the committed
    results (`sepia.utils.committed_results_dir`), and it is skipped.
    """
    selection = ResultSelection()
    base = results_dir / dataset / model
    if not base.exists():
        return selection
    runs = (p for p in base.rglob("final_results.json") if p.parent != base)
    for candidate in sorted(runs, key=_run_order_key, reverse=True):
        if is_smoke_result(candidate):
            selection.excluded.append((candidate, "smoke run"))
            continue
        reason = result_exclusion_reason(
            _read_result(candidate),
            allow_old_protocol,
            allow_unattributed=allow_unattributed,
        )
        if reason is not None:
            selection.excluded.append((candidate, reason))
            continue
        if selection.path is None:
            selection.path = candidate
    return selection


def find_latest_final_results(
    results_dir: Path,
    dataset: str,
    model: str,
    allow_old_protocol: bool = False,
    *,
    allow_unattributed: bool = False,
) -> Path | None:
    """The path `select_final_results` chooses for the pair, or None.

    A run writes
    `results_dir/{dataset}/{model}/{experiment_name}/{timestamp}/final_results.json`,
    but the nesting below `{dataset}/{model}` is not fixed, so the search
    uses `rglob` rather than hardcoding it. The latest eligible run wins:
    no smoke run, no non-benchmark or use_fake run, no run under another
    protocol unless `allow_old_protocol`, no unattributed current-protocol
    run unless `allow_unattributed` (`result_exclusion_reason`).
    """
    return select_final_results(
        results_dir,
        dataset,
        model,
        allow_old_protocol,
        allow_unattributed=allow_unattributed,
    ).path


#: Provenance keys naming the code a run ran, best first.
#: `git_code_tree` hashes the tracked tree less what is committed between
#: runs without changing code (`sepia.code_identity.CODE_TREE_EXCLUDED`:
#: data/out/results/, site/, docs/, the robustness metrics), so runs on
#: identical code compare equal across the commits of pushed results;
#: `git_tree`, the whole commit's tree, changes with every such commit.
_CODE_TREE_KEYS = ("git_code_tree", "git_tree")


def _short_sha(value: str | None) -> str:
    """A 12-character sha, keeping a `-dirty` style suffix; "none" for
    a missing one.
    """
    if not value:
        return "none"
    head, sep, tail = str(value).partition("-")
    return head[:12] + sep + tail


def code_provenance_summary(
    payloads: dict[tuple[str, str], dict], limit: int = 20
) -> tuple[list[str], int]:
    """(lines, number of distinct code trees) for the results about to be
    published: a header, then one line per distinct (git_commit, code tree)
    with its pair count, most pairs first, at most `limit` of them.
    `payloads` maps a pair to its `final_results.json` payload; only
    `provenance`'s `git_commit`, `git_code_tree` and `git_tree` are read.

    The code tree is `git_code_tree` when the run recorded it, else
    `git_tree` (whose name the line shows, since the two never compare
    equal). Results recording neither count as one unknown tree per
    commit, since nothing says two of them ran the same code, and a
    closing line says how many there are. More than one code tree means
    the published numbers did not all come from the same code; the
    callers warn on it. Which results may be published at all is
    `result_exclusion_reason`'s rule.
    """
    counts: dict[tuple[str | None, str, str | None], int] = {}
    for payload in payloads.values():
        provenance = (payload or {}).get("provenance") or {}
        tree_key = next(
            (k for k in _CODE_TREE_KEYS if provenance.get(k)), "no code tree"
        )
        key = (provenance.get("git_commit"), tree_key, provenance.get(tree_key))
        counts[key] = counts.get(key, 0) + 1
    trees = {
        (tree_key, tree) if tree is not None else (tree_key, commit)
        for commit, tree_key, tree in counts
    }
    lines = [
        f"{len(payloads)} pair(s) from {len(counts)} distinct (git_commit, "
        f"code tree) and {len(trees)} code tree(s):"
    ]
    ordered = sorted(
        counts.items(), key=lambda kv: (-kv[1], str(kv[0][1:]), str(kv[0][0]))
    )
    for (commit, tree_key, tree), n in ordered[:limit]:
        tree_text = (
            tree_key if tree is None else f"{tree_key} {_short_sha(tree)}"
        )
        lines.append(f"  commit {_short_sha(commit)}  {tree_text}: {n} pair(s)")
    if len(ordered) > limit:
        lines.append(f"  ... and {len(ordered) - limit} more")
    unknown = sum(n for (_, _, tree), n in counts.items() if tree is None)
    if unknown:
        lines.append(
            f"  {unknown} pair(s) recorded no code tree, so whether they ran "
            "the same code is unknown."
        )
    return lines, len(trees)


class MasterConfigHelper:
    """Each dataset's declared external test keys and its
    `monitor_metric`/`monitor_mode` (the early-stopping and checkpoint
    metric, the starting point for its primary metric), read from
    `leaderboard/configs/master.yaml` through `leaderboard.benchmark`'s own
    config-merge helpers rather than a reimplementation; cached per
    dataset.
    """

    def __init__(self, repo_root: Path):
        from leaderboard.benchmark import (
            _build_dataset_config,
            _get_external_test_keys,
            _load_leaderboard_config,
        )

        self._build_dataset_config = _build_dataset_config
        self._get_external_test_keys = _get_external_test_keys
        self.master_config = _load_leaderboard_config(
            repo_root / "leaderboard" / "configs" / "master.yaml"
        )
        self._external_keys_cache: dict[str, list[str]] = {}
        self._primary_metric_cache: dict[str, tuple[str, str]] = {}

    def external_test_keys(self, dataset_key: str) -> list[str]:
        if dataset_key not in self._external_keys_cache:
            self._external_keys_cache[dataset_key] = (
                self._get_external_test_keys(dataset_key, self.master_config)
            )
        return self._external_keys_cache[dataset_key]

    def primary_metric(self, dataset_key: str) -> tuple[str, str]:
        """(monitor_metric, monitor_mode) from the dataset's merged `runner`
        block, each falling back to `sepia.runner.RunnerConfig`'s own default
        ("loss", "min") when the dataset does not declare it.
        """
        if dataset_key not in self._primary_metric_cache:
            runner_cfg = self._build_dataset_config(
                dataset_key, self.master_config
            ).get("runner", {})
            self._primary_metric_cache[dataset_key] = (
                runner_cfg.get("monitor_metric") or "loss",
                runner_cfg.get("monitor_mode") or "min",
            )
        return self._primary_metric_cache[dataset_key]


# For a row whose dataset monitors "loss" (declared, or
# sepia.runner.RunnerConfig's default) and that no override below applies to:
# "loss" is a training-control quantity, not a leaderboard number, so the
# first of these present on the row is reported instead, in this order.
# All are "higher is better" (unlike loss/mae), so the mode is "max".
_LOSS_FALLBACK_METRICS = (
    "balanced_accuracy",
    "accuracy",
    "f1_weighted",
    "f1",
    "dice",
    "iou",
)

# The leaderboard's primary metric per dataset, where the `monitor_metric`
# that suits early stopping is not the number to report (or is named here
# so the choice cannot drift with a runner setting). Every entry is
# "higher is better", for an at-a-glance board. Display and ranking
# only: training and early stopping are untouched. An entry applies
# only to a row that carries its metric (`_resolve_primary_metric`), which
# is why `detect_mixed_primary_metrics` exists.
_PRIMARY_METRIC_OVERRIDES: dict[str, tuple[str, str]] = {
    # Every entry that early-stops on `loss` needs its reported metric named
    # here. Without an entry it falls through _LOSS_FALLBACK_METRICS, which
    # is ordered for tile classification and silently returns the wrong
    # metric elsewhere -- `balanced_accuracy` for hancock, and `loss` itself
    # for survival tasks, whose c_index the chain does not know about.
    #
    # Segmentation: the loss is 0.5*(BCE/CE) + 0.5*Dice, so monitoring it is
    # not a detached surrogate -- half of it is the reported metric.
    "cish": ("dice", "max"),
    "ftu_256_mpp1_hpa": ("dice", "max"),
    # Multi-class: macro Dice over malignant / benign gland / stroma
    # (background excluded by SegmentationTask.compute_metrics).
    "precise_256_20X": ("dice", "max"),
    # ORDINAL TARGETS -> quadratic weighted kappa: any entry whose label has
    # a meaningful order reports `kappa`
    # (`cohen_kappa_score(weights="quadratic")`), the only metric here that
    # charges a distant confusion more than an adjacent one. HER2 is
    # 0/1+/2+/3+ and is ordinal at tile level exactly as much as at WSI
    # level, so her2_ihc_40x is on it too, not just adel/her2match.
    "her2_ihc_40x": ("kappa", "max"),
    # mihic is the deliberate exception among the tile classifiers: its
    # seven tissue types are NOMINAL, so a "distant" confusion is not
    # meaningfully worse than a near one and a weighted kappa would be
    # inventing an order that does not exist. Stays on balanced_accuracy.
    "mihic": ("balanced_accuracy", "max"),
    # WSI-level HER2 (adel and its external test her2match) -- same ordinal
    # rule as her2_ihc_40x above, so all three HER2 cohorts report the
    # same number and it is the one that respects the grade ordering.
    "adel": ("kappa", "max"),
    "her2match": ("kappa", "max"),
    "her2_scanner_gt450": ("kappa", "max"),
    "her2_scanner_at2": ("kappa", "max"),
    # Binary clinical endpoints on small cohorts: impress_her2_pcr has ~12
    # test cases per fold, where a fixed-threshold point metric is
    # noise-bound and a threshold-free ranking metric is not.
    "hancock": ("auroc", "max"),
    "impress_her2_pcr": ("auroc", "max"),
    # Regression. lysto_256 early-stops on "mae" (min), which suits training
    # (see its reference config), but its counts are binned into an ordered
    # scale, so it falls under the same ordinal rule as the HER2 cohorts
    # above and reports `qwk` (quadratic kappa over the count bins) -- which
    # is also LYSTO's own published metric, so the number stays comparable
    # with the published leaderboard.
    "lysto_256": ("qwk", "max"),
    # msk_lung_pdl1 also early-stops on "mae" but cannot follow that rule:
    # no `qwk` is computed for it, because quadratic kappa needs bin edges
    # and only lysto_256 defines them. `spearman` is the closest available
    # reading -- rank-based, and PD-L1 TPS is zero-inflated and read
    # clinically as an ordinal (<1% / 1-49% / >=50%), so rank correlation
    # is the honest summary and is robust to the monotone miscalibration
    # that `mae` and `r2` both punish.
    "msk_lung_pdl1": ("spearman", "max"),
    # dlbcl_bcl2 is in the same position: "mae" (min) drives early
    # stopping, no `qwk` is computed, and BCL2 % positive is read
    # clinically against a cut-off (50% for the double expressor) and
    # scored in 10% steps with a mass at 0 and at 100, so rank correlation
    # is the honest summary.
    "dlbcl_bcl2": ("spearman", "max"),
    # Point detection. `mf1` is already what these resolve to via their
    # `monitor_metric`, so these five lines change no behaviour: they make
    # the choice visible here rather than emergent from a runner setting
    # that someone could change for early-stopping reasons alone.
    "endonuke": ("mf1", "max"),
    "pan_tumor_tlymph": ("mf1", "max"),
    "rumc_pdl1": ("mf1", "max"),
    "rumc_nuclei": ("mf1", "max"),
    "patherea": ("mf1", "max"),
    # CellViT instance segmentation: mean panoptic quality. Also already
    # the resolved value via `monitor_metric`; named for visibility.
    "lynsec_256_20X": ("mpq", "max"),
    "deepliif_256_20X": ("mpq", "max"),
    "deepliif_bc_256_20X": ("mpq", "max"),
}


def _resolve_primary_metric(
    row: dict, metric_name: str, metric_mode: str
) -> tuple[str, str]:
    """(name, mode) of the row's primary metric, the first that applies:
    the dataset's `_PRIMARY_METRIC_OVERRIDES` entry when the row carries
    that metric (not None); the monitor metric unless it is "loss"; the
    first `_LOSS_FALLBACK_METRICS` entry the row carries, as "max"; else
    the monitor metric, "loss", itself.
    """
    override = _PRIMARY_METRIC_OVERRIDES.get(row.get("dataset", ""))
    if override is not None and row.get(override[0]) is not None:
        return override
    if metric_name != "loss":
        return metric_name, metric_mode
    for candidate in _LOSS_FALLBACK_METRICS:
        if row.get(candidate) is not None:
            return candidate, "max"
    return metric_name, metric_mode


def explode_pair_metrics(
    model: str,
    dataset: str,
    metrics: dict,
    config_helper: MasterConfigHelper,
) -> list[dict]:
    """One row per effective dataset of a pair's `final_results.json`
    payload (`metrics`): the trained dataset's own row, plus one per
    external test set that carries a metric.

    Keys read, by the prefixes `sepia/runner.py`'s `Runner.run()` writes,
    with the prefix stripped:

    * `val_*` on the dataset's own row;
    * with external test sets (`MasterConfigHelper.external_test_keys`):
      `internal_test_*` on the own row and `test_{external_key}_*` on that
      set's row, which carries no `val_*` value;
    * without: `test_*` and the bare, unprefixed keys on the own row, a
      `test_*` value over a bare one over a `val_*` one of the same name.

    Each row also gets `model`, `dataset`, `is_external`, `source_dataset`
    and `primary_metric_name`/`_mode`/`_value` (`_resolve_primary_metric`).
    A null metric is read back as NaN.
    """
    ext_keys = config_helper.external_test_keys(dataset)
    # A metric a run could not compute is stored as null.
    # Read it back as NaN so it stays a missing cell: `_resolve_primary_metric`
    # tests `is not None`, and a None there would swap the column's metric
    # for a fallback.
    metrics = {k: float("nan") if v is None else v for k, v in metrics.items()}
    val_metrics = {
        k[len("val_") :]: v for k, v in metrics.items() if k.startswith("val_")
    }

    rows = []
    if ext_keys:
        internal_prefix = "internal_test_"
        internal_metrics = {
            k[len(internal_prefix) :]: v
            for k, v in metrics.items()
            if k.startswith(internal_prefix)
        }
        rows.append({
            "model": model,
            "dataset": dataset,
            "is_external": False,
            "source_dataset": dataset,
            **val_metrics,
            **internal_metrics,
        })
        for key in ext_keys:
            prefix = f"test_{key}_"
            key_metrics = {
                k[len(prefix) :]: v
                for k, v in metrics.items()
                if k.startswith(prefix)
            }
            if key_metrics:
                rows.append({
                    "model": model,
                    "dataset": key,
                    "is_external": True,
                    "source_dataset": dataset,
                    **key_metrics,
                })
    else:
        test_metrics = {
            k[len("test_") :]: v
            for k, v in metrics.items()
            if k.startswith("test_")
        }
        # Runner._run_single_split's plain-test branch writes its test-time
        # metrics as bare, unprefixed keys (e.g. "dice", "dice_seed_mean"):
        # they ARE the test result, so they rank above a same-named val_
        # value, which is only a proxy for when no test-time value exists.
        #
        # "provenance" (BenchmarkLogger.log_final_results' git commit,
        # package versions and resolved config) sits beside the metrics as
        # a nested dict, not a metric, so it is never spread into the row.
        _prefixes = ("val_", "internal_test_", "test_")
        bare_metrics = {
            k: v
            for k, v in metrics.items()
            if not k.startswith(_prefixes) and k != "provenance"
        }
        rows.append({
            "model": model,
            "dataset": dataset,
            "is_external": False,
            "source_dataset": dataset,
            **val_metrics,
            **bare_metrics,
            **test_metrics,
        })

    for row in rows:
        metric_name, metric_mode = config_helper.primary_metric(row["dataset"])
        metric_name, metric_mode = _resolve_primary_metric(
            row, metric_name, metric_mode
        )
        row["primary_metric_name"] = metric_name
        row["primary_metric_mode"] = metric_mode
        row["primary_metric_value"] = row.get(metric_name)
    return rows


def detect_mixed_primary_metrics(
    exploded_df: pd.DataFrame,
) -> dict[str, dict[str, list[str]]]:
    """Datasets whose column mixes two or more primary metrics.

    Returns `{dataset: {metric_name: [models...]}}`, containing only the
    datasets with more than one distinct metric among the rows that have a
    value. Empty dict is the healthy case.

    `_resolve_primary_metric` applies a `_PRIMARY_METRIC_OVERRIDES` entry
    only when the row actually carries that metric, which makes the
    resolved metric a property of the ROW rather than of the COLUMN. A
    dataset whose metric changed part-way through a benchmark campaign
    therefore ends up with the models re-run after the change on the new
    metric and everyone else on the old one, ranked against each other in
    one column as though they were comparable.
    """
    # Some internal callers (e.g. `compute_task_type_rankings`) pivot a
    # reduced frame carrying only model/dataset/value/mode. A frame that
    # does not name its metrics cannot be checked, and that is not an
    # error: the full frame it was derived from is checked instead.
    required = {"dataset", "model", "primary_metric_name"}
    if exploded_df.empty or not required.issubset(exploded_df.columns):
        return {}
    has_values = "primary_metric_value" in exploded_df.columns
    mixed: dict[str, dict[str, list[str]]] = {}
    for dataset, group in exploded_df.groupby("dataset"):
        # Only rows that actually produced a value can be said to be "on"
        # a metric; a missing cell is absent, not disagreeing.
        scored = (
            group[group["primary_metric_value"].notna()]
            if has_values
            else group
        )
        by_metric = {
            str(name): sorted(sub["model"].astype(str))
            for name, sub in scored.groupby("primary_metric_name")
        }
        if len(by_metric) > 1:
            mixed[str(dataset)] = by_metric
    return mixed


def leaderboard_pivot(
    exploded_df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.Series]:
    """(pivot, mode_by_dataset) from an `explode_pair_metrics` frame: pivot
    is model x dataset -> primary_metric_value (the first, should a model
    have several rows for a dataset); mode_by_dataset maps dataset ->
    "min"/"max" (its first row's).

    Warns, once per affected dataset, when a column mixes primary metrics
    (`detect_mixed_primary_metrics`). It warns rather than raising because
    every consumer (the site build, the page, the status printers)
    needs to keep working on a mid-campaign tree, and because blanking the
    minority cells would be a ranking-policy decision, not a bug fix.
    """
    for dataset, by_metric in detect_mixed_primary_metrics(exploded_df).items():
        breakdown = ", ".join(
            f"{metric} ({len(models)})"
            for metric, models in sorted(by_metric.items())
        )
        warnings.warn(
            f"dataset {dataset!r} mixes primary metrics in one ranked "
            f"column: {breakdown}. Those values are NOT comparable and any "
            "ranking over this column is an artifact of which models were "
            "re-run after the metric changed. Re-run the minority arm "
            "before trusting this column.",
            stacklevel=2,
        )

    pivot = exploded_df.pivot_table(
        index="model",
        columns="dataset",
        values="primary_metric_value",
        aggfunc="first",
    )
    mode_by_dataset = exploded_df.groupby("dataset")[
        "primary_metric_mode"
    ].first()
    return pivot, mode_by_dataset


def normalized_ranking(
    pivot: pd.DataFrame, mode_by_dataset: pd.Series
) -> pd.Series:
    """Min-max composite per model, best (highest) first.

    Not a mean of raw values, which is meaningless across metrics of
    different scales and directions: each column is min-max normalised to
    a 0-1 "goodness" scale first (minimize-mode columns flipped, so higher
    always means better), then the columns a model has are averaged.
    """
    normalized = pivot.copy()
    for col in normalized.columns:
        series = normalized[col]
        lo, hi = series.min(), series.max()
        if pd.isna(lo) or hi == lo:
            # Every present value is the same, so each scores 1.0 -- but a
            # MISSING cell stays missing rather than being handed a
            # perfect score for a dataset the model never ran.
            normalized[col] = (
                series.where(series.isna(), 1.0)
                if not pd.isna(lo)
                else float("nan")
            )
            continue
        scaled = (series - lo) / (hi - lo)
        normalized[col] = (
            (1 - scaled) if mode_by_dataset.get(col) == "min" else scaled
        )
    return normalized.mean(axis=1).sort_values(ascending=False)


def _column_ranks(
    pivot: pd.DataFrame, mode_by_dataset: pd.Series
) -> pd.DataFrame:
    """Each column ranked on its own (1 = best, in the column's direction),
    ties sharing the average rank, NaN left unranked.
    """
    ranks = pivot.copy()
    for col in ranks.columns:
        ascending = mode_by_dataset.get(col) == "min"
        ranks[col] = pivot[col].rank(ascending=ascending, method="average")
    return ranks


def average_rank(pivot: pd.DataFrame, mode_by_dataset: pd.Series) -> pd.Series:
    """Mean per-dataset rank (1 = best), NaNs excluded from both the ranking
    and the average. Unlike `normalized_ranking`, a rank depends only on the
    order of the raw values, so one dataset with an outsized score spread
    cannot dominate.

    Coverage-agnostic on purpose. The board's rule, which ranks only the
    models complete on every column, is `rank_complete_models`.
    """
    return _column_ranks(pivot, mode_by_dataset).mean(axis=1).sort_values()


@dataclass(frozen=True)
class CompleteModelRanking:
    """`rank_complete_models`'s result. Every field covers the complete
    models only; a model missing a column is in none of them.
    """

    #: Models with a value in every column, in the pivot's row order.
    complete: list[str]
    #: complete models x columns: per-column ranks, ties sharing the average.
    ranks: pd.DataFrame
    #: Mean of `ranks` per model, best (lowest) first.
    average_rank: pd.Series
    #: `normalized_ranking` over the complete models, best (highest) first.
    composite: pd.Series


def rank_complete_models(
    pivot: pd.DataFrame, mode_by_dataset: pd.Series
) -> CompleteModelRanking:
    """The ranking rule of the page, the site and the paper.

    Only the models with a value in every column of `pivot` are ranked.
    Each column is ranked among them alone (1 = best in the column's
    direction), ties sharing the AVERAGE rank, and both summaries are taken
    over that sub-pivot: the mean rank, each column weighted equally, and
    the min-max composite. A model with a gap gets neither, and its values
    move no other model's rank or normalisation.

    `pivot` holds the ranked columns only; the page and the site pass the
    trained datasets and the external test sets together, each a column
    like any other. With no column, no model is complete.
    """
    if pivot.shape[1] == 0:
        complete = pivot.index[:0]
    else:
        complete = pivot.index[pivot.notna().all(axis=1)]
    sub = pivot.loc[complete]
    ranks = _column_ranks(sub, mode_by_dataset)
    return CompleteModelRanking(
        complete=list(complete),
        ranks=ranks,
        average_rank=ranks.mean(axis=1).sort_values(),
        composite=normalized_ranking(sub, mode_by_dataset),
    )


def board_order(
    pivot: pd.DataFrame, ranking: CompleteModelRanking
) -> list[str]:
    """The ranked models in the board's order, best first.

    By mean rank over the columns of `ranking` (`rank_complete_models`),
    lower first; a tie by the mean of the raw values over the same columns,
    higher first, rounded to the 4 decimals the page shows; then by id. The
    mean rank sorts as the rank sum, which is exact (a sum of
    half-integers), so a tie is a real one. `pivot` holds the values the
    ranking was taken over. The page and the paper both order by this.
    """
    columns = list(ranking.ranks.columns)
    rank_sum = {m: float(ranking.ranks.loc[m].sum()) for m in ranking.complete}
    mean_raw = {
        m: round(statistics.mean(float(v) for v in pivot.loc[m, columns]), 4)
        for m in ranking.complete
    }
    return sorted(
        ranking.complete, key=lambda m: (rank_sum[m], -mean_raw[m], str(m))
    )


#: Family-wise level of the comparisons with the leader across tasks
#: (Holm), as for the comparisons with each column's best
#: (`docs.leaderboard.significance.ALPHA`).
ALPHA = 0.05

#: The tests `across_task_tests` can pair the leader with each model by:
#: Wilcoxon's signed-rank test (the board's), or the sign test (a
#: robustness check reported in the docs only).
ACROSS_TASK_TESTS = ("wilcoxon", "sign")


@dataclass(frozen=True)
class LeaderComparison:
    """One model against the leader across the columns
    (`across_task_tests`).
    """

    model: str
    #: Columns where the leader's value is better, worse, and equal (in
    #: each column's own direction). Equal columns are dropped by both
    #: tests (Wilcoxon's zero_method "wilcox").
    leader_better: int
    leader_worse: int
    ties: int
    #: Wilcoxon: T, the smaller of the two signed-rank sums (scipy's
    #: two-sided statistic). Sign test: the leader's wins.
    statistic: float
    #: Two-sided p-value, and how it was computed: "exact" (the
    #: signed-rank null distribution), "permutation" (all 2^n sign
    #: patterns, scipy's choice with a zero or a tied difference up to 13
    #: columns), "asymptotic" (the normal approximation beyond that),
    #: "binomial" (the sign test), or "identical" (no column differs, p 1).
    p_value: float
    p_method: str
    #: Holm-adjusted over the N - 1 comparisons with the leader.
    p_holm: float


@dataclass(frozen=True)
class AcrossTaskTests:
    """`across_task_tests`' result over N models and n columns."""

    #: The model with the best mean rank (`board_order`'s first).
    leader: str
    #: "wilcoxon" or "sign".
    test: str
    alpha: float
    n_models: int
    n_columns: int
    #: Friedman's chi-square (tie-corrected, N - 1 df) and its p; NaN with
    #: fewer than three models or two columns.
    friedman_statistic: float
    friedman_p: float
    #: Whether Friedman's p is below alpha; None when it is undefined.
    friedman_rejects: bool | None
    #: Every other model, in board order, with its Wilcoxon (or sign) and
    #: Holm values whatever Friedman says.
    comparisons: list[LeaderComparison]
    #: In board order. When Friedman does not reject, every model: no
    #: comparison with the leader is read. Otherwise (or when Friedman is
    #: undefined), the leader and every model whose Holm-adjusted p is not
    #: below alpha (an undefined one included).
    top_group: list[str]


def _wilcoxon_p_method(d: np.ndarray) -> str:
    """Which p-value scipy's `method="auto"` gives (scipy 1.17): exact
    with no zero and no tied |difference| up to 50 columns; with either,
    an exhaustive permutation up to 13 columns; else asymptotic.
    """
    nonzero = d[d != 0]
    has_zero = nonzero.size < d.size
    has_tie = np.unique(np.abs(nonzero)).size < nonzero.size
    if d.size > 50:
        return "asymptotic"
    if not (has_zero or has_tie):
        return "exact"
    return "permutation" if d.size <= 13 else "asymptotic"


def _compare_with_leader(
    model: str, d: np.ndarray, test: str
) -> LeaderComparison:
    """The comparison before Holm (`p_holm` NaN). `d` is the leader's
    value minus the model's per column, oriented so that a positive
    difference favours the leader.
    """
    better, worse = int((d > 0).sum()), int((d < 0).sum())
    if better + worse == 0:
        statistic, p, method = 0.0, 1.0, "identical"
    elif test == "sign":
        statistic = float(better)
        p = float(stats.binomtest(better, better + worse, 0.5).pvalue)
        method = "binomial"
    else:
        result = stats.wilcoxon(
            d, zero_method="wilcox", alternative="two-sided", method="auto"
        )
        statistic, p = float(result.statistic), float(result.pvalue)
        method = _wilcoxon_p_method(d)
    return LeaderComparison(
        model=model,
        leader_better=better,
        leader_worse=worse,
        ties=int(d.size - better - worse),
        statistic=statistic,
        p_value=p,
        p_method=method,
        p_holm=math.nan,
    )


def across_task_tests(
    pivot: pd.DataFrame,
    mode_by_dataset: pd.Series,
    order: list[str],
    *,
    test: str = "wilcoxon",
    alpha: float = ALPHA,
) -> AcrossTaskTests | None:
    """The board's test across tasks, with the columns as the replicates.

    `pivot` holds a value for every model of `order` (rows) in every
    column it ranks (a `rank_complete_models` field); `order` is that field
    in board order (`board_order`), so `order[0]`, the best mean rank, is
    the leader. Each column's values are oriented by `mode_by_dataset`, so
    that higher is better everywhere.

    * Friedman's test (`scipy.stats.friedmanchisquare`): within each
      column the N models are ranked, ties sharing the average rank, and
      chi-square = 12 / (n N (N + 1)) sum_j R_j^2 - 3 n (N + 1), R_j the
      rank sum of model j over the n columns, divided by the tie correction
      1 - sum (t^3 - t) / (n (N^3 - N)), against chi-square with N - 1 df.
      It asks whether the models rank alike across the columns.
    * Each other model against the leader, paired by column on the
      differences d_c = leader - model (in the column's direction), two-
      sided: Wilcoxon's signed-rank test (`scipy.stats.wilcoxon`,
      `zero_method="wilcox"`, so an equal column is dropped; `method=
      "auto"`, so the p is exact where scipy gives it, see
      `LeaderComparison.p_method`), or with `test="sign"` the sign test
      (binomial, p = 0.5, over the columns that differ).
    * Holm over those N - 1 comparisons (`sepia.analysis.multiplicity.holm`).
    * The top group, gated on Friedman (Friedman, then the comparisons
      with the leader; Demsar 2006): when Friedman's p is not below
      `alpha`, no comparison is read and every model is in the top group
      (no model is separated); otherwise the top group is the leader and
      every model whose Holm-adjusted p is not below `alpha`. When
      Friedman is undefined (fewer than three models, fewer than two
      columns, or no rank varies), the comparisons decide alone. The
      comparisons are reported either way.

    The differences are taken across metrics of different scales, as in
    Demsar (2006). Columns can share cases, so interpret comparisons across
    related task columns accordingly. None with fewer than two models; ValueError for an unknown
    `test` or a missing value.
    """
    if test not in ACROSS_TASK_TESTS:
        raise ValueError(f"test must be one of {ACROSS_TASK_TESTS}.")
    if len(order) < 2:
        return None
    columns = list(pivot.columns)
    values = pivot.loc[order, columns].astype(float)
    if values.isna().to_numpy().any():
        raise ValueError(
            "across_task_tests needs a value for every model in every "
            "column (a rank_complete_models field)."
        )
    sign = np.array([
        -1.0 if mode_by_dataset.get(c) == "min" else 1.0 for c in columns
    ])
    oriented = values.to_numpy() * sign  # models x columns, higher better
    n_models, n_columns = oriented.shape

    friedman_statistic = friedman_p = math.nan
    if n_models >= 3 and n_columns >= 2:
        with warnings.catch_warnings(), np.errstate(all="ignore"):
            warnings.simplefilter("ignore")
            result = stats.friedmanchisquare(*oriented)
        friedman_statistic = float(result.statistic)
        friedman_p = float(result.pvalue)

    raw = [
        _compare_with_leader(model, oriented[0] - oriented[i], test)
        for i, model in enumerate(order[1:], start=1)
    ]
    adjusted = holm([c.p_value for c in raw])
    comparisons = [
        LeaderComparison(**{**c.__dict__, "p_holm": float(a)})
        for c, a in zip(raw, adjusted, strict=True)
    ]
    friedman_rejects = (
        None if math.isnan(friedman_p) else bool(friedman_p < alpha)
    )
    if friedman_rejects is False:
        # Friedman does not reject: no model is separated from the leader.
        top_group = list(order)
    else:
        top_group = [order[0]] + [
            c.model for c in comparisons if not c.p_holm < alpha
        ]
    return AcrossTaskTests(
        leader=order[0],
        test=test,
        alpha=alpha,
        n_models=n_models,
        n_columns=n_columns,
        friedman_statistic=friedman_statistic,
        friedman_p=friedman_p,
        friedman_rejects=friedman_rejects,
        comparisons=comparisons,
        top_group=top_group,
    )
