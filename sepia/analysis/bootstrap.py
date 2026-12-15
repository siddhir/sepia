"""Test-set bootstrap and paired model comparison from stored predictions.

Every column's `_seed_ci95` is a Student-t interval over the run's models
(or fold means). Outside the nested cohorts every one of those models is
scored on the same, fixed test set, so the interval measures training
randomness and nothing of how far the number would move on another test
set of the same size -- on the small cohorts the second is by far the
larger. This module resamples the test set instead.

What a replicate is. The independent units of the test set (patients,
slides, source images; `sepia.analysis.units`) are drawn with replacement,
every sample of a drawn unit enters as often as its unit was drawn, and the
column's headline value is recomputed the way the benchmark computes it:

* each trained head (one per fold x seed) is scored on the resampled rows of
  its own prediction table, by the task's own `compute_metrics` -- so a
  pooled-count metric (Dice, PQ, mF1) pools the per-sample counts of the
  resampled rows, exactly as `OutputAccumulator` pools a split's. Where
  the headline is one cheap line of that method (balanced accuracy, kappa,
  AUROC, QWK), only that line runs (`_HEADLINE_SCORERS`), so a replicate
  does not pay for metrics the column does not report; `check_reproduces`
  holds that line to `compute_metrics` on every head;
* the head values are averaged as `Runner._summarise_seed_block` averages
  them: the mean over heads, or the mean of the (outer-)fold means when a
  fold is short of a model (`Runner._unit_level_means`).

Each head reads its own table, so the three designs need no special case: a
single split's seeds, a plain k-fold's heads and her2match's 60 ADEL heads
all hold the same test samples; on nested folds a head's table holds only
its outer fold's test cases, so resampling the pooled cohort scores every
head on its own outer fold's share of the draw.

Paired. Replicate `b` draws the same units for every model (its generator is
seeded by `(seed, b)` alone), so the difference of two models' replicate
values is the paired bootstrap distribution of their difference -- with
every trained head held fixed. It carries test-sampling variance only, and
two equally good backbones also differ by the seed-to-seed spread of their
heads: on that distribution alone, equal models came out "significantly
different" in 84% of simulated cish pairs. So `paired_difference` reports
as its primary `p_value`, `ci_low` and `ci_high` a Welch t-test of the
difference on

    SE_total^2 = SE_boot(A - B)^2 * K / (K - 1) + V_train(A) + V_train(B),

SE_boot the SD of the paired difference replicates (units - 1 degrees of
freedom), K the number of units, and V_train a model's training variance:
the variance its headline value would have over retrained heads on this
same test set, from the heads' values on the full, unresampled test set
(`training_variance`). It is taken over the unit the runner's
`_seed_ci95` is (`Runner._fold_level_ci95`):

* single split (`seeds`): var(head values) / n_heads, n_heads - 1 df;
* one fixed test set scored by k-fold or nested heads (`folds_fixed_test`;
  `outer_folds_fixed_test`, her2match through adel): var(fold means) / F,
  F - 1 df -- the seeds of a fold share its training split, so they are
  not independent draws;
* nested folds with a rotating test block (adel, msk_lung_pdl1,
  impress_her2_pcr): (1/F^2) sum_f var_f(heads) / n_f over the heads
  within each outer fold, n_f - 1 df each.

The degrees of freedom are Welch-Satterthwaite's over all the parts.
K / (K - 1) is the usual small-sample correction: the bootstrap SD of a mean
over K units is sqrt((K - 1) / K) of its unbiased SE, and without it equal
backbones were rejected 7-9% of the time at a nominal 5% on the five-unit
columns once they differed unit by unit; with it, 5-7%, and 5-6% from ten
units up. The test is conservative where the heads disagree unit by unit
(rank metrics, MIL heads): that disagreement is in SE_boot, which holds the
heads fixed, and again in V_train, which is taken from them, so SE_total
can run up to sqrt(2) high there and equal backbones are rejected less than
5% of the time.

Nested columns are compared differently. The 12 heads of an outer fold
share its learning rate (searched again per outer fold), its outer
training set and, four seeds at a time, an inner training subset; those
shared effects are fixed across bootstrap replicates and absent from the
within-fold spread, so the formula above misses them and, in simulation,
rejects equal backbones 24-48% of the time once outer-fold effects were
half the seed SD. There the primary comparison is the paired t-test over
the outer folds, the runner's own `outer_folds` unit:
d_f = mean_A,f - mean_B,f, each fold's heads scored on that fold's test
cases, SE^2 = var(d_f) / F, F - 1 df. Each d_f carries the fold's test
sampling, its training and its lr, so no bootstrap term is added. The
outer training sets overlap (by 3/4 at five folds), so this, like the
runner's interval, does not cover variation over independent training
sets (Nadeau & Bengio 2003).

No test-only comparison is reported. A percentile interval or bootstrap
p-value of the paired replicates alone is conditional on the trained heads:
it says whether these heads differ on this population, not whether the
backbones do. Its p cannot go below 2 / (B + 1), so no multiple-comparison
family over it could reject anything (Holm's floor over 78 pairs is 0.078
at B = 2,000, over 465 pairs 0.46). Readers ignore any `*_test_only`
fields a report carries. The corrections applied to the primary p-values
are in `sepia.analysis.multiplicity`.

Few units. With under `FEW_UNITS` units the bootstrap SD runs short (0.81x
the true SD at 5 units) and the percentile interval undercovers (84% at 5),
so a model's interval there is t-type (`model_summary`, `interval_method`),
with the percentile one kept beside it.

Before any of it, `check_reproduces` recomputes every head and the headline
value with no resampling and refuses a block that does not give back what
`final_results.json` stores.
"""

from __future__ import annotations

import inspect
import json
import math
import re
import warnings
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
import torch
from scipy import stats
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    cohen_kappa_score,
    roc_auc_score,
)

from sepia.utils import Path

#: Columns `BenchmarkLogger.save_predictions` adds around the task's own:
#: the join key (or its positional fallback) and the pass labels.
TABLE_LABEL_COLUMNS = ("sample_id", "row", "split", "fold", "seed")

#: Absolute tolerance of the reproduction check. Without resampling the
#: tables hand `compute_metrics` the very tensors the run scored, so the
#: values agree bit for bit; the slack is for a float re-summed in another
#: order, never for a different number.
REPRODUCTION_TOLERANCE = 1e-9

DEFAULT_LEVEL = 0.95
DEFAULT_N_BOOT = 2000
DEFAULT_SEED = 0

#: Below this many units a model's interval is t-type, not percentile:
#: the percentile one covers 84% at 5 units, 90% at 10, 92% at 19.
FEW_UNITS = 20


class ReproductionError(RuntimeError):
    """The stored predictions do not give back the stored value."""


class UnscorableError(RuntimeError):
    """The stored predictions cannot recompute the headline metric."""


# --- Reading the tables -------------------------------------------------------


def table_name(split: str, fold: int | None, seed: int | None) -> str:
    """The file `BenchmarkLogger.save_predictions` writes for a pass."""
    parts = [split]
    if fold is not None:
        parts.append(f"fold{fold}")
    if seed is not None:
        parts.append(f"seed{seed}")
    return "__".join(parts) + ".parquet"


_SUBCOLUMN = re.compile(r"^(?P<key>.+)_(?P<index>\d+)$")


def frame_to_outputs(frame: pd.DataFrame) -> dict[str, torch.Tensor]:
    """
    The per-sample tensors `_per_sample_frame` flattened, rebuilt.

    The inverse of its shape rules: a column `key` is a `(N,)` tensor, and
    the columns `key_0 ... key_{C-1}` (all of them, contiguous) are one
    `(N, C)` tensor, in column order. dtypes survive the parquet round
    trip, so `compute_metrics` sees what it saw in the run.
    """
    value_columns = [c for c in frame.columns if c not in TABLE_LABEL_COLUMNS]
    groups: dict[str, dict[int, str]] = {}
    for column in value_columns:
        match = _SUBCOLUMN.match(column)
        if match is not None and match["key"] not in value_columns:
            groups.setdefault(match["key"], {})[int(match["index"])] = column

    outputs: dict[str, torch.Tensor] = {}
    grouped: set[str] = set()
    for key, by_index in groups.items():
        if sorted(by_index) != list(range(len(by_index))):
            continue
        ordered = [by_index[i] for i in range(len(by_index))]
        outputs[key] = torch.from_numpy(
            np.ascontiguousarray(frame[ordered].to_numpy())
        )
        grouped.update(ordered)
    for column in value_columns:
        if column not in grouped:
            outputs[column] = torch.from_numpy(
                np.ascontiguousarray(frame[column].to_numpy())
            )
    return outputs


# --- Scoring with the benchmark's own metric code -----------------------------


def _task_classes() -> dict[str, type]:
    from sepia.tasks.cellvit_instance_segmentation import (
        CellViTInstanceSegmentationTask,
    )
    from sepia.tasks.instance_segmentation import InstanceSegmentationTask
    from sepia.tasks.point_detection import PointDetectionTask
    from sepia.tasks.segmentation import SegmentationTask
    from sepia.tasks.survival import SurvivalTask
    from sepia.tasks.tile_classification import TileClassificationTask
    from sepia.tasks.tile_regression import TileRegressionTask
    from sepia.tasks.wsi_classification import WSIClassificationTask
    from sepia.tasks.wsi_regression import WSIRegressionTask

    classes = (
        CellViTInstanceSegmentationTask,
        InstanceSegmentationTask,
        PointDetectionTask,
        SegmentationTask,
        SurvivalTask,
        TileClassificationTask,
        TileRegressionTask,
        WSIClassificationTask,
        WSIRegressionTask,
    )
    return {cls.__name__: cls for cls in classes}


#: The task state each `compute_metrics` reads, and nothing else. Everything
#: else a task holds (head, loss, label maps) is for training.
_SCORING_STATE: dict[str, tuple[str, ...]] = {
    "TileClassificationTask": ("nb_classes",),
    "WSIClassificationTask": ("nb_classes",),
    "SegmentationTask": ("nb_classes",),
    "TileRegressionTask": ("qwk_bin_edges",),
    "WSIRegressionTask": (),
    "SurvivalTask": (),
    "InstanceSegmentationTask": (),
    "CellViTInstanceSegmentationTask": ("class_names",),
    "PointDetectionTask": ("class_names",),
}


def scoring_task(task_metadata: dict, task_config: dict | None = None) -> Any:
    """
    A task object whose `compute_metrics` scores a table as the run did.

    Built without `__init__` (which wants a head config and a device) and
    given only the state its `compute_metrics` reads: from the run's
    `task_metadata` (what `Runner._task_metadata` recorded after setup:
    `nb_classes`, `class_names`), else from the run's resolved `task`
    config, else the constructor's default -- which is where lysto_256's
    `qwk_bin_edges` come from (`QWK_BIN_EDGES`; its config sets none).
    """
    name = task_metadata.get("task")
    classes = _task_classes()
    if name not in classes or name not in _SCORING_STATE:
        raise UnscorableError(
            f"task {name!r} has no known scoring state; cannot recompute its "
            "metrics from stored predictions."
        )
    cls: Any = classes[name]
    task: Any = object.__new__(cls)
    defaults = {
        k: p.default
        for k, p in inspect.signature(cls).parameters.items()
        if p.default is not inspect.Parameter.empty
    }
    config = task_config or {}
    for attribute in _SCORING_STATE[name]:
        if task_metadata.get(attribute) is not None:
            value = task_metadata[attribute]
        elif attribute in config:
            value = config[attribute]
        elif attribute in defaults:
            value = defaults[attribute]
        else:
            raise UnscorableError(
                f"{name}.compute_metrics reads {attribute!r}, which neither "
                "the run's task_metadata nor its task config records."
            )
        if attribute == "class_names" and value is not None:
            value = tuple(value)
        setattr(task, attribute, value)
    return task


# The headline lines of `compute_metrics`, verbatim, for the headlines that
# are one cheap line of it. Each returns None where the task's own method
# would not compute the metric (kappa on a binary task), which sends
# `score` to `compute_metrics` and its refusal.


def _accuracy(task: Any, outputs: dict[str, torch.Tensor]) -> float:
    return accuracy_score(outputs["targets"].numpy(), outputs["preds"].numpy())


def _balanced_accuracy(task: Any, outputs: dict[str, torch.Tensor]) -> float:
    return balanced_accuracy_score(
        outputs["targets"].numpy(), outputs["preds"].numpy()
    )


def _quadratic_kappa(task: Any, outputs: dict[str, torch.Tensor]):
    # Tile and WSI classification: multi-class only, `labels=` over every
    # class.
    if task.nb_classes == 2:
        return None
    return cohen_kappa_score(
        outputs["targets"].numpy(),
        outputs["preds"].numpy(),
        weights="quadratic",
        labels=list(range(task.nb_classes)),
    )


def _tile_auroc(task: Any, outputs: dict[str, torch.Tensor]) -> float:
    y_true = outputs["targets"].numpy()
    probs = outputs["probs"].numpy()
    if task.nb_classes == 2:
        if len(np.unique(y_true)) > 1:
            return roc_auc_score(y_true, probs)
        return float("nan")
    if len(np.unique(y_true)) == task.nb_classes:
        return roc_auc_score(
            y_true,
            probs,
            multi_class="ovo",
            average="macro",
            labels=list(range(task.nb_classes)),
        )
    return float("nan")


def _wsi_auroc(task: Any, outputs: dict[str, torch.Tensor]):
    # WSIClassificationTask computes an AUROC on binary tasks only.
    if task.nb_classes != 2:
        return None
    return _tile_auroc(task, outputs)


def _qwk(task: Any, outputs: dict[str, torch.Tensor]):
    from sepia.tasks.tile_regression import _digitize_counts

    if task.qwk_bin_edges is None:
        return None
    return cohen_kappa_score(
        _digitize_counts(outputs["targets"].numpy(), task.qwk_bin_edges),
        _digitize_counts(outputs["preds"].numpy(), task.qwk_bin_edges),
        weights="quadratic",
        labels=list(range(len(task.qwk_bin_edges))),
    )


#: (task class, headline) -> the one line of its `compute_metrics` that
#: computes it. Any other pair is scored by the whole method; the dense,
#: survival and regression ones are pooled sums or the headline itself.
_HEADLINE_SCORERS: dict[tuple[str, str], Callable[..., Any]] = {
    ("TileClassificationTask", "accuracy"): _accuracy,
    ("TileClassificationTask", "balanced_accuracy"): _balanced_accuracy,
    ("TileClassificationTask", "kappa"): _quadratic_kappa,
    ("TileClassificationTask", "auroc"): _tile_auroc,
    ("WSIClassificationTask", "accuracy"): _accuracy,
    ("WSIClassificationTask", "balanced_accuracy"): _balanced_accuracy,
    ("WSIClassificationTask", "kappa"): _quadratic_kappa,
    ("WSIClassificationTask", "auroc"): _wsi_auroc,
    ("TileRegressionTask", "qwk"): _qwk,
}


def score(
    task: Any,
    outputs: dict[str, torch.Tensor],
    metric: str,
    strict: bool = False,
    headline_only: bool = True,
) -> float:
    """`metric` from `task.compute_metrics(outputs)`; NaN when undefined.

    Undefined covers an empty resample and the degenerate draws a metric
    has no value on (one class only, no comparable survival pair), which
    the benchmark's code reports as NaN or rejects with a ValueError.
    With `headline_only`, a metric in `_HEADLINE_SCORERS` is computed by
    its own line of `compute_metrics` alone.
    """
    first = next(iter(outputs.values()), None)
    if first is None or first.shape[0] == 0:
        return float("nan")
    scorer = (
        _HEADLINE_SCORERS.get((type(task).__name__, metric))
        if headline_only
        else None
    )
    value = None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            if scorer is not None:
                value = scorer(task, outputs)
            if value is None:
                metrics = task.compute_metrics(outputs)
        except (ValueError, ZeroDivisionError):
            # On a resample only: on the full table an error is a scoring
            # problem, not an undefined draw.
            if strict:
                raise
            return float("nan")
    if value is None:
        if metric not in metrics:
            raise UnscorableError(
                f"{type(task).__name__}.compute_metrics on the stored columns "
                f"{sorted(outputs)} gives no {metric!r} (it gives "
                f"{sorted(metrics)})."
            )
        value = metrics[metric]
    return float("nan") if value is None else float(value)


# --- The headline estimator ---------------------------------------------------


def headline_key(metrics: dict, split: str, metric: str) -> str:
    """
    The key of a block's bare value in `final_results.json`.

    `Runner._summarise_seed_block` prefixes it with the block's prefix:
    nothing on a single split's plain test block, `test_` on a k-fold
    test block, `test_<key>_` on an external test set, `internal_test_`.
    """
    if split == "test":
        return f"test_{metric}" if f"test_{metric}" in metrics else metric
    return f"{split}_{metric}"


def head_groups(labels: Sequence[dict]) -> list[list[int]] | None:
    """`Runner._unit_groups`: the heads of each (outer) fold, or None."""
    folds = [label.get("outer_fold", label.get("fold")) for label in labels]
    distinct = sorted({f for f in folds if f is not None})
    if len(distinct) < 2 or None in folds:
        return None
    return [[i for i, f in enumerate(folds) if f == fold] for fold in distinct]


def aggregate_heads(
    values: Sequence[float], groups: list[list[int]] | None
) -> float:
    """
    The bare value `Runner._summarise_seed_block` reports over head values.

    The mean over heads (`_aggregate_metrics`' `_seed_mean`), replaced by
    the mean of the fold means when the folds hold unequal numbers of
    heads (`_unit_level_means`). A NaN head makes it NaN, as it does in
    the run.
    """
    if groups is not None and len({len(g) for g in groups}) > 1:
        return float(
            np.mean([float(np.mean([values[i] for i in g])) for g in groups])
        )
    return float(np.mean(values))


# --- Training variance --------------------------------------------------------


@dataclass(frozen=True)
class TrainingVariance:
    """The variance a model's headline value owes to training its heads.

    `variance` is the headline estimator's over retrained heads on the same
    test set, with `df` degrees of freedom, taken over `n` of `unit` (in the
    words of the runner's `_seed_ci95_unit` where it is the same quantity).
    """

    variance: float
    df: float
    unit: str
    n: int


def welch_satterthwaite(
    variances: Sequence[float], dfs: Sequence[float]
) -> float:
    """The degrees of freedom of a sum of independent variance estimates:
    `(sum v)^2 / sum(v^2 / df)`. A zero part adds nothing; NaN when a part
    is undefined, inf when every part is zero.
    """
    v = np.asarray(variances, dtype=float)
    d = np.asarray(dfs, dtype=float)
    if not np.all(np.isfinite(v)):
        return float("nan")
    used = v > 0
    if not used.any():
        return float("inf")
    if np.any(d[used] <= 0):
        return float("nan")
    return float(v.sum() ** 2 / np.sum(v[used] ** 2 / d[used]))


def training_variance(
    values: Sequence[float],
    groups: list[list[int]] | None,
    rotating: bool = False,
    outer: bool = False,
) -> TrainingVariance:
    """
    The training variance of the headline value from its heads' `values`
    on the full test set, for the module docstring's three designs.

    `groups` are the heads of each (outer) fold (`head_groups`); `rotating`
    says whether each outer fold is scored on its own test cases. NaN
    where it cannot be estimated (a single head; a rotating outer fold
    with one head).
    """
    heads = np.asarray(values, dtype=float)
    if groups is None:
        n = heads.size
        variance = float(np.var(heads, ddof=1) / n) if n > 1 else float("nan")
        return TrainingVariance(variance, n - 1, "seeds", n)
    if not rotating:
        means = np.array([heads[g].mean() for g in groups])
        n_folds = means.size
        unit = ("outer_folds" if outer else "folds") + "_fixed_test"
        return TrainingVariance(
            float(np.var(means, ddof=1) / n_folds), n_folds - 1, unit, n_folds
        )
    # The mean of the outer-fold means; within an outer fold every head is
    # scored on that fold's test cases, so their spread is training only.
    n_folds = len(groups)
    parts = [
        float(np.var(heads[g], ddof=1) / len(g) / n_folds**2)
        if len(g) > 1
        else float("nan")
        for g in groups
    ]
    return TrainingVariance(
        float(np.sum(parts)),
        welch_satterthwaite(parts, [len(g) - 1 for g in groups]),
        "heads within outer folds",
        heads.size,
    )


# --- One model's block --------------------------------------------------------


@dataclass
class HeadTable:
    """One trained head's prediction table for one test block."""

    label: dict
    sample_ids: np.ndarray
    outputs: dict[str, torch.Tensor]
    #: The head's value in the result's `per_model_metrics`.
    stored: float | None


@dataclass
class ModelBlock:
    """Everything needed to rescore one model's headline value."""

    model: str
    split: str
    metric: str
    stored_value: float
    task: Any
    heads: list[HeadTable]
    groups: list[list[int]] | None = field(init=False)
    #: Every head's value on the full test set, as `check_reproduces`
    #: recomputed and checked them; None until it has.
    head_values: list[float] | None = field(default=None, init=False)

    def __post_init__(self) -> None:
        self.groups = head_groups([h.label for h in self.heads])

    @property
    def design(self) -> str:
        """`rotating` when heads hold different test samples (nested)."""
        first = set(self.heads[0].sample_ids)
        same = all(set(h.sample_ids) == first for h in self.heads[1:])
        return "fixed" if same else "rotating"

    def value(self, head_rows: Sequence[np.ndarray | None]) -> float:
        """The headline value with each head scored on `head_rows`
        (row indices into its table; None = every row, in order).
        """
        values = []
        for head, rows in zip(self.heads, head_rows, strict=True):
            if rows is None:
                outputs = head.outputs
            else:
                index = torch.from_numpy(rows)
                outputs = {k: v[index] for k, v in head.outputs.items()}
            values.append(score(self.task, outputs, self.metric))
        return aggregate_heads(values, self.groups)

    def fold_means(self) -> dict[Any, float] | None:
        """Each outer fold's mean head value on its own test cases, keyed
        by the fold, for a rotating (nested) block; None otherwise. The
        paired outer-fold comparison reads these (module docstring).
        """
        if self.design != "rotating" or self.groups is None:
            return None
        if self.head_values is None:
            raise RuntimeError(
                f"{self.model}: run check_reproduces before reading the "
                "head values."
            )
        folds = [
            h.label.get("outer_fold", h.label.get("fold")) for h in self.heads
        ]
        return {
            folds[g[0]]: float(np.mean([self.head_values[i] for i in g]))
            for g in self.groups
        }

    def training_variance(self) -> TrainingVariance:
        """The headline value's training variance (`training_variance`),
        from the head values `check_reproduces` checked.
        """
        if self.head_values is None:
            raise RuntimeError(
                f"{self.model}: run check_reproduces before reading the "
                "head values."
            )
        return training_variance(
            self.head_values,
            self.groups,
            rotating=self.design == "rotating",
            outer=any("outer_fold" in h.label for h in self.heads),
        )


def _per_model_entries(metrics: dict, predictions_dir: Path, split: str):
    blocks = metrics.get("per_model_metrics")
    if blocks is None:
        path = Path(predictions_dir) / "per_model_metrics.json"
        blocks = json.loads(path.read_text()) if path.is_file() else []
    scope = f"{split}_seed"
    for block in blocks:
        if isinstance(block, dict) and block.get("scope") == scope:
            return block.get("entries") or []
    return None


def _task_config(metrics: dict) -> dict | None:
    config = (metrics.get("provenance") or {}).get("config")
    if isinstance(config, dict) and isinstance(config.get("task"), dict):
        return config["task"]
    return None


def load_block(
    model: str,
    predictions_dir: Path,
    metrics: dict,
    split: str,
    metric: str,
) -> ModelBlock:
    """
    Read one model's test block: every head's table, its stored values.

    `metrics` is the result's metrics (`final_results.json`, or the
    `metrics` of `data/out/results/<dataset>/<model>/final_results.json`),
    `predictions_dir` its predictions (the run's `predictions/`, or the
    pair's `results_predictions/` copy -- check that copy with
    `scripts.predictions_record.check_predictions_match_result` first). The
    heads are the result's `<split>_seed` entries, in the order the run
    averaged them, each read from the table its (fold, seed) names.
    """
    predictions_dir = Path(predictions_dir)
    entries = _per_model_entries(metrics, predictions_dir, split)
    if not entries:
        raise UnscorableError(
            f"{model}: the result records no per-model {split!r} values "
            f"(scope {split}_seed), so its heads cannot be identified."
        )
    key = headline_key(metrics, split, metric)
    stored_value = metrics.get(key)
    if stored_value is None:
        raise UnscorableError(f"{model}: the result has no {key!r}.")

    task_metadata = metrics.get("task_metadata")
    if task_metadata is None:
        path = predictions_dir / "metadata.json"
        task_metadata = json.loads(path.read_text()) if path.is_file() else {}
    task = scoring_task(task_metadata, _task_config(metrics))

    heads = []
    for entry in entries:
        fold, seed = entry.get("fold"), entry.get("seed")
        path = predictions_dir / table_name(split, fold, seed)
        if not path.is_file():
            raise UnscorableError(f"{model}: {path} is missing.")
        frame = pd.read_parquet(path)
        if "sample_id" not in frame.columns:
            raise UnscorableError(
                f"{model}: {path.name} has no sample_id column (the run "
                "fell back to a positional index), so its rows cannot be "
                "grouped into units or paired with another model's."
            )
        sample_ids = frame["sample_id"].astype(str).to_numpy()
        if len(set(sample_ids)) != len(sample_ids):
            raise UnscorableError(f"{model}: {path.name} repeats sample_ids.")
        label = {"fold": fold, "seed": seed}
        if "outer_fold" in entry:
            label["outer_fold"] = entry["outer_fold"]
        stored = (entry.get("metrics") or {}).get(metric)
        heads.append(
            HeadTable(
                label=label,
                sample_ids=sample_ids,
                outputs=frame_to_outputs(frame),
                stored=None if stored is None else float(stored),
            )
        )
    return ModelBlock(
        model=model,
        split=split,
        metric=metric,
        stored_value=float(stored_value),
        task=task,
        heads=heads,
    )


def _same(a: float | None, b: float | None, tol: float) -> bool:
    if a is None or b is None or math.isnan(a) or math.isnan(b):
        return (a is None or math.isnan(a)) and (b is None or math.isnan(b))
    return abs(a - b) <= tol


def check_reproduces(
    block: ModelBlock, tol: float = REPRODUCTION_TOLERANCE
) -> float:
    """
    Recompute every head and the headline value with no resampling, and
    raise `ReproductionError` unless they are the stored ones.

    This is what licenses every replicate: a scorer that does not give
    back the stored number without resampling describes some other
    estimator with resampling. Returns the recomputed headline value.
    """
    problems = []
    values = []
    for head in block.heads:
        name = (
            f"head fold={head.label.get('fold')} seed={head.label.get('seed')}"
        )
        value = score(
            block.task,
            head.outputs,
            block.metric,
            strict=True,
            headline_only=False,
        )
        values.append(value)
        if not _same(value, head.stored, tol):
            problems.append(
                f"{name}: recomputed {value!r}, stored {head.stored!r}"
            )
        # The replicates score the headline alone; it must be the number
        # the whole `compute_metrics` gives.
        alone = score(block.task, head.outputs, block.metric, strict=True)
        if not _same(alone, value, tol):
            problems.append(
                f"{name}: the headline alone scores {alone!r}, "
                f"compute_metrics {value!r}"
            )
    total = aggregate_heads(values, block.groups)
    if not _same(total, block.stored_value, tol):
        problems.append(
            f"headline: recomputed {total!r}, stored {block.stored_value!r}"
        )
    if problems:
        raise ReproductionError(
            f"{block.model} {block.split} {block.metric}: the stored "
            "predictions do not reproduce the stored value:\n  - "
            + "\n  - ".join(problems)
        )
    block.head_values = values
    return total


# --- Resampling ---------------------------------------------------------------


class Resampler:
    """
    The units of a test block, and the shared draws over them.

    Built over every model to be compared, and refuses unless they all
    hold the same samples in the same places (the same test set, and on
    nested folds the same outer-fold assignment): pairing needs the same
    resampled units for both models, and the units only mean the same
    thing if the samples do.
    """

    def __init__(
        self,
        blocks: Sequence[ModelBlock],
        unit_of: Callable[[str], str],
        seed: int = DEFAULT_SEED,
    ):
        if not blocks:
            raise ValueError("no model to resample")
        if len({b.model for b in blocks}) != len(blocks):
            raise ValueError("two blocks share a model name")
        self.seed = seed
        reference = self._layout(blocks[0])
        for block in blocks[1:]:
            if self._layout(block) != reference:
                raise UnscorableError(
                    f"{block.model} and {blocks[0].model} were not scored on "
                    f"the same {block.split!r} samples (per fold), so their "
                    "bootstraps cannot be paired."
                )
        sample_ids = sorted({
            s for b in blocks for h in b.heads for s in h.sample_ids
        })
        units_of_sample = {s: str(unit_of(s)) for s in sample_ids}
        self.units: list[str] = sorted(set(units_of_sample.values()))
        index = {u: i for i, u in enumerate(self.units)}
        self.n_samples = len(sample_ids)
        # Per model and head: the unit index of every table row. Keyed by
        # name, not object, so a resampler sent to a worker process still
        # finds its blocks.
        self._unit_index = {
            b.model: [
                np.array(
                    [index[units_of_sample[s]] for s in h.sample_ids],
                    dtype=np.int64,
                )
                for h in b.heads
            ]
            for b in blocks
        }

    @staticmethod
    def _layout(block: ModelBlock) -> list[tuple[Any, frozenset]]:
        by_group: dict[Any, set] = {}
        for head in block.heads:
            group = (
                head.label.get("outer_fold")
                if block.design == "rotating"
                else None
            )
            by_group.setdefault(group, set()).update(head.sample_ids)
        return sorted(
            ((g, frozenset(s)) for g, s in by_group.items()),
            key=lambda item: (item[0] is None, item[0]),
        )

    @property
    def n_units(self) -> int:
        return len(self.units)

    def counts(self, replicate: int) -> np.ndarray:
        """How often each unit is drawn in `replicate`: n draws with
        replacement from the n units, seeded by (seed, replicate) only, so
        every model sees the same draw.
        """
        rng = np.random.default_rng([self.seed, replicate])
        draws = rng.integers(0, self.n_units, size=self.n_units)
        return np.bincount(draws, minlength=self.n_units)

    def head_rows(
        self, block: ModelBlock, counts: np.ndarray | None
    ) -> list[np.ndarray | None]:
        """Each head's table rows under `counts`: a row enters once per
        draw of its unit. None (every row, in order) without counts.
        """
        if counts is None:
            return [None] * len(block.heads)
        rows = []
        for unit_index in self._unit_index[block.model]:
            repeats = counts[unit_index]
            rows.append(np.repeat(np.arange(len(unit_index)), repeats))
        return rows

    def replicates(
        self, block: ModelBlock, n_boot: int = DEFAULT_N_BOOT
    ) -> np.ndarray:
        """The headline value on each of `n_boot` resampled test sets."""
        return np.array([
            block.value(self.head_rows(block, self.counts(b)))
            for b in range(n_boot)
        ])


# --- Summaries ----------------------------------------------------------------


def percentile_interval(
    replicates: np.ndarray, level: float = DEFAULT_LEVEL
) -> tuple[float, float]:
    """The percentile interval over the defined replicates."""
    finite = replicates[np.isfinite(replicates)]
    if finite.size == 0:
        return float("nan"), float("nan")
    tail = 100 * (1 - level) / 2
    low, high = np.percentile(finite, [tail, 100 - tail])
    return float(low), float(high)


#: Above this share of undefined replicates the interval is conditional on
#: the draws where every head could be scored (e.g. on a nested cohort,
#: every outer fold's share of the draw holding both classes), so it warns.
MAX_UNDEFINED_SHARE = 0.01


def t_quantile(df: float, level: float = DEFAULT_LEVEL) -> float:
    """The two-sided `level` quantile of Student's t; NaN below 1 df."""
    if not df >= 1:
        return float("nan")
    return float(stats.t.ppf(0.5 + level / 2, df))


def small_sample_correction(n_units: int) -> float:
    """K / (K - 1) for K units, NaN below 2: the bootstrap variance of a
    mean over K units is (K - 1) / K of its unbiased variance.
    """
    return n_units / (n_units - 1) if n_units > 1 else float("nan")


def model_summary(
    value: float,
    replicates: np.ndarray,
    *,
    n_units: int,
    level: float = DEFAULT_LEVEL,
) -> dict:
    """
    One model's test-set interval.

    The percentile interval of the replicates, or, with fewer than
    `FEW_UNITS` units, `value +- t(n_units - 1) * boot_std *
    sqrt(small_sample_correction(n_units))`: there the bootstrap SD is
    short of the true SD and the percentile interval undercovers.
    `interval_method` says which `ci_low`/`ci_high` are; the percentile
    interval is always kept beside them.
    """
    finite = replicates[np.isfinite(replicates)]
    undefined = replicates.size - finite.size
    if replicates.size and undefined / replicates.size > MAX_UNDEFINED_SHARE:
        warnings.warn(
            f"{undefined} of {replicates.size} bootstrap replicates are "
            "undefined (a head scored no rows, or a single class); the "
            "interval covers only the defined draws and is conditional on "
            "them.",
            stacklevel=2,
        )
    low_percentile, high_percentile = percentile_interval(replicates, level)
    boot_std = float(np.std(finite, ddof=1)) if finite.size > 1 else None
    if n_units < FEW_UNITS:
        half = (
            t_quantile(n_units - 1, level)
            * boot_std
            * math.sqrt(small_sample_correction(n_units))
            if boot_std is not None
            else float("nan")
        )
        low, high = value - half, value + half
        method = f"t, {n_units - 1} df"
    else:
        low, high = low_percentile, high_percentile
        method = "percentile"
    return {
        "value": value,
        "ci_low": low,
        "ci_high": high,
        "interval_method": method,
        "ci_low_percentile": low_percentile,
        "ci_high_percentile": high_percentile,
        "boot_std": boot_std,
        "n_replicates": int(finite.size),
        "n_undefined": int(undefined),
    }


def paired_difference(
    value_a: float,
    value_b: float,
    replicates_a: np.ndarray,
    replicates_b: np.ndarray,
    *,
    training_a: TrainingVariance,
    training_b: TrainingVariance,
    n_units: int,
    fold_means_a: dict[Any, float] | None = None,
    fold_means_b: dict[Any, float] | None = None,
    level: float = DEFAULT_LEVEL,
) -> dict:
    """
    A - B: a training-aware t interval and p-value (module docstring).

    `replicates_a` and `replicates_b` must come from the same draws
    (`Resampler.replicates` on one resampler); a replicate undefined for
    either model is dropped from both. `training_a`/`_b` are the models'
    `ModelBlock.training_variance()`, `n_units` the resampler's.

    Primary (`p_value`, `ci_low`, `ci_high`): the difference of the stored
    values over `SE_total`, with `SE_total^2 = SE_boot^2 *
    small_sample_correction(n_units) + V_train(A) + V_train(B)`, against
    Student's t with Welch-Satterthwaite's `df` (units - 1 for SE_boot):
    `p = 2 * (1 - t.cdf(|diff| / SE_total, df))` and
    `diff +- t.ppf(0.975, df) * SE_total`. With `fold_means_a`/`_b` (nested
    blocks, `ModelBlock.fold_means`) it is instead the paired t-test over
    the outer folds: the mean of d_f = fold_means_a[f] - fold_means_b[f]
    over sd(d_f) / sqrt(F), F - 1 df. `primary_method` says which.

    `se_test` is the SD of the paired replicate differences, the test-set
    part of `SE_total`; no interval or p-value is taken from the
    replicates alone.
    """
    diff = replicates_a - replicates_b
    finite = diff[np.isfinite(diff)]
    difference = value_a - value_b
    se_test = float(np.std(finite, ddof=1)) if finite.size > 1 else float("nan")
    if (fold_means_a is None) != (fold_means_b is None):
        raise ValueError(
            "fold_means_a and fold_means_b go together: both models' blocks "
            "must be nested to compare them over outer folds."
        )
    if fold_means_a is not None and fold_means_b is not None:
        if set(fold_means_a) != set(fold_means_b):
            raise ValueError(
                f"the two models hold different outer folds: "
                f"{sorted(fold_means_a)} vs {sorted(fold_means_b)}."
            )
        d = np.array([
            fold_means_a[f] - fold_means_b[f] for f in sorted(fold_means_a)
        ])
        primary_method = "paired_outer_folds"
        df = float(d.size - 1) if d.size > 1 else float("nan")
        se_total = (
            float(np.std(d, ddof=1) / math.sqrt(d.size))
            if d.size > 1
            else float("nan")
        )
        # The mean of the fold differences is the difference of the two
        # stored values, which are means of fold means (or of heads, equal
        # when the folds are balanced).
        difference = float(d.mean()) if d.size else difference
    else:
        primary_method = "welch"
        variances = [
            se_test**2 * small_sample_correction(n_units),
            training_a.variance,
            training_b.variance,
        ]
        df = welch_satterthwaite(
            variances, [n_units - 1, training_a.df, training_b.df]
        )
        se_total = math.sqrt(sum(variances))
    if not (math.isfinite(se_total) and math.isfinite(difference)) or (
        math.isnan(df)
    ):
        p_value = low = high = float("nan")
    elif se_total == 0:
        p_value = 1.0 if difference == 0 else 0.0
        low = high = difference
    else:
        p_value = float(2 * stats.t.sf(abs(difference) / se_total, df))
        half = float(stats.t.ppf(0.5 + level / 2, df)) * se_total
        low, high = difference - half, difference + half
    return {
        "difference": difference,
        "ci_low": low,
        "ci_high": high,
        "p_value": p_value,
        "primary_method": primary_method,
        "df": df,
        "se_total": se_total,
        "se_test": se_test,
        "se_train_a": math.sqrt(training_a.variance),
        "se_train_b": math.sqrt(training_b.variance),
        "n_replicates": int(finite.size),
    }
