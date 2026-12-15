"""Train, select and score one task on one benchmark dataset: the runner.

`Runner.run` takes a (dataset, model) pair through four phases: the
learning-rate search on validation (`_hp_search`, or `_search_lr` over the
folds of a k-fold group); `n_models_per_split` seeded models per split or
fold, each restored to its best validation epoch (`_train_seeded_models`);
every kept model scored on each test block (`_evaluate_seeds`, or
`_evaluate` for a single model); and the aggregation into
`final_results.json`'s metric keys (`_aggregate_over_units`). A plain
k-fold run can be split by fold over several jobs with the unsplit run's
result (`StagedRun`).
"""

import json
import math
import os
import random
from collections.abc import Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from itertools import starmap
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.optim.lr_scheduler as lr_scheduler_module
from loguru import logger
from pydantic import BaseModel as PydanticBaseModel
from pydantic import ConfigDict
from torch.optim import Optimizer
from torch.optim.lr_scheduler import LRScheduler
from torch.utils.data import DataLoader, Dataset, RandomSampler, Sampler
from tqdm import tqdm

from sepia.accumulator import OutputAccumulator
from sepia.datasets.benchmark import (
    BenchmarkBaseDataset,
    CrossDatasetBenchmarkDataset,
)
from sepia.datasets.statistics import LabelStats
from sepia.logging import BenchmarkLogger
from sepia.model.base import BaseModel
from sepia.model.online import OnlineModel
from sepia.tasks.base import BaseTask
from sepia.training import _to_device, eval, train_epoch, train_step
from sepia.transforms.base import TaskTransform
from sepia.utils import clamp_num_workers

# Set at import, before any entry point's first CUDA op: under
# `torch.use_deterministic_algorithms(True)` (`Runner._seed_everything`)
# some cuBLAS operations raise unless it is set before cuBLAS initializes
# (https://pytorch.org/docs/stable/notes/randomness.html), which inside
# `Runner` may be too late. `setdefault`, so an operator's own value wins.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

# ==============================================================================
# Configs
# ==============================================================================


class PatientGroupSampler(Sampler):
    """Tile indices grouped by patient, the patients and each patient's tiles
    shuffled anew for every (seed, epoch).

    The loader then needs one patient's parquet in memory at a time,
    whatever the dataset's size, but batches hold one patient each, which
    skews BatchNorm running statistics: no benchmarked dataset sets
    `patient_aware_sampling`, and FTU-HPA trains iid on a per-worker parquet
    cache.
    *samples_info* is `dataset.get_samples_info()`, each entry with a
    `"patient_id"`.
    """

    def __init__(self, samples_info: list[dict], seed: int = 42) -> None:
        self._seed = seed
        self._epoch = 0
        self._n = len(samples_info)

        patient_to_indices: dict[str, list[int]] = {}
        for idx, info in enumerate(samples_info):
            pid = info["patient_id"]
            patient_to_indices.setdefault(pid, []).append(idx)

        self._patients: list[str] = list(patient_to_indices.keys())
        self._patient_to_indices = patient_to_indices

    def set_epoch(self, epoch: int) -> None:
        self._epoch = epoch

    def set_seed(self, seed: int) -> None:
        """Rebase the order on the active model's seed
        (`Runner._reseed_loaders`), as a generator-backed loader is
        reseeded, so each seeded model walks its own patient and tile order.
        """
        self._seed = seed

    def __len__(self) -> int:
        return self._n

    def __iter__(self):
        # (seed, epoch) through SeedSequence, not `seed + epoch`, under which
        # seed 0 at epoch 1 replays seed 1 at epoch 0 and the seeded models
        # walk shifted copies of one sequence of orders.
        g = torch.Generator()
        g.manual_seed(
            int(
                np.random.SeedSequence([
                    self._seed,
                    self._epoch,
                ]).generate_state(1)[0]
            )
        )

        patient_order = torch.randperm(
            len(self._patients), generator=g
        ).tolist()
        for pi in patient_order:
            patient = self._patients[pi]
            indices = self._patient_to_indices[patient]
            tile_order = torch.randperm(len(indices), generator=g).tolist()
            for ti in tile_order:
                yield indices[ti]


@dataclass
class DataloaderConfig:
    batch_size: int
    num_workers: int = 0
    pin_memory: bool = True
    drop_last: bool = False
    # Applied whenever workers exist: otherwise, with
    # multiprocessing_context="spawn", a fresh interpreter starts per worker
    # at each of the ~120 epoch boundaries of an online segmentation pair
    # (40 epochs x 3 seeds). Turned off on the train loader while
    # augmentations are active (`Runner._dataloader_kwargs` says why).
    persistent_workers: bool = True
    # torch's default is 2; raise it when the loader is the bottleneck, as
    # on every online dataset (GPU measured at 0% utilisation in training).
    prefetch_factor: int | None = None
    multiprocessing_context: str | None = None

    def __post_init__(self) -> None:
        self.num_workers = clamp_num_workers(
            self.num_workers, label="training dataloader"
        )

    # Train with `PatientGroupSampler` instead of shuffling; see its
    # docstring, and ftu_256_mpp1_hpa_2_client.yaml for FTU-HPA.
    patient_aware_sampling: bool = False

    # Per-split DataLoader kwargs, merged over the runner's defaults.
    train_kwargs: dict = field(default_factory=dict)
    val_kwargs: dict = field(default_factory=dict)
    test_kwargs: dict = field(default_factory=dict)


class OptimizerConfig(PydanticBaseModel):
    model_config = ConfigDict(extra="allow")

    optimizer_class: str
    lr: float

    def create(self, model: nn.Module) -> Optimizer:
        """`torch.optim.<optimizer_class>` over every model parameter, the
        other fields as its kwargs.
        """
        optimizer_cls = getattr(optim, self.optimizer_class)
        params = self.model_dump(exclude={"optimizer_class"})
        return optimizer_cls(model.parameters(), **params)


class SchedulerConfig(PydanticBaseModel):
    """A `torch.optim.lr_scheduler` class by name ("CosineAnnealingLR"),
    behind `warmup_steps` of linear warm-up; the other fields are its
    kwargs (`create`).
    """

    model_config = ConfigDict(extra="allow")

    scheduler_class: str
    warmup_steps: int = 0

    def create(
        self, optimizer: Optimizer, nb_steps: int | None = None
    ) -> LRScheduler:
        """The scheduler on *optimizer*, with a `SequentialLR` warm-up from
        ~0 to the base lr first when `warmup_steps` > 0.

        *nb_steps* is the training budget: when it is given and the config
        sets no `T_max`, `T_max` is *nb_steps* minus the warm-up (at least
        1).
        """
        params = self.model_dump(exclude={"scheduler_class", "warmup_steps"})
        # The configs nest extra kwargs under `extra_params` (`extra_params:
        # {eta_min: 0.0}`), a name no scheduler accepts: flattened here.
        params.update(params.pop("extra_params", None) or {})
        main_steps = max((nb_steps or 0) - self.warmup_steps, 1)
        if "T_max" not in params and nb_steps is not None:
            params["T_max"] = main_steps
        scheduler_cls = getattr(lr_scheduler_module, self.scheduler_class)
        main_scheduler = scheduler_cls(optimizer, **params)

        if self.warmup_steps > 0:
            warmup = lr_scheduler_module.LinearLR(
                optimizer,
                start_factor=1e-8,
                end_factor=1.0,
                total_iters=self.warmup_steps,
            )
            return lr_scheduler_module.SequentialLR(
                optimizer,
                schedulers=[warmup, main_scheduler],
                milestones=[self.warmup_steps],
            )
        return main_scheduler


@dataclass
class HPSearchConfig:
    lr_values: list[float] = field(default_factory=list)
    weight_decay_values: list[float] = field(default_factory=list)
    nb_search_steps: int | None = None

    def __post_init__(self) -> None:
        # An empty grid would run no trial: refused where it is configured.
        for name in ("lr_values", "weight_decay_values"):
            if not getattr(self, name):
                raise ValueError(f"hp_search.{name} must not be empty.")


@dataclass
class RunnerConfig:
    max_epochs: int
    nb_steps: int
    device: str = "cuda"
    early_stopping_patience: int | None = None
    monitor_metric: str = "loss"
    monitor_mode: str = "min"  # "min" or "max"
    verbose: bool = False
    save_checkpoint: bool = False
    n_models_per_split: int = 1
    # Gates `torch.use_deterministic_algorithms(True)` in
    # `Runner._seed_everything`; opt-in. Bilinear `F.interpolate` backward
    # and `nn.CrossEntropyLoss` on (B,C,H,W), both on the loss path of
    # segmentation, point detection and CellViT, have no deterministic CUDA
    # implementation (torch 2.11), so True raises `RuntimeError` at the
    # first backward of their GPU runs, which neither a CPU-only run nor CI
    # (no GPU) shows. `_seed_everything`'s other settings are unconditional.
    strict_determinism: bool = False

    # --- Per-sample prediction tables -------------------------------------
    #
    # On by default and set by no leaderboard config: without them a run
    # cannot be re-scored under another metric, say which samples a model
    # fails, or be compared to another model sample by sample, short of
    # re-running the GPU time. Their size grows with samples x seeds x
    # output columns, so a large split with many probability columns
    # (mihic) dominates it.
    store_predictions: bool = True
    # One extra eval-mode pass over the train split per (fold, seed), and
    # the train split's share of the stored bytes; separate so it can be
    # dropped alone. Not the last training epoch's outputs: under an
    # `nb_steps` budget `train_epoch` returns mid-epoch, so those cover a
    # shuffle-dependent subset of the split.
    store_train_predictions: bool = True
    # `postprocess` output keys left out of the stored tables: the trim for
    # a dataset whose probability columns dominate the size (`["probs"]` on
    # mihic), at the cost of recomputing no threshold-based or ranking
    # metric (AUROC) from the file. Empty by default.
    prediction_exclude_keys: list[str] = field(default_factory=list)


# ==============================================================================
# Helpers
# ==============================================================================


@dataclass(frozen=True)
class StagedRun:
    """One stage of a plain k-fold run split by fold over several jobs.

    It serves an unsplit run (one lr search over every fold,
    `n_models_per_split` models per fold, every model scored on the fixed
    test set) that would outlast one job's wall clock. Split, it is:

    - `search`, once per fold: that fold's lr-search trials and trial
      budget, to `search_fold<k>.json` in `stage_dir`;
    - `train`, once per fold: with a search, the grid point `_search_lr`
      selects, from every fold's search file (all present, over one grid);
      then that fold's seeded models: their kept states to
      `train_fold<k>.pt`, then their val metrics, labels and selected
      epochs to `train_fold<k>.json`, which marks the fold done;
    - `score`, once: every fold's models loaded back and scored by
      `_score_kfold`; only this stage writes `final_results.json`.

    Contract: every search trial on a fold reuses that fold's first final
    model's seed, and every model is seeded from its fold and index alone
    (`_run_search_trials`, `_train_seeded_models`), so no stage depends on
    what another job ran before it, and the staged result equals the
    unsplit run's. Nested folds are refused: each outer fold searches on
    its own and fits in one job.
    """

    stage: Literal["search", "train", "score"]
    stage_dir: str
    fold: int | None = None

    def __post_init__(self) -> None:
        if self.stage not in ("search", "train", "score"):
            raise ValueError(
                f"staged_run.stage must be search, train or score, not "
                f"{self.stage!r}."
            )
        if self.stage == "score" and self.fold is not None:
            raise ValueError("The score stage scores every fold; give no fold.")
        if self.stage != "score" and (
            not isinstance(self.fold, int) or self.fold < 0
        ):
            raise ValueError(
                f"The {self.stage} stage runs one fold; give its index."
            )
        if not self.stage_dir:
            raise ValueError("staged_run.stage_dir is required.")

    @classmethod
    def from_config(cls, config: dict | None) -> "StagedRun | None":
        """The stage a config's `staged_run` section names, if any."""
        if not config:
            return None
        return cls(
            stage=config["stage"],
            stage_dir=str(config["stage_dir"]),
            fold=config.get("fold"),
        )


def _rng_state() -> tuple:
    """The global RNG states: stdlib, numpy, torch CPU and CUDA."""
    return (
        random.getstate(),
        np.random.get_state(),
        torch.get_rng_state(),
        torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    )


def _set_rng_state(state: tuple) -> None:
    random.setstate(state[0])
    np.random.set_state(state[1])
    torch.set_rng_state(state[2])
    if state[3] is not None:
        torch.cuda.set_rng_state_all(state[3])


@contextmanager
def _shared_frozen_call(model: OnlineModel):
    """Within it, the frozen encoder of an `OnlineModel` returns its last
    output again when called on the same input tensor (the same object, so
    the same batch), instead of recomputing it.
    """
    encoder = model._encoder
    # `DenseEncoder` runs its frozen part through `block_tokens`.
    name = (
        "block_tokens"
        if model._adapter is not None and hasattr(encoder, "block_tokens")
        else "forward"
    )
    own = encoder.__dict__.get(name)  # an instance attribute to restore
    call = getattr(encoder, name)
    last: list = [None, None]

    def shared(x, *args, **kwargs):
        if last[0] is not x:
            last[0], last[1] = x, call(x, *args, **kwargs)
        return last[1]

    setattr(encoder, name, shared)
    try:
        yield
    finally:
        if own is None:
            delattr(encoder, name)
        else:
            setattr(encoder, name, own)


def _json_value(value: Any) -> Any:
    """A numpy or 0-d torch value as the plain Python one json writes."""
    if isinstance(value, np.ndarray | torch.Tensor):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"{type(value).__name__} is not JSON serializable")


def _write_atomic(path: Path, write) -> None:
    """Write through a temporary file, so a killed job leaves no torn file."""
    partial = path.with_name(path.name + ".partial")
    write(partial)
    os.replace(partial, path)


def trainable_state_dict(
    state: dict[str, Any], model: nn.Module
) -> dict[str, Any]:
    """The entries of *state* that training changes: what a checkpoint and
    `EarlyStopper.best_state` keep.

    *state* is passed in rather than read off *model* because what is worth
    saving is `EarlyStopper.best_state`, the selected epoch's CPU clones;
    *model* gives only its module structure. Every module that owns
    parameters, all of them frozen, is dropped with every key under it. The
    frozen encoder is in the HF cache byte for byte, so the backbone plus
    this subset reproduces the trained model: load it with `strict=False`
    onto a fresh model of the same config.

    Frozen is decided per module, not per tensor: `OnlineModel.__init__`
    freezes the encoder wholesale, and a per-key `requires_grad` filter
    would drop the head's and adapter's buffers (BatchNorm's running mean
    and variance are buffers, not parameters), without which a checkpoint
    does not reproduce its own forward pass.

    The trainable set is the head plus, on `OnlineModel`, the `ViTAdapter`:
    ~70 MB + ~29 MB for a UNet-decoder run, ~209 MB + ~29 MB for CellViT,
    against ~4.5 GB for a whole gigapath state. *state* comes back whole
    when nothing is frozen (an `OfflineModel` is head-only) or when the
    filter would leave nothing (logged): better a large checkpoint than an
    empty one.
    """
    frozen_prefixes: list[str] = []
    # Every name, not just the first: a module registered twice (the
    # RudolfV-2 dense wrapper keeps the encoder's blocks as `_blocks` too)
    # has its keys under both names, and the default `named_modules()`
    # reports it once, which keeps the second name's copy of the frozen
    # encoder (several GB per state for a ViT-g encoder).
    for name, module in model.named_modules(remove_duplicate=False):
        if not name:
            # The root: a fully frozen model must return its full state,
            # not nothing (the emptiness guard below catches it too).
            continue
        params = list(module.parameters())
        if params and not any(p.requires_grad for p in params):
            frozen_prefixes.append(name + ".")

    if not frozen_prefixes:
        return state

    kept = {
        key: value
        for key, value in state.items()
        if not any(key.startswith(prefix) for prefix in frozen_prefixes)
    }
    if not kept:
        logger.warning(
            "Every state_dict entry looked frozen; saving the full "
            "state_dict instead of an empty checkpoint."
        )
        return state
    return kept


@dataclass
class TrainLoopResult:
    """What `Runner._train_loop` returns.

    The `best_*` fields describe the epoch with the best monitored val
    score, the one a final model is restored to and scored at: its val
    metrics, its trainable tensors as CPU clones (`EarlyStopper`), the
    score and the epoch. They are None without a val loader or when no
    epoch scored a finite value, and `best_state` also when state tracking
    is off. `last_train_metrics` are the last epoch's train metrics,
    `last_epoch` is the last epoch run, and `steps` the loop's step count
    against its budget, recorded per lr-search trial.
    """

    last_train_metrics: dict
    best_val_metrics: dict | None
    best_state: dict[str, Any] | None
    best_score: float | None
    last_epoch: int
    best_epoch: int | None = None
    steps: int | None = None


class EarlyStopper:
    """The best monitored score so far, with its metrics, epoch and trainable
    state, and the early-stopping decision.

    The one owner of `monitor_mode` ("min" or "max"). A NaN score is never
    an improvement. *patience* counts epochs without improvement; None
    never stops.
    """

    def __init__(
        self,
        mode: str,
        patience: int | None,
        track_state: bool = True,
    ):
        if mode not in ("min", "max"):
            raise ValueError(f"monitor_mode must be 'min' or 'max', got {mode}")
        self.mode = mode
        self.patience = patience
        self.track_state = track_state

        self.best_score: float | None = None
        self.best_state: dict[str, Any] | None = None
        self.best_metrics: dict | None = None
        self.best_epoch: int | None = None
        self._epochs_without_improvement = 0

    def is_better(self, score: float) -> bool:
        # Taken as the first best, a NaN would stay best forever: no score
        # compares > or < NaN.
        if score != score:
            return False
        if self.best_score is None:
            return True
        if self.mode == "max":
            return score > self.best_score
        return score < self.best_score

    def update(
        self,
        score: float,
        model: nn.Module | None = None,
        metrics: dict | None = None,
        epoch: int | None = None,
    ) -> bool:
        """Record *score*; True when it improves on the best."""
        if self.is_better(score):
            self.best_score = score
            self.best_metrics = metrics
            self.best_epoch = epoch
            if self.track_state and model is not None:
                # Trained tensors only: the frozen encoder never changes,
                # and a clone of it per improvement is ~4.5 GB of host
                # memory on gigapath. Restored by
                # `Runner._load_trained_state`.
                self.best_state = {
                    k: v.detach().cpu().clone()
                    for k, v in trainable_state_dict(
                        model.state_dict(), model
                    ).items()
                }
            self._epochs_without_improvement = 0
            return True

        self._epochs_without_improvement += 1
        return False

    def should_stop(self) -> bool:
        if self.patience is None:
            return False
        return self._epochs_without_improvement >= self.patience


def _t_quantile_975(dof: int) -> float:
    """The two-sided 95% Student-t quantile at *dof* degrees of freedom.

    scipy comes with scikit-learn, so with the metrics; the small table
    (1.96 off it) covers an import failure.
    """
    try:
        from scipy.stats import t as student_t

        return float(student_t.ppf(0.975, dof))
    except ImportError:  # pragma: no cover
        table = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 9: 2.262}
        return table.get(dof, 1.96)


#: Keys the tasks report beside their metrics that are not results, so they
#: get no interval: one invites reading a diagnostic as a result.
#:
#: Counts of the evaluation set, the same for every model scored on one set:
#: a test block writes them once, bare, with no seed statistics, after
#: checking that every model reported the same value
#: (`Runner._eval_set_counts`). Survival's `nb_events`, and retrieval's
#: `pool_size` (scanner retrieval, not seed-aggregated today).
EVAL_SET_COUNT_KEYS = frozenset({"nb_events", "pool_size"})
#: Per-model diagnostics, which vary with the model: mean, std and n, no
#: interval. The evaluation loss, binary segmentation's predicted
#: foreground rate, and point detection's matched-centroid distances.
DIAGNOSTIC_KEYS = frozenset({"loss", "pred_fg_rate"})
DIAGNOSTIC_PREFIXES = ("mean_distance_",)


def is_diagnostic_key(key: str) -> bool:
    """Whether an (unprefixed) metrics key is a diagnostic, not a result."""
    return (
        key in EVAL_SET_COUNT_KEYS
        or key in DIAGNOSTIC_KEYS
        or key.startswith(DIAGNOSTIC_PREFIXES)
    )


# ==============================================================================
# Runner
# ==============================================================================


class Runner:
    """Train, select and score *task* on *dataset*, writing through *logger*.

    `run` takes `_run_single_split`, `_run_kfold` or, given *staged*, the
    one stage of a split k-fold run (`StagedRun`); *hp_search_config* adds
    the (lr, weight_decay) grid search on validation before training. The
    result is the flat dict of scalar metrics `logger.log_final_results`
    writes as the top level of `final_results.json`:

    - `val_<k>`: the selected epochs' validation metrics, one model's as
      they are, several models' as `_mean`, `_std`, `_n` and `_ci95`
      aggregates (`_aggregate_over_units`);
    - the test split's metrics, bare on a single split and `test_<k>` on
      k-fold; `test_<external key>_<k>` per external test set of a
      `CrossDatasetBenchmarkDataset`; `internal_test_<k>`;
    - beside each value of a multi-model test block, `<k>_seed_mean`,
      `_seed_std`, `_seed_n` and `_seed_ci95` with its `_unit`, `_n` and
      `_std` (`_evaluate_multi_seed_block`).

    Everything else goes beside the metrics, never among them, and is also
    written to `predictions/` as the run goes: the per-model dicts behind
    every aggregate (`per_model_metrics`, `_record_metric_samples`) and
    `task_metadata` (`log_run_metadata`), which holds the task's label
    vocabulary (`_task_metadata`), `budget_fold<k>`, `selected_epochs`,
    `hp_search`, `calibration`, and `nested_cv` or `staged_run` when they
    apply. As each model finishes (`_train_seeded_models`), its
    `checkpoints/fold<f>_seed<s>.pt` (under `save_checkpoint`) and its train
    and val prediction tables (under `store_predictions`) are written; the
    test tables follow in scoring.
    """

    def __init__(
        self,
        dataset: BenchmarkBaseDataset,
        task: BaseTask,
        model: BaseModel,
        logger: BenchmarkLogger,
        dataloader_config: DataloaderConfig,
        optimizer_config: OptimizerConfig,
        runner_config: RunnerConfig,
        scheduler_config: SchedulerConfig | None = None,
        hp_search_config: HPSearchConfig | None = None,
        staged: StagedRun | None = None,
    ):
        self.dataset = dataset
        self.task = task
        self.model = model.to(runner_config.device)
        self.logger = logger

        self.optimizer_config = optimizer_config
        self.scheduler_config = scheduler_config
        self.dataloader_config = dataloader_config
        self.runner_config = runner_config
        self.hp_search_config = hp_search_config
        self.staged = staged
        self.device = runner_config.device

        # Created after task.setup.
        self.optimizer: Optimizer | None = None
        self.scheduler: LRScheduler | None = None
        self.initial_model_state: dict[str, Any] | None = None

        # One `{"fold", "seed"[, "outer_fold"]}` per state
        # `_train_seeded_models` keeps, in the same order, an order every
        # scoring path preserves: index `i` of a per-model metrics list, of
        # `model_states` or of a capture list is this list's `i`. It is how
        # a per-seed metric or a prediction table gets its (fold, seed), and
        # `_train_seeded_models` is the only place that knows both numbers.
        self._model_labels: list[dict[str, int]] = []
        # What the lr search tried and chose, and each model's calibrated
        # thresholds, for `task_metadata`.
        self._hp_search_trials: list[dict[str, Any]] = []
        # One entry per outer fold on nested folds, each of which searches.
        self._hp_search_records: list[dict[str, Any]] = []
        self._effective_search_steps: int | None = None
        self._search_warmup_steps: int | None = None
        self._search_patience: int | None = None
        self._selected_epochs: list[dict[str, int | None]] = []
        self._calibration_records: list[dict[str, Any]] = []

    # --------------------------------------------------------------------------
    # Public API
    # --------------------------------------------------------------------------

    def run(self):
        """Run the pair, or the stage `staged` names; the final metrics ({}
        for a search or train stage).
        """
        if self.staged is not None:
            return self._run_staged()
        if self.dataset.is_kfold:
            return self._run_kfold()
        return self._run_single_split()

    # --------------------------------------------------------------------------
    # Single split
    # --------------------------------------------------------------------------

    def _run_single_split(self):
        """Search, train on train, select on val, score on test; write the
        result.

        One model (`n_models_per_split == 1`) is scored by `_evaluate`, its
        plain test split's metrics bare; with no selected epoch (no val
        split, or the
        monitored metric NaN at every epoch) its last epoch's weights are
        scored, with a warning. Several models are scored one by one on each
        test block and reported as `_evaluate_multi_seed_block` describes;
        they need a val split, and a run in which none has a selected epoch
        is refused.
        """
        self._setup_task_model_optimizer(split="train", reset_weights=False)
        self._setup_transforms()
        # After setup, where `idx_to_label` comes into being; before any
        # training, so it is on disk even if the job never reaches the end.
        self.logger.log_run_metadata(self._task_metadata())

        train_loader = self._dataloader(split="train")
        val_loader = self._dataloader(split="val")

        if self.hp_search_config is not None:
            if val_loader is not None:
                best_hps = self._hp_search(train_loader, val_loader)
                self._apply_hp_search_results(best_hps)
                self._log_hp_search(best_hps)
            else:
                logger.warning(
                    "hp_search is set but no val split found; "
                    "skipping HP search."
                )

        n_models = self.runner_config.n_models_per_split
        val_metrics_list, model_states, last_epochs = self._train_seeded_models(
            train_loader=train_loader,
            val_loader=val_loader,
            n_models=n_models,
        )

        if n_models > 1 and not model_states:
            if val_loader is None:
                raise ValueError(
                    "n_models_per_split > 1 requires a val split, so each "
                    "seeded model's best state can be selected on it. This "
                    "dataset has no val split available."
                )
            # Every model was dropped: scoring would write a result with no
            # test metric at all.
            raise RuntimeError(
                f"None of the {n_models} seeded models has a selected epoch: "
                f"val {self.runner_config.monitor_metric} was NaN at every "
                "epoch for each of them (see the warnings above). There is "
                "no model to score on test."
            )

        # One test block per external test set of a
        # CrossDatasetBenchmarkDataset, otherwise the plain "test" split.
        external_test_keys = (
            self.dataset.external_test_keys
            if isinstance(self.dataset, CrossDatasetBenchmarkDataset)
            else []
        )

        if n_models == 1:
            # ---- One model ----
            if model_states:
                self._load_trained_state(model_states[0])
            else:
                # Nothing was selected: the live, last-epoch weights are
                # scored, and said so, since every other number is a
                # selected epoch's.
                reason = (
                    "no val split"
                    if val_loader is None
                    else f"val {self.runner_config.monitor_metric} was NaN "
                    "at every epoch"
                )
                logger.warning(
                    f"No epoch was selected on val ({reason}): scoring the "
                    "last epoch's weights instead."
                )

            calibration = self._calibrate_task(val_loader)

            def _record_block(split_name: str) -> None:
                # The same thresholds serve every block here, but record
                # them per block, as the multi-seed path does.
                if calibration:
                    self._record_calibration(
                        split=split_name, index=0, report=calibration
                    )

            if self.runner_config.save_checkpoint:
                self.logger.save_checkpoint(self.model.state_dict())

            final_metrics = {
                f"val_{k}": v
                for k, v in (
                    val_metrics_list[0] if val_metrics_list else {}
                ).items()
            }
            self._record_metric_samples(scope="val", entries=val_metrics_list)
            last_epoch = last_epochs[0] if last_epochs else 0

            # One model: entry 0 of each block's `_prediction_captures`.
            if external_test_keys:
                for key in external_test_keys:
                    split_name = f"test_{key}"
                    key_metrics = self._evaluate(
                        loader=self._dataloader(split=split_name),
                        split=split_name,
                        log_phase=split_name,
                        log_epoch=last_epoch,
                        capture=self._capture_at(
                            self._prediction_captures(split_name), 0
                        ),
                    )
                    _record_block(split_name)
                    final_metrics.update({
                        f"{split_name}_{k}": v for k, v in key_metrics.items()
                    })
            else:
                _record_block("test")
                test_metrics = self._evaluate(
                    loader=self._dataloader(split="test"),
                    split="test",
                    log_phase="test",
                    log_epoch=last_epoch,
                    capture=self._capture_at(
                        self._prediction_captures("test"), 0
                    ),
                )
                final_metrics.update(test_metrics)

            internal_test_loader = self._dataloader(split="internal_test")
            if internal_test_loader is not None:
                _record_block("internal_test")
                internal_test_metrics = self._evaluate(
                    loader=internal_test_loader,
                    split="internal_test",
                    log_phase="internal_test",
                    log_epoch=last_epoch,
                    capture=self._capture_at(
                        self._prediction_captures("internal_test"), 0
                    ),
                )
                final_metrics.update({
                    f"internal_test_{k}": v
                    for k, v in internal_test_metrics.items()
                })
        else:
            # ---- Several models (`_evaluate_multi_seed_block`) ----
            # `model.pt` at the run root is the first model's FULL state
            # dict, the form a checkpoint reader finds
            # and loads with the default
            # `strict=True`. Every (fold, seed) also has its trainable-only
            # file under `checkpoints/` (`_train_seeded_models`).
            if self.runner_config.save_checkpoint and model_states:
                self.logger.save_checkpoint(self._full_state(model_states[0]))

            final_metrics = {
                f"val_{k}": v
                for k, v in self._aggregate_over_units(val_metrics_list).items()
            }
            self._record_metric_samples(scope="val", entries=val_metrics_list)

            if external_test_keys:
                for key in external_test_keys:
                    split_name = f"test_{key}"
                    final_metrics.update(
                        self._evaluate_multi_seed_block(
                            model_states=model_states,
                            loader=self._dataloader(split=split_name),
                            split=split_name,
                            prefix=f"{split_name}_",
                            val_loader=val_loader,
                            captures=self._prediction_captures(split_name),
                        )
                    )
            else:
                final_metrics.update(
                    self._evaluate_multi_seed_block(
                        model_states=model_states,
                        loader=self._dataloader(split="test"),
                        split="test",
                        prefix="",
                        val_loader=val_loader,
                        captures=self._prediction_captures("test"),
                    )
                )

            internal_test_loader = self._dataloader(split="internal_test")
            if internal_test_loader is not None:
                final_metrics.update(
                    self._evaluate_multi_seed_block(
                        model_states=model_states,
                        loader=internal_test_loader,
                        split="internal_test",
                        prefix="internal_test_",
                        val_loader=val_loader,
                        captures=self._prediction_captures("internal_test"),
                    )
                )

        self.logger.log_final_results(final_metrics)
        self.logger.close()

        return final_metrics

    def _train_seeded_models(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader | None,
        n_models: int,
        fold: int | None = None,
        log_extra: dict | None = None,
        outer_fold: int | None = None,
    ) -> tuple[list[dict], list[dict[str, Any]], list[int]]:
        """Train `n_models` seeded models on one split or fold, each kept at
        its best validation epoch.

        Seed order: model `i` of fold `f` (a single split is fold 0) gets
        seed `f * n_models + i`. `_reset_task_model_optimizer` restores the
        initial snapshot and redraws the adapter and head under it, and
        `_reseed_loaders` gives the loaders, built once by the caller, its
        data order: models differ by seed alone, and each is reproducible
        from its fold and index whatever ran before it (the `StagedRun`
        contract). Each schedule spans the effective budget
        (`_effective_steps`), and each model early-stops and is selected on
        the monitored val metric (`_train_loop`).

        It returns (val metrics, kept states, last epochs), one entry per
        model with a selected epoch. A model without one (no val loader, or
        the monitored metric NaN at every epoch, warned) is left out, and
        only the kept models get a `_model_labels` entry, so the lists stay
        parallel. Every model's label, best and last epoch go to
        `task_metadata["selected_epochs"]`, and its checkpoint
        (`checkpoints/fold<f>_seed<s>.pt`) and train and val prediction
        tables, when switched on, are written here, the one place that
        knows its (fold, seed). *fold* is the flat fold index on nested
        folds, *outer_fold* the outer fold it belongs to, which the test
        blocks read off the label. *log_extra* goes to the epoch logs with
        `seed` added, so each (fold, seed) curve gets its own W&B series.
        """
        val_metrics_list: list[dict] = []
        model_states_list: list[dict[str, Any]] = []
        last_epochs_list: list[int] = []

        fold_idx = fold if fold is not None else 0
        effective_steps = self._effective_steps(train_loader, fold=fold_idx)
        for model_idx in range(n_models):
            # The final models' seed order. Unique over the run on nested
            # folds too: `fold` is the flat index there, not the position
            # inside the outer fold.
            seed = fold_idx * n_models + model_idx
            label = {"fold": fold_idx, "seed": seed}
            if outer_fold is not None:
                label["outer_fold"] = outer_fold
            logger.info(
                f"----- fold={fold}, model {model_idx} (seed={seed}) -----"
            )

            self._reset_task_model_optimizer(
                split="train", fold=fold, seed=seed, nb_steps=effective_steps
            )
            self._reseed_loaders(train_loader, val_loader, seed)

            result = self._train_loop(
                train_loader=train_loader,
                val_loader=val_loader,
                optimizer=self.optimizer,
                scheduler=self.scheduler,
                max_steps=self.runner_config.nb_steps,
                log_phase_train="train",
                log_phase_val="val",
                log_extra={**(log_extra or {}), "seed": seed},
                track_best_state=True,
            )

            if result.best_val_metrics is not None:
                val_metrics_list.append(result.best_val_metrics)
            # The epoch each model is scored at, beside the loop-exit epoch
            # that test-time logs carry.
            self._selected_epochs.append({
                **label,
                "best_epoch": result.best_epoch,
                "last_epoch": result.last_epoch,
            })
            self.logger.log_run_metadata({
                "selected_epochs": list(self._selected_epochs)
            })
            if result.best_state is not None:
                model_states_list.append(result.best_state)
                last_epochs_list.append(result.last_epoch)
                # Kept in lockstep with `model_states_list` -- see
                # `Runner.__init__`.
                self._model_labels.append(label)
            elif val_loader is not None:
                # No epoch was an improvement, which with a val split means
                # the monitored metric was NaN at every epoch
                # (`EarlyStopper.is_better`): no state to score, so the
                # multi-model blocks leave it out, and this names it.
                logger.warning(
                    f"fold={fold_idx}, seed={seed}: val "
                    f"{self.runner_config.monitor_metric} was NaN at every "
                    f"epoch (last epoch {result.last_epoch}), so no epoch "
                    "was selected and this model has no state to score. "
                    "With more than one model it is left out of every test "
                    "block."
                )

            # ---- Per-(fold, seed) artifacts ----
            # Written here: the one method every run path goes through, and
            # the only one that knows the (fold, seed) they are named after.
            self._save_seed_checkpoint(
                state=result.best_state, fold=fold_idx, seed=seed
            )
            self._store_train_val_predictions(
                train_loader=train_loader,
                val_loader=val_loader,
                state=result.best_state,
                fold=fold_idx,
                seed=seed,
            )

        return val_metrics_list, model_states_list, last_epochs_list

    @staticmethod
    def _reseed_loaders(
        train_loader: DataLoader, val_loader: DataLoader | None, seed: int
    ) -> None:
        """Give the loaders the data order of the model seeded with *seed*.

        Called right after `_reset_task_model_optimizer`, before each seeded
        model (`_train_seeded_models`) and each search trial
        (`_run_search_trials`), so every trial sees the order the fold's
        first model will.
        """
        # Each loader's own generator (`_dataloader_kwargs`), so the order
        # does not depend on the global RNG the head reinit just consumed.
        # None on a PatientGroupSampler loader and unused by a
        # SequentialSampler one (shuffle=False): a no-op on both.
        if train_loader.generator is not None:
            train_loader.generator.manual_seed(seed)
        if val_loader is not None and val_loader.generator is not None:
            val_loader.generator.manual_seed(seed)
        # The shuffle runs on the RandomSampler's own generator
        # (`_dataloader`), which the loader-level reseed does not reach.
        for loader in (train_loader, val_loader):
            sampler = getattr(loader, "sampler", None)
            if (
                isinstance(sampler, RandomSampler)
                and sampler.generator is not None
            ):
                sampler.generator.manual_seed(seed)
        # A PatientGroupSampler has no generator; it takes the seed itself.
        if isinstance(train_loader.sampler, PatientGroupSampler):
            train_loader.sampler.set_seed(seed)

    # --------------------------------------------------------------------------
    # Budgets, checkpoints and per-sample prediction capture
    # --------------------------------------------------------------------------

    def _effective_steps(self, train_loader: DataLoader, fold: int) -> int:
        """The effective training budget of a final model on
        *train_loader*: its scheduled steps after the `max_epochs` and
        `nb_steps` caps, computed before training and recorded in
        `task_metadata["budget_fold<fold>"]`.

        `_train_loop` stops at whichever of the two caps binds first, and
        the schedule spans this value, so the cosine also decays on the
        entries that end by epoch count. It is a
        budget, not the work done: early stopping can end a model sooner,
        and a survival batch without an event skips its optimizer update
        (`SurvivalTask.skip_optimizer_step`). The loop's progress is
        recorded apart: each model's `last_epoch` and `best_epoch` in
        `selected_epochs`, each search trial's `steps`.
        """
        steps_per_epoch = len(train_loader)
        nb_steps = self.runner_config.nb_steps
        effective = self._step_budget(steps_per_epoch)
        self.logger.log_run_metadata({
            f"budget_fold{fold}": {
                "steps_per_epoch": steps_per_epoch,
                "max_epochs": self.runner_config.max_epochs,
                "nb_steps": nb_steps,
                "effective_steps": effective,
                "effective_epochs": (
                    effective / steps_per_epoch if steps_per_epoch else None
                ),
                "early_stopping_patience": (
                    self.runner_config.early_stopping_patience
                ),
            }
        })
        return effective

    def _step_budget(self, steps_per_epoch: int) -> int:
        """`_effective_steps` without the record: a final model's scheduled
        budget at *steps_per_epoch*. The lr search scales its warm-up and
        patience by it.
        """
        by_epochs = self.runner_config.max_epochs * steps_per_epoch
        nb_steps = self.runner_config.nb_steps
        return min(by_epochs, nb_steps) if nb_steps else by_epochs

    def _save_seed_checkpoint(
        self, state: dict[str, Any] | None, fold: int, seed: int
    ) -> None:
        """Write `checkpoints/fold<fold>_seed<seed>.pt`, under
        `save_checkpoint`.

        Trainable tensors only (`trainable_state_dict`): load with
        `strict=False` onto a fresh model of the same config, the frozen
        encoder coming from the HF cache. *state* is
        `EarlyStopper.best_state`, the model every test metric is computed
        from; when nothing was selected it is None, and the live, last-epoch
        weights are saved. The full `model.pt` at the run root is written
        apart (`_full_state`).
        """
        if not self.runner_config.save_checkpoint:
            return
        # A state_dict of CPU clones is already what EarlyStopper keeps, so
        # the common path needs no device round-trip.
        source = state if state is not None else self.model.state_dict()
        try:
            self.logger.save_checkpoint(
                trainable_state_dict(source, self.model),
                filename=f"checkpoints/fold{fold}_seed{seed}.pt",
            )
        except Exception as e:
            # As for the prediction writes: a checkpoint is valuable, the
            # run's metrics more so.
            logger.warning(
                f"Could not save checkpoint for fold={fold}, seed={seed}: "
                f"{e!r}."
            )

    def _prediction_captures(self, split: str) -> list[dict] | None:
        """One `save_predictions` kwargs dict per kept model, or None for no
        capture: switched off, or no (fold, seed) labels, without which a
        table cannot be joined and is not worth its bytes.
        """
        if not self.runner_config.store_predictions:
            return None
        labels = self._model_labels
        if not labels:
            return None
        return [
            {"split": split, "fold": label["fold"], "seed": label["seed"]}
            for label in labels
        ]

    def _store_train_val_predictions(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader | None,
        state: dict[str, Any] | None,
        fold: int,
        seed: int,
    ) -> None:
        """Write this (fold, seed)'s train and val prediction tables.

        One extra pass per split in eval mode, without augmentation, at the
        selected weights (*state*; without one, the live last-epoch
        weights): ~1.25 epoch-equivalents, ~3% of a 40-epoch seed. Not the
        last training epoch's outputs, which under an `nb_steps` budget
        cover a shuffle-dependent subset of the train split (`train_epoch`
        returns mid-epoch) and are train-mode, augmented predictions, the
        wrong ones for the train/test-gap and memorisation questions the
        tables answer.

        A calibrating task's thresholds are first refitted on val for the
        selected weights, as before a test block (`_evaluate_seeds`), so the
        val table reproduces the selected epoch's val score and both tables
        sit at the thresholds in `task_metadata["calibration"]`. Train is
        skipped without `store_train_predictions`, both
        without `store_predictions`; a failed write is a warning.
        """
        if not self.runner_config.store_predictions:
            return
        if not self.runner_config.store_train_predictions:
            splits = [("val", val_loader)]
        else:
            splits = [("train", train_loader), ("val", val_loader)]

        if state is not None:
            # Safe to change the live model: the next model's
            # `_reset_task_model_optimizer` or the next evaluation block's
            # load replaces it.
            self._load_trained_state(state)
            # The task holds the thresholds of training's last val pass;
            # refit them to these weights (a no-op without `calibrate`).
            # Without a selected state the live weights are that pass's,
            # already fitted.
            self._calibrate_task(val_loader)

        for split, loader in splits:
            if loader is None:
                continue
            try:
                self._evaluate(
                    loader=loader,
                    split=split,
                    log_phase=None,
                    log_epoch=0,
                    capture={"split": split, "fold": fold, "seed": seed},
                    augmentations=False,
                )
            except Exception as e:
                logger.warning(
                    f"Could not store {split} predictions for fold={fold}, "
                    f"seed={seed}: {e!r}."
                )

    def _task_metadata(self) -> dict:
        """The task vocabulary a stored prediction column needs: the task's
        class name and whichever of `idx_to_label`, `label_to_idx`,
        `class_names` and `nb_classes` it exposes.

        `preds=3` in a mihic table means nothing without `idx_to_label[3]
        == "Stroma"`, built at runtime from the split's own label alphabet
        (`LabelsStatsComputer` -> `TileClassificationTask.setup`) and not
        recoverable from the config; a dense task's `class_names` name its
        `tp_0`/`fp_1`/... count columns.
        """
        metadata: dict = {"task": type(self.task).__name__}
        for attribute in (
            "idx_to_label",
            "label_to_idx",
            "class_names",
            "nb_classes",
        ):
            value = getattr(self.task, attribute, None)
            if value is None:
                continue
            metadata[attribute] = (
                list(value) if isinstance(value, tuple) else value
            )
        return metadata

    # --------------------------------------------------------------------------
    # K-fold
    # --------------------------------------------------------------------------

    def _run_kfold(self):
        """Search, train and score a k-fold (or nested k-fold) run.

        Per group of folds (`_fold_groups`): the lr search over every fold
        of the group (`_search_lr`), then `n_models_per_split` seeded models
        per fold (`_train_seeded_models`). `_score_kfold` then scores every
        kept model (folds x seeds) on each test block and writes the result.

        Nested folds (`dataset.outer_folds`, `NestedKFoldSplitter`): every
        fold carries the test part of its outer fold, so the test set
        rotates too. A group is one outer fold, searched over its inner
        folds from the configured optimizer, and each model is scored on
        its outer fold's test part (`_evaluate_rotating_test_block`);
        external test sets are scored by every model. A group with no
        selected model is refused before the remaining groups train.
        """
        all_fold_metrics: list[dict] = []
        all_model_states: list[dict[str, Any]] = []

        nb_folds = self.dataset.nb_folds
        n_models = self.runner_config.n_models_per_split
        outer_folds = self.dataset.outer_folds

        # --- Snapshot the initial weights. ---
        self._setup_task_model_optimizer(split="train", fold=0)
        self._setup_transforms()
        self._check_fold_label_alphabets(nb_folds)
        # After task setup, as in `_run_single_split`.
        self.logger.log_run_metadata(self._task_metadata())
        if outer_folds is not None:
            self.logger.log_run_metadata({
                "nested_cv": {
                    "nb_outer_folds": len(set(outer_folds)),
                    "outer_fold_of_fold": list(outer_folds),
                }
            })

        # --- Fold loop: n_models_per_split seeded models per fold. ---
        # Each fold's val loader is kept so that at test time every model is
        # calibrated on its own fold's val split (fold 0's val sits in fold
        # 2's training set). Only for a task that calibrates: a kept loader
        # keeps its persistent workers, and no k-fold entry (all WSI tasks)
        # calibrates.
        calibrates = callable(getattr(self.task, "calibrate", None))
        fold_val_loaders: dict[int, DataLoader | None] = {}
        # What every outer fold's lr search starts from (see below).
        configured_optimizer = (
            self.optimizer_config if self.hp_search_config is not None else None
        )
        for group in self._fold_groups(nb_folds, outer_folds):
            outer = None if outer_folds is None else outer_folds[group[0]]
            if self.hp_search_config is not None:
                if outer is not None and configured_optimizer is not None:
                    # Nothing an outer fold picks may depend on another
                    # one, whose train/val holds this one's test samples:
                    # the search starts from the configured optimizer and
                    # runs with the task set up on this group's own split.
                    self.optimizer_config = configured_optimizer
                    self._setup_task_model_optimizer(
                        split="train", fold=group[0], reset_weights=True
                    )
                # `_apply_hp_search_results` replaces `self.optimizer_config`,
                # so every fold of the group trains at the winning lr.
                self._search_lr(folds=group, outer_fold=outer)

            group_selected = 0
            for fold in group:
                logger.info(
                    f"\n===== Fold {fold} ====="
                    if outer is None
                    else f"\n===== Fold {fold} (outer fold {outer}) ====="
                )

                train_loader = self._dataloader(split="train", fold=fold)
                val_loader = self._dataloader(split="val", fold=fold)
                fold_val_loaders[fold] = val_loader if calibrates else None

                fold_val_metrics, fold_model_states, _ = (
                    self._train_seeded_models(
                        train_loader=train_loader,
                        val_loader=val_loader,
                        n_models=n_models,
                        fold=fold,
                        log_extra={"fold": fold},
                        outer_fold=outer,
                    )
                )
                all_fold_metrics.extend(fold_val_metrics)
                all_model_states.extend(fold_model_states)
                group_selected += len(fold_model_states)
            if not group_selected:
                # Refused, not scored: with no model there
                # is no test metric, and on nested folds one empty outer fold
                # would silently drop its test fold from the rotating
                # aggregate, which would then cover part of the cohort.
                # Raised here, before the remaining outer folds spend their
                # budget on a run that cannot be reported.
                if outer is not None:
                    where = f"outer fold {outer} (folds {group})"
                    consequence = (
                        "its test fold would be missing from the test "
                        "aggregate, so no test number is written"
                    )
                else:
                    where = "any fold"
                    consequence = "there is no model to score on test"
                raise RuntimeError(
                    f"No model of {where} has a selected epoch (no val split "
                    "to select on, or val "
                    f"{self.runner_config.monitor_metric} NaN at every "
                    f"epoch; see the per-model warnings above): {consequence}."
                )
        # The last fold's loaders would otherwise live through every test
        # block with their workers.
        train_loader = val_loader = None
        return self._score_kfold(
            all_fold_metrics, all_model_states, fold_val_loaders
        )

    def _score_kfold(
        self,
        all_fold_metrics: list[dict],
        all_model_states: list[dict[str, Any]],
        fold_val_loaders: dict[int, DataLoader | None],
    ) -> dict:
        """Score every kept model of a k-fold run and write the result.

        The second half of `_run_kfold`, shared with the staged run's score
        stage, which loads the models the train stages wrote. Every list is
        in `_model_labels` order, fold by fold.
        """
        outer_folds = self.dataset.outer_folds

        # --- Aggregate per-model val metrics (CV variance estimate). ---
        # `val_`-prefixed: `leaderboard/ranking.py` reads every unprefixed
        # key as a test-time metric. Each fold is scored on its own val
        # fold, so the interval is over the (outer-)fold means, as on the
        # test blocks.
        final = {
            f"val_{k}": v
            for k, v in self._aggregate_over_units(
                all_fold_metrics, shared_eval_set=False
            ).items()
        }
        # ...and the per-(fold, seed) values behind it, the only place the
        # fold-to-fold spread survives.
        self._record_metric_samples(scope="val", entries=all_fold_metrics)

        # `model.pt` at the run root: the first kept model's full state
        # dict, as on a single split; every (fold, seed) also has its
        # trainable-only file under `checkpoints/`.
        if self.runner_config.save_checkpoint and all_model_states:
            self.logger.save_checkpoint(self._full_state(all_model_states[0]))

        # One val loader per trained model, parallel to `all_model_states`
        # (its fold is what `_model_labels` records). None when the labels
        # are not in lockstep, which only a stubbed `_train_seeded_models`
        # produces; the task then scores at its configured threshold.
        per_model_val_loaders = (
            [
                fold_val_loaders.get(label["fold"])
                for label in self._model_labels
            ]
            if len(self._model_labels) == len(all_model_states)
            else None
        )

        # --- Multi-seed inference on the test set: the fixed one, or on
        #     nested folds each model's own outer fold's. ---
        if "test" in self.dataset.available_splits and all_model_states:
            final.update(
                self._evaluate_rotating_test_block(
                    model_states=all_model_states,
                    split="test",
                    prefix="test_",
                    val_loaders=per_model_val_loaders,
                )
                if outer_folds is not None
                else self._evaluate_multi_seed_block(
                    model_states=all_model_states,
                    loader=self._dataloader(split="test"),
                    split="test",
                    prefix="test_",
                    val_loaders=per_model_val_loaders,
                    captures=self._prediction_captures("test"),
                )
            )

        # --- Multi-seed inference on external test datasets, if any. ---
        # Guarded on `all_model_states` like the other two blocks,
        # although the fold loop already refuses a run without a selected
        # model.
        external_test_keys = (
            self.dataset.external_test_keys
            if isinstance(self.dataset, CrossDatasetBenchmarkDataset)
            and all_model_states
            else []
        )
        for key in external_test_keys:
            split_name = f"test_{key}"
            final.update(
                self._evaluate_multi_seed_block(
                    model_states=all_model_states,
                    loader=self._dataloader(split=split_name),
                    split=split_name,
                    prefix=f"{split_name}_",
                    val_loaders=per_model_val_loaders,
                    captures=self._prediction_captures(split_name),
                )
            )

        # --- Multi-seed inference on the primary dataset's own internal
        #     test split (only present when wrapped in
        #     CrossDatasetBenchmarkDataset); per outer fold when nested. ---
        if (
            "internal_test" in self.dataset.available_splits
            and all_model_states
        ):
            final.update(
                self._evaluate_rotating_test_block(
                    model_states=all_model_states,
                    split="internal_test",
                    prefix="internal_test_",
                    val_loaders=per_model_val_loaders,
                )
                if outer_folds is not None
                else self._evaluate_multi_seed_block(
                    model_states=all_model_states,
                    loader=self._dataloader(split="internal_test"),
                    split="internal_test",
                    prefix="internal_test_",
                    val_loaders=per_model_val_loaders,
                    captures=self._prediction_captures("internal_test"),
                )
            )

        self.logger.log_final_results(final)
        self.logger.close()

        return final

    # --------------------------------------------------------------------------
    # K-fold split over several jobs
    # --------------------------------------------------------------------------

    def _run_staged(self) -> dict:
        """Run the stage `self.staged` names (`StagedRun`).

        Set up as `_run_kfold` sets up, so the search trials and the models
        start from the same task, transforms and label map; only the score
        stage returns (and writes) a result. Refuses a nested or
        single-split dataset, a fold past the last, and a search stage
        without an hp_search config.
        """
        staged = self.staged
        assert staged is not None
        if not self.dataset.is_kfold or self.dataset.outer_folds is not None:
            raise ValueError(
                "A staged run splits a plain k-fold run by fold; this dataset "
                "is "
                + (
                    "nested (each outer fold searches on its own)."
                    if self.dataset.is_kfold
                    else "a single split."
                )
            )
        nb_folds = self.dataset.nb_folds
        assert nb_folds is not None  # a k-fold dataset
        if staged.fold is not None and staged.fold >= nb_folds:
            raise ValueError(
                f"Fold {staged.fold} does not exist: this dataset has "
                f"{nb_folds} folds (0-{nb_folds - 1})."
            )
        if staged.stage == "search" and self.hp_search_config is None:
            raise ValueError(
                "The search stage needs an hp_search config; this pair has "
                "none, so submit its train stages directly."
            )
        stage_dir = Path(staged.stage_dir)
        stage_dir.mkdir(parents=True, exist_ok=True)

        self._setup_task_model_optimizer(split="train", fold=0)
        self._setup_transforms()
        self._check_fold_label_alphabets(nb_folds)
        self.logger.log_run_metadata(self._task_metadata())
        self.logger.log_run_metadata({
            "staged_run": {
                "stage": staged.stage,
                "fold": staged.fold,
                "nb_folds": nb_folds,
                "stage_dir": str(stage_dir),
            }
        })

        if staged.stage == "score":
            self._apply_staged_search(stage_dir, nb_folds)
            return self._stage_score(stage_dir, nb_folds)
        # `StagedRun` gives the search and train stages a fold.
        assert staged.fold is not None
        if staged.stage == "search":
            self._stage_search(stage_dir, staged.fold)
        else:
            self._apply_staged_search(stage_dir, nb_folds)
            self._stage_train(stage_dir, staged.fold)
        self.logger.close()
        return {}

    def _stage_search(self, stage_dir: Path, fold: int) -> None:
        """One fold's lr-search trials, as `_search_lr` runs them per fold."""
        train_loader = self._dataloader(split="train", fold=fold)
        val_loader = self._dataloader(split="val", fold=fold)
        if val_loader is None:
            # `_search_lr` skips the whole search then; a staged run is
            # submitted for its search, so it stops instead.
            raise ValueError(f"Fold {fold} has no val split to search on.")
        trials = self._run_search_trials(train_loader, val_loader, fold=fold)
        record = {
            "fold": fold,
            "trials": trials,
            "budget": {
                "fold": fold,
                "effective_search_steps": self._effective_search_steps,
                "search_warmup_steps": self._search_warmup_steps,
                "search_early_stopping_patience": self._search_patience,
            },
        }
        _write_atomic(
            stage_dir / f"search_fold{fold}.json",
            lambda path: path.write_text(
                json.dumps(record, indent=2, default=_json_value)
            ),
        )
        logger.info(f"Search of fold {fold} written to {stage_dir}.")

    def _apply_staged_search(self, stage_dir: Path, nb_folds: int) -> None:
        """Apply the grid point `_search_lr` selects, from every fold's
        search stage.

        Refuses part of the folds (a mean over a subset is another selection
        rule than the one every other pair ran under) and stages that ran
        different grids.
        """
        if self.hp_search_config is None:
            return
        records = self._read_stage_files(
            stage_dir, "search_fold{}.json", nb_folds
        )
        grids = [
            [(t["lr"], t["weight_decay"]) for t in record["trials"]]
            for record in records
        ]
        if any(grid != grids[0] for grid in grids):
            raise ValueError(
                f"The search stages in {stage_dir} ran different grids: "
                f"{grids}."
            )
        self._hp_search_trials = self._mean_over_folds([
            (record["fold"], record["trials"]) for record in records
        ])
        best_hps = self._select_searched_hps(self._hp_search_trials)
        self._apply_hp_search_results(best_hps)
        self._log_hp_search(
            best_hps, budgets=[record["budget"] for record in records]
        )

    def _stage_train(self, stage_dir: Path, fold: int) -> None:
        """One fold's seeded models, as `_run_kfold`'s fold loop trains them."""
        logger.info(f"\n===== Fold {fold} =====")
        train_loader = self._dataloader(split="train", fold=fold)
        val_loader = self._dataloader(split="val", fold=fold)
        val_metrics, model_states, _ = self._train_seeded_models(
            train_loader=train_loader,
            val_loader=val_loader,
            n_models=self.runner_config.n_models_per_split,
            fold=fold,
            log_extra={"fold": fold},
        )
        # The states first: the json is what marks the fold as done.
        _write_atomic(
            stage_dir / f"train_fold{fold}.pt",
            lambda path: torch.save({"model_states": model_states}, path),
        )
        record = {
            "fold": fold,
            "val_metrics": val_metrics,
            "labels": self._model_labels,
            "selected_epochs": self._selected_epochs,
        }
        _write_atomic(
            stage_dir / f"train_fold{fold}.json",
            lambda path: path.write_text(
                json.dumps(record, indent=2, default=_json_value)
            ),
        )
        logger.info(f"Models of fold {fold} written to {stage_dir}.")

    def _stage_score(self, stage_dir: Path, nb_folds: int) -> dict:
        """Every fold's models, loaded back and scored by `_score_kfold`."""
        records = self._read_stage_files(
            stage_dir, "train_fold{}.json", nb_folds
        )
        all_fold_metrics: list[dict] = []
        all_model_states: list[dict[str, Any]] = []
        self._model_labels = []
        self._selected_epochs = []
        for record in records:
            fold = record["fold"]
            states = torch.load(
                stage_dir / f"train_fold{fold}.pt",
                map_location="cpu",
                weights_only=True,
            )["model_states"]
            if len(states) != len(record["labels"]):
                raise ValueError(
                    f"train_fold{fold}.pt holds {len(states)} models but its "
                    f"json labels {len(record['labels'])}."
                )
            all_fold_metrics.extend(record["val_metrics"])
            all_model_states.extend(states)
            self._model_labels.extend(record["labels"])
            self._selected_epochs.extend(record["selected_epochs"])
        self.logger.log_run_metadata({
            "selected_epochs": list(self._selected_epochs)
        })
        if not all_model_states:
            # `_run_kfold`'s refusal for plain k-fold.
            raise RuntimeError(
                "No model of any fold has a selected epoch (no val split to "
                "select on, or val "
                f"{self.runner_config.monitor_metric} NaN at every epoch; see "
                "the train stages' warnings): there is no model to score on "
                "test."
            )
        # Training moves the model to the device (`_reset_task_model_optimizer`)
        # and an unsplit run scores right after; this job trained nothing,
        # so the head built at setup is still on the CPU.
        self.model = self.model.to(self.device)
        calibrates = callable(getattr(self.task, "calibrate", None))
        fold_val_loaders = {
            fold: self._dataloader(split="val", fold=fold)
            if calibrates
            else None
            for fold in range(nb_folds)
        }
        return self._score_kfold(
            all_fold_metrics, all_model_states, fold_val_loaders
        )

    @staticmethod
    def _read_stage_files(
        stage_dir: Path, pattern: str, nb_folds: int
    ) -> list[dict]:
        """Every fold's stage record, in fold order; refuses a missing one."""
        paths = [stage_dir / pattern.format(fold) for fold in range(nb_folds)]
        missing = [path.name for path in paths if not path.exists()]
        if missing:
            raise FileNotFoundError(
                f"{stage_dir} lacks {', '.join(missing)}: every fold's stage "
                "must finish before the next stage runs."
            )
        return [json.loads(path.read_text()) for path in paths]

    def _check_fold_label_alphabets(self, nb_folds: int) -> None:
        """Refuse folds whose training splits do not hold the same classes.

        The label encoder is built once, from fold 0's training split
        (`_setup_transforms` after the fold-0 task setup), while each fold's
        task setup derives its label indices and class weights from its own
        training split (`LabelsStatsComputer`, sorted labels): a fold with
        another class set would be trained and scored under another fold's
        encoding, with class weights for the wrong classes. No fold of the
        benchmark has one; this keeps it so. Tasks without class
        statistics (regression, survival, the dense tasks) pass.
        """
        reference: list | int | None = None
        for fold in range(nb_folds):
            stats = self.dataset.get_stats(
                stats_computer=self.task.stats_computer,
                split="train",
                fold=fold,
            )
            if not isinstance(stats, LabelStats):
                return
            # The sorted distinct label values, string or numeric: compared
            # by count alone, folds on {0, 1, 2} and {1, 2, 3} would pass.
            # A LabelStats built without the values falls
            # back to `idx_to_label`, then to the class count.
            alphabet: list | int
            if stats.label_values is not None:
                alphabet = list(stats.label_values)
            elif stats.idx_to_label is not None:
                alphabet = list(stats.idx_to_label)
            else:
                alphabet = stats.nb_classes
            if reference is None:
                reference = alphabet
            elif alphabet != reference:
                raise ValueError(
                    f"Fold {fold}'s training split has classes {alphabet}, "
                    f"fold 0's has {reference}. The label encoder is built "
                    "once from fold 0's training split, so this fold would "
                    "be trained and scored under the wrong label indices "
                    "and class weights. Every fold's training split must "
                    "hold every class: re-split the cohort."
                )

    @staticmethod
    def _fold_groups(
        nb_folds: int, outer_folds: Sequence[int] | None
    ) -> list[list[int]]:
        """The folds that share one lr search, in training order.

        One group of every fold on plain k-fold, one group per outer fold
        on nested folds. The search runs on every fold of its group.
        """
        if outer_folds is None:
            return [list(range(nb_folds))]
        groups: dict[int, list[int]] = {}
        for fold, outer in enumerate(outer_folds):
            groups.setdefault(outer, []).append(fold)
        return list(groups.values())

    def _search_lr(self, folds: Sequence[int], outer_fold: int | None) -> None:
        """Run the lr search on every fold of *folds* and apply what it
        selects.

        Every trial runs on every fold, and every search trial on a fold
        reuses that fold's first final model's seed (`_run_search_trials`).
        The grid point with the best mean best-epoch validation score over
        the folds is selected (`_mean_over_folds`, `_select_searched_hps`),
        and every fold of the group trains at it. Staged
        and ordinary execution use the same selection
        (`_apply_staged_search`). The folds are one outer fold's inner folds
        on nested folds, and every fold on plain k-fold, whose test set lies
        outside all of them. A fold without a val split skips the whole
        search, with a warning.
        """
        per_fold: list[tuple[int, list[dict[str, Any]]]] = []
        budgets: list[dict[str, Any]] = []
        for fold in folds:
            # One fold's loaders at a time: with persistent workers, holding
            # every fold's would keep all of their worker processes alive.
            train_loader = self._dataloader(split="train", fold=fold)
            val_loader = self._dataloader(split="val", fold=fold)
            if val_loader is None:
                logger.warning(
                    f"hp_search is set but fold {fold} has no val split; "
                    "skipping HP search."
                )
                return
            per_fold.append((
                fold,
                self._run_search_trials(train_loader, val_loader, fold=fold),
            ))
            budgets.append({
                "fold": fold,
                "effective_search_steps": self._effective_search_steps,
                "search_warmup_steps": self._search_warmup_steps,
                "search_early_stopping_patience": self._search_patience,
            })
        self._hp_search_trials = self._mean_over_folds(per_fold)
        best_hps = self._select_searched_hps(self._hp_search_trials)
        self._apply_hp_search_results(best_hps)
        self._log_hp_search(best_hps, outer_fold=outer_fold, budgets=budgets)

    def _mean_over_folds(
        self, per_fold: list[tuple[int, list[dict[str, Any]]]]
    ) -> list[dict[str, Any]]:
        """One record per grid point, in grid order: its `lr`,
        `weight_decay`, the mean over the folds of its best-epoch
        `val_<monitor_metric>`, and each fold's score, best epoch and steps
        under `per_fold`.

        A grid point that scored NaN on any fold (no finite epoch there) has
        a NaN mean and ranks last; averaging its finite folds alone would
        rank it on the folds it happened to survive.
        """
        key = f"val_{self.runner_config.monitor_metric}"
        records: list[dict[str, Any]] = []
        for index, trial in enumerate(per_fold[0][1]):
            scores = [
                {
                    "fold": fold,
                    key: trials[index][key],
                    "best_epoch": trials[index]["best_epoch"],
                    "steps": trials[index]["steps"],
                }
                for fold, trials in per_fold
            ]
            records.append({
                "lr": trial["lr"],
                "weight_decay": trial["weight_decay"],
                key: float(np.mean([score[key] for score in scores])),
                "per_fold": scores,
            })
        return records

    # --------------------------------------------------------------------------
    # Core training loop (shared by single-split, k-fold, hp search retrain)
    # --------------------------------------------------------------------------

    def _train_loop(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader | None,
        optimizer: Optimizer,
        scheduler: LRScheduler | None,
        max_steps: int,
        log_phase_train: str | None = "train",
        log_phase_val: str | None = "val",
        log_extra: dict | None = None,
        track_best_state: bool = True,
        patience: int | None | Literal["config"] = "config",
        desc: str = "Training",
    ) -> TrainLoopResult:
        """The train/val epoch loop, with early stopping and selection on the
        monitored val metric.

        Stops at `max_epochs`, at *max_steps* (a step budget across epochs)
        or after *patience* epochs without improvement ("config" takes
        `runner_config.early_stopping_patience`, the lr search passes its
        scaled one, None never stops early). With a val loader, each epoch
        calibrates the task's thresholds on val, scores val and hands
        `monitor_metric` to `EarlyStopper`, which keeps the best epoch
        under `monitor_mode`, its metrics and, with *track_best_state*, its
        trainable tensors: early stopping and the epoch a model is restored
        to follow this validation criterion (default the val loss), not
        necessarily the metric the board reports. A None *log_phase_train*
        or *log_phase_val* skips that phase's epoch logs; *log_extra* (the
        fold and seed) goes with each.
        """
        accumulator = OutputAccumulator()
        log_extra = log_extra or {}

        if isinstance(patience, str):
            patience = self.runner_config.early_stopping_patience
        stopper = EarlyStopper(
            mode=self.runner_config.monitor_mode,
            patience=patience,
            track_state=track_best_state,
        )

        metric = self.runner_config.monitor_metric
        step = 0
        epoch = 0
        last_train_metrics: dict = {}

        epoch_bar = tqdm(range(self.runner_config.max_epochs), desc=desc)
        for epoch in epoch_bar:
            # A budget that lands exactly on an epoch boundary leaves nothing
            # for this epoch to train on: train_epoch would reset the
            # accumulator, exhaust the budget on its first batch and compute
            # metrics over zero samples.
            if max_steps is not None and step >= max_steps:
                logger.info(f"Budget exhausted at epoch {epoch}.")
                break

            # ---- TRAIN ----
            accumulator.reset()
            self._setup_augmentations_transform(split="train", epoch=epoch)
            # The sampler mixes `epoch` into its seed only if told the
            # epoch; a RandomSampler-backed loader reshuffles by itself.
            if isinstance(train_loader.sampler, PatientGroupSampler):
                train_loader.sampler.set_epoch(epoch)

            train_metrics, step, exhausted = train_epoch(
                dataloader=train_loader,
                model=self.model,
                task=self.task,
                optimizer=optimizer,
                accumulator=accumulator,
                device=self.device,
                max_steps=max_steps,
                current_step=step,
                scheduler=scheduler,
                verbose=self.runner_config.verbose,
            )
            last_train_metrics = train_metrics

            if log_phase_train is not None:
                self.logger.log_epoch(
                    phase=log_phase_train,
                    epoch=epoch,
                    metrics=train_metrics,
                    **log_extra,
                )

            # ---- VAL ----
            val_metrics: dict | None = None
            if val_loader is not None:
                # This epoch's thresholds fitted on val first, so the
                # monitored score is the one the deployed procedure gets:
                # selecting at the configured threshold while test scores at
                # the calibrated one picks the epoch at the wrong operating
                # point. A no-op without `calibrate`.
                self._calibrate_task(val_loader)
                val_metrics = self._evaluate(
                    loader=val_loader,
                    split="val",
                    log_phase=log_phase_val,
                    log_epoch=epoch,
                    log_extra=log_extra,
                )
                stopper.update(
                    score=val_metrics[metric],
                    model=self.model,
                    metrics=val_metrics,
                    epoch=epoch,
                )
                epoch_bar.set_postfix({
                    f"val_{metric}": f"{val_metrics[metric]:.4f}"
                })
                if stopper.should_stop():
                    logger.info(f"Early stopping at epoch {epoch}.")
                    break
            else:
                epoch_bar.set_postfix({
                    f"train_{metric}": f"{train_metrics[metric]:.4f}"
                })

            if exhausted:
                logger.info(f"Budget exhausted at epoch {epoch}.")
                break

        return TrainLoopResult(
            last_train_metrics=last_train_metrics,
            best_val_metrics=stopper.best_metrics,
            best_state=stopper.best_state,
            best_score=stopper.best_score,
            last_epoch=epoch,
            best_epoch=stopper.best_epoch,
            steps=step,
        )

    def _calibrate_task(self, val_loader) -> dict | None:
        """Fit the task's decision thresholds on val; what its `calibrate`
        returned (the thresholds), or None when there is nothing to fit.

        Calibration is per model and on validation: a task exposing
        `calibrate` has its decision thresholds refitted on the val split
        for the model at hand instead of taken from the config
        (`PointDetectionTask` fits one per class, since a rare class's
        heatmap peaks can sit lower than a common one's). Called on the live
        model before every val scoring in `_train_loop`, in final training
        and in every lr-search trial (so selection sees calibrated scores),
        and on each selected model before a test block (`_evaluate_seeds`).
        Always on val, never on a test split.
        """
        calibrate = getattr(self.task, "calibrate", None)
        if calibrate is None or val_loader is None:
            return None
        # Clear the training augmentation first, as `_evaluate` does: in
        # `_train_loop` this runs straight after `train_epoch`, with the
        # augmentation still on the dataset the val view shares, and a
        # persistent-worker val loader first iterated here would keep that
        # augmented copy for every later val pass.
        self._setup_augmentations_transform(split="eval")
        # Under `no_grad`: calibration only reads predictions and runs every
        # epoch; with autograd each val batch would build a graph through
        # the trainable adapter and head (~0.6 GiB peak per pass, over
        # 2 GiB on a patch-8 backbone, against ~19 MiB without).
        with torch.no_grad():
            return calibrate(self.model, val_loader, self.device)

    def _evaluate(
        self,
        loader: DataLoader,
        split: str,
        log_phase: str | None,
        log_epoch: int,
        log_extra: dict | None = None,
        capture: dict | None = None,
        augmentations: bool = True,
    ) -> dict:
        """Score *loader* once; its metrics, logged under *log_phase* at
        *log_epoch* unless *log_phase* is None.

        *capture*, when given, keeps the pass's per-sample tensors and
        writes them as one table: it is `BenchmarkLogger.save_predictions`'
        kwargs, `split` plus whichever of `fold` and `seed` the
        caller knows; without it the tensors are dropped once the metrics
        are computed. *augmentations* False keeps the train split
        unaugmented under its "train" label, for
        `_store_train_val_predictions`.
        """
        accumulator = OutputAccumulator(retain_per_sample=capture is not None)
        accumulator.reset()
        # "eval" is simply not "train", which is the only value
        # `_setup_augmentations_transform` treats specially.
        self._setup_augmentations_transform(
            split=split if augmentations else "eval"
        )

        metrics = eval(
            dataloader=loader,
            model=self.model,
            task=self.task,
            accumulator=accumulator,
            device=self.device,
        )
        if capture is not None and accumulator.per_sample is not None:
            self._write_predictions(
                tensors=accumulator.per_sample,
                sample_ids=accumulator.sample_ids,
                **capture,
            )
        if log_phase is not None:
            self.logger.log_epoch(
                phase=log_phase,
                epoch=log_epoch,
                metrics=metrics,
                **(log_extra or {}),
            )
        return metrics

    def _write_predictions(
        self, tensors: dict, sample_ids: list[str], **kwargs
    ) -> None:
        """Hand one pass's per-sample tensors to the logger, minus
        `prediction_exclude_keys`: a budget decision of the benchmark, not a
        property of the file format, so applied here.
        """
        excluded = set(self.runner_config.prediction_exclude_keys or [])
        if excluded:
            tensors = {k: v for k, v in tensors.items() if k not in excluded}
        self.logger.save_predictions(
            tensors=tensors, sample_ids=sample_ids, **kwargs
        )

    def _evaluate_seeds(
        self,
        model_states: list[dict[str, Any]],
        loader: DataLoader,
        split: str,
        val_loader: DataLoader | None = None,
        captures: list[dict] | None = None,
        val_loaders: Sequence[DataLoader | None] | None = None,
        indices: Sequence[int] | None = None,
    ) -> list[dict]:
        """Score each kept model on *loader*; one metrics dict per model, in
        *model_states* order.

        Every task takes this path: each model's own metric, aggregated
        afterwards, never an ensemble of the models' probabilities. Each
        model is scored under what it was trained and selected
        under: on k-fold, the task set up on its own fold's training split
        (class weights, `pos_weight`), and always its own
        thresholds, calibrated on val before scoring, since a threshold is
        a property of that model's heatmap amplitudes. The val loader is the
        model's entry in *val_loaders* (k-fold, its own fold's), else
        *val_loader*; None scores at the configured threshold. Never
        *loader*, the test split. *captures* (`_prediction_captures`) is
        parallel to *model_states*; *indices* gives each model's position in
        `_model_labels` when *model_states* is a subset (one outer fold's),
        by default its position in *model_states*.
        """
        if val_loaders is None:
            per_model_val: list[DataLoader | None] = [val_loader] * len(
                model_states
            )
        else:
            per_model_val = list(val_loaders)
            if len(per_model_val) != len(model_states):
                raise ValueError(
                    f"Got {len(per_model_val)} validation loaders for "
                    f"{len(model_states)} models."
                )

        metrics_list = []
        set_up_fold: int | None = None
        for index, state in enumerate(model_states):
            # The task set up as this model was trained: on k-fold, its own
            # fold's training statistics, not those of the last fold the
            # loop set up. Models come grouped by fold, so
            # this sets up once per fold.
            fold = self._kfold_of_model(
                index if indices is None else indices[index],
                n_models=len(model_states) if indices is None else None,
            )
            if fold is not None and fold != set_up_fold:
                self._setup_task(split="train", fold=fold)
                set_up_fold = fold
            self._load_trained_state(state)
            # Before evaluating: this model's own decision threshold, fitted
            # on val. Never on `loader` -- that is the test split.
            report = self._calibrate_task(per_model_val[index])
            if report:
                self._record_calibration(
                    split=split,
                    index=index if indices is None else indices[index],
                    report=report,
                )
            metrics_list.append(
                self._evaluate(
                    loader=loader,
                    split=split,
                    log_phase=None,
                    log_epoch=0,
                    capture=self._capture_at(captures, index),
                )
            )
        return metrics_list

    def _kfold_of_model(
        self, index: int, n_models: int | None = None
    ) -> int | None:
        """The training fold of model *index* (its position in
        `_model_labels`) on a k-fold dataset, else None.

        None too when the labels cannot be trusted to name it: fewer of them
        than *index* needs, or, given *n_models* (the whole run's models),
        not exactly one per model; only a stubbed `_train_seeded_models`
        produces either.
        """
        labels = self._model_labels
        if n_models is not None and len(labels) != n_models:
            return None
        if index >= len(labels) or not self.dataset.is_kfold:
            return None
        return labels[index].get("fold")

    @staticmethod
    def _capture_at(captures: list[dict] | None, index: int) -> dict | None:
        """The capture kwargs of model *index*, or None.

        A length mismatch means no capture, not an error: *captures* comes
        from `_model_labels`, and if the two drift the honest outcome is an
        unstored table, not one labelled with the wrong seed.
        """
        if captures is None or index >= len(captures):
            return None
        return captures[index]

    def _evaluate_multi_seed_block(
        self,
        model_states: list[dict[str, Any]],
        loader: DataLoader,
        split: str,
        prefix: str,
        val_loader: DataLoader | None = None,
        captures: list[dict] | None = None,
        val_loaders: Sequence[DataLoader | None] | None = None,
    ) -> dict:
        """Score several kept models on one test block; the block's keys,
        under *prefix* ("", "test_", "test_<key>_", "internal_test_").

        Each model is scored on its own (`_evaluate_seeds`, which takes
        *val_loader* or *val_loaders* for calibration and *captures*). For
        every metric `k` the block then writes:

        - `k`, the value a leaderboard reads: the mean over models, the
          mean over seeds on a single split. On a k-fold (nested) run with a
          fold short of a model it is the mean of the fold (outer-fold)
          means instead, the estimator the interval is for
          (`_unit_level_means`); with every fold complete
          the two coincide.
        - `k_seed_mean`, `k_seed_std` (ddof=1) and `k_seed_n` over all
          models; "seed" spans folds x seeds on k-fold.
        - `k_seed_ci95`, the half-width of a Student-t 95% interval, with
          `k_seed_ci95_unit`, `_ci95_n` and `_ci95_std` saying what it was
          taken over: the models on a single split, the fold (outer-fold)
          means on k-fold (nested) runs (`_fold_level_ci95`).

        Diagnostics (`is_diagnostic_key`) keep
        `_seed_mean`, `_std` and `_n` but get no interval, and a count of
        the evaluation set is written once, bare. *split* is also the
        block's log phase.
        """
        seed_metrics = self._evaluate_seeds(
            model_states=model_states,
            loader=loader,
            split=split,
            val_loader=val_loader,
            captures=captures,
            val_loaders=val_loaders,
        )
        return self._summarise_seed_block(
            seed_metrics=seed_metrics, split=split, prefix=prefix
        )

    def _evaluate_rotating_test_block(
        self,
        model_states: list[dict[str, Any]],
        split: str,
        prefix: str,
        val_loaders: Sequence[DataLoader | None] | None = None,
    ) -> dict:
        """Score each model on the test set it was held out from (nested
        folds); the block's keys, as `_evaluate_multi_seed_block` writes
        them.

        No test set is shared by every model on nested folds: a model of
        outer fold `o` is scored on `o`'s test part, which its training and
        validation data never covered. The interval is over the outer-fold
        means (`_fold_level_ci95`), and since the test set moves with the
        outer fold it covers test-set variation too (unit "outer_folds").
        *model_states* is parallel to `_model_labels`, every label naming
        an outer fold, or the block is refused; *split* is "test", or
        "internal_test" under a CrossDatasetBenchmarkDataset.
        """
        labels = self._model_labels
        if len(labels) != len(model_states) or any(
            "outer_fold" not in label for label in labels
        ):
            raise ValueError(
                f"{len(model_states)} models and {len(labels)} labels, not "
                "all with an outer fold: on nested folds a model can only be "
                "scored on the test fold it was held out from, and its label "
                "is what names it."
            )
        captures = self._prediction_captures(split)
        by_outer: dict[int, list[int]] = {}
        for index, label in enumerate(labels):
            by_outer.setdefault(label["outer_fold"], []).append(index)

        seed_metrics: list[dict] = [{} for _ in model_states]
        for indices in by_outer.values():
            # Any fold of the outer fold serves its test set. One loader at
            # a time, so no finished outer fold keeps its workers.
            loader = self._dataloader(
                split=split, fold=labels[indices[0]]["fold"]
            )
            scored = self._evaluate_seeds(
                model_states=[model_states[i] for i in indices],
                loader=loader,
                split=split,
                captures=(
                    None if captures is None else [captures[i] for i in indices]
                ),
                val_loaders=(
                    None
                    if val_loaders is None
                    else [val_loaders[i] for i in indices]
                ),
                indices=indices,
            )
            for index, metrics in zip(indices, scored, strict=True):
                seed_metrics[index] = metrics
            loader = None
        return self._summarise_seed_block(
            seed_metrics=seed_metrics,
            split=split,
            prefix=prefix,
            shared_eval_set=False,
        )

    def _summarise_seed_block(
        self,
        seed_metrics: list[dict],
        split: str,
        prefix: str,
        shared_eval_set: bool = True,
    ) -> dict:
        """Report one test block's per-model metrics, as
        `_evaluate_multi_seed_block` describes.

        *shared_eval_set* is False only for the rotating test block of
        nested folds, where each outer fold is scored on its own test fold;
        `_fold_level_ci95` says what that changes.
        """
        seed_agg = self._aggregate_over_units(
            seed_metrics, suffix="seed_", shared_eval_set=shared_eval_set
        )
        # A count of the evaluation set is written once, bare: its seed
        # spread is zero by construction.
        counts = self._eval_set_counts(seed_metrics, shared_eval_set)
        for key in counts:
            for stat in ("mean", "std", "n"):
                seed_agg.pop(f"{key}_seed_{stat}", None)
        bare_metrics = {
            k[: -len("_seed_mean")]: v
            for k, v in seed_agg.items()
            if k.endswith("_seed_mean")
        }
        # On k-fold and nested runs with a model dropped, the bare value is
        # the mean of the fold means, the estimator `_seed_ci95` is an
        # interval for; `_seed_mean`, `_std` and `_n` still describe all
        # models.
        bare_metrics.update(self._unit_level_means(seed_metrics))
        bare_metrics.update(counts)
        result: dict = {}
        result.update({f"{prefix}{k}": v for k, v in bare_metrics.items()})
        result.update({f"{prefix}{k}": v for k, v in seed_agg.items()})

        # The per-model values behind the aggregates, labelled by (fold,
        # seed) so a paired comparison lines two runs up by seed, not by
        # position (`_record_metric_samples`). The block is named once: its
        # prefix when it has one (`test_`, `test_her2match_`,
        # `internal_test_`), else its split; prefix plus split would name it
        # twice.
        self._record_metric_samples(
            scope=f"{prefix}seed" if prefix else f"{split}_seed",
            entries=seed_metrics,
        )

        self.logger.log_epoch(phase=split, epoch=0, metrics=bare_metrics)
        return result

    def _eval_set_counts(
        self, seed_metrics: list[dict], shared_eval_set: bool = True
    ) -> dict[str, float]:
        """The `EVAL_SET_COUNT_KEYS` of a test block, one value each.

        Every model of a block is scored on the same set, so a count of that
        set must agree across them; a disagreement means the models did not
        see the same samples, and is logged. Such a key, and one on a block
        whose models are scored on different sets (the rotating test block
        of nested folds, checked within each outer fold), is left to the
        per-model diagnostics' mean and std instead.
        """
        if not seed_metrics:
            return {}
        groups = [list(range(len(seed_metrics)))]
        if not shared_eval_set:
            groups = self._unit_groups(len(seed_metrics)) or groups
        counts: dict[str, float] = {}
        for key in seed_metrics[0]:
            if key not in EVAL_SET_COUNT_KEYS:
                continue
            disagree = []
            for group in groups:
                values = {repr(float(seed_metrics[i][key])) for i in group}
                if len(values) > 1:
                    disagree.append(sorted(values))
            if disagree:
                logger.warning(
                    f"{key} differs between models scored on the same set: "
                    f"{disagree}. It counts the evaluation set, so every "
                    "model should report the same value; written with its "
                    "seed mean and std instead."
                )
            elif shared_eval_set:
                counts[key] = float(seed_metrics[0][key])
        return counts

    def _aggregate_over_units(
        self,
        metrics_list: list[dict],
        suffix: str = "",
        shared_eval_set: bool = True,
    ) -> dict:
        """`_aggregate_metrics`, with the interval over the run's resampled
        unit.

        The rule every aggregate takes, validation and test alike: mean,
        std and n over all models; the interval over the
        fold (outer-fold) means on k-fold (nested) runs, over the models on
        a single split (`_fold_level_ci95`). One exception: on a validation
        aggregate (*suffix* "") whose folds hold unequal numbers of models,
        `_mean` is overwritten with the mean of the unit means
        (`_unit_level_means`), while `_std` and `_n` still
        describe all models. A unit is a model on a single split, a fold on
        k-fold, an outer fold on nested folds. One metrics dict per model
        in *metrics_list*, parallel to `_model_labels`. *suffix* is "seed_"
        on a test block and "" on a validation aggregate; *shared_eval_set*
        says whether every model was scored on the same samples.
        """
        aggregate = self._aggregate_metrics(metrics_list, suffix=suffix)
        aggregate.update(
            self._fold_level_ci95(
                metrics_list, suffix=suffix, shared_eval_set=shared_eval_set
            )
        )
        if not suffix:
            # A validation aggregate has no bare value: `{k}_mean` is the
            # value, so with a fold short of models it takes the mean of
            # the unit means, the estimator `{k}_ci95` is an interval for,
            # as the bare test value does. `_std` and `_n`
            # still describe every model; balanced folds are unchanged.
            aggregate.update({
                f"{key}_mean": value
                for key, value in self._unit_level_means(metrics_list).items()
            })
        return aggregate

    def _fold_level_ci95(
        self,
        seed_metrics: list[dict],
        suffix: str = "seed_",
        shared_eval_set: bool = True,
    ) -> dict[str, float | int | str]:
        """`{k}_{suffix}ci95` and its `_unit`, `_n` and `_std` over the unit
        means, for models from several folds; to update over
        `_aggregate_metrics`' seed-level ones.

        The seeds of one fold share its training split, so on k-fold their
        scores cluster by fold, and an interval counting every model as an
        independent draw is too narrow (0.67 to 0.76x the fold-level width
        on the committed adel, msk_lung_pdl1 and impress_her2_pcr results).
        Each unit contributes the mean of its models, and the interval has
        `n_units - 1` degrees of freedom; `_mean`, `_std` and `_n` still
        describe all models. The unit is the fold on plain k-fold and the
        outer fold on nested folds, whose inner folds share its test set and
        most of their training data.

        The key does not say what the interval measures, so beside every
        interval go `_ci95_unit`, `_ci95_n` (the number of units) and
        `_ci95_std` (the SD over the units), with `_ci95 = t(_ci95_n - 1) *
        _ci95_std / sqrt(_ci95_n)` exactly, not from
        `_seed_std` and `_seed_n`, which describe all models. The units:

        - "seeds": every model is a unit, all scored on the same set; the
          single-split interval `_aggregate_metrics` writes and this method
          leaves standing. Training randomness only.
        - "outer_folds": nested folds, each outer fold scored on its own
          test fold (`_evaluate_rotating_test_block`), or its models on
          their own validation folds. Covers test-set variation too.
        - "outer_folds_fixed_test": nested folds, every model scored on one
          set (an external test set, e.g. her2match through adel). The
          outer folds differ by their training data only, so like "seeds"
          this covers training randomness and nothing of the test set.
        - "folds" / "folds_fixed_test": the same two on plain k-fold. Its
          test blocks are all fixed; only its validation aggregate is
          "folds".

        *shared_eval_set* (every model scored on the same samples) appends
        "_fixed_test" to the unit. Empty, leaving the seed-level interval,
        on a single split or when the model labels are not parallel to
        *seed_metrics*; diagnostics get no interval.
        """
        groups = self._unit_groups(len(seed_metrics))
        if groups is None:
            return {}

        unit = (
            "outer_folds"
            if any("outer_fold" in label for label in self._model_labels)
            else "folds"
        )
        if shared_eval_set:
            unit += "_fixed_test"
        result: dict[str, float | int | str] = {}
        for key in seed_metrics[0]:
            if is_diagnostic_key(key):
                continue  # no interval on a diagnostic
            result.update(
                self._ci95_entries(
                    f"{key}_{suffix}",
                    self._unit_means(seed_metrics, groups, key),
                    unit,
                )
            )
        return result

    def _unit_groups(self, n_metrics: int) -> list[list[int]] | None:
        """The models of each resampled unit, as positions in `_model_labels`.

        One group per fold on k-fold, per outer fold on nested folds, in
        unit order. None on a single split, or when the labels are not
        parallel to the *n_metrics* metrics.
        """
        labels = self._model_labels
        if len(labels) != n_metrics:
            return None
        folds = [label.get("outer_fold", label.get("fold")) for label in labels]
        distinct = sorted({f for f in folds if f is not None})
        if len(distinct) < 2 or None in folds:
            return None
        return [
            [index for index, f in enumerate(folds) if f == fold]
            for fold in distinct
        ]

    @staticmethod
    def _unit_means(
        metrics_list: list[dict], groups: list[list[int]], key: str
    ) -> list[float]:
        """The mean of `key` over each group's models, one per unit."""
        return [
            float(np.mean([metrics_list[index][key] for index in group]))
            for group in groups
        ]

    def _unit_level_means(self, metrics_list: list[dict]) -> dict[str, float]:
        """The mean of the unit means per metric, where it differs from the
        mean over models.

        On k-fold and nested runs the interval is over the fold (outer-fold)
        means (`_fold_level_ci95`), so the value it brackets is their mean.
        With the same number of models in every unit that is the mean over
        models, and nothing is returned, which keeps those results
        bit-identical. A dropped model (`_train_seeded_models`) leaves its
        unit short, and the mean over models would weight the full units
        more than the interval does. Empty on a single
        split.
        """
        groups = self._unit_groups(len(metrics_list))
        if groups is None or len({len(group) for group in groups}) == 1:
            return {}
        return {
            key: float(np.mean(self._unit_means(metrics_list, groups, key)))
            for key in metrics_list[0]
        }

    @staticmethod
    def _ci95_entries(
        stem: str, values: Sequence[float], unit: str
    ) -> dict[str, float | int | str]:
        """One interval's keys: `{stem}ci95` and its `_unit`, `_n` and `_std`.

        The half-width is computed from exactly the `_std` and `_n` written
        beside it, so `t(n - 1) * std / sqrt(n)` recomputes it from the
        file. *values* holds one number per unit, at least two.
        """
        n = len(values)
        std = float(np.std(values, ddof=1))
        return {
            f"{stem}ci95": float(_t_quantile_975(n - 1) * std / np.sqrt(n)),
            f"{stem}ci95_unit": unit,
            f"{stem}ci95_n": n,
            f"{stem}ci95_std": std,
        }

    def _record_calibration(self, split: str, index: int, report: dict) -> None:
        """Append one model's calibrated thresholds to
        `task_metadata["calibration"]`, with its split and, from
        `_model_labels[index]`, its fold, seed and outer fold: the
        thresholds a reported number was scored at.
        """
        label = (
            self._model_labels[index] if index < len(self._model_labels) else {}
        )
        self._calibration_records.append({
            "split": split,
            "fold": label.get("fold"),
            "seed": label.get("seed"),
            **(
                {"outer_fold": label["outer_fold"]}
                if "outer_fold" in label
                else {}
            ),
            "thresholds": dict(report),
        })
        self.logger.log_run_metadata({
            "calibration": list(self._calibration_records)
        })

    def _record_metric_samples(self, scope: str, entries: list[dict]) -> None:
        """Keep the per-model metric dicts behind an aggregate, and name every
        non-finite one.

        `_aggregate_metrics` reduces them to mean and std, while a paired
        per-seed comparison (same splits, same seed) needs the summands.
        They go to `BenchmarkLogger.log_metric_samples`
        (`final_results.json`'s `per_model_metrics` and
        `predictions/per_model_metrics.json`), never into the metrics dict,
        whose every top-level key `leaderboard/ranking.py` and the site
        build read as a scalar metric. Not gated on `store_predictions`:
        ~1 KB, and the prerequisite of the paired ablations.

        *scope* names the aggregate (`"val"`, `"test_seed"`); *entries* has
        one dict per model in `_aggregate_metrics` order. Entry `i` is
        written with `_model_labels[i]`'s fold, seed and outer fold (None
        when the runner never trained, as for direct unit-test callers),
        `index` and `metrics`. One NaN makes every aggregate over it NaN,
        stored as null, so the warning says which model
        produced it.
        """
        if not entries:
            return
        labels = self._model_labels
        labelled = []
        for index, metrics in enumerate(entries):
            label = labels[index] if index < len(labels) else {}
            labelled.append({
                "fold": label.get("fold"),
                "seed": label.get("seed"),
                **(
                    {"outer_fold": label["outer_fold"]}
                    if "outer_fold" in label
                    else {}
                ),
                "index": index,
                "metrics": dict(metrics),
            })
            non_finite = sorted(
                k
                for k, v in metrics.items()
                if isinstance(v, (float, np.floating)) and not np.isfinite(v)
            )
            if non_finite:
                where = ", ".join(
                    f"{k}={label[k]}"
                    for k in ("outer_fold", "fold", "seed")
                    if label.get(k) is not None
                )
                logger.warning(
                    f"{scope}: {', '.join(non_finite)} is not finite for "
                    f"model {index}" + (f" ({where})" if where else "") + "; "
                    "it and every aggregate over it are written as null in "
                    "final_results.json."
                )
        self.logger.log_metric_samples(scope=scope, entries=labelled)

    # --------------------------------------------------------------------------
    # Hyperparameter search
    # --------------------------------------------------------------------------

    def _hp_search(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader,
        fold: int | None = None,
    ) -> dict[str, float]:
        """Grid-search lr x weight_decay on one split's validation; the
        selected `{"lr": ..., "weight_decay": ...}`.

        The single-split search: every trial on this split
        (`_run_search_trials`), the best best-epoch score selected
        (`_select_searched_hps`, which raises RuntimeError when no trial
        scored a finite value at any epoch). `_search_lr` runs the trials on
        every fold of a group and selects on their mean.
        """
        self._hp_search_trials = self._run_search_trials(
            train_loader, val_loader, fold=fold
        )
        return self._select_searched_hps(self._hp_search_trials)

    def _run_search_trials(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader,
        fold: int | None = None,
    ) -> list[dict[str, Any]]:
        """Train every (lr, weight_decay) of the grid on one split; one record
        per trial, in grid order.

        A trial is a shortened copy of the final training it selects for:

        - it reuses the seed of the split's first final model
          (`fold * n_models_per_split`, *fold* None counting as 0) and so
          starts where that model starts: head and adapter init, global RNG
          state, augmentation seed and data order
          (`_reset_task_model_optimizer`, `_reseed_loaders`). Every lr sees
          the same shuffles, dropout masks and augmentations, and trials
          differ in their hyper-parameters alone;
        - it follows the final schedule (`scheduler_config`) over the
          trial's steps, its warm-up scaled by trial steps / final effective
          steps;
        - it validates every epoch as final training does (`_train_loop`,
          thresholds calibrated before each scoring) and stops early at the
          configured patience scaled the same way, rounded up, at least one
          epoch: patience counts epochs, and unscaled it
          asks a shorter trial for the final run's plateau;
        - it is scored on its best monitored epoch, the one final training
          restores, not on its last.

        The horizon is `_nominal_search_steps` (a fifth of the step budget
        unless configured), capped by `max_epochs`, so its share of the
        final run varies by entry. Where `max_epochs` caps
        the trial as it caps the final run, a trial is as long as final
        training with its warm-up and patience, and the trial at the
        selected lr is the first final model's run.

        A record holds `lr`, `weight_decay`, `val_<monitor_metric>` (the
        best epoch's score, NaN when no epoch scored a finite one),
        `best_epoch` and `steps`; the split's trial horizon, scaled warm-up
        and patience are left in `_effective_search_steps`,
        `_search_warmup_steps` and `_search_patience`. Not pure: the last
        trial's weights, optimizer, task setup, RNG state and loader seeds
        are left behind; `_train_seeded_models` resets them before each
        model, and the caller applies the selection
        (`_apply_hp_search_results`).
        """
        assert self.hp_search_config is not None
        assert self.initial_model_state is not None
        cfg = self.hp_search_config

        nb_search_steps = self._nominal_search_steps()
        # `_train_loop` also stops at `max_epochs`, so on small cohorts a
        # trial takes fewer steps than it is given.
        steps_per_epoch = (
            len(train_loader) if hasattr(train_loader, "__len__") else None
        )
        if steps_per_epoch:
            trial_steps = min(
                nb_search_steps, self.runner_config.max_epochs * steps_per_epoch
            )
            final_steps = self._step_budget(steps_per_epoch)
            self._effective_search_steps = trial_steps
        else:
            trial_steps = nb_search_steps
            final_steps = self.runner_config.nb_steps
            self._effective_search_steps = None

        # The final schedule over the trial's steps. The warm-up keeps the
        # share of the run it has in final training.
        scheduler_config = self.scheduler_config
        self._search_warmup_steps = None
        if scheduler_config is not None:
            warmup = scheduler_config.warmup_steps
            if final_steps:
                warmup = round(warmup * trial_steps / final_steps)
            scheduler_config = scheduler_config.model_copy(
                update={"warmup_steps": warmup}
            )
            self._search_warmup_steps = warmup

        # Patience, in epochs, shrinks with the trial as the warm-up does,
        # so a trial can stop early where its final run can. Rounded up
        # and at least 1, so a trial never stops sooner
        # relative to its length than final training; unchanged where the
        # trial is the full run.
        patience = self.runner_config.early_stopping_patience
        if patience is not None and final_steps:
            patience = max(1, math.ceil(patience * trial_steps / final_steps))
        self._search_patience = patience

        metric = self.runner_config.monitor_metric
        n_trials = len(cfg.lr_values) * len(cfg.weight_decay_values)
        logger.info(
            f"HP search: {n_trials} trials × {trial_steps} steps each "
            f"(warm-up {self._search_warmup_steps}, patience {patience}), "
            "validated every epoch."
        )

        # Every trial reuses the split's first final model's seed:
        # `_train_seeded_models`' formula at model index 0. The trial index
        # does not enter it.
        fold_idx = fold if fold is not None else 0
        seed = fold_idx * self.runner_config.n_models_per_split
        trials: list[dict[str, Any]] = []

        def reset() -> None:
            self._reset_task_model_optimizer(
                split="train", fold=fold, seed=seed, nb_steps=trial_steps
            )
            self._reseed_loaders(train_loader, val_loader, seed)

        def trial_optimizer(lr: float, wd: float):
            # `model_copy` keeps the optimizer's other settings (betas,
            # eps, ...), which rebuilding from the class name would drop.
            optimizer = self.optimizer_config.model_copy(
                update={"lr": lr, "weight_decay": wd}
            ).create(self.model)
            scheduler = (
                scheduler_config.create(optimizer, nb_steps=trial_steps)
                if scheduler_config is not None
                else None
            )
            return optimizer, scheduler

        grid = [
            (lr, wd) for lr in cfg.lr_values for wd in cfg.weight_decay_values
        ]
        if isinstance(self.model, OnlineModel):
            # Every trial starts from the same state, so one reset serves all.
            reset()
            results = self._train_trials_together(
                train_loader,
                val_loader,
                list(starmap(trial_optimizer, grid)),
                max_steps=nb_search_steps,
                patience=patience,
            )
        else:
            results = []
            for lr, wd in grid:
                reset()
                optimizer, scheduler = trial_optimizer(lr, wd)
                # Only the best score and its epoch are needed, so no
                # state is cloned.
                results.append(
                    self._train_loop(
                        train_loader=train_loader,
                        val_loader=val_loader,
                        optimizer=optimizer,
                        scheduler=scheduler,
                        max_steps=nb_search_steps,
                        log_phase_train=None,
                        log_phase_val=None,
                        track_best_state=False,
                        patience=patience,
                        desc=f"lr={lr:.0e} wd={wd:.0e}",
                    )
                )

        for (lr, wd), result in zip(grid, results, strict=True):
            # No finite score at any epoch leaves `best_score` None,
            # recorded as NaN, which is never better than a score
            # (`EarlyStopper.is_better`): such a trial ranks last.
            score = (
                float("nan")
                if result.best_score is None
                else float(result.best_score)
            )
            trials.append({
                "lr": float(lr),
                "weight_decay": float(wd),
                f"val_{metric}": score,
                "best_epoch": result.best_epoch,
                "steps": result.steps,
            })
            logger.info(
                f"Configuration: lr={lr:.0e}, wd={wd:.0e}: "
                f"val_{metric}={score:.4f} at epoch {result.best_epoch}."
            )

        return trials

    def _train_trials_together(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader,
        optimizers: list[tuple[Optimizer, LRScheduler | None]],
        max_steps: int,
        patience: int | None,
    ) -> list[TrainLoopResult]:
        """`_train_loop` of every search trial (one optimizer and scheduler
        each, over `self.model`), run side by side from the model's current
        state; their results, without train metrics or state.

        The trials share their initialization, data order and augmentation
        (`_run_search_trials`), so their frozen encoder sees the same batches:
        here it runs once per batch instead of once per trial. Each trial
        keeps its own trainable tensors and RNG state, swapped in around each
        of its steps and val passes, so it computes what it would alone.
        """
        model = self.model
        assert isinstance(model, OnlineModel)
        encoder = model._encoder
        frozen = {id(t) for t in [*encoder.parameters(), *encoder.buffers()]}
        tensors = [
            t
            for t in [*model.parameters(), *model.buffers()]
            if id(t) not in frozen
        ]
        n = len(optimizers)
        values = [[t.detach().clone() for t in tensors] for _ in range(n)]
        rng = [_rng_state()] * n

        def swap_in(k: int) -> None:
            for t, v in zip(tensors, values[k], strict=True):
                t.data = v
            _set_rng_state(rng[k])

        stoppers = [
            EarlyStopper(
                mode=self.runner_config.monitor_mode,
                patience=patience,
                track_state=False,
            )
            for _ in range(n)
        ]
        results: list[TrainLoopResult | None] = [None] * n
        active = list(range(n))
        metric = self.runner_config.monitor_metric
        step = 0
        epoch = 0

        for epoch in tqdm(
            range(self.runner_config.max_epochs), desc="lr search"
        ):
            if step >= max_steps:
                logger.info(f"Budget exhausted at epoch {epoch}.")
                break

            # ---- TRAIN ----
            self._setup_augmentations_transform(split="train", epoch=epoch)
            if isinstance(train_loader.sampler, PatientGroupSampler):
                train_loader.sampler.set_epoch(epoch)
            model.train().to(self.device)
            # Starting the pass may draw from the global RNG, the same
            # draws in every trial: their states are equal here.
            _set_rng_state(rng[active[0]])
            batches = iter(train_loader)
            rng = [_rng_state()] * n
            exhausted = False
            with _shared_frozen_call(model):
                for batch in batches:
                    if step >= max_steps:
                        exhausted = True
                        break
                    batch = _to_device(batch, self.device)
                    for k in active:
                        swap_in(k)
                        train_step(batch, model, self.task, *optimizers[k])
                        rng[k] = _rng_state()
                    step += 1

            # ---- VAL ----
            for k in list(active):
                swap_in(k)
                self._calibrate_task(val_loader)
                val_metrics = self._evaluate(
                    loader=val_loader,
                    split="val",
                    log_phase=None,
                    log_epoch=epoch,
                )
                rng[k] = _rng_state()
                stoppers[k].update(
                    score=val_metrics[metric], metrics=val_metrics, epoch=epoch
                )
                if stoppers[k].should_stop():
                    logger.info(f"Trial {k}: early stopping at epoch {epoch}.")
                    active.remove(k)
                    results[k] = self._trial_result(stoppers[k], epoch, step)
            if not active:
                break
            if exhausted:
                logger.info(f"Budget exhausted at epoch {epoch}.")
                break

        for k in active:
            results[k] = self._trial_result(stoppers[k], epoch, step)
        # The sequential loop leaves the last trial's weights, RNG state and
        # calibrated thresholds behind; `task.setup` does not reset the
        # thresholds, and the first final model's first train metrics use them.
        swap_in(n - 1)
        self._calibrate_task(val_loader)
        return results  # type: ignore[return-value]

    @staticmethod
    def _trial_result(
        stopper: EarlyStopper, epoch: int, step: int
    ) -> TrainLoopResult:
        return TrainLoopResult(
            last_train_metrics={},
            best_val_metrics=stopper.best_metrics,
            best_state=None,
            best_score=stopper.best_score,
            last_epoch=epoch,
            best_epoch=stopper.best_epoch,
            steps=step,
        )

    def _select_searched_hps(
        self, trials: list[dict[str, Any]]
    ) -> dict[str, float]:
        """The (lr, weight_decay) of the best-scoring trial, under
        `monitor_mode`.

        Ties go to the earlier trial. A NaN score (no finite epoch; on a
        multi-fold search, no finite epoch on some fold) never wins; when
        every trial is NaN there is nothing to select, and the run stops
        here (RuntimeError) rather than train every model at an arbitrary
        lr.
        """
        cfg = self.hp_search_config
        assert cfg is not None
        key = f"val_{self.runner_config.monitor_metric}"
        chooser = EarlyStopper(
            mode=self.runner_config.monitor_mode,
            patience=None,
            track_state=False,
        )
        best: dict[str, Any] | None = None
        for trial in trials:
            if chooser.update(score=trial[key]):
                best = trial
        if best is None:
            raise RuntimeError(
                f"HP search: none of the {len(trials)} trials has a finite "
                f"{key} -- no epoch scored one (on a multi-fold search, no "
                "epoch of some fold did) -- so there is no lr to select. "
                "Every lr diverged, or the metric is undefined on the "
                "validation split."
            )
        logger.info(
            f"Best HP: lr={best['lr']:.0e}, wd={best['weight_decay']:.0e}: "
            f"{key}={chooser.best_score:.4f}, retraining."
        )
        self._warn_if_hp_search_hit_a_grid_endpoint(best["lr"], cfg.lr_values)
        return {"lr": best["lr"], "weight_decay": best["weight_decay"]}

    @staticmethod
    def _warn_if_hp_search_hit_a_grid_endpoint(
        best_lr: float, lr_values: Sequence[float]
    ) -> None:
        """Warn when the search selected the smallest or largest lr on offer.

        The check compares the selected lr with the grid's two ends and
        nothing else. An endpoint winner says the score may still improve
        beyond the grid, which the search cannot see; the warning points to
        the per-trial val scores `_run_search_trials` logs. An interior
        winner raises no warning but does not prove the optimum bracketed:
        the val score need not have a single peak over the lr. A
        diagnostic, not a rejection: endpoint selections have both helped
        and hurt.
        """
        if not lr_values or len(lr_values) < 2:
            return
        low, high = min(lr_values), max(lr_values)
        if best_lr not in (low, high):
            return
        edge = "highest" if best_lr == high else "lowest"
        logger.warning(
            f"HP search selected the {edge} lr on the grid ({best_lr:.0e}). "
            "The grid may not bracket the optimum -- inspect the per-trial "
            "val scores above before trusting this run's metrics. An "
            "endpoint is not automatically wrong (two of three observed "
            "endpoint picks improved their entry), but the one benchmark "
            "collapse on record began here."
        )

    def _log_hp_search(
        self,
        best: dict[str, float],
        outer_fold: int | None = None,
        budgets: list[dict[str, Any]] | None = None,
    ) -> None:
        """Write what the search tried and selected to
        `task_metadata["hp_search"]`.

        `_apply_hp_search_results` replaces the optimizer config object, so
        the merged config in `provenance` keeps the pre-search lr: this is
        the record of the lr a pair trained at. It holds the grid
        (`lr_values`, `weight_decay_values`, `nb_search_steps`),
        `monitor_metric` and `monitor_mode`, every trial (best val score,
        best epoch, steps) as `trials`, and `selected`. A single-split
        search adds its trial horizon, scaled warm-up and patience; a
        search over several folds (`_search_lr`, *budgets*) adds `folds`
        and `budget_per_fold`, its trials carrying their mean score and
        each fold's under `per_fold`. On nested folds every outer fold
        searches, and its `selected`, trials and budgets go in
        `per_outer_fold`, one entry per outer fold.
        """
        cfg = self.hp_search_config
        if cfg is None:
            return
        selected = {k: float(v) for k, v in best.items()}
        grid = {
            "lr_values": [float(v) for v in cfg.lr_values],
            "weight_decay_values": [float(v) for v in cfg.weight_decay_values],
            "nb_search_steps": self._nominal_search_steps(),
        }
        monitor = {
            "monitor_metric": self.runner_config.monitor_metric,
            "monitor_mode": self.runner_config.monitor_mode,
        }
        if budgets is None:
            search: dict[str, Any] = {
                "effective_search_steps": self._effective_search_steps,
                "search_warmup_steps": self._search_warmup_steps,
                "search_early_stopping_patience": self._search_patience,
            }
        else:
            search = {
                "folds": [budget["fold"] for budget in budgets],
                "budget_per_fold": list(budgets),
            }
        search["trials"] = list(self._hp_search_trials)
        if outer_fold is None:
            record = {"selected": selected, **grid, **monitor, **search}
        else:
            self._hp_search_records.append({
                "outer_fold": outer_fold,
                "selected": selected,
                **search,
            })
            record = {
                **grid,
                **monitor,
                "per_outer_fold": list(self._hp_search_records),
            }
        self.logger.log_run_metadata({"hp_search": record})

    def _nominal_search_steps(self) -> int:
        """The step budget each search trial is given (before the epoch cap)."""
        assert self.hp_search_config is not None
        return (
            self.hp_search_config.nb_search_steps
            or self.runner_config.nb_steps // 5
        )

    def _apply_hp_search_results(self, hps: dict[str, float]) -> None:
        """Put the searched hyper-parameters into the optimizer config.

        Nothing is rebuilt here: `_train_seeded_models` restores the weights
        and builds each model's optimizer and scheduler from this config
        (`_reset_task_model_optimizer`).
        """
        self.optimizer_config = self.optimizer_config.model_copy(update=hps)

    # --------------------------------------------------------------------------
    # Setup / utilities
    # --------------------------------------------------------------------------

    def _dataloader(
        self, split: str, fold: int | None = None
    ) -> DataLoader | None:
        """The DataLoader of *split* (of *fold* on k-fold), or None when the
        dataset lacks the split.

        A shuffled split (the train split by default) draws its order from a
        `RandomSampler` on a generator of its own, seeded with the fold and
        reseeded per model (`_reseed_loaders`); under
        `patient_aware_sampling` the train split is ordered by a
        `PatientGroupSampler` instead.
        """
        if split not in self.dataset.available_splits:
            return None

        dataset = self.dataset.get_split(split=split, fold=fold)
        if not isinstance(dataset, Dataset):
            raise RuntimeError(f"Dataset {split} not found.")

        sampler = None
        if split == "train" and self.dataloader_config.patient_aware_sampling:
            sampler = PatientGroupSampler(dataset.get_samples_info())
            logger.info(
                f"PatientGroupSampler active: {len(sampler._patients)} patients, "
                f"{len(sampler)} tiles."
            )

        kwargs = self._dataloader_kwargs(
            split, use_sampler=sampler is not None, fold=fold
        )
        if sampler is None and kwargs.pop("shuffle", False):
            # The shuffle gets a generator of its own, not the loader's.
            # Given `shuffle=True`, torch builds its RandomSampler on
            # `loader.generator`, which also draws the worker base seed, but
            # only when it builds a new iterator, once in the loader's life
            # with persistent workers: after a reseed the first pass would
            # shuffle unlike every later one, and the first lr trial train
            # on another order. `_reseed_loaders`
            # reseeds both generators.
            shuffle_generator = torch.Generator()
            shuffle_generator.manual_seed(fold if fold is not None else 0)
            sampler = RandomSampler(dataset, generator=shuffle_generator)
        return DataLoader(dataset, sampler=sampler, **kwargs)

    def _dataloader_kwargs(
        self, split: str, use_sampler: bool = False, fold: int | None = None
    ) -> dict:
        """The DataLoader kwargs of *split*: the configured ones,
        `<split>_kwargs` over them (without `shuffle` when a sampler drives
        the order), and the rules below.
        """
        base: dict[str, object] = dict(
            batch_size=self.dataloader_config.batch_size,
            num_workers=self.dataloader_config.num_workers,
            pin_memory=self.dataloader_config.pin_memory,
            drop_last=self.dataloader_config.drop_last,
            # Seconds per batch: a dead worker fails the pair instead of
            # hanging it.
            timeout=600 if self.dataloader_config.num_workers > 0 else 0,
            # Both are invalid with num_workers=0, and torch raises rather
            # than ignoring them.
            persistent_workers=(
                self.dataloader_config.persistent_workers
                and self.dataloader_config.num_workers > 0
            ),
        )
        if split == "train" and not use_sampler:
            # The training split shuffles by default, in code rather than in
            # master.yaml, so that no config that omits it trains in
            # one fixed order: `shuffle` otherwise reaches this loader only
            # through `train_kwargs`. An explicit `train_kwargs: {shuffle:
            # false}` still wins, via the `extra` merge below.
            base["shuffle"] = True
        if not use_sampler:
            # The loader's own generator, so the data order does not ride
            # the global torch RNG, which the head and adapter
            # (re)initialization also draw from (with generator=None, a
            # RandomSampler seeds each `iter()` from it). Seeded with the
            # fold, so every loader is reproducible even if nothing reseeds
            # it; `_reseed_loaders` reseeds it with each model's seed and
            # each search trial's. On a shuffled split it draws only the
            # worker base seed, the shuffle having a generator of its own
            # (`_dataloader`); a SequentialSampler ignores it, and a
            # PatientGroupSampler (`use_sampler`) seeds itself and gets none.
            generator = torch.Generator()
            generator.manual_seed(fold if fold is not None else 0)
            base["generator"] = generator
        if (
            self.dataloader_config.prefetch_factor is not None
            and self.dataloader_config.num_workers > 0
        ):
            base["prefetch_factor"] = self.dataloader_config.prefetch_factor
        if self.dataloader_config.multiprocessing_context is not None:
            base["multiprocessing_context"] = (
                self.dataloader_config.multiprocessing_context
            )
        # `shuffle` is incompatible with an explicit sampler. A split with no
        # `<split>_kwargs` field (e.g. "internal_test") gets no extras.
        split_extra_key = f"{split}_kwargs"
        if not use_sampler:
            extra = getattr(self.dataloader_config, split_extra_key, {}) or {}
        else:
            extra = {
                k: v
                for k, v in (
                    getattr(self.dataloader_config, split_extra_key, {}) or {}
                ).items()
                if k != "shuffle"
            }
        merged = {**base, **extra}

        # The augmentation seed's epoch term is set on the transform the
        # parent process holds, while a worker holds the copy it was spawned
        # with: a persistent worker would augment at its birth epoch for the
        # whole run. Only a respawn picks the new epoch up, so cohorts that
        # augment with workers respawn them every epoch, the cost the
        # persistent_workers default avoids (`DataloaderConfig`). Refusing
        # such runs would break working configs, and passing the epoch
        # through shared memory would tie augmentation to prefetch timing,
        # which is not reproducible.
        if (
            split == "train"
            and merged.get("num_workers", 0) > 0
            and merged.get("persistent_workers", False)
            and self._train_augmentations_active()
        ):
            logger.warning(
                "Disabling persistent_workers on the train dataloader: "
                "augmentations are active and their per-epoch seed only "
                "reaches DataLoader workers when they are respawned."
            )
            merged["persistent_workers"] = False
        return merged

    def _setup_transforms(self):
        """Install the task's initial and final transforms (and drop the model
        transform when the task does not apply it) on the dataset and on
        each external test dataset.
        """
        raw_datasets = [self.dataset.dataset]
        # A CrossDatasetBenchmarkDataset's external test datasets are
        # separate, so their transforms are set one by one.
        if isinstance(self.dataset, CrossDatasetBenchmarkDataset):
            raw_datasets.extend(
                test_dataset.dataset
                for test_dataset in self.dataset._tests.values()
            )

        for raw_ds in raw_datasets:
            raw_ds.set_initial_transform(self.task.get_initial_transform())
            if not self.task.apply_model_transform:
                raw_ds.suppress_model_transform()
            raw_ds.set_final_transform(self.task.get_final_transform())

    def _train_augmentations_active(self) -> bool:
        """Whether the train split runs stochastic augmentations, in which
        case `_dataloader_kwargs` does not keep its workers across epochs.
        """
        task_transform = self.task.get_augmentations_transform()
        return (
            task_transform is not None
            and getattr(task_transform, "augmentation", None) is not None
        )

    def _setup_augmentations_transform(self, split: str, epoch: int = 0):
        """Install the task's augmentation for *split* "train", or clear it for
        any other split.

        Called every training epoch: the zero-based *epoch* and the active
        model's seed are mixed into the per-sample augmentation seed,
        without which every sample gets the same flip, rotation and jitter
        for the whole run. Checks first that the dataset declares the
        task's targets (`_check_augmented_target_keys`).
        """
        task_transform: TaskTransform | None = None
        if split == "train":
            task_transform = self.task.get_augmentations_transform()
            if task_transform is not None:
                self._check_augmented_target_keys()
                task_transform.set_epoch(epoch)
                active = getattr(self, "_active_seed", None)
                if active is not None:
                    task_transform.set_seed(active)
        self.dataset.dataset.set_augmentations_transform(task_transform)

    def _load_trained_state(self, state: dict[str, Any]) -> None:
        """Load a kept model state (`EarlyStopper.best_state`) onto the model.

        The state holds the trained tensors only; the frozen encoder's are
        already on the model and never change. Refuses a state that is
        missing a trained tensor or carries a key the model does not have,
        which `strict=False` alone would pass silently.
        """
        missing, unexpected = self.model.load_state_dict(state, strict=False)
        full = self.model.state_dict()
        trained = set(trainable_state_dict(full, self.model))
        missing_trained = sorted(set(missing) & trained)
        if missing_trained or unexpected:
            raise ValueError(
                f"Kept model state does not match the model: missing trained "
                f"tensors {missing_trained}, unexpected keys {sorted(unexpected)}."
            )

    def _full_state(self, state: dict[str, Any]) -> dict[str, Any]:
        """A full state dict for *state*, filled in with the frozen tensors.

        `model.pt` keeps the complete form, so a reader can load it with
        the default `strict=True`.
        """
        return {**self.model.state_dict(), **state}

    def _check_augmented_target_keys(self) -> None:
        """Refuse to augment a dataset that does not declare the task's targets.

        `DenseAugmentation` moves a mask, a heatmap or a point set only under
        the keys the dataset class declares, and `BaseDataset` leaves them
        unset, so a dataset that forgot them would train on an image that
        moves every epoch against targets that do not. A task's
        `AUGMENTED_TARGET_KEYS` maps a dataset role to the value it needs: a
        tuple role (`EXTRA_SEMANTIC_KEYS`) passes when the dataset lists at
        least those keys, any other role must match exactly.
        """
        required = getattr(self.task, "AUGMENTED_TARGET_KEYS", {})
        dataset = self.dataset.dataset

        def _satisfied(role: str, needed: Any) -> bool:
            declared = getattr(dataset, role, None)
            if isinstance(needed, tuple):
                return isinstance(declared, (tuple, list)) and set(
                    needed
                ) <= set(declared)
            return declared == needed

        wrong = {
            role: getattr(dataset, role, None)
            for role, needed in required.items()
            if not _satisfied(role, needed)
        }
        if wrong:
            raise ValueError(
                f"{type(dataset).__name__} declares {wrong}, but "
                f"{type(self.task).__name__} needs {required}: "
                "DenseAugmentation would move the image and leave these "
                "targets in place."
            )

    def _seed_everything(self, seed: int) -> None:
        """Seed stdlib `random`, `numpy.random` (both used by dataset
        preprocessing and augmentation) and torch, and switch on cuDNN's
        deterministic convolutions (a no-op off-GPU).

        Seeding does not guarantee bit-identical GPU runs:
        `torch.use_deterministic_algorithms` is opt-in, gated by
        `runner_config.strict_determinism` and off by default, because the
        dense loss path has no deterministic CUDA kernel and raises under it
        (`RunnerConfig` names the kernels). A seed reproduces a CPU run
        exactly; on GPU the spread across seeds may also carry kernel
        nondeterminism.
        """
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.backends.cudnn.deterministic = True
        if self.runner_config.strict_determinism:
            torch.use_deterministic_algorithms(True)

    def _setup_task_model_optimizer(
        self,
        split: str = "train",
        fold: int | None = None,
        reset_weights: bool = False,
    ):
        """Set the task up on *split* (*fold*'s on k-fold), build the head,
        snapshot or restore the initial weights, and build the optimizer and
        scheduler.

        The first call snapshots the weights as CPU clones, the adapter and
        head drawn under seed *fold* (0 on a single split); a later call
        with *reset_weights* restores that snapshot. The scheduler spans
        `runner_config.nb_steps`; `_reset_task_model_optimizer` rebuilds
        both per model.
        """
        # 1. Task stats (depend on split/fold).
        self._setup_task(split=split, fold=fold)

        # 2. Build the lazy head, seeded so the snapshot below (and a search
        #    run before `_reset_task_model_optimizer` reseeds) does not
        #    depend on earlier, unrelated random draws.
        self._seed_everything(fold if fold is not None else 0)
        # The model loader built the adapter under the ambient RNG; redrawn
        # here, the snapshot (and every seed restored from it) is the same
        # from run to run.
        self.model.reset_adapter()
        _ = self.model.head

        # 3. On first call, snapshot the initial weights (CPU clones, so
        #    subsequent in-place training updates don't mutate the snapshot).
        if self.initial_model_state is None:
            self.initial_model_state = {
                k: v.detach().cpu().clone()
                for k, v in self.model.state_dict().items()
            }
        elif reset_weights:
            self.model.load_state_dict(self.initial_model_state)

        # 4. Create optimizer + scheduler.
        self.optimizer = self.optimizer_config.create(self.model)
        if self.scheduler_config is not None:
            self.scheduler = self.scheduler_config.create(
                self.optimizer, nb_steps=self.runner_config.nb_steps
            )
        else:
            self.scheduler = None

    def _setup_task(self, split: str, fold: int | None) -> None:
        """Set the task up on `split`'s statistics (on k-fold, `fold`'s)."""
        self.task.setup(
            self.dataset.get_stats(
                stats_computer=self.task.stats_computer,
                split=split,
                fold=fold,
            )
        )

    def _reset_task_model_optimizer(
        self,
        split: str = "train",
        fold: int | None = None,
        seed: int | None = None,
        nb_steps: int | None = None,
    ):
        """Restore the initial weights, redraw the adapter and head under
        *seed*, and rebuild the optimizer and scheduler, for a new model or
        search trial.

        *seed* (default *fold*) also seeds the global RNGs and the
        augmentation, so the initialization is reproducible, and different
        supplied seeds (the models of a fold) get different ones. The
        search trials on a fold all pass that fold's first final-model seed
        (`_run_search_trials`), so they share one initialization. *nb_steps*
        is the schedule's horizon: the effective budget for a final model
        (`_effective_steps`), the trial's steps for a search trial; by
        default `runner_config.nb_steps`.
        """
        # 1. Re-setup task with new fold stats (must precede head build).
        self._setup_task(split=split, fold=fold)

        # 2. Reinitialize every trainable component. `reset_head()` alone
        #    is not enough: the trainable ViTAdapter lives on the backbone
        #    and survives a head reset, so seed 1 would inherit seed 0's
        #    trained adapter, and fold N fold N-1's, leaking that fold's val
        #    samples. The snapshot puts the adapter back to its starting
        #    weights first; the head is then rebuilt under this seed.
        reseed = fold if seed is None else seed
        # For `_setup_augmentations_transform`: without it the transform
        # keeps its default seed of 42, every model sees the same
        # augmentations, and `*_seed_std` excludes augmentation variance.
        self._active_seed = reseed
        if reseed is not None:
            self._seed_everything(reseed)
        if self.initial_model_state is not None:
            self.model.load_state_dict(self.initial_model_state)
        # The adapter (dense tasks) is the largest trainable component and
        # the snapshot restores one shared init; re-drawing it under this
        # model's seed makes the seeds genuinely independent.
        self.model.reset_adapter()
        self.model.reset_head()
        _ = self.model.head

        # 3. Ensure model is on correct device.
        self.model = self.model.to(self.device)

        # 4. (Re)create optimizer + scheduler.
        self.optimizer = self.optimizer_config.create(self.model)
        if self.scheduler_config is not None:
            self.scheduler = self.scheduler_config.create(
                self.optimizer,
                nb_steps=(
                    nb_steps
                    if nb_steps is not None
                    else self.runner_config.nb_steps
                ),
            )
        else:
            self.scheduler = None

    @staticmethod
    def _aggregate_metrics(metrics_list: list[dict], suffix: str = "") -> dict:
        """Mean, std (ddof=1), n and a Student-t 95% interval per key, over
        one metrics dict per model (per seed on a single split, per fold x
        seed on k-fold).

        It writes `{k}_{suffix}mean`, `_std` (NaN for one model), `_n` (an
        int) and, when n >= 2 and `k` is not a diagnostic
        (`is_diagnostic_key`: the loss, `pred_fg_rate`, `mean_distance_*`,
        the evaluation-set counts), `{k}_{suffix}ci95`,
        the half-width `t(n-1, 0.975) * std / sqrt(n)` over the n models,
        beside `_ci95_unit` ("seeds"), `_ci95_n` and `_ci95_std`, which
        `Runner._fold_level_ci95` replaces on k-fold runs.
        With n = 3 the half-width is 2.48 x std, the honest width of a
        three-seed estimate, which separates a real gap from noise where the
        seed spread is as wide as the spread between models. *suffix* is ""
        for the validation aggregate and "seed_" on a test block.

        *metrics_list* itself is not returned: the dict becomes the top
        level of `final_results.json`, whose every value
        `leaderboard/ranking.py` and the site build read as a scalar metric.
        `Runner._record_metric_samples`, which every call site pairs with
        this, keeps the values. A staticmethod with this signature on
        purpose: `tests/test_runner.py` calls it unbound and
        `tests/test_multi_seed_calibration.py` replaces it with a
        two-argument lambda.
        """
        if not metrics_list:
            return {}

        final: dict[str, float | int | str] = {}
        keys = metrics_list[0].keys()
        n = len(metrics_list)

        for k in keys:
            values = [m[k] for m in metrics_list]
            # A sample std needs two values; one model has no spread to
            # report (NaN, without numpy's degrees-of-freedom warning).
            std = float(np.std(values, ddof=1)) if n >= 2 else float("nan")
            final[f"{k}_{suffix}mean"] = float(np.mean(values))
            final[f"{k}_{suffix}std"] = std
            final[f"{k}_{suffix}n"] = n
            if n >= 2 and not is_diagnostic_key(k):
                final.update(
                    Runner._ci95_entries(f"{k}_{suffix}", values, "seeds")
                )

        return final
