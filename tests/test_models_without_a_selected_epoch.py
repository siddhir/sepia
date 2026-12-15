"""A model with no selected epoch must never vanish from a result silently.

`EarlyStopper` never takes a NaN score as an improvement, so a model whose
monitored val metric is NaN at every epoch ends training with no best
state, and is dropped from every test block. Unannounced, only `_seed_n`
and a null `best_epoch` would give it away, and the edge cases are worse:

- the single-model path scores the last epoch's weights;
- a k-fold run with no selected model at all would write an essentially
  empty result, through its external-test loop too;
- on nested folds, an outer fold whose models were all dropped would leave
  the rotating test aggregate, so the test number would cover part of the
  cohort.

Every dropped model is named in a warning, the single-model fallback is
announced, and a block, run or outer fold with no selected model is
refused rather than reported.
"""

from types import SimpleNamespace

import pytest
from loguru import logger

from sepia.runner import Runner, RunnerConfig, TrainLoopResult
from tests.test_nested_cv_runner import OUTER, _nested_runner
from tests.test_runner import (
    _make_kfold_runner,
    _StubClassificationTask,
    _StubLogger,
    _StubModel,
)


@pytest.fixture
def warnings_logged():
    """Collect WARNING-level loguru messages (pytest's `caplog` misses them)."""
    messages: list[str] = []
    sink_id = logger.add(
        lambda message: messages.append(str(message)), level="WARNING"
    )
    try:
        yield messages
    finally:
        logger.remove(sink_id)


# ------------------------------------------------------------------------------
# `_train_seeded_models`: every dropped model is named.
# ------------------------------------------------------------------------------


class _Loader:
    """What `_train_seeded_models` reads off a loader."""

    generator = None
    sampler = None

    def __len__(self):
        return 3


def _seeded_runner(nan_seeds):
    runner = Runner.__new__(Runner)
    runner.logger = _StubLogger()
    runner.runner_config = RunnerConfig(
        max_epochs=10,
        nb_steps=100,
        device="cpu",
        monitor_metric="mf1",
        monitor_mode="max",
    )
    runner._model_labels = []
    runner._selected_epochs = []
    runner._reset_task_model_optimizer = lambda **kw: None
    runner._save_seed_checkpoint = lambda **kw: None
    runner._store_train_val_predictions = lambda **kw: None
    runner.optimizer = runner.scheduler = None

    def _train_loop(**kw):
        seed = kw["log_extra"]["seed"]
        selected = seed not in nan_seeds
        return TrainLoopResult(
            last_train_metrics={},
            best_val_metrics={"mf1": 0.5} if selected else None,
            best_state={"seed": seed} if selected else None,
            best_score=0.5 if selected else None,
            last_epoch=9,
            best_epoch=4 if selected else None,
        )

    runner._train_loop = _train_loop
    return runner


def test_a_model_with_no_selected_epoch_is_named_in_a_warning(
    warnings_logged,
):
    runner = _seeded_runner(nan_seeds={4})

    val_metrics, states, _ = runner._train_seeded_models(
        train_loader=_Loader(), val_loader=_Loader(), n_models=3, fold=1
    )

    assert states == [{"seed": 3}, {"seed": 5}]
    assert len(val_metrics) == 2
    assert [label["seed"] for label in runner._model_labels] == [3, 5]
    (warning,) = warnings_logged
    assert "fold=1, seed=4" in warning
    assert "NaN at every epoch" in warning


def test_without_a_val_split_nothing_is_reported_as_nan(warnings_logged):
    """No val split means nothing to select on, not a NaN metric; the
    callers handle that case themselves.
    """
    runner = _seeded_runner(nan_seeds={0})

    runner._train_seeded_models(
        train_loader=_Loader(), val_loader=None, n_models=1
    )

    assert warnings_logged == []


# ------------------------------------------------------------------------------
# Single split.
# ------------------------------------------------------------------------------


def _single_split_runner(n_models, states, splits):
    runner = Runner.__new__(Runner)
    runner.logger = _StubLogger()
    runner.runner_config = RunnerConfig(
        max_epochs=10,
        nb_steps=100,
        device="cpu",
        monitor_metric="mf1",
        monitor_mode="max",
        n_models_per_split=n_models,
    )
    runner.task = SimpleNamespace()  # no `calibrate`
    runner.model = _StubModel()
    runner.device = "cpu"
    runner.hp_search_config = None
    runner.dataset = SimpleNamespace(available_splits=splits)
    runner._model_labels = []
    runner._calibration_records = []
    runner._setup_task_model_optimizer = lambda **kw: None
    runner._setup_task = lambda split, fold: None
    runner._check_fold_label_alphabets = lambda nb_folds: None
    runner._setup_transforms = lambda: None
    runner._setup_augmentations_transform = lambda split, epoch=0: None
    runner._task_metadata = lambda: {}
    runner._dataloader = lambda split, fold=None: (
        split if split in splits else None
    )
    runner._train_seeded_models = lambda **kw: (
        [{"mf1": 0.5}] * len(states),
        states,
        [3] * len(states),
    )
    runner._evaluate = lambda **kw: {"mf1": 0.4}
    runner._prediction_captures = lambda split: None
    return runner


def test_multi_seed_single_split_with_every_model_dropped_is_refused():
    runner = _single_split_runner(
        n_models=3, states=[], splits=["train", "val", "test"]
    )

    with pytest.raises(RuntimeError, match="NaN at every epoch"):
        runner._run_single_split()

    assert runner.logger.final is None


def test_multi_seed_single_split_without_val_still_names_the_val_split():
    runner = _single_split_runner(
        n_models=3, states=[], splits=["train", "test"]
    )

    with pytest.raises(ValueError, match="requires a val split"):
        runner._run_single_split()


@pytest.mark.parametrize(
    "splits,reason",
    [
        (["train", "val", "test"], "NaN at every epoch"),
        (["train", "test"], "no val split"),
    ],
)
def test_the_single_model_fallback_to_last_epoch_weights_is_announced(
    warnings_logged, splits, reason
):
    runner = _single_split_runner(n_models=1, states=[], splits=splits)

    final = runner._run_single_split()

    # Still scored -- on the live, last-epoch weights -- but said so.
    assert final["mf1"] == 0.4
    (warning,) = warnings_logged
    assert "last epoch's weights" in warning
    assert reason in warning


def test_a_selected_single_model_is_scored_without_a_warning(warnings_logged):
    runner = _single_split_runner(
        n_models=1, states=[{"scale": 2.0}], splits=["train", "val", "test"]
    )

    runner._run_single_split()

    assert runner.model.scale == 2.0
    assert warnings_logged == []


# ------------------------------------------------------------------------------
# K-fold.
# ------------------------------------------------------------------------------


def _drop_folds(runner, dropped: set[int]):
    """Stub `_train_seeded_models` so the folds in `dropped` select nothing."""
    trained: list[int] = []

    def train(train_loader, val_loader, n_models, fold, log_extra, outer_fold):
        trained.append(fold)
        if fold in dropped:
            return [], [], []
        states = []
        for model_idx in range(n_models):
            label = {"fold": fold, "seed": fold * n_models + model_idx}
            if outer_fold is not None:
                label["outer_fold"] = outer_fold
            runner._model_labels.append(label)
            states.append({"scale": 1.0 + fold, "fold": fold})
        return [{"auroc": 0.5}] * n_models, states, [0] * n_models

    runner._train_seeded_models = train
    return trained


def test_a_kfold_run_with_no_selected_model_is_refused():
    runner, _, _ = _make_kfold_runner(
        _StubClassificationTask(), external_test_keys=("ext",)
    )
    runner.runner_config.monitor_metric = "accuracy"
    _drop_folds(runner, dropped={0, 1})
    scored: list[str] = []
    runner._evaluate = lambda loader, split, **kw: scored.append(split) or {}

    with pytest.raises(RuntimeError, match="No model of any fold"):
        runner._run_kfold()

    # Neither the test block nor the external one scored anything, and no
    # result was written.
    assert scored == []
    assert runner.logger.final is None


def test_a_kfold_run_missing_one_fold_is_still_reported():
    """On a fixed test set a dropped fold lowers `_seed_n`; its models are
    named in warnings, and the rest of the run stands.
    """
    runner, _, _ = _make_kfold_runner(
        _StubClassificationTask(), external_test_keys=("ext",)
    )
    runner.runner_config.monitor_metric = "accuracy"
    _drop_folds(runner, dropped={1})

    final = runner._run_kfold()

    assert final["test_accuracy_seed_n"] == 2.0
    assert final["test_ext_accuracy_seed_n"] == 2.0


def test_the_external_test_loop_is_guarded_on_selected_models():
    """Reached only if the fold-loop check is bypassed: with no model, the
    external loop scores nothing rather than writing an empty block.
    """
    runner, _, _ = _make_kfold_runner(
        _StubClassificationTask(), external_test_keys=("ext",)
    )
    # No fold group, so the fold-loop check has nothing to refuse.
    runner._fold_groups = lambda nb_folds, outer_folds: []
    blocks: list[str] = []
    runner._evaluate_multi_seed_block = lambda split, **kw: (
        blocks.append(split) or {}
    )

    runner._run_kfold()

    assert blocks == []


def test_a_nested_outer_fold_with_no_selected_model_is_refused():
    runner = _nested_runner()
    # Outer fold 1 is folds 2 and 3.
    trained = _drop_folds(runner, dropped={2, 3})

    with pytest.raises(RuntimeError, match="outer fold 1"):
        runner._run_kfold()

    assert runner.logger.final is None
    assert runner.scored == []
    # Refused as soon as that outer fold finished, not after the rest.
    assert trained == [0, 1, 2, 3]


def test_a_nested_outer_fold_missing_one_inner_fold_is_kept():
    """One inner fold of an outer fold is enough to score its test fold."""
    runner = _nested_runner()
    _drop_folds(runner, dropped={3})

    final = runner._run_kfold()

    assert final["test_auroc_seed_n"] == (len(OUTER) - 1) * 2.0
