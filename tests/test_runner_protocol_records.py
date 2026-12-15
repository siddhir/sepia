"""The run records the protocol it actually executed.

The learning rate the search chose, the trials it compared, and the
number of optimizer steps a model really took against the epoch and step
budgets it was configured with land in `task_metadata` through
`BenchmarkLogger.log_run_metadata`, not only in loguru lines, and the
cosine schedule spans the effective budget rather than the nominal
`nb_steps`.
"""

from types import SimpleNamespace

import pytest
import torch

from sepia.runner import (
    HPSearchConfig,
    OptimizerConfig,
    Runner,
    RunnerConfig,
    SchedulerConfig,
    TrainLoopResult,
)


class _MetaLogger:
    def __init__(self):
        self.metadata: dict = {}

    def log_run_metadata(self, metadata):
        self.metadata.update(metadata)


def _runner(**runner_kwargs):
    runner = Runner.__new__(Runner)
    runner.logger = _MetaLogger()
    runner.runner_config = RunnerConfig(
        max_epochs=runner_kwargs.pop("max_epochs", 10),
        nb_steps=runner_kwargs.pop("nb_steps", 100),
        device="cpu",
        **runner_kwargs,
    )
    runner._hp_search_trials = []
    runner._effective_search_steps = None
    runner._search_warmup_steps = None
    runner._search_patience = None
    runner._selected_epochs = []
    runner._calibration_records = []
    return runner


class TestEffectiveBudget:
    def test_step_budget_binds_when_smaller(self):
        runner = _runner(max_epochs=100, nb_steps=120)
        loader = [None] * 10  # 10 steps per epoch

        assert runner._effective_steps(loader, fold=0) == 120
        budget = runner.logger.metadata["budget_fold0"]
        assert budget["steps_per_epoch"] == 10
        assert budget["effective_epochs"] == pytest.approx(12.0)

    def test_epoch_budget_binds_when_smaller(self):
        runner = _runner(max_epochs=3, nb_steps=10_000)
        loader = [None] * 13

        assert runner._effective_steps(loader, fold=2) == 39
        assert runner.logger.metadata["budget_fold2"]["effective_epochs"] == 3

    def test_scheduler_spans_the_effective_budget(self):
        # A small cohort runs 1,300 steps; a cosine built on nb_steps=12,000
        # would never decay. Without a warm-up, the cosine horizon is the
        # step budget the scheduler is built with.
        optimizer = OptimizerConfig(optimizer_class="SGD", lr=0.1).create(
            torch.nn.Linear(2, 1)
        )
        scheduler = SchedulerConfig(
            scheduler_class="CosineAnnealingLR", extra_params={"eta_min": 0.0}
        ).create(optimizer, nb_steps=1300)
        assert scheduler.T_max == 1300


class TestHpSearchIsRecorded:
    def _searched_runner(self):
        runner = _runner(monitor_metric="mae", monitor_mode="min")
        runner.hp_search_config = HPSearchConfig(
            lr_values=[1e-3, 1e-4], weight_decay_values=[0.0]
        )
        runner.optimizer_config = OptimizerConfig(
            optimizer_class="AdamW", lr=5e-5, weight_decay=0.0
        )
        runner.model = torch.nn.Linear(2, 1)
        runner.initial_model_state = {
            k: v.clone() for k, v in runner.model.state_dict().items()
        }
        runner.task = SimpleNamespace()  # no `calibrate`
        runner.device = "cpu"
        runner.scheduler_config = None
        # The trial itself is not under test: stub training and return a
        # best val score that prefers the second lr
        # (`tests/test_matched_lr_search.py` runs real trials).
        runner._reset_task_model_optimizer = lambda **kw: None
        results = iter([(0.9, 3, 12), (0.4, 1, 8)])

        def _train_loop(**kw):
            score, epoch, steps = next(results)
            return TrainLoopResult(
                last_train_metrics={},
                best_val_metrics={"mae": score},
                best_state=None,
                best_score=score,
                last_epoch=epoch,
                best_epoch=epoch,
                steps=steps,
            )

        runner._train_loop = _train_loop
        return runner

    def test_trials_and_winner_land_in_run_metadata(self):
        runner = self._searched_runner()

        best = runner._hp_search(
            train_loader=_Loader(steps=4), val_loader=_Loader(steps=2)
        )
        runner._log_hp_search(best)

        record = runner.logger.metadata["hp_search"]
        assert record["selected"] == {"lr": 1e-4, "weight_decay": 0.0}
        assert record["lr_values"] == [1e-3, 1e-4]
        assert record["nb_search_steps"] == 20  # nb_steps // 5
        assert record["monitor_metric"] == "mae"
        assert [t["lr"] for t in record["trials"]] == [1e-3, 1e-4]
        assert [t["val_mae"] for t in record["trials"]] == [0.9, 0.4]
        assert [t["best_epoch"] for t in record["trials"]] == [3, 1]
        assert [t["steps"] for t in record["trials"]] == [12, 8]

    def test_the_trial_budget_the_epoch_cap_allows_is_recorded(self):
        # Trials run `nb_steps // 5` = 20 steps nominally, but `_train_loop`
        # also stops at `max_epochs`: 3 epochs x 4 steps = 12 is what ran.
        runner = self._searched_runner()
        runner.runner_config.max_epochs = 3

        best = runner._hp_search(
            train_loader=_Loader(steps=4), val_loader=_Loader(steps=2)
        )
        runner._log_hp_search(best)

        record = runner.logger.metadata["hp_search"]
        assert record["nb_search_steps"] == 20
        assert record["effective_search_steps"] == 12
        # No scheduler configured, so no warm-up to scale.
        assert record["search_warmup_steps"] is None

    def test_without_a_search_nothing_is_recorded(self):
        runner = _runner()
        runner.hp_search_config = None
        runner._log_hp_search({"lr": 1e-3})
        assert "hp_search" not in runner.logger.metadata


class _CalibratingTask:
    def calibrate(self, model, loader, device=None):
        return {"conf_threshold_per_class": [0.2, 0.35]}


class _RecordingLogger(_MetaLogger):
    def log_metric_samples(self, scope, entries):
        pass

    def log_final_results(self, metrics):
        self.final = dict(metrics)

    def close(self):
        pass


def _single_model_runner():
    runner = _runner(n_models_per_split=1)
    runner.logger = _RecordingLogger()
    runner.task = _CalibratingTask()
    runner.model = SimpleNamespace(
        load_state_dict=lambda state, strict=True: ([], []),
        state_dict=dict,
        named_modules=lambda remove_duplicate=True: iter([]),
    )
    runner.device = "cpu"
    runner.hp_search_config = None
    runner.dataset = SimpleNamespace(available_splits=["train", "val", "test"])
    runner._model_labels = [{"fold": None, "seed": 0}]
    runner._setup_task_model_optimizer = lambda **kw: None
    runner._setup_task = lambda split, fold: None
    runner._check_fold_label_alphabets = lambda nb_folds: None
    runner._setup_transforms = lambda: None
    runner._setup_augmentations_transform = lambda split, epoch=0: None
    runner._task_metadata = lambda: {}
    runner._dataloader = lambda split, fold=None: (
        object() if split in ("train", "val", "test") else None
    )
    runner._train_seeded_models = lambda **kw: ([{"mf1": 0.5}], [{}], [3])
    runner._evaluate = lambda **kw: {"mf1": 0.4}
    runner._prediction_captures = lambda split: [None]
    return runner


class TestCalibrationIsRecordedWithOneModel:
    """`n_models_per_split: 1` (the RunnerConfig default and the smoke
    configs) scores test at calibrated thresholds and, like the multi-seed
    path, writes them to `task_metadata.calibration`.
    """

    def test_single_model_thresholds_land_in_run_metadata(self):
        runner = _single_model_runner()

        runner._run_single_split()

        assert runner.logger.metadata["calibration"] == [
            {
                "split": "test",
                "fold": None,
                "seed": 0,
                "thresholds": {"conf_threshold_per_class": [0.2, 0.35]},
            }
        ]


class _Loader:
    """What `_train_seeded_models` reads off a train loader."""

    generator = None
    sampler = None

    def __init__(self, steps):
        self._steps = steps

    def __len__(self):
        return self._steps


class TestSelectedEpochIsRecorded:
    """Each model is scored at its best validation epoch, while test-time
    logs carry the loop-exit epoch, so both are recorded: which epoch a
    reported number came from stays recoverable.
    """

    def test_best_and_last_epoch_land_in_run_metadata(self):
        runner = _runner(n_models_per_split=2)
        runner._model_labels = []
        runner._reset_task_model_optimizer = lambda **kw: None
        runner._save_seed_checkpoint = lambda **kw: None
        runner._store_train_val_predictions = lambda **kw: None
        runner.optimizer = runner.scheduler = None
        results = iter([(4, 9), (2, 9)])

        def _train_loop(**kw):
            best, last = next(results)
            return TrainLoopResult(
                last_train_metrics={},
                best_val_metrics={"loss": 0.1},
                best_state={},
                best_score=0.1,
                last_epoch=last,
                best_epoch=best,
            )

        runner._train_loop = _train_loop

        runner._train_seeded_models(
            train_loader=_Loader(steps=3), val_loader=None, n_models=2
        )

        assert runner.logger.metadata["selected_epochs"] == [
            {"fold": 0, "seed": 0, "best_epoch": 4, "last_epoch": 9},
            {"fold": 0, "seed": 1, "best_epoch": 2, "last_epoch": 9},
        ]


class TestSearchConfigGuards:
    def test_an_empty_grid_is_refused_when_configured(self):
        # An empty `weight_decay_values` would run zero trials and then
        # crash formatting a `None` best score, after the budget was spent.
        with pytest.raises(ValueError, match="weight_decay_values"):
            HPSearchConfig(lr_values=[1e-3], weight_decay_values=[])

    def test_the_searched_optimizer_keeps_its_other_settings(self):
        runner = _runner()
        runner.hp_search_config = HPSearchConfig(
            lr_values=[1e-3], weight_decay_values=[0.0]
        )
        runner.optimizer_config = OptimizerConfig(
            optimizer_class="AdamW", lr=5e-5, weight_decay=0.1, betas=(0.8, 0.9)
        )
        runner.scheduler_config = None
        runner.model = torch.nn.Linear(2, 1)
        runner.initial_model_state = {
            k: v.clone() for k, v in runner.model.state_dict().items()
        }

        runner._apply_hp_search_results({"lr": 1e-3, "weight_decay": 0.0})

        # What `_reset_task_model_optimizer` builds every model from.
        group = runner.optimizer_config.create(runner.model).param_groups[0]
        assert group["lr"] == 1e-3
        assert group["weight_decay"] == 0.0
        assert group["betas"] == (0.8, 0.9)

    def test_a_trial_optimizer_keeps_its_other_settings_too(self):
        runner = _runner()
        runner.hp_search_config = HPSearchConfig(
            lr_values=[1e-3], weight_decay_values=[0.0]
        )
        runner.optimizer_config = OptimizerConfig(
            optimizer_class="AdamW", lr=5e-5, weight_decay=0.1, betas=(0.8, 0.9)
        )
        runner.scheduler_config = None
        runner.model = torch.nn.Linear(2, 1)
        runner.initial_model_state = runner.model.state_dict()
        runner._reset_task_model_optimizer = lambda **kw: None
        groups = []

        def _train_loop(optimizer, **kw):
            groups.append(optimizer.param_groups[0])
            return TrainLoopResult(
                last_train_metrics={},
                best_val_metrics=None,
                best_state=None,
                best_score=0.5,
                last_epoch=0,
                best_epoch=0,
                steps=1,
            )

        runner._train_loop = _train_loop

        runner._hp_search(_Loader(steps=4), _Loader(steps=2))

        (group,) = groups
        assert group["lr"] == 1e-3
        assert group["weight_decay"] == 0.0
        assert group["betas"] == (0.8, 0.9)
