"""The lr search selects under the protocol it selects for.

The models the chosen lr is used for train under cosine with warm-up,
validate every epoch, stop early and are restored to their best epoch, so
a trial must not train at a constant lr with no warm-up and no
validation, be scored once on its last iterate, or start from whatever
RNG state the previous trial left behind. These tests run the real
`Runner._hp_search` and `_train_loop` on a small feature dataset and pin
that a trial:

- is scheduled like final training, with the warm-up scaled to its horizon;
- validates on the val loader every epoch, under the same patience;
- is scored on its best epoch, not its last;
- is reseeded, so two trials at one lr are the same run;
- is, when its horizon is the full budget, exactly the first seeded model;

and that a search with no finite score anywhere stops with a clear error
rather than a `TypeError` on formatting `None`. On
k-fold data every trial runs on every fold of its group and the lr is
picked on the mean over them, not on the first fold.
"""

import math

import pytest
import torch

from sepia.datasets.statistics import LabelStats
from sepia.logging import BenchmarkLogger
from sepia.model.offline import OfflineModel
from sepia.runner import (
    DataloaderConfig,
    HPSearchConfig,
    OptimizerConfig,
    Runner,
    RunnerConfig,
    SchedulerConfig,
)
from sepia.tasks.tile_classification import TileClassificationTask
from tests.test_checkpoints_per_fold_seed import (
    CLASS_NAMES,
    FEATURE_DIM,
    _FeatureDataset,
    _KFoldDataset,
    _NoopRawDataset,
)

#: 24 train samples at batch size 4.
STEPS_PER_EPOCH = 6


class _SplitDataset:
    """A single-split `BenchmarkBaseDataset` stand-in: train/val/test."""

    is_kfold = False
    available_splits = ["train", "val", "test"]

    def __init__(self):
        self.dataset = _NoopRawDataset()
        self._splits = {
            "train": _FeatureDataset([f"train_{i}" for i in range(24)], 20),
            "val": _FeatureDataset([f"val_{i}" for i in range(8)], 21),
            "test": _FeatureDataset([f"test_{i}" for i in range(8)], 22),
        }

    def get_split(self, split, fold=None):
        return self._splits[split]

    def get_stats(self, stats_computer=None, split="train", fold=None):
        return LabelStats(
            nb_classes=2,
            class_counts=torch.tensor([12, 12]),
            class_weights=torch.tensor([1.0, 1.0]),
            label_to_idx={name: i for i, name in enumerate(CLASS_NAMES)},
            idx_to_label=list(CLASS_NAMES),
        )


def _runner(
    tmp_path,
    *,
    lr_values,
    max_epochs=3,
    nb_steps=100,
    warmup_steps=10,
    patience=None,
    dataset=None,
    n_models=1,
):
    # Dropout, so a trial that is not reseeded draws other masks.
    task = TileClassificationTask(
        head_config={
            "in_features": FEATURE_DIM,
            "hidden_dims": [16],
            "dropout": 0.5,
        },
        device="cpu",
    )
    return Runner(
        dataset=dataset if dataset is not None else _SplitDataset(),
        task=task,
        model=OfflineModel(task=task),
        logger=BenchmarkLogger(experiment_name="search", output_dir=tmp_path),
        dataloader_config=DataloaderConfig(batch_size=4, num_workers=0),
        optimizer_config=OptimizerConfig(
            optimizer_class="AdamW", lr=1e-3, weight_decay=0.0
        ),
        runner_config=RunnerConfig(
            max_epochs=max_epochs,
            nb_steps=nb_steps,
            device="cpu",
            monitor_metric="loss",
            monitor_mode="min",
            early_stopping_patience=patience,
            n_models_per_split=n_models,
        ),
        scheduler_config=SchedulerConfig(
            scheduler_class="CosineAnnealingLR",
            warmup_steps=warmup_steps,
            extra_params={"eta_min": 0.0},
        ),
        hp_search_config=HPSearchConfig(
            lr_values=list(lr_values), weight_decay_values=[0.0]
        ),
    )


def _search(runner):
    """What `_run_single_split` does up to and including the search."""
    runner._setup_task_model_optimizer(split="train")
    runner._setup_transforms()
    train_loader = runner._dataloader(split="train")
    val_loader = runner._dataloader(split="val")
    best = runner._hp_search(train_loader, val_loader)
    return best, train_loader, val_loader


def _spy_train_loop(runner):
    calls = []
    real = runner._train_loop

    def spy(**kwargs):
        calls.append(kwargs)
        return real(**kwargs)

    runner._train_loop = spy
    return calls


def _script_val_scores(runner, scores):
    """Replace the val scoring with `scores`, one per validation pass."""
    remaining = iter(scores)
    runner._evaluate = lambda **kw: {"loss": next(remaining)}


class TestATrialIsTrainedLikeTheFinalRun:
    def test_it_gets_the_final_schedule_with_a_scaled_warm_up(self, tmp_path):
        # 20 trial steps (nb_steps // 5) against 100 final ones: the 10
        # warm-up steps shrink to 2, and the cosine spans the other 18.
        runner = _runner(
            tmp_path, lr_values=[1e-3, 1e-4], max_epochs=50, nb_steps=100
        )
        calls = _spy_train_loop(runner)

        _search(runner)

        assert len(calls) == 2
        for call in calls:
            scheduler = call["scheduler"]
            assert isinstance(scheduler, torch.optim.lr_scheduler.SequentialLR)
            assert scheduler._milestones == [2]
            warmup, cosine = scheduler._schedulers
            assert warmup.total_iters == 2
            assert cosine.T_max == 18
        assert runner._effective_search_steps == 20
        assert runner._search_warmup_steps == 2

    def test_a_full_budget_trial_keeps_the_final_warm_up(self, tmp_path):
        # 2 epochs x 6 steps binds both the trial and final training.
        runner = _runner(
            tmp_path, lr_values=[1e-3], max_epochs=2, warmup_steps=5
        )
        calls = _spy_train_loop(runner)

        _search(runner)

        assert runner._effective_search_steps == 2 * STEPS_PER_EPOCH
        assert runner._search_warmup_steps == 5
        assert calls[0]["scheduler"]._milestones == [5]

    def test_it_validates_on_the_val_loader_every_epoch(self, tmp_path):
        runner = _runner(tmp_path, lr_values=[1e-3], max_epochs=3)
        calls = _spy_train_loop(runner)
        splits = []
        real_evaluate = runner._evaluate

        def evaluate(**kw):
            splits.append(kw["split"])
            return real_evaluate(**kw)

        runner._evaluate = evaluate

        _, _, val_loader = _search(runner)

        assert calls[0]["val_loader"] is val_loader
        # No state is cloned for a trial; only its score and epoch count.
        assert calls[0]["track_best_state"] is False
        assert splits == ["val"] * 3

    def test_it_stops_at_the_configured_patience(self, tmp_path):
        # Epoch 1 does not improve on epoch 0, so patience 1 stops the
        # trial there and the 0.1 of epoch 2 is never seen.
        runner = _runner(tmp_path, lr_values=[1e-3], max_epochs=3, patience=1)
        _script_val_scores(runner, [0.5, 0.6, 0.1])

        _search(runner)

        (trial,) = runner._hp_search_trials
        assert trial["val_loss"] == 0.5
        assert trial["best_epoch"] == 0
        assert trial["steps"] == 2 * STEPS_PER_EPOCH


class TestTrialPatienceIsScaledLikeTheWarmUp:
    """Patience counts epochs, and a fifth-budget trial runs a fifth of the
    final epochs, so an unscaled patience could never fire in a trial
    whose final run can stop early.
    """

    def test_a_fifth_budget_trial_gets_a_fifth_of_the_patience(self, tmp_path):
        # Final: 50 epochs x 6 = 300 steps. Trial: 300 // 5 = 60 steps,
        # 10 epochs. Patience 10 -> 2.
        runner = _runner(
            tmp_path,
            lr_values=[1e-3],
            max_epochs=50,
            nb_steps=300,
            patience=10,
        )
        calls = _spy_train_loop(runner)
        # Epoch 0 is best, so the trial stops after two epochs without
        # improvement; at patience 10 it would run all of its 10 epochs.
        _script_val_scores(runner, [0.5] + [0.9] * 20)

        _search(runner)

        assert calls[0]["patience"] == 2
        assert runner._search_patience == 2
        (trial,) = runner._hp_search_trials
        assert trial["steps"] == 3 * STEPS_PER_EPOCH

    def test_it_rounds_up_and_never_goes_below_one(self, tmp_path):
        # Trial 20 of 100 final steps: 7 * 0.2 = 1.4 -> 2; 1 * 0.2 -> 1.
        for patience, expected in ((7, 2), (1, 1), (5, 1)):
            runner = _runner(
                tmp_path,
                lr_values=[1e-3],
                max_epochs=50,
                nb_steps=100,
                patience=patience,
            )
            _search(runner)
            assert runner._search_patience == expected

    def test_off_stays_off(self, tmp_path):
        runner = _runner(
            tmp_path,
            lr_values=[1e-3],
            max_epochs=50,
            nb_steps=100,
            patience=None,
        )
        calls = _spy_train_loop(runner)
        _search(runner)
        assert calls[0]["patience"] is None
        assert runner._search_patience is None

    @pytest.mark.parametrize("patience", [1, 3, 15, 30])
    def test_a_full_budget_trial_keeps_the_final_patience(
        self, tmp_path, patience
    ):
        # Where max_epochs binds the trial and final training alike
        # (her2_ihc_40x, endonuke, rumc_nuclei), nothing changes.
        runner = _runner(
            tmp_path,
            lr_values=[1e-3],
            max_epochs=2,
            nb_steps=10_000,
            patience=patience,
        )
        calls = _spy_train_loop(runner)
        _search(runner)
        assert calls[0]["patience"] == patience
        assert runner._search_patience == patience

    def test_the_record_carries_it(self, tmp_path):
        runner = _runner(
            tmp_path,
            lr_values=[1e-3],
            max_epochs=50,
            nb_steps=300,
            patience=10,
        )
        best, _, _ = _search(runner)
        runner._log_hp_search(best)
        record = runner.logger.run_metadata["hp_search"]
        assert record["search_early_stopping_patience"] == 2

    def test_final_training_keeps_the_configured_patience(self, tmp_path):
        runner = _runner(
            tmp_path,
            lr_values=[1e-3],
            max_epochs=50,
            nb_steps=300,
            patience=10,
        )
        _, train_loader, val_loader = _search(runner)
        _script_val_scores(runner, [0.5] + [0.9] * 20)
        optimizer = torch.optim.SGD(runner.model.parameters(), lr=0.0)

        result = runner._train_loop(
            train_loader=train_loader,
            val_loader=val_loader,
            optimizer=optimizer,
            scheduler=None,
            max_steps=300,
            log_phase_train=None,
            log_phase_val=None,
        )

        # Epoch 0 plus ten without improvement.
        assert result.last_epoch == 10


class TestATrialIsScoredOnItsBestEpoch:
    def test_the_best_epoch_not_the_last_decides(self, tmp_path):
        # By last epoch the second lr wins (0.4 < 0.9); by best epoch the
        # first does (0.2 < 0.4), and the best epoch is what final
        # training restores.
        runner = _runner(tmp_path, lr_values=[1e-3, 1e-4], max_epochs=3)
        _script_val_scores(runner, [0.5, 0.2, 0.9, 0.4, 0.4, 0.4])

        best, _, _ = _search(runner)

        assert best == {"lr": 1e-3, "weight_decay": 0.0}
        assert runner._hp_search_trials == [
            {
                "lr": 1e-3,
                "weight_decay": 0.0,
                "val_loss": 0.2,
                "best_epoch": 1,
                "steps": 3 * STEPS_PER_EPOCH,
            },
            {
                "lr": 1e-4,
                "weight_decay": 0.0,
                "val_loss": 0.4,
                "best_epoch": 0,
                "steps": 3 * STEPS_PER_EPOCH,
            },
        ]

    def test_the_record_carries_the_horizon_and_the_warm_up(self, tmp_path):
        runner = _runner(
            tmp_path, lr_values=[1e-3, 1e-4], max_epochs=50, nb_steps=100
        )
        best, _, _ = _search(runner)

        runner._log_hp_search(best)

        record = runner.logger.run_metadata["hp_search"]
        assert record["effective_search_steps"] == 20
        assert record["search_warmup_steps"] == 2
        assert [set(t) for t in record["trials"]] == [
            {"lr", "weight_decay", "val_loss", "best_epoch", "steps"}
        ] * 2
        assert all(t["steps"] == 20 for t in record["trials"])


class TestTrialsAreReseeded:
    def test_two_trials_at_one_lr_are_the_same_run(self, tmp_path):
        # Shuffled batches and dropout both draw from RNG state the first
        # trial would otherwise have advanced.
        runner = _runner(tmp_path, lr_values=[1e-2, 1e-2], max_epochs=3)

        _search(runner)

        first, second = runner._hp_search_trials
        assert first == second

    def test_trials_are_the_same_run_with_persistent_workers(self, tmp_path):
        # Persistent workers build a loader's iterator once, and torch draws
        # the worker base seed from the loader's generator only then. If
        # the shuffle shared that generator, the first pass after a reseed
        # would shuffle differently from every later one, and the first
        # trial would train on another data order than the rest.
        runner = _runner(tmp_path, lr_values=[1e-2] * 3, max_epochs=3)
        runner.dataloader_config = DataloaderConfig(
            batch_size=4, num_workers=2, persistent_workers=True
        )

        _search(runner)

        first, second, third = runner._hp_search_trials
        assert first == second == third

    @pytest.mark.parametrize("num_workers", [0, 2])
    def test_a_full_budget_trial_is_the_first_seeded_model(
        self, tmp_path, num_workers
    ):
        # Same init, data order, dropout, schedule, validation and
        # selection: the trial at the chosen lr and seed 0 of final
        # training are one run, and score identically -- with persistent
        # workers too, where the final loader is the one the trial used.
        runner = _runner(
            tmp_path, lr_values=[1e-2], max_epochs=3, warmup_steps=4
        )
        runner.dataloader_config = DataloaderConfig(
            batch_size=4, num_workers=num_workers
        )

        final = runner.run()

        (trial,) = runner.logger.run_metadata["hp_search"]["trials"]
        (selected,) = runner.logger.run_metadata["selected_epochs"]
        assert trial["val_loss"] == final["val_loss"]
        assert trial["best_epoch"] == selected["best_epoch"]


class TestNaNScores:
    def test_a_trial_that_is_never_finite_ranks_last(self, tmp_path):
        runner = _runner(tmp_path, lr_values=[1e-3, 1e-4], max_epochs=2)
        nan = float("nan")
        _script_val_scores(runner, [nan, nan, 0.7, 0.8])

        best, _, _ = _search(runner)

        assert best["lr"] == 1e-4
        never_finite = runner._hp_search_trials[0]
        assert math.isnan(never_finite["val_loss"])
        assert never_finite["best_epoch"] is None

    def test_a_search_with_no_finite_score_says_so(self, tmp_path):
        runner = _runner(tmp_path, lr_values=[1e-3, 1e-4], max_epochs=2)
        _script_val_scores(runner, [float("nan")] * 4)

        with pytest.raises(RuntimeError, match="finite val_loss"):
            _search(runner)


class TestEveryFoldIsSearched:
    """Plain k-fold shares the nested path: one group of every fold."""

    @staticmethod
    def _kfold_runner(tmp_path, val_scores):
        # Two folds x two lrs, one epoch each: the val passes run fold 0
        # (lr 1e-3, 1e-4), then fold 1 (lr 1e-3, 1e-4).
        runner = _runner(
            tmp_path,
            lr_values=[1e-3, 1e-4],
            max_epochs=1,
            dataset=_KFoldDataset(),
            n_models=3,
        )
        runner._setup_task_model_optimizer(split="train", fold=0)
        runner._setup_transforms()
        _script_val_scores(runner, val_scores)
        return runner

    def test_the_lr_with_the_best_mean_wins_not_fold_0s(self, tmp_path):
        # Fold 0 alone picks 1e-3 (0.3 < 0.4); the mean picks 1e-4
        # (0.45 < 0.6).
        runner = self._kfold_runner(tmp_path, [0.3, 0.4, 0.9, 0.5])
        resets = []
        real_reset = runner._reset_task_model_optimizer

        def reset(**kw):
            resets.append((kw["fold"], kw["seed"]))
            real_reset(**kw)

        runner._reset_task_model_optimizer = reset

        runner._search_lr(folds=[0, 1], outer_fold=None)

        assert runner.optimizer_config.lr == 1e-4
        # Each fold's trials start from that fold's first seeded model.
        assert resets == [(0, 0), (0, 0), (1, 3), (1, 3)]
        record = runner.logger.run_metadata["hp_search"]
        assert record["selected"] == {"lr": 1e-4, "weight_decay": 0.0}
        assert record["folds"] == [0, 1]
        assert [b["fold"] for b in record["budget_per_fold"]] == [0, 1]
        assert [t["val_loss"] for t in record["trials"]] == [
            pytest.approx(0.6),
            pytest.approx(0.45),
        ]
        assert [
            [f["val_loss"] for f in t["per_fold"]] for t in record["trials"]
        ] == [[0.3, 0.9], [0.4, 0.5]]

    def test_an_lr_never_finite_on_one_fold_ranks_last(self, tmp_path):
        # 1e-3 is best on fold 0 but has no finite epoch on fold 1, so it
        # has no mean to rank on.
        runner = self._kfold_runner(tmp_path, [0.1, 0.4, float("nan"), 0.5])

        runner._search_lr(folds=[0, 1], outer_fold=None)

        assert runner.optimizer_config.lr == 1e-4
        assert math.isnan(runner._hp_search_trials[0]["val_loss"])
