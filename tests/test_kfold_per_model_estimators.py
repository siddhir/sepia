"""K-fold test blocks score each model as it was trained, and report the
estimator their interval is for.

The test blocks run after the fold loop, so without care every model
would be scored under the last fold's task setup: its test loss would
take that fold's class weights (pos_weight 4 applied to fold-0 models
trained with 1). Each model is scored under its own fold's setup. The
label encoder is built once, from fold 0's training split, so a fold
whose training split has other classes would be mislabelled; such a run
is refused before it trains.

With a model dropped on a k-fold run, the mean over the surviving models
differs from the centre of `_seed_ci95`, which is over the fold means.
The bare value is the mean of the fold means; with every fold complete
the two agree and the result is bit-identical. The validation aggregates,
whose value is `val_<k>_mean`, take the same rule.
"""

import numpy as np
import pytest

from sepia.logging import BenchmarkLogger
from sepia.model.offline import OfflineModel
from sepia.runner import DataloaderConfig, OptimizerConfig, Runner, RunnerConfig
from sepia.tasks.tile_classification import TileClassificationTask
from tests.test_checkpoints_per_fold_seed import (
    FEATURE_DIM,
    _FeatureDataset,
    _NoopRawDataset,
)
from tests.test_runner import _StubLogger

NB_SEEDS = 2


class _LabelledFeatureDataset(_FeatureDataset):
    """`_FeatureDataset` with the labels given rather than drawn."""

    def __init__(self, prefix: str, labels: list, seed: int):
        super().__init__([f"{prefix}_{i}" for i in range(len(labels))], seed)
        self._labels = list(labels)

    def get_samples_info(self) -> list[dict]:
        return [{"label": label} for label in self._labels]


class _ImbalancedKFoldDataset:
    """Two folds whose training splits differ in class balance: fold 0's
    is balanced (pos_weight 1), fold 1's has four negatives per positive
    (pos_weight 4). Statistics are computed from the labels, as
    `BenchmarkBaseDataset.get_stats` does.
    """

    is_kfold = True
    nb_folds = 2
    outer_folds = None
    available_splits = ["train", "val", "test"]

    def __init__(self, train_labels=None):
        self.dataset = _NoopRawDataset()
        train_labels = train_labels or {
            0: [0] * 10 + [1] * 10,
            1: [0] * 16 + [1] * 4,
        }
        self._splits = {
            ("train", fold): _LabelledFeatureDataset(
                f"train_f{fold}", labels, seed=10 + fold
            )
            for fold, labels in train_labels.items()
        }
        for fold in train_labels:
            self._splits[("val", fold)] = _LabelledFeatureDataset(
                f"val_f{fold}", [0, 1] * 4, seed=20 + fold
            )
        self._splits[("test", None)] = _LabelledFeatureDataset(
            "test", [0, 1] * 5, seed=30
        )

    def get_split(self, split, fold=None):
        if split == "test":
            return self._splits[("test", None)]
        return self._splits[(split, fold or 0)]

    def get_stats(self, stats_computer, split="train", fold=None):
        return stats_computer.compute(
            self.get_split(split, fold).get_samples_info()
        )


def _runner(tmp_path, dataset) -> Runner:
    task = TileClassificationTask(
        head_config={
            "in_features": FEATURE_DIM,
            "hidden_dims": [4],
            "dropout": 0.0,
        },
        device="cpu",
    )
    return Runner(
        dataset=dataset,
        task=task,
        model=OfflineModel(task=task),
        logger=BenchmarkLogger(experiment_name="kfold", output_dir=tmp_path),
        dataloader_config=DataloaderConfig(batch_size=8, num_workers=0),
        optimizer_config=OptimizerConfig(optimizer_class="Adam", lr=1e-2),
        runner_config=RunnerConfig(
            max_epochs=1,
            nb_steps=10,
            device="cpu",
            monitor_metric="loss",
            monitor_mode="min",
            n_models_per_split=NB_SEEDS,
            store_predictions=False,
        ),
    )


class TestEachModelIsScoredUnderItsOwnFoldsSetup:
    def test_the_test_loss_takes_each_models_own_pos_weight(self, tmp_path):
        runner = _runner(tmp_path, _ImbalancedKFoldDataset())
        seen = []
        real_evaluate = runner._evaluate

        def evaluate(**kwargs):
            if kwargs["split"] == "test":
                seen.append(float(runner.task.loss.pos_weight))
            return real_evaluate(**kwargs)

        runner._evaluate = evaluate

        runner.run()

        # Fold 0's models under pos_weight 1, fold 1's under 4, not every
        # one under the last fold's 4.
        assert seen == [1.0] * NB_SEEDS + [4.0] * NB_SEEDS


class TestFoldsMustShareTheirClasses:
    @pytest.mark.parametrize(
        "fold1",
        [
            pytest.param(["a"] * 10, id="fold-1-lacks-a-class"),
            pytest.param(["a", "b", "c"] * 4, id="fold-1-has-an-extra-class"),
        ],
    )
    def test_a_fold_with_other_classes_is_refused(self, tmp_path, fold1):
        dataset = _ImbalancedKFoldDataset(
            train_labels={0: ["a", "b"] * 6, 1: fold1}
        )
        runner = _runner(tmp_path, dataset)
        trained = []
        runner._train_seeded_models = lambda **kw: trained.append(kw)

        with pytest.raises(ValueError, match="Fold 1's training split"):
            runner.run()
        # Refused before any budget is spent.
        assert trained == []

    def test_numeric_folds_with_other_values_are_refused(self, tmp_path):
        """Numeric labels are compared by value, not by count: {0, 1, 2}
        and {1, 2, 3} would otherwise pass and fold 1's class weights land
        on the wrong classes.
        """
        dataset = _ImbalancedKFoldDataset(
            train_labels={0: [0, 1, 2] * 4, 1: [1, 2, 3] * 4}
        )
        runner = _runner(tmp_path, dataset)
        runner._setup_task_model_optimizer(split="train", fold=0)

        with pytest.raises(ValueError, match=r"classes \[1, 2, 3\]"):
            runner._check_fold_label_alphabets(nb_folds=2)

    def test_numeric_folds_with_the_same_values_pass(self, tmp_path):
        dataset = _ImbalancedKFoldDataset(
            train_labels={0: [0, 1, 2] * 4, 1: [0] * 6 + [1, 2] * 3}
        )
        runner = _runner(tmp_path, dataset)
        runner._setup_task_model_optimizer(split="train", fold=0)
        runner._check_fold_label_alphabets(nb_folds=2)

    def test_folds_with_the_same_classes_pass(self, tmp_path):
        dataset = _ImbalancedKFoldDataset(
            train_labels={0: ["a", "b"] * 6, 1: ["a"] * 9 + ["b"] * 3}
        )
        runner = _runner(tmp_path, dataset)
        runner._setup_task_model_optimizer(split="train", fold=0)
        runner._check_fold_label_alphabets(nb_folds=2)


def _summary_runner(labels: list[dict]) -> Runner:
    runner = object.__new__(Runner)
    runner.logger = _StubLogger()  # type: ignore[assignment]
    runner._model_labels = list(labels)
    return runner


def _kfold_labels(models_per_fold: list[int]) -> list[dict]:
    return [
        {"fold": fold, "seed": fold * 3 + index}
        for fold, n in enumerate(models_per_fold)
        for index in range(n)
    ]


class TestTheBareValueIsTheMeanOfTheFoldMeans:
    def test_a_dropped_model_takes_the_fold_level_estimator(self):
        # Fold 0 lost a model: the mean over the 5 survivors weights fold
        # 1 more than the interval over the two fold means does.
        scores = [0.70, 0.74, 0.78, 0.80, 0.76]
        runner = _summary_runner(_kfold_labels([2, 3]))

        result = runner._summarise_seed_block(
            seed_metrics=[{"auroc": s} for s in scores],
            split="test",
            prefix="test_",
        )

        fold_means = [np.mean(scores[:2]), np.mean(scores[2:])]
        assert result["test_auroc"] == pytest.approx(np.mean(fold_means))
        assert result["test_auroc"] != pytest.approx(np.mean(scores))
        # `_seed_mean`, `_std` and `_n` still describe every model, and
        # the interval is centred on the bare value's estimator.
        assert result["test_auroc_seed_mean"] == pytest.approx(np.mean(scores))
        assert result["test_auroc_seed_n"] == 5
        assert result["test_auroc_seed_ci95_n"] == 2
        assert result["test_auroc_seed_ci95_std"] == pytest.approx(
            np.std(fold_means, ddof=1)
        )
        # What the leaderboard reads is what the epoch log says.
        assert runner.logger.epochs[-1][2]["auroc"] == result["test_auroc"]

    def test_a_dropped_model_on_nested_folds_takes_the_outer_fold_means(self):
        labels = [
            {"fold": 0, "seed": 0, "outer_fold": 0},
            {"fold": 1, "seed": 3, "outer_fold": 0},
            {"fold": 1, "seed": 4, "outer_fold": 0},
            {"fold": 2, "seed": 6, "outer_fold": 1},
        ]
        scores = [0.6, 0.7, 0.8, 0.9]
        runner = _summary_runner(labels)

        result = runner._summarise_seed_block(
            seed_metrics=[{"auroc": s} for s in scores],
            split="test",
            prefix="test_",
            shared_eval_set=False,
        )

        assert result["test_auroc"] == pytest.approx(
            np.mean([np.mean(scores[:3]), 0.9])
        )

    @pytest.mark.parametrize("models_per_fold", [[3, 3, 3, 3, 3], [1, 1]])
    def test_balanced_folds_are_bit_identical_to_the_mean_over_models(
        self, models_per_fold
    ):
        rng = np.random.default_rng(0)
        n = sum(models_per_fold)
        metrics = [
            {"auroc": float(a), "loss": float(b)}
            for a, b in rng.uniform(size=(n, 2))
        ]
        runner = _summary_runner(_kfold_labels(models_per_fold))

        result = runner._summarise_seed_block(
            seed_metrics=metrics, split="test", prefix="test_"
        )

        for key in ("auroc", "loss"):
            # `==`, not approx: today's value, to the last bit.
            assert result[f"test_{key}"] == float(
                np.mean([m[key] for m in metrics])
            )
            assert result[f"test_{key}"] == result[f"test_{key}_seed_mean"]

    def test_a_single_split_is_untouched(self):
        scores = [0.7, 0.8, 0.75]
        runner = _summary_runner([{"fold": 0, "seed": s} for s in range(3)])

        result = runner._summarise_seed_block(
            seed_metrics=[{"auroc": s} for s in scores],
            split="test",
            prefix="test_",
        )

        assert result["test_auroc"] == float(np.mean(scores))


class TestTheValidationAggregateTakesTheSameRule:
    def test_a_dropped_model_takes_the_fold_level_mean(self):
        scores = [0.70, 0.74, 0.78, 0.80, 0.76]
        runner = _summary_runner(_kfold_labels([2, 3]))

        result = runner._aggregate_over_units(
            [{"auroc": s} for s in scores], shared_eval_set=False
        )

        fold_means = [np.mean(scores[:2]), np.mean(scores[2:])]
        assert result["auroc_mean"] == pytest.approx(np.mean(fold_means))
        assert result["auroc_mean"] != pytest.approx(np.mean(scores))
        assert result["auroc_n"] == 5
        assert result["auroc_ci95_n"] == 2
        assert result["auroc_ci95_unit"] == "folds"

    @pytest.mark.parametrize("models_per_fold", [[3, 3, 3, 3, 3], [1, 1]])
    def test_balanced_folds_are_bit_identical(self, models_per_fold):
        rng = np.random.default_rng(1)
        n = sum(models_per_fold)
        metrics = [
            {"auroc": float(a), "loss": float(b)}
            for a, b in rng.uniform(size=(n, 2))
        ]
        runner = _summary_runner(_kfold_labels(models_per_fold))

        result = runner._aggregate_over_units(metrics, shared_eval_set=False)

        for key in ("auroc", "loss"):
            # `==`, not approx: today's value, to the last bit.
            assert result[f"{key}_mean"] == float(
                np.mean([m[key] for m in metrics])
            )

    def test_a_single_split_is_untouched(self):
        scores = [0.7, 0.8, 0.75]
        runner = _summary_runner([{"fold": 0, "seed": s} for s in range(3)])

        result = runner._aggregate_over_units([{"auroc": s} for s in scores])

        assert result["auroc_mean"] == float(np.mean(scores))
