"""A stored interval says what it is over, and its pieces agree.

On nested cohorts `_fold_level_ci95` writes `_seed_ci95` as an interval
over the five outer-fold means while `_seed_std` and `_seed_n` describe
all 60 models, so `t * std / sqrt(n)` over those two would not recompute
the stored width. The unit also differs between blocks (training
randomness on one, test-set variation on the next).

Every interval therefore carries `_ci95_unit`, `_ci95_n` and `_ci95_std`,
with `_ci95 = t(_ci95_n - 1) * _ci95_std / sqrt(_ci95_n)` exactly, and the
validation aggregate takes the same rule as the test blocks.
"""

from types import SimpleNamespace

import numpy as np
import pytest
from scipy.stats import t as student_t

from sepia.runner import OptimizerConfig, Runner
from tests.test_runner import _block_runner, _StubCrossDataset, _StubLogger

#: The production nested layout: 5 outer folds x 4 inner folds, flat.
OUTER = [outer for outer in range(5) for _ in range(4)]
N_SEEDS = 3

_rng = np.random.default_rng(0)
#: One score per (split, flat fold, seed index), plus a per-outer-fold
#: offset so the outer folds genuinely differ from one another.
SCORES = {
    split: _rng.uniform(0.0, 0.1, size=(len(OUTER), N_SEEDS))
    + 0.6
    + 0.05 * np.asarray(OUTER)[:, None]
    for split in ("val", "test", "internal_test", "test_ext")
}


def assert_recomputes(final: dict, stem: str) -> None:
    """`{stem}ci95` is exactly t(n - 1) * std / sqrt(n) of its siblings."""
    n = final[f"{stem}ci95_n"]
    std = final[f"{stem}ci95_std"]
    assert type(n) is int
    assert final[f"{stem}ci95"] == pytest.approx(
        student_t.ppf(0.975, n - 1) * std / np.sqrt(n), rel=1e-12
    )


class _NestedDataset(_StubCrossDataset):
    def __init__(self, outer, **kwargs):
        super().__init__(**kwargs)
        self._outer = outer

    @property
    def outer_folds(self):
        return None if self._outer is None else list(self._outer)


def _kfold_runner(*, outer, nb_folds, external_test_keys=()):
    """A `Runner` ready to `_run_kfold()`: nested when `outer` is given,
    plain k-fold over `nb_folds` folds otherwise. Every score comes from
    `SCORES`, keyed by the split and the model's (fold, seed).
    """
    available = ["train", "val"]
    if external_test_keys:
        available += [f"test_{k}" for k in external_test_keys]
        available.append("internal_test")
    else:
        available.append("test")

    runner = object.__new__(Runner)
    runner.dataset = _NestedDataset(
        outer,
        available_splits=available,
        external_test_keys=list(external_test_keys),
        nb_folds=nb_folds,
    )
    runner.task = SimpleNamespace()
    runner.logger = _StubLogger()
    runner.device = "cpu"
    runner.runner_config = SimpleNamespace(
        n_models_per_split=N_SEEDS,
        save_checkpoint=False,
        store_predictions=False,
        store_train_predictions=False,
        prediction_exclude_keys=[],
        monitor_metric="auroc",
        monitor_mode="max",
    )
    runner.optimizer_config = OptimizerConfig(optimizer_class="AdamW", lr=5e-5)
    runner.hp_search_config = None
    runner._model_labels = []
    runner._selected_epochs = []
    runner._hp_search_trials = []
    runner._hp_search_records = []
    runner._effective_search_steps = None
    runner._dataloader = lambda split, fold=None: (split, fold)
    runner._setup_task_model_optimizer = lambda **kw: None
    runner._setup_task = lambda split, fold: None
    runner._check_fold_label_alphabets = lambda nb_folds: None
    runner._setup_transforms = lambda: None
    runner._setup_augmentations_transform = lambda split, epoch=0: None

    def train(train_loader, val_loader, n_models, fold, log_extra, outer_fold):
        states = []
        for index in range(n_models):
            label = {"fold": fold, "seed": fold * n_models + index}
            if outer_fold is not None:
                label["outer_fold"] = outer_fold
            runner._model_labels.append(label)
            states.append({"fold": fold, "index": index})
        val = [{"auroc": SCORES["val"][fold, i]} for i in range(n_models)]
        return val, states, [0] * n_models

    runner._train_seeded_models = train
    loaded = []
    runner._load_trained_state = loaded.append
    runner._evaluate = lambda loader, split, **kw: {
        "auroc": SCORES[split][loaded[-1]["fold"], loaded[-1]["index"]]
    }
    runner._calibrate_task = lambda val_loader: None
    return runner


def _unit_means(split: str, units: list[int]) -> list[float]:
    """The mean score of each unit, the units given per flat fold."""
    scores = SCORES[split][: len(units)]
    return [
        float(np.mean(scores[np.asarray(units) == u]))
        for u in sorted(set(units))
    ]


class TestSixtyModelNestedRun:
    """5 outer x 4 inner x 3 seeds, the adel / msk_lung_pdl1 /
    impress_her2_pcr layout, with an external test set as her2match is
    scored through adel.
    """

    @pytest.fixture
    def final(self):
        runner = _kfold_runner(
            outer=OUTER, nb_folds=len(OUTER), external_test_keys=("ext",)
        )
        return runner._run_kfold()

    def test_std_and_n_still_describe_every_model(self, final):
        all_models = SCORES["internal_test"].ravel()
        assert final["internal_test_auroc_seed_n"] == 60
        assert type(final["internal_test_auroc_seed_n"]) is int
        assert final["internal_test_auroc_seed_std"] == pytest.approx(
            np.std(all_models, ddof=1)
        )

    @pytest.mark.parametrize(
        "stem,split,unit",
        [
            # Each outer fold scored on its own test fold.
            ("internal_test_auroc_seed_", "internal_test", "outer_folds"),
            # One external set scored by every model: training only.
            ("test_ext_auroc_seed_", "test_ext", "outer_folds_fixed_test"),
            # Each model on its own validation fold.
            ("val_auroc_", "val", "outer_folds"),
        ],
    )
    def test_each_block_is_over_the_five_outer_folds(
        self, final, stem, split, unit
    ):
        assert final[f"{stem}ci95_unit"] == unit
        assert final[f"{stem}ci95_n"] == 5
        assert final[f"{stem}ci95_std"] == pytest.approx(
            np.std(_unit_means(split, OUTER), ddof=1)
        )
        assert_recomputes(final, stem)

    def test_the_primary_test_block_without_externals(self):
        final = _kfold_runner(outer=OUTER, nb_folds=len(OUTER))._run_kfold()

        assert final["test_auroc_seed_ci95_unit"] == "outer_folds"
        assert final["test_auroc_seed_ci95_n"] == 5
        assert final["test_auroc_seed_n"] == 60
        assert_recomputes(final, "test_auroc_seed_")


class TestValidationTakesTheTestRule:
    """The validation aggregate goes over the same units as the test
    blocks beside it (the five outer folds on a nested run), not t(59)
    over all 60 models.
    """

    def test_nested_val_and_test_share_unit_and_count(self):
        final = _kfold_runner(outer=OUTER, nb_folds=len(OUTER))._run_kfold()

        assert (
            final["val_auroc_ci95_unit"]
            == final["test_auroc_seed_ci95_unit"]
            == "outer_folds"
        )
        assert final["val_auroc_ci95_n"] == final["test_auroc_seed_ci95_n"]
        assert final["val_auroc_n"] == final["test_auroc_seed_n"] == 60
        assert final["val_auroc_ci95"] == pytest.approx(
            student_t.ppf(0.975, 4)
            * np.std(_unit_means("val", OUTER), ddof=1)
            / np.sqrt(5)
        )

    def test_plain_kfold_val_and_test_both_go_over_the_folds(self):
        final = _kfold_runner(outer=None, nb_folds=4)._run_kfold()
        folds = list(range(4))

        # The test set is shared by every fold; the val folds are not.
        assert final["test_auroc_seed_ci95_unit"] == "folds_fixed_test"
        assert final["val_auroc_ci95_unit"] == "folds"
        for stem in ("test_auroc_seed_", "val_auroc_"):
            assert final[f"{stem}ci95_n"] == 4
            assert_recomputes(final, stem)
        assert final["val_auroc_ci95_std"] == pytest.approx(
            np.std(_unit_means("val", folds), ddof=1)
        )

    def test_single_split_val_and_test_both_go_over_the_seeds(self):
        runner = object.__new__(Runner)
        runner.logger = _StubLogger()
        runner.dataset = SimpleNamespace(available_splits=["train", "val"])
        runner.runner_config = SimpleNamespace(
            n_models_per_split=N_SEEDS,
            save_checkpoint=False,
            store_predictions=False,
        )
        runner.hp_search_config = None
        runner._model_labels = [{"fold": 0, "seed": s} for s in range(3)]
        runner._setup_task_model_optimizer = lambda **kw: None
        runner._setup_task = lambda split, fold: None
        runner._check_fold_label_alphabets = lambda nb_folds: None
        runner._setup_transforms = lambda: None
        runner._task_metadata = lambda: {}
        runner._dataloader = lambda split, fold=None: (
            None if split == "internal_test" else split
        )
        runner._train_seeded_models = lambda **kw: (
            [{"auroc": v} for v in (0.70, 0.74, 0.75)],
            [{}] * 3,
            [0] * 3,
        )
        runner._evaluate_seeds = lambda **kw: [
            {"auroc": v} for v in (0.80, 0.82, 0.87)
        ]

        final = runner._run_single_split()

        for stem, values in (
            ("auroc_seed_", [0.80, 0.82, 0.87]),
            ("val_auroc_", [0.70, 0.74, 0.75]),
        ):
            assert final[f"{stem}ci95_unit"] == "seeds"
            assert final[f"{stem}ci95_n"] == 3
            assert final[f"{stem}ci95_std"] == pytest.approx(
                np.std(values, ddof=1)
            )
            assert_recomputes(final, stem)


class TestSeedLevelIntervals:
    def test_aggregate_metrics_writes_a_recomputable_seed_interval(self):
        result = Runner._aggregate_metrics(
            [{"dice": 0.80}, {"dice": 0.83}, {"dice": 0.84}], suffix="seed_"
        )

        assert result["dice_seed_ci95_unit"] == "seeds"
        assert result["dice_seed_ci95_n"] == result["dice_seed_n"] == 3
        assert result["dice_seed_ci95_std"] == result["dice_seed_std"]
        assert_recomputes(result, "dice_seed_")

    def test_a_single_model_writes_no_interval_at_all(self):
        result = Runner._aggregate_metrics([{"dice": 0.8}], suffix="seed_")

        assert not any("ci95" in key for key in result)

    def test_unlabelled_models_keep_the_seed_level_interval(self):
        # Labels not parallel to the metrics: nothing to group by.
        runner = _block_runner(per_model=[0.6, 0.7, 0.9], folds=[0, 1])

        result = runner._evaluate_multi_seed_block(
            model_states=[{}] * 3, loader=None, split="test", prefix="test_"
        )

        assert result["test_auroc_seed_ci95_unit"] == "seeds"
        assert result["test_auroc_seed_ci95_n"] == 3
        assert_recomputes(result, "test_auroc_seed_")
