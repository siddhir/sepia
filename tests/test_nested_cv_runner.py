"""`Runner._run_kfold` on nested folds: the test fold rotates too.

On a nested manifest every fold carries the test part of its outer fold.
Three things then have to hold that a fixed test set gave for free:

- a model is scored on the test fold it was held out from, never on one
  its training or validation data covered;
- the learning rate is searched once per outer fold, on every one of that
  outer fold's inner folds and from the configured optimizer, so no outer
  fold's choice depends on another's (whose train/val holds its test
  samples), and picked on the mean over those inner folds;
- the interval is taken over the outer-fold means, the unit that is
  resampled.
"""

from types import SimpleNamespace

import pytest

from sepia.runner import OptimizerConfig, Runner
from tests.test_runner import (
    _StubCrossDataset,
    _StubLogger,
    _StubModel,
)

#: Three outer folds of two inner folds each, listed flat.
OUTER = [0, 0, 1, 1, 2, 2]


class _NestedDataset(_StubCrossDataset):
    @property
    def outer_folds(self):
        return list(OUTER)


def _nested_runner(*, external_test_keys=(), hp_search=False, n_models=2):
    available = ["train", "val"]
    if external_test_keys:
        available += [f"test_{k}" for k in external_test_keys]
        available.append("internal_test")
    else:
        available.append("test")

    runner = object.__new__(Runner)
    runner.dataset = _NestedDataset(
        available_splits=available,
        external_test_keys=list(external_test_keys),
        nb_folds=len(OUTER),
    )
    runner.task = SimpleNamespace()
    runner.model = _StubModel()
    runner.logger = _StubLogger()
    runner.device = "cpu"
    runner.runner_config = SimpleNamespace(
        n_models_per_split=n_models,
        save_checkpoint=False,
        store_predictions=False,
        store_train_predictions=False,
        prediction_exclude_keys=[],
        monitor_metric="auroc",
        monitor_mode="max",
    )
    runner.optimizer_config = OptimizerConfig(optimizer_class="AdamW", lr=5e-5)
    runner.hp_search_config = (
        SimpleNamespace(
            lr_values=[1e-3, 1e-4],
            weight_decay_values=[0.0],
            nb_search_steps=10,
        )
        if hp_search
        else None
    )
    runner._model_labels = []
    runner._selected_epochs = []
    runner._hp_search_trials = []
    runner._hp_search_records = []
    runner._effective_search_steps = None
    runner._search_warmup_steps = None
    runner._search_patience = None

    # A loader is a label: which split, and which fold it was asked for.
    runner._dataloader = lambda split, fold=None: (split, fold)
    runner._setup_task_model_optimizer = lambda **kw: runner.setups.append(
        kw.get("fold")
    )
    runner.setups = []
    runner._setup_task = lambda split, fold: None
    runner._check_fold_label_alphabets = lambda nb_folds: None
    runner._setup_transforms = lambda: None
    runner._setup_augmentations_transform = lambda split, epoch=0: None

    runner.trained_lrs = {}

    def train(train_loader, val_loader, n_models, fold, log_extra, outer_fold):
        # What the real method records, in the same shape.
        assert train_loader == ("train", fold) and val_loader == ("val", fold)
        runner.trained_lrs[fold] = runner.optimizer_config.lr
        states = []
        for model_idx in range(n_models):
            seed = fold * n_models + model_idx
            runner._model_labels.append({
                "fold": fold,
                "seed": seed,
                "outer_fold": outer_fold,
            })
            states.append({"scale": float(seed), "fold": fold})
        return [{"auroc": 0.5}] * n_models, states, [0] * n_models

    runner._train_seeded_models = train

    # Scoring: record which trained fold met which loader.
    runner.scored = []
    loaded = []
    runner._load_trained_state = loaded.append

    def evaluate(loader, split, log_phase, log_epoch, capture=None, **kw):
        runner.scored.append((split, loaded[-1]["fold"], loader))
        return {"auroc": 0.1 * OUTER[loaded[-1]["fold"]]}

    runner._evaluate = evaluate
    runner._calibrate_task = lambda val_loader: None
    return runner


@pytest.mark.parametrize(
    "external_test_keys,split", [((), "test"), (("ext",), "internal_test")]
)
def test_each_model_is_scored_on_the_test_fold_it_was_held_out_from(
    external_test_keys, split
):
    runner = _nested_runner(external_test_keys=external_test_keys)

    runner._run_kfold()

    rotating = [s for s in runner.scored if s[0] == split]
    assert len(rotating) == len(OUTER) * 2
    for _, trained_fold, (loader_split, loader_fold) in rotating:
        assert loader_split == split
        assert OUTER[loader_fold] == OUTER[trained_fold]


def test_an_external_test_set_is_scored_by_every_model():
    runner = _nested_runner(external_test_keys=("ext",))

    runner._run_kfold()

    external = [s for s in runner.scored if s[0] == "test_ext"]
    assert sorted(fold for _, fold, _ in external) == sorted(
        f for f in range(len(OUTER)) for _ in range(2)
    )
    assert {loader for _, _, loader in external} == {("test_ext", None)}


def test_the_headline_is_the_mean_over_outer_folds():
    runner = _nested_runner()

    final = runner._run_kfold()

    # Outer-fold scores 0.0, 0.1 and 0.2, two inner folds x two seeds each.
    assert final["test_auroc"] == pytest.approx(0.1)
    assert final["test_auroc_seed_n"] == 12.0
    # SD 0.1 over the three outer-fold means.
    assert final["test_auroc_seed_ci95"] == pytest.approx(
        4.3027 * 0.1 / 3**0.5, rel=1e-3
    )


def test_the_run_records_the_outer_fold_of_every_fold():
    runner = _nested_runner()

    runner._run_kfold()

    assert runner.logger.metadata["nested_cv"] == {
        "nb_outer_folds": 3,
        "outer_fold_of_fold": OUTER,
    }


#: Per flat fold, the best val auroc of lr 1e-3 and of lr 1e-4. In every
#: outer fold the first inner fold alone would pick a different lr from the
#: mean over both: the mean picks 1e-4 on outer folds 0 and 2, 1e-3 on 1.
TRIAL_SCORES = {
    0: (0.7, 0.6),
    1: (0.5, 0.8),
    2: (0.5, 0.9),
    3: (0.9, 0.3),
    4: (0.6, 0.5),
    5: (0.4, 0.9),
}


def test_the_lr_is_searched_on_every_inner_fold_of_each_outer_fold():
    runner = _nested_runner(hp_search=True)
    searched = []

    def trials(train_loader, val_loader, fold):
        searched.append((
            train_loader,
            val_loader,
            fold,
            runner.optimizer_config.lr,
        ))
        runner._effective_search_steps = 10 + fold
        runner._search_warmup_steps = 0
        return [
            {
                "lr": lr,
                "weight_decay": 0.0,
                "val_auroc": score,
                "best_epoch": fold,
                "steps": 10,
            }
            for lr, score in zip([1e-3, 1e-4], TRIAL_SCORES[fold], strict=True)
        ]

    runner._run_search_trials = trials

    runner._run_kfold()

    # Every inner fold, and from the configured lr each time rather than
    # from the previous outer fold's winner.
    assert searched == [
        (("train", fold), ("val", fold), fold, 5e-5) for fold in range(6)
    ]
    # The task is set up on each outer fold's first fold before it searches.
    assert runner.setups[1:] == [0, 2, 4]
    # Every fold trains at its own outer fold's choice: the best MEAN.
    chosen = {0: 1e-4, 1: 1e-3, 2: 1e-4}
    assert runner.trained_lrs == {
        f: pytest.approx(chosen[OUTER[f]]) for f in range(len(OUTER))
    }
    record = runner.logger.metadata["hp_search"]
    assert "selected" not in record
    searches = record["per_outer_fold"]
    assert [r["outer_fold"] for r in searches] == [0, 1, 2]
    assert [r["folds"] for r in searches] == [[0, 1], [2, 3], [4, 5]]
    assert [r["selected"]["lr"] for r in searches] == [
        pytest.approx(chosen[outer]) for outer in range(3)
    ]
    assert searches[1]["budget_per_fold"] == [
        {
            "fold": fold,
            "effective_search_steps": 10 + fold,
            "search_warmup_steps": 0,
            "search_early_stopping_patience": None,
        }
        for fold in (2, 3)
    ]
    assert searches[1]["trials"] == [
        {
            "lr": 1e-3,
            "weight_decay": 0.0,
            "val_auroc": pytest.approx(0.7),
            "per_fold": [
                {"fold": 2, "val_auroc": 0.5, "best_epoch": 2, "steps": 10},
                {"fold": 3, "val_auroc": 0.9, "best_epoch": 3, "steps": 10},
            ],
        },
        {
            "lr": 1e-4,
            "weight_decay": 0.0,
            "val_auroc": pytest.approx(0.6),
            "per_fold": [
                {"fold": 2, "val_auroc": 0.9, "best_epoch": 2, "steps": 10},
                {"fold": 3, "val_auroc": 0.3, "best_epoch": 3, "steps": 10},
            ],
        },
    ]
