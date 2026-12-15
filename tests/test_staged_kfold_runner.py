"""A plain k-fold run split over several jobs (`StagedRun`).

A large backbone on a large cohort can need more time in one job than a
cluster's wall-time limit allows. Split by fold -- one search job per
fold, one train job per fold, one score job -- it has to come out as the
run it replaces:

- the lr is chosen from every fold's trials, on their mean, as
  `_search_lr` chooses it, and every fold trains at that choice;
- the score stage scores the same models in the same order, so the
  result, its interval and its records are the unsplit run's;
- a stage refuses to run on part of the folds rather than choose or score
  from a subset.
"""

import json
from types import SimpleNamespace

import pytest

from sepia.runner import OptimizerConfig, Runner, StagedRun
from tests.test_nested_cv_runner import _NestedDataset
from tests.test_runner import _StubCrossDataset, _StubLogger, _StubModel

NB_FOLDS = 3
N_MODELS = 2
#: Per fold, the best val auroc of lr 1e-3 and of lr 1e-4. Fold 0 alone
#: would pick 1e-3; the mean over the folds picks 1e-4.
TRIAL_SCORES = {0: (0.9, 0.6), 1: (0.4, 0.8), 2: (0.5, 0.6)}


class _DeviceModel(_StubModel):
    """Records where it was moved, as `nn.Module.to` would place it."""

    def __init__(self):
        super().__init__()
        self.device = "cpu"

    def to(self, device):
        self.device = device
        return self


def _runner(staged=None, dataset=None, hp_search=True):
    runner = object.__new__(Runner)
    runner.dataset = dataset or _StubCrossDataset(
        available_splits=["train", "val", "test"],
        external_test_keys=[],
        nb_folds=NB_FOLDS,
    )
    runner.staged = staged
    runner.task = SimpleNamespace()
    runner.model = _DeviceModel()
    runner.logger = _StubLogger()
    runner.device = "cuda"
    runner.runner_config = SimpleNamespace(
        n_models_per_split=N_MODELS,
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

    runner._dataloader = lambda split, fold=None: (split, fold)
    runner._setup_task_model_optimizer = lambda **kw: None
    runner._setup_task = lambda split, fold: None
    runner._setup_augmentations_transform = lambda split, epoch=0: None
    runner._check_fold_label_alphabets = lambda nb_folds: None
    runner._setup_transforms = lambda: None

    runner.searched = []

    def trials(train_loader, val_loader, fold):
        runner.searched.append(fold)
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

    runner.trained = {}

    def train(
        train_loader, val_loader, n_models, fold, log_extra, outer_fold=None
    ):
        assert train_loader == ("train", fold) and val_loader == ("val", fold)
        lr = runner.optimizer_config.lr
        runner.trained[fold] = lr
        states, metrics = [], []
        for model_idx in range(n_models):
            seed = fold * n_models + model_idx
            runner._model_labels.append({"fold": fold, "seed": seed})
            runner._selected_epochs.append({
                "fold": fold,
                "seed": seed,
                "best_epoch": seed,
                "last_epoch": seed + 1,
            })
            # What a model scores on test follows from its fold, seed and lr.
            states.append({"scale": 0.5 + 0.01 * seed + lr, "fold": fold})
            metrics.append({"auroc": 0.6 + 0.02 * seed})
        return metrics, states, [0] * n_models

    runner._train_seeded_models = train

    loaded = []
    runner._load_trained_state = loaded.append

    def evaluate(loader, split, log_phase, log_epoch, capture=None, **kw):
        runner.scored_on.append(runner.model.device)
        return {"auroc": loaded[-1]["scale"]}

    runner.scored_on = []

    runner._evaluate = evaluate
    runner._calibrate_task = lambda val_loader: None
    return runner


def _staged_run(tmp_path, nb_folds=NB_FOLDS, hp_search=True):
    """Every stage, each on a fresh runner as its own job would be."""
    stage_dir = str(tmp_path / "stages")
    jobs = []
    if hp_search:
        for fold in range(nb_folds):
            runner = _runner(StagedRun("search", stage_dir, fold))
            assert runner.run() == {}
            jobs.append(runner)
    for fold in range(nb_folds):
        runner = _runner(
            StagedRun("train", stage_dir, fold), hp_search=hp_search
        )
        assert runner.run() == {}
        jobs.append(runner)
    scorer = _runner(StagedRun("score", stage_dir), hp_search=hp_search)
    final = scorer.run()
    return final, scorer, jobs


def test_the_split_run_is_the_unsplit_run(tmp_path):
    whole = _runner()
    expected = whole._run_kfold()

    final, scorer, jobs = _staged_run(tmp_path)

    assert final == expected
    assert scorer.logger.final == whole.logger.final
    assert scorer.logger.metric_samples == whole.logger.metric_samples
    assert (
        scorer.logger.metadata["hp_search"]
        == whole.logger.metadata["hp_search"]
    )
    # The real `_train_seeded_models` logs these as it goes; the stub only
    # records them, so the unsplit run's record is its attribute.
    assert scorer.logger.metadata["selected_epochs"] == whole._selected_epochs
    assert scorer._model_labels == whole._model_labels
    # Only the score stage writes a result; every job closes its logger.
    assert all(job.logger.final is None for job in jobs)
    assert all(job.logger.closed for job in jobs + [scorer])


def test_the_score_stage_scores_on_the_device(tmp_path):
    # A score job trains nothing, so it must move the model to the device
    # itself; otherwise it would feed CUDA inputs to a head left on the CPU.
    _, scorer, _ = _staged_run(tmp_path)

    assert scorer.scored_on
    assert set(scorer.scored_on) == {"cuda"}


def test_each_fold_trains_at_the_mean_choice_over_every_fold(tmp_path):
    _, _, jobs = _staged_run(tmp_path)

    searches = jobs[:NB_FOLDS]
    trains = jobs[NB_FOLDS:]
    assert [job.searched for job in searches] == [[0], [1], [2]]
    assert [job.trained for job in trains] == [
        {fold: pytest.approx(1e-4)} for fold in range(NB_FOLDS)
    ]
    record = trains[0].logger.metadata["hp_search"]
    assert record["selected"]["lr"] == pytest.approx(1e-4)
    assert record["folds"] == [0, 1, 2]


def test_a_stage_records_what_it_ran(tmp_path):
    runner = _runner(StagedRun("search", str(tmp_path), 1))

    runner.run()

    assert runner.logger.metadata["staged_run"] == {
        "stage": "search",
        "fold": 1,
        "nb_folds": NB_FOLDS,
        "stage_dir": str(tmp_path),
    }
    record = json.loads((tmp_path / "search_fold1.json").read_text())
    assert record["budget"]["effective_search_steps"] == 11


def test_a_pair_without_a_search_skips_that_stage(tmp_path):
    whole = _runner(hp_search=False)
    expected = whole._run_kfold()

    final, _, _ = _staged_run(tmp_path, hp_search=False)

    assert final == expected


@pytest.mark.parametrize("stage", ["train", "score"])
def test_a_stage_refuses_part_of_the_folds(tmp_path, stage):
    stage_dir = str(tmp_path)
    for fold in (0, 2):
        _runner(StagedRun("search", stage_dir, fold)).run()
    if stage == "score":
        (tmp_path / "search_fold1.json").write_text(
            (tmp_path / "search_fold0.json").read_text()
        )
        for fold in (0, 1):
            _runner(StagedRun("train", stage_dir, fold)).run()
    runner = _runner(
        StagedRun(stage, stage_dir, None if stage == "score" else 0)
    )

    with pytest.raises(FileNotFoundError, match="fold"):
        runner.run()


def test_search_stages_over_different_grids_are_refused(tmp_path):
    for fold in range(NB_FOLDS):
        _runner(StagedRun("search", str(tmp_path), fold)).run()
    path = tmp_path / "search_fold2.json"
    record = json.loads(path.read_text())
    record["trials"][0]["lr"] = 3e-3
    path.write_text(json.dumps(record))

    with pytest.raises(ValueError, match="different grids"):
        _runner(StagedRun("train", str(tmp_path), 0)).run()


def test_nested_folds_are_not_split(tmp_path):
    nested = _NestedDataset(
        available_splits=["train", "val", "test"],
        external_test_keys=[],
        nb_folds=6,
    )
    runner = _runner(StagedRun("search", str(tmp_path), 0), dataset=nested)

    with pytest.raises(ValueError, match="nested"):
        runner.run()


def test_a_fold_past_the_last_is_refused(tmp_path):
    runner = _runner(StagedRun("train", str(tmp_path), NB_FOLDS))

    with pytest.raises(ValueError, match="does not exist"):
        runner.run()


def test_a_search_stage_needs_a_search(tmp_path):
    runner = _runner(StagedRun("search", str(tmp_path), 0), hp_search=False)

    with pytest.raises(ValueError, match="hp_search"):
        runner.run()


@pytest.mark.parametrize(
    "stage,fold,message",
    [
        ("fit", 0, "search, train or score"),
        ("score", 0, "give no fold"),
        ("train", None, "give its index"),
        ("search", -1, "give its index"),
    ],
)
def test_a_malformed_stage_is_refused(stage, fold, message):
    with pytest.raises(ValueError, match=message):
        StagedRun(stage, "/tmp/stages", fold)


def test_no_staged_run_section_is_no_stage():
    assert StagedRun.from_config(None) is None
    assert StagedRun.from_config({
        "stage": "train",
        "fold": 2,
        "stage_dir": "/x",
    }) == StagedRun("train", "/x", 2)
