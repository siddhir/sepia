"""Calibration must run on the multi-seed path, once per seed.

Every entry trains several seeds (`n_models_per_split > 1`), so calibration
must run on that path, not only on the single-model one. Without it every
model is scored at its entry's *configured* threshold, and the loss grows
with the distance between that threshold and the calibrated one.

Every task reaches `_evaluate_seeds` (no task ensembles), and calibration
also runs before every validation scoring inside the training loop, so the
selected epoch is the best at the calibrated operating point rather than at
the configured threshold.
"""

from types import SimpleNamespace

import pytest

from sepia.runner import Runner


class _SpyTask:
    """Records every calibrate call and which weights were live for it."""

    def __init__(self):
        self.calibrated_with: list[str] = []
        self.calibrated_on: list[str] = []

    def calibrate(self, model, loader, device=None):
        self.calibrated_with.append(model.tag)
        self.calibrated_on.append(getattr(loader, "name", repr(loader)))
        return {"threshold": 0.2}


class _SpyModel:
    def __init__(self):
        self.tag = "untrained"

    # The slice of the nn.Module interface `Runner._load_trained_state` uses.
    def load_state_dict(self, state, strict=True):
        self.tag = state["tag"]
        return [], []

    def state_dict(self):
        return {}

    def named_modules(self, remove_duplicate=True):
        return iter([("", self)])


class _StubLogger:
    """Only what `_evaluate_multi_seed_block` and `_train_loop` reach for."""

    def __init__(self):
        self.metric_samples: list[dict] = []
        self.metadata: dict = {}
        self.epochs: list = []

    def log_metric_samples(self, scope, entries):
        self.metric_samples.append({"scope": scope, "entries": entries})

    def log_run_metadata(self, metadata):
        self.metadata.update(metadata)

    def log_epoch(self, phase, epoch, metrics, **kwargs):
        self.epochs.append((phase, epoch, dict(metrics)))


def _runner(task):
    runner = Runner.__new__(Runner)
    runner.task = task
    runner.model = _SpyModel()
    runner.device = "cpu"
    runner.logger = _StubLogger()
    runner._model_labels = []
    runner._calibration_records = []
    # Single split: no per-fold task setup before scoring.
    runner.dataset = SimpleNamespace(is_kfold=False)
    # No dataset here to clear an augmentation from; that `_calibrate_task`
    # does clear it is tested with a real dataset in
    # tests/test_calibration_sees_clean_val.py.
    runner._setup_augmentations_transform = lambda split, epoch=0: None
    # `_evaluate` is the part we are not testing; stub it and record the
    # weights that were live when each evaluation happened.
    runner.evaluated_with = []

    # `**kwargs` absorbs `capture=`/`augmentations=`, which `_evaluate`
    # gained for the per-sample prediction store; neither is exercised
    # here (no `captures` is passed, so every capture resolves to None).
    def _fake_evaluate(
        loader, split, log_phase, log_epoch, log_extra=None, **kwargs
    ):
        runner.evaluated_with.append(runner.model.tag)
        return {"mf1": 0.5}

    runner._evaluate = _fake_evaluate
    return runner


STATES = [{"tag": "seed0"}, {"tag": "seed1"}, {"tag": "seed2"}]
VAL = SimpleNamespace(name="val_loader")
TEST = SimpleNamespace(name="test_loader")


class TestCalibrationRunsPerSeed:
    def test_calibration_precedes_that_seed_s_evaluation(self):
        """Every seed is calibrated, each just before its own evaluation:
        one seed's threshold does not fit another's, and calibrating after
        evaluating would score at the stale threshold.
        """
        task = _SpyTask()
        runner = _runner(task)
        order: list[tuple[str, str]] = []
        task.calibrate = lambda m, loader, device=None: order.append((
            "calibrate",
            m.tag,
        ))
        base_eval = runner._evaluate
        runner._evaluate = lambda **kw: (
            order.append(("evaluate", runner.model.tag)) or base_eval(**kw)
        )

        runner._evaluate_seeds(
            model_states=STATES, loader=TEST, split="test", val_loader=VAL
        )

        assert order == [
            ("calibrate", "seed0"),
            ("evaluate", "seed0"),
            ("calibrate", "seed1"),
            ("evaluate", "seed1"),
            ("calibrate", "seed2"),
            ("evaluate", "seed2"),
        ]

    def test_calibrates_on_val_never_on_the_evaluated_split(self):
        """Calibrating on the test loader would be leakage."""
        task = _SpyTask()
        runner = _runner(task)
        seen: list = []
        task.calibrate = lambda m, loader, device=None: seen.append(loader)

        runner._evaluate_seeds(
            model_states=STATES, loader=TEST, split="test", val_loader=VAL
        )

        assert seen == [VAL, VAL, VAL]
        assert TEST not in seen

    def test_returns_one_metrics_dict_per_seed(self):
        runner = _runner(_SpyTask())

        out = runner._evaluate_seeds(
            model_states=STATES, loader=TEST, split="test", val_loader=VAL
        )

        assert len(out) == 3
        assert runner.evaluated_with == ["seed0", "seed1", "seed2"]


class TestNoValLoader:
    def test_without_a_val_loader_nothing_is_calibrated(self):
        """Some blocks legitimately have no val split; that must not crash."""
        task = _SpyTask()
        runner = _runner(task)

        out = runner._evaluate_seeds(
            model_states=STATES, loader=TEST, split="test", val_loader=None
        )

        assert task.calibrated_with == []
        assert len(out) == 3

    def test_a_task_without_calibrate_is_unaffected(self):
        class _Plain:
            pass

        runner = _runner(_Plain())

        out = runner._evaluate_seeds(
            model_states=STATES, loader=TEST, split="test", val_loader=VAL
        )

        assert len(out) == 3


class TestBlockWiring:
    def test_multi_seed_block_forwards_the_val_loader(self):
        """A missing call would skip calibration, so pin the wiring too."""
        task = _SpyTask()
        runner = _runner(task)
        runner._aggregate_metrics = lambda ms, suffix="": {
            f"mf1_{suffix}mean": 0.5
        }

        runner._evaluate_multi_seed_block(
            model_states=STATES,
            loader=TEST,
            split="test",
            prefix="",
            val_loader=VAL,
        )

        assert task.calibrated_with == ["seed0", "seed1", "seed2"]

    def test_block_without_val_loader_still_runs(self):
        task = _SpyTask()
        runner = _runner(task)
        runner._aggregate_metrics = lambda ms, suffix="": {
            f"mf1_{suffix}mean": 0.5
        }

        runner._evaluate_multi_seed_block(
            model_states=STATES, loader=TEST, split="test", prefix=""
        )

        assert task.calibrated_with == []


class TestPerModelValidationLoaders:
    def test_each_model_is_calibrated_on_its_own_loader(self):
        """k-fold: model i must fit its thresholds on ITS fold's val split,
        never on another fold's (which sits in its training set).
        """
        task = _SpyTask()
        runner = _runner(task)
        folds = [SimpleNamespace(name=f"val_fold{i}") for i in range(3)]

        runner._evaluate_seeds(
            model_states=STATES, loader=TEST, split="test", val_loaders=folds
        )

        assert task.calibrated_on == ["val_fold0", "val_fold1", "val_fold2"]

    def test_mismatched_loader_count_is_refused(self):
        runner = _runner(_SpyTask())
        with pytest.raises(ValueError, match="validation loaders"):
            runner._evaluate_seeds(
                model_states=STATES,
                loader=TEST,
                split="test",
                val_loaders=[VAL, VAL],
            )

    def test_thresholds_are_recorded_in_run_metadata(self):
        """What each model was scored at is kept in the run record, not
        only in a log line.
        """
        task = _SpyTask()
        runner = _runner(task)
        runner._model_labels = [{"fold": 0, "seed": s} for s in range(3)]

        runner._evaluate_seeds(
            model_states=STATES, loader=TEST, split="test", val_loader=VAL
        )

        records = runner.logger.metadata["calibration"]
        assert [r["seed"] for r in records] == [0, 1, 2]
        assert all(r["split"] == "test" for r in records)
        assert all(r["thresholds"] == {"threshold": 0.2} for r in records)


class TestTrainLoopCalibratesBeforeScoringVal:
    """The epoch selected by early stopping must be the best at the
    operating point test is scored at.
    """

    def test_calibrate_precedes_every_val_evaluation(self, monkeypatch):
        import sepia.runner as runner_module

        task = _SpyTask()
        runner = _runner(task)
        events: list[str] = []
        task.calibrate = lambda model, loader, device=None: (
            events.append("calibrate") or {"threshold": 0.2}
        )
        runner._evaluate = lambda loader, split, log_phase, log_epoch, **kw: (
            events.append(f"eval:{split}") or {"mf1": 0.5, "loss": 1.0}
        )
        runner._setup_augmentations_transform = lambda split, epoch=0: None
        runner.runner_config = SimpleNamespace(
            monitor_mode="max",
            monitor_metric="mf1",
            early_stopping_patience=None,
            max_epochs=2,
            verbose=False,
        )
        monkeypatch.setattr(
            runner_module,
            "train_epoch",
            lambda **kw: ({"loss": 0.0}, kw["current_step"] + 1, False),
        )

        runner._train_loop(
            train_loader=SimpleNamespace(sampler=None),
            val_loader=VAL,
            optimizer=None,
            scheduler=None,
            max_steps=None,
            log_phase_train=None,
            log_phase_val=None,
        )

        assert events == ["calibrate", "eval:val", "calibrate", "eval:val"]


class TestCalibrationBuildsNoGraph:
    """Calibration only reads predictions; since it runs every epoch, a
    forward with autograd on would hold a throwaway graph through the
    trainable adapter and head on top of the optimizer state, every epoch.
    """

    def test_calibrate_runs_with_autograd_off(self):
        import torch

        task = _SpyTask()
        grad_enabled: list[bool] = []
        task.calibrate = lambda model, loader, device=None: (
            grad_enabled.append(torch.is_grad_enabled()) or {"threshold": 0.2}
        )
        runner = _runner(task)

        runner._calibrate_task(VAL)

        assert grad_enabled == [False]
        assert torch.is_grad_enabled()


class _ThresholdTask:
    """Holds the thresholds of whichever weights it was calibrated on last."""

    def __init__(self, fitted_on: str):
        self.fitted_on = fitted_on
        self.calibrated_on: list[str] = []

    def calibrate(self, model, loader, device=None):
        self.fitted_on = model.tag
        self.calibrated_on.append(loader.name)
        return {"threshold": 0.2}


class TestStoredTablesUseTheSelectedModelsThresholds:
    """The train/val prediction tables are written at the thresholds
    re-fitted for the selected epoch, not those of training's LAST
    validation pass, so on the point-detection entries the stored val table
    reproduces `val_mf1`. Like the test path, storing re-calibrates after
    loading the selected state.
    """

    TRAIN = SimpleNamespace(name="train_loader")

    def _runner(self, task, store_predictions=True):
        runner = _runner(task)
        runner.runner_config = SimpleNamespace(
            store_predictions=store_predictions, store_train_predictions=True
        )
        runner.stored = []

        def _fake_evaluate(loader, split, log_phase, log_epoch, **kwargs):
            runner.stored.append((
                split,
                runner.model.tag,
                getattr(task, "fitted_on", None),
            ))
            return {"mf1": 0.5}

        runner._evaluate = _fake_evaluate
        return runner

    def _store(self, runner, state):
        runner._store_train_val_predictions(
            train_loader=self.TRAIN,
            val_loader=VAL,
            state=state,
            fold=0,
            seed=1,
        )

    def test_both_tables_are_written_at_the_selected_weights_thresholds(self):
        task = _ThresholdTask(fitted_on="last epoch")
        runner = self._runner(task)

        self._store(runner, state={"tag": "best epoch"})

        assert runner.stored == [
            ("train", "best epoch", "best epoch"),
            ("val", "best epoch", "best epoch"),
        ]
        # On val, never on either of the splits being stored.
        assert task.calibrated_on == ["val_loader"]

    def test_without_a_selected_state_the_last_pass_s_thresholds_stand(self):
        """The live weights are then the last epoch's, which training's last
        val pass already calibrated for.
        """
        task = _ThresholdTask(fitted_on="last epoch")
        runner = self._runner(task)
        runner.model.tag = "last epoch"

        self._store(runner, state=None)

        assert task.calibrated_on == []
        assert runner.stored == [
            ("train", "last epoch", "last epoch"),
            ("val", "last epoch", "last epoch"),
        ]

    def test_a_task_without_calibrate_stores_both_tables(self):
        runner = self._runner(SimpleNamespace())

        self._store(runner, state={"tag": "best epoch"})

        assert [split for split, _, _ in runner.stored] == ["train", "val"]

    def test_nothing_is_calibrated_when_predictions_are_not_stored(self):
        task = _ThresholdTask(fitted_on="last epoch")
        runner = self._runner(task, store_predictions=False)

        self._store(runner, state={"tag": "best epoch"})

        assert task.calibrated_on == []
        assert runner.stored == []
