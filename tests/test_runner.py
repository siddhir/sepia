from types import SimpleNamespace

import numpy as np
import pytest
import torch

from sepia.datasets.benchmark import CrossDatasetBenchmarkDataset
from sepia.runner import Runner
from sepia.transforms.augmentation import DenseAugmentation
from sepia.transforms.base import TaskTransform


class TestAggregateMetrics:
    def test_computes_mean_and_std_with_default_suffix(self):
        result = Runner._aggregate_metrics([
            {"accuracy": 0.8, "loss": 0.5},
            {"accuracy": 0.6, "loss": 0.7},
        ])

        # Sample std (ddof=1): for two points 0.1 apart from their mean,
        # sqrt(((0.1)**2 + (0.1)**2) / (2 - 1)) = sqrt(0.02).
        expected_std = 0.02**0.5
        assert result["accuracy_mean"] == pytest.approx(0.7)
        assert result["accuracy_std"] == pytest.approx(expected_std)
        assert result["loss_mean"] == pytest.approx(0.6)
        assert result["loss_std"] == pytest.approx(expected_std)

    def test_custom_suffix_is_inserted_before_mean_std(self):
        result = Runner._aggregate_metrics(
            [{"accuracy": 0.8}, {"accuracy": 0.6}], suffix="seed_"
        )

        assert result == {
            "accuracy_seed_mean": pytest.approx(0.7),
            # Sample std (ddof=1), not population std -- see
            # test_computes_mean_and_std_with_default_suffix above.
            "accuracy_seed_std": pytest.approx(0.02**0.5),
            "accuracy_seed_n": 2,
            # t(0.975, dof=1) * std / sqrt(2) = 12.706 * 0.1414 / 1.414
            "accuracy_seed_ci95": pytest.approx(12.7062 * 0.1, rel=1e-3),
            # What the interval is over: here the two
            # models themselves.
            "accuracy_seed_ci95_unit": "seeds",
            "accuracy_seed_ci95_n": 2,
            "accuracy_seed_ci95_std": pytest.approx(0.02**0.5),
        }
        # A count, not a measurement.
        assert type(result["accuracy_seed_n"]) is int

    def test_empty_list_returns_empty_dict(self):
        assert Runner._aggregate_metrics([]) == {}


def _block_runner(per_model, folds):
    runner = object.__new__(Runner)
    runner.logger = _StubLogger()
    runner._model_labels = [
        {"fold": fold, "seed": i} for i, fold in enumerate(folds)
    ]
    runner._evaluate_seeds = lambda **kw: [{"auroc": v} for v in per_model]
    return runner


class TestIntervalUnitOnKFoldBlocks:
    """On a k-fold cohort the three seeds of a fold share one training
    split, so the 15 fold x seed scores are not 15 independent draws; a
    t-interval over them is too narrow (0.67-0.76x the fold-level one on
    the committed adel, msk_lung_pdl1 and impress_her2_pcr results). The
    interval is taken over the fold means instead.
    """

    def test_kfold_interval_is_over_the_fold_means(self):
        # Fold means 0.62, 0.82, 0.72: SD 0.1 over n = 3 folds, so the
        # half-width is t(0.975, 2) * 0.1 / sqrt(3) = 4.3027 * 0.057735.
        runner = _block_runner(
            per_model=[0.60, 0.62, 0.64, 0.80, 0.82, 0.84, 0.70, 0.72, 0.74],
            folds=[0, 0, 0, 1, 1, 1, 2, 2, 2],
        )

        result = runner._evaluate_multi_seed_block(
            model_states=[{}] * 9, loader=None, split="test", prefix="test_"
        )

        assert result["test_auroc"] == pytest.approx(0.72)
        assert result["test_auroc_seed_n"] == 9.0
        assert result["test_auroc_seed_ci95"] == pytest.approx(
            4.3027 * 0.1 / 3**0.5, rel=1e-3
        )

    def test_single_split_interval_stays_over_the_seeds(self):
        runner = _block_runner(
            per_model=[0.80, 0.82, 0.84], folds=[None, None, None]
        )

        result = runner._evaluate_multi_seed_block(
            model_states=[{}] * 3, loader=None, split="test", prefix=""
        )

        # SD 0.02 over n = 3 seeds.
        assert result["auroc_seed_ci95"] == pytest.approx(
            4.3027 * 0.02 / 3**0.5, rel=1e-3
        )


# ==============================================================================
# K-fold multi-seed evaluation blocks
# ==============================================================================


class _StubLogger:
    """Minimal BenchmarkLogger stand-in recording the phases it saw."""

    def __init__(self):
        self.epochs: list[tuple[str, int, dict]] = []
        self.final: dict | None = None
        self.closed = False
        # Durable, non-metric artifacts the Runner also emits.
        self.metric_samples: list[dict] = []
        self.predictions: list[dict] = []
        self.checkpoints: list[tuple[str, dict]] = []
        self.metadata: dict = {}

    def log_epoch(self, phase, epoch, metrics, **kwargs):
        self.epochs.append((phase, epoch, dict(metrics)))

    def log_final_results(self, metrics):
        self.final = dict(metrics)

    def log_metric_samples(self, scope, entries):
        self.metric_samples.append({"scope": scope, "entries": entries})

    def log_run_metadata(self, metadata):
        self.metadata.update(metadata)

    def save_predictions(self, tensors, sample_ids, split, **kwargs):
        self.predictions.append({
            "split": split,
            "rows": len(sample_ids),
            "keys": sorted(tensors),
            **kwargs,
        })

    def save_checkpoint(self, state_dict, filename="model.pt"):
        self.checkpoints.append((filename, state_dict))
        return filename

    def close(self):
        self.closed = True


class _StubModel:
    """Deterministic 'model' whose output is scaled by its loaded state."""

    def __init__(self):
        self.scale = 1.0

    # The slice of the nn.Module interface `Runner._load_trained_state`
    # uses: `load_state_dict(strict=False)` returning (missing, unexpected),
    # `state_dict` and `named_modules`.
    def load_state_dict(self, state, strict=True):
        self.scale = state["scale"]
        return [], []

    def state_dict(self):
        return {"scale": self.scale}

    def named_modules(self, remove_duplicate=True):
        return iter([("", self)])

    def eval(self):
        return self

    def train(self):
        return self

    def __call__(self, batch):
        return batch["x"] * self.scale


class _StubClassificationTask:
    """A classification-shaped task (emits probabilities)."""

    def postprocess(self, logits, batch):
        return {
            "probs": torch.softmax(logits, dim=-1),
            "targets": batch["y"],
        }

    def probs_to_preds(self, probs):
        return probs.argmax(dim=-1)

    def compute_loss(self, logits, batch):
        return torch.tensor(0.5)

    def compute_metrics(self, outputs):
        preds = outputs.get("preds")
        if preds is None:
            preds = self.probs_to_preds(outputs["probs"])
        targets = outputs["targets"]
        return {
            "accuracy": float((preds == targets).float().mean()),
            "mean_prob": float(outputs["probs"].mean()),
        }


class _StubRegressionTask:
    """A regression-shaped task: `postprocess` returns no "probs"."""

    def postprocess(self, logits, batch):
        return {"preds": logits.mean(dim=-1), "targets": batch["y"].float()}

    def compute_loss(self, logits, batch):
        return torch.tensor(0.5)

    def compute_metrics(self, outputs):
        preds, targets = outputs["preds"], outputs["targets"]
        return {"mae": float((preds - targets).abs().mean())}


class _StubCrossDataset(CrossDatasetBenchmarkDataset):
    """CrossDatasetBenchmarkDataset stand-in (isinstance checks matter)."""

    def __init__(self, available_splits, external_test_keys, nb_folds=2):
        self._splits = available_splits
        self._keys = external_test_keys
        self._nb_folds = nb_folds

    @property
    def available_splits(self):
        return self._splits

    @property
    def external_test_keys(self):
        return self._keys

    @property
    def nb_folds(self):
        return self._nb_folds

    @property
    def is_kfold(self):
        return True

    @property
    def outer_folds(self):
        return None

    def get_split(self, split, fold=None):  # pragma: no cover - unused
        raise NotImplementedError


def _make_batches(seed: int, nb_classes: int = 2):
    g = torch.Generator().manual_seed(seed)
    return [
        {
            "x": torch.randn(4, nb_classes, generator=g),
            "y": torch.randint(0, nb_classes, (4,), generator=g),
        }
        for _ in range(2)
    ]


def _make_kfold_runner(task, *, external_test_keys=(), n_models=2):
    """Build a `Runner` wired to stubs, ready to `_run_kfold()`."""
    available_splits = ["train", "val", "test"]
    available_splits += [f"test_{k}" for k in external_test_keys]
    if external_test_keys:
        available_splits.append("internal_test")

    runner = object.__new__(Runner)
    runner.dataset = _StubCrossDataset(
        available_splits=available_splits,
        external_test_keys=list(external_test_keys),
    )
    runner.task = task
    runner.model = _StubModel()
    runner.logger = _StubLogger()
    runner.device = "cpu"
    runner.hp_search_config = None
    # `Runner.__init__` is bypassed by `object.__new__`, so anything it
    # would have set has to be set here.
    runner.runner_config = SimpleNamespace(
        n_models_per_split=n_models,
        save_checkpoint=False,
        store_predictions=False,
        store_train_predictions=False,
        prediction_exclude_keys=[],
    )
    runner._model_labels = []

    # Fixed, per-split deterministic data; no shuffling anywhere.
    loaders = {
        split: _make_batches(seed=idx)
        for idx, split in enumerate(available_splits)
    }
    states = [{"scale": 1.0}, {"scale": 2.0}, {"scale": 0.5}, {"scale": 3.0}]

    runner._setup_task_model_optimizer = lambda **kw: None
    runner._setup_task = lambda split, fold: None
    runner._check_fold_label_alphabets = lambda nb_folds: None
    runner._setup_transforms = lambda: None
    runner._setup_augmentations_transform = lambda split, epoch=0: None
    runner._dataloader = lambda split, fold=None: loaders.get(split)
    runner._train_seeded_models = (
        lambda train_loader,
        val_loader,
        n_models,
        fold=None,
        log_extra=None,
        outer_fold=None: (
            [{"accuracy": 0.5 + 0.1 * fold, "mean_prob": 0.4}] * n_models,
            states[fold * n_models : fold * n_models + n_models],
            [0] * n_models,
        )
    )
    return runner, loaders, states


class TestKFoldMultiSeedBlocks:
    """The k-fold test blocks route every task through
    `_evaluate_multi_seed_block`, which scores each trained model on its own
    and reports the mean under the bare key. No task ensembles
    probabilities: the headline number is
    the same estimator for classification as for every other task.
    """

    @pytest.mark.parametrize(
        "task_cls,metric",
        [(_StubClassificationTask, "accuracy"), (_StubRegressionTask, "mae")],
    )
    def test_bare_key_is_the_mean_over_models_for_every_task(
        self, task_cls, metric
    ):
        runner, loaders, states = _make_kfold_runner(
            task_cls(), external_test_keys=("ext",)
        )
        final = runner._run_kfold()

        for prefix in ("test_", "test_ext_", "internal_test_"):
            assert (
                final[f"{prefix}{metric}"]
                == final[f"{prefix}{metric}_seed_mean"]
            )
            assert final[f"{prefix}{metric}_seed_std"] >= 0.0
            assert final[f"{prefix}{metric}_seed_n"] == len(states)
            assert f"{prefix}{metric}_seed_ci95" in final
        # The fold-val CV aggregate is labelled as val, never bare (the
        # stubbed fold loop reports `accuracy` for both task shapes).
        assert "val_accuracy_mean" in final
        assert "accuracy_mean" not in final
        assert "test_probs" not in final

    def test_classification_is_not_probability_averaged(self):
        # The bare key equals the mean of the per-model accuracies computed
        # independently, which is only true when no ensemble is formed.
        runner, loaders, states = _make_kfold_runner(
            _StubClassificationTask(), external_test_keys=()
        )
        final = runner._run_kfold()

        per_model = runner._evaluate_seeds(
            model_states=states, loader=loaders["test"], split="test"
        )
        expected = float(np.mean([m["accuracy"] for m in per_model]))
        assert final["test_accuracy"] == pytest.approx(expected)

    def test_each_test_block_logs_one_epoch(self):
        runner, _, _ = _make_kfold_runner(
            _StubClassificationTask(), external_test_keys=("ext",)
        )
        runner._run_kfold()

        assert [phase for phase, _, _ in runner.logger.epochs] == [
            "test",
            "test_ext",
            "internal_test",
        ]
        assert runner.logger.closed


class _StubBudgetTask:
    """Regression-shaped task whose metrics need a non-empty accumulator."""

    def postprocess(self, logits, batch):
        return {"preds": logits.mean(dim=-1), "targets": batch["y"].float()}

    def compute_loss(self, logits, batch):
        return ((logits.mean(dim=-1) - batch["y"].float()) ** 2).mean()

    def compute_metrics(self, outputs):
        # Mirrors every real task: indexing, not .get(), so an accumulator
        # that saw no samples raises KeyError rather than returning zeros.
        preds, targets = outputs["preds"], outputs["targets"]
        return {"mae": float((preds - targets).abs().mean())}

    def get_augmentations_transform(self):
        return None


class TestTrainLoopStepBudget:
    """A step budget landing exactly on an epoch boundary must not train
    an extra, empty epoch (`impress_her2_pcr`: 5 steps/epoch, 300-step
    HP-search budget = exactly 60 epochs).
    """

    class _BatchLinear(torch.nn.Module):
        """Real module (the optimizer needs parameters) taking a batch dict."""

        def __init__(self):
            super().__init__()
            self.fc = torch.nn.Linear(3, 1)

        def forward(self, batch):
            return self.fc(batch["x"])

    @classmethod
    def _runner(cls, monkeypatch, steps_per_epoch, batch_size=2):
        model = cls._BatchLinear()
        x = torch.randn(steps_per_epoch * batch_size, 3)
        y = torch.randn(steps_per_epoch * batch_size)
        loader = torch.utils.data.DataLoader(
            list(zip(x, y, strict=True)),
            batch_size=batch_size,
            collate_fn=lambda b: {
                "x": torch.stack([i[0] for i in b]),
                "y": torch.stack([i[1] for i in b]),
            },
        )
        runner = Runner.__new__(Runner)
        runner.model = model
        runner.task = _StubBudgetTask()
        runner.logger = _StubLogger()
        runner.device = "cpu"
        runner.runner_config = SimpleNamespace(
            max_epochs=50,
            verbose=False,
            monitor_metric="mae",
            monitor_mode="min",
            early_stopping_patience=None,
        )
        monkeypatch.setattr(
            Runner,
            "_setup_augmentations_transform",
            lambda self, split, epoch=0: None,
        )
        return runner, loader, model

    @pytest.mark.parametrize("budget_epochs", [1, 3, 7])
    def test_budget_on_epoch_boundary_does_not_raise(
        self, monkeypatch, budget_epochs
    ):
        steps_per_epoch = 5
        runner, loader, model = self._runner(monkeypatch, steps_per_epoch)
        optimizer = torch.optim.SGD(model.parameters(), lr=1e-3)

        result = runner._train_loop(
            train_loader=loader,
            val_loader=None,
            optimizer=optimizer,
            scheduler=None,
            max_steps=steps_per_epoch * budget_epochs,
            log_phase_train=None,
            log_phase_val=None,
            track_best_state=False,
            desc="budget",
        )

        # The budget is spent, and the metrics come from a real epoch.
        assert "mae" in result.last_train_metrics
        assert result.last_train_metrics["mae"] >= 0.0

    def test_budget_mid_epoch_still_stops(self, monkeypatch):
        steps_per_epoch = 5
        runner, loader, model = self._runner(monkeypatch, steps_per_epoch)
        optimizer = torch.optim.SGD(model.parameters(), lr=1e-3)

        result = runner._train_loop(
            train_loader=loader,
            val_loader=None,
            optimizer=optimizer,
            scheduler=None,
            max_steps=steps_per_epoch * 2 + 3,  # not a multiple
            log_phase_train=None,
            log_phase_val=None,
            track_best_state=False,
            desc="budget",
        )
        assert "mae" in result.last_train_metrics


class TestPersistentWorkersGuard:
    """
    The augmentation seed carries an epoch term the Runner writes onto the
    transform the *parent* holds. A persistent worker keeps the deep copy it
    was spawned with, so it would stay frozen at its birth epoch -- silently
    back to one fixed perturbation for the whole run. Only the train loader
    is affected; val/test never augment.
    """

    @staticmethod
    def _runner(*, num_workers, augmentations):
        runner = Runner.__new__(Runner)
        runner.dataloader_config = SimpleNamespace(
            batch_size=4,
            num_workers=num_workers,
            pin_memory=False,
            drop_last=False,
            persistent_workers=True,
            prefetch_factor=None,
            multiprocessing_context=None,
            train_kwargs={},
            val_kwargs={},
            test_kwargs={},
        )
        augmentation = object() if augmentations else None
        runner.task = SimpleNamespace(
            get_augmentations_transform=lambda: (
                SimpleNamespace(augmentation=augmentation)
                if augmentations
                else None
            )
        )
        return runner

    def test_train_loader_drops_persistent_workers_when_augmenting(self):
        runner = self._runner(num_workers=8, augmentations=True)
        assert runner._dataloader_kwargs("train")["persistent_workers"] is False

    def test_train_loader_keeps_persistent_workers_without_augmentations(self):
        runner = self._runner(num_workers=8, augmentations=False)
        assert runner._dataloader_kwargs("train")["persistent_workers"] is True

    def test_eval_loaders_are_untouched(self):
        runner = self._runner(num_workers=8, augmentations=True)
        for split in ("val", "test"):
            assert (
                runner._dataloader_kwargs(split)["persistent_workers"] is True
            )

    def test_no_workers_means_nothing_to_guard(self):
        runner = self._runner(num_workers=0, augmentations=True)
        # torch rejects persistent_workers with num_workers=0 regardless.
        assert runner._dataloader_kwargs("train")["persistent_workers"] is False

    def test_workers_time_out_instead_of_hanging(self):
        with_workers = self._runner(num_workers=8, augmentations=False)
        assert with_workers._dataloader_kwargs("train")["timeout"] == 600
        without = self._runner(num_workers=0, augmentations=False)
        assert without._dataloader_kwargs("train")["timeout"] == 0

    def test_train_split_shuffles_by_default(self):
        """`train_kwargs` defaults to {} and no config sets `shuffle`, so it
        must be on without any config saying so; otherwise every run would
        train on a SequentialSampler, with the same batch composition every
        epoch and every seed.
        """
        runner = self._runner(num_workers=8, augmentations=False)

        assert runner._dataloader_kwargs("train")["shuffle"] is True

    def test_eval_splits_never_shuffle(self):
        """Evaluation reads probabilities back positionally, so a shuffled
        val/test loader would silently misalign them against their labels.
        """
        runner = self._runner(num_workers=8, augmentations=False)

        for split in ("val", "test"):
            assert "shuffle" not in runner._dataloader_kwargs(split)

    def test_a_config_can_still_turn_training_shuffle_off(self):
        runner = self._runner(num_workers=8, augmentations=False)
        runner.dataloader_config.train_kwargs = {"shuffle": False}

        assert runner._dataloader_kwargs("train")["shuffle"] is False

    def test_shuffle_is_withheld_when_a_sampler_drives_the_order(self):
        """Torch raises if `shuffle` and `sampler` are both given, and
        PatientGroupSampler seeds its own order anyway.
        """
        runner = self._runner(num_workers=8, augmentations=False)

        kwargs = runner._dataloader_kwargs("train", use_sampler=True)

        assert "shuffle" not in kwargs


class TestEpochReachesTheAugmentationTransform:
    """
    The plumbing between the epoch loop and the RNG seed. If this link
    breaks, augmentation silently reverts to one fixed perturbation of the
    dataset for the whole run -- no error, just a benchmark that measures
    how fast each backbone's head overfits a frozen 1x dataset.
    """

    @staticmethod
    def _runner(task_transform):
        runner = Runner.__new__(Runner)
        installed = {}
        runner.task = SimpleNamespace(
            get_augmentations_transform=lambda: task_transform
        )
        runner.dataset = SimpleNamespace(
            dataset=SimpleNamespace(
                set_augmentations_transform=lambda t: installed.update(
                    transform=t
                )
            )
        )
        return runner, installed

    def test_train_split_pushes_the_epoch_onto_the_augmentation(self):
        augmentation = DenseAugmentation(seed=42)
        task_transform = TaskTransform(augmentation=augmentation)
        runner, installed = self._runner(task_transform)

        runner._setup_augmentations_transform(split="train", epoch=7)

        assert installed["transform"] is task_transform
        assert augmentation.epoch == 7

    def test_eval_splits_install_no_augmentation(self):
        augmentation = DenseAugmentation(seed=42)
        task_transform = TaskTransform(augmentation=augmentation)
        runner, installed = self._runner(task_transform)

        runner._setup_augmentations_transform(split="val", epoch=7)

        assert installed["transform"] is None
        assert augmentation.epoch == 0

    def test_epoch_reaches_the_rng_the_transforms_actually_draw_from(self):
        # End of the chain: a bumped epoch must change the random stream the
        # transforms see, not merely an attribute nobody reads.
        augmentation = DenseAugmentation(seed=42)
        task_transform = TaskTransform(augmentation=augmentation)
        runner, _ = self._runner(task_transform)

        seeds = []
        for epoch in range(5):
            runner._setup_augmentations_transform(split="train", epoch=epoch)
            seeds.append(augmentation.sample_seed(3))

        assert len(set(seeds)) == len(seeds)


class _Loader:
    """A distinct, weak-referenceable object per `_dataloader` call."""

    def __init__(self, split, fold):
        self.split, self.fold = split, fold


class TestKFoldValLoadersAreReleased:
    """`_run_kfold` keeps each fold's val loader so every model can be
    calibrated on its own fold at test time. With persistent workers a kept
    loader keeps its worker processes, so on the k-fold entries (all WSI
    tasks, none calibrates) 4 x num_workers idle workers would live through
    every test block. Only a task that calibrates keeps them.
    """

    def _runner(self, task):
        import gc
        import weakref

        runner, loaders, _ = _make_kfold_runner(task, external_test_keys=())
        refs: list = []

        def _dataloader(split, fold=None):
            if split not in ("train", "val"):
                return loaders.get(split)
            loader = _Loader(split, fold)
            if split == "val":
                refs.append(weakref.ref(loader))
            return loader

        runner._dataloader = _dataloader
        alive_at_test: list[int] = []
        original_block = runner._evaluate_multi_seed_block

        def _block(**kwargs):
            gc.collect()
            alive_at_test.append(sum(ref() is not None for ref in refs))
            return original_block(**kwargs)

        runner._evaluate_multi_seed_block = _block
        return runner, alive_at_test

    def test_a_task_that_cannot_calibrate_keeps_no_val_loader(self):
        runner, alive_at_test = self._runner(_StubClassificationTask())

        runner._run_kfold()

        assert alive_at_test == [0]

    def test_a_calibrating_task_keeps_one_per_fold(self):
        task = _StubClassificationTask()
        task.calibrate = lambda model, loader, device=None: None
        runner, alive_at_test = self._runner(task)

        runner._run_kfold()

        assert alive_at_test == [2]


class TestEarlyStopperSelection:
    def test_a_nan_first_score_is_not_kept_as_the_best(self):
        # With strict comparisons NaN would stay "best" forever: nothing
        # is > NaN.
        from sepia.runner import EarlyStopper

        stopper = EarlyStopper(mode="max", patience=None, track_state=False)
        stopper.update(score=float("nan"), epoch=0)
        improved = stopper.update(score=0.4, epoch=1)

        assert improved
        assert stopper.best_score == 0.4

    def test_the_selected_epoch_is_tracked(self):
        from sepia.runner import EarlyStopper

        stopper = EarlyStopper(mode="min", patience=None, track_state=False)
        for epoch, loss in enumerate([0.9, 0.5, 0.7, 0.6]):
            stopper.update(score=loss, epoch=epoch)

        assert stopper.best_epoch == 1


class TestMetricSampleScopes:
    """`_evaluate_multi_seed_block` names a block's scope once, as the
    `test_seed` / `internal_test_seed` names logging documents: prefix +
    split would double it on every prefixed block
    (`test_her2match_test_her2match_seed`, `test_test_seed` on k-fold).
    """

    @pytest.mark.parametrize(
        "split,prefix,scope",
        [
            ("test", "", "test_seed"),
            ("test", "test_", "test_seed"),
            ("test_her2match", "test_her2match_", "test_her2match_seed"),
            ("internal_test", "internal_test_", "internal_test_seed"),
        ],
    )
    def test_scope_names_the_block_once(self, split, prefix, scope):
        runner = _block_runner(per_model=[0.8, 0.82], folds=[0, 0])

        runner._evaluate_multi_seed_block(
            model_states=[{}, {}], loader=None, split=split, prefix=prefix
        )

        assert runner.logger.metric_samples[-1]["scope"] == scope
