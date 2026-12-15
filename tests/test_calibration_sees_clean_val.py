"""Threshold calibration must never see a training augmentation.

The training augmentation is installed on the dataset that the train, val
and test views share (`Runner._setup_augmentations_transform`).
`_train_loop` calls `_calibrate_task` before each validation scoring, i.e.
right after `train_epoch`, so the augmentation has to be cleared before
calibration too. Otherwise, on the point-detection cohorts:

- the thresholds would be fitted on augmented validation tiles, and
- a val loader with persistent workers, first iterated inside that
  calibration, would pickle the augmented dataset into its workers and
  keep it for every later val pass (lr-trial scores, best-epoch
  selection, the stored val predictions, and the test-time calibration).
"""

from types import SimpleNamespace

import numpy as np
import pytest

import sepia.runner as runner_module
from sepia.datasets.base import BaseDataset
from sepia.datasets.benchmark import SplitBenchmarkDataset
from sepia.runner import DataloaderConfig, Runner
from sepia.transforms.base import TaskTransform

N_SAMPLES = 8
TRAIN_IDS = [f"s{i}" for i in range(4)]
VAL_IDS = [f"s{i}" for i in range(4, N_SAMPLES)]


def _clean_value(idx: int) -> int:
    return 10 + idx


class _ConstantTiles(BaseDataset):
    """Tile `i` is a constant image of value `10 + i`."""

    def list_samples(self) -> list[dict]:
        return [{"sample_id": f"s{i}"} for i in range(N_SAMPLES)]

    def load_data(self, idx: int) -> dict:
        return {"image": np.full((4, 4, 3), _clean_value(idx), np.uint8)}


class _InvertingAugmentation:
    """Stands in for `DenseAugmentation`: an augmented tile is inverted."""

    def set_seed(self, seed: int) -> None:
        pass

    def set_epoch(self, epoch: int) -> None:
        pass

    def __call__(self, sample: dict, sample_index: int, **roles) -> dict:
        sample = dict(sample)
        sample["image"] = 255 - sample["image"]
        return sample


def _augmented_count(loader) -> int:
    augmented = 0
    for batch in loader:
        for image, idx in zip(
            batch["image"], batch["sample_index"], strict=True
        ):
            augmented += int(
                image.flatten()[0].item() != _clean_value(int(idx))
            )
    return augmented


class _CalibratingTask:
    def __init__(self):
        self.augmented_in_calibration: list[int] = []

    def get_augmentations_transform(self):
        return TaskTransform(augmentation=_InvertingAugmentation())

    def calibrate(self, model, loader, device=None):
        self.augmented_in_calibration.append(_augmented_count(loader))
        return {"threshold": 0.5}


def _runner(num_workers):
    task = _CalibratingTask()
    runner = Runner.__new__(Runner)
    runner.task = task
    runner.model = SimpleNamespace()
    runner.device = "cpu"
    runner._active_seed = 0
    runner.dataset = SplitBenchmarkDataset(
        dataset=_ConstantTiles(),
        splits={"train": TRAIN_IDS, "val": VAL_IDS},
    )
    runner.dataloader_config = DataloaderConfig(
        batch_size=2, num_workers=num_workers, pin_memory=False
    )
    runner.runner_config = SimpleNamespace(
        monitor_mode="max",
        monitor_metric="mf1",
        early_stopping_patience=None,
        max_epochs=2,
        verbose=False,
    )
    runner.augmented_in_val_scoring = []

    def _evaluate(loader, split, log_phase, log_epoch, **kwargs):
        # What the real `_evaluate` does to the dataset before iterating.
        runner._setup_augmentations_transform(split="eval")
        runner.augmented_in_val_scoring.append(_augmented_count(loader))
        return {"mf1": 0.5}

    runner._evaluate = _evaluate
    return runner, task


@pytest.mark.parametrize("num_workers", [0, 2])
def test_train_loop_calibrates_and_scores_on_clean_val(
    num_workers, monkeypatch
):
    runner, task = _runner(num_workers)
    monkeypatch.setattr(
        runner_module,
        "train_epoch",
        lambda **kw: ({"loss": 0.0}, kw["current_step"] + 1, False),
    )
    val_loader = runner._dataloader(split="val")
    assert val_loader.persistent_workers == (num_workers > 0)

    runner._train_loop(
        train_loader=SimpleNamespace(sampler=None),
        val_loader=val_loader,
        optimizer=None,
        scheduler=None,
        max_steps=None,
        log_phase_train=None,
        log_phase_val=None,
        track_best_state=False,
    )

    assert task.augmented_in_calibration == [0, 0]
    assert runner.augmented_in_val_scoring == [0, 0]
