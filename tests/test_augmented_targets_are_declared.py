"""Augmentation must not be installed on a dataset whose targets it cannot move.

`DenseAugmentation` moves a sample's heatmap and point coordinates only
under the keys the dataset class declares (`HEATMAP_KEY`, `POINTS_KEY`),
and both default to None on `BaseDataset`. Point detection is augmented,
so a point-detection dataset that forgot the two class variables would
have its image rotated and flipped every epoch while the heatmap and
points stayed put. Tiles are square, shapes still match, and training
would run silently against wrong targets.

The same failure applies to the other dense tasks: a segmentation dataset
without a semantic mask, or a CellViT one without
`instance_map`/`class_map` in `EXTRA_SEMANTIC_KEYS`, would augment the
image alone. Every dense task declares the keys it needs, and every
registered dense entry is checked against its task here.
"""

import functools
import importlib
import pathlib
from types import SimpleNamespace

import numpy as np
import pytest

from sepia.datasets.base import BaseDataset
from sepia.datasets.benchmark import SplitBenchmarkDataset
from sepia.runner import Runner
from sepia.tasks.cellvit_instance_segmentation import (
    CellViTInstanceSegmentationTask,
)
from sepia.tasks.instance_segmentation import InstanceSegmentationTask
from sepia.tasks.point_detection import PointDetectionTask
from sepia.tasks.segmentation import SegmentationTask


class _UndeclaredPoints(BaseDataset):
    def list_samples(self) -> list[dict]:
        return [{"sample_id": "s0"}]

    def load_data(self, idx: int) -> dict:
        return {"image": np.zeros((8, 8, 3), np.uint8)}


class _DeclaredPoints(_UndeclaredPoints):
    HEATMAP_KEY = "heatmap"
    POINTS_KEY = "points_xy"


def _point_detection_task() -> PointDetectionTask:
    return PointDetectionTask(
        hit_radius_um=4.0,
        mpp=0.5,
        head_config={
            "nb_classes": 2,
            "encoder_channels": [8, 16],
            "decoder_channels": [8],
        },
        target_size=(8, 8),
        device="cpu",
    )


def _runner(dataset: BaseDataset, task=None) -> Runner:
    runner = Runner.__new__(Runner)
    runner.task = task if task is not None else _point_detection_task()
    runner.dataset = SplitBenchmarkDataset(
        dataset=dataset, splits={"train": ["s0"]}
    )
    runner._active_seed = 0
    return runner


def test_augmenting_a_dataset_without_its_target_keys_is_refused():
    runner = _runner(_UndeclaredPoints())

    with pytest.raises(ValueError, match="HEATMAP_KEY"):
        runner._setup_augmentations_transform(split="train")


def test_a_dataset_declaring_its_target_keys_is_augmented():
    runner = _runner(_DeclaredPoints())

    runner._setup_augmentations_transform(split="train")

    assert runner.dataset.dataset._augmentations_transform is not None


def test_clearing_the_augmentation_never_checks_the_keys():
    runner = _runner(_UndeclaredPoints())

    runner._setup_augmentations_transform(split="eval")

    assert runner.dataset.dataset._augmentations_transform is None


# ------------------------------------------------------------------------------
# Segmentation and CellViT.
# ------------------------------------------------------------------------------


class _MaskNotSemantic(_UndeclaredPoints):
    """
    A mask under the right key, but generated rather than carried: the
    augmentation leaves a non-semantic mask where it is.
    """

    MASK_KEY = "mask"


class _SemanticMask(_UndeclaredPoints):
    MASK_KEY = "mask"
    MASK_SEMANTIC = True


class _InstanceMaps(_SemanticMask):
    # Superset and different order: the check is on membership.
    EXTRA_SEMANTIC_KEYS = ("class_map", "instance_map", "extra_map")


def _segmentation_task() -> SegmentationTask:
    return SegmentationTask(head_config={"nb_classes": 2}, target_size=(8, 8))


def _cellvit_task() -> CellViTInstanceSegmentationTask:
    return CellViTInstanceSegmentationTask(
        head_config={"nc_classes": 3}, target_size=(8, 8)
    )


def _instance_segmentation_task() -> InstanceSegmentationTask:
    return InstanceSegmentationTask(
        head_config={"nb_classes": 4}, target_size=(8, 8)
    )


@pytest.mark.parametrize(
    "task_factory,dataset_cls,missing",
    [
        (_segmentation_task, _UndeclaredPoints, "MASK_KEY"),
        (_segmentation_task, _MaskNotSemantic, "MASK_SEMANTIC"),
        (_cellvit_task, _SemanticMask, "EXTRA_SEMANTIC_KEYS"),
        (_instance_segmentation_task, _SemanticMask, "EXTRA_SEMANTIC_KEYS"),
    ],
)
def test_a_dense_dataset_missing_a_spatial_key_is_refused(
    task_factory, dataset_cls, missing
):
    runner = _runner(dataset_cls(), task=task_factory())

    with pytest.raises(ValueError, match=missing):
        runner._setup_augmentations_transform(split="train")


def test_a_cellvit_dataset_listing_only_some_instance_maps_is_refused():
    class _OnlyInstanceMap(_SemanticMask):
        EXTRA_SEMANTIC_KEYS = ("instance_map",)

    runner = _runner(_OnlyInstanceMap(), task=_cellvit_task())

    with pytest.raises(ValueError, match="EXTRA_SEMANTIC_KEYS"):
        runner._setup_augmentations_transform(split="train")


@pytest.mark.parametrize(
    "task_factory,dataset_cls",
    [
        (_segmentation_task, _SemanticMask),
        (_cellvit_task, _InstanceMaps),
        (_instance_segmentation_task, _InstanceMaps),
    ],
)
def test_a_dense_dataset_declaring_its_spatial_keys_is_augmented(
    task_factory, dataset_cls
):
    runner = _runner(dataset_cls(), task=task_factory())

    runner._setup_augmentations_transform(split="train")

    assert runner.dataset.dataset._augmentations_transform is not None


#: The dense tasks, each of which must declare the keys it trains on.
DENSE_TASKS = {
    "SegmentationTask",
    "CellViTInstanceSegmentationTask",
    "PointDetectionTask",
}


def _registered_entries() -> list[str]:
    from leaderboard.datasets import DATASETS

    return sorted(DATASETS)


def _entry_classes(entry: str):
    """(task class, dataset class) of a registered entry, as merged."""
    from tests.leaderboard.test_hp_search_uniform import _merged

    merged = _merged(entry)
    task_cfg, dataset_cfg = merged["task"], merged["dataset"]
    task_cls = getattr(
        importlib.import_module(task_cfg["source"]), task_cfg["type"]
    )
    dataset_cls = getattr(
        importlib.import_module(dataset_cfg["source"]), dataset_cfg["type"]
    )
    return task_cls, dataset_cls


@functools.cache
def _entries_in_master() -> tuple[str, ...]:
    """Registered entries `leaderboard/configs/master.yaml` configures."""
    from leaderboard.benchmark import _load_leaderboard_config

    master = _load_leaderboard_config(
        pathlib.Path(__file__).resolve().parents[1]
        / "leaderboard"
        / "configs"
        / "master.yaml"
    )
    return tuple(entry for entry in _registered_entries() if entry in master)


@pytest.mark.parametrize("entry", _registered_entries())
def test_every_registered_dense_dataset_declares_its_task_s_keys(entry):
    if entry not in _entries_in_master():
        return
    task_cls, dataset_cls = _entry_classes(entry)
    if task_cls.__name__ not in DENSE_TASKS:
        return
    # The check reads class attributes only, so the classes stand in for
    # instances and no data has to exist.
    stub = SimpleNamespace(
        task=task_cls, dataset=SimpleNamespace(dataset=dataset_cls)
    )

    Runner._check_augmented_target_keys(stub)
