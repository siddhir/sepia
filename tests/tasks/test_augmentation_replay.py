"""
Guards the ground-truth-alignment invariant for CellViT instance
segmentation: the image, the derived training `mask`, `instance_map` and
`class_map` must all receive the *same* geometric augmentation.

A single `DenseAugmentation` call in the dataset moves every declared
array with one D4 draw, so alignment does not depend on replaying the
augmentation anywhere else. These tests assert against the *dataset*, and
check that `CellViTInstanceSegmentationTask` does not augment the targets
a second time.
"""

import io as _io

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from PIL import Image as _Image

from sepia.datasets.lynsec import LynsecDataset
from sepia.tasks.cellvit_instance_segmentation import (
    CellViTInstanceSegmentationTask,
)
from sepia.tasks.segmentation import SegmentationTask
from sepia.transforms.augmentation import DenseAugmentation
from sepia.transforms.base import TaskTransform

HEAD_CFG = {"nb_classes": 2, "encoder_channels": [8], "decoder_channels": [8]}
CELLVIT_HEAD_CFG = {
    "nc_classes": 3,
    "encoder_channels": [8],
    "decoder_channels": [8],
}

_SCHEMA = pa.schema([
    pa.field(
        "image",
        pa.struct([
            pa.field("bytes", pa.binary()),
            pa.field("path", pa.string()),
        ]),
    ),
    pa.field("instance_map", pa.binary()),
    pa.field("class_map", pa.binary()),
    pa.field("sample_id", pa.string()),
    pa.field("source_id", pa.string()),
    pa.field("usage", pa.string()),
])

_TILE = 16


def _make_augmentation_transform():
    task = SegmentationTask(head_config=HEAD_CFG, target_size=(32, 32))
    task_transform = task.get_augmentations_transform()
    return task_transform.augmentation


def _asymmetric_maps():
    """
    Instance/class maps whose support is asymmetric under both flips.

    A centred blob would survive a horizontal or vertical flip unchanged,
    which would make every alignment assertion below pass vacuously.
    """
    instance_map = np.zeros((_TILE, _TILE), dtype=np.int32)
    class_map = np.zeros((_TILE, _TILE), dtype=np.uint8)
    # Two blobs, both off-centre and at different corners.
    instance_map[2:5, 2:5] = 1
    class_map[2:5, 2:5] = 1
    instance_map[9:13, 10:14] = 2
    class_map[9:13, 10:14] = 2
    return instance_map, class_map


def _write_fixture_parquet(path):
    """One tile with asymmetric ground truth and a textured image."""
    instance_map, class_map = _asymmetric_maps()

    rng = np.random.RandomState(0)
    image = rng.randint(0, 255, (_TILE, _TILE, 3), dtype=np.uint8)
    img_buf = _io.BytesIO()
    _Image.fromarray(image).save(img_buf, format="PNG")
    inst_buf = _io.BytesIO()
    np.save(inst_buf, instance_map)
    class_buf = _io.BytesIO()
    np.save(class_buf, class_map)

    row = {
        "image": {"bytes": img_buf.getvalue(), "path": ""},
        "instance_map": inst_buf.getvalue(),
        "class_map": class_buf.getvalue(),
        "sample_id": "042_00000_00000",
        "source_id": "042",
        "usage": "train",
    }
    pq.write_table(
        pa.Table.from_pylist([row], schema=_SCHEMA), path / "042.parquet"
    )


def _flip_only_task_transform():
    """
    Deterministic horizontal flip, so alignment is checkable by construction.
    """
    return TaskTransform(
        augmentation=DenseAugmentation(
            flip_p=1.0, rot90=False, color_jitter_p=0.0, blur_p=0.0, seed=42
        )
    )


class TestDatasetAlignsExtraSemanticKeys:
    """The dataset -- not the task -- is what keeps the maps aligned."""

    def test_flip_reaches_image_mask_instance_map_and_class_map(self, tmp_path):
        _write_fixture_parquet(tmp_path)
        dataset = LynsecDataset(data_dir=tmp_path)
        raw = dataset[0]
        raw_image = raw["image"].copy()
        raw_mask = raw["mask"].copy()
        raw_instance = raw["instance_map"].copy()
        raw_class = raw["class_map"].copy()

        dataset.set_augmentations_transform(_flip_only_task_transform())
        augmented = dataset[0]

        expected = np.fliplr
        np.testing.assert_array_equal(augmented["image"], expected(raw_image))
        np.testing.assert_array_equal(augmented["mask"], expected(raw_mask))
        np.testing.assert_array_equal(
            augmented["instance_map"], expected(raw_instance)
        )
        np.testing.assert_array_equal(
            augmented["class_map"], expected(raw_class)
        )
        # Sanity: the fixture is genuinely asymmetric, so the assertions
        # above could actually have failed.
        assert not np.array_equal(raw_instance, expected(raw_instance))

    def test_real_pipeline_keeps_the_three_maps_mutually_consistent(
        self, tmp_path
    ):
        # The real CellViT augmentation (D4 + colour ops). Its exact
        # geometric outcome is not asserted -- what must hold is that all
        # three ground-truth maps moved together. `mask` is derived from
        # instance_map/class_map, so their supports agree before
        # augmentation and must still agree after it.
        _write_fixture_parquet(tmp_path)
        dataset = LynsecDataset(data_dir=tmp_path)
        task = CellViTInstanceSegmentationTask(
            head_config=CELLVIT_HEAD_CFG, target_size=(_TILE, _TILE)
        )

        seen_geometries = set()
        for epoch in range(12):
            task_transform = task.get_augmentations_transform()
            task_transform.set_epoch(epoch)
            dataset.set_augmentations_transform(task_transform)
            sample = dataset[0]

            instance_fg = sample["instance_map"] > 0
            class_fg = sample["class_map"] > 0
            mask_fg = sample["mask"] > 0
            np.testing.assert_array_equal(instance_fg, class_fg)
            np.testing.assert_array_equal(instance_fg, mask_fg)
            seen_geometries.add(instance_fg.tobytes())

        # Detection power: if the maps were frozen (or all identical), the
        # consistency assertions would pass vacuously.
        assert len(seen_geometries) > 1


class TestTaskDoesNotReplay:
    def test_aligned_ground_truth_is_a_passthrough_in_train_mode(self):
        # With the dataset aligning the maps in-band, a second
        # augmentation here would double-transform the targets.
        task = CellViTInstanceSegmentationTask(
            head_config=CELLVIT_HEAD_CFG, target_size=(_TILE, _TILE)
        )
        instance_map, class_map = _asymmetric_maps()
        batch = {
            "image": torch.zeros(1, 3, _TILE, _TILE),
            "instance_map": torch.from_numpy(
                instance_map[None].astype(np.int64)
            ),
            "class_map": torch.from_numpy(class_map[None].astype(np.int64)),
            "sample_index": torch.tensor([0]),
        }
        assert task.use_augmentations is True

        aligned_instance, aligned_class = task._aligned_ground_truth(batch)

        np.testing.assert_array_equal(
            aligned_instance.numpy(), batch["instance_map"].numpy()
        )
        np.testing.assert_array_equal(
            aligned_class.numpy(), batch["class_map"].numpy()
        )


class TestEpochVariesTheAugmentation:
    def _sample(self):
        rng = np.random.RandomState(123)
        image = rng.randint(0, 255, (32, 32, 3), dtype=np.uint8)
        mask = np.zeros((32, 32), dtype=np.int64)
        mask[5, 7] = 1
        return {"image": image, "mask": mask}

    def test_same_sample_index_differs_across_epochs(self):
        augmentation = _make_augmentation_transform()
        outcomes = set()
        for epoch in range(20):
            augmentation.set_epoch(epoch)
            out = augmentation(self._sample(), 7, map_keys=("mask",))
            outcomes.add(out["mask"].tobytes())

        assert len(outcomes) > 1, (
            "the same sample_index must not receive the identical geometric "
            "augmentation on every epoch"
        )

    def test_epoch_stride_does_not_alias_onto_neighbouring_samples(self):
        # A naive `+ epoch` would make (sample 8, epoch 0) and (sample 7,
        # epoch 1) share an RNG stream, correlating neighbours across
        # epochs. The prime stride is what prevents that.
        augmentation = _make_augmentation_transform()
        assert augmentation.sample_seed(8) != (
            augmentation.set_epoch(1) or augmentation.sample_seed(7)
        )
