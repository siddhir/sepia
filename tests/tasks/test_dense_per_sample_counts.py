"""The dense tasks' `postprocess` must emit ONE ROW PER SAMPLE.

A `.sum()` over the batch dimension as well as over pixels or instances
would collapse a whole batch into a single `(1, C)` row and make
per-sample TP/FP/FN unrecoverable -- you could not say which tile a model
failed on, join a count back to a `sample_id`, or compare two models tile
by tile. Per-sample rows cost nothing extra, since every one of these
tasks computes its counts per tile in a Python loop or with a per-pixel
elementwise op.

Full masks are the alternative and are not an option: sized at ~92 TB raw
for the benchmark matrix, against ~17-23 bytes per row for these counts.

Two properties are pinned here, per task:

1. the returned tensors have `B` rows, and row `b` holds sample `b`'s own
   counts (checked by constructing batches whose samples differ);
2. `compute_metrics` does not depend on the grouping -- it reduces with
   `.sum(0)` over rows, so summing the per-sample rows down to a single
   batch row must give exactly the same metrics.

Property 2 keeps the metrics independent of how rows are batched.
"""

import numpy as np
import pytest
import torch

from sepia.tasks.cellvit_instance_segmentation import (
    CellViTInstanceSegmentationTask,
)
from sepia.tasks.instance_segmentation import InstanceSegmentationTask
from sepia.tasks.point_detection import PointDetectionTask
from sepia.tasks.segmentation import SegmentationTask

COUNT_KEYS = ("tp", "fp", "fn")


def _assert_per_sample(outputs: dict, nb_samples: int, nb_columns: int):
    """Every returned tensor is (B, C), not (1, C)."""
    for key, value in outputs.items():
        assert value.shape == (nb_samples, nb_columns), (
            f"{key} has shape {tuple(value.shape)}, expected "
            f"({nb_samples}, {nb_columns}) -- one row per sample"
        )


def _batch_summed(outputs: dict) -> dict:
    """The batch-summed `(1, C)` grouping, built from the per-sample rows."""
    return {k: v.sum(0, keepdim=True) for k, v in outputs.items()}


# ==============================================================================
# SegmentationTask -- per-pixel counts
# ==============================================================================


def _segmentation_task(nb_classes: int) -> SegmentationTask:
    return SegmentationTask(
        head_config={
            "encoder_channels": [4, 8],
            "decoder_channels": [4],
            "nb_classes": nb_classes,
        },
        target_size=(8, 8),
        use_augmentations=False,
    )


class TestSegmentationPerSampleCounts:
    def test_binary_counts_are_per_sample(self):
        task = _segmentation_task(2)
        # Sample 0: prediction and target agree everywhere (all TP).
        # Sample 1: prediction is all foreground, target all background
        # (all FP). Distinct enough that a batch sum could not fake it.
        logits = torch.stack([
            torch.full((1, 4, 4), 10.0),
            torch.full((1, 4, 4), 10.0),
        ])
        mask = torch.stack([
            torch.ones(4, 4, dtype=torch.int64),
            torch.zeros(4, 4, dtype=torch.int64),
        ])

        outputs = task.postprocess(logits, {"mask": mask})

        _assert_per_sample(outputs, nb_samples=2, nb_columns=1)
        assert outputs["tp"].tolist() == [[16], [0]]
        assert outputs["fp"].tolist() == [[0], [16]]
        assert outputs["fn"].tolist() == [[0], [0]]

    def test_binary_pixel_total_is_per_sample_not_per_batch(self):
        """`pred_fg_rate` divides summed pred_pos by summed pixel_total, so
        a per-BATCH pixel_total would make the ratio wrong the moment the
        rows are grouped differently.
        """
        task = _segmentation_task(2)
        logits = torch.full((3, 1, 4, 4), 10.0)
        mask = torch.ones(3, 4, 4, dtype=torch.int64)

        outputs = task.postprocess(logits, {"mask": mask})

        assert outputs["pixel_total"].tolist() == [[16], [16], [16]]
        # ...and the metric it feeds is still 1.0 (all pixels predicted fg).
        metrics = task.compute_metrics(outputs)
        assert metrics["pred_fg_rate"] == pytest.approx(1.0)

    def test_multiclass_counts_are_per_sample(self):
        task = _segmentation_task(3)
        # One-hot logits: sample 0 predicted entirely class 0, sample 1
        # entirely class 2.
        logits = torch.zeros(2, 3, 4, 4)
        logits[0, 0] = 10.0
        logits[1, 2] = 10.0
        mask = torch.zeros(2, 4, 4, dtype=torch.int64)
        mask[1] = 2

        outputs = task.postprocess(logits, {"mask": mask})

        _assert_per_sample(outputs, nb_samples=2, nb_columns=3)
        # Sample 0: 16 TP on class 0. Sample 1: 16 TP on class 2.
        assert outputs["tp"].tolist() == [[16, 0, 0], [0, 0, 16]]

    @pytest.mark.parametrize("nb_classes", [2, 3])
    def test_metrics_match_the_batch_summed_grouping(self, nb_classes):
        task = _segmentation_task(nb_classes)
        generator = torch.Generator().manual_seed(0)
        logits = torch.randn(
            5, 1 if nb_classes == 2 else nb_classes, 4, 4, generator=generator
        )
        mask = torch.randint(
            0, nb_classes, (5, 4, 4), generator=generator, dtype=torch.int64
        )

        outputs = task.postprocess(logits, {"mask": mask})

        assert task.compute_metrics(outputs) == task.compute_metrics(
            _batch_summed(outputs)
        )


# ==============================================================================
# PointDetectionTask -- per-tile greedy centroid matching
# ==============================================================================


def _point_detection_task(nb_classes: int) -> PointDetectionTask:
    return PointDetectionTask(
        head_config={
            "encoder_channels": [4, 8],
            "decoder_channels": [4],
            "nb_classes": nb_classes,
        },
        class_names=[f"c{i}" for i in range(nb_classes)],
        hit_radius_um=1.0,
        mpp=1.0,
        conf_threshold=0.5,
        target_size=(16, 16),
    )


def _point_batch(nb_samples: int, nb_classes: int, size: int = 16) -> dict:
    """One ground-truth point per (sample, class), at distinct positions."""
    max_points = nb_classes
    points_xy = torch.zeros(nb_samples, max_points, 2, dtype=torch.int64)
    points_class = torch.zeros(nb_samples, max_points, dtype=torch.int64)
    n_points = torch.full((nb_samples,), max_points, dtype=torch.int64)
    for sample in range(nb_samples):
        for cls in range(nb_classes):
            points_xy[sample, cls] = torch.tensor([4 + 3 * cls, 4 + 3 * cls])
            points_class[sample, cls] = cls
    return {
        "heatmap": torch.zeros(nb_samples, nb_classes, size, size),
        "points_xy": points_xy,
        "points_class": points_class,
        "n_points": n_points,
    }


class TestPointDetectionPerSampleCounts:
    def test_counts_are_per_sample(self):
        nb_samples, nb_classes = 3, 2
        task = _point_detection_task(nb_classes)
        batch = _point_batch(nb_samples, nb_classes)

        # Sample 0 fires exactly on its GT points; samples 1 and 2 predict
        # nothing at all. So row 0 must be all TP and rows 1-2 all FN --
        # a batch sum would report one blended row instead.
        logits = torch.full((nb_samples, nb_classes, 16, 16), -10.0)
        for cls in range(nb_classes):
            x = int(batch["points_xy"][0, cls, 0])
            y = int(batch["points_xy"][0, cls, 1])
            logits[0, cls, y, x] = 10.0

        outputs = task.postprocess(logits, batch)

        _assert_per_sample(outputs, nb_samples, nb_classes)
        assert outputs["tp"][0].tolist() == [1.0] * nb_classes
        assert outputs["tp"][1:].sum().item() == 0.0
        assert outputs["fn"][0].sum().item() == 0.0
        assert outputs["fn"][1].tolist() == [1.0] * nb_classes
        assert outputs["fn"][2].tolist() == [1.0] * nb_classes

    def test_metrics_match_the_batch_summed_grouping(self):
        nb_samples, nb_classes = 4, 3
        task = _point_detection_task(nb_classes)
        batch = _point_batch(nb_samples, nb_classes)
        generator = torch.Generator().manual_seed(1)
        logits = torch.randn(
            nb_samples, nb_classes, 16, 16, generator=generator
        )

        outputs = task.postprocess(logits, batch)

        assert task.compute_metrics(outputs) == task.compute_metrics(
            _batch_summed(outputs)
        )


# ==============================================================================
# CellViT / 4-class instance segmentation -- per-tile instance matching
# ==============================================================================

_CELLVIT_HEAD = {
    "encoder_channels": [4, 8],
    "decoder_channels": [4],
    "nc_classes": 3,  # background + 2 foreground
}


def _two_sample_instance_batch() -> dict:
    """Sample 0 carries one positive instance; sample 1 carries none."""
    instance_map = torch.zeros(2, 16, 16, dtype=torch.int64)
    instance_map[0, 4:10, 4:10] = 1
    class_map = torch.where(instance_map > 0, 2, 0)
    return {
        "instance_map": instance_map,
        "class_map": class_map,
        "sample_index": torch.arange(2),
    }


class TestCellViTPerSampleCounts:
    def test_counts_are_per_sample(self):
        task = CellViTInstanceSegmentationTask(
            head_config=_CELLVIT_HEAD,
            target_size=(16, 16),
            use_augmentations=False,
        )
        task.setup(stats=None)
        task.get_head().eval()
        batch = _two_sample_instance_batch()

        # Nothing is predicted anywhere (np logits far negative), so the
        # only non-zero row must be sample 0's FN -- the sample that has a
        # ground-truth instance.
        logits = {
            "np": torch.full((2, 1, 16, 16), -10.0),
            "hv": torch.zeros(2, 2, 16, 16),
            "nc": torch.zeros(2, _CELLVIT_HEAD["nc_classes"], 16, 16),
        }

        outputs = task.postprocess(logits, batch)

        _assert_per_sample(outputs, nb_samples=2, nb_columns=2)
        assert outputs["fn"][0].sum().item() == 1.0
        assert outputs["fn"][1].sum().item() == 0.0
        assert outputs["tp"].sum().item() == 0.0

    def test_metrics_match_the_batch_summed_grouping(self):
        task = CellViTInstanceSegmentationTask(
            head_config=_CELLVIT_HEAD,
            target_size=(16, 16),
            use_augmentations=False,
        )
        task.setup(stats=None)
        task.get_head().eval()
        batch = _two_sample_instance_batch()
        generator = torch.Generator().manual_seed(2)
        logits = {
            "np": torch.randn(2, 1, 16, 16, generator=generator),
            "hv": torch.randn(2, 2, 16, 16, generator=generator),
            "nc": torch.randn(
                2, _CELLVIT_HEAD["nc_classes"], 16, 16, generator=generator
            ),
        }

        outputs = task.postprocess(logits, batch)

        assert task.compute_metrics(outputs) == task.compute_metrics(
            _batch_summed(outputs)
        )


class TestInstanceSegmentationPerSampleCounts:
    """The 4-class watershed task. It shares `compute_metrics` with the
    CellViT variant, so its rows must be per-sample too.
    """

    @staticmethod
    def _task() -> InstanceSegmentationTask:
        return InstanceSegmentationTask(
            head_config={
                "encoder_channels": [4, 8],
                "decoder_channels": [4],
                "nb_classes": 4,
            },
            target_size=(16, 16),
            use_augmentations=False,
        )

    def test_counts_are_per_sample(self):
        task = self._task()
        batch = _two_sample_instance_batch()
        # All-background prediction: sample 0's single GT instance is a
        # false negative, sample 1 has nothing at all.
        logits = torch.zeros(2, 4, 16, 16)
        logits[:, 0] = 10.0

        outputs = task.postprocess(logits, batch)

        _assert_per_sample(outputs, nb_samples=2, nb_columns=2)
        assert outputs["fn"][0].sum().item() == 1.0
        assert outputs["fn"][1].sum().item() == 0.0

    def test_metrics_match_the_batch_summed_grouping(self):
        task = self._task()
        batch = _two_sample_instance_batch()
        generator = torch.Generator().manual_seed(3)
        logits = torch.randn(2, 4, 16, 16, generator=generator)

        outputs = task.postprocess(logits, batch)

        assert task.compute_metrics(outputs) == task.compute_metrics(
            _batch_summed(outputs)
        )


# ==============================================================================
# The whole point: a count row can be joined to a sample id
# ==============================================================================


def test_dense_rows_line_up_with_the_batch_sample_ids():
    """The reason for all of the above: `OutputAccumulator` harvests
    `sample_id` from the batch, so row `b` of a dense count tensor and
    entry `b` of `sample_id` describe the same tile. A batch sum would
    leave one row for many ids and no correspondence at all.
    """
    from sepia.accumulator import OutputAccumulator

    task = _segmentation_task(2)
    accumulator = OutputAccumulator(retain_per_sample=True)

    ids = [["tile_a", "tile_b"], ["tile_c"]]
    for batch_ids in ids:
        nb = len(batch_ids)
        logits = torch.full((nb, 1, 4, 4), 10.0)
        mask = torch.ones(nb, 4, 4, dtype=torch.int64)
        accumulator.update(
            outputs=task.postprocess(logits, {"mask": mask}),
            batch={"sample_id": batch_ids, "mask": mask},
        )
    accumulator.compute(task)

    assert accumulator.sample_ids == ["tile_a", "tile_b", "tile_c"]
    assert accumulator.per_sample is not None
    assert accumulator.per_sample["tp"].shape == (3, 1)
    assert np.array_equal(
        accumulator.per_sample["tp"].numpy().ravel(), [16, 16, 16]
    )
