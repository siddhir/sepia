import time

import numpy as np
import pytest
import torch
from scipy import ndimage as ndi

from sepia.tasks.cellvit_instance_segmentation import (
    CellViTInstanceSegmentationTask,
    _hv_guided_instances,
    derive_hv_maps,
)

HEAD_CFG = {
    "nc_classes": 3,
    "encoder_channels": [8, 16],
    "decoder_channels": [8],
}


def _make_task(**overrides):
    kwargs = {
        "head_config": HEAD_CFG,
        "target_size": (16, 16),
        "device": "cpu",
        # The HoVer-Net prediction-side cleanup is off by default here.
        # Its min_object_size=10 / 3x3 opening are tuned for the 256x256
        # (and 560x560) resolution `postprocess` actually runs at, and
        # would erase every marker in this file's 8x16/16x16 toy
        # geometries -- whose instances are 16-20 pixels total. Tests that
        # are *about* the cleanup live in TestPredictionSideCleanup below
        # and build realistically-sized inputs; every other test here is
        # about matching, class bookkeeping or HV separation and wants the
        # raw watershed.
        "min_object_size": 0,
        "marker_opening_size": 0,
    }
    kwargs.update(overrides)
    return CellViTInstanceSegmentationTask(**kwargs)


#: Same opt-out for the direct `_hv_guided_instances` calls below.
_NO_CLEANUP = {
    "min_object_size": 0,
    "marker_opening_size": 0,
}
#: The task defaults, for the tests that are about the cleanup.
_CLEANUP = {
    "min_object_size": 10,
    "marker_opening_size": 3,
}


def _two_touching_nuclei_instance_map(shape=(26, 26), vertical=False):
    # Two 10x10 nuclei touching directly: no background gap and (for the
    # boundary-class comparison) no boundary ring.
    instance_map = np.zeros(shape, dtype=np.int64)
    if vertical:
        instance_map[2:12, 4:14] = 1
        instance_map[12:22, 4:14] = 2
    else:
        instance_map[4:14, 2:12] = 1
        instance_map[4:14, 12:22] = 2
    return instance_map


class TestDeriveHvMaps:
    def test_background_pixels_are_zero(self):
        instance_map = np.zeros((10, 10), dtype=np.int64)
        instance_map[2:5, 2:5] = 1
        hv = derive_hv_maps(instance_map)
        background = instance_map == 0
        assert (hv[0][background] == 0).all()
        assert (hv[1][background] == 0).all()

    def test_centroid_pixel_is_near_zero(self):
        instance_map = np.zeros((11, 11), dtype=np.int64)
        instance_map[3:8, 3:8] = 1  # symmetric 5x5 block, centroid at (5, 5)
        hv = derive_hv_maps(instance_map)
        assert abs(hv[0, 5, 5]) < 1e-6
        assert abs(hv[1, 5, 5]) < 1e-6

    def test_extreme_pixels_are_normalized_to_plus_minus_one(self):
        instance_map = np.zeros((11, 11), dtype=np.int64)
        instance_map[3:8, 3:8] = 1  # rows/cols 3..7, centroid row/col = 5
        hv = derive_hv_maps(instance_map)
        # Top row of the block (row 3) is the extreme in the vertical direction.
        assert hv[1, 3, 5] == pytest.approx(-1.0)
        assert hv[1, 7, 5] == pytest.approx(1.0)
        # Left column (col 3) is the extreme in the horizontal direction.
        assert hv[0, 5, 3] == pytest.approx(-1.0)
        assert hv[0, 5, 7] == pytest.approx(1.0)

    def test_single_pixel_instance_does_not_divide_by_zero(self):
        instance_map = np.zeros((5, 5), dtype=np.int64)
        instance_map[2, 2] = 1
        hv = derive_hv_maps(instance_map)
        assert hv[0, 2, 2] == 0.0
        assert hv[1, 2, 2] == 0.0
        assert np.isfinite(hv).all()

    def test_instances_are_normalized_independently(self):
        instance_map = np.zeros((20, 20), dtype=np.int64)
        instance_map[1:4, 1:4] = 1  # small 3x3 instance, half-extent 1
        instance_map[10:20, 10:20] = 2  # large 10x10 instance, half-extent ~4.5
        hv = derive_hv_maps(instance_map)
        # Both instances' extreme edge pixels normalize to the same +-1
        # scale despite very different absolute sizes.
        assert hv[1, 1, 2] == pytest.approx(-1.0)  # top row of instance 1
        assert hv[1, 10, 15] == pytest.approx(-1.0)  # top row of instance 2

    def test_dtype_and_shape(self):
        instance_map = np.zeros((16, 16), dtype=np.int64)
        instance_map[4:8, 4:8] = 1
        hv = derive_hv_maps(instance_map)
        assert hv.shape == (2, 16, 16)
        assert hv.dtype == np.float32

    def test_many_instances_completes_quickly(self):
        # derive_hv_maps must stay O(H*W + n_instances), not degrade into
        # an O(n_instances * H * W) pattern: a 256x256 map with more than
        # 2000 instances must take well under a second.
        rng = np.random.RandomState(0)
        instance_map = np.zeros((256, 256), dtype=np.int64)
        next_id = 1
        for y in range(0, 256, 4):
            for x in range(0, 256, 4):
                if rng.random() < 0.7:
                    instance_map[y : y + 3, x : x + 3] = next_id
                    next_id += 1
        assert next_id > 2000  # sanity: genuinely many instances

        start = time.monotonic()
        derive_hv_maps(instance_map)
        elapsed = time.monotonic() - start
        assert elapsed < 1.0, (
            f"derive_hv_maps took {elapsed:.2f}s, expected < 1.0s"
        )


class TestHvGuidedInstances:
    def test_empty_foreground_returns_no_instances(self):
        fg_mask = np.zeros((8, 8), dtype=bool)
        hv = np.zeros((2, 8, 8), dtype=np.float32)
        nc_pred = np.zeros((8, 8), dtype=np.int64)
        instance_map, classes = _hv_guided_instances(
            fg_mask, hv, nc_pred, **_NO_CLEANUP
        )
        assert not instance_map.any()
        assert classes == {}

    def test_perfect_hv_signal_separates_two_touching_nuclei(self):
        # Given an ACCURATE hv/np signal for two nuclei touching directly
        # (no background gap, no boundary ring), HV-guided watershed must
        # still recover 2 instances.
        true_instance_map = _two_touching_nuclei_instance_map()
        fg_mask = true_instance_map > 0
        hv = derive_hv_maps(true_instance_map)
        nc_pred = np.where(fg_mask, 1, 0)  # any valid non-background class

        instance_map, classes = _hv_guided_instances(
            fg_mask, hv, nc_pred, **_NO_CLEANUP
        )

        n_instances = len(np.unique(instance_map)) - 1
        assert n_instances == 2, (
            f"expected 2 separated instances, got {n_instances} -- "
            f"instance_map=\n{instance_map}"
        )
        assert len(classes) == 2

    def test_vertically_touching_nuclei_separate_too(self):
        # Both orientations must separate.
        true_instance_map = _two_touching_nuclei_instance_map(vertical=True)
        fg_mask = true_instance_map > 0
        hv = derive_hv_maps(true_instance_map)
        nc_pred = np.where(fg_mask, 1, 0)

        instance_map, classes = _hv_guided_instances(
            fg_mask, hv, nc_pred, **_NO_CLEANUP
        )

        n_instances = len(np.unique(instance_map)) - 1
        assert n_instances == 2, (
            f"expected 2 separated instances, got {n_instances} -- "
            f"instance_map=\n{instance_map}"
        )
        assert len(classes) == 2

    def test_packed_small_nuclei_separate_with_the_default_cleanup(self):
        # 25 touching nuclei of radius 5 on an 8 px grid, as in DeepLIIF.
        yy, xx = np.mgrid[:56, :56]
        true_instance_map = np.zeros((56, 56), dtype=np.int64)
        for k in range(25):
            cy, cx = 12 + 8 * (k // 5), 12 + 8 * (k % 5)
            disc = (yy - cy) ** 2 + (xx - cx) ** 2 <= 25
            true_instance_map[disc & (true_instance_map == 0)] = k + 1
        fg_mask = true_instance_map > 0
        hv = derive_hv_maps(true_instance_map)

        instance_map, _ = _hv_guided_instances(
            fg_mask, hv, fg_mask.astype(np.int64), **_CLEANUP
        )

        assert len(np.unique(instance_map)) - 1 == 25


def _nuclei_grid_instance_map(
    shape=(256, 256), size=20, stride=48, speckles=0, seed=0
):
    """
    A realistically-scaled prediction: square nuclei on a grid, optionally
    peppered with isolated single-pixel NP speckle in the background.

    Returns `(instance_map, n_nuclei)`; the speckles are deliberately NOT
    given instance ids, since they stand in for NP-branch noise rather
    than for anything real.
    """
    instance_map = np.zeros(shape, dtype=np.int64)
    next_id = 1
    for y in range(4, shape[0] - size, stride):
        for x in range(4, shape[1] - size, stride):
            instance_map[y : y + size, x : x + size] = next_id
            next_id += 1
    n_nuclei = next_id - 1

    if speckles:
        rng = np.random.RandomState(seed)
        placed = 0
        while placed < speckles:
            y = rng.randint(0, shape[0])
            x = rng.randint(0, shape[1])
            # Keep speckle isolated: only drop it on background whose
            # 8-neighbourhood is also background.
            y0, y1 = max(0, y - 1), min(shape[0], y + 2)
            x0, x1 = max(0, x - 1), min(shape[1], x + 2)
            if instance_map[y0:y1, x0:x1].any():
                continue
            instance_map[y, x] = -1  # marker for "speckle", see below
            placed += 1

    return instance_map, n_nuclei


class TestPredictionSideCleanup:
    """
    HoVer-Net's prediction-side cleanup, at the resolution it is tuned for.

    `postprocess` interpolates np/hv/nc up to the ground-truth size before
    calling `_hv_guided_instances`, so the watershed runs at 256x256
    -- the scale HoVer-Net's `min_size=10` was set at.
    These tests therefore build 256x256 inputs rather than reusing this
    file's 8x16 toy geometries.
    """

    @staticmethod
    def _prediction(speckles: int):
        labelled, n_nuclei = _nuclei_grid_instance_map(speckles=speckles)
        # Speckle is foreground for the NP branch but carries no HV signal
        # -- exactly how a noisy NP head fails.
        fg_mask = labelled != 0
        nuclei_only = np.where(labelled > 0, labelled, 0)
        hv = derive_hv_maps(nuclei_only)
        nc_pred = np.where(fg_mask, 1, 0)
        return fg_mask, hv, nc_pred, n_nuclei

    def test_cleanup_removes_the_speckle_instances(self):
        fg_mask, hv, nc_pred, n_nuclei = self._prediction(speckles=300)
        instance_map, classes = _hv_guided_instances(
            fg_mask,
            hv,
            nc_pred,
            **_CLEANUP,
        )
        n_instances = len(np.unique(instance_map)) - 1
        assert n_instances == n_nuclei, (
            f"expected the {n_nuclei} real nuclei and nothing else, got "
            f"{n_instances}"
        )
        assert len(classes) == n_nuclei

    def test_cleanup_does_not_erase_real_nuclei(self):
        # The other half of the trade: min_object_size must not eat
        # genuine 20x20 objects. Same geometry, no speckle at all.
        fg_mask, hv, nc_pred, n_nuclei = self._prediction(speckles=0)
        instance_map, _ = _hv_guided_instances(
            fg_mask,
            hv,
            nc_pred,
            **_CLEANUP,
        )
        n_instances = len(np.unique(instance_map)) - 1
        assert n_instances == n_nuclei

    def test_all_foreground_smaller_than_min_size_returns_no_instances(self):
        # The `fg_mask.any()` re-check after filtering: a prediction made
        # entirely of speckle must return cleanly, not crash.
        fg_mask = np.zeros((64, 64), dtype=bool)
        fg_mask[10, 10] = True
        fg_mask[40, 30] = True
        hv = np.zeros((2, 64, 64), dtype=np.float32)
        nc_pred = np.where(fg_mask, 1, 0)
        instance_map, classes = _hv_guided_instances(
            fg_mask, hv, nc_pred, min_object_size=10
        )
        assert not instance_map.any()
        assert classes == {}

    def test_ground_truth_is_never_min_size_filtered(self):
        # Ground-truth instances can be tiny, down to single pixels. A
        # min-size filter applied to ground truth would delete those labels,
        # so the cleanup
        # must live strictly on the prediction side. Asserted by giving
        # the task an empty prediction: every single-pixel GT instance
        # must still be counted, as a false negative.
        task = _make_task(use_augmentations=False, **_CLEANUP)
        task.setup(stats=None)

        b, h, w = 1, 32, 32
        instance_map = torch.zeros(b, h, w, dtype=torch.int64)
        class_map = torch.zeros(b, h, w, dtype=torch.int64)
        n_gt = 6
        for idx in range(1, n_gt + 1):
            instance_map[0, 3 * idx, 3 * idx] = idx  # one pixel each
            class_map[0, 3 * idx, 3 * idx] = 2  # positive
        assert int((instance_map > 0).sum()) == n_gt

        logits = {
            "np": torch.full((b, 1, h, w), -8.0),  # nothing is foreground
            "hv": torch.zeros(b, 2, h, w),
            "nc": torch.zeros(b, task.nc_classes, h, w),
        }
        batch = {
            "instance_map": instance_map,
            "class_map": class_map,
            "sample_index": torch.arange(b),
        }

        outputs = task.postprocess(logits, batch)
        assert outputs["tp"].sum().item() == 0.0
        assert outputs["fp"].sum().item() == 0.0
        assert outputs["fn"].sum().item() == float(n_gt), (
            "single-pixel ground-truth instances went missing -- the "
            "min-size filter has leaked onto the ground-truth side"
        )


class TestCellViTInstanceSegmentationTask:
    def test_nc_classes_below_2_raises(self):
        with pytest.raises(ValueError):
            _make_task(head_config={**HEAD_CFG, "nc_classes": 1})

    def test_class_weights_reach_both_ce_and_dice_terms_of_nc_loss(self):
        task = _make_task(class_weights=[1.0, 2.0, 3.0])
        ce, dice = task.nc_loss.losses
        assert torch.allclose(ce.weight, torch.tensor([1.0, 2.0, 3.0]))
        assert torch.allclose(dice.class_weights, torch.tensor([1.0, 2.0, 3.0]))

    def test_class_weights_wrong_length_raises(self):
        with pytest.raises(ValueError, match="class_weights"):
            _make_task(class_weights=[1.0, 2.0])  # nc_classes=3 expected

    def test_np_dice_ignore_empty_forwarded(self):
        task = _make_task(np_dice_ignore_empty=True)
        _, dice = task.np_loss.losses
        assert dice.ignore_empty is True

    def test_build_head_returns_cellvit_head_with_configured_nc_classes(self):
        task = _make_task()
        task.setup(stats=None)
        head = task.get_head()
        assert head.nc_branch.final_conv.out_channels == HEAD_CFG["nc_classes"]

    def test_compute_loss_shape_and_gradient_flow(self):
        task = _make_task(use_augmentations=False)
        task.setup(stats=None)
        head = task.get_head()
        head.train()

        b, h, w = 2, 16, 16
        logits = {
            "np": torch.randn(b, 1, h, w, requires_grad=True),
            "hv": torch.randn(b, 2, h, w, requires_grad=True),
            "nc": torch.randn(
                b, HEAD_CFG["nc_classes"], h, w, requires_grad=True
            ),
        }
        instance_map = torch.zeros(b, h, w, dtype=torch.int64)
        instance_map[:, 4:12, 4:12] = 1
        class_map = torch.where(instance_map > 0, 1, 0)
        batch = {
            "instance_map": instance_map,
            "class_map": class_map,
            "sample_index": torch.arange(b),
        }

        loss = task.compute_loss(logits, batch)
        assert loss.dim() == 0
        loss.backward()
        assert logits["np"].grad is not None
        assert logits["hv"].grad is not None
        assert logits["nc"].grad is not None

    def test_compute_loss_sanitizes_out_of_range_class_map_values(self):
        # 2/379 lynsec_256_20X samples have class_map values (e.g. 126)
        # outside the valid [0, nc_classes) range, a data quality issue in
        # the preprocessed dataset. InstanceSegmentationTask tolerates them
        # since its class derivation only does equality checks (== 2 /
        # != 0). This task's nc_loss feeds class_map directly into
        # CrossEntropyLoss/one_hot, which has zero tolerance for
        # out-of-range targets (IndexError on CPU; a CUDA device-side
        # assert on GPU). compute_loss must sanitize out-of-range values
        # (treat as background) rather than crash.
        task = _make_task(use_augmentations=False)
        task.setup(stats=None)
        head = task.get_head()
        head.train()

        b, h, w = 1, 16, 16
        logits = {
            "np": torch.randn(b, 1, h, w, requires_grad=True),
            "hv": torch.randn(b, 2, h, w, requires_grad=True),
            "nc": torch.randn(
                b, HEAD_CFG["nc_classes"], h, w, requires_grad=True
            ),
        }
        instance_map = torch.zeros(b, h, w, dtype=torch.int64)
        instance_map[:, 4:12, 4:12] = 1
        class_map = torch.where(instance_map > 0, 1, 0)
        class_map[0, 0, 0] = 126  # out-of-range, matching the real bad data
        batch = {
            "instance_map": instance_map,
            "class_map": class_map,
            "sample_index": torch.arange(b),
        }

        from loguru import logger

        warnings: list[str] = []
        sink = logger.add(warnings.append, level="WARNING", format="{message}")
        try:
            loss = task.compute_loss(logits, batch)  # must not raise
        finally:
            logger.remove(sink)
        assert warnings == []
        loss.backward()
        assert torch.isfinite(loss)

    def test_compute_metrics_delegates_to_shared_pq_function(self):
        from sepia.tasks.instance_segmentation import (
            compute_panoptic_quality_metrics,
        )

        task = _make_task()
        outputs = {
            "tp": torch.tensor([[3.0, 2.0]], dtype=torch.float64),
            "fp": torch.tensor([[1.0, 0.0]], dtype=torch.float64),
            "fn": torch.tensor([[0.0, 1.0]], dtype=torch.float64),
            "sum_iou": torch.tensor([[2.5, 1.8]], dtype=torch.float64),
        }
        assert task.compute_metrics(
            outputs
        ) == compute_panoptic_quality_metrics(outputs)


# A 3-foreground-class cohort: {0=background, 1..3=classes}, so the NC
# branch has NB_CLASSES + 1 = 4 channels. No registered dataset takes the
# N-class path (EndoNuke, whose ground truth is clicks rather than
# boundaries, is scored by point detection), so these class names are a
# synthetic fixture. Exercising the path keeps the metric keys right for
# the next multi-class cohort.
THREE_CLASS_HEAD_CFG = {
    "nc_classes": 4,
    "encoder_channels": [8, 16],
    "decoder_channels": [8],
}
THREE_CLASS_NAMES = ["stroma", "epithelium", "other"]


class TestClassNames:
    """
    Every current nuclei dataset is binary marker-negative/marker-positive.
    The task takes its class names from config so the metric keys say which
    class they mean, and so a >2-class cohort is reported correctly rather
    than having its third class computed and dropped.
    """

    def test_three_class_cohort_reports_its_real_class_names(self):
        task = _make_task(
            head_config=THREE_CLASS_HEAD_CFG, class_names=THREE_CLASS_NAMES
        )
        assert task.nb_classes == 3
        assert task.class_names == ("stroma", "epithelium", "other")

        outputs = {
            "tp": torch.tensor([[5.0, 3.0, 2.0]], dtype=torch.float64),
            "fp": torch.tensor([[1.0, 2.0, 0.0]], dtype=torch.float64),
            "fn": torch.tensor([[0.0, 1.0, 1.0]], dtype=torch.float64),
            "sum_iou": torch.tensor([[4.0, 2.4, 1.6]], dtype=torch.float64),
        }
        metrics = task.compute_metrics(outputs)

        assert set(metrics) == {
            "pq_stroma",
            "pq_epithelium",
            "pq_other",
            "mpq",
            "dq_stroma",
            "dq_epithelium",
            "dq_other",
            "sq_stroma",
            "sq_epithelium",
            "sq_other",
        }
        # No negative/positive mislabelling survives anywhere.
        assert not any("negative" in k or "positive" in k for k in metrics)

    def test_non_binary_nc_classes_requires_explicit_names(self):
        with pytest.raises(ValueError, match="no default naming"):
            _make_task(head_config=THREE_CLASS_HEAD_CFG)

    def test_class_names_length_must_match_nc_classes(self):
        with pytest.raises(ValueError, match="expected nc_classes - 1 = 3"):
            _make_task(
                head_config=THREE_CLASS_HEAD_CFG,
                class_names=["stroma", "other"],
            )


class TestThreeClassPostprocess:
    def test_counts_have_one_column_per_foreground_class(self):
        # The counts tensor has one column per foreground class, so a
        # third class is accumulated and reported rather than dropped.
        task = _make_task(
            head_config=THREE_CLASS_HEAD_CFG,
            class_names=THREE_CLASS_NAMES,
            use_augmentations=False,
        )
        task.setup(stats=None)

        b, h, w = 1, 16, 16
        instance_map = torch.zeros(b, h, w, dtype=torch.int64)
        class_map = torch.zeros(b, h, w, dtype=torch.int64)
        # One instance of each of the three classes.
        for idx, (r0, cls) in enumerate([(1, 1), (6, 2), (11, 3)], start=1):
            instance_map[0, r0 : r0 + 4, 2:6] = idx
            class_map[0, r0 : r0 + 4, 2:6] = cls

        fg = (instance_map > 0).float()
        logits = {
            "np": (fg * 8 - 4).unsqueeze(1),
            "hv": torch.from_numpy(
                np.stack([derive_hv_maps(instance_map[0].numpy())])
            ).float(),
            "nc": torch.nn.functional.one_hot(
                class_map, THREE_CLASS_HEAD_CFG["nc_classes"]
            )
            .permute(0, 3, 1, 2)
            .float()
            * 8,
        }
        batch = {
            "instance_map": instance_map,
            "class_map": class_map,
            "sample_index": torch.arange(b),
        }

        outputs = task.postprocess(logits, batch)
        assert set(outputs) == {"tp", "fp", "fn", "sum_iou"}
        for key, value in outputs.items():
            assert value.shape == (1, 3), f"{key} has shape {value.shape}"

        # Each of the three GT instances is matched in its own column, and
        # none leaks into another's -- including the "other" class in the
        # third column. (The watershed
        # over-segments these synthetic blocks, so each class also picks
        # up a spurious FP; that is unrelated to the class bookkeeping.)
        assert outputs["tp"].sum(0).tolist() == [1.0, 1.0, 1.0]
        assert outputs["fn"].sum(0).tolist() == [0.0, 0.0, 0.0]

        metrics = task.compute_metrics(outputs)
        # All three classes have support, so all three enter mpq.
        assert metrics["pq_other"] > 0.0
        assert metrics["mpq"] == pytest.approx(
            (
                metrics["pq_stroma"]
                + metrics["pq_epithelium"]
                + metrics["pq_other"]
            )
            / 3
        )


@pytest.mark.parametrize(
    ("class_map", "expected_clean", "count_text"),
    [
        (torch.tensor([[[126]]]), [[[0]]], "1 pixel with"),
        (torch.tensor([[[126, 126]]]), [[[0, 0]]], "2 pixels with"),
    ],
)
def test_clamping_out_of_range_classes_is_reported(
    class_map, expected_clean, count_text
):
    from loguru import logger

    from sepia.tasks.cellvit_instance_segmentation import _sanitize_class_map

    messages: list[str] = []
    sink = logger.add(messages.append, level="DEBUG", format="{message}")
    try:
        clean = _sanitize_class_map(class_map, nc_classes=3)
    finally:
        logger.remove(sink)

    assert clean.tolist() == expected_clean
    assert any(count_text in message for message in messages)
    assert all("Clamped" in message for message in messages)


# ------------------------------------------------------------------------------
# Post-processing in the read frame (point-annotated ground truth).
# ------------------------------------------------------------------------------


def _hv_from(np_logits: torch.Tensor) -> torch.Tensor:
    """H/V maps treating each foreground blob of the NP logits as one nucleus."""
    blobs, _ = ndi.label(np_logits[0, 0].numpy() > 0)
    return torch.from_numpy(derive_hv_maps(blobs))[None]


def _blob_logits(read: int, rows: slice, cols: slice, nc_classes: int = 3):
    """Confident NP blob at `rows, cols` of a read x read map, class 1."""
    np_logits = torch.full((1, 1, read, read), -5.0)
    np_logits[0, 0, rows, cols] = 5.0
    nc = torch.zeros(1, nc_classes, read, read)
    nc[:, 1] = 5.0
    return {"np": np_logits, "hv": _hv_from(np_logits), "nc": nc}


def _frame_batch(gt: int, read: int, boxes, flag: bool | None):
    """A gt x gt mask ground truth of class-1 boxes, read at read x read."""
    instance_map = torch.zeros(1, gt, gt, dtype=torch.int64)
    class_map = torch.zeros(1, gt, gt, dtype=torch.int64)
    for i, (rows, cols) in enumerate(boxes, start=1):
        instance_map[0, rows, cols] = i
        class_map[0, rows, cols] = 1
    batch = {
        "image": torch.rand(1, 3, read, read),
        "instance_map": instance_map,
        "class_map": class_map,
        "sample_index": torch.tensor([0]),
    }
    if flag is not None:
        batch["postprocess_at_read_size"] = torch.tensor([flag])
    return batch


def _boxes(*centres):
    """3x3 boxes around (y, x) centres."""
    return [(slice(y - 1, y + 2), slice(x - 1, x + 2)) for y, x in centres]


class TestReadFramePostprocess:
    def test_min_object_size_acts_in_the_read_frame(self):
        # A 3x3 nucleus at the 16 px read size is 9 px, under HoVer-Net's
        # min_object_size 10. Interpolated up to a 32 px ground truth it
        # covers ~36 px and passes the filter: there the constant acts at
        # 2x its intended scale.
        task = _make_task(min_object_size=10)
        logits = _blob_logits(16, slice(6, 9), slice(6, 9))
        # The read-frame blob, nearest-upsampled to the 32 px frame.
        boxes = [(slice(12, 18), slice(12, 18))]

        gt_frame = task.postprocess(logits, _frame_batch(32, 16, boxes, None))
        read_frame = task.postprocess(logits, _frame_batch(32, 16, boxes, True))

        assert gt_frame["tp"][0, 0] == 1  # survived at 32 px
        assert read_frame["tp"][0, 0] == 0  # filtered at 16 px
        assert read_frame["fn"][0, 0] == 1

    def test_flag_with_equal_frames_changes_nothing(self):
        task = _make_task()
        torch.manual_seed(0)
        logits = {
            "np": torch.randn(1, 1, 16, 16) * 3,
            "hv": torch.randn(1, 2, 16, 16) * 0.3,
            "nc": torch.randn(1, 3, 16, 16),
        }
        boxes = _boxes((3, 3), (8, 12), (13, 5))
        on = task.postprocess(logits, _frame_batch(16, 16, boxes, True))
        off = task.postprocess(logits, _frame_batch(16, 16, boxes, None))
        for key in off:
            assert torch.equal(on[key], off[key])

    def test_without_the_flag_a_smaller_read_size_is_ignored(self):
        # A patch-14 backbone reads a 256 px tile at 252: the other CellViT
        # entries score in the ground-truth frame.
        task = _make_task()
        torch.manual_seed(1)
        logits = {
            "np": torch.randn(1, 1, 8, 8) * 3,
            "hv": torch.randn(1, 2, 8, 8) * 0.3,
            "nc": torch.randn(1, 3, 8, 8),
        }
        boxes = _boxes((3, 3), (8, 12))
        small = _frame_batch(16, 14, boxes, None)
        same = _frame_batch(16, 16, boxes, None)
        out_small = task.postprocess(logits, small)
        out_same = task.postprocess(logits, same)
        for key in out_same:
            assert torch.equal(out_small[key], out_same[key])

    def test_mask_ground_truth_gets_a_nearest_upsampled_label_map(self):
        task = _make_task()
        logits = _blob_logits(8, slice(2, 6), slice(2, 6))
        instance_map = torch.zeros(1, 16, 16, dtype=torch.int64)
        instance_map[0, 4:12, 4:12] = 1
        batch = {
            "image": torch.rand(1, 3, 8, 8),
            "instance_map": instance_map,
            "class_map": (instance_map > 0).long(),
            "sample_index": torch.tensor([0]),
            "postprocess_at_read_size": torch.tensor([True]),
        }
        out = task.postprocess(logits, batch)
        assert out["tp"][0, 0] == 1
        assert out["sum_iou"][0, 0].item() == pytest.approx(1.0)


# ------------------------------------------------------------------------------
# Nuclei with an out-of-range class are an ignore region.
# ------------------------------------------------------------------------------


def _ignored_nucleus_batch():
    """Nucleus 1 classed negative; nucleus 2 drawn only with 126."""
    instance_map = torch.zeros(1, 16, 16, dtype=torch.int64)
    class_map = torch.zeros(1, 16, 16, dtype=torch.int64)
    instance_map[0, 2:6, 2:6] = 1
    class_map[0, 2:6, 2:6] = 1
    instance_map[0, 9:13, 9:13] = 2
    class_map[0, 9:13, 9:13] = 126
    return {
        "image": torch.rand(1, 3, 16, 16),
        "instance_map": instance_map,
        "class_map": class_map,
        "sample_index": torch.tensor([0]),
    }


class TestIgnoredNucleiInCellViT:
    def test_negative_ignore_labels_do_not_warn_during_loss(self):
        from loguru import logger

        task = _make_task(use_augmentations=False)
        batch = _ignored_nucleus_batch()
        batch["class_map"][0, 9:13, 9:13] = -1
        logits = {
            "np": torch.randn(1, 1, 16, 16),
            "hv": torch.randn(1, 2, 16, 16),
            "nc": torch.randn(1, 3, 16, 16),
        }
        warnings: list[str] = []
        sink = logger.add(warnings.append, level="WARNING", format="{message}")
        try:
            loss = task.compute_loss(logits, batch)
        finally:
            logger.remove(sink)

        assert torch.isfinite(loss)
        assert warnings == []

    def test_prediction_on_an_ignored_nucleus_is_neither_tp_nor_fp(self):
        task = _make_task()
        batch = _ignored_nucleus_batch()
        np_logits = torch.full((1, 1, 16, 16), -5.0)
        np_logits[0, 0, 2:6, 2:6] = 5.0
        np_logits[0, 0, 9:13, 9:13] = 5.0
        nc = torch.zeros(1, 3, 16, 16)
        nc[:, 1] = 5.0
        logits = {"np": np_logits, "hv": _hv_from(np_logits), "nc": nc}

        out = task.postprocess(logits, batch)
        # Scored as a class, nucleus 2 would make the hit on it a false
        # positive (tp 1, fp 1).
        assert out["tp"][0].tolist() == [1.0, 0.0]
        assert out["fp"][0].tolist() == [0.0, 0.0]
        assert out["fn"][0].tolist() == [0.0, 0.0]

    def test_ignored_pixels_are_void_when_matching(self):
        """One predicted nucleus over a scored nucleus and
        the ignored one beside it, equal widths. Counting the ignored
        pixels would make it an FP and an FN (IoU 0.5); with them void it
        matches the scored nucleus.
        """
        task = _make_task()
        batch = _ignored_nucleus_batch()
        batch["instance_map"].zero_()
        batch["class_map"].zero_()
        batch["instance_map"][0, 4:12, 3:8] = 1
        batch["class_map"][0, 4:12, 3:8] = 1
        batch["instance_map"][0, 4:12, 8:13] = 2
        batch["class_map"][0, 4:12, 8:13] = 126
        np_logits = torch.full((1, 1, 16, 16), -5.0)
        np_logits[0, 0, 4:12, 3:13] = 5.0
        nc = torch.zeros(1, 3, 16, 16)
        nc[:, 1] = 5.0
        logits = {"np": np_logits, "hv": _hv_from(np_logits), "nc": nc}

        out = task.postprocess(logits, batch)
        assert out["tp"][0].tolist() == [1.0, 0.0]
        assert out["fp"][0].tolist() == [0.0, 0.0]
        assert out["fn"][0].tolist() == [0.0, 0.0]
        assert out["sum_iou"][0, 0].item() == pytest.approx(1.0)

    def test_ignored_pixels_carry_no_loss(self):
        task = _make_task(use_augmentations=False)
        batch = _ignored_nucleus_batch()
        torch.manual_seed(0)
        logits = {
            "np": torch.randn(1, 1, 16, 16, requires_grad=True),
            "hv": torch.randn(1, 2, 16, 16, requires_grad=True),
            "nc": torch.randn(1, 3, 16, 16, requires_grad=True),
        }
        loss = task.compute_loss(logits, batch)
        loss.backward()
        # Interior of the ignored nucleus, one pixel in from its edge so
        # the HV Sobel of a kept neighbour cannot reach it.
        inner = (slice(None), slice(None), slice(10, 12), slice(10, 12))
        for key in ("np", "nc"):
            assert torch.count_nonzero(logits[key].grad[inner]) == 0
        # A kept nucleus still learns.
        assert torch.count_nonzero(logits["nc"].grad[..., 2:6, 2:6]) > 0

        # Changing the prediction inside the ignored nucleus moves nothing.
        moved = {k: v.detach().clone() for k, v in logits.items()}
        moved["np"][..., 9:13, 9:13] += 7.0
        moved["nc"][..., 9:13, 9:13] -= 7.0
        assert task.compute_loss(moved, batch).item() == pytest.approx(
            loss.item()
        )

    @pytest.mark.parametrize(
        "task_kwargs",
        [
            {},
            {"np_dice_ignore_empty": True, "hv_cross_terms_only": True},
            {
                "class_weights": [0.2, 1.0, 3.0],
                "nc_dice_exclude_background": True,
            },
        ],
    )
    def test_masked_losses_equal_the_modules_when_nothing_is_masked(
        self, task_kwargs
    ):
        task = _make_task(use_augmentations=False, **task_kwargs)
        torch.manual_seed(2)
        b, h, w = 2, 16, 16
        np_logits = torch.randn(b, h, w)
        hv_pred = torch.randn(b, 2, h, w)
        nc_logits = torch.randn(b, 3, h, w)
        instance_map = torch.zeros(b, h, w, dtype=torch.int64)
        instance_map[0, 3:9, 3:9] = 1  # sample 1 is empty
        np_target = (instance_map > 0).float()
        hv_target = torch.from_numpy(
            np.stack([derive_hv_maps(m) for m in instance_map.numpy()])
        )
        nc_target = torch.where(instance_map > 0, 2, 0)

        masked = task._masked_branch_losses(
            np_logits,
            np_target,
            hv_pred,
            hv_target,
            nc_logits,
            nc_target,
            keep=torch.ones(b, h, w),
        )
        plain = (
            task.np_loss(np_logits, np_target),
            task.hv_loss(hv_pred, hv_target, fg_mask=np_target),
            task.nc_loss(nc_logits, nc_target),
        )
        for got, want in zip(masked, plain, strict=True):
            torch.testing.assert_close(got, want)
