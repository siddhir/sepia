import numpy as np
import pytest
from skimage.morphology import erosion

from sepia.datasets.instance_segmentation_utils import (
    BACKGROUND,
    BOUNDARY,
    CORE_NEGATIVE,
    CORE_POSITIVE,
    core_value,
    derive_training_mask,
)


class TestDeriveTrainingMask:
    def test_erodes_3x3_block_to_single_core_pixel_negative(self):
        # 5x5 canvas, one instance (id=1) filling rows/cols 1-3 (3x3 block).
        instance_map = np.zeros((5, 5), dtype=np.int32)
        instance_map[1:4, 1:4] = 1
        class_map = np.zeros((5, 5), dtype=np.uint8)
        class_map[1:4, 1:4] = 1  # marker-negative

        mask = derive_training_mask(instance_map, class_map)

        expected = np.full((5, 5), BACKGROUND, dtype=np.uint8)
        expected[1:4, 1:4] = BOUNDARY
        expected[2, 2] = CORE_NEGATIVE
        np.testing.assert_array_equal(mask, expected)

    def test_tiny_instance_keeps_centroid_as_core(self):
        # A single-pixel instance erodes to nothing -- must fall back to
        # keeping its own (only) pixel as core, not disappear.
        instance_map = np.zeros((5, 5), dtype=np.int32)
        instance_map[2, 2] = 1
        class_map = np.zeros((5, 5), dtype=np.uint8)
        class_map[2, 2] = 1

        mask = derive_training_mask(instance_map, class_map)

        assert mask[2, 2] == CORE_NEGATIVE
        assert (mask == BOUNDARY).sum() == 0

    def test_two_instances_do_not_interfere(self):
        instance_map = np.zeros((5, 10), dtype=np.int32)
        instance_map[1:4, 1:4] = 1
        instance_map[1:4, 6:9] = 2
        class_map = np.zeros((5, 10), dtype=np.uint8)
        class_map[1:4, 1:4] = 1
        class_map[1:4, 6:9] = 2

        mask = derive_training_mask(instance_map, class_map)

        assert mask[2, 2] == CORE_NEGATIVE
        assert mask[2, 7] == CORE_POSITIVE


def _binary_reference_mask(
    instance_map: np.ndarray, class_map: np.ndarray
) -> np.ndarray:
    """
    A binary-only implementation (two foreground classes hard-coded).

    The reference oracle for the `nb_classes=2` equivalence test below:
    `derive_training_mask` handles N foreground classes, and the published
    `lynsec`/`deepliif` datasets depend on its binary behaviour being
    bit-identical to this one.
    Do not "fix" or refactor this function -- it is deliberately frozen.
    """
    mask = np.full(instance_map.shape, BACKGROUND, dtype=np.uint8)

    for instance_id in np.unique(instance_map):
        if instance_id == 0:
            continue

        footprint = instance_map == instance_id
        core = erosion(footprint, footprint=np.ones((3, 3), dtype=bool))

        if not core.any():
            ys, xs = np.nonzero(footprint)
            cy, cx = int(round(ys.mean())), int(round(xs.mean()))
            core = np.zeros_like(footprint)
            core[cy, cx] = True

        boundary = footprint & ~core

        pixel_classes = class_map[footprint]
        pixel_classes = pixel_classes[pixel_classes != 0]
        is_positive = (
            pixel_classes.size > 0 and np.mean(pixel_classes == 2) > 0.5
        )

        mask[boundary] = BOUNDARY
        mask[core] = CORE_POSITIVE if is_positive else CORE_NEGATIVE

    return mask


class TestBinaryReference:
    """
    `nb_classes=2` must reproduce the frozen binary implementation exactly.

    This guards the published `lynsec` and `deepliif` datasets.
    """

    @pytest.mark.parametrize("seed", range(25))
    def test_matches_the_reference_on_random_binary_inputs(self, seed):
        rng = np.random.default_rng(seed)

        # Random blobby instance map: a handful of instances scattered over
        # a small canvas, sized so single-pixel instances (the erode-to-
        # nothing centroid fallback) and touching instances both occur.
        instance_map = np.zeros((24, 24), dtype=np.int32)
        for instance_id in range(1, rng.integers(2, 9) + 1):
            h, w = rng.integers(1, 5), rng.integers(1, 5)
            y, x = rng.integers(0, 24 - h), rng.integers(0, 24 - w)
            instance_map[y : y + h, x : x + w] = instance_id

        # Per-pixel random classes, including background (0) inside an
        # instance footprint and mixed-class instances, so the majority
        # vote and its exact-tie behaviour are both exercised.
        class_map = rng.integers(0, 3, size=(24, 24), dtype=np.uint8)

        np.testing.assert_array_equal(
            derive_training_mask(instance_map, class_map),
            _binary_reference_mask(instance_map, class_map),
        )

    @pytest.mark.parametrize("seed", range(10))
    def test_matches_the_reference_with_out_of_range_class_values(self, seed):
        # `lynsec_256_20X` really does contain out-of-range class_map
        # values (e.g. 126). They must keep counting toward the majority
        # denominator exactly as in the reference, not be silently
        # filtered out.
        rng = np.random.default_rng(1000 + seed)

        instance_map = np.zeros((16, 16), dtype=np.int32)
        for instance_id in range(1, 5):
            h, w = rng.integers(1, 5), rng.integers(1, 5)
            y, x = rng.integers(0, 16 - h), rng.integers(0, 16 - w)
            instance_map[y : y + h, x : x + w] = instance_id

        class_map = rng.choice(
            np.array([0, 1, 2, 126, 255], dtype=np.uint8), size=(16, 16)
        ).astype(np.uint8)

        np.testing.assert_array_equal(
            derive_training_mask(instance_map, class_map),
            _binary_reference_mask(instance_map, class_map),
        )

    def test_exact_tie_falls_back_to_class_one(self):
        # Two positive and two negative pixels: mean(==2) == 0.5, which is
        # not > 0.5, so the binary reference picks CORE_NEGATIVE. The
        # N-class majority rule must agree.
        instance_map = np.ones((1, 4), dtype=np.int32)
        class_map = np.array([[1, 1, 2, 2]], dtype=np.uint8)

        mask = derive_training_mask(instance_map, class_map)

        assert set(np.unique(mask)) == {CORE_NEGATIVE}
        np.testing.assert_array_equal(
            mask, _binary_reference_mask(instance_map, class_map)
        )

    def test_unlabelled_instance_falls_back_to_class_one(self):
        instance_map = np.zeros((5, 5), dtype=np.int32)
        instance_map[1:4, 1:4] = 1
        class_map = np.zeros((5, 5), dtype=np.uint8)  # no labelled pixel

        mask = derive_training_mask(instance_map, class_map)

        assert mask[2, 2] == CORE_NEGATIVE
        np.testing.assert_array_equal(
            mask, _binary_reference_mask(instance_map, class_map)
        )


class TestMultiClass:
    """
    3-class layout, as used by `EndonukeDataset`
    (1=stroma, 2=epithelium, 3=other).
    """

    def test_third_class_gets_its_own_core_value(self):
        instance_map = np.zeros((5, 15), dtype=np.int32)
        class_map = np.zeros((5, 15), dtype=np.uint8)
        for idx, class_id in enumerate((1, 2, 3)):
            x = 1 + idx * 5
            instance_map[1:4, x : x + 3] = idx + 1
            class_map[1:4, x : x + 3] = class_id

        mask = derive_training_mask(instance_map, class_map, nb_classes=3)

        assert mask[2, 2] == core_value(1) == 2
        assert mask[2, 7] == core_value(2) == 3
        assert mask[2, 12] == core_value(3) == 4
        assert mask[1, 1] == BOUNDARY
        assert mask[0, 0] == BACKGROUND
        assert set(np.unique(mask)) == {BACKGROUND, BOUNDARY, 2, 3, 4}

    def test_class_beyond_nb_classes_is_ignored_by_the_vote(self):
        # nb_classes=2 must not award a core to class 3 even when class 3
        # holds the majority -- it falls back to class 1, and class 3's
        # pixels still count in the denominator.
        instance_map = np.ones((1, 4), dtype=np.int32)
        class_map = np.array([[3, 3, 3, 1]], dtype=np.uint8)

        assert derive_training_mask(instance_map, class_map)[0, 0] == (
            CORE_NEGATIVE
        )
        assert derive_training_mask(instance_map, class_map, nb_classes=3)[
            0, 0
        ] == core_value(3)

    def test_majority_is_strict_across_three_classes(self):
        # 2 stroma / 2 epithelium / 1 other: no absolute majority, so the
        # fallback (class 1) wins rather than the plurality.
        instance_map = np.ones((1, 5), dtype=np.int32)
        class_map = np.array([[1, 1, 2, 2, 3]], dtype=np.uint8)

        mask = derive_training_mask(instance_map, class_map, nb_classes=3)

        assert mask[0, 0] == core_value(1)

    def test_values_stay_within_nb_classes_plus_one(self):
        rng = np.random.default_rng(7)
        instance_map = np.zeros((20, 20), dtype=np.int32)
        for instance_id in range(1, 7):
            h, w = rng.integers(1, 5), rng.integers(1, 5)
            y, x = rng.integers(0, 20 - h), rng.integers(0, 20 - w)
            instance_map[y : y + h, x : x + w] = instance_id
        class_map = rng.integers(0, 4, size=(20, 20), dtype=np.uint8)

        mask = derive_training_mask(instance_map, class_map, nb_classes=3)

        assert mask.dtype == np.uint8
        assert mask.max() <= 4

    def test_rejects_nb_classes_below_one(self):
        instance_map = np.ones((2, 2), dtype=np.int32)
        class_map = np.ones((2, 2), dtype=np.uint8)

        with pytest.raises(ValueError, match="nb_classes must be >= 1"):
            derive_training_mask(instance_map, class_map, nb_classes=0)
