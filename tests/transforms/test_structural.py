import numpy as np
import pytest

from sepia.transforms.structural import (
    RequireMinSize,
    ResizeToPatchGrid,
    Scale,
    StructuralTransform,
    require_min_size,
)


class TestResizeToPatchGridUpsampling:
    """The fixed-size arm of `ResizeToPatchGrid` (`allow_upsample=True`).

    It runs inside `model_transform`, i.e. *before* `Scale`, so on the
    online/dense path it receives uint8 straight from `Image.open`, not
    float32 [0, 1].

    `Scale` below is dtype-aware, but it runs *after* this transform, so
    this transform has to read uint8 correctly on its own.
    """

    def test_float_unit_range_input_still_works(self):
        image = np.full((32, 32, 3), 0.5, dtype=np.float32)

        out, _ = ResizeToPatchGrid(16, 16, allow_upsample=True)(image)

        assert out.dtype == np.float32
        np.testing.assert_allclose(out, 0.5, atol=2e-3)


class TestScale:
    def test_uint8_input_is_divided_by_255(self):
        image = np.array([[0, 128, 255]], dtype=np.uint8)
        scaled, _ = Scale()(image, None)

        assert scaled.dtype == np.float32
        np.testing.assert_allclose(scaled, [[0.0, 128 / 255, 1.0]], atol=1e-6)

    def test_mask_is_cast_to_int64_regardless_of_image_dtype(self):
        image = np.zeros((2, 2), dtype=np.uint8)
        mask = np.array([[0, 1], [2, 3]], dtype=np.uint8)
        _, scaled_mask = Scale()(image, mask)

        assert scaled_mask.dtype == np.int64
        np.testing.assert_array_equal(scaled_mask, mask)

    def test_already_normalized_float_input_is_not_rescaled(self):
        # A model_transform that runs before Scale() (e.g. Resize + Normalize
        # in a real foundation-model config) can leave the image as an
        # already-normalized float with a small, zero-centered range --
        # dividing this by 255 again would crush nearly all of its contrast
        # into a razor-thin band. Scale() must treat non-integer input as
        # already scaled.
        normalized = np.array([[-3.94, 0.0, 1.64]], dtype=np.float32)
        scaled, _ = Scale()(normalized, None)

        assert scaled.dtype == np.float32
        np.testing.assert_allclose(scaled, normalized, atol=1e-6)


class TestRequireMinSize:
    """`require_min_size` refuses an undersized array instead of padding it.

    A silent symmetric zero pad would be wrong twice. Zero is black, and
    brightfield IHC background is white, so the pad would write a structure
    into the tile that appears in no pretraining corpus of the benchmarked
    models. Worse, the same call would pad masks, where zero is
    `SegmentationTask`'s background class -- the border would be trained
    against as annotated background.

    Every preprocessing script emits whole tiles only. These tests enforce
    that property at the transform instead of leaving it to the scripts.

    Contrast `SlideStructuralTransform`, which does pad -- slide bags, up
    to `max_tiles` -- and returns a validity mask so ABMIL can ignore what
    it added. Padding with bookkeeping is fine; padding in silence is not.
    """

    def test_undersized_rgb_is_refused(self):
        image = np.zeros((100, 100, 3), dtype=np.uint8)

        with pytest.raises(ValueError, match="smaller than the required"):
            require_min_size(image, (256, 256))

    def test_undersized_grayscale_mask_is_refused(self):
        mask = np.zeros((100, 100), dtype=np.int64)

        with pytest.raises(ValueError, match="smaller than the required"):
            require_min_size(mask, (256, 256))

    def test_one_short_side_is_enough_to_refuse(self):
        """A ragged edge tile is short on one axis, not both."""
        image = np.zeros((256, 200, 3), dtype=np.uint8)

        with pytest.raises(ValueError, match="smaller than the required"):
            require_min_size(image, (256, 256))

    def test_exact_size_passes_through_untouched(self):
        image = np.full((256, 256, 3), 200, dtype=np.uint8)

        out = require_min_size(image, (256, 256))

        assert out is image

    def test_larger_passes_through_untouched(self):
        """The live case for two cohorts.

        `her2_ihc_40x` declares 224 against 1024 px tiles, and
        `lysto_256` declares 224 against 256 px ones. Both must flow
        through unresized -- the real resize is `ResizeToPatchGrid`, later,
        in the model transform.
        """
        image = np.full((1024, 1024, 3), 200, dtype=np.uint8)

        out = require_min_size(image, (224, 224))

        assert out is image
        assert out.shape == (1024, 1024, 3)


class TestRequireMinSizeTransform:
    """The transform wrapper, which is what the dense tasks actually build.

    `RequireMinSize` is the declared `initial_transform` of
    `SegmentationTask`, `CellViTInstanceSegmentationTask` and
    `PointDetectionTask` -- the one place a partial tile would reach a
    head.
    """

    def test_image_and_mask_pass_through_unchanged(self):
        image = np.full((256, 256, 3), 200, dtype=np.uint8)
        mask = np.ones((256, 256), dtype=np.int64)

        out_image, out_mask = RequireMinSize(target_size=(256, 256))(
            image, mask
        )

        np.testing.assert_array_equal(out_image, image)
        np.testing.assert_array_equal(out_mask, mask)

    def test_undersized_image_is_refused(self):
        image = np.zeros((128, 128, 3), dtype=np.uint8)

        with pytest.raises(ValueError, match="smaller than the required"):
            RequireMinSize(target_size=(256, 256))(image, None)

    def test_undersized_mask_is_refused_even_when_the_image_is_fine(self):
        """The mask is the more dangerous half: zero is a real class."""
        image = np.zeros((256, 256, 3), dtype=np.uint8)
        mask = np.zeros((128, 128), dtype=np.int64)

        with pytest.raises(ValueError, match="smaller than the required"):
            RequireMinSize(target_size=(256, 256))(image, mask)


class TestStructuralTransformDoesNotPad:
    """`StructuralTransform` is the offline path's equivalent.

    It is the declared `initial_transform` of the 11 tile- and slide-level
    cohorts. It scales uint8 to float32 [0, 1] and checks the size, without
    padding.
    """

    def test_undersized_input_is_refused(self):
        image = np.zeros((100, 100, 3), dtype=np.uint8)

        with pytest.raises(ValueError, match="smaller than the required"):
            StructuralTransform(target_size=(256, 256))(image)

    def test_correctly_sized_input_is_scaled_not_resized(self):
        image = np.full((256, 256, 3), 255, dtype=np.uint8)

        out, _ = StructuralTransform(target_size=(256, 256))(image)

        assert out.shape == (256, 256, 3)
        assert out.dtype == np.float32
        np.testing.assert_allclose(out, 1.0, atol=1e-6)
