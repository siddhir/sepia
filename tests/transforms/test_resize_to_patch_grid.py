"""`ResizeToPatchGrid` feeds a ViT its input at native scale.

A ViT needs each side to be a whole number of patches. Satisfying that with
a fixed `Resize` in the model client config upsamples every cohort whose
tiles are smaller than that fixed size, which costs accuracy and time and
adds no information. Measured on `mihic` (natively 128px) with a
patch-14 ViT whose client config resized to 448:

    448px (3.5x upsample, 1029 tokens)   balanced accuracy 0.8134, 52m30s
    126px (native, 86 tokens)            balanced accuracy 0.8375, 42m51s

These tests pin the rounding, the refusal to enlarge, and the mask
passthrough.
"""

import numpy as np
import pytest

from sepia.transforms.structural import ResizeToPatchGrid


def _img(h, w=None):
    return np.random.rand(h, w or h, 3).astype(np.float32)


class TestRounding:
    @pytest.mark.parametrize(
        "size,expected",
        [
            (128, 126),  # mihic, natively 128
            (256, 252),  # the dense cohorts
            (224, 224),  # tile classification -- already a multiple, no-op
            (200, 196),  # endonuke
            (448, 448),  # a fixed 448 resize -- already a multiple
        ],
    )
    def test_rounds_down_to_a_whole_number_of_patches(self, size, expected):
        out, _ = ResizeToPatchGrid(patch_size=14, optimal_size=100_000)(
            _img(size)
        )

        assert out.shape[:2] == (expected, expected)
        assert out.shape[0] % 14 == 0

    def test_loses_at_most_one_patch_minus_one_pixel(self):
        for size in range(14, 300):
            out, _ = ResizeToPatchGrid(patch_size=14, optimal_size=100_000)(
                _img(size)
            )

            assert 0 <= size - out.shape[0] < 14

    def test_non_square_sides_are_snapped_independently(self):
        out, _ = ResizeToPatchGrid(patch_size=14, optimal_size=100_000)(
            _img(128, 256)
        )

        assert out.shape[:2] == (126, 252)

    def test_exact_multiple_is_returned_untouched(self):
        """No resample at all when nothing needs to change -- a bilinear
        round-trip on an already-valid size would only lose sharpness.
        """
        image = _img(224)

        out, _ = ResizeToPatchGrid(patch_size=14, optimal_size=100_000)(image)

        assert out is image


class TestOtherPatchSizes:
    @pytest.mark.parametrize(
        "patch,size,expected",
        [(8, 128, 128), (8, 100, 96), (16, 256, 256), (16, 200, 192)],
    )
    def test_patch_size_is_honoured(self, patch, size, expected):
        out, _ = ResizeToPatchGrid(patch_size=patch, optimal_size=100_000)(
            _img(size)
        )

        assert out.shape[0] == expected

    def test_rejects_a_nonsense_patch_size(self):
        with pytest.raises(ValueError, match="patch_size must be >= 1"):
            ResizeToPatchGrid(patch_size=0, optimal_size=100_000)

    def test_raises_when_the_tile_is_smaller_than_one_patch(self):
        with pytest.raises(ValueError, match="smaller than one"):
            ResizeToPatchGrid(patch_size=14, optimal_size=100_000)(_img(10))


class TestMaxSide:
    def test_caps_before_rounding(self):
        out, _ = ResizeToPatchGrid(patch_size=14, optimal_size=224)(_img(448))

        assert out.shape[:2] == (224, 224)

    def test_cap_is_itself_rounded_down(self):
        out, _ = ResizeToPatchGrid(patch_size=14, optimal_size=230)(_img(448))

        assert out.shape[:2] == (224, 224)


class TestUint8Input:
    """The online/dense path delivers uint8, not float32 [0, 1].

    Dense datasets load tiles as `np.array(Image.open(...).convert("RGB"))`,
    the task's `initial_transform` is `RequireMinSize` (+`BinaryMask`) only,
    and `Scale` runs later in `final_transform` -- so this transform is
    handed raw uint8. Two silent failures are ruled out here:

      * `image * 255` on uint8 wraps modulo 256, and 255 == -1 (mod 256), so
        it would invert the image: a 200 would arrive as 56.
      * an exact-multiple early return that handed uint8 straight through
        would make `Normalize` receive [0, 255] and turn a 200 into 399.0.

    Which one a given (model, dataset) pair would hit depends on whether the
    tile size divides that model's patch size, so one dataset could feed two
    models two differently-broken distributions.
    """

    @staticmethod
    def _flat_uint8(value, h, w=None):
        return np.full((h, w or h, 3), value, dtype=np.uint8)

    @pytest.mark.parametrize("value", [0, 16, 64, 128, 200, 255])
    def test_resampling_path_preserves_intensity(self, value):
        """200 must land near 0.784, not the inverted 0.216."""
        out, _ = ResizeToPatchGrid(patch_size=14, optimal_size=100_000)(
            self._flat_uint8(value, 200)
        )

        assert out.shape[:2] == (196, 196)
        assert out.dtype == np.float32
        np.testing.assert_allclose(out, value / 255.0, atol=1e-6)

    @pytest.mark.parametrize("value", [0, 16, 64, 128, 200, 255])
    def test_no_op_path_also_normalises_to_unit_range(self, value):
        """Endonuke at 200px with patch_size=8 snaps to itself; the early
        return must still scale, or raw uint8 would reach `Normalize`.
        """
        out, _ = ResizeToPatchGrid(patch_size=8, optimal_size=100_000)(
            self._flat_uint8(value, 200)
        )

        assert out.shape[:2] == (200, 200)
        assert out.dtype == np.float32
        np.testing.assert_allclose(out, value / 255.0, atol=1e-6)


class TestContract:
    def test_mask_passes_through_untouched(self):
        """The mask slot is returned as given."""
        mask = np.arange(9, dtype=np.int64).reshape(3, 3)

        _, out_mask = ResizeToPatchGrid(patch_size=14, optimal_size=100_000)(
            _img(128), mask
        )

        assert out_mask is mask

    def test_output_stays_float32_in_unit_range(self):
        out, _ = ResizeToPatchGrid(patch_size=14, optimal_size=100_000)(
            _img(128)
        )

        assert out.dtype == np.float32
        assert 0.0 <= out.min() and out.max() <= 1.0

    def test_channels_are_preserved(self):
        out, _ = ResizeToPatchGrid(patch_size=14, optimal_size=100_000)(
            _img(128)
        )

        assert out.shape[2] == 3
