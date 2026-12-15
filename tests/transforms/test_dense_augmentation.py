"""`DenseAugmentation`: exact D4 geometry on every target, seeded photometry,
and applied BEFORE the model's Normalize.

An augmentation run after `Normalize` would clip the normalised image back
to [0, 1] on its PIL round trip, so a dense cohort such as cish would train
on thresholded, un-normalised images and be evaluated on normalised ones.
`test_train_and_eval_feed_the_backbone_the_same_distribution` checks that
ordering.
"""

import numpy as np
import pytest
import torch

from sepia.datasets.base import BaseDataset
from sepia.tasks.point_detection import gaussian_heatmap, pad_points
from sepia.transforms.augmentation import (
    DenseAugmentation,
    d4_points,
    default_dense_augmentation,
)
from sepia.transforms.base import Compose, TaskTransform
from sepia.transforms.photometric import Normalize
from sepia.transforms.structural import ResizeToPatchGrid

IMAGENET = {"mean": [0.485, 0.456, 0.406], "std": [0.229, 0.224, 0.225]}


def _tile(size: int = 32, seed: int = 0) -> np.ndarray:
    rng = np.random.RandomState(seed)
    return rng.randint(0, 255, (size, size, 3), dtype=np.uint8)


def _geometry_only(**kwargs) -> DenseAugmentation:
    """D4 draws, no photometry, so array equality can be asserted."""
    return DenseAugmentation(color_jitter_p=0.0, blur_p=0.0, **kwargs)


def _identity() -> DenseAugmentation:
    return DenseAugmentation(
        flip_p=0.0, rot90=False, color_jitter_p=0.0, blur_p=0.0
    )


# ------------------------------------------------------------------------------
# Geometry
# ------------------------------------------------------------------------------


class TestGeometryMovesEveryTargetTogether:
    @pytest.mark.parametrize("sample_index", range(12))
    def test_image_mask_and_extra_maps_receive_the_same_op(self, sample_index):
        aug = _geometry_only()
        image = _tile()
        coords = np.arange(32 * 32, dtype=np.int32).reshape(32, 32)
        sample = {
            "image": image,
            "mask": coords.copy(),
            "instance_map": coords.copy() * 3,
        }

        out = aug(sample, sample_index, map_keys=("mask", "instance_map"))

        # The mask encodes its own coordinates, so it IS the geometric
        # decision; the image and the extra map must have moved the same way.
        np.testing.assert_array_equal(out["instance_map"], out["mask"] * 3)
        moved_image = image[np.unravel_index(out["mask"], (32, 32))]
        np.testing.assert_array_equal(out["image"], moved_image)

    def test_heatmap_follows_the_points(self):
        # Render a heatmap from points, augment both, re-render from the
        # moved points: the two heatmaps must agree exactly.
        aug = _geometry_only()
        image = _tile(40)
        points = np.array([[3.0, 5.0], [30.0, 12.0], [17.0, 33.0]], np.float32)
        classes = np.array([0, 1, 0])
        heatmap = gaussian_heatmap(
            points, classes, shape=(40, 40), nb_classes=2, sigma=1.5
        )
        padded, padded_cls, n = pad_points(points, classes, max_points=8)
        sample = {
            "image": image,
            "heatmap": heatmap,
            "points_xy": padded,
            "points_class": padded_cls,
            "n_points": n,
        }

        seen = set()
        for sample_index in range(16):
            out = aug(
                sample,
                sample_index,
                heatmap_key="heatmap",
                points_key="points_xy",
                n_points_key="n_points",
            )
            rerendered = gaussian_heatmap(
                out["points_xy"][:n],
                classes,
                shape=(40, 40),
                nb_classes=2,
                sigma=1.5,
            )
            np.testing.assert_allclose(out["heatmap"], rerendered, atol=1e-6)
            # Padding rows stay padding.
            assert (out["points_xy"][n:] == -1).all()
            seen.add(out["heatmap"].tobytes())
        assert len(seen) > 1, "no geometric variety across sample indices"

    def test_d4_points_matches_array_indexing(self):
        # A one-hot map and its (x, y) coordinate must land on the same
        # pixel under every one of the eight symmetries.
        h, w = 12, 20
        for k in range(4):
            for flip in (False, True):
                one_hot = np.zeros((h, w), dtype=np.uint8)
                x, y = 15, 4
                one_hot[y, x] = 1
                moved = np.rot90(one_hot, k) if k else one_hot
                if flip:
                    moved = np.flip(moved, axis=1)
                (yy,), (xx,) = np.nonzero(moved)
                pts = d4_points(
                    np.array([[x, y]], np.float32),
                    1,
                    k,
                    flip,
                    height=h,
                    width=w,
                )
                assert (pts[0, 0], pts[0, 1]) == (xx, yy), (k, flip)

    def test_identity_configuration_is_a_passthrough(self):
        aug = _identity()
        image = _tile()
        mask = (image[..., 0] > 127).astype(np.uint8)
        out = aug({"image": image, "mask": mask}, 3, map_keys=("mask",))
        np.testing.assert_array_equal(out["image"], image)
        np.testing.assert_array_equal(out["mask"], mask)
        assert out["image"].dtype == np.uint8


# ------------------------------------------------------------------------------
# Seeding
# ------------------------------------------------------------------------------


class TestSeeding:
    def _outputs(self, aug, n=8):
        image = _tile()
        return [aug({"image": image}, i)["image"].tobytes() for i in range(n)]

    def test_same_seed_is_reproducible(self):
        assert self._outputs(DenseAugmentation(seed=7)) == self._outputs(
            DenseAugmentation(seed=7)
        )

    def test_different_seeds_differ(self):
        assert self._outputs(DenseAugmentation(seed=0)) != self._outputs(
            DenseAugmentation(seed=1)
        )

    def test_epoch_varies_within_a_seed(self):
        aug = DenseAugmentation(seed=0)
        first = self._outputs(aug)
        aug.set_epoch(1)
        assert self._outputs(aug) != first

    def test_set_seed_changes_the_stream(self):
        aug = DenseAugmentation(seed=42)
        first = self._outputs(aug)
        aug.set_seed(99)
        assert self._outputs(aug) != first

    def test_global_torch_rng_is_left_alone(self):
        torch.manual_seed(123)
        before = torch.get_rng_state()
        DenseAugmentation()({"image": _tile()}, 0)
        assert torch.equal(torch.get_rng_state(), before)

    def test_task_transform_forwards_seed_and_epoch(self):
        aug = DenseAugmentation(seed=42)
        task_transform = TaskTransform(augmentation=aug)
        task_transform.set_seed(1234)
        task_transform.set_epoch(5)
        assert (aug.seed, aug.epoch) == (1234, 5)
        TaskTransform(augmentation=None).set_seed(5)  # no-op, no error


# ------------------------------------------------------------------------------
# Photometry
# ------------------------------------------------------------------------------


class TestPhotometry:
    def test_uint8_stays_uint8_in_range(self):
        aug = DenseAugmentation(
            flip_p=0.0, rot90=False, color_jitter_p=1.0, blur_p=1.0
        )
        out = aug({"image": _tile()}, 0)["image"]
        assert out.dtype == np.uint8
        assert out.shape == (32, 32, 3)

    def test_float01_stays_float01(self):
        aug = DenseAugmentation(
            flip_p=0.0, rot90=False, color_jitter_p=1.0, blur_p=1.0
        )
        out = aug({"image": _tile().astype(np.float32) / 255.0}, 0)["image"]
        assert out.dtype == np.float32
        assert 0.0 <= out.min() and out.max() <= 1.0

    @pytest.mark.parametrize("dtype", [np.int32, np.int64, np.uint16])
    def test_other_integer_images_keep_their_0_255_scale(self, dtype):
        # Every other transform reads an integer image as [0, 255]
        # (`_as_float01`, `_to_pil_uint8`); treating int32 as float in
        # [0, 1] would multiply it by 255 and saturate the training tile to
        # white while evaluation divides by 255.
        aug = DenseAugmentation(
            flip_p=0.0,
            rot90=False,
            color_jitter_p=0.0,
            blur_p=1.0,
            blur_sigma=(0.1, 0.1),
        )
        image = _tile().astype(dtype)

        out = aug({"image": image}, 0)["image"]

        assert out.dtype == dtype
        assert np.abs(out.astype(np.int64) - image.astype(np.int64)).max() <= 1

    def test_default_stack_changes_the_image_only(self):
        aug = default_dense_augmentation()
        image = _tile()
        mask = np.arange(32 * 32, dtype=np.int32).reshape(32, 32)
        outs = [
            aug({"image": image, "mask": mask}, i, map_keys=("mask",))
            for i in range(8)
        ]
        # Masks are permuted, never re-valued.
        for out in outs:
            assert sorted(out["mask"].ravel()) == sorted(mask.ravel())
        assert len({o["image"].tobytes() for o in outs}) > 1


# ------------------------------------------------------------------------------
# Ordering relative to the model transform
# ------------------------------------------------------------------------------


class _TileDataset(BaseDataset):
    DATA_KEY = "image"
    MASK_KEY = "mask"
    MASK_SEMANTIC = True

    def __init__(self, image, mask, **kwargs):
        super().__init__(**kwargs)
        self._image, self._mask = image, mask

    def list_samples(self):
        return [{"sample_id": "t0"}]

    def load_data(self, idx):
        return {"image": self._image.copy(), "mask": self._mask.copy()}


def _dataset():
    image = _tile(64, seed=1)
    mask = (image[..., 0] > 100).astype(np.uint8)
    return _TileDataset(
        image,
        mask,
        model_transform=Compose([
            ResizeToPatchGrid(patch_size=16, optimal_size=64),
            Normalize(**IMAGENET),
        ]),
    )


class TestAugmentationRunsBeforeTheModelTransform:
    def test_train_and_eval_feed_the_backbone_the_same_distribution(self):
        dataset = _dataset()
        eval_sample = dataset[0]

        dataset.set_augmentations_transform(
            TaskTransform(augmentation=_geometry_only(seed=3))
        )
        train_sample = dataset[0]

        # Same normalised values (the D4 op only permutes pixels), same
        # dtype, same range: the backbone cannot tell training from
        # evaluation by looking at the input distribution.
        assert train_sample["image"].dtype == eval_sample["image"].dtype
        np.testing.assert_allclose(
            np.sort(train_sample["image"].ravel()),
            np.sort(eval_sample["image"].ravel()),
        )
        assert eval_sample["image"].min() < 0.0  # genuinely normalised
        assert not np.array_equal(train_sample["mask"], eval_sample["mask"])

    def test_a_normalised_image_never_reaches_the_augmentation(self):
        seen = {}

        class _Spy(DenseAugmentation):
            def __call__(self, sample, sample_index, **roles):
                seen["dtype"] = sample["image"].dtype
                seen["max"] = float(sample["image"].max())
                return super().__call__(sample, sample_index, **roles)

        dataset = _dataset()
        dataset.set_augmentations_transform(
            TaskTransform(augmentation=_Spy(color_jitter_p=0, blur_p=0))
        )
        dataset[0]
        assert seen["dtype"] == np.uint8
        assert seen["max"] <= 255

    def test_no_augmentation_takes_the_unchanged_path(self):
        dataset = _dataset()
        first = dataset[0]["image"]
        second = dataset[0]["image"]
        np.testing.assert_array_equal(first, second)


def _flip_and_blur(
    aug: DenseAugmentation, sample_index: int
) -> tuple[bool, bool]:
    """Read back which ops one draw applied, on a tile built to show both.

    A single bright column at x=4 of a dark 9x17 tile: a horizontal flip moves
    it into the right half (x=12), a blur of sigma >= 1 lowers its peak below
    255. The column sits away from the border so the blur's reflect padding
    cannot move the peak onto the edge pixel.
    """
    image = np.zeros((9, 17, 3), dtype=np.uint8)
    image[:, 4] = 255
    out = aug({"image": image}, sample_index)["image"][..., 0]
    return int(out[4].argmax()) > 8, int(out[4].max()) < 255


class TestGeometryAndPhotometryAreIndependent:
    """The flip and the blur of a sample are drawn independently. Drawing
    both from one MT19937 stream (`torch.Generator().manual_seed(seed)` and
    `torch.manual_seed(seed)` with the same seed) would make the blur, with
    jitter off, reuse the flip's uniform: every blurred tile would also be
    flipped.
    """

    def test_blur_is_drawn_independently_of_the_flip(self):
        aug = DenseAugmentation(
            rot90=False,
            flip_p=0.5,
            color_jitter_p=0.0,
            blur_p=0.3,
            blur_sigma=(1.0, 1.5),
        )
        draws = [_flip_and_blur(aug, i) for i in range(1000)]

        blurred_not_flipped = sum(b and not f for f, b in draws) / len(draws)

        # Independent draws: 0.3 * 0.5 = 0.15 (binomial SD ~0.011).
        assert 0.11 < blurred_not_flipped < 0.19

    def test_augmenting_leaves_device_generators_alone(self):
        if (
            not torch.backends.mps.is_available()
            and not torch.cuda.is_available()
        ):
            pytest.skip("needs a CUDA or MPS generator to observe")
        get_state = (
            torch.cuda.get_rng_state
            if torch.cuda.is_available()
            else torch.mps.get_rng_state
        )
        before = get_state().clone()

        default_dense_augmentation()({"image": _tile()}, sample_index=3)

        assert torch.equal(get_state(), before)


def _realised_blur_sigma(sigma: float) -> float:
    """Blur a vertical step edge and measure the spread of its derivative."""
    image = np.zeros((41, 41, 3), dtype=np.uint8)
    image[:, 20:] = 255
    aug = DenseAugmentation(
        rot90=False,
        flip_p=0.0,
        color_jitter_p=0.0,
        blur_p=1.0,
        blur_sigma=(sigma, sigma),
    )
    row = aug({"image": image}, 0)["image"][20, :, 0].astype(np.float64)
    density = np.diff(row) / (row[-1] - row[0])
    positions = np.arange(density.size)
    mean = (density * positions).sum()
    return float(np.sqrt((density * (positions - mean) ** 2).sum()))


class TestBlurReachesItsSigma:
    """`v2.GaussianBlur(kernel_size=5)` truncates the kernel at +-2 px, so a
    drawn sigma of 2 would blur like ~1.3; the default kernel must realise
    the documented sigma range of 0.1 to 2.
    """

    @pytest.mark.parametrize("sigma", [1.0, 2.0])
    def test_default_kernel_realises_the_drawn_sigma(self, sigma):
        assert _realised_blur_sigma(sigma) == pytest.approx(sigma, rel=0.1)
