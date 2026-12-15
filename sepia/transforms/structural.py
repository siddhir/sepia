import zlib
from typing import Literal

import numpy as np
from PIL import Image


def require_min_size(
    image: np.ndarray, target_size: tuple[int, int]
) -> np.ndarray:
    """Return the same (H, W[, C]) array; reject sides below (target_h, target_w).

    Do not pad partial brightfield tiles: zeros would add black image borders
    and falsely annotated background to masks. Larger arrays pass unchanged;
    ResizeToPatchGrid handles resizing later in the model transform.
    """
    if image.ndim == 3:
        h, w, _ = image.shape
    else:  # grayscale
        h, w = image.shape

    target_h, target_w = target_size

    if h < target_h or w < target_w:
        raise ValueError(
            f"Array of shape {image.shape} is smaller than the required "
            f"({target_h}, {target_w}). Padding it would write a black "
            f"border into a brightfield tile -- and, for a mask, a frame "
            f"of the background class -- so this benchmark refuses to pad "
            f"rather than doing it silently. Emit whole tiles from the "
            f"cohort's preprocessing script, or lower the target_size its "
            f"config declares."
        )

    return image


class StructuralTransform:
    """Check minimum (target_h, target_w), then scale image [0, 255] to float32 [0, 1].

    Image and optional mask must already meet target_size; nothing is resized
    or padded. The mask is cast to int64.
    """

    def __init__(self, target_size=(224, 224)):
        self.target_size = target_size

    def __call__(
        self, image: np.ndarray, mask: None | np.ndarray = None, *args, **kwargs
    ):
        """Check (H, W[, C]) image and (H, W) mask sizes, then cast/scale them."""
        image = require_min_size(image, self.target_size)
        if mask is not None:
            mask = require_min_size(mask, self.target_size)

        image = image.astype(np.float32) / 255.0

        if mask is not None:
            mask = mask.astype(np.int64)

        return image, mask


class Scale:
    """Convert images to float32, dividing integer inputs by 255 only.

    Float inputs may already be normalized by model_transform; rescaling them
    again would destroy that normalization. Optional masks become int64.
    """

    def __call__(
        self, image: np.ndarray, mask: None | np.ndarray = None, *args, **kwargs
    ):
        """Return the float32 image and optional int64 mask, with shapes unchanged."""
        if np.issubdtype(image.dtype, np.integer):
            image = image.astype(np.float32) / 255.0
        else:
            image = image.astype(np.float32)

        if mask is not None:
            mask = mask.astype(np.int64)

        return image, mask


class BinaryMask:
    """Threshold an optional mask to int64 {0, 1}; leave the image unchanged."""

    def __init__(self, threshold: int = 127):
        self.threshold = threshold

    def __call__(
        self, image: np.ndarray, mask: None | np.ndarray = None, *args, **kwargs
    ):
        """Return image and mask; mask values strictly above threshold become 1."""
        if mask is not None:
            mask = (mask > self.threshold).astype(np.int64)

        return image, mask


class RequireMinSize:
    """Reject undersized images/masks; pass larger inputs through unchanged.

    Used as the initial size check for all three dense task families.
    target_size is (target_h, target_w); see require_min_size for padding policy.
    """

    def __init__(self, target_size=(224, 224)):
        self.target_size = target_size

    def __call__(
        self, image: np.ndarray, mask: None | np.ndarray = None, *args, **kwargs
    ):
        """Check (H, W, C) image and optional (H, W) mask against target_size."""
        image = require_min_size(image, self.target_size)
        if mask is not None:
            mask = require_min_size(mask, self.target_size)

        return image, mask


class SlideStructuralTransform:
    """Sample or pad a (T, ...) slide bag to max_tiles and return a validity mask.

    Tiles must already have uniform shape; no spatial resizing occurs here.
    random samples without replacement; topk keeps the first max_tiles.
    Padding uses pad_value and the input dtype. seed=None is deterministic (0).
    """

    def __init__(
        self,
        max_tiles: int,
        strategy: Literal["random", "topk"] = "random",
        pad_value: float = 0.0,
        seed: int | None = None,
    ):
        self.max_tiles = max_tiles
        self.strategy = strategy
        self.pad_value = pad_value
        self.seed = 0 if seed is None else int(seed)

    def __call__(
        self, tiles: np.ndarray, *args, **kwargs
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return (max_tiles, ...) tiles and an int64 (max_tiles,) validity mask.

        Trailing axes stay unchanged for images (T, H, W, C) or features (T, D).
        Mask values are 1 for real tiles and 0 for padding.
        """
        nb_valid = tiles.shape[0]

        if nb_valid == self.max_tiles:
            mask = self._create_mask(nb_valid=nb_valid)
            return tiles, mask

        if nb_valid > self.max_tiles:
            indices = self._sample_indices(nb_valid=nb_valid, tiles=tiles)
            sampled_tiles = tiles[indices]
            mask = self._create_mask(self.max_tiles)
            return sampled_tiles, mask

        padded_tiles = self._pad_tiles(tiles=tiles, nb_valid=nb_valid)
        mask = self._create_mask(nb_valid)
        return padded_tiles, mask

    def _sample_indices(
        self,
        nb_valid: int,
        tiles: np.ndarray | None = None,
    ) -> np.ndarray:
        """Choose indices using the strategy; random keys on seed, count and bag CRC32.

        Identical bag contents select the same tiles regardless of call/worker order.
        Without tiles, the checksum component is zero.
        """
        if self.strategy == "random":
            content = (
                zlib.crc32(np.ascontiguousarray(tiles).tobytes())
                if tiles is not None
                else 0
            )
            rng = np.random.default_rng([self.seed, nb_valid, content])
            return rng.choice(nb_valid, self.max_tiles, replace=False)

        if self.strategy == "topk":
            return np.arange(self.max_tiles)

        raise ValueError(f"Unknown strategy: {self.strategy}.")

    def _pad_tiles(self, tiles: np.ndarray, nb_valid: int) -> np.ndarray:
        """Append invalid tiles with the input dtype and trailing shape."""
        nb_pad = self.max_tiles - nb_valid
        pad_shape = (nb_pad,) + tiles.shape[1:]

        padding = np.full(pad_shape, self.pad_value, dtype=tiles.dtype)
        return np.concatenate([tiles, padding], axis=0)

    def _create_mask(
        self,
        nb_valid: int,
    ) -> np.ndarray:
        """Return int64 (max_tiles,), with the first nb_valid entries set to 1."""
        mask = np.zeros(self.max_tiles, dtype=np.int64)
        mask[:nb_valid] = 1
        return mask


def _to_pil_uint8(image: np.ndarray) -> Image.Image:
    """Convert integer [0, 255] or float [0, 1] images to PIL uint8.

    Dense tasks reach model_transform as raw integers because Scale runs later.
    Multiplying uint8 by 255 would wrap and invert intensities.
    """
    if np.issubdtype(image.dtype, np.integer):
        return Image.fromarray(image.astype(np.uint8, copy=False))
    return Image.fromarray((image * 255).clip(0, 255).astype(np.uint8))


def _as_float01(image: np.ndarray) -> np.ndarray:
    """Cast to float32, dividing integer [0, 255] inputs by 255 only.

    Resize no-op paths must also provide [0, 1] to downstream Normalize;
    float inputs are assumed already scaled and may be returned without copying.
    """
    if np.issubdtype(image.dtype, np.integer):
        return image.astype(np.float32) / 255.0
    return image.astype(np.float32, copy=False)


class CenterCrop:
    """Crop image and mask to centred (target_h, target_w).

    Undersized inputs raise instead of being padded; see require_min_size.
    """

    def __init__(self, target_size: tuple[int, int]):
        self.target_size = target_size

    def _center_crop(self, arr: np.ndarray) -> np.ndarray:
        """Return a centred slice; refuse arrays smaller than target_size."""
        target_h, target_w = self.target_size

        if arr.ndim == 3:
            h, w, _ = arr.shape
        else:
            h, w = arr.shape

        require_min_size(arr, self.target_size)

        top = (h - target_h) // 2
        left = (w - target_w) // 2
        bottom = top + target_h
        right = left + target_w

        if arr.ndim == 3:
            return arr[top:bottom, left:right, :]
        return arr[top:bottom, left:right]

    def __call__(
        self, image: np.ndarray, mask: None | np.ndarray = None, *args, **kwargs
    ):
        """Crop (H, W[, C]) image and optional (H, W) mask with the same target size."""
        image = self._center_crop(image)

        if mask is not None:
            mask = self._center_crop(mask)

        return image, mask


class Permute:
    """Transpose image axes; default (2, 0, 1) maps HWC to CHW."""

    def __init__(self, order: tuple[int, ...] = (2, 0, 1)):
        self.order = order

    def __call__(
        self, image: np.ndarray, mask: None | np.ndarray = None, *args, **kwargs
    ):
        """Return the transposed image and the unchanged mask."""
        return np.transpose(image, self.order), mask


class ResizeToPatchGrid:
    """Resize each image side onto the backbone's patch grid, leaving masks unchanged.

    By default, cap each side at optimal_size, then floor to a patch_size
    multiple; never enlarge, and reject inputs smaller than one patch.
    allow_upsample=True instead forces both sides to exactly optimal_size,
    which must be divisible by patch_size for a fixed-size backbone.

    Choose allow_upsample by forward-pass compatibility: timm dynamic_img_size
    and transformers Dinov2 permit variable grids, while fixed-size backbones
    require the exact pretrained size. Loader flags alone are insufficient.
    Resizing changes effective microns per pixel, not the field of view;
    it does not match the encoder's training magnification.
    """

    def __init__(
        self,
        patch_size: int,
        optimal_size: int,
        allow_upsample: bool = False,
    ):
        if patch_size < 1:
            raise ValueError(f"patch_size must be >= 1, got {patch_size}.")
        if optimal_size < patch_size:
            raise ValueError(
                f"optimal_size {optimal_size} is smaller than one "
                f"{patch_size}px patch."
            )
        if allow_upsample and optimal_size % patch_size:
            # Fixed-size backbones cannot accept a rounded optimal_size.
            raise ValueError(
                f"allow_upsample=True needs optimal_size ({optimal_size}) to "
                f"be a whole number of {patch_size}px patches, since the "
                "backbone cannot accept the rounded size."
            )
        self.patch_size = int(patch_size)
        self.optimal_size = int(optimal_size)
        self.allow_upsample = bool(allow_upsample)

    def _target(self, side: int) -> int:
        if self.allow_upsample:
            return self.optimal_size
        snapped = (min(side, self.optimal_size) // self.patch_size) * (
            self.patch_size
        )
        if snapped < self.patch_size:
            raise ValueError(
                f"Image side {side} is smaller than one {self.patch_size}px "
                "patch; nothing to feed the backbone."
            )
        return snapped

    def __call__(
        self, image: np.ndarray, mask: None | np.ndarray = None, *args, **kwargs
    ):
        """Return float32 [0, 1] HWC image on the patch grid and the original mask.

        Accept integer [0, 255] (dense path) or float [0, 1] (feature path) images.
        Resize with PIL bilinear interpolation; even the no-resize path scales
        integer inputs to keep Normalize's input range consistent.
        """
        h, w = image.shape[:2]
        target_h, target_w = self._target(h), self._target(w)
        if (target_h, target_w) == (h, w):
            return _as_float01(image), mask
        pil = _to_pil_uint8(image)
        pil = pil.resize((target_w, target_h), Image.BILINEAR)
        return np.array(pil, dtype=np.float32) / 255.0, mask
