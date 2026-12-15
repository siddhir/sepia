"""Seeded training augmentation before the model transform and its Normalize.

D4 geometry moves images and spatial targets together without interpolation;
photometry affects only the image. Geometry uses a private torch generator,
and photometry a separate seed under fork_rng. Both derive from the active
model seed, sample index and epoch, independently of worker/global RNG state.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import TYPE_CHECKING

import numpy as np
import torch

if TYPE_CHECKING:
    from torchvision.transforms import v2

#: This large prime separates unwrapped epoch ranges for <1e6 samples;
#: plain +epoch reuses adjacent samples' streams. Modulo 2**32 can still
#: collide across epochs, so the dataset-size bound alone is insufficient.
EPOCH_SEED_STRIDE = 1_000_003

#: Mild jitter preserves label-bearing IHC chromogen intensity: brightness/
#: contrast change by at most 10%, hue by 0.02 of the circle.
DEFAULT_COLOR_JITTER: dict[str, float] = {
    "brightness": 0.1,
    "contrast": 0.1,
    "saturation": 0.1,
    "hue": 0.02,
}


def _check_probability(name: str, value: float) -> float:
    value = float(value)
    if not 0.0 <= value <= 1.0:
        raise ValueError(f"{name} must be in [0, 1], got {value}.")
    return value


class DenseAugmentation:
    """Apply D4 geometry to all spatial arrays and photometry to the image.

    With rot90 enabled and flip_p=0.5, the eight D4 symmetries are equiprobable.
    color_jitter=None selects DEFAULT_COLOR_JITTER; all-zero values disable it.
    blur_kernel_size=None uses 2 * ceil(3 * max(blur_sigma)) + 1 to support
    the largest sigma; an explicit kernel must be odd.

    Runner supplies the active model seed and epoch through set_seed/set_epoch.
    The same (seed, sample_index, epoch) reproduces the same augmentation.
    """

    def __init__(
        self,
        *,
        flip_p: float = 0.5,
        rot90: bool = True,
        color_jitter: dict[str, float] | None = None,
        color_jitter_p: float = 0.5,
        blur_p: float = 0.3,
        blur_kernel_size: int | None = None,
        blur_sigma: tuple[float, float] = (0.1, 2.0),
        seed: int = 42,
        epoch: int = 0,
    ):
        self.flip_p = _check_probability("flip_p", flip_p)
        self.rot90 = bool(rot90)
        self.color_jitter = (
            dict(DEFAULT_COLOR_JITTER)
            if color_jitter is None
            else dict(color_jitter)
        )
        self.color_jitter_p = _check_probability(
            "color_jitter_p", color_jitter_p
        )
        self.blur_p = _check_probability("blur_p", blur_p)
        self.blur_sigma = (float(blur_sigma[0]), float(blur_sigma[1]))
        if blur_kernel_size is None:
            blur_kernel_size = 2 * math.ceil(3.0 * self.blur_sigma[1]) + 1
        if blur_kernel_size % 2 != 1:
            raise ValueError(
                f"blur_kernel_size must be odd, got {blur_kernel_size}."
            )
        self.blur_kernel_size = int(blur_kernel_size)
        self.seed = int(seed)
        self.epoch = int(epoch)

        # Keep torchvision optional for offline imports (huggingface extra).
        try:
            from torchvision.transforms import v2
        except ImportError as error:
            raise ImportError(
                "DenseAugmentation needs torchvision, which is not "
                "installed; install Sepia's `huggingface` extra."
            ) from error

        ops: list[v2.Transform] = []
        if self.color_jitter_p > 0 and any(self.color_jitter.values()):
            ops.append(
                v2.RandomApply(
                    [v2.ColorJitter(**self.color_jitter)], p=self.color_jitter_p
                )
            )
        if self.blur_p > 0:
            ops.append(
                v2.RandomApply(
                    [
                        v2.GaussianBlur(
                            kernel_size=self.blur_kernel_size,
                            sigma=self.blur_sigma,
                        )
                    ],
                    p=self.blur_p,
                )
            )
        self._photometric: v2.Compose | None = v2.Compose(ops) if ops else None

    def set_seed(self, seed: int) -> None:
        """Rebase on the active model's seed."""
        self.seed = int(seed)

    def set_epoch(self, epoch: int) -> None:
        """Set the epoch before the dataset's first __getitem__ of that epoch.

        Update the object held by the dataset. Worker copies only receive the new
        epoch when respawned; Runner disables persistent_workers for augmentation.
        """
        self.epoch = int(epoch)

    def sample_seed(self, sample_index: int) -> int:
        """The seed every draw for `(sample_index, epoch)` derives from."""
        return (
            self.seed + int(sample_index) + self.epoch * EPOCH_SEED_STRIDE
        ) % 2**32

    def __call__(
        self,
        sample: dict,
        sample_index: int,
        *,
        image_key: str = "image",
        map_keys: Sequence[str] = (),
        heatmap_key: str | None = None,
        points_key: str | None = None,
        n_points_key: str = "n_points",
    ) -> dict:
        """Return a shallow sample copy with matching geometry on all targets.

        image_key holds (H, W, C); map_keys name integer (H, W) maps;
        heatmap_key names a float (C, H, W) target. Only the image gets photometry.
        points_key holds (P, 2) pixel (x, y) coordinates; rows after
        sample[n_points_key] are padding, conventionally -1, and stay unchanged.
        If n_points_key is absent, all point rows are treated as valid.
        """
        image = np.asarray(sample[image_key])
        if image.ndim != 3:
            raise ValueError(
                f"{image_key!r} must be an (H, W, C) array, got shape "
                f"{image.shape}."
            )
        height, width = image.shape[:2]

        seed = self.sample_seed(sample_index)
        generator = torch.Generator().manual_seed(seed)
        k = (
            int(torch.randint(0, 4, (1,), generator=generator))
            if self.rot90
            else 0
        )
        flip = bool(torch.rand((), generator=generator) < self.flip_p)

        out = dict(sample)
        out[image_key] = self._photometric_step(
            _d4(image, k, flip, axes=(0, 1)), _photometric_seed(seed)
        )
        for key in map_keys:
            array = out.get(key)
            if array is not None:
                out[key] = _d4(np.asarray(array), k, flip, axes=(0, 1))
        if heatmap_key is not None and out.get(heatmap_key) is not None:
            out[heatmap_key] = _d4(
                np.asarray(out[heatmap_key]), k, flip, axes=(1, 2)
            )
        if points_key is not None and out.get(points_key) is not None:
            points = np.asarray(out[points_key])
            n_valid = (
                int(out[n_points_key])
                if n_points_key in out
                else points.shape[0]
            )
            out[points_key] = d4_points(
                points, n_valid, k, flip, height=height, width=width
            )
        return out

    def _photometric_step(self, image: np.ndarray, seed: int) -> np.ndarray:
        """Apply seeded jitter/blur; without photometry return the image unchanged.

        Integers use [0, 255] and return in their original dtype. Floats use [0, 1],
        are quantised to uint8 for the operations, and return as float32 [0, 1].
        """
        if self._photometric is None:
            return image
        as_float = not np.issubdtype(image.dtype, np.integer)
        if as_float:
            image8 = np.clip(np.rint(image * 255.0), 0, 255).astype(np.uint8)
        else:
            image8 = np.clip(image, 0, 255).astype(np.uint8, copy=False)
        tensor = torch.from_numpy(np.ascontiguousarray(image8)).permute(2, 0, 1)
        # torchvision draws from the global CPU generator. Seed only that
        # one: `torch.manual_seed` would also reseed the CUDA/MPS generators,
        # which `fork_rng(devices=[])` does not restore.
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(seed)
            tensor = self._photometric(tensor)
        image8 = tensor.permute(1, 2, 0).contiguous().numpy()
        if as_float:
            return image8.astype(np.float32) / 255.0
        return image8.astype(image.dtype, copy=False)


def _photometric_seed(sample_seed: int) -> int:
    """A seed for the photometric draws, independent of the geometric one."""
    return int(np.random.SeedSequence([sample_seed, 1]).generate_state(1)[0])


def _d4(
    array: np.ndarray, k: int, flip: bool, axes: tuple[int, int]
) -> np.ndarray:
    """Rotate `array` by `k` quarter turns on `axes`, then flip `axes[1]`."""
    out = np.rot90(array, k, axes=axes) if k else array
    if flip:
        out = np.flip(out, axis=axes[1])
    return np.ascontiguousarray(out)


def d4_points(
    points: np.ndarray,
    n_valid: int,
    k: int,
    flip: bool,
    *,
    height: int,
    width: int,
) -> np.ndarray:
    """Return float32 (P, 2) coordinates moved with _d4; preserve padding rows.

    Only the first n_valid (x, y) rows move. k counts counter-clockwise quarter
    turns (np.rot90), followed by a horizontal flip; height/width are the
    pre-rotation size. Pixel centres use x -> width - 1 - x, keeping points
    aligned with their rendered heatmaps.
    """
    out = np.array(points, dtype=np.float32, copy=True)
    xy = out[:n_valid].copy()
    h, w = int(height), int(width)
    for _ in range(int(k) % 4):
        # np.rot90(m)[i, j] == m[j, W - 1 - i]: pixel (x, y) lands at
        # column y and row W - 1 - x, and the image becomes (W, H).
        x, y = xy[:, 0].copy(), xy[:, 1].copy()
        xy[:, 0] = y
        xy[:, 1] = (w - 1) - x
        h, w = w, h
    if flip:
        xy[:, 0] = (w - 1) - xy[:, 0]
    out[:n_valid] = xy
    return out


def default_dense_augmentation(seed: int = 42) -> DenseAugmentation:
    """Shared dense-task recipe: uniform D4, jitter p=0.5 and blur p=0.3."""
    return DenseAugmentation(seed=seed)
