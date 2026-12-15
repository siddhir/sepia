from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np

from sepia.transforms.augmentation import EPOCH_SEED_STRIDE, DenseAugmentation

__all__ = [
    "EPOCH_SEED_STRIDE",
    "Compose",
    "DenseAugmentation",
    "TaskTransform",
    "Transform",
]


class Transform(Protocol):
    """Callable transform interface."""

    def __call__(self, *args, **kwargs): ...


class Compose:
    """Chain callables, unpacking each tuple result as the next call's arguments.

    A non-tuple result becomes one positional argument; kwargs reach only
    the first transform. Supports both tile/image-mask and slide-bag transforms.
    """

    def __init__(self, transforms: list[Transform]):
        self.transforms = transforms

    def __call__(self, *args, **kwargs):
        """Return the final result, unwrapping one-element tuples.

        An empty chain returns its input: a lone positional value, otherwise args,
        or (args, kwargs) when keyword arguments are present.
        """
        if not self.transforms:
            if len(args) == 1 and not kwargs:
                return args[0]
            return args if not kwargs else (args, kwargs)

        output = self.transforms[0](*args, **kwargs)

        if not isinstance(output, tuple):
            output = (output,)

        for transform in self.transforms[1:]:
            output = transform(*output)

            if not isinstance(output, tuple):
                output = (output,)

        if len(output) == 1:
            return output[0]
        return output


@dataclass
class TaskTransform:
    """Task-owned image/mask transform, seeded sample augmentation and label mapping.

    The deterministic transform has no seed control. BaseDataset applies
    augmentation to the whole sample through augment, before model transforms.
    """

    transform: Transform | None = None
    augmentation: DenseAugmentation | None = None
    label_processor: Transform | None = None

    def set_seed(self, seed: int) -> None:
        """Forward the active model seed to augmentation, if present."""
        if self.augmentation is not None:
            self.augmentation.set_seed(seed)

    def set_epoch(self, epoch: int) -> None:
        """Forward the zero-based training epoch to augmentation, if present."""
        if self.augmentation is not None:
            self.augmentation.set_epoch(epoch)

    def apply_transform(
        self,
        image: np.ndarray,
        mask: None | np.ndarray,
        sample_index: int | None = None,
    ):
        """Return transformed image/mask; sample_index is retained but unused."""
        if self.transform is not None:
            image, mask = self.transform(image, mask)
        return image, mask

    def augment(self, sample: dict, sample_index: int, **roles: Any) -> dict:
        """Forward sample, index and key roles to DenseAugmentation.__call__.

        Without augmentation, return the original sample object.
        """
        if self.augmentation is None:
            return sample
        return self.augmentation(sample, sample_index, **roles)

    def process_label(self, label: Any) -> Any:
        """Return the processed label, or the original when no processor is set."""
        if self.label_processor is not None:
            return self.label_processor(label)
        return label
