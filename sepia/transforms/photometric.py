import numpy as np


class Normalize:
    """Apply channel-wise (image - mean) / std to an (H, W, C) image."""

    def __init__(
        self,
        mean: tuple[float, ...],
        std: tuple[float, ...],
    ):
        self.mean = np.array(mean, dtype=np.float32)
        self.std = np.array(std, dtype=np.float32)

    def __call__(
        self, image: np.ndarray, mask: None | np.ndarray = None, *args, **kwargs
    ):
        """Return the normalized image and the unchanged mask."""
        return (image - self.mean) / self.std, mask
