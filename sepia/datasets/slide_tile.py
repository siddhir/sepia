"""
One slide's tiles as a `Dataset`, for slide-mode feature extraction.

The whole file is hashed into the feature-cache fingerprint
(`extraction_code_digest` in `leaderboard/models/extract_features.py`): a
code change anywhere in it, not a comment or a docstring, refuses the caches
extracted before it.
"""

from collections.abc import Callable
from io import BytesIO

import numpy as np
from PIL import Image
from torch.utils.data.dataset import Dataset


class TileDataset(Dataset):
    """
    One slide's tiles, kept encoded and decoded on access.

    Built per slide by a slide dataset's `get_tile_dataset`, so extraction
    iterates the slides and batches each one's tiles. `tile_bytes` holds
    one encoded image per tile (PNG, or any format PIL opens), as read from
    a parquet column; they stay encoded until `__getitem__`, so memory
    follows the compressed size, not the decoded one. `transform` is
    applied to each decoded (H, W, 3) uint8 array: during extraction, the
    dataset's inference transform.
    """

    def __init__(
        self,
        tile_bytes: list[bytes],
        transform: Callable | None = None,
    ):
        self._tile_bytes = tile_bytes
        self._transform = transform

    def __len__(self) -> int:
        return len(self._tile_bytes)

    def __getitem__(self, idx: int) -> dict:
        """
        Tile `idx` decoded to RGB, as `{"image": array}`, the array passed
        through `transform` when one is given.
        """
        tile = np.array(
            Image.open(BytesIO(self._tile_bytes[idx])).convert("RGB")
        )
        if self._transform is not None:
            tile = self._transform(tile)
        return {"image": tile}
