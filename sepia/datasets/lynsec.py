"""
LyNSeC 1: nuclei instance segmentation and classification, 256x256 tiles.

One parquet per source 512x512 image (`source_id`, LyNSeC's nearest
equivalent of a patient), in the `wearewaiv/lynsec_256_20X` Hub mirror.
The schema `DeepliifDataset` shares:

- `image`: HF image struct `{"bytes", "path"}`, JPEG RGB tile.
- `instance_map`: `.npy` bytes, int32, 0 background, else a per-nucleus
  id. Ids are cropped as they are, not relabelled, so where a tile is a
  crop of its source frame a nucleus cut by the tile edge stays a
  fragment.
- `class_map`: `.npy` bytes, uint8, 0 background, 1 marker-negative,
  2 marker-positive.
- `sample_id`, `source_id`, `usage`. `usage` is the preprocessing split;
  a run's splits come from the entry's `data/in/<entry>/splits.json`,
  which supersedes it.

`mask` (0 background, 1 boundary, 2 core-negative, 3 core-positive) is
derived at load time by `derive_training_mask`, so the boundary width can
change without re-preprocessing; it is `InstanceSegmentationTask`'s
target, while `CellViTInstanceSegmentationTask` trains on the two maps.
The maps stay at native resolution: the initial, model and final
transforms touch `DATA_KEY`/`MASK_KEY` only, and the augmentation moves the
maps with the image (`EXTRA_SEMANTIC_KEYS`), so a flipped image never meets
unflipped targets.

`list_samples` keeps every tile's encoded bytes in memory and `load_data`
decodes from them; each spawned worker receives a copy, acceptable at
LyNSeC's size (1,516 tiles in `lynsec_256`, 379 in `lynsec_256_20X`).

Provenance and counts: the Hugging Face dataset card,
https://huggingface.co/datasets/wearewaiv/lynsec_256_20X.
"""

import io

import numpy as np
import pyarrow.parquet as pq
from PIL import Image

from sepia.datasets.base import BaseDataset
from sepia.datasets.instance_segmentation_utils import derive_training_mask
from sepia.transforms.base import TaskTransform, Transform
from sepia.utils import Path


class LynsecDataset(BaseDataset):
    """
    LyNSeC 1 tile-level nuclei instance segmentation and classification.

    `data_dir` holds one or more `*.parquet` files, one per source image.
    """

    DATA_KEY = "image"
    MASK_KEY = "mask"
    MASK_SEMANTIC = True
    # Moved with the image by the augmentation, so
    # `CellViTInstanceSegmentationTask` gets aligned ground truth.
    EXTRA_SEMANTIC_KEYS = ("instance_map", "class_map")

    def __init__(
        self,
        data_dir: Path,
        initial_transform: Transform | None = None,
        model_transform: Transform | None = None,
        final_transform: TaskTransform | None = None,
    ):
        self.data_dir = Path(data_dir)

        if not self.data_dir.exists():
            raise FileNotFoundError(
                f"Data directory not found: {self.data_dir}."
            )

        if not sorted(self.data_dir.glob("*.parquet")):
            raise FileNotFoundError(
                f"No parquet files found in {self.data_dir}."
            )

        # Encoded (image, instance_map, class_map) per tile, parallel to
        # `_samples_info`; filled by `list_samples`.
        self._tile_bytes: list[tuple[bytes, bytes, bytes]] = []

        super().__init__(
            initial_transform=initial_transform,
            model_transform=model_transform,
            final_transform=final_transform,
        )

    def list_samples(self) -> list[dict]:
        """
        Every tile, parquets in file-name order and rows in storage order.

        Reads each parquet once and keeps the encoded payload in
        `_tile_bytes`. Keys: `sample_id`
        (`{source_id}_{tile_x:05d}_{tile_y:05d}`), `source_id`, `usage` and
        `label` (= `source_id`; there is no tile-level class).
        """
        self._tile_bytes = []
        samples = []

        for parquet_path in sorted(self.data_dir.glob("*.parquet")):
            table = pq.read_table(
                parquet_path,
                columns=[
                    "image",
                    "instance_map",
                    "class_map",
                    "sample_id",
                    "source_id",
                    "usage",
                ],
            )
            for row in table.to_pylist():
                self._tile_bytes.append((
                    row["image"]["bytes"],
                    row["instance_map"],
                    row["class_map"],
                ))
                samples.append({
                    "sample_id": row["sample_id"],
                    "source_id": row["source_id"],
                    "usage": row["usage"],
                    "label": row["source_id"],
                })

        return samples

    def load_data(self, idx: int) -> dict:
        """
        Decode tile `idx` from the bytes `list_samples` kept; no disk read.

        Returns `image` (H, W, 3) uint8, `mask` (H, W) uint8, `instance_map`
        (H, W) int32 and `class_map` (H, W) uint8.
        """
        img_bytes, instance_bytes, class_bytes = self._tile_bytes[idx]

        image = np.array(Image.open(io.BytesIO(img_bytes)).convert("RGB"))
        instance_map = np.load(io.BytesIO(instance_bytes))
        class_map = np.load(io.BytesIO(class_bytes))
        mask = derive_training_mask(instance_map, class_map)

        return {
            "image": image,
            "mask": mask,
            "instance_map": instance_map,
            "class_map": class_map,
        }
