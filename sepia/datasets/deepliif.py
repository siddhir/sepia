"""
DeepLIIF: cell instance segmentation and classification, 256x256 tiles.

Reads the parquets of the `wearewaiv/deepliif_256_20X` and
`wearewaiv/deepliif_bc_256_20X` Hub mirrors: `LynsecDataset`'s schema, the
derived `mask` and the native-resolution `instance_map`/`class_map`
included, plus an `organ` column carried as metadata. `source_id` is the
source DeepLIIF PNG's file-name stem.

Provenance and counts: the Hugging Face dataset cards,
https://huggingface.co/datasets/wearewaiv/deepliif_256_20X and
https://huggingface.co/datasets/wearewaiv/deepliif_bc_256_20X.
"""

import io

import numpy as np
import pyarrow.parquet as pq
from PIL import Image

from sepia.datasets.base import BaseDataset
from sepia.datasets.instance_segmentation_utils import derive_training_mask
from sepia.transforms.base import TaskTransform, Transform
from sepia.utils import Path


def base_image_id(source_id: str) -> str:
    """
    The base image a DeepLIIF-BC frame was cropped from.

    The BC cohort's 451 frames are 11 overlapping crops or flips of 41 base
    images (`11`, `11_0` ... `11_9`), so a per-image statistic, a bootstrap
    interval above all, must resample the 41 base images: resampling the
    frames counts 11 views of one image as independent and understates the
    interval by about sqrt(11). `"11"` and `"11_7"` both give `"11"`; an id
    without a numeric suffix is returned unchanged.
    """
    base, _, suffix = source_id.rpartition("_")
    if base and suffix.isdigit():
        return base
    return source_id


class DeepliifDataset(BaseDataset):
    """
    DeepLIIF tile-level cell instance segmentation and classification.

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
        (`{source_id}_{tile_x:05d}_{tile_y:05d}`), `source_id`, `usage`,
        `organ` and `label` (= `source_id`; there is no tile-level class).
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
                    "organ",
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
                    "organ": row["organ"],
                    "label": row["source_id"],
                })

        return samples

    def load_data(self, idx: int) -> dict:
        """
        Decode tile `idx` from the bytes `list_samples` kept; no disk read.

        Returns `image` (H, W, 3) uint8, `mask` (H, W) uint8 from
        `derive_training_mask`, `instance_map` (H, W) int32 and `class_map`
        (H, W) uint8.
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
