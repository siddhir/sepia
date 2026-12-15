"""
CISH: binary tissue segmentation of IHC TMA cores.

One 256×256 tile (image and mask) per sample. Provenance, markers and
counts: the Hugging Face dataset card,
https://huggingface.co/datasets/wearewaiv/cish; splits: the
`data/in/cish/splits.json` manifest named by the dataset config.
"""

import io

import numpy as np
import pyarrow.parquet as pq
from loguru import logger
from PIL import Image

from sepia.datasets.base import BaseDataset
from sepia.transforms.base import TaskTransform, Transform
from sepia.utils import Path


class CishDataset(BaseDataset):
    """
    CISH tile-level tissue segmentation.

    Reads `{data_dir}/{patient_id}.parquet`, one per patient with all its
    TMA cores. `list_samples` reads every parquet once and keeps the
    encoded image and mask bytes in memory; `load_data` decodes one tile
    from them, with no further disk read.
    """

    DATA_KEY = "image"
    MASK_KEY = "mask"
    MASK_SEMANTIC = True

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

        # Encoded (image, mask) per tile, parallel to `_samples_info`;
        # filled by `list_samples`.
        self._tile_bytes: list[tuple[bytes, bytes]] = []

        super().__init__(
            initial_transform=initial_transform,
            model_transform=model_transform,
            final_transform=final_transform,
        )

    def list_samples(self) -> list[dict]:
        """
        Every tile, patient parquets in name order and rows in storage order.

        Keys: `sample_id` (`{image_id}_{tile_x:05d}_{tile_y:05d}`),
        `image_id` (the core, e.g. `CD44_A001-4`), `patient_id` (`A001`),
        `tma_id` (`A001-4`), `marker`, `tissue_type` and `label`
        (= `tissue_type`), `tile_x`/`tile_y` (offsets in the resized core
        image).
        """
        self._tile_bytes = []
        samples = []

        # The cohort also ships 71 per-stain shards,
        # `{marker}_{patient}-{block}.parquet`, whose tiles all repeat
        # patient-parquet tiles (measured on the Hub mirror).
        # Reading both yields duplicate sample ids, which `BaseDataset`
        # refuses. A patient id has no underscore, a shard name always has
        # one; the skip is logged.
        all_parquets = sorted(self.data_dir.glob("*.parquet"))
        parquet_paths = [p for p in all_parquets if "_" not in p.stem]
        if len(parquet_paths) != len(all_parquets):
            logger.info(
                f"CishDataset: reading {len(parquet_paths)} patient parquets "
                f"and skipping {len(all_parquets) - len(parquet_paths)} "
                "per-stain shards, whose tiles the patient parquets already "
                "carry."
            )

        for parquet_path in parquet_paths:
            table = pq.read_table(
                parquet_path,
                columns=[
                    "image",
                    "mask",
                    "image_id",
                    "patient_id",
                    "tma_id",
                    "marker",
                    "tissue_type",
                    "tile_x",
                    "tile_y",
                ],
            )
            for row in table.to_pylist():
                self._tile_bytes.append((
                    row["image"]["bytes"],
                    row["mask"]["bytes"],
                ))
                samples.append({
                    "sample_id": (
                        f"{row['image_id']}"
                        f"_{row['tile_x']:05d}"
                        f"_{row['tile_y']:05d}"
                    ),
                    "image_id": row["image_id"],
                    "patient_id": row["patient_id"],
                    "tma_id": row["tma_id"],
                    "marker": row["marker"],
                    "tissue_type": row["tissue_type"],
                    "label": row["tissue_type"],
                    "tile_x": row["tile_x"],
                    "tile_y": row["tile_y"],
                })

        return samples

    def load_data(self, idx: int) -> dict:
        """`image` (H, W, 3) uint8 and `mask` (H, W) uint8 of tile `idx`."""
        img_bytes, mask_bytes = self._tile_bytes[idx]
        image = np.array(Image.open(io.BytesIO(img_bytes)).convert("RGB"))
        mask = np.array(Image.open(io.BytesIO(mask_bytes)).convert("L"))
        return {"image": image, "mask": mask}
