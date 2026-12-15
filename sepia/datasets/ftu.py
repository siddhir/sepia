"""
FTU: binary segmentation of functional tissue units, multi-organ.

One 256×256 tile (image and mask) per sample, read by
`ftu_256_mpp1_hpa`; splits come from `data/in/ftu_256_mpp1_hpa/splits.json`,
not from the `usage` column.
Provenance, organs and scale: the Hugging Face dataset card,
https://huggingface.co/datasets/wearewaiv/ftu_256_mpp1_nolung.
"""

import io

import numpy as np
import pyarrow.parquet as pq
from PIL import Image

from sepia.datasets.base import BaseDataset
from sepia.datasets.parquet_cache import CACHE_MAX_BYTES, ParquetColumnCache
from sepia.transforms.base import TaskTransform, Transform
from sepia.utils import Path


class FTUDataset(BaseDataset):
    """
    FTU tile-level functional tissue unit segmentation.

    `data_dir` holds `{patient_id}.parquet` files. `list_samples` reads the
    metadata columns only; `load_data` reads a tile's parquet whole on its
    first access in the process into a `ParquetColumnCache` (image and mask
    still PNG-encoded, bounded by `cache_max_bytes`) and
    decodes the one tile.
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
        cache_max_bytes: int = CACHE_MAX_BYTES,
    ):
        self.data_dir = Path(data_dir)

        if not self.data_dir.exists():
            raise FileNotFoundError(
                f"Data directory not found: {self.data_dir}."
            )

        # (parquet path, row within the file) per tile.
        self._tile_refs: list[tuple[str, int]] = []

        self.cache_max_bytes = int(cache_max_bytes)
        self._parquet_cache = ParquetColumnCache(
            columns=("image", "mask"),
            max_bytes=self.cache_max_bytes,
            owner=type(self).__name__,
        )

        super().__init__(
            initial_transform=initial_transform,
            model_transform=model_transform,
            final_transform=final_transform,
        )

    def list_samples(self) -> list[dict]:
        """
        Every tile, parquets in name order and rows in storage order.

        Metadata columns only. Keys: `sample_id`
        (`{filename}_{tile_x:05d}_{tile_y:05d}`), `patient_id`, `filename`,
        `tissue_name` and `label` (= `tissue_name`), `usage`,
        `tile_x`/`tile_y`.
        """
        self._tile_refs = []
        samples = []

        for parquet_path in sorted(self.data_dir.glob("*.parquet")):
            path_str = str(parquet_path)
            table = pq.read_table(
                parquet_path,
                columns=[
                    "patient_id",
                    "filename",
                    "tissue_name",
                    "usage",
                    "tile_x",
                    "tile_y",
                ],
            )
            for row_idx, row in enumerate(table.to_pylist()):
                self._tile_refs.append((path_str, row_idx))
                samples.append({
                    "sample_id": f"{row['filename']}_{row['tile_x']:05d}_{row['tile_y']:05d}",
                    "patient_id": row["patient_id"],
                    "filename": row["filename"],
                    "tissue_name": row["tissue_name"],
                    "label": row["tissue_name"],
                    "usage": row["usage"],
                    "tile_x": row["tile_x"],
                    "tile_y": row["tile_y"],
                })

        return samples

    def load_data(self, idx: int) -> dict:
        """`image` (H, W, 3) uint8 and `mask` (H, W) uint8 of tile `idx`."""
        path_str, row_idx = self._tile_refs[idx]
        images, masks = self._parquet_cache.get(path_str)
        img_bytes = images[row_idx].as_py()
        mask_bytes = masks[row_idx].as_py()
        image = np.array(Image.open(io.BytesIO(img_bytes)).convert("RGB"))
        mask = np.array(Image.open(io.BytesIO(mask_bytes)).convert("L"))
        return {"image": image, "mask": mask}
