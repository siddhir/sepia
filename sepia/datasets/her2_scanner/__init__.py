"""
TUM-HER2-TwoScans: breast HER2 IHC slides scanned on two scanners, one MIL
bag per slide and scanner, scored 0 to 3.

The tiles are those of the TUM-HER2-TwoScans tile set
(`SchuefflerLab/tum-her2-twoscans`): one parquet per slide holding
every tile under both scanners, told apart by `scan` and paired by
`tile_id`.
"""

import io
import zlib

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from PIL import Image

from sepia.datasets.base import BaseDataset
from sepia.datasets.slide_tile import TileDataset
from sepia.transforms.base import TaskTransform, Transform
from sepia.utils import Path


class Her2ScannerDataset(BaseDataset):
    """
    One MIL bag per slide: its 224 px tiles in scan `cohort` (`scan1` or
    `scan2`), labelled with the slide's HER2 score as `"0"` to `"3"`.

    `data_dir` holds `metadata.csv` (`slide_id`, `her2_score`, `image_dir`)
    and one parquet per slide, `{image_dir}.parquet`. With `tiles_per_slide`,
    a bag is that many tiles drawn at random (from `seed`, the slide id and
    the draw), the same `tile_id`s under either scanner; a smaller slide
    keeps all of its tiles. `draws` > 1 makes that many bags per slide,
    `{slide_id}_d{draw}`.
    """

    DATA_KEY = "slide"
    MASK_KEY = "mask"

    def __init__(
        self,
        data_dir: Path,
        cohort: str,
        metadata_name: str = "metadata.csv",
        tiles_per_slide: int | None = None,
        draws: int = 1,
        seed: int = 0,
        initial_transform: Transform | None = None,
        model_transform: Transform | None = None,
        final_transform: TaskTransform | None = None,
    ):
        self.data_dir = Path(data_dir)
        self.cohort = cohort
        self.tiles_per_slide = tiles_per_slide
        self.draws = draws
        self.seed = seed
        metadata_path = self.data_dir / metadata_name
        if not metadata_path.exists():
            raise FileNotFoundError(
                f"Metadata file not found: {metadata_path}."
            )
        self._metadata_df = pd.read_csv(
            metadata_path, dtype={"slide_id": str, "image_dir": str}
        )
        self._image_dirs: list[str] = []
        self._slide_ids: list[str] = []
        super().__init__(
            initial_transform=initial_transform,
            model_transform=model_transform,
            final_transform=final_transform,
        )

    def list_samples(self) -> list[dict]:
        df = self._metadata_df.sort_values("slide_id")
        self._image_dirs = df["image_dir"].tolist()
        self._slide_ids = df["slide_id"].tolist()
        return [
            {
                "sample_id": slide_id
                if self.draws == 1
                else f"{slide_id}_d{draw}",
                "label": str(score).rstrip("+"),
            }
            for slide_id, score in zip(
                df["slide_id"], df["her2_score"], strict=True
            )
            for draw in range(self.draws)
        ]

    def cache_rows(self, idx: int) -> tuple[str, np.ndarray]:
        """Bag `idx`'s slide file stem and its tiles' rows in that file."""
        slide, draw = divmod(idx, self.draws)
        image_dir = self._image_dirs[slide]
        table = pq.read_table(
            self.data_dir / f"{image_dir}.parquet",
            columns=["scan", "tile_id"],
        )
        cohort = table["scan"].to_numpy(zero_copy_only=False)
        tile_id = table["tile_id"].to_numpy()
        rows = np.flatnonzero(cohort == self.cohort)
        k = self.tiles_per_slide
        if k is not None and len(rows) > k:
            rng = np.random.default_rng([
                self.seed,
                zlib.crc32(self._slide_ids[slide].encode()),
                draw,
            ])
            drawn = rng.choice(
                np.sort(tile_id[cohort == "scan1"]), k, replace=False
            )
            rows = rows[np.isin(tile_id[rows], drawn)]
        return image_dir, rows

    def _tile_bytes(self, idx: int) -> list[bytes]:
        image_dir, rows = self.cache_rows(idx)
        table = pq.read_table(
            self.data_dir / f"{image_dir}.parquet", columns=["image"]
        ).take(rows)
        tile_bytes = [row["bytes"] for row in table["image"].to_pylist()]
        return tile_bytes

    def load_data(self, idx: int) -> dict:
        tiles = [
            np.array(Image.open(io.BytesIO(b)).convert("RGB"))
            for b in self._tile_bytes(idx)
        ]
        return {"slide": np.stack(tiles, axis=0)}

    def get_tile_count(self, idx: int) -> int:
        return len(self.cache_rows(idx)[1])

    def get_tile_dataset(self, idx: int, transform=None) -> TileDataset:
        return TileDataset(self._tile_bytes(idx), transform=transform)

    def apply_data_transform(self, sample: dict) -> dict:
        if self.DATA_KEY in sample:
            return super().apply_data_transform(sample)
        if "features" in sample and self.initial_transform is not None:
            features, mask = self.initial_transform(sample["features"], None)
            sample["features"] = features
            sample[self.MASK_KEY] = mask
        return sample
