"""
MSK Lung PD-L1: NSCLC PD-L1 IHC slides, one MIL bag per slide, regressed
on the tumour proportion score (TPS).

The whole file is hashed into the feature-cache fingerprint
(`extraction_code_digest` in `leaderboard/models/extract_features.py`): a
code change anywhere in it, not a comment or a docstring, refuses the caches
extracted before it. Provenance, counts and folds:
`leaderboard/configs/datasets/msk_lung_pdl1_1_reference.yaml` and the
Hugging Face dataset card,
https://huggingface.co/datasets/wearewaiv/msk_lung_pdl1.
"""

import io

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from PIL import Image

from sepia.datasets.base import BaseDataset
from sepia.datasets.slide_tile import TileDataset
from sepia.transforms.base import TaskTransform, Transform
from sepia.utils import Path


class MskLungPdl1Dataset(BaseDataset):
    """
    One MIL bag per slide: its 256 px tiles at 0.5 um/px, labelled with
    the slide's PD-L1 TPS.

    `data_dir` holds `metadata.csv` (one row per slide: `slide_id`,
    `image_dir`, `tps`) and one parquet per slide, `{image_dir}.parquet`,
    whose `image` column holds one tile per row as a Hugging Face Image
    struct. The label is the TPS as a float in [0, 100], a regression
    target with no label encoding. The folds live only in the nested
    manifest the config's `JsonFoldProvider` reads
    (`data/in/msk_lung_pdl1/splits_nested.json`, built by
    `scripts/build_nested_splits.py`), so `metadata.csv` has no split
    column. The mask is the one `initial_transform` generates.
    """

    DATA_KEY = "slide"
    MASK_KEY = "mask"

    def __init__(
        self,
        data_dir: Path,
        metadata_name: str = "metadata.csv",
        initial_transform: Transform | None = None,
        model_transform: Transform | None = None,
        final_transform: TaskTransform | None = None,
    ):
        self.data_dir = Path(data_dir)
        metadata_path = self.data_dir / metadata_name

        if not metadata_path.exists():
            raise FileNotFoundError(
                f"Metadata file not found: {metadata_path}."
            )

        self._metadata_df = pd.read_csv(
            metadata_path,
            dtype={"slide_id": str, "image_dir": str},
        )

        # Index -> `image_dir` (the parquet's stem), filled by `list_samples`;
        # kept out of the sample dicts, which `__getitem__` merges into every
        # sample.
        self._image_dirs: list[str] = []

        super().__init__(
            initial_transform=initial_transform,
            model_transform=model_transform,
            final_transform=final_transform,
        )

    def list_samples(self) -> list[dict]:
        """
        One dict per slide (`sample_id` from `slide_id`, `label` the TPS as
        a float), in a seeded shuffled order that `_image_dirs` follows.
        """
        shuffled_df = self._metadata_df.sample(
            frac=1, random_state=42
        ).reset_index(drop=True)

        self._image_dirs = shuffled_df["image_dir"].tolist()

        return [
            {
                "sample_id": str(slide_id),
                "label": float(tps),
            }
            for slide_id, tps in zip(
                shuffled_df["slide_id"].astype(str),
                shuffled_df["tps"].astype(float),
                strict=False,
            )
        ]

    def load_data(self, idx: int) -> dict:
        """
        Every tile of the slide, decoded and stacked under `slide` as an
        (N, H, W, 3) uint8 RGB array.
        """
        image_dir = self._image_dirs[idx]
        parquet_path = self.data_dir / f"{image_dir}.parquet"

        table = pq.read_table(parquet_path, columns=["image"])
        tiles = [
            np.array(Image.open(io.BytesIO(img["bytes"])).convert("RGB"))
            for img in table["image"].to_pylist()
        ]

        slide = (
            np.stack(tiles, axis=0)
            if tiles
            else np.empty((0, 0, 0, 3), dtype=np.uint8)
        )

        return {"slide": slide}

    def get_tile_count(self, idx: int) -> int:
        """
        Number of tiles of the slide at `idx`, off its parquet footer.

        What `get_tile_dataset(idx)` would yield, without reading the
        tiles; the feature-cache fingerprint hashes it.
        """
        return pq.read_metadata(
            self.data_dir / f"{self._image_dirs[idx]}.parquet"
        ).num_rows

    def get_tile_dataset(
        self,
        idx: int,
        transform=None,
    ) -> TileDataset:
        """
        The slide's tiles as a `TileDataset`, for slide-mode extraction
        (`sepia.features.extract.extract_slide_tile_features`).

        Reads the parquet's `image` column once and keeps the bytes
        encoded; `TileDataset` decodes a tile on access and applies
        `transform` to its (H, W, 3) uint8 array.
        """
        image_dir = self._image_dirs[idx]
        parquet_path = self.data_dir / f"{image_dir}.parquet"
        table = pq.read_table(parquet_path, columns=["image"])
        tile_bytes = [row["bytes"] for row in table["image"].to_pylist()]
        return TileDataset(tile_bytes, transform=transform)

    def apply_data_transform(self, sample: dict) -> dict:
        """
        The base chain on raw tiles (`slide`). On stored features, which
        `FeaturesDataset` puts under `features`, only `initial_transform`,
        storing the mask it returns.
        """
        if self.DATA_KEY in sample:
            return super().apply_data_transform(sample)

        if "features" in sample:
            if self.initial_transform is not None:
                features, mask = self.initial_transform(
                    sample["features"], None
                )
                sample["features"] = features
                sample[self.MASK_KEY] = mask

        return sample
