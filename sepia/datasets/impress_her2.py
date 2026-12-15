"""
IMPRESS HER2+: 61 HER2-positive breast-cancer cases treated with
neoadjuvant chemotherapy, one whole slide per case imaged with triplex
chromogenic IHC (PD-L1/CD163/CD8, not a HER2 stain), one MIL bag per
slide, two label columns.

`metadata.csv` carries both label columns on every row; `label_column`
picks one:

- `pcr` (entry `impress_her2_pcr`): pathologic complete response to
  neoadjuvant chemotherapy, 0 or 1, the source paper's endpoint; nested
  k-fold (`splits_pcr_nested.json`).
- `her2_score`: the case-level HER2 score from a separate diagnostic
  biopsy, 0 to 3. No entry reads it.

The whole file is hashed into the feature-cache fingerprint
(`extraction_code_digest` in `leaderboard/models/extract_features.py`): a
code change anywhere in it, not a comment or a docstring, refuses the caches
extracted before it. Provenance and counts: the entry's reference
config and the Hugging Face dataset card,
https://huggingface.co/datasets/wearewaiv/impress_her2. The Hub mirror drops
the one case with a dirty HER2 value (`"1+2"`).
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

#: Label columns of `metadata.csv` a task may select via `label_column`.
LABEL_COLUMNS = ("her2_score", "pcr")


class ImpressHer2Dataset(BaseDataset):
    """
    One MIL bag per slide: its 256 px tiles at 0.5 um/px, labelled with
    `label_column`.

    `data_dir` holds `metadata.csv` (one row per slide: `slide_id`,
    `her2_score`, `pcr`, `image_dir`) and one parquet per slide,
    `{image_dir}.parquet`, whose `image` column holds one tile per row as a
    Hugging Face Image struct. The mask is the one `initial_transform`
    generates.

    Parameters
    ----------
    label_column: str
        `"her2_score"` or `"pcr"`. Required: one `metadata.csv` serves both
        tasks, so a default would let a config train on the wrong endpoint.
    """

    DATA_KEY = "slide"
    MASK_KEY = "mask"

    def __init__(
        self,
        data_dir: Path,
        label_column: str,
        metadata_name: str = "metadata.csv",
        initial_transform: Transform | None = None,
        model_transform: Transform | None = None,
        final_transform: TaskTransform | None = None,
    ):
        if label_column not in LABEL_COLUMNS:
            raise ValueError(
                f"Unknown label_column: {label_column!r}. "
                f"Expected one of {LABEL_COLUMNS}."
            )

        self.data_dir = Path(data_dir)
        self.label_column = label_column
        metadata_path = self.data_dir / metadata_name

        if not metadata_path.exists():
            raise FileNotFoundError(
                f"Metadata file not found: {metadata_path}."
            )

        # slide_id and image_dir are zero-padded ("061"): read them as
        # strings, as the splits manifests list them.
        self._metadata_df = pd.read_csv(
            metadata_path,
            dtype={"slide_id": str, "image_dir": str},
        )

        if label_column not in self._metadata_df.columns:
            raise ValueError(
                f"Column {label_column!r} not found in {metadata_path}. "
                f"Available columns: {list(self._metadata_df.columns)}."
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
        One dict per slide (`sample_id` from `slide_id`, `label`), in a
        seeded shuffled order that `_image_dirs` follows. The label is the
        `label_column` value as an integer string, `"0"` to `"3"` or `"0"`
        and `"1"`, the keys of the entry's `label_to_idx`.
        """
        shuffled_df = self._metadata_df.sample(
            frac=1, random_state=42
        ).reset_index(drop=True)

        self._image_dirs = shuffled_df["image_dir"].tolist()

        # Both columns are integer-coded (int32 on the Hub). Cast through
        # int: a float column would read "3.0", which no `label_to_idx` key
        # matches; a missing value raises here.
        labels = shuffled_df[self.label_column].astype(int).astype(str)

        return [
            {
                "sample_id": str(slide_id),
                "label": str(label),
            }
            for slide_id, label in zip(
                shuffled_df["slide_id"].astype(str),
                labels,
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
