"""
DLBCL-Morph: patient-level MIL over BCL2 and MYC tissue-microarray cores.

The `wearewaiv/dlbcl_morph_tma` Hub mirror tiles each patient's
annotated tumour on each stain at 0.5 um/px into one bag per patient and
stain, `{data_dir}/{image_dir}_{stain}.parquet`, and its download writes
`metadata.csv`: one row per patient with every clinical column,
`image_dir` and the tiles per stain (`n_tiles_bcl2`, `n_tiles_myc`).

The class serves two configurations: `dlbcl_bcl2`, the registered entry
(`stains: [BCL2]`, `label_column: bcl2_ihc`, % positive, a regression
target), and a right-censored time-to-event one that no entry registers
(`stains: [BCL2, MYC]`, `label_column: os_years`,
`event_column: follow_up_status`).

A sample is a patient; its bag is the tiles of `stains`, each stain capped
at `max_tiles_per_stain` when that is set (a seeded sample per patient and
stain, so the cap is part of the data and does not depend on the order the
bag is read in). Patients with no value for the endpoint, or with no tile
in any of `stains`, are dropped at `list_samples`, loudly; the split
manifests list only the patients each entry keeps.

The whole file is hashed into the feature-cache fingerprint
(`extraction_code_digest` in `leaderboard/models/extract_features.py`): a
code change anywhere in it, not a comment or a docstring, refuses the caches
extracted before it. Provenance and counts:
`leaderboard/configs/datasets/dlbcl_bcl2_1_reference.yaml` and the Hugging
Face dataset card,
https://huggingface.co/datasets/wearewaiv/dlbcl_morph_tma.
"""

import hashlib
import io

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from loguru import logger
from PIL import Image

from sepia.datasets.base import BaseDataset
from sepia.datasets.slide_tile import TileDataset
from sepia.transforms.base import TaskTransform, Transform
from sepia.utils import Path

#: The stains the published download holds.
STAINS = ("BCL2", "MYC")


def tile_count_column(stain: str) -> str:
    """`metadata.csv`'s column holding a stain's tiles per patient."""
    return f"n_tiles_{stain.lower()}"


class DlbclMorphDataset(BaseDataset):
    """
    DLBCL-Morph -- one MIL bag of TMA-core tiles per patient.

    Parameters
    ----------
    label_column: str
        `metadata.csv` column used as the label (`bcl2_ihc`, `os_years`).
        Patients with no value are dropped.
    stains: list[str]
        Stains whose tiles make up a bag, distinct members of `STAINS`.
        Patients with no tile in any of them are dropped.
    event_column: str | None
        For a time-to-event endpoint, the event indicator column (1 =
        event observed, 0 = censored); samples then carry an `event` key
        and patients with no value are dropped. None for regression.
    max_tiles_per_stain: int | None
        Cap on each stain's tiles in a bag, applied when the bag is read;
        None for no cap beyond the one fixed at tiling.
    """

    DATA_KEY = "slide"
    MASK_KEY = "mask"

    def __init__(
        self,
        data_dir: Path,
        label_column: str,
        stains: list[str],
        event_column: str | None = None,
        max_tiles_per_stain: int | None = None,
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

        self.stains = list(stains)
        unknown = sorted(set(self.stains) - set(STAINS))
        if (
            not self.stains
            or unknown
            or len(set(self.stains)) != len(self.stains)
        ):
            raise ValueError(
                f"stains must be distinct members of {STAINS}, got "
                f"{self.stains}."
            )
        if max_tiles_per_stain is not None and max_tiles_per_stain < 1:
            raise ValueError(
                f"max_tiles_per_stain must be >= 1, got {max_tiles_per_stain}."
            )
        self.label_column = label_column
        self.event_column = event_column
        self.max_tiles_per_stain = max_tiles_per_stain

        self._metadata_df = pd.read_csv(
            metadata_path, dtype={"patient_id": str, "image_dir": str}
        )
        required = [
            label_column,
            *([event_column] if event_column else []),
            *(tile_count_column(stain) for stain in self.stains),
        ]
        missing = [c for c in required if c not in self._metadata_df.columns]
        if missing:
            raise KeyError(
                f"Column(s) {missing} not found in {metadata_path}. "
                f"Available: {sorted(self._metadata_df.columns)}."
            )

        # Index -> `image_dir` (the bag parquets' prefix) and tiles per stain,
        # filled by `list_samples`; kept out of the sample dicts, which
        # `__getitem__` merges into every sample.
        self._image_dirs: list[str] = []
        self._tile_counts: list[dict[str, int]] = []

        super().__init__(
            initial_transform=initial_transform,
            model_transform=model_transform,
            final_transform=final_transform,
        )

    def _included_df(self) -> pd.DataFrame:
        """Patients with a value for the endpoint and a tile in `stains`."""
        df = self._metadata_df
        columns = [self.label_column] + (
            [self.event_column] if self.event_column else []
        )
        has_value = df[columns].notna().all(axis=1)
        tiles = sum(df[tile_count_column(stain)] for stain in self.stains)
        has_tiles = tiles > 0
        keep = has_value & has_tiles
        logger.info(
            f"DLBCL-Morph[{self.label_column}, {'+'.join(self.stains)}]: "
            f"{int(keep.sum())}/{len(df)} patients kept; "
            f"{int((~has_value).sum())} have no {columns} value, "
            f"{int((has_value & ~has_tiles).sum())} no tile."
        )
        if not keep.any():
            raise ValueError(
                f"No patient has both a {columns} value and a "
                f"{self.stains} tile."
            )
        return df.loc[keep]

    def list_samples(self) -> list[dict]:
        """
        One dict per kept patient, in a seeded shuffled order that
        `_image_dirs` and `_tile_counts` follow: `sample_id`, `label` as a
        float (BCL2 % positive, or OS in years) and, when `event_column` is
        set, `event` (1 = deceased, 0 = alive at last follow-up).
        """
        shuffled_df = (
            self._included_df()
            .sample(frac=1, random_state=42)
            .reset_index(drop=True)
        )

        self._image_dirs = shuffled_df["image_dir"].tolist()
        self._tile_counts = [
            {stain: int(row[tile_count_column(stain)]) for stain in self.stains}
            for _, row in shuffled_df.iterrows()
        ]

        samples = [
            {"sample_id": str(patient_id), "label": float(label)}
            for patient_id, label in zip(
                shuffled_df["patient_id"],
                shuffled_df[self.label_column],
                strict=True,
            )
        ]
        if self.event_column:
            for sample, event in zip(
                samples, shuffled_df[self.event_column], strict=True
            ):
                sample["event"] = int(event)
        return samples

    def _kept_rows(self, idx: int, stain: str, nb_rows: int) -> np.ndarray:
        """Row indices of a stain's parquet the bag keeps: all of them, or
        a seeded sample of `max_tiles_per_stain` in file order.
        """
        cap = self.max_tiles_per_stain
        if cap is None or nb_rows <= cap:
            return np.arange(nb_rows)
        digest = hashlib.sha256(
            f"{self._image_dirs[idx]}:{stain}".encode()
        ).digest()
        rng = np.random.default_rng(int.from_bytes(digest[:8], "big"))
        return np.sort(rng.choice(nb_rows, size=cap, replace=False))

    def _bag_table(self, idx: int) -> pa.Table:
        """The `image` column of a patient's bag: the stains in `stains`
        order, each capped by `_kept_rows`.
        """
        self._ensure_samples_loaded()
        tables = []
        for stain in self.stains:
            if self._tile_counts[idx][stain] == 0:
                continue
            path = self.data_dir / f"{self._image_dirs[idx]}_{stain}.parquet"
            table = pq.read_table(path, columns=["image"])
            tables.append(
                table.take(
                    pa.array(self._kept_rows(idx, stain, table.num_rows))
                )
            )
        return pa.concat_tables(tables)

    def load_data(self, idx: int) -> dict:
        """
        Every tile of the patient's bag, decoded and stacked under `slide`
        as an (N, H, W, 3) uint8 RGB array.
        """
        tiles = [
            np.array(Image.open(io.BytesIO(img["bytes"])).convert("RGB"))
            for img in self._bag_table(idx)["image"].to_pylist()
        ]
        slide = (
            np.stack(tiles, axis=0)
            if tiles
            else np.empty((0, 0, 0, 3), dtype=np.uint8)
        )
        return {"slide": slide}

    def get_tile_count(self, idx: int) -> int:
        """
        Tiles in the bag at `idx`, off the parquet footers.

        What `get_tile_dataset(idx)` would yield, without reading the
        tiles; the feature-cache fingerprint hashes it.
        """
        self._ensure_samples_loaded()
        total = 0
        for stain in self.stains:
            if self._tile_counts[idx][stain] == 0:
                continue
            rows = pq.read_metadata(
                self.data_dir / f"{self._image_dirs[idx]}_{stain}.parquet"
            ).num_rows
            total += len(self._kept_rows(idx, stain, rows))
        return total

    def get_tile_dataset(
        self,
        idx: int,
        transform=None,
    ) -> TileDataset:
        """
        The patient's bag as a `TileDataset`, for slide-mode extraction
        (`sepia.features.extract.extract_slide_tile_features`).

        The bytes stay encoded; `TileDataset` decodes a tile on access and
        applies `transform` to its (H, W, 3) uint8 array.
        """
        table = self._bag_table(idx)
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
