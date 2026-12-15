"""
HANCOCK PD-L1: head-and-neck cancer TMA cores, one MIL bag per patient.

All of a patient's tiles, from every core, are pooled into one bag; the
parquet's `core_id` column records each tile's core and is not read. One
class serves every endpoint through `label_column`, since every row
carries every label column: binary `recurrence_3y_label`,
`survival_paper_label`, `survival_3y_strict_label` or
`survival_3y_landmark_label`; time-to-event `recurrence_time` or
`survival_time`, with `recurrence_event` or `survival_event` as
`event_column`.

Each endpoint has its own cohort, encoded upstream as NaN in its column
(the 3-year recurrence landmark excludes patients who neither recurred
nor reached 3 years of follow-up; the survival endpoints exclude
non-tumour-specific deaths as a competing risk). `list_samples` drops
those patients, loudly, and never coerces them to a class; `get_splits`
restricts the manifest's split lists to the patients kept.

The whole file is hashed into the feature-cache fingerprint
(`extraction_code_digest` in `leaderboard/models/extract_features.py`): a
code change anywhere in it, not a comment or a docstring, refuses the caches
extracted before it. Provenance and counts: the active `hancock` reference
config and the Hugging Face dataset card,
https://huggingface.co/datasets/wearewaiv/hancock.
"""

import io
import json

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from loguru import logger
from PIL import Image

from sepia.datasets.base import BaseDataset
from sepia.datasets.slide_tile import TileDataset
from sepia.splits import Split
from sepia.transforms.base import TaskTransform, Transform
from sepia.utils import Path


def _format_label(value) -> str:
    """
    A label value as the string key of the label encoding.

    Binary endpoints are stored as floats so that NaN can mean "excluded
    from this endpoint"; an integral float renders without its decimal
    part (`"0"`, `"1"`), as the configs' `label_to_idx` maps expect.
    Booleans and integers render as their integer text too (`"0"`,
    `"1"`); the remaining values, a categorical column's
    (`survival_status`), go through `str` unchanged.
    """
    if isinstance(value, (bool, np.bool_)):
        return str(int(value))
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    if isinstance(value, (float, np.floating)):
        as_float = float(value)
        if as_float.is_integer():
            return str(int(as_float))
        return str(as_float)
    return str(value)


class HancockDataset(BaseDataset):
    """
    One MIL bag per patient: the tiles of all their TMA cores.

    `data_dir` holds `metadata.csv` (written by the download of the
    `wearewaiv/hancock` Hub mirror; one row per patient:
    `patient_id`, `image_dir` and every label column) and one parquet per
    patient, `{image_dir}.parquet`, whose `image` column holds one tile per
    row as a Hugging Face Image struct. The mask is the one
    `initial_transform` generates.

    Parameters
    ----------
    label_column: str
        The endpoint's column, the sample label. A NaN excludes the
        patient.
    event_column: str | None
        For a time-to-event endpoint, the censoring indicator (1 = event
        observed, 0 = censored): `label_column` is then the time, samples
        gain an `event` key, and a NaN in either column excludes the
        patient. None for a binary endpoint.
    label_as_str: bool
        Expose the label as a string, so `LabelsStatsComputer` builds a
        label encoding for it: True for classification, False for a
        continuous label; forced False when `event_column` is set.
    splits_path: Path | None
        The train/val/test manifest of patient ids (the committed
        `data/in/hancock/splits.json`) that `get_splits` reads; required
        when the config wires `DatasetSplitProvider`.
    splits_key: str
        The manifest's key for the splits dict.
    """

    DATA_KEY = "slide"
    MASK_KEY = "mask"

    def __init__(
        self,
        data_dir: Path,
        label_column: str,
        event_column: str | None = None,
        label_as_str: bool = True,
        splits_path: Path | None = None,
        splits_key: str = "splits",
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

        self.label_column = label_column
        self.event_column = event_column
        # A continuous endpoint's time is never a label-encoding key.
        self.label_as_str = label_as_str and event_column is None
        self.splits_path = (
            Path(splits_path) if splits_path is not None else None
        )
        self.splits_key = splits_key

        self._metadata_df = pd.read_csv(
            metadata_path,
            dtype={"patient_id": str, "image_dir": str},
        )

        required = [label_column] + (
            [event_column] if event_column is not None else []
        )
        missing = [c for c in required if c not in self._metadata_df.columns]
        if missing:
            raise KeyError(
                f"Column(s) {missing} not found in {metadata_path}. "
                f"Available: {sorted(self._metadata_df.columns)}."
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

    def _included_df(self) -> pd.DataFrame:
        """
        The metadata rows of the patients this endpoint defines: no NaN in
        `label_column` (nor in `event_column`, when set). Logs the
        exclusions and refuses an empty endpoint.
        """
        columns = [self.label_column] + (
            [self.event_column] if self.event_column is not None else []
        )
        keep = self._metadata_df[columns].notna().all(axis=1)

        excluded = self._metadata_df.loc[~keep]

        if len(excluded):
            logger.info(
                f"HANCOCK[{self.label_column}]: excluding "
                f"{len(excluded)}/{len(self._metadata_df)} patients with no "
                f"value for {columns} (endpoint-specific exclusion), "
                f"keeping {int(keep.sum())}."
            )

        included = self._metadata_df.loc[keep]
        if included.empty:
            raise ValueError(
                f"No patient has a value for {columns}: the "
                f"'{self.label_column}' endpoint is empty for this cohort."
            )
        return included

    def get_splits(self) -> dict[str, Split]:
        """
        The manifest's split lists, restricted to this endpoint's cohort.

        The manifest assigns every patient to a split whatever the
        endpoint; the patients this endpoint excludes are filtered out, so
        no split names a sample the dataset does not list. Refuses a split
        left empty.
        """
        if self.splits_path is None:
            raise ValueError(
                "HancockDataset.get_splits() requires `splits_path`. Set it "
                "in the dataset config, or use a JsonSplitProvider instead "
                "(only safe for an endpoint that excludes nobody)."
            )

        with open(self.splits_path) as f:  # type: ignore[call-overload]
            manifest = json.load(f)

        if self.splits_key not in manifest:
            raise KeyError(
                f"Key '{self.splits_key}' not found in {self.splits_path}. "
                f"Available: {sorted(manifest)}."
            )
        raw_splits: dict[str, Split] = manifest[self.splits_key]

        self._ensure_samples_loaded()
        assert self._samples_info is not None
        kept = {info["sample_id"] for info in self._samples_info}

        splits = {
            name: [sid for sid in ids if sid in kept]
            for name, ids in raw_splits.items()
        }
        logger.info(
            f"HANCOCK[{self.label_column}] splits after endpoint exclusion: "
            + ", ".join(
                f"{name}={len(ids)}/{len(raw_splits[name])}"
                for name, ids in splits.items()
            )
        )

        empty = [name for name, ids in splits.items() if not ids]
        if empty:
            raise ValueError(
                f"Split(s) {empty} are empty after excluding patients with "
                f"no '{self.label_column}' value."
            )
        return splits

    def list_samples(self) -> list[dict]:
        """
        One dict per patient the endpoint keeps (`sample_id`, `label`, and
        `event` when `event_column` is set), in a seeded shuffled order
        that `_image_dirs` follows. The label is a string for a
        classification endpoint (`_format_label`), a float otherwise;
        `event` is 1 for an observed event, 0 for right-censored.
        """
        included = self._included_df()

        shuffled_df = included.sample(frac=1, random_state=42).reset_index(
            drop=True
        )

        self._image_dirs = shuffled_df["image_dir"].astype(str).tolist()

        patient_ids = shuffled_df["patient_id"].astype(str).tolist()
        raw_labels = shuffled_df[self.label_column].tolist()

        if self.label_as_str:
            labels: list = [_format_label(value) for value in raw_labels]
        else:
            labels = [float(value) for value in raw_labels]

        if self.event_column is None:
            return [
                {"sample_id": patient_id, "label": label}
                for patient_id, label in zip(patient_ids, labels, strict=False)
            ]

        events = [int(value) for value in shuffled_df[self.event_column]]
        return [
            {"sample_id": patient_id, "label": label, "event": event}
            for patient_id, label, event in zip(
                patient_ids, labels, events, strict=False
            )
        ]

    def load_data(self, idx: int) -> dict:
        """
        Every tile of the patient's bag, decoded and stacked under `slide`
        as an (N, H, W, 3) uint8 RGB array.
        """
        parquet_path = self._parquet_path(idx)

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
        Number of tiles in the bag at `idx`, off its parquet footer.

        What `get_tile_dataset(idx)` would yield, without reading the
        tiles; the feature-cache fingerprint hashes it.
        """
        return pq.read_metadata(self._parquet_path(idx)).num_rows

    def get_tile_dataset(
        self,
        idx: int,
        transform=None,
    ) -> TileDataset:
        """
        The patient's tiles as a `TileDataset`, for slide-mode extraction
        (`sepia.features.extract.extract_slide_tile_features`).

        Reads the parquet's `image` column once and keeps the bytes
        encoded; `TileDataset` decodes a tile on access and applies
        `transform` to its (H, W, 3) uint8 array.
        """
        table = pq.read_table(self._parquet_path(idx), columns=["image"])
        tile_bytes = [row["bytes"] for row in table["image"].to_pylist()]
        return TileDataset(tile_bytes, transform=transform)

    def _parquet_path(self, idx: int) -> Path:
        """
        Path to the parquet bag of the patient at `idx`.
        """
        self._ensure_samples_loaded()
        return self.data_dir / f"{self._image_dirs[idx]}.parquet"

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
