"""Tests for ImpressHer2Dataset."""

import io

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from PIL import Image

from sepia.datasets.impress_her2 import ImpressHer2Dataset

_PARQUET_SCHEMA = pa.schema([
    pa.field(
        "image",
        pa.struct([
            pa.field("bytes", pa.binary()),
            pa.field("path", pa.string()),
        ]),
    ),
])


def _write_slide_parquet(path, n_tiles: int, tile_size: int = 8):
    rows = []
    for _ in range(n_tiles):
        arr = np.random.randint(
            0, 256, (tile_size, tile_size, 3), dtype=np.uint8
        )
        buf = io.BytesIO()
        Image.fromarray(arr).save(buf, format="PNG")
        rows.append({"image": {"bytes": buf.getvalue(), "path": ""}})
    table = pa.Table.from_pylist(rows, schema=_PARQUET_SCHEMA)
    pq.write_table(table, path)


@pytest.fixture
def data_dir(tmp_path):
    # Both label columns populated on every row -- the shared-metadata
    # layout the download command writes for the two tasks.
    metadata = pd.DataFrame([
        {"slide_id": "061", "her2_score": 3, "pcr": 1, "image_dir": "061"},
        {"slide_id": "062", "her2_score": 2, "pcr": 0, "image_dir": "062"},
    ])
    metadata.to_csv(tmp_path / "metadata.csv", index=False)
    _write_slide_parquet(tmp_path / "061.parquet", n_tiles=3)
    _write_slide_parquet(tmp_path / "062.parquet", n_tiles=2)
    return tmp_path


class TestImpressHer2Dataset:
    def test_missing_metadata_raises(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            ImpressHer2Dataset(data_dir=tmp_path, label_column="her2_score")

    def test_unknown_label_column_raises(self, data_dir):
        with pytest.raises(ValueError, match="Unknown label_column"):
            ImpressHer2Dataset(data_dir=data_dir, label_column="rcb")

    def test_missing_label_column_in_metadata_raises(self, tmp_path):
        pd.DataFrame([
            {"slide_id": "061", "her2_score": 3, "image_dir": "061"},
        ]).to_csv(tmp_path / "metadata.csv", index=False)
        with pytest.raises(ValueError, match="not found in"):
            ImpressHer2Dataset(data_dir=tmp_path, label_column="pcr")

    def test_label_column_her2_score(self, data_dir):
        dataset = ImpressHer2Dataset(
            data_dir=data_dir, label_column="her2_score"
        )
        by_id = {s["sample_id"]: s["label"] for s in dataset.list_samples()}
        assert by_id == {"061": "3", "062": "2"}

    def test_label_column_pcr(self, data_dir):
        dataset = ImpressHer2Dataset(data_dir=data_dir, label_column="pcr")
        by_id = {s["sample_id"]: s["label"] for s in dataset.list_samples()}
        assert by_id == {"061": "1", "062": "0"}

    def test_same_samples_and_ordering_for_both_label_columns(self, data_dir):
        her2 = ImpressHer2Dataset(data_dir=data_dir, label_column="her2_score")
        pcr = ImpressHer2Dataset(data_dir=data_dir, label_column="pcr")
        her2_ids = [s["sample_id"] for s in her2.list_samples()]
        pcr_ids = [s["sample_id"] for s in pcr.list_samples()]
        assert her2_ids == pcr_ids

    def test_load_data_stacks_tiles_for_slide(self, data_dir):
        dataset = ImpressHer2Dataset(
            data_dir=data_dir, label_column="her2_score"
        )
        dataset.list_samples()  # populates self._image_dirs
        idx_061 = dataset._image_dirs.index("061")
        loaded = dataset.load_data(idx_061)
        assert loaded["slide"].shape == (3, 8, 8, 3)
        assert loaded["slide"].dtype == np.uint8

    def test_get_tile_dataset_yields_one_item_per_tile(self, data_dir):
        dataset = ImpressHer2Dataset(
            data_dir=data_dir, label_column="her2_score"
        )
        dataset.list_samples()
        idx_061 = dataset._image_dirs.index("061")
        tile_dataset = dataset.get_tile_dataset(idx_061)
        assert len(tile_dataset) == 3
        # Off the parquet footer, for the feature-cache fingerprint.
        assert dataset.get_tile_count(idx_061) == 3
        assert tile_dataset[0]["image"].shape == (8, 8, 3)

    def test_getitem_merges_metadata_and_data(self, data_dir):
        dataset = ImpressHer2Dataset(data_dir=data_dir, label_column="pcr")
        sample = dataset[0]
        assert sample["sample_id"] in {"061", "062"}
        assert sample["label"] in {"0", "1"}
        assert sample["slide"].ndim == 4

    def test_apply_data_transform_falls_back_to_features(self, data_dir):
        dataset = ImpressHer2Dataset(
            data_dir=data_dir, label_column="her2_score"
        )
        features = np.zeros((4, 8), dtype=np.float32)
        out = dataset.apply_data_transform({"features": features})
        # No initial_transform set -- features pass through untouched.
        assert out["features"] is features
