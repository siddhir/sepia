"""Tests for Her2MatchDataset."""

import io

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from PIL import Image

from sepia.datasets.her2match import Her2MatchDataset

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
    metadata = pd.DataFrame([
        {"slide_id": "005", "her2_score": 3, "image_dir": "005"},
        {"slide_id": "001", "her2_score": 0, "image_dir": "001"},
    ])
    metadata.to_csv(tmp_path / "metadata.csv", index=False)
    _write_slide_parquet(tmp_path / "005.parquet", n_tiles=3)
    _write_slide_parquet(tmp_path / "001.parquet", n_tiles=2)
    return tmp_path


class TestHer2MatchDataset:
    def test_missing_metadata_raises(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            Her2MatchDataset(data_dir=tmp_path)

    def test_list_samples_returns_string_ids_and_labels(self, data_dir):
        dataset = Her2MatchDataset(data_dir=data_dir)
        samples = dataset.list_samples()
        by_id = {s["sample_id"]: s["label"] for s in samples}
        assert by_id == {"005": "3", "001": "0"}

    def test_load_data_stacks_tiles_for_slide(self, data_dir):
        dataset = Her2MatchDataset(data_dir=data_dir)
        dataset.list_samples()  # populates self._image_dirs
        # image_dirs are shuffled (random_state=42) but always length 2.
        idx_005 = dataset._image_dirs.index("005")
        loaded = dataset.load_data(idx_005)
        assert loaded["slide"].shape == (3, 8, 8, 3)
        assert loaded["slide"].dtype == np.uint8

    def test_getitem_merges_metadata_and_data(self, data_dir):
        dataset = Her2MatchDataset(data_dir=data_dir)
        sample = dataset[0]
        assert sample["sample_id"] in {"005", "001"}
        assert sample["label"] in {"3", "0"}
        assert sample["slide"].ndim == 4
