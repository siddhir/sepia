"""Tests for MskLungPdl1Dataset."""

import io

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from PIL import Image

from sepia.datasets.msk_lung_pdl1 import MskLungPdl1Dataset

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
        {"slide_id": "3687381", "image_dir": "3687381", "tps": 0.0},
        {"slide_id": "996223", "image_dir": "996223", "tps": 87.5},
    ])
    metadata.to_csv(tmp_path / "metadata.csv", index=False)
    _write_slide_parquet(tmp_path / "3687381.parquet", n_tiles=3)
    _write_slide_parquet(tmp_path / "996223.parquet", n_tiles=2)
    return tmp_path


class TestMskLungPdl1Dataset:
    def test_missing_metadata_raises(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            MskLungPdl1Dataset(data_dir=tmp_path)

    def test_list_samples_returns_string_ids_and_float_labels(self, data_dir):
        dataset = MskLungPdl1Dataset(data_dir=data_dir)
        samples = dataset.list_samples()
        by_id = {s["sample_id"]: s["label"] for s in samples}
        assert by_id == {"3687381": 0.0, "996223": 87.5}
        # The target is genuinely numeric -- not string-cast the way
        # Her2MatchDataset's categorical her2_score is.
        assert all(isinstance(s["label"], float) for s in samples)

    def test_load_data_stacks_tiles_for_slide(self, data_dir):
        dataset = MskLungPdl1Dataset(data_dir=data_dir)
        dataset.list_samples()  # populates self._image_dirs
        idx = dataset._image_dirs.index("3687381")
        loaded = dataset.load_data(idx)
        assert loaded["slide"].shape == (3, 8, 8, 3)
        assert loaded["slide"].dtype == np.uint8

    def test_getitem_merges_metadata_and_data(self, data_dir):
        dataset = MskLungPdl1Dataset(data_dir=data_dir)
        sample = dataset[0]
        assert sample["sample_id"] in {"3687381", "996223"}
        assert sample["label"] in {0.0, 87.5}
        assert sample["slide"].ndim == 4

    def test_get_tile_dataset_yields_one_item_per_tile(self, data_dir):
        dataset = MskLungPdl1Dataset(data_dir=data_dir)
        dataset.list_samples()
        idx = dataset._image_dirs.index("996223")
        tile_dataset = dataset.get_tile_dataset(idx)
        assert len(tile_dataset) == 2
        # Off the parquet footer, for the feature-cache fingerprint.
        assert dataset.get_tile_count(idx) == 2
        assert tile_dataset[0]["image"].shape == (8, 8, 3)

    def test_apply_data_transform_handles_offline_features(self, data_dir):
        """Offline mode: data arrives under "features", not "slide", and
        the initial transform must also populate the mask key.
        """
        dataset = MskLungPdl1Dataset(data_dir=data_dir)

        def fake_initial_transform(features, _label):
            return features * 2, np.ones(len(features), dtype=np.int64)

        dataset.initial_transform = fake_initial_transform
        features = np.ones((4, 6), dtype=np.float32)
        out = dataset.apply_data_transform({"features": features})

        assert np.allclose(out["features"], 2.0)
        assert out[MskLungPdl1Dataset.MASK_KEY].tolist() == [1, 1, 1, 1]

    def test_apply_data_transform_is_a_noop_without_initial_transform(
        self, data_dir
    ):
        dataset = MskLungPdl1Dataset(data_dir=data_dir)
        dataset.initial_transform = None
        features = np.ones((2, 3), dtype=np.float32)
        out = dataset.apply_data_transform({"features": features})
        assert np.allclose(out["features"], 1.0)
        assert MskLungPdl1Dataset.MASK_KEY not in out
