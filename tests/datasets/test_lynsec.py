import io as _io

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from PIL import Image as _Image

from sepia.datasets.instance_segmentation_utils import (
    CORE_NEGATIVE,
    CORE_POSITIVE,
)
from sepia.datasets.lynsec import LynsecDataset

_SCHEMA = pa.schema([
    pa.field(
        "image",
        pa.struct([
            pa.field("bytes", pa.binary()),
            pa.field("path", pa.string()),
        ]),
    ),
    pa.field("instance_map", pa.binary()),
    pa.field("class_map", pa.binary()),
    pa.field("sample_id", pa.string()),
    pa.field("source_id", pa.string()),
    pa.field("usage", pa.string()),
])


def _make_tile_row(source_id: str, tile_x: int, tile_y: int, positive: bool):
    instance_map = np.zeros((6, 6), dtype=np.int32)
    instance_map[1:4, 1:4] = 1
    class_map = np.zeros((6, 6), dtype=np.uint8)
    class_map[1:4, 1:4] = 2 if positive else 1

    img_buf = _io.BytesIO()
    _Image.fromarray(np.zeros((6, 6, 3), dtype=np.uint8)).save(
        img_buf, format="JPEG"
    )
    inst_buf = _io.BytesIO()
    np.save(inst_buf, instance_map)
    class_buf = _io.BytesIO()
    np.save(class_buf, class_map)

    return {
        "image": {"bytes": img_buf.getvalue(), "path": ""},
        "instance_map": inst_buf.getvalue(),
        "class_map": class_buf.getvalue(),
        "sample_id": f"{source_id}_{tile_x:05d}_{tile_y:05d}",
        "source_id": source_id,
        "usage": "train",
    }


def _make_fixture_parquets(path):
    """Write two per-source-image parquet files, mirroring the real layout."""
    row_042 = _make_tile_row("042", 0, 0, positive=True)
    pq.write_table(
        pa.Table.from_pylist([row_042], schema=_SCHEMA), path / "042.parquet"
    )
    row_043 = _make_tile_row("043", 0, 0, positive=False)
    pq.write_table(
        pa.Table.from_pylist([row_043], schema=_SCHEMA), path / "043.parquet"
    )


class TestLynsecDataset:
    def test_missing_data_dir_raises(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            LynsecDataset(data_dir=tmp_path / "does-not-exist")

    def test_empty_data_dir_raises(self, tmp_path):
        with pytest.raises(FileNotFoundError, match="No parquet files"):
            LynsecDataset(data_dir=tmp_path)

    def test_aggregates_samples_across_multiple_parquet_files(self, tmp_path):
        _make_fixture_parquets(tmp_path)
        dataset = LynsecDataset(data_dir=tmp_path)

        assert len(dataset) == 2
        sample_ids = {dataset[i]["sample_id"] for i in range(2)}
        assert sample_ids == {"042_00000_00000", "043_00000_00000"}

    def test_loads_sample_with_derived_mask_and_raw_instance_class_maps(
        self, tmp_path
    ):
        _make_fixture_parquets(tmp_path)
        dataset = LynsecDataset(data_dir=tmp_path)

        samples_by_id = {dataset[i]["sample_id"]: dataset[i] for i in range(2)}
        sample = samples_by_id["042_00000_00000"]

        assert sample["image"].shape == (6, 6, 3)
        assert sample["mask"][2, 2] == CORE_POSITIVE
        assert sample["instance_map"][2, 2] == 1
        assert sample["class_map"][2, 2] == 2

    def test_index_alignment_survives_file_ordering(self, tmp_path):
        # "042" sorts before "043" -- verify tile_bytes/_samples_info stay
        # aligned regardless of which file glob() happens to return first
        # on a given filesystem (glob order is not guaranteed).
        _make_fixture_parquets(tmp_path)
        dataset = LynsecDataset(data_dir=tmp_path)

        for i in range(len(dataset)):
            sample = dataset[i]
            expected_class = (
                CORE_POSITIVE
                if sample["sample_id"].startswith("042")
                else CORE_NEGATIVE
            )
            assert sample["mask"][2, 2] == expected_class
