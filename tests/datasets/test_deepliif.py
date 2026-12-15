import io

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from PIL import Image

from sepia.datasets.deepliif import DeepliifDataset, base_image_id
from sepia.datasets.instance_segmentation_utils import (
    CORE_NEGATIVE,
    CORE_POSITIVE,
)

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
    pa.field("organ", pa.string()),
])


def _make_tile_row(
    source_id: str, tile_x: int, tile_y: int, positive: bool, organ: str
) -> dict:
    instance_map = np.zeros((6, 6), dtype=np.int32)
    instance_map[1:4, 1:4] = 1
    class_map = np.zeros((6, 6), dtype=np.uint8)
    class_map[1:4, 1:4] = 2 if positive else 1

    img_buf = io.BytesIO()
    Image.fromarray(np.zeros((6, 6, 3), dtype=np.uint8)).save(
        img_buf, format="JPEG"
    )
    inst_buf = io.BytesIO()
    np.save(inst_buf, instance_map)
    class_buf = io.BytesIO()
    np.save(class_buf, class_map)

    return {
        "image": {"bytes": img_buf.getvalue(), "path": ""},
        "instance_map": inst_buf.getvalue(),
        "class_map": class_buf.getvalue(),
        "sample_id": f"{source_id}_{tile_x:05d}_{tile_y:05d}",
        "source_id": source_id,
        "usage": "train",
        "organ": organ,
    }


def _make_fixture_parquets(path):
    """Write two per-source-image parquet files, mirroring the real layout."""
    row_bladder = _make_tile_row(
        "Bladder_001", 0, 0, positive=True, organ="Bladder"
    )
    pq.write_table(
        pa.Table.from_pylist([row_bladder], schema=_SCHEMA),
        path / "Bladder_001.parquet",
    )
    row_breast = _make_tile_row("11_5", 0, 0, positive=False, organ="Breast")
    pq.write_table(
        pa.Table.from_pylist([row_breast], schema=_SCHEMA),
        path / "11_5.parquet",
    )


class TestDeepliifDataset:
    def test_missing_data_dir_raises(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            DeepliifDataset(data_dir=tmp_path / "does-not-exist")

    def test_empty_data_dir_raises(self, tmp_path):
        with pytest.raises(FileNotFoundError, match="No parquet files"):
            DeepliifDataset(data_dir=tmp_path)

    def test_aggregates_samples_across_multiple_parquet_files(self, tmp_path):
        _make_fixture_parquets(tmp_path)
        dataset = DeepliifDataset(data_dir=tmp_path)

        assert len(dataset) == 2
        sample_ids = {dataset[i]["sample_id"] for i in range(2)}
        assert sample_ids == {"Bladder_001_00000_00000", "11_5_00000_00000"}

    def test_loads_sample_with_derived_mask_and_metadata(self, tmp_path):
        _make_fixture_parquets(tmp_path)
        dataset = DeepliifDataset(data_dir=tmp_path)

        samples_by_id = {dataset[i]["sample_id"]: dataset[i] for i in range(2)}
        sample = samples_by_id["Bladder_001_00000_00000"]

        assert sample["image"].shape == (6, 6, 3)
        assert sample["mask"][2, 2] == CORE_POSITIVE
        assert sample["instance_map"][2, 2] == 1
        assert sample["class_map"][2, 2] == 2
        assert sample["organ"] == "Bladder"

        other = samples_by_id["11_5_00000_00000"]
        assert other["mask"][2, 2] == CORE_NEGATIVE
        assert other["organ"] == "Breast"


class TestBaseImageId:
    """The BC cohorts' 451 frames are 11 overlapping crops / flips of 41
    base images, so the independent unit is the base image. Resampling the
    451 would treat 11 views of one image as 11 observations and understate
    a confidence interval by roughly sqrt(11).
    """

    @pytest.mark.parametrize(
        ("source_id", "expected"),
        [
            ("11", "11"),
            ("11_0", "11"),
            ("11_9", "11"),
            ("103", "103"),
            ("103_10", "103"),
        ],
    )
    def test_strips_the_crop_index(self, source_id, expected):
        assert base_image_id(source_id) == expected

    def test_leaves_a_non_numeric_suffix_alone(self):
        """Only a trailing crop/flip INDEX is a view of the same image; a
        name that merely contains an underscore is its own image.
        """
        assert base_image_id("case_a") == "case_a"

    def test_the_real_cohort_collapses_451_frames_to_41_images(self):
        # The published frame ids: 41 bases, each with 10 crop/flip views.
        frame_ids = [str(b) for b in range(41)] + [
            f"{b}_{i}" for b in range(41) for i in range(10)
        ]
        assert len(frame_ids) == 451
        assert len({base_image_id(f) for f in frame_ids}) == 41
