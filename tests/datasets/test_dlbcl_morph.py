"""Tests for DlbclMorphDataset (one MIL bag per patient of TMA-core tiles).

What carries weight here: which patients each entry keeps (the BCL2 column
drops those with no BCL2 value or no BCL2 tile, the survival column only
those with no tile at all), which tiles a bag holds (the stains asked for,
in order, each capped when a cap is set), and that the count the feature
cache hashes is the count the bag yields.
"""

import io

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from PIL import Image

from sepia.datasets.dlbcl_morph import DlbclMorphDataset

_SCHEMA = pa.schema([
    pa.field(
        "image",
        pa.struct([
            pa.field("bytes", pa.binary()),
            pa.field("path", pa.string()),
        ]),
    ),
    pa.field("patient_id", pa.string()),
    pa.field("stain", pa.string()),
])

#: patient_id, bcl2_ihc, os_years, follow_up_status, BCL2 tiles, MYC tiles
_PATIENTS = [
    ("101", 90.0, 7.5, 0, 3, 2),
    ("102", 0.0, 1.2, 1, 2, 0),  # no MYC tile
    ("103", float("nan"), 3.0, 1, 4, 3),  # no BCL2 value
    ("104", 40.0, 9.0, 0, 0, 5),  # no BCL2 tile
    ("105", 100.0, 4.4, 1, 0, 0),  # no tile at all
    ("106", 1.0, 6.0, 0, 12, 7),
]


def _tile(value: int) -> bytes:
    buffer = io.BytesIO()
    Image.fromarray(np.full((8, 8, 3), value, dtype=np.uint8)).save(
        buffer, format="PNG"
    )
    return buffer.getvalue()


def _value(stain: str, index: int) -> int:
    """Pixel value of a stain's `index`-th tile: BCL2 < 100 <= MYC."""
    return index if stain == "BCL2" else 100 + index


@pytest.fixture
def data_dir(tmp_path):
    rows = []
    for pid, bcl2, os_years, event, n_bcl2, n_myc in _PATIENTS:
        for stain, n in (("BCL2", n_bcl2), ("MYC", n_myc)):
            if n:
                pq.write_table(
                    pa.Table.from_pylist(
                        [
                            {
                                "image": {
                                    "bytes": _tile(_value(stain, i)),
                                    "path": "",
                                },
                                "patient_id": pid,
                                "stain": stain,
                            }
                            for i in range(n)
                        ],
                        schema=_SCHEMA,
                    ),
                    tmp_path / f"{pid}_{stain}.parquet",
                )
        rows.append({
            "patient_id": pid,
            "image_dir": pid,
            "bcl2_ihc": bcl2,
            "os_years": os_years,
            "follow_up_status": event,
            "n_tiles_bcl2": n_bcl2,
            "n_tiles_myc": n_myc,
        })
    pd.DataFrame(rows).to_csv(tmp_path / "metadata.csv", index=False)
    return tmp_path


def _bcl2(data_dir, **kwargs):
    return DlbclMorphDataset(
        data_dir=data_dir,
        label_column="bcl2_ihc",
        stains=["BCL2"],
        **kwargs,
    )


def _survival(data_dir, **kwargs):
    return DlbclMorphDataset(
        data_dir=data_dir,
        label_column="os_years",
        event_column="follow_up_status",
        stains=["BCL2", "MYC"],
        **kwargs,
    )


def _bag_values(dataset, sample_id: str) -> list[int]:
    idx = dataset.get_index_from_id(sample_id)
    tiles = dataset.get_tile_dataset(idx)
    return [int(tiles[i]["image"][0, 0, 0]) for i in range(len(tiles))]


class TestCohorts:
    def test_bcl2_keeps_a_value_and_a_bcl2_tile(self, data_dir):
        samples = _bcl2(data_dir).get_samples_info()

        assert sorted(s["sample_id"] for s in samples) == ["101", "102", "106"]
        assert all(isinstance(s["label"], float) for s in samples)
        assert all("event" not in s for s in samples)
        assert {s["sample_id"]: s["label"] for s in samples}["106"] == 1.0

    def test_survival_keeps_any_tile(self, data_dir):
        samples = _survival(data_dir).get_samples_info()

        assert sorted(s["sample_id"] for s in samples) == [
            "101",
            "102",
            "103",
            "104",
            "106",
        ]
        by_id = {s["sample_id"]: s for s in samples}
        assert by_id["102"]["event"] == 1 and by_id["101"]["event"] == 0
        assert by_id["104"]["label"] == 9.0

    def test_ids_are_unique_and_the_order_is_fixed(self, data_dir):
        first = [s["sample_id"] for s in _survival(data_dir).get_samples_info()]
        again = [s["sample_id"] for s in _survival(data_dir).get_samples_info()]

        assert first == again
        assert len(set(first)) == len(first)


class TestBags:
    def test_a_bcl2_bag_is_the_bcl2_tiles(self, data_dir):
        dataset = _bcl2(data_dir)

        assert _bag_values(dataset, "101") == [0, 1, 2]

    def test_a_survival_bag_pools_bcl2_then_myc(self, data_dir):
        dataset = _survival(data_dir)

        assert _bag_values(dataset, "101") == [0, 1, 2, 100, 101]
        assert _bag_values(dataset, "102") == [0, 1]
        assert _bag_values(dataset, "104") == [100, 101, 102, 103, 104]

    def test_the_cap_applies_per_stain_and_is_fixed(self, data_dir):
        dataset = _survival(data_dir, max_tiles_per_stain=4)
        values = _bag_values(dataset, "106")

        bcl2 = [v for v in values if v < 100]
        myc = [v for v in values if v >= 100]
        assert len(bcl2) == 4 and len(myc) == 4
        assert bcl2 == sorted(bcl2) and myc == sorted(myc)
        assert values == _bag_values(
            _survival(data_dir, max_tiles_per_stain=4), "106"
        )
        # Under the cap a stain keeps everything.
        assert _bag_values(dataset, "101") == [0, 1, 2, 100, 101]

    @pytest.mark.parametrize("cap", [None, 4])
    def test_the_hashed_count_is_the_bag_size(self, data_dir, cap):
        dataset = _survival(data_dir, max_tiles_per_stain=cap)
        for idx in range(len(dataset)):
            assert dataset.get_tile_count(idx) == len(
                dataset.get_tile_dataset(idx)
            )

    def test_load_data_stacks_the_bag(self, data_dir):
        dataset = _survival(data_dir)
        idx = dataset.get_index_from_id("101")

        assert dataset.load_data(idx)["slide"].shape == (5, 8, 8, 3)


class TestRefusals:
    def test_an_unknown_stain(self, data_dir):
        with pytest.raises(ValueError, match="stains"):
            DlbclMorphDataset(data_dir, label_column="bcl2_ihc", stains=["HE"])

    def test_a_repeated_stain(self, data_dir):
        with pytest.raises(ValueError, match="stains"):
            DlbclMorphDataset(
                data_dir, label_column="bcl2_ihc", stains=["BCL2", "BCL2"]
            )

    def test_a_missing_column(self, data_dir):
        with pytest.raises(KeyError, match="pfs_event"):
            DlbclMorphDataset(
                data_dir,
                label_column="os_years",
                event_column="pfs_event",
                stains=["MYC"],
            )

    def test_a_missing_metadata_file(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            _bcl2(tmp_path)
