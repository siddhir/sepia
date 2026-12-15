import io as _io

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from PIL import Image as _Image

from sepia.datasets.endonuke import (
    MAX_POINTS,
    NB_CLASSES,
    EndonukeDataset,
)
from sepia.tasks.point_detection import PAD_VALUE

TILE = 32

#: Mirrors the published schema at `wearewaiv/endonuke` -- the RUMC
#: point-detection schema minus `patient_id`.
_SCHEMA = pa.schema([
    pa.field(
        "image",
        pa.struct([
            pa.field("bytes", pa.binary()),
            pa.field("path", pa.string()),
        ]),
    ),
    pa.field("points_x", pa.list_(pa.float32())),
    pa.field("points_y", pa.list_(pa.float32())),
    pa.field("points_class", pa.list_(pa.int32())),
    pa.field("sample_id", pa.string()),
    pa.field("source_id", pa.string()),
    pa.field("usage", pa.string()),
])

# 0 = stroma, 1 = epithelium, 2 = other -- 0-indexed, no background class.
_STROMA, _EPITHELIUM, _OTHER = 0, 1, 2


def _make_tile_row(
    sample_id: str,
    source_id: str,
    usage: str,
    points: list[tuple[float, float, int]],
):
    img_buf = _io.BytesIO()
    _Image.fromarray(np.zeros((TILE, TILE, 3), dtype=np.uint8)).save(
        img_buf, format="JPEG"
    )
    return {
        "image": {"bytes": img_buf.getvalue(), "path": ""},
        "points_x": [float(p[0]) for p in points],
        "points_y": [float(p[1]) for p in points],
        "points_class": [int(p[2]) for p in points],
        "sample_id": sample_id,
        "source_id": source_id,
        "usage": usage,
    }


def _make_fixture_parquets(path):
    """Write two per-case parquet files, mirroring the real layout."""
    pq.write_table(
        pa.Table.from_pylist(
            [
                _make_tile_row("1604", "21", "train", [(8.0, 10.0, _STROMA)]),
                _make_tile_row(
                    "1605",
                    "21",
                    "train",
                    [(20.0, 22.0, _EPITHELIUM), (4.0, 4.0, _STROMA)],
                ),
            ],
            schema=_SCHEMA,
        ),
        path / "21.parquet",
    )
    pq.write_table(
        pa.Table.from_pylist(
            [_make_tile_row("1690", "10", "test", [(16.0, 16.0, _OTHER)])],
            schema=_SCHEMA,
        ),
        path / "10.parquet",
    )


class TestEndonukeDataset:
    def test_missing_data_dir_raises(self, tmp_path):
        with pytest.raises(FileNotFoundError, match="Data directory not found"):
            EndonukeDataset(data_dir=tmp_path / "does-not-exist")

    def test_empty_data_dir_raises(self, tmp_path):
        with pytest.raises(FileNotFoundError, match="No parquet files"):
            EndonukeDataset(data_dir=tmp_path)

    def test_aggregates_samples_across_multiple_parquet_files(self, tmp_path):
        _make_fixture_parquets(tmp_path)
        dataset = EndonukeDataset(data_dir=tmp_path)

        assert len(dataset) == 3
        # Deterministic order: parquets alphabetically ("10" before "21"),
        # rows in storage order within each.
        assert [s["sample_id"] for s in dataset.get_samples_info()] == [
            "1690",
            "1604",
            "1605",
        ]

    def test_source_id_is_the_case_number_and_doubles_as_label(self, tmp_path):
        _make_fixture_parquets(tmp_path)
        dataset = EndonukeDataset(data_dir=tmp_path)

        by_id = {s["sample_id"]: s for s in dataset.get_samples_info()}
        assert by_id["1604"]["source_id"] == "21"
        assert by_id["1690"]["source_id"] == "10"
        # The manual split groups on the case, so label must track it.
        assert by_id["1604"]["label"] == "21"
        assert by_id["1690"]["usage"] == "test"


class TestLoadData:
    def test_emits_image_heatmap_and_padded_points(self, tmp_path):
        _make_fixture_parquets(tmp_path)
        dataset = EndonukeDataset(data_dir=tmp_path)

        sample = dataset.load_data(0)  # "1690", one `other` point

        assert sample["image"].shape == (TILE, TILE, 3)
        assert sample["image"].dtype == np.uint8
        assert sample["heatmap"].shape == (NB_CLASSES, TILE, TILE)
        assert sample["heatmap"].dtype == np.float32
        assert sample["points_xy"].shape == (MAX_POINTS, 2)
        assert sample["points_class"].shape == (MAX_POINTS,)
        assert sample["n_points"] == 1

    def test_heatmap_peaks_sit_on_the_stored_points(self, tmp_path):
        _make_fixture_parquets(tmp_path)
        dataset = EndonukeDataset(data_dir=tmp_path)

        # "1605": (20, 22, epithelium) and (4, 4, stroma), stored (x, y).
        by_id = {
            s["sample_id"]: i for i, s in enumerate(dataset.get_samples_info())
        }
        heatmap = dataset.load_data(by_id["1605"])["heatmap"]

        assert heatmap[_EPITHELIUM, 22, 20] == pytest.approx(1.0)
        assert heatmap[_STROMA, 4, 4] == pytest.approx(1.0)
        # There is no `_OTHER` channel to check: "other"
        # is an ignore class, so the target has exactly the two scored
        # channels and indexing `_OTHER` would be out of range.
        assert heatmap.shape[0] == NB_CLASSES == 2

    def test_points_are_stored_xy_and_padded_with_sentinel(self, tmp_path):
        _make_fixture_parquets(tmp_path)
        dataset = EndonukeDataset(data_dir=tmp_path)

        sample = dataset.load_data(0)

        np.testing.assert_allclose(sample["points_xy"][:1], [[16.0, 16.0]])
        np.testing.assert_array_equal(sample["points_class"][:1], [_OTHER])
        assert (sample["points_xy"][1:] == PAD_VALUE).all()
        assert (sample["points_class"][1:] == PAD_VALUE).all()

    def test_scored_classes_get_a_channel_and_other_gets_none(self, tmp_path):
        """Each scored class owns a channel; "other" renders into none.

        "other" is an ignore class: a class-2 point must contribute NO
        target anywhere, which is what makes it cost the head no
        capacity and the loss no gradient. `gaussian_heatmap`'s
        `0 <= cls < nb_classes` guard is what enforces it, and the
        fixture's "1690" tile carries a lone `other` point precisely so
        this is exercised rather than assumed.
        """
        _make_fixture_parquets(tmp_path)
        dataset = EndonukeDataset(data_dir=tmp_path)

        fired = set()
        other_only_heatmaps = []
        for i in range(len(dataset)):
            sample = dataset.load_data(i)
            heatmap = sample["heatmap"]
            assert heatmap.shape[0] == NB_CLASSES
            fired.update(np.flatnonzero(heatmap.max(axis=(1, 2)) > 0).tolist())

            classes = sample["points_class"][: int(sample["n_points"])]
            if len(classes) and (classes == _OTHER).all():
                other_only_heatmaps.append(heatmap)

        assert fired == {_STROMA, _EPITHELIUM}
        assert len(fired) == NB_CLASSES == 2

        # A tile whose only annotation is "other" is an all-zero target.
        assert other_only_heatmaps, "fixture lost its other-only tile"
        for heatmap in other_only_heatmaps:
            assert heatmap.max() == 0.0

    def test_tile_with_no_points_is_a_valid_empty_sample(self, tmp_path):
        # A tile with zero annotations is a legitimate "no nucleus here"
        # training example, not an error.
        pq.write_table(
            pa.Table.from_pylist(
                [_make_tile_row("1", "21", "train", [])], schema=_SCHEMA
            ),
            tmp_path / "21.parquet",
        )
        dataset = EndonukeDataset(data_dir=tmp_path)

        sample = dataset.load_data(0)

        assert sample["n_points"] == 0
        assert not sample["heatmap"].any()
        assert (sample["points_class"] == PAD_VALUE).all()


class TestConfiguration:
    def test_sigma_is_configurable_and_widens_the_peak(self, tmp_path):
        _make_fixture_parquets(tmp_path)
        narrow = EndonukeDataset(data_dir=tmp_path, gaussian_sigma_px=1.0)
        wide = EndonukeDataset(data_dir=tmp_path, gaussian_sigma_px=5.0)

        # Must be a tile carrying a SCORED point: index 0 ("1690") holds
        # a lone `other` annotation, which renders an
        # all-zero target, so sigma would have nothing to widen there.
        by_id = {
            s["sample_id"]: i for i, s in enumerate(narrow.get_samples_info())
        }
        idx = by_id["1605"]  # epithelium + stroma

        assert wide.load_data(idx)["heatmap"].sum() > (
            narrow.load_data(idx)["heatmap"].sum()
        )

    def test_max_points_is_configurable(self, tmp_path):
        _make_fixture_parquets(tmp_path)
        dataset = EndonukeDataset(data_dir=tmp_path, max_points=8)

        assert dataset.load_data(0)["points_xy"].shape == (8, 2)
