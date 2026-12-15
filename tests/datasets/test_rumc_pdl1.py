import io
import pickle

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from PIL import Image

from sepia.datasets.rumc_nuclei import RumcNucleiDataset
from sepia.datasets.rumc_pdl1 import RumcPdl1Dataset
from sepia.tasks.point_detection import PAD_VALUE

TILE = 32

#: Mirrors the published schema at `wearewaiv/rumc_pdl1` /
#: `wearewaiv/rumc_nuclei`.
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
    pa.field("patient_id", pa.string()),
])


def _make_row(
    patient_id: str,
    tile_idx: int,
    points: list[tuple[float, float, int]],
    usage: str = "train",
) -> dict:
    buf = io.BytesIO()
    Image.fromarray(np.zeros((TILE, TILE, 3), dtype=np.uint8)).save(
        buf, format="JPEG"
    )
    roi_name = f"patient{patient_id}_roi1"
    return {
        "image": {"bytes": buf.getvalue(), "path": ""},
        "points_x": [float(p[0]) for p in points],
        "points_y": [float(p[1]) for p in points],
        "points_class": [int(p[2]) for p in points],
        "sample_id": f"{roi_name}_{tile_idx:05d}",
        "source_id": roi_name,
        "usage": usage,
        "patient_id": patient_id,
    }


@pytest.fixture
def data_dir(tmp_path):
    """Two patients, two tiles each, one of them deliberately empty."""
    pq.write_table(
        pa.Table.from_pylist(
            [
                _make_row("1", 0, [(8.0, 10.0, 0), (20.0, 22.0, 1)]),
                _make_row("1", 1, [(4.0, 4.0, 2)]),
            ],
            schema=_SCHEMA,
        ),
        tmp_path / "1.parquet",
    )
    pq.write_table(
        pa.Table.from_pylist(
            [
                _make_row("2", 0, [], usage="test"),
                _make_row("2", 1, [(16.0, 16.0, 0)], usage="test"),
            ],
            schema=_SCHEMA,
        ),
        tmp_path / "2.parquet",
    )
    return tmp_path


class TestListSamples:
    def test_lists_every_tile_in_deterministic_order(self, data_dir):
        dataset = RumcPdl1Dataset(data_dir=data_dir)

        samples = dataset.get_samples_info()

        assert len(samples) == 4
        assert [s["sample_id"] for s in samples] == [
            "patient1_roi1_00000",
            "patient1_roi1_00001",
            "patient2_roi1_00000",
            "patient2_roi1_00001",
        ]

    def test_carries_metadata_columns_through(self, data_dir):
        dataset = RumcPdl1Dataset(data_dir=data_dir)

        first, last = (
            dataset.get_samples_info()[0],
            dataset.get_samples_info()[-1],
        )

        assert first["patient_id"] == "1"
        assert first["source_id"] == "patient1_roi1"
        assert first["usage"] == "train"
        # No tile-level categorical label exists for a detection task, so
        # `label` mirrors patient_id (DatasetStats does not consume it).
        assert first["label"] == "1"
        assert last["usage"] == "test"

    def test_missing_directory_is_rejected(self, tmp_path):
        with pytest.raises(FileNotFoundError, match="Data directory not found"):
            RumcPdl1Dataset(data_dir=tmp_path / "nope")

    def test_directory_without_parquet_is_rejected(self, tmp_path):
        with pytest.raises(FileNotFoundError, match="No parquet files found"):
            RumcPdl1Dataset(data_dir=tmp_path)


class TestLoadData:
    def test_emits_image_heatmap_and_padded_points(self, data_dir):
        dataset = RumcPdl1Dataset(data_dir=data_dir)

        sample = dataset.load_data(0)

        assert sample["image"].shape == (TILE, TILE, 3)
        assert sample["image"].dtype == np.uint8
        assert sample["heatmap"].shape == (3, TILE, TILE)
        assert sample["heatmap"].dtype == np.float32
        assert sample["points_xy"].shape == (512, 2)
        assert sample["points_class"].shape == (512,)
        assert sample["n_points"] == 2

    def test_heatmap_peaks_sit_on_the_stored_points(self, data_dir):
        dataset = RumcPdl1Dataset(data_dir=data_dir)

        heatmap = dataset.load_data(0)["heatmap"]

        # (8, 10, class 0) and (20, 22, class 1), stored as (x, y).
        assert heatmap[0, 10, 8] == pytest.approx(1.0)
        assert heatmap[1, 22, 20] == pytest.approx(1.0)
        # Channel 2 has no point in this tile.
        assert heatmap[2].max() == 0.0

    def test_points_are_stored_xy_and_padded_with_sentinel(self, data_dir):
        dataset = RumcPdl1Dataset(data_dir=data_dir)

        sample = dataset.load_data(0)

        np.testing.assert_allclose(
            sample["points_xy"][:2], [[8.0, 10.0], [20.0, 22.0]]
        )
        np.testing.assert_array_equal(sample["points_class"][:2], [0, 1])
        assert (sample["points_xy"][2:] == PAD_VALUE).all()
        assert (sample["points_class"][2:] == PAD_VALUE).all()

    def test_tile_with_no_points_is_a_valid_empty_sample(self, data_dir):
        # A tile with zero annotations is a legitimate "no cell here"
        # training example, not an error.
        dataset = RumcPdl1Dataset(data_dir=data_dir)

        sample = dataset.load_data(2)

        assert sample["n_points"] == 0
        assert not sample["heatmap"].any()
        assert (sample["points_class"] == PAD_VALUE).all()

    def test_parquet_cache_keeps_every_patient_read(self, data_dir):
        # A one-entry cache would re-read a whole parquet on every patient
        # switch, which under the iid shuffle is nearly every tile.
        dataset = RumcPdl1Dataset(data_dir=data_dir)

        dataset.load_data(0)
        dataset.load_data(1)  # same patient
        dataset.load_data(2)  # another patient

        assert len(dataset._parquet_cache) == 2

    def test_cache_is_dropped_when_pickled_for_spawn_workers(self, data_dir):
        dataset = RumcPdl1Dataset(data_dir=data_dir)
        dataset.load_data(0)
        assert len(dataset._parquet_cache) == 1

        revived = pickle.loads(pickle.dumps(dataset))

        assert len(revived._parquet_cache) == 0
        # ...and still works after being revived.
        assert revived.load_data(0)["n_points"] == 2


class TestConfiguration:
    def test_sigma_is_configurable_and_widens_the_peak(self, data_dir):
        narrow = RumcPdl1Dataset(data_dir=data_dir, gaussian_sigma_px=1.0)
        wide = RumcPdl1Dataset(data_dir=data_dir, gaussian_sigma_px=5.0)

        assert wide.load_data(0)["heatmap"].sum() > (
            narrow.load_data(0)["heatmap"].sum()
        )

    def test_max_points_is_configurable(self, data_dir):
        dataset = RumcPdl1Dataset(data_dir=data_dir, max_points=8)

        assert dataset.load_data(0)["points_xy"].shape == (8, 2)

    def test_nb_classes_sets_the_channel_count(self, data_dir):
        dataset = RumcPdl1Dataset(data_dir=data_dir, nb_classes=5)

        assert dataset.load_data(0)["heatmap"].shape == (5, TILE, TILE)


class TestRumcNucleiDataset:
    def test_renders_a_single_channel_heatmap(self, data_dir):
        dataset = RumcNucleiDataset(data_dir=data_dir)

        sample = dataset.load_data(0)

        assert sample["heatmap"].shape == (1, TILE, TILE)
        # The fixture's class-1 point is out of range for a 1-class
        # dataset and is skipped rather than crashing; class 0 renders.
        assert sample["heatmap"][0, 10, 8] == pytest.approx(1.0)
