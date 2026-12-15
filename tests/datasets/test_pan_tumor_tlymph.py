import io

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from PIL import Image

from sepia.datasets.pan_tumor_tlymph import (
    MAX_POINTS,
    PanTumorTlymphDataset,
)
from sepia.tasks.point_detection import PAD_VALUE

TILE = 32

#: Mirrors the published schema at `wearewaiv/pan_tumor_tlymph`: points,
#: not a single-pixel instance_map/class_map pair.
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
    pa.field("indication", pa.string()),
    pa.field("usage", pa.string()),
    pa.field("annotation_source", pa.string()),
])


def _make_row(
    source_id: str,
    tile_idx: int,
    points: list[tuple[float, float, int]],
    usage: str = "train",
    annotation_source: str = "single",
) -> dict:
    buf = io.BytesIO()
    Image.fromarray(np.zeros((TILE, TILE, 3), dtype=np.uint8)).save(
        buf, format="JPEG"
    )
    return {
        "image": {"bytes": buf.getvalue(), "path": ""},
        "points_x": [float(p[0]) for p in points],
        "points_y": [float(p[1]) for p in points],
        "points_class": [int(p[2]) for p in points],
        "sample_id": f"{source_id}_{tile_idx:05d}_00000",
        "source_id": source_id,
        "indication": source_id.rsplit("_", 1)[0],
        "usage": usage,
        "annotation_source": annotation_source,
    }


@pytest.fixture
def data_dir(tmp_path):
    """
    Two source ROIs, two tiles each, one of them deliberately empty.

    `GC_02` stands in for a consensus-annotated test ROI, `HNSCC_01` for a
    single-annotator train ROI -- the real split axis in miniature.
    """
    pq.write_table(
        pa.Table.from_pylist(
            [
                _make_row(
                    "GC_02", 0, [], usage="test", annotation_source="consensus"
                ),
                _make_row(
                    "GC_02",
                    1,
                    [(16.0, 16.0, 0)],
                    usage="test",
                    annotation_source="consensus",
                ),
            ],
            schema=_SCHEMA,
        ),
        tmp_path / "GC_02.parquet",
    )
    pq.write_table(
        pa.Table.from_pylist(
            [
                _make_row("HNSCC_01", 0, [(8.0, 10.0, 0), (20.0, 22.0, 1)]),
                _make_row("HNSCC_01", 1, [(4.0, 4.0, 2)]),
            ],
            schema=_SCHEMA,
        ),
        tmp_path / "HNSCC_01.parquet",
    )
    return tmp_path


class TestListSamples:
    def test_lists_every_tile_in_deterministic_order(self, data_dir):
        dataset = PanTumorTlymphDataset(data_dir=data_dir)

        samples = dataset.get_samples_info()

        # Alphabetical by parquet filename, storage order within a file.
        assert len(samples) == 4
        assert [s["sample_id"] for s in samples] == [
            "GC_02_00000_00000",
            "GC_02_00001_00000",
            "HNSCC_01_00000_00000",
            "HNSCC_01_00001_00000",
        ]

    def test_carries_provenance_and_indication_through(self, data_dir):
        dataset = PanTumorTlymphDataset(data_dir=data_dir)

        first, last = (
            dataset.get_samples_info()[0],
            dataset.get_samples_info()[-1],
        )

        # The consensus/single distinction is the split axis and must
        # survive to the sample dict, so the 20 consensus ROIs can be
        # analysed separately.
        assert first["annotation_source"] == "consensus"
        assert first["usage"] == "test"
        assert first["indication"] == "GC"
        assert last["annotation_source"] == "single"
        assert last["usage"] == "train"
        assert last["indication"] == "HNSCC"
        # No tile-level categorical label exists for a detection task, so
        # `label` mirrors source_id (DatasetStats does not consume it).
        assert last["label"] == "HNSCC_01"

    def test_missing_directory_is_rejected(self, tmp_path):
        with pytest.raises(FileNotFoundError, match="Data directory not found"):
            PanTumorTlymphDataset(data_dir=tmp_path / "nope")

    def test_directory_without_parquet_is_rejected(self, tmp_path):
        with pytest.raises(FileNotFoundError, match="No parquet files found"):
            PanTumorTlymphDataset(data_dir=tmp_path)


class TestLoadData:
    def test_emits_image_heatmap_and_padded_points(self, data_dir):
        dataset = PanTumorTlymphDataset(data_dir=data_dir)

        sample = dataset.load_data(2)

        assert sample["image"].shape == (TILE, TILE, 3)
        assert sample["image"].dtype == np.uint8
        # Three channels: cd3_immune_cell / tumor_cell / other_cell.
        assert sample["heatmap"].shape == (3, TILE, TILE)
        assert sample["heatmap"].dtype == np.float32
        assert sample["points_xy"].shape == (MAX_POINTS, 2)
        assert sample["points_class"].shape == (MAX_POINTS,)
        assert sample["n_points"] == 2

    def test_heatmap_peaks_sit_on_the_stored_points(self, data_dir):
        dataset = PanTumorTlymphDataset(data_dir=data_dir)

        heatmap = dataset.load_data(2)["heatmap"]

        # (8, 10, class 0) and (20, 22, class 1), stored as (x, y).
        assert heatmap[0, 10, 8] == pytest.approx(1.0)
        assert heatmap[1, 22, 20] == pytest.approx(1.0)
        # Channel 2 has no point in this tile.
        assert heatmap[2].max() == 0.0

    def test_points_are_stored_xy_and_padded_with_sentinel(self, data_dir):
        dataset = PanTumorTlymphDataset(data_dir=data_dir)

        sample = dataset.load_data(2)

        np.testing.assert_allclose(
            sample["points_xy"][:2], [[8.0, 10.0], [20.0, 22.0]]
        )
        np.testing.assert_array_equal(sample["points_class"][:2], [0, 1])
        assert (sample["points_xy"][2:] == PAD_VALUE).all()
        assert (sample["points_class"][2:] == PAD_VALUE).all()

    def test_tile_with_no_points_is_a_valid_empty_sample(self, data_dir):
        # 5 of the real 5,888 tiles are empty; a tile with zero
        # annotations is a legitimate "no cell here" example, not an error.
        dataset = PanTumorTlymphDataset(data_dir=data_dir)

        sample = dataset.load_data(0)

        assert sample["n_points"] == 0
        assert not sample["heatmap"].any()
        assert (sample["points_class"] == PAD_VALUE).all()

    def test_all_three_classes_survive_to_their_own_channel(self, data_dir):
        # `Tumor cell` and `Other cell` keep separate channels rather than
        # merging into one "negative" class: classes 1 and 2 must be
        # distinguishable.
        dataset = PanTumorTlymphDataset(data_dir=data_dir)

        other_only = dataset.load_data(3)

        assert other_only["heatmap"][2, 4, 4] == pytest.approx(1.0)
        assert other_only["heatmap"][0].max() == 0.0
        assert other_only["heatmap"][1].max() == 0.0


class TestConfiguration:
    def test_sigma_is_configurable_and_widens_the_peak(self, data_dir):
        narrow = PanTumorTlymphDataset(data_dir=data_dir, gaussian_sigma_px=1.0)
        wide = PanTumorTlymphDataset(data_dir=data_dir, gaussian_sigma_px=6.0)

        narrow_map = narrow.load_data(2)["heatmap"][0]
        wide_map = wide.load_data(2)["heatmap"][0]

        assert (wide_map > 0.1).sum() > (narrow_map > 0.1).sum()

    def test_nb_classes_sets_the_channel_count(self, data_dir):
        dataset = PanTumorTlymphDataset(data_dir=data_dir, nb_classes=1)

        assert dataset.load_data(2)["heatmap"].shape[0] == 1

    def test_max_points_sets_the_padded_width(self, data_dir):
        dataset = PanTumorTlymphDataset(data_dir=data_dir, max_points=8)

        assert dataset.load_data(2)["points_xy"].shape == (8, 2)
