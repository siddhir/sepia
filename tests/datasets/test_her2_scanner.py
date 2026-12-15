import pyarrow.parquet as pq
import pytest

from leaderboard.datasets.her2_scanner.generate_her2_scanner import (
    step_generate_fake_data,
)
from sepia.datasets.her2_scanner import Her2ScannerDataset


@pytest.fixture
def data_dir(tmp_path):
    step_generate_fake_data(tmp_path, nb_slides=4, tiles_per_slide=3)
    return tmp_path


@pytest.mark.parametrize("cohort", ["scan1", "scan2"])
def test_one_bag_per_slide_from_its_cohort(data_dir, cohort):
    dataset = Her2ScannerDataset(data_dir, cohort=cohort)
    samples = dataset.list_samples()
    assert [s["label"] for s in samples] == ["0", "1", "2", "3"]
    table = pq.read_table(data_dir / "a0000001.parquet")
    assert table.num_rows == 6
    assert dataset.get_tile_count(0) == 3
    assert len(dataset.get_tile_dataset(0)) == 3
    assert dataset.load_data(0)["slide"].shape == (3, 224, 224, 3)


def test_draws_pick_the_same_tiles_under_either_scanner(data_dir):
    kw = {"tiles_per_slide": 2, "draws": 3}
    a = Her2ScannerDataset(data_dir, cohort="scan1", **kw)
    b = Her2ScannerDataset(data_dir, cohort="scan2", **kw)
    ids = [s["sample_id"] for s in a.list_samples()]
    b.list_samples()
    assert (
        ids[:3] == ["a0000001_d0", "a0000001_d1", "a0000001_d2"]
        and len(ids) == 12
    )
    tile_ids = pq.read_table(data_dir / "a0000001.parquet")[
        "tile_id"
    ].to_numpy()
    for idx in range(3):
        (stem_a, rows_a), (stem_b, rows_b) = (
            a.cache_rows(idx),
            b.cache_rows(idx),
        )
        assert stem_a == stem_b == "a0000001" and len(rows_a) == 2
        assert (tile_ids[rows_a] == tile_ids[rows_b]).all()
        assert rows_b.min() >= 3  # scan2 rows follow scan1's
    assert a.get_tile_count(0) == 2 and len(a.get_tile_dataset(0)) == 2
    # A slide with no more tiles than asked keeps all of them.
    full = Her2ScannerDataset(data_dir, cohort="scan1", tiles_per_slide=3)
    full.list_samples()
    assert full.cache_rows(0)[1].tolist() == [0, 1, 2]
