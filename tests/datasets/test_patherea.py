import io

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from PIL import Image

from leaderboard.datasets.patherea.generate_patherea import _PARQUET_SCHEMA
from sepia.datasets.patherea import (
    MAX_POINTS,
    NB_CLASSES,
    PathereaDataset,
)
from sepia.tasks.point_detection import PAD_VALUE

TILE = 32


def _make_row(
    subset: str,
    case_id: str,
    patch: int,
    points: list[tuple[float, float, int]],
    usage: str = "train",
    fold: int = 2,
) -> dict:
    buf = io.BytesIO()
    Image.fromarray(np.zeros((TILE, TILE, 3), dtype=np.uint8)).save(
        buf, format="PNG"
    )
    stem = f"{case_id}_region_0_patch_{patch}_O"
    return {
        "image": {"bytes": buf.getvalue(), "path": f"{stem}.png"},
        "points_x": [float(p[0]) for p in points],
        "points_y": [float(p[1]) for p in points],
        "points_class": [int(p[2]) for p in points],
        "points_class_fine": [int(p[2]) for p in points],
        "p2_points_x": [],
        "p2_points_y": [],
        "p2_points_class": [],
        "has_p2": False,
        "sample_id": f"{subset}__{stem}",
        "source_id": f"{subset}_{case_id}",
        "subset": subset,
        "case_id": case_id,
        "region": 0,
        "patch": patch,
        "image_name": stem,
        "official_test_fold": fold,
        "usage": usage,
        "annotator": "P1" if subset == "Breast" else "single",
    }


@pytest.fixture
def data_dir(tmp_path):
    """Two cases from two subsets, two patches each, one of them empty."""
    pq.write_table(
        pa.Table.from_pylist(
            [
                _make_row("Breast", "case_0002", 0, [], usage="test", fold=1),
                _make_row(
                    "Breast",
                    "case_0002",
                    1,
                    [(4.0, 5.0, 0), (20.0, 21.0, 2)],
                    usage="test",
                    fold=1,
                ),
            ],
            schema=_PARQUET_SCHEMA,
        ),
        tmp_path / "Breast_case_0002.parquet",
    )
    pq.write_table(
        pa.Table.from_pylist(
            [
                _make_row("LNET", "case_0001", 0, [(10.0, 10.0, 1)]),
                _make_row(
                    "LNET", "case_0001", 1, [(3.0, 3.0, 0), (9.0, 9.0, 1)]
                ),
            ],
            schema=_PARQUET_SCHEMA,
        ),
        tmp_path / "LNET_case_0001.parquet",
    )
    return tmp_path


def test_list_samples_reads_metadata_in_file_then_row_order(data_dir):
    ds = PathereaDataset(data_dir)
    samples = ds.list_samples()
    assert [s["sample_id"] for s in samples] == [
        "Breast__case_0002_region_0_patch_0_O",
        "Breast__case_0002_region_0_patch_1_O",
        "LNET__case_0001_region_0_patch_0_O",
        "LNET__case_0001_region_0_patch_1_O",
    ]
    assert [s["usage"] for s in samples] == ["test", "test", "train", "train"]
    assert [s["subset"] for s in samples] == [
        "Breast",
        "Breast",
        "LNET",
        "LNET",
    ]
    assert samples[0]["label"] == "Breast_case_0002"
    assert samples[0]["official_test_fold"] == 1


def test_load_data_renders_heatmap_and_pads_points(data_dir):
    ds = PathereaDataset(data_dir)
    out = ds.load_data(1)
    assert out["image"].shape == (TILE, TILE, 3)
    assert out["heatmap"].shape == (NB_CLASSES, TILE, TILE)
    assert out["heatmap"].dtype == np.float32
    assert out["points_xy"].shape == (MAX_POINTS, 2)
    assert out["points_class"].shape == (MAX_POINTS,)
    assert out["n_points"] == 2
    np.testing.assert_allclose(out["points_xy"][:2], [[4.0, 5.0], [20.0, 21.0]])
    assert list(out["points_class"][:2]) == [0, 2]
    assert (out["points_xy"][2:] == PAD_VALUE).all()
    # The peak of each class channel sits at its point.
    assert out["heatmap"][0].argmax() == 5 * TILE + 4
    assert out["heatmap"][2].argmax() == 21 * TILE + 20
    assert out["heatmap"][1].max() == 0.0


def test_empty_patch_yields_zero_target(data_dir):
    ds = PathereaDataset(data_dir)
    out = ds.load_data(0)
    assert out["n_points"] == 0
    assert out["heatmap"].max() == 0.0
    assert (out["points_class"] == PAD_VALUE).all()


def test_missing_directory_or_parquets_raise(tmp_path):
    with pytest.raises(FileNotFoundError):
        PathereaDataset(tmp_path / "nope")
    with pytest.raises(FileNotFoundError):
        PathereaDataset(tmp_path)
