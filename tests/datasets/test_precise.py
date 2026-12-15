"""PreciseDataset: raw 0-7 masks merged to 4 classes at load time."""

import io
import json

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from PIL import Image

from leaderboard.datasets.precise_256_20X.generate_precise_256_20x import (
    _PARQUET_SCHEMA,
    generate_precise_256_20x,
)
from sepia.datasets.precise import (
    DEFAULT_CLASS_MAP,
    RAW_LABELS,
    PreciseDataset,
    build_label_lut,
)
from sepia.utils import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
MANIFEST = REPO_ROOT / "data" / "in" / "precise_256_20X" / "splits.json"


def _png(array: np.ndarray) -> bytes:
    buffer = io.BytesIO()
    Image.fromarray(array).save(buffer, format="PNG")
    return buffer.getvalue()


def _write_patient(path, patient, masks, sample_ids=None):
    slide = f"{patient}_ses-01"
    if sample_ids is None:
        sample_ids = [f"{slide}_{i:06d}_000000" for i in range(len(masks))]
    rows = []
    for i, mask in enumerate(masks):
        rows.append({
            "image": {
                "bytes": _png(np.zeros((*mask.shape, 3), np.uint8)),
                "path": "",
            },
            "mask": {"bytes": _png(mask), "path": ""},
            "sample_id": sample_ids[i],
            "patient_id": patient,
            "slide_id": slide,
            "scanner": "Pannoramic_250",
            "slide_diagnosis": "Malignant",
            "tile_x": i,
            "tile_y": 0,
            **{f"px_{k}": int((mask == k).sum()) for k in range(8)},
        })
    pq.write_table(
        pa.Table.from_pylist(rows, schema=_PARQUET_SCHEMA),
        path / f"{patient}.parquet",
    )


def _loaded(data_dir, **kwargs) -> PreciseDataset:
    dataset = PreciseDataset(data_dir, **kwargs)
    dataset._ensure_samples_loaded()
    return dataset


def test_load_data_merges_raw_labels(tmp_path):
    raw = np.arange(8, dtype=np.uint8).repeat(2).reshape(4, 4)
    _write_patient(tmp_path, "sub-01", [raw])
    sample = _loaded(tmp_path).load_data(0)
    expected = build_label_lut(DEFAULT_CLASS_MAP)[raw]
    np.testing.assert_array_equal(sample["mask"], expected)
    assert set(np.unique(sample["mask"]).tolist()) == {0, 1, 2, 3}
    assert sample["image"].shape == (4, 4, 3)


def test_class_map_from_yaml_string_keys(tmp_path):
    raw = np.full((4, 4), 7, dtype=np.uint8)
    _write_patient(tmp_path, "sub-01", [raw])
    identity = {str(k): k for k in RAW_LABELS}
    sample = _loaded(tmp_path, class_map=identity).load_data(0)
    assert (sample["mask"] == 7).all()


def test_mask_value_outside_labels_is_refused(tmp_path):
    raw = np.full((4, 4), 9, dtype=np.uint8)
    _write_patient(tmp_path, "sub-01", [raw])
    with pytest.raises(ValueError, match=r"outside the PRECISE labels"):
        _loaded(tmp_path).load_data(0)


@pytest.mark.parametrize(
    "class_map, message",
    [
        ({k: v for k, v in DEFAULT_CLASS_MAP.items() if k != 3}, "unmapped"),
        ({**DEFAULT_CLASS_MAP, 9: 0}, "unknown raw labels"),
        ({**DEFAULT_CLASS_MAP, 0: 1}, "background"),
        ({**DEFAULT_CLASS_MAP, 7: 5}, "contiguous"),
    ],
)
def test_bad_class_map_is_refused(class_map, message):
    with pytest.raises(ValueError, match=message):
        build_label_lut(class_map)


def test_fake_generator_output_loads(tmp_path):
    generate_precise_256_20x({
        "use_fake": True,
        "dataset": {"data_dir": str(tmp_path)},
    })
    dataset = _loaded(tmp_path)
    assert len(dataset._tile_refs) == 50
    sample = dataset.load_data(0)
    assert sample["mask"].max() <= 3


def test_real_mode_without_data_names_the_download_command(tmp_path):
    with pytest.raises(FileNotFoundError, match="download-hf"):
        generate_precise_256_20x({
            "use_fake": False,
            "dataset": {"data_dir": str(tmp_path)},
        })


def test_manifest_is_one_patient_disjoint_split():
    # One train/val/test split, not k-fold.
    manifest = json.loads(MANIFEST.read_text())
    splits = manifest["splits"]
    assert "k_folds" not in manifest

    def patients(ids):
        return {i.split("_ses-")[0] for i in ids}

    by_split = {k: patients(splits[k]) for k in ("train", "val", "test")}
    assert by_split["test"] == {
        "sub-02",
        "sub-10",
        "sub-12",
        "sub-20",
        "sub-24",
    }
    assert by_split["val"] == {"sub-01", "sub-04", "sub-07", "sub-13", "sub-25"}
    assert [len(by_split[k]) for k in ("train", "val", "test")] == [15, 5, 5]
    assert not by_split["train"] & by_split["val"]
    assert not (by_split["train"] | by_split["val"]) & by_split["test"]
    for k, ids in by_split.items():
        assert sorted(ids) == splits[f"{k}_patients"]
    assert sum(len(splits[k]) for k in ("train", "val", "test")) == 11_565
