import numpy as np
import pandas as pd
import pytest
from PIL import Image

from sepia.datasets.lysto import Lysto256Dataset


def _write_fixture(tmp_path, n_per_split=2):
    rows = []
    idx = 0
    for split in ("train", "val", "test"):
        for i in range(n_per_split):
            image_path = f"{split}_{i}.jpg"
            Image.fromarray(np.full((256, 256, 3), idx, dtype=np.uint8)).save(
                tmp_path / image_path
            )
            rows.append({
                "id": f"{split}_{i}",
                "count": idx,
                "organ": f"colon_{idx}",
                "split": split,
                "image_path": image_path,
            })
            idx += 1

    metadata_path = tmp_path / "metadata.csv"
    pd.DataFrame(rows).to_csv(metadata_path, index=False)
    return metadata_path


class TestLysto256Dataset:
    def test_missing_metadata_raises(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            Lysto256Dataset(
                data_dir=tmp_path, metadata_path=tmp_path / "missing.csv"
            )

    def test_list_samples_returns_label_as_float_count(self, tmp_path):
        metadata_path = _write_fixture(tmp_path)
        dataset = Lysto256Dataset(
            data_dir=tmp_path, metadata_path=metadata_path
        )
        samples = dataset.list_samples()

        assert len(samples) == 6
        for s in samples:
            assert isinstance(s["label"], float)
            assert s["split"] in ("train", "val", "test")

    def test_get_splits_groups_by_split_column(self, tmp_path):
        metadata_path = _write_fixture(tmp_path)
        dataset = Lysto256Dataset(
            data_dir=tmp_path, metadata_path=metadata_path
        )
        dataset.list_samples()
        splits = dataset.get_splits()

        assert set(splits.keys()) == {"train", "val", "test"}
        assert len(splits["train"]) == 2
        assert len(splits["val"]) == 2
        assert len(splits["test"]) == 2

    def test_load_data_returns_image_array(self, tmp_path):
        metadata_path = _write_fixture(tmp_path)
        dataset = Lysto256Dataset(
            data_dir=tmp_path, metadata_path=metadata_path
        )
        dataset.list_samples()

        sample = dataset.load_data(0)
        assert sample["image"].shape == (256, 256, 3)
        assert sample["image"].dtype == np.uint8

    def test_getitem_returns_image_and_label(self, tmp_path):
        metadata_path = _write_fixture(tmp_path)
        dataset = Lysto256Dataset(
            data_dir=tmp_path, metadata_path=metadata_path
        )

        sample = dataset[0]
        assert "image" in sample
        assert "label" in sample
        assert isinstance(sample["label"], float)
