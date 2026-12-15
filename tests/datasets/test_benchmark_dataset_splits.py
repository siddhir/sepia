"""Split handling in the benchmark dataset wrappers.

- `KFoldBenchmarkDataset` checks each fold against the fixed test set, not
  only inside each fold and inside the fixed splits: that overlap is the
  one that puts test samples into training.
- Its fixed-split views go through the same split transform as its folds,
  so a smoke run that subsamples the folds also subsamples the test set.
- `SplitBenchmarkDataset.active_dataset` unions only the split lists of
  the manifest, not cish's `*_patients` lists of patient ids, which are
  not sample ids and raise on lookup.
"""

import numpy as np
import pytest

from sepia.datasets.base import BaseDataset
from sepia.datasets.benchmark import (
    KFoldBenchmarkDataset,
    SplitBenchmarkDataset,
)
from sepia.splits.transform import SubsampleSplitUniform


class _Tiles(BaseDataset):
    def list_samples(self) -> list[dict]:
        return [{"sample_id": f"s{i}"} for i in range(10)]

    def load_data(self, idx: int) -> dict:
        return {"image": np.zeros((2, 2, 3), np.uint8)}


FOLDS = [
    {"fold_idx": 0, "train": ["s0", "s1", "s2"], "val": ["s3"]},
    {"fold_idx": 1, "train": ["s0", "s3", "s2"], "val": ["s1"]},
]
TEST = ["s6", "s7", "s8", "s9"]


def test_a_fold_overlapping_the_fixed_test_set_is_refused():
    folds = [dict(FOLDS[0]), dict(FOLDS[1], train=["s0", "s3", "s6"])]

    with pytest.raises(ValueError, match="s6"):
        KFoldBenchmarkDataset(
            dataset=_Tiles(), folds=folds, splits={"test": TEST}
        )


def test_fixed_split_views_follow_the_split_transform():
    transform = SubsampleSplitUniform(
        max_samples={"train": 2, "val": 1, "test": 2}, seed=0
    )

    dataset = KFoldBenchmarkDataset(
        dataset=_Tiles(),
        folds=FOLDS,
        splits={"test": TEST},
        transform=transform,
    )

    assert len(dataset.get_split("test")) == 2


def test_active_dataset_ignores_non_split_lists():
    dataset = SplitBenchmarkDataset(
        dataset=_Tiles(),
        splits={
            "train": ["s0", "s1"],
            "val": ["s2"],
            "test": ["s3"],
            "train_patients": ["patient_a"],
            "test_patients": ["patient_b"],
        },
    )

    assert sorted(dataset.active_dataset.sample_ids) == ["s0", "s1", "s2", "s3"]
