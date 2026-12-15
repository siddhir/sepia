"""Tests for KFoldBenchmarkDataset.active_dataset."""

from dataclasses import dataclass

from sepia.datasets.benchmark import KFoldBenchmarkDataset


@dataclass
class _FakeDatasetView:
    sample_ids: list[str]


class _FakeDataset:
    """Minimal stub satisfying the (runtime-checkable) BenchmarkDataset
    protocol -- ViewableDataset + TransformableDataset. Only
    `get_index_from_id`/`view` are actually exercised by active_dataset;
    the rest are stubs so isinstance() passes.
    """

    def __init__(self, sample_ids: list[str]):
        self._ids = sample_ids
        self._index = {sid: i for i, sid in enumerate(sample_ids)}

    # -- ViewableDataset --
    def get_samples_info(self):
        return [{"sample_id": sid} for sid in self._ids]

    def get_index_from_id(self, sample_id: str) -> int:
        return self._index[sample_id]

    def get_id_from_index(self, idx: int) -> str:
        return self._ids[idx]

    def view(self, indices=None, sample_ids=None, validate=True):
        return _FakeDatasetView(sample_ids)

    def __len__(self) -> int:
        return len(self._ids)

    def __getitem__(self, idx: int) -> dict:
        return {"sample_id": self._ids[idx]}

    # -- TransformableDataset --
    def get_augmentations_transform(self):
        return None

    def get_final_transform(self):
        return None

    def set_initial_transform(self, *_):
        pass

    def suppress_model_transform(self):
        pass

    def set_augmentations_transform(self, *_):
        pass

    def set_final_transform(self, *_):
        pass


class TestActiveDataset:
    def test_ignores_scalar_metadata_keys(self):
        # fold dicts carry fold_idx/repeat_idx (int) alongside train/val
        # (list[str]) -- active_dataset must not choke on the int values.
        folds = [
            {
                "fold_idx": 0,
                "repeat_idx": 0,
                "train": ["a", "b"],
                "val": ["c"],
            },
            {
                "fold_idx": 1,
                "repeat_idx": 0,
                "train": ["a", "c"],
                "val": ["b"],
            },
        ]
        dataset = KFoldBenchmarkDataset(
            dataset=_FakeDataset(["a", "b", "c", "d"]),
            folds=folds,
        )

        active = dataset.active_dataset

        assert active.sample_ids == ["a", "b", "c"]

    def test_includes_fixed_splits_samples(self):
        folds = [
            {"fold_idx": 0, "train": ["a", "b"], "val": ["c"]},
        ]
        dataset = KFoldBenchmarkDataset(
            dataset=_FakeDataset(["a", "b", "c", "d"]),
            folds=folds,
            splits={"train": ["a", "b", "c"], "test": ["d"]},
        )

        active = dataset.active_dataset

        assert active.sample_ids == ["a", "b", "c", "d"]

    def test_ignores_patient_id_metadata_keys(self):
        # patient-aware folds also carry train_patients/val_patients
        # (list[str], but not sample_ids) -- must not leak into the result.
        folds = [
            {
                "fold_idx": 0,
                "train": ["a"],
                "val": ["b"],
                "train_patients": ["p1"],
                "val_patients": ["p2"],
            },
        ]
        dataset = KFoldBenchmarkDataset(
            dataset=_FakeDataset(["a", "b"]),
            folds=folds,
        )

        active = dataset.active_dataset

        assert active.sample_ids == ["a", "b"]
