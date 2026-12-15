"""
Tests for dataset protocols and contract enforcement.
"""

import pytest

from sepia.datasets.base import BaseDataset
from sepia.transforms.base import TaskTransform

# ------------------------------------------------------------------------------
# Minimal concrete implementation for testing.
# ------------------------------------------------------------------------------


class MinimalDataset(BaseDataset):
    """
    Minimal concrete dataset for protocol tests.
    """

    def __init__(self, samples: list[dict]):
        self._raw_samples = samples
        super().__init__()

    def list_samples(self) -> list[dict]:
        return self._raw_samples


# ------------------------------------------------------------------------------
# BaseDataset contract tests.
# ------------------------------------------------------------------------------


class TestBaseDatasetContract:
    """
    Test the contract enforced by BaseDataset.
    """

    @pytest.fixture
    def dataset(self):
        samples = [
            {"sample_id": "s0", "label": "A"},
            {"sample_id": "s1", "label": "B"},
            {"sample_id": "s2", "label": "A"},
            {"sample_id": "s3", "label": "C"},
        ]
        return MinimalDataset(samples)

    def test_len(self, dataset):
        assert len(dataset) == 4

    def test_getitem_returns_sample_id(self, dataset):
        sample = dataset[0]
        assert sample["sample_id"] == "s0"

    def test_getitem_returns_metadata(self, dataset):
        sample = dataset[1]
        assert sample["label"] == "B"

    def test_get_samples_info(self, dataset):
        info = dataset.get_samples_info()
        assert len(info) == 4
        assert info[0]["sample_id"] == "s0"

    def test_get_index_from_id(self, dataset):
        assert dataset.get_index_from_id("s2") == 2

    def test_get_index_from_id_unknown(self, dataset):
        with pytest.raises(KeyError):
            dataset.get_index_from_id("unknown")

    def test_get_id_from_index(self, dataset):
        assert dataset.get_id_from_index(3) == "s3"

    def test_get_id_from_index_out_of_range(self, dataset):
        with pytest.raises(IndexError):
            dataset.get_id_from_index(10)


# ------------------------------------------------------------------------------
# View contract tests.
# ------------------------------------------------------------------------------


class TestViewContract:
    """
    Test the contract enforced by dataset views.
    """

    @pytest.fixture
    def dataset(self):
        samples = [
            {"sample_id": "s0", "label": "A"},
            {"sample_id": "s1", "label": "B"},
            {"sample_id": "s2", "label": "C"},
            {"sample_id": "s3", "label": "D"},
        ]
        return MinimalDataset(samples)

    def test_view_from_indices(self, dataset):
        view = dataset.view(indices=[1, 3])
        assert len(view) == 2
        assert view.sample_ids == ["s1", "s3"]

    def test_view_from_sample_ids(self, dataset):
        view = dataset.view(sample_ids=["s0", "s2"])
        assert len(view) == 2
        assert view.indices == [0, 2]

    def test_view_getitem_delegates_to_parent(self, dataset):
        view = dataset.view(indices=[2])
        sample = view[0]
        assert sample["sample_id"] == "s2"
        assert sample["label"] == "C"

    def test_view_getitem_out_of_range(self, dataset):
        view = dataset.view(indices=[0])
        with pytest.raises(IndexError):
            view[5]

    def test_view_get_samples_info(self, dataset):
        view = dataset.view(indices=[1, 2])
        info = view.get_samples_info()
        assert len(info) == 2
        assert info[0]["sample_id"] == "s1"
        assert info[1]["sample_id"] == "s2"

    def test_view_with_both_indices_and_ids_valid(self, dataset):
        view = dataset.view(
            indices=[0, 3],
            sample_ids=["s0", "s3"],
            validate=True,
        )
        assert len(view) == 2

    def test_view_with_mismatched_indices_and_ids(self, dataset):
        with pytest.raises(ValueError, match="Mismatch"):
            dataset.view(
                indices=[0, 1],
                sample_ids=["s0", "s3"],
                validate=True,
            )

    def test_view_full_dataset(self, dataset):
        view = dataset.view()
        assert len(view) == len(dataset)


# ------------------------------------------------------------------------------
# Transform contract tests.
# ------------------------------------------------------------------------------


def dummy_transform(image, mask):
    return image, mask


class TestTransformContract:
    """
    Test the transform management contract.
    """

    @pytest.fixture
    def dataset(self):
        samples = [{"sample_id": "s0", "label": "A"}]
        return MinimalDataset(samples)

    def test_set_initial_transform(self, dataset):
        dataset.set_initial_transform(dummy_transform)
        assert dataset.initial_transform is dummy_transform

    def test_suppress_model_transform(self, dataset):
        dataset.model_transform = dummy_transform
        dataset.suppress_model_transform()
        assert dataset.model_transform is None

    def test_set_augmentations_transform(self, dataset):
        transform = TaskTransform()
        dataset.set_augmentations_transform(transform)
        assert dataset.get_augmentations_transform() is transform

    def test_set_final_transform_task_always_wins(self, dataset):
        first = TaskTransform()
        second = TaskTransform()
        dataset.set_final_transform(first)
        dataset.set_final_transform(second)
        # Task always wins — final_transform is task-owned.
        assert dataset.get_final_transform() is second
