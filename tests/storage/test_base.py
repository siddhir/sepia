"""
Tests for sepia.storage.base.FeaturesStorage abstract class.

Tests the default implementations of utility methods.
"""

import numpy as np
import pytest

from sepia.storage.base import FeaturesStorage


class MinimalStorage(FeaturesStorage):
    """
    Minimal implementation of FeaturesStorage for testing.

    Only implements the 4 required abstract methods.
    """

    def __init__(self):
        self._data: dict[str, np.ndarray] = {}

    def save_batch(self, sample_ids: list[str], features: np.ndarray) -> None:
        for i, sample_id in enumerate(sample_ids):
            self._data[sample_id] = features[i].copy()

    def load_batch(self, sample_ids: list[str]) -> dict[str, np.ndarray]:
        result = {}
        for sample_id in sample_ids:
            if sample_id not in self._data:
                raise KeyError(f"Sample {sample_id} not found.")
            result[sample_id] = self._data[sample_id]
        return result

    def list_samples(self) -> list[str]:
        return list(self._data.keys())

    def exists(self, sample_id: str) -> bool:
        return sample_id in self._data


@pytest.fixture
def minimal_storage():
    """
    Create an empty minimal storage.
    """
    return MinimalStorage()


@pytest.fixture
def storage_with_data():
    """
    Create a minimal storage with some data.
    """
    storage = MinimalStorage()
    features = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]], dtype=np.float32)
    storage.save_batch(["a", "b", "c"], features)
    return storage, features


def test_load_features_delegates_to_load_batch(storage_with_data):
    """
    Test that load_features uses load_batch internally.
    """
    storage, features = storage_with_data

    loaded = storage.load_features("a")

    assert "features" in loaded
    assert "metadata" in loaded
    np.testing.assert_array_almost_equal(loaded["features"], features[0])


def test_load_features_returns_empty_metadata(storage_with_data):
    """
    Test that default implementation returns empty metadata.
    """
    storage, _ = storage_with_data

    loaded = storage.load_features("b")

    assert loaded["metadata"] == {}


def test_load_features_missing_raises(minimal_storage):
    """
    Test that loading missing sample propagates KeyError.
    """
    with pytest.raises(KeyError):
        minimal_storage.load_features("nonexistent")


def test_set_metadata_is_noop(minimal_storage):
    """Test that default implementation is a no-op."""
    # Should not raise.
    minimal_storage.set_metadata({"key": "value"})

    # Metadata is not stored in default implementation.
    assert minimal_storage.get_metadata() == {}


def test_validate_empty_storage(minimal_storage):
    """
    Test validation of empty storage returns True.
    """
    assert minimal_storage.validate()


def test_validate_with_data(storage_with_data):
    """
    Test validation with data returns True.
    """
    storage, _ = storage_with_data

    assert storage.validate()


def test_validate_returns_false_on_load_error():
    """
    Test validation returns False when loading fails.
    """

    class BrokenStorage(MinimalStorage):
        def load_batch(self, sample_ids):
            raise RuntimeError("Simulated error")

    storage = BrokenStorage()
    storage._data["sample"] = np.array([1.0])

    assert not storage.validate()


def test_statistics_with_data(storage_with_data):
    """
    Test statistics with data.
    """
    storage, _ = storage_with_data

    stats = storage.get_statistics()

    assert stats == {"nb_samples": 3}
