"""
Tests for sepia.storage.hdf5.HDF5FeaturesStorage.
"""

import pickle

import numpy as np
import pytest

from sepia.storage.hdf5 import HDF5FeaturesStorage


@pytest.fixture
def storage(tmp_path):
    """
    Create a temporary HDF5 storage.
    """
    path = tmp_path / "test_features.h5"
    return HDF5FeaturesStorage(path=path, mode="a")


@pytest.fixture
def storage_with_data(storage):
    """
    Create a storage with some sample data.
    """
    sample_ids = ["sample_001", "sample_002", "sample_003"]
    features = np.random.randn(3, 128).astype(np.float32)
    storage.save_batch(sample_ids, [features[0], features[1], features[2]])
    return storage, sample_ids, features


def test_creates_file_on_init(tmp_path):
    """
    Test that HDF5 file is created on initialization.
    """
    path = tmp_path / "new_storage.h5"
    assert not path.exists()

    HDF5FeaturesStorage(path=path, mode="a")

    assert path.exists()


def test_does_not_create_file_in_read_mode(tmp_path):
    """
    Test that file is not created in read mode.
    """
    path = tmp_path / "nonexistent.h5"

    # Should not raise, but file won't be created.
    storage = HDF5FeaturesStorage(path=path, mode="r")

    assert not path.exists()
    assert storage.mode == "r"


def test_global_metadata_initialized(storage):
    """
    Test that global metadata is set on creation.
    """
    metadata = storage.get_metadata()

    assert "created_at" in metadata
    assert "format_version" in metadata


def test_save_batch_creates_datasets(storage):
    """
    Test that save_batch creates HDF5 datasets.
    """
    sample_ids = ["a", "b", "c"]
    features = np.random.randn(3, 64).astype(np.float32)

    storage.save_batch(sample_ids, features)

    assert storage.list_samples() == sample_ids


def test_save_batch_correct_values(storage):
    """
    Test that saved values match input.
    """
    sample_ids = ["sample_1", "sample_2"]
    features = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=np.float32)

    storage.save_batch(sample_ids, features)
    loaded = storage.load_batch(sample_ids)

    np.testing.assert_array_almost_equal(loaded["sample_1"], features[0])
    np.testing.assert_array_almost_equal(loaded["sample_2"], features[1])


def test_save_batch_overwrites_existing(storage):
    """
    Test that save_batch overwrites existing samples.
    """
    sample_ids = ["sample"]
    features_v1 = np.array([[1.0, 2.0]], dtype=np.float32)
    features_v2 = np.array([[3.0, 4.0]], dtype=np.float32)

    storage.save_batch(sample_ids, features_v1)
    storage.save_batch(sample_ids, features_v2)

    loaded = storage.load_batch(sample_ids)
    np.testing.assert_array_almost_equal(loaded["sample"], features_v2[0])


def test_save_batch_mismatched_length_raises(storage):
    """
    Test that mismatched sample_ids and features raises error.
    """
    sample_ids = ["a", "b"]
    features = np.random.randn(3, 64)  # 3 features for 2 IDs.

    with pytest.raises(ValueError, match="must match"):
        storage.save_batch(sample_ids, features)


def test_load_batch_missing_sample_raises(storage_with_data):
    """
    Test that loading missing sample raises KeyError.
    """
    storage, _, _ = storage_with_data

    with pytest.raises(KeyError, match="not found"):
        storage.load_batch(["nonexistent_sample"])


def test_load_batch_partial(storage_with_data):
    """
    Test loading a subset of samples.
    """
    storage, sample_ids, features = storage_with_data

    loaded = storage.load_batch([sample_ids[1]])

    assert len(loaded) == 1
    np.testing.assert_array_almost_equal(loaded[sample_ids[1]], features[1])


def test_list_samples_empty_storage(storage):
    """
    Test list_samples on empty storage.
    """
    assert storage.list_samples() == []


def test_exists_returns_true_for_existing(storage_with_data):
    """
    Test exists returns True for existing sample.
    """
    storage, sample_ids, _ = storage_with_data

    assert storage.exists(sample_ids[0])


def test_exists_returns_false_for_missing(storage_with_data):
    """
    Test exists returns False for missing sample.
    """
    storage, _, _ = storage_with_data

    assert not storage.exists("nonexistent")


def test_load_features_single_sample(storage):
    """
    Test loading a single sample back with its features and metadata.
    """
    features = np.array([1.0, 2.0, 3.0], dtype=np.float32)

    storage.save_batch(["single"], [features])

    assert storage.exists("single")
    loaded = storage.load_features("single")
    np.testing.assert_array_almost_equal(loaded["features"], features)
    assert loaded["metadata"] == {}


def test_load_features_missing_raises(storage):
    """
    Test that loading missing sample raises KeyError.
    """
    with pytest.raises(KeyError, match="not found"):
        storage.load_features("nonexistent")


def test_set_and_get_metadata(storage):
    """
    Test setting and getting global metadata.
    """
    metadata = {"model_name": "resnet50", "feature_dim": 2048}

    storage.set_metadata(metadata)
    loaded = storage.get_metadata()

    assert loaded["model_name"] == "resnet50"
    assert loaded["feature_dim"] == 2048


def test_metadata_persists(tmp_path):
    """
    Test that metadata persists after reopening file.
    """
    path = tmp_path / "persistent.h5"
    storage1 = HDF5FeaturesStorage(path=path)
    storage1.set_metadata({"key": "value"})

    # Reopen storage.
    storage2 = HDF5FeaturesStorage(path=path, mode="r")
    loaded = storage2.get_metadata()

    assert loaded["key"] == "value"


def test_validate_with_data(storage_with_data):
    """
    Test validation of storage with data.
    """
    storage, _, _ = storage_with_data
    assert storage.validate()


def test_statistics_empty_storage(storage):
    """
    Test statistics of empty storage.
    """
    stats = storage.get_statistics()

    assert stats["nb_samples"] == 0
    assert stats["feature_shape"] == ()


def test_statistics_with_data(storage_with_data):
    """
    Test statistics of storage with data.
    """
    storage, sample_ids, features = storage_with_data

    stats = storage.get_statistics()

    assert stats["nb_samples"] == len(sample_ids)
    assert stats["feature_shape"] == (features.shape[1],)
    assert stats["file_size_mb"] > 0
    assert "path" in stats


def test_compression_options(tmp_path):
    """
    Test that compression options are applied.
    """
    path = tmp_path / "compressed.h5"
    storage = HDF5FeaturesStorage(
        path=path,
        compression="gzip",
        compression_opts=9,  # Max compression.
    )

    # Save some data.
    features = np.random.randn(100, 1024).astype(np.float32)
    sample_ids = [f"sample_{i:03d}" for i in range(100)]
    storage.save_batch(sample_ids, features)

    # Verify data integrity.
    loaded = storage.load_batch(sample_ids[:5])
    np.testing.assert_array_almost_equal(loaded["sample_000"], features[0])


@pytest.mark.parametrize(
    "dtype",
    [np.float32, np.float64, np.int32, np.int64],
)
def test_preserves_dtype(storage, dtype):
    """
    Test that data types are preserved.
    """
    features = np.array([[1, 2, 3], [4, 5, 6]], dtype=dtype)

    storage.save_batch(["a", "b"], features)
    loaded = storage.load_batch(["a"])

    assert loaded["a"].dtype == dtype


# ==============================================================================
# Sample ids containing "/" (mihic, her2_ihc_40x)
# ==============================================================================
#
# h5py turns "features/tumor/img_001" into a group per path segment, so the
# top level of `features/` holds "tumor", not the ids. Reading ids off the
# top level would make resume miss every stored sample, and `.shape` read
# off a group would raise in `get_statistics` on any populated cache.

NESTED_IDS = ["tumor/img_001", "tumor/img_002", "stroma/img_003"]


@pytest.fixture
def nested_storage(tmp_path):
    storage = HDF5FeaturesStorage(tmp_path / "nested.h5")
    storage.save_batch(
        NESTED_IDS, [np.full(4, i, dtype=np.float32) for i in range(3)]
    )
    return storage


def test_list_samples_returns_ids_containing_a_slash(nested_storage):
    assert sorted(nested_storage.list_samples()) == sorted(NESTED_IDS)


def test_statistics_of_a_cache_with_nested_ids(nested_storage):
    stats = nested_storage.get_statistics()

    assert stats["nb_samples"] == 3
    assert stats["feature_shape"] == (4,)


def test_validate_a_cache_with_nested_ids(nested_storage):
    """`validate` is the base class's, which reads ids through
    `list_samples`. Walking the top-level keys instead would index a group
    and return False here.
    """
    assert nested_storage.validate()


class TestNonFiniteFeaturesAreRefused:
    """fp16 autocast can overflow to inf (and on to NaN); such a vector must
    be refused, not cached silently.
    """

    @pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
    def test_save_batch_names_the_bad_samples(self, storage, bad):
        good = np.zeros((4, 8), dtype=np.float32)
        broken = good.copy()
        broken[2, 3] = bad

        with pytest.raises(ValueError, match=r"1 sample\(s\): slide_b"):
            storage.save_batch(
                ["slide_a", "slide_b", "slide_c"], [good, broken, good]
            )
        # Nothing of the batch is written.
        assert storage.list_samples() == []

    def test_finite_and_empty_arrays_are_saved(self, storage):
        storage.save_batch(
            ["s0", "empty"],
            [np.ones(8, np.float16), np.empty((0,), np.float32)],
        )
        assert sorted(storage.list_samples()) == ["empty", "s0"]


def test_pickles_with_open_reader(storage_with_data):
    """
    A storage whose reader is open still pickles (spawn DataLoader workers
    receive the dataset by pickle), and the copy reads the same features.
    """
    storage, sample_ids, features = storage_with_data
    storage.list_samples()
    assert storage._reader is not None

    copy = pickle.loads(pickle.dumps(storage))

    assert copy._reader is None
    assert storage._reader is not None and storage._reader.id.valid
    loaded = copy.load_batch(sample_ids)
    for i, sid in enumerate(sample_ids):
        np.testing.assert_array_equal(loaded[sid], features[i])
