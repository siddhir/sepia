"""Tests for CrossDatasetBenchmarkDataset and AllSamplesTestProvider."""

from sepia.datasets.benchmark import (
    CrossDatasetBenchmarkDataset,
    SplitBenchmarkDataset,
)
from sepia.splits.provider import AllSamplesTestProvider

# ---------------------------------------------------------------------------
# Minimal stubs
# ---------------------------------------------------------------------------


class _FakeDatasetView:
    def __init__(self, name: str):
        self.name = name

    def get_samples_info(self):
        return [{"sample_id": self.name}]


class _FakeDataset:
    """Minimal stub that satisfies list_samples() and get_index_from_id()."""

    def __init__(self, sample_ids: list[str]):
        self._ids = sample_ids
        self._index = {sid: i for i, sid in enumerate(sample_ids)}

    def list_samples(self):
        return [{"sample_id": sid} for sid in self._ids]

    def get_index_from_id(self, sid: str) -> int:
        return self._index[sid]

    def view(self, indices, sample_ids, validate=False):
        return _FakeDatasetView(name=",".join(sample_ids))


class _FakeSplitBenchmark(SplitBenchmarkDataset):
    """SplitBenchmarkDataset backed by a _FakeDataset stub."""

    def __init__(self, sample_ids: list[str], splits: dict[str, list[str]]):
        # Bypass the BenchmarkDataset protocol check by constructing
        # manually. The inline ignore is deliberate: substituting a stub for
        # the declared BenchmarkDataset is exactly what this fixture is for.
        self._dataset = _FakeDataset(sample_ids)  # type: ignore[assignment]
        self.splits = splits
        self._split_views = {}
        for split_name in ["train", "val", "test"]:
            if split_name in self.splits:
                self._split_views[split_name] = self._create_view(split_name)


# ---------------------------------------------------------------------------
# AllSamplesTestProvider
# ---------------------------------------------------------------------------


class TestAllSamplesTestProvider:
    def test_all_samples_in_test_split(self):
        ds = _FakeDataset(["a", "b", "c"])
        provider = AllSamplesTestProvider(dataset=ds)
        splits = provider.get_splits()
        assert list(splits.keys()) == ["test"]
        assert sorted(splits["test"]) == ["a", "b", "c"]

    def test_empty_dataset(self):
        ds = _FakeDataset([])
        provider = AllSamplesTestProvider(dataset=ds)
        splits = provider.get_splits()
        assert splits == {"test": []}


# ---------------------------------------------------------------------------
# CrossDatasetBenchmarkDataset
# ---------------------------------------------------------------------------


class TestCrossDatasetBenchmarkDataset:
    def _make_primary(self):
        return _FakeSplitBenchmark(
            sample_ids=["tr1", "tr2", "v1", "te1"],
            splits={"train": ["tr1", "tr2"], "val": ["v1"], "test": ["te1"]},
        )

    def _make_external_test(self, sample_ids=("ext1", "ext2", "ext3")):
        return _FakeSplitBenchmark(
            sample_ids=list(sample_ids),
            splits={"test": list(sample_ids)},
        )

    def test_available_splits_always_includes_named_test(self):
        primary = _FakeSplitBenchmark(
            sample_ids=["tr1", "v1"],
            splits={"train": ["tr1"], "val": ["v1"]},
        )
        ext = self._make_external_test()
        cross = CrossDatasetBenchmarkDataset(
            primary, {"deepliif_bc_256_20X": ext}
        )
        assert "test_deepliif_bc_256_20X" in cross.available_splits
        assert "train" in cross.available_splits
        assert "val" in cross.available_splits

    def test_external_test_keys_reflects_dict_keys_in_order(self):
        primary = self._make_primary()
        ext_a = self._make_external_test(["a1"])
        ext_b = self._make_external_test(["b1"])
        cross = CrossDatasetBenchmarkDataset(
            primary, {"deepliif_bc_256_20X": ext_a, "her2match": ext_b}
        )
        assert cross.external_test_keys == ["deepliif_bc_256_20X", "her2match"]

    def test_train_split_comes_from_primary(self):
        primary = self._make_primary()
        ext = self._make_external_test()
        cross = CrossDatasetBenchmarkDataset(
            primary, {"deepliif_bc_256_20X": ext}
        )

        primary_train = primary.get_split("train")
        cross_train = cross.get_split("train")
        assert cross_train.name == primary_train.name

    def test_two_named_test_splits_stay_independent(self):
        primary = self._make_primary()
        ext_a = self._make_external_test(["a1", "a2"])
        ext_b = self._make_external_test(["b1", "b2", "b3"])
        cross = CrossDatasetBenchmarkDataset(
            primary, {"deepliif_bc_256_20X": ext_a, "her2match": ext_b}
        )

        assert (
            cross.get_split("test_deepliif_bc_256_20X").name
            == ext_a.get_split("test").name
        )
        assert (
            cross.get_split("test_her2match").name
            == ext_b.get_split("test").name
        )
        assert (
            cross.get_split("test_deepliif_bc_256_20X").name
            != cross.get_split("test_her2match").name
        )

    def test_is_kfold_delegates_to_primary(self):
        primary = self._make_primary()
        ext = self._make_external_test()
        cross = CrossDatasetBenchmarkDataset(
            primary, {"deepliif_bc_256_20X": ext}
        )
        assert cross.is_kfold == primary.is_kfold

    def test_nb_folds_delegates_to_primary(self):
        primary = self._make_primary()
        ext = self._make_external_test()
        cross = CrossDatasetBenchmarkDataset(
            primary, {"deepliif_bc_256_20X": ext}
        )
        assert cross.nb_folds == primary.nb_folds

    def test_internal_test_present_when_primary_has_test(self):
        """internal_test is exposed when the primary has a test split."""
        primary = self._make_primary()  # has train, val, test
        ext = self._make_external_test()
        cross = CrossDatasetBenchmarkDataset(
            primary, {"deepliif_bc_256_20X": ext}
        )

        assert "internal_test" in cross.available_splits

    def test_internal_test_absent_when_primary_lacks_test(self):
        """internal_test is NOT exposed when the primary dataset has no test."""
        primary = _FakeSplitBenchmark(
            sample_ids=["tr1", "v1"],
            splits={"train": ["tr1"], "val": ["v1"]},
        )
        ext = self._make_external_test()
        cross = CrossDatasetBenchmarkDataset(
            primary, {"deepliif_bc_256_20X": ext}
        )

        assert "internal_test" not in cross.available_splits

    def test_internal_test_split_comes_from_primary_test(self):
        """get_split('internal_test') returns the primary's test view."""
        primary = self._make_primary()
        ext = self._make_external_test()
        cross = CrossDatasetBenchmarkDataset(
            primary, {"deepliif_bc_256_20X": ext}
        )

        primary_test = primary.get_split("test")
        internal_test = cross.get_split("internal_test")
        assert internal_test.name == primary_test.name
