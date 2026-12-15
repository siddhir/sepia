"""
Benchmark datasets: a dataset and its splits, served as one view per split.

`SplitBenchmarkDataset` holds fixed train/val/test splits,
`KFoldBenchmarkDataset` plain or nested folds, and
`CrossDatasetBenchmarkDataset` trains on one cohort and tests on others.
`sepia.runner` and `sepia.benchmark` iterate the views. The split and k-fold
constructors refuse splits that share or repeat a sample id
(`assert_splits_disjoint`), checked after any split transform.
"""

from abc import ABC, abstractmethod

from sepia.datasets.protocols import (
    BenchmarkDataset,
    DatasetView,
    TransformableDataset,
    ViewableDataset,
)
from sepia.datasets.statistics import DatasetStats, StatsComputer
from sepia.splits import Split
from sepia.splits.transform import SplitTransformMap


class BenchmarkBaseDataset(ABC):
    """
    A `BenchmarkDataset` and its splits; `get_split` serves a `DatasetView`.
    """

    @property
    def dataset(self) -> BenchmarkDataset:
        """The underlying dataset."""
        raise NotImplementedError

    @property
    def active_dataset(self) -> DatasetView:
        """A view of every sample the splits use, sorted by id."""
        raise NotImplementedError

    def get_stats(
        self,
        stats_computer: StatsComputer,
        split: str,
        fold: int | None = None,
    ) -> DatasetStats:
        """`stats_computer` over the metadata of `split` (of `fold`)."""
        samples = self.get_split(split, fold).get_samples_info()
        return stats_computer.compute(samples)

    @abstractmethod
    def get_split(self, split: str, fold: int | None = None) -> DatasetView:
        """The view of `split` ("train", "val", "test"), of `fold` on k-fold."""
        pass

    @property
    def available_splits(self) -> list[str]:
        """The split names `get_split` serves."""
        return []

    @property
    def nb_folds(self) -> int | None:
        """Number of folds; None unless k-fold."""
        return None

    @property
    def is_kfold(self) -> bool:
        """Whether the splits are per fold."""
        return False

    @property
    def outer_folds(self) -> list[int] | None:
        """
        The outer fold of each fold, on nested folds; None otherwise.

        On nested folds every fold carries its own test set, the test part
        of its outer fold, instead of one test set shared by every fold.
        """
        return None

    @staticmethod
    def transform_splits(
        splits: dict[str, Split],
        transform: SplitTransformMap | None,
    ) -> dict[str, Split]:
        """`splits` after `transform` (a per-split sample limit, say)."""
        if transform is None:
            return splits
        return transform.apply_to(splits)


def assert_splits_disjoint(
    splits: dict[str, "Split"], context: str = ""
) -> None:
    """
    Raise ValueError if two splits share a sample id or one repeats an id.

    A leak from train into val or test would train and score on the same
    samples with no error and nothing in the results to show it; a repeat
    inside a split silently reweights that sample. Set intersections over
    at most a few hundred thousand ids, so it always runs. `context`
    prefixes the message (e.g. "fold 3").
    """
    # Only lists of scalar ids: a manifest key can hold a list of fold dicts
    # (`{"folds": [{"fold_idx": 0, "train": [...]}, ...]}`), not a split and
    # not hashable; the caller checks each fold itself.
    named = {
        name: ids
        for name, ids in splits.items()
        if isinstance(ids, (list, tuple))
        and ids
        and all(isinstance(i, (str, int)) for i in ids)
    }
    where = f"{context}: " if context else ""

    for name, ids in named.items():
        if len(ids) != len(set(ids)):
            raise ValueError(
                f"{where}split {name!r} repeats "
                f"{len(ids) - len(set(ids))} sample id(s); that sample would "
                "be weighted more than once"
            )

    names = sorted(named)
    for i, first in enumerate(names):
        for second in names[i + 1 :]:
            shared = set(named[first]) & set(named[second])
            if shared:
                example = sorted(shared)[:3]
                raise ValueError(
                    f"{where}splits {first!r} and {second!r} share "
                    f"{len(shared)} sample id(s), e.g. {example} -- the "
                    "benchmark would train and evaluate on the same samples"
                )


class SplitBenchmarkDataset(BenchmarkBaseDataset):
    """
    A dataset with fixed splits.

    `splits` maps a split name to its sample ids; `train`, `val` and `test`
    become views. `transform` (a per-split sample limit, say) is applied
    before the views are made and before the disjointness check. Raises
    TypeError when `dataset` is not a `BenchmarkDataset`.
    """

    def __init__(
        self,
        dataset: BenchmarkDataset,
        splits: dict[str, Split],
        transform: SplitTransformMap | None = None,
    ):
        if not isinstance(dataset, BenchmarkDataset):
            missing = []
            if not isinstance(dataset, ViewableDataset):
                missing.append("ViewableDataset")
            if not isinstance(dataset, TransformableDataset):
                missing.append("TransformableDataset")

            raise TypeError(
                f"Dataset must implement BenchmarkDataset protocol. "
                f"Missing: {', '.join(missing)}"
            )

        self._dataset = dataset
        self.splits = self.transform_splits(splits=splits, transform=transform)
        assert_splits_disjoint(self.splits, context="splits")

        self._split_views = {}
        for split_name in ["train", "val", "test"]:
            if split_name in self.splits:
                self._split_views[split_name] = self._create_view(split_name)

    @property
    def dataset(self) -> BenchmarkDataset:
        """The underlying dataset."""
        return self._dataset

    @property
    def active_dataset(self) -> DatasetView:
        """A view of every sample of the served splits, sorted by id."""
        # Only the split lists: a manifest may carry others beside them
        # (cish's `*_patients` lists hold patient ids, not sample ids).
        sample_ids_set: set[str] = set()
        for split_name in self.available_splits:
            sample_ids_set.update(self.splits[split_name])

        sample_ids = sorted(sample_ids_set)
        d = self.dataset
        indices = [d.get_index_from_id(sid) for sid in sample_ids]

        dataset = d.view(
            indices=indices,
            sample_ids=sample_ids,
            validate=True,
        )
        return dataset

    def _create_view(self, split: str) -> DatasetView:
        """The view of one split's sample ids."""
        sample_ids = self.splits[split]
        indices = [self.dataset.get_index_from_id(sid) for sid in sample_ids]
        return self.dataset.view(
            indices=indices, sample_ids=sample_ids, validate=True
        )

    def get_split(self, split: str, fold: int | None = None) -> DatasetView:
        """The view of `split`; `fold` must be None."""
        if fold is not None:
            raise ValueError(
                "fold parameter not supported for SplitBenchmarkDataset"
            )

        if split not in self._split_views:
            raise ValueError(
                f"Split '{split}' not found. "
                f"Available: {list(self._split_views.keys())}."
            )

        return self._split_views[split]

    @property
    def available_splits(self) -> list[str]:
        """The split names `get_split` serves."""
        return list(self._split_views.keys())

    def __repr__(self) -> str:
        return (
            f"{self.__class__.__name__}("
            f"splits={self.available_splits}, "
            f"sizes={{k: len(v) for k, v in self._split_views.items()}})"
        )


class CrossDatasetBenchmarkDataset(BenchmarkBaseDataset):
    """
    Train on one dataset, test on it and on external datasets, in one run.

    The head trains on `train_val_dataset`'s train and val splits only. It
    is scored on each of `test_datasets` (name -> dataset, usually built
    with `AllSamplesTestProvider` so that all its samples are the test
    set), whose `test` split is served as `test_<name>`, and on the primary
    dataset's own test split, served as `internal_test` when it has one
    (one per fold on nested folds). Feature spaces and label encodings must
    agree across the datasets; that is the config's responsibility, not
    checked here.
    """

    def __init__(
        self,
        train_val_dataset: BenchmarkBaseDataset,
        test_datasets: dict[str, BenchmarkBaseDataset],
    ):
        self._train_val = train_val_dataset
        self._tests = test_datasets

    @property
    def dataset(self) -> BenchmarkDataset:
        return self._train_val.dataset

    @property
    def active_dataset(self) -> DatasetView:
        return self._train_val.active_dataset

    @property
    def external_test_keys(self) -> list[str]:
        """Names of the external test datasets, in insertion order."""
        return list(self._tests.keys())

    def _external_key_for_split(self, split: str) -> str | None:
        prefix = "test_"
        if not split.startswith(prefix):
            return None
        name = split[len(prefix) :]
        return name if name in self._tests else None

    def get_split(self, split: str, fold: int | None = None) -> DatasetView:
        external_key = self._external_key_for_split(split)
        if external_key is not None:
            return self._tests[external_key].get_split("test")
        if split == "internal_test":
            # A nested primary dataset has one test set per fold.
            return self._train_val.get_split("test", fold)
        return self._train_val.get_split(split, fold)

    def get_stats(
        self,
        stats_computer: StatsComputer,
        split: str,
        fold: int | None = None,
    ) -> DatasetStats:
        external_key = self._external_key_for_split(split)
        if external_key is not None:
            return self._tests[external_key].get_stats(stats_computer, "test")
        if split == "internal_test":
            return self._train_val.get_stats(stats_computer, "test", fold)
        return self._train_val.get_stats(stats_computer, split, fold)

    @property
    def available_splits(self) -> list[str]:
        primary = self._train_val.available_splits
        splits = [s for s in primary if s != "test"]
        splits.extend(f"test_{name}" for name in self._tests)
        if "test" in primary:
            splits.append("internal_test")
        return splits

    @property
    def is_kfold(self) -> bool:
        return self._train_val.is_kfold

    @property
    def nb_folds(self) -> int | None:
        return self._train_val.nb_folds

    @property
    def outer_folds(self) -> list[int] | None:
        return self._train_val.outer_folds

    def __repr__(self) -> str:
        return (
            f"{self.__class__.__name__}("
            f"train_val={self._train_val!r}, "
            f"tests={list(self._tests.keys())!r})"
        )


class KFoldBenchmarkDataset(BenchmarkBaseDataset):
    """
    A dataset with k-fold cross-validation, plain or nested.

    Plain: each fold of `folds` holds `fold_idx`, `train` and `val`, and a
    test set shared by every fold comes from the fixed `splits`. Nested
    (`NestedKFoldSplitter`): each fold also holds its own `test`, the test
    part of the outer fold named by its `outer_fold`, and there is no
    shared test set. Of `splits`, `train` and `test` become views.
    `transform` (a per-split sample limit, say) is applied to every fold
    and to `splits` before the views are made and before the checks.
    """

    def __init__(
        self,
        dataset: BenchmarkDataset,
        folds: list[dict],
        splits: dict[str, list[str]] | None = None,
        transform: SplitTransformMap | None = None,
    ):
        if not isinstance(dataset, BenchmarkDataset):
            missing = []
            if not isinstance(dataset, ViewableDataset):
                missing.append("ViewableDataset")
            if not isinstance(dataset, TransformableDataset):
                missing.append("TransformableDataset")

            raise TypeError(
                f"Dataset must implement BenchmarkDataset protocol. "
                f"Missing: {', '.join(missing)}"
            )

        self._dataset = dataset

        self.folds = [
            self.transform_splits(splits=fold, transform=transform)
            for fold in folds
        ]
        self.splits = (
            self.transform_splits(splits=splits, transform=transform)
            if splits
            else None
        )

        # Checked after `transform_splits`, on what the run iterates: a
        # subsampling transform could introduce an overlap the manifest did
        # not have.
        for fold in self.folds:
            assert_splits_disjoint(
                fold, context=f"fold {fold.get('fold_idx', '?')}"
            )
        self._outer_folds = self._check_nested_folds()
        if self.splits:
            assert_splits_disjoint(self.splits, context="fixed splits")
            # The overlap that matters most: a fixed test sample inside a
            # fold's train or val would be trained or selected on and then
            # scored.
            test_ids = self.splits.get("test") or []
            for fold in self.folds:
                fold_ids = [
                    sample_id
                    for name in ("train", "val")
                    for sample_id in (fold.get(name) or [])
                ]
                assert_splits_disjoint(
                    {"fold train/val": fold_ids, "fixed test": test_ids},
                    context=f"fold {fold.get('fold_idx', '?')} vs fixed test",
                )

        self._nb_folds = len(folds)

        # Fold views, made on first use.
        self._fold_views_cache: dict[tuple[int, str], DatasetView] = {}

        self._fixed_splits_views = {}
        if self.splits is not None:
            # From the transformed splits, like the folds, so a subsampling
            # transform subsamples the fixed test set too.
            for split_name in ["train", "test"]:
                if split_name in self.splits:
                    sample_ids = self.splits[split_name]
                    self._fixed_splits_views[split_name] = (
                        self._create_view_from_ids(sample_ids)
                    )

    def _check_nested_folds(self) -> list[int] | None:
        """
        The outer fold of each fold, after checking the nested layout.

        Returns None on plain k-fold folds (no fold carries a `test`). On
        nested ones, refuses a manifest that does not describe one rotation:
        a fold without a test set or an `outer_fold`, a shared fixed test
        set beside the per-fold ones, two folds of one outer fold that
        disagree on its test set, or two outer folds whose test sets
        overlap (a sample tested twice, by models that trained on it).
        """
        carries_test = ["test" in fold for fold in self.folds]
        if not any(carries_test):
            return None
        if not all(carries_test):
            raise ValueError(
                "Nested folds need a test set in every fold; "
                f"{carries_test.count(False)} of {len(self.folds)} folds "
                "have none."
            )
        if self.splits and self.splits.get("test"):
            raise ValueError(
                "The folds carry their own test sets, and a fixed test set "
                "is given as well: the run would not know which to score."
            )

        outer_folds: list[int] = []
        tests: dict[int, set[str]] = {}
        for fold in self.folds:
            context = f"fold {fold.get('fold_idx', '?')}"
            # `object`: the fold dicts are typed as id lists.
            outer: object = fold.get("outer_fold")
            if not isinstance(outer, int):
                raise ValueError(
                    f"{context} carries a test set but no integer "
                    "`outer_fold`, so it cannot be grouped with the folds "
                    "that share that test set."
                )
            outer_folds.append(outer)
            test = set(fold["test"])
            if outer not in tests:
                tests[outer] = test
            elif test != tests[outer]:
                raise ValueError(
                    f"{context} and an earlier fold of outer fold {outer} "
                    f"disagree on its test set ({len(test ^ tests[outer])} "
                    "sample ids differ)."
                )

        assert_splits_disjoint(
            {f"outer fold {o} test": sorted(ids) for o, ids in tests.items()},
            context="outer folds",
        )
        return outer_folds

    @property
    def dataset(self) -> BenchmarkDataset:
        """The underlying dataset."""
        return self._dataset

    @property
    def active_dataset(self) -> DatasetView:
        """A view of every id in the folds and in `splits`, sorted."""
        sample_ids_set: set[str] = set()
        for fold in self.folds:
            for split_name in ("train", "val", "test"):
                if split_name in fold:
                    sample_ids_set.update(fold[split_name])
        if self.splits is not None:
            for v in self.splits.values():
                sample_ids_set.update(v)

        sample_ids = sorted(sample_ids_set)
        d = self.dataset
        indices = [d.get_index_from_id(sid) for sid in sample_ids]

        dataset = d.view(
            indices=indices,
            sample_ids=sample_ids,
            validate=True,
        )
        return dataset

    def _create_view_from_ids(self, sample_ids: list[str]) -> DatasetView:
        """The view of `sample_ids`."""
        indices = [self.dataset.get_index_from_id(sid) for sid in sample_ids]
        return self.dataset.view(
            indices=indices, sample_ids=sample_ids, validate=True
        )

    def get_split(self, split: str, fold: int | None = None) -> DatasetView:
        """
        The view of a fixed split, or of one fold's split.

        Without `fold`: the fixed `train` or `test`; there is no fixed
        `val`. With `fold`: that fold's `train` or `val`, or on nested folds
        its own `test`. `test` takes a fold on nested folds and none on
        plain ones. Fold views are cached.
        """
        if split == "test" and (fold is not None) != self._is_nested:
            raise ValueError(
                "On nested folds every fold has its own 'test' split, so a "
                "fold is required for it."
                if self._is_nested
                else "'test' is a fixed split here, shared by every fold; "
                "pass no fold for it."
            )

        if fold is None and (split == "train" or split == "test"):
            if split not in self._fixed_splits_views:
                raise ValueError(
                    f"No fixed '{split}' split in manifest. "
                    f"Available: {list(self._fixed_splits_views.keys())}."
                )

            return self._fixed_splits_views[split]

        if split == "val" and fold is None:
            raise ValueError(
                "fold parameter required for 'val' split in k-fold dataset. "
                "There is no global validation set in k-fold cross-validation. "
            )

        if fold is None:
            raise ValueError(
                f"fold parameter required for split '{split}' with specific fold access."
            )

        if not 0 <= fold < self.nb_folds:  # type: ignore
            raise ValueError(
                f"fold must be in range [0, {self.nb_folds}), got {fold}."
            )

        if split not in ["train", "val", "test"]:
            raise ValueError(
                f"Split must be 'train', 'val', or 'test', got '{split}'."
            )

        cache_key = (fold, split)
        if cache_key in self._fold_views_cache:
            return self._fold_views_cache[cache_key]

        sample_ids = self.folds[fold][split]
        view = self._create_view_from_ids(sample_ids)
        self._fold_views_cache[cache_key] = view

        return view

    @property
    def available_splits(self) -> list[str]:
        """`train` and `val` per fold, and `test` when there is one."""
        splits = ["train", "val"]

        # A test split per fold (nested), or a fixed one if available.
        if self._is_nested or "test" in self._fixed_splits_views:
            splits.append("test")

        return splits

    @property
    def nb_folds(self) -> int | None:
        """Number of folds."""
        return self._nb_folds

    @property
    def is_kfold(self) -> bool:
        """Always True."""
        return True

    @property
    def outer_folds(self) -> list[int] | None:
        """The outer fold of each fold, on nested folds; None otherwise."""
        return None if self._outer_folds is None else list(self._outer_folds)

    @property
    def _is_nested(self) -> bool:
        return self._outer_folds is not None

    def __repr__(self) -> str:
        test_info = (
            f", test={len(self._fixed_splits_views['test'])}"
            if "test" in self._fixed_splits_views
            else ""
        )
        if self._outer_folds is not None:
            test_info = (
                f", nested over {len(set(self._outer_folds))} outer folds"
            )
        return f"{self.__class__.__name__}(nb_folds={self.nb_folds}{test_info})"
