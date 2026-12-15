"""`KFoldBenchmarkDataset` over nested folds: each fold brings its own test.

A nested manifest (`NestedKFoldSplitter`) has no test set shared by every
fold; each fold carries the test part of its outer fold. The dataset serves
that per-fold test, says which outer fold each fold belongs to, and refuses
a manifest whose folds do not describe one consistent rotation.
"""

import pytest

from sepia.datasets.benchmark import (
    CrossDatasetBenchmarkDataset,
    KFoldBenchmarkDataset,
)
from sepia.splits.transform import SubsampleSplitUniform
from sepia.splitters.nested import NestedKFoldSplitter
from tests.datasets.test_kfold_benchmark_dataset import _FakeDataset

IDS = [f"s{i:02d}" for i in range(30)]


def _nested_folds(nb_folds: int = 3) -> list[dict]:
    samples = [
        {"sample_id": sid, "label": str(i % 2)} for i, sid in enumerate(IDS)
    ]
    return NestedKFoldSplitter(
        nb_folds=nb_folds, patient_aware=False, seed=0
    ).split(samples)["k_folds"]["folds"]


def _dataset(folds, splits=None, transform=None) -> KFoldBenchmarkDataset:
    return KFoldBenchmarkDataset(
        dataset=_FakeDataset(IDS),
        folds=folds,
        splits=splits,
        transform=transform,
    )


def test_each_fold_serves_its_own_test_set():
    folds = _nested_folds()
    dataset = _dataset(folds)

    for index, fold in enumerate(folds):
        assert dataset.get_split("test", fold=index).sample_ids == fold["test"]
    assert "test" in dataset.available_splits


def test_the_outer_fold_of_each_fold_is_exposed():
    folds = _nested_folds()

    assert _dataset(folds).outer_folds == [f["outer_fold"] for f in folds]


def test_a_plain_kfold_dataset_has_no_outer_folds():
    folds = [
        {"fold_idx": 0, "train": IDS[:20], "val": IDS[20:25]},
        {"fold_idx": 1, "train": IDS[5:25], "val": IDS[:5]},
    ]

    assert _dataset(folds, splits={"test": IDS[25:]}).outer_folds is None


def test_a_test_split_without_a_fold_is_refused_on_nested_folds():
    # There is no test set shared by every fold to fall back on.
    with pytest.raises(ValueError, match="fold"):
        _dataset(_nested_folds()).get_split("test")


def test_nested_folds_beside_a_fixed_test_set_are_refused():
    # Which test would the run score? Refused rather than guessed.
    with pytest.raises(ValueError, match="fixed test"):
        _dataset(_nested_folds(), splits={"test": IDS[:3]})


def test_folds_of_one_outer_fold_must_agree_on_its_test_set():
    folds = _nested_folds()
    folds[1] = {**folds[1], "test": folds[1]["test"][:-1]}
    folds[1]["train"] = folds[1]["train"] + [folds[0]["test"][-1]]

    with pytest.raises(ValueError, match="outer fold 0"):
        _dataset(folds)


def test_test_sets_of_two_outer_folds_must_not_overlap():
    folds = _nested_folds()
    leaked = folds[0]["test"][0]
    for fold in folds:
        if fold["outer_fold"] == 1:
            fold["test"] = [*fold["test"], leaked]
            fold["train"] = [s for s in fold["train"] if s != leaked]
            fold["val"] = [s for s in fold["val"] if s != leaked]

    with pytest.raises(ValueError, match=leaked):
        _dataset(folds)


def test_every_fold_or_none_carries_a_test_set():
    folds = _nested_folds()
    folds[2] = {k: v for k, v in folds[2].items() if k != "test"}

    with pytest.raises(ValueError, match="every fold"):
        _dataset(folds)


def test_a_fold_with_a_test_set_must_name_its_outer_fold():
    folds = _nested_folds()
    folds[0] = {k: v for k, v in folds[0].items() if k != "outer_fold"}

    with pytest.raises(ValueError, match="outer_fold"):
        _dataset(folds)


def test_the_active_dataset_covers_the_test_sets():
    dataset = _dataset(_nested_folds())

    assert dataset.active_dataset.sample_ids == sorted(IDS)


def test_a_split_transform_reaches_the_per_fold_test_sets():
    # The smoke override caps `test` too. The same seeded subsample of the
    # same list keeps one test set per outer fold.
    transform = SubsampleSplitUniform(max_samples={"test": 4}, seed=0)
    dataset = _dataset(_nested_folds(), transform=transform)

    tests = [dataset.get_split("test", fold=i).sample_ids for i in range(6)]
    assert all(len(ids) == 4 for ids in tests)
    assert tests[0] == tests[1] and tests[2] == tests[3]


def test_the_cross_dataset_wrapper_serves_the_fold_test_as_internal_test():
    folds = _nested_folds()
    nested = _dataset(folds)
    wrapper = CrossDatasetBenchmarkDataset(
        train_val_dataset=nested, test_datasets={}
    )

    assert wrapper.outer_folds == nested.outer_folds
    assert (
        wrapper.get_split("internal_test", fold=3).sample_ids
        == folds[3]["test"]
    )


def test_nested_folds_keep_the_fixed_train_split_of_their_manifest():
    # `NestedKFoldSplitter` lists the whole cohort as the fixed train
    # split, which the inspection helpers read; only a fixed test clashes.
    dataset = _dataset(_nested_folds(), splits={"train": IDS})

    assert dataset.get_split("train").sample_ids == IDS
    assert dataset.outer_folds is not None
