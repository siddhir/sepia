"""Nested cross-validation folds: the test fold rotates as well.

On the k-fold cohorts (adel, msk_lung_pdl1, impress_her2_pcr), holding one
20% test set out and cross-validating on the rest would draw every reported
number from the same 13 to 84 slides. `NestedKFoldSplitter` partitions the
cohort once; each part is the test set of one outer fold, and inside it each
of the other parts is the validation set once.
"""

import random
from collections import Counter

import pytest

from sepia.splitters.nested import NestedKFoldSplitter


def _samples(n: int, nb_classes: int = 2) -> list[dict]:
    return [
        {
            "sample_id": f"s{i:03d}",
            "patient_id": f"p{i // 2:03d}",
            "label": str(i % nb_classes),
        }
        for i in range(n)
    ]


def _folds(n=50, **kwargs) -> list[dict]:
    splitter = NestedKFoldSplitter(**{
        "nb_folds": 5,
        "patient_aware": False,
        "seed": 0,
        **kwargs,
    })
    return splitter.split(_samples(n))["k_folds"]["folds"]


def test_every_sample_is_tested_exactly_once():
    folds = _folds()
    tests = {f["outer_fold"]: tuple(f["test"]) for f in folds}

    tested = Counter(sid for ids in tests.values() for sid in ids)

    assert len(tests) == 5
    assert set(tested) == {s["sample_id"] for s in _samples(50)}
    assert set(tested.values()) == {1}


def test_each_fold_partitions_the_cohort_into_train_val_test():
    everyone = {s["sample_id"] for s in _samples(50)}
    for fold in _folds():
        train, val, test = (set(fold[k]) for k in ("train", "val", "test"))
        assert not train & val and not train & test and not val & test
        assert train | val | test == everyone


def test_inside_an_outer_fold_each_other_part_is_validation_once():
    folds = _folds()
    parts = {f["outer_fold"]: frozenset(f["test"]) for f in folds}

    for outer in parts:
        inner = [f for f in folds if f["outer_fold"] == outer]
        assert len(inner) == 4
        # The same list, in the same order, so a seeded subsample of it
        # (the smoke override) keeps one test set per outer fold.
        assert all(f["test"] == inner[0]["test"] for f in inner)
        vals = {frozenset(f["val"]) for f in inner}
        assert vals == {p for o, p in parts.items() if o != outer}


def test_folds_are_indexed_flat_and_tagged_with_their_outer_fold():
    folds = _folds()

    assert [f["fold_idx"] for f in folds] == list(range(20))
    assert [f["outer_fold"] for f in folds] == [
        o for o in range(5) for _ in range(4)
    ]
    assert [f["inner_fold"] for f in folds] == list(range(4)) * 5


def test_test_folds_are_stratified():
    # 50 samples, 25 per class: every part holds 5 of each.
    for fold in _folds():
        labels = Counter(int(sid[1:]) % 2 for sid in fold["test"])
        assert labels == {0: 5, 1: 5}


def test_patient_aware_keeps_a_patient_in_one_part():
    samples = _samples(40)
    patient_of = {s["sample_id"]: s["patient_id"] for s in samples}
    folds = NestedKFoldSplitter(nb_folds=4, patient_aware=True, seed=0).split(
        samples
    )["k_folds"]["folds"]

    for fold in folds:
        groups = {
            k: {patient_of[sid] for sid in fold[k]}
            for k in ("train", "val", "test")
        }
        assert not groups["train"] & groups["val"]
        assert not groups["train"] & groups["test"]
        assert not groups["val"] & groups["test"]


def test_the_partition_does_not_depend_on_the_input_order():
    # A set's iteration order over strings varies with PYTHONHASHSEED, and
    # a caller building samples_info from one would otherwise get a
    # different partition per process.
    samples = _samples(50)
    shuffled = samples[:]
    random.Random(1).shuffle(shuffled)
    splitter = NestedKFoldSplitter(nb_folds=5, patient_aware=False, seed=0)

    assert splitter.split(shuffled) == splitter.split(samples)


def test_the_manifest_names_its_scheme_and_holds_no_fixed_test():
    result = NestedKFoldSplitter(nb_folds=5, patient_aware=False, seed=0).split(
        _samples(50)
    )

    k_folds = result["k_folds"]
    assert k_folds["scheme"] == "nested"
    assert (k_folds["nb_outer_folds"], k_folds["nb_inner_folds"]) == (5, 4)
    # The whole cohort as the fixed train split, as `KFoldSplitter` lists
    # its CV pool there (the inspection helpers read it), and no test set
    # shared by every fold.
    assert result["fixed_splits"] == {
        "train": sorted(s["sample_id"] for s in _samples(50))
    }


def test_fewer_than_three_parts_is_refused():
    # Two parts leave nothing to validate on once one is the test set.
    with pytest.raises(ValueError, match="nb_folds"):
        NestedKFoldSplitter(nb_folds=2)
