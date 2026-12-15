import pytest

from sepia.splitters.kfold import KFoldSplitter


def _samples(n: int) -> list[dict]:
    return [
        {"sample_id": f"s{i}", "patient_id": f"p{i}", "label": str(i % 2)}
        for i in range(n)
    ]


class TestKFoldSplitterRepeats:
    def test_default_repeats_is_one(self):
        splitter = KFoldSplitter(nb_folds=4, seed=0)
        result = splitter.split(_samples(20))
        assert len(result["k_folds"]["folds"]) == 4

    def test_fold_idx_is_flat_and_running(self):
        splitter = KFoldSplitter(nb_folds=4, repeats=3, seed=0)
        result = splitter.split(_samples(20))
        folds = result["k_folds"]["folds"]
        assert [f["fold_idx"] for f in folds] == list(range(12))

    def test_repeat_idx_present_and_grouped(self):
        splitter = KFoldSplitter(nb_folds=4, repeats=3, seed=0)
        result = splitter.split(_samples(20))
        folds = result["k_folds"]["folds"]
        repeat_ids = [f["repeat_idx"] for f in folds]
        assert repeat_ids == [0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2]

    def test_repeats_use_distinct_partitions(self):
        splitter = KFoldSplitter(nb_folds=4, repeats=2, seed=0)
        result = splitter.split(_samples(20))
        folds = result["k_folds"]["folds"]
        repeat0_val_sets = [frozenset(f["val"]) for f in folds[:4]]
        repeat1_val_sets = [frozenset(f["val"]) for f in folds[4:]]
        assert set(repeat0_val_sets) != set(repeat1_val_sets)

    def test_repeats_must_be_positive(self):
        with pytest.raises(ValueError):
            KFoldSplitter(nb_folds=4, repeats=0)

    def test_all_folds_still_cover_same_sample_set(self):
        # _validate_folds must still hold across repeats: every fold (from
        # any repeat) partitions the exact same underlying sample pool.
        splitter = KFoldSplitter(nb_folds=4, repeats=2, seed=0)
        result = splitter.split(_samples(20))  # must not raise
        folds = result["k_folds"]["folds"]
        first_union = set(folds[0]["train"]) | set(folds[0]["val"])
        for fold in folds[1:]:
            assert set(fold["train"]) | set(fold["val"]) == first_union
