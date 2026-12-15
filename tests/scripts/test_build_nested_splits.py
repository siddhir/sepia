"""The nested manifest generator, without the Hub.

`_read_strata` is the only part that reads the network; everything that
decides the partition is tested here on a label map.
"""

import pytest

from scripts.build_nested_splits import (
    COHORTS,
    _tps_bucket,
    build_manifest,
    cohort_ids,
)


@pytest.mark.parametrize(
    "tps,bucket",
    [
        (0.0, "0"),
        (0.5, "1-49"),
        (1.0, "1-49"),
        (49.0, "1-49"),
        (49.5, "50-100"),
        (100.0, "50-100"),
    ],
)
def test_tps_buckets_follow_the_clinical_cut_offs(tps, bucket):
    # `pd.cut(tps, bins=[-1, 0, 49, 101])`, as the previous msk split drew.
    assert _tps_bucket(tps) == bucket


def test_the_cohort_is_the_previous_manifest_train_and_test():
    previous = {
        "k_folds": {"folds": []},
        "fixed_splits": {"train": ["b", "a"], "test": ["c"]},
    }

    assert cohort_ids(previous) == ["a", "b", "c"]


def test_the_manifest_rotates_the_test_fold_and_is_stratified():
    # 40 slides, 3:1 labels: every outer test fold holds 6 and 2.
    strata = {f"s{i:02d}": "neg" if i % 4 else "pos" for i in range(40)}

    manifest = build_manifest(COHORTS["impress_her2_pcr"], strata)

    folds = manifest["k_folds"]["folds"]
    assert len(folds) == 20
    tested = sorted(s for f in folds if f["inner_fold"] == 0 for s in f["test"])
    assert tested == sorted(strata)
    assert manifest["metadata"]["test_strata_per_outer_fold"] == {
        str(outer): {"neg": 6, "pos": 2} for outer in range(5)
    }
    assert manifest["metadata"]["n_slides"] == 40
    assert manifest["fixed_splits"] == {"train": sorted(strata)}
