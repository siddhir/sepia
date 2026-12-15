"""The k-fold cohorts run nested cross-validation; HANCOCK does not.

With one 20% test set held out, every reported number on adel,
msk_lung_pdl1 or impress_her2_pcr would come from the same 84, 31 or 13
slides. Their configs name a nested manifest
(`scripts/build_nested_splits.py`), in which the test fold rotates as
well. HANCOCK keeps its official `dataset_split_in`
partition, which takes precedence over any resampling of ours.
"""

import json

import pytest

from leaderboard.registry import DATASETS
from sepia.datasets.benchmark import KFoldBenchmarkDataset
from tests.datasets.test_kfold_benchmark_dataset import _FakeDataset
from tests.leaderboard.test_hp_search_uniform import CONFIG_DIR, _merged

ROOT = CONFIG_DIR.parents[2]

#: Nested entry -> the same cohort's fixed-test manifest, which it does not read.
NESTED = {
    "adel": "adel/splits.json",
    "impress_her2_pcr": "impress_her2/splits_pcr.json",
    "msk_lung_pdl1": "msk_lung_pdl1/splits.json",
}

#: Nested entries with no fixed-test manifest beside them: their cohort is
#: the manifest's pooled `fixed_splits` train.
NESTED_FROM_THE_START = ("dlbcl_bcl2",)

#: Predefined splits, which take precedence over nested CV.
PREDEFINED = ("hancock",)


def manifest_of(merged: dict):
    """The committed copy of the manifest an entry's config names, if any.

    The merged config holds the manifest as an absolute path
    (`.../data/in/...`), so the part after `data/in/` locates the same file
    in this repo.
    """
    provider = (
        merged.get("folds_provider") or merged.get("splits_provider") or {}
    )
    path = str(
        provider.get("path")
        or (merged.get("dataset") or {}).get("splits_path")
        or ""
    )
    if "/data/in/" not in path:
        return None
    return ROOT / "data" / "in" / path.split("/data/in/", 1)[1]


def _load(path) -> dict:
    return json.loads(path.read_text())


@pytest.mark.parametrize("entry", [*sorted(NESTED), *NESTED_FROM_THE_START])
def test_the_kfold_cohorts_name_a_nested_manifest(entry):
    merged = _merged(entry)
    manifest = _load(manifest_of(merged))

    assert merged["dataset_benchmark"]["type"] == "KFoldBenchmarkDataset"
    assert manifest["k_folds"]["scheme"] == "nested"
    assert manifest["k_folds"]["nb_outer_folds"] == 5
    assert len(manifest["k_folds"]["folds"]) == 5 * 4
    assert "test" not in manifest["fixed_splits"]


@pytest.mark.parametrize("entry", [*sorted(NESTED), *NESTED_FROM_THE_START])
def test_the_nested_manifest_rotates_over_the_same_cohort(entry):
    manifest = _load(manifest_of(_merged(entry)))
    if entry in NESTED:
        previous = _load(ROOT / "data" / "in" / NESTED[entry])
        cohort = sorted(
            set(previous["fixed_splits"]["train"])
            | set(previous["fixed_splits"]["test"])
        )
    else:
        cohort = sorted(manifest["fixed_splits"]["train"])

    # Loading it runs the rotation checks: one test set per outer fold,
    # disjoint across outer folds, disjoint from train/val in every fold.
    dataset = KFoldBenchmarkDataset(
        dataset=_FakeDataset(cohort),
        folds=manifest["k_folds"]["folds"],
        splits=manifest["fixed_splits"],
    )

    tested = sorted(
        sample_id
        for fold in manifest["k_folds"]["folds"]
        if fold["inner_fold"] == 0
        for sample_id in fold["test"]
    )
    assert tested == cohort
    assert dataset.active_dataset.sample_ids == cohort
    assert sorted(set(dataset.outer_folds)) == list(range(5))


def test_no_other_entry_is_nested():
    nested = set()
    for entry in DATASETS:
        path = manifest_of(_merged(entry))
        if path is not None and path.exists():
            k_folds = _load(path).get("k_folds") or {}
            if k_folds.get("scheme") == "nested":
                nested.add(entry)

    assert nested == set(NESTED) | set(NESTED_FROM_THE_START)


@pytest.mark.parametrize("entry", PREDEFINED)
def test_hancock_keeps_its_predefined_splits(entry):
    merged = _merged(entry)

    assert "folds_provider" not in merged
    assert merged["dataset_benchmark"]["type"] == "SplitBenchmarkDataset"
