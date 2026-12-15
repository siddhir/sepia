"""A duplicate `sample_id` is a train/test leak, not a lookup quirk.

`BaseDataset._ensure_samples_loaded` builds `_id_to_index` as a dict
comprehension, so a duplicate id collapses to the LAST occurrence -- and
`get_index_from_id` then returns that one row whichever split's view asked
for it. Two views over different splits therefore serve the *same* sample.

MIHIC shows the scale: it files the same image-filename stem under several
`{split}/{class}/` folders, so with bare stems as ids **15,253 of its test
split's 62,088 distinct ids (24.6%)** would resolve to a training row, plus
11,490 shared between val and train, and nothing would raise.

`sepia/splitters/base.py` makes the same check, but only splitter-backed
datasets reach it; MIHIC's splits come from `DatasetSplitProvider`.
Checking in `BaseDataset` covers every cohort, however its splits are made.
"""

import pytest

from sepia.datasets.base import BaseDataset


class _MinimalDataset(BaseDataset):
    """The smallest concrete `BaseDataset`: just a list of ids."""

    def __init__(self, sample_ids: list[str]):
        super().__init__()
        self._ids = sample_ids

    def list_samples(self) -> list[dict]:
        return [{"sample_id": sid} for sid in self._ids]


class TestDuplicateSampleIdsAreRefused:
    def test_duplicate_ids_raise_on_load(self):
        dataset = _MinimalDataset(["a", "b", "a"])

        with pytest.raises(ValueError, match="duplicate sample_id"):
            dataset._ensure_samples_loaded()
