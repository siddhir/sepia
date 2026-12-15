"""No benchmarked entry trains on patient-grouped batches.

`PatientGroupSampler` yields each patient's tiles as one contiguous block.
On ftu_256_mpp1_hpa, at batch_size 8, that makes 96.5% of training batches
single-donor, and the decoder's BatchNorm running statistics end each
epoch tuned to the last donor it saw. The sampler's only purpose is to keep
one parquet resident per worker; `FTUDataset` caches every parquet a worker
reads, so the entry shuffles iid like every other online entry.
"""

import pytest

from leaderboard.registry import DATASETS
from sepia.runner import DataloaderConfig
from tests.leaderboard.test_hp_search_uniform import _merged


def _patient_aware(entry: str) -> bool:
    block = dict(_merged(entry)["dataloader"])
    block.pop("source")
    block.pop("type")
    return DataloaderConfig(**block).patient_aware_sampling


@pytest.mark.parametrize("entry", sorted(DATASETS))
def test_live_entries_do_not_group_batches_by_patient(entry):
    assert _patient_aware(entry) is False, (
        f"{entry} requests patient_aware_sampling, so its training batches "
        "are near single-patient and BatchNorm tracks the last patient of "
        "each epoch."
    )
