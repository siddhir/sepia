from docs.leaderboard.metadata import (
    TASK_TYPE,
    model_access,
)
from leaderboard.datasets import DATASETS
from leaderboard.models import MODELS


def test_task_type_covers_every_registered_dataset():
    assert set(TASK_TYPE) == set(DATASETS)


def test_access_covers_every_registered_model():
    """Read from model_facts.yaml; `tiny_backbone`, the test fixture, has
    no facts entry.
    """
    access = model_access()

    assert set(access) == set(MODELS) - {"tiny_backbone"}
    assert set(access.values()) <= {"public", "gated", "internal"}
