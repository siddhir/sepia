from itertools import starmap

import torch

from sepia.datasets.statistics import LabelStats
from sepia.model.offline import OfflineModel
from sepia.tasks.wsi_classification import WSIClassificationTask


def _make_task() -> WSIClassificationTask:
    task = WSIClassificationTask(
        max_tiles=10,
        head_config={
            "in_features": 8,
            "hidden_features": 8,
            "nb_classes": 2,
            "dropout": 0.0,
        },
        device="cpu",
    )
    task.setup(
        LabelStats(
            nb_classes=2,
            class_counts=torch.tensor([5, 5]),
            class_weights=torch.tensor([1.0, 1.0]),
            label_to_idx={"neg": 0, "pos": 1},
            idx_to_label=["neg", "pos"],
        )
    )
    return task


class TestModelResetHead:
    def test_reset_head_produces_new_parameters(self):
        model = OfflineModel(task=_make_task())

        torch.manual_seed(0)
        first_params = [p.clone() for p in model.head.parameters()]

        model.reset_head()
        torch.manual_seed(123)
        second_params = [p.clone() for p in model.head.parameters()]

        assert not all(
            starmap(torch.equal, zip(first_params, second_params, strict=False))
        )

    def test_reset_head_with_same_seed_is_reproducible(self):
        model = OfflineModel(task=_make_task())

        model.reset_head()
        torch.manual_seed(7)
        params_a = [p.clone() for p in model.head.parameters()]

        model.reset_head()
        torch.manual_seed(7)
        params_b = [p.clone() for p in model.head.parameters()]

        assert all(starmap(torch.equal, zip(params_a, params_b, strict=False)))
