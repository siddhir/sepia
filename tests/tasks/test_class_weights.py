"""Every classification entry trains on inverse-frequency class weights.

`LabelsStatsComputer` derives `total / (nb_classes * class_counts)` from the
training split, and `ClassificationHeadMixin.setup` installs it: as
`CrossEntropyLoss(weight=...)` with more than two classes, and as
`BCEWithLogitsLoss(pos_weight=n_neg / n_pos)` for a binary task. These
tests pin both the weights and their installation, with weights other
than one.
"""

import numpy as np
import pytest
import torch
import torch.nn as nn

from sepia.datasets.base import BaseDataset
from sepia.datasets.benchmark import SplitBenchmarkDataset
from sepia.datasets.statistics import LabelsStatsComputer
from sepia.tasks.tile_classification import TileClassificationTask
from sepia.tasks.wsi_classification import WSIClassificationTask

#: An imbalanced three-class training split: 6 / 3 / 1.
TRAIN_LABELS = ["Tumor"] * 6 + ["Stroma"] * 3 + ["Necrosis"]


def _samples(labels) -> list[dict]:
    return [{"sample_id": f"s{i}", "label": y} for i, y in enumerate(labels)]


def _tile_task(nb_classes: int) -> TileClassificationTask:
    return TileClassificationTask(
        head_config={
            "in_features": 8,
            "hidden_features": 8,
            "nb_classes": nb_classes,
            "dropout": 0.0,
        },
        device="cpu",
    )


def _wsi_task(nb_classes: int) -> WSIClassificationTask:
    return WSIClassificationTask(
        max_tiles=10,
        head_config={
            "in_features": 8,
            "hidden_features": 8,
            "nb_classes": nb_classes,
            "dropout": 0.0,
        },
        device="cpu",
    )


class TestInverseFrequencyWeights:
    def test_multiclass_weights_are_total_over_classes_times_count(self):
        stats = LabelsStatsComputer().compute(_samples(TRAIN_LABELS))

        # String labels are encoded in sorted order.
        assert stats.idx_to_label == ["Necrosis", "Stroma", "Tumor"]
        assert stats.class_counts.tolist() == [1.0, 3.0, 6.0]
        torch.testing.assert_close(
            stats.class_weights,
            torch.tensor([10 / (3 * 1), 10 / (3 * 3), 10 / (3 * 6)]),
        )

    def test_binary_integer_labels(self):
        stats = LabelsStatsComputer().compute(_samples([0] * 8 + [1] * 2))

        assert stats.label_to_idx is None
        torch.testing.assert_close(
            stats.class_weights, torch.tensor([10 / 16, 10 / 4])
        )

    def test_the_weights_come_from_the_training_split_only(self):
        """The runner asks for split="train"; val and test, balanced here,
        must not move the weights.
        """

        class _Tiles(BaseDataset):
            LABELS = TRAIN_LABELS + ["Tumor", "Stroma", "Necrosis"] * 2

            def list_samples(self) -> list[dict]:
                return _samples(self.LABELS)

            def load_data(self, idx: int) -> dict:
                return {"image": np.zeros((2, 2, 3), np.uint8)}

        dataset = SplitBenchmarkDataset(
            dataset=_Tiles(),
            splits={
                "train": [f"s{i}" for i in range(10)],
                "val": ["s10", "s11", "s12"],
                "test": ["s13", "s14", "s15"],
            },
        )

        stats = dataset.get_stats(LabelsStatsComputer(), split="train")

        assert stats.class_counts.tolist() == [1.0, 3.0, 6.0]
        torch.testing.assert_close(
            stats.class_weights,
            LabelsStatsComputer().compute(_samples(TRAIN_LABELS)).class_weights,
        )


@pytest.mark.parametrize("make_task", [_tile_task, _wsi_task])
class TestClassificationTasksInstallTheWeights:
    def test_multiclass_loss_is_weighted_cross_entropy(self, make_task):
        stats = LabelsStatsComputer().compute(_samples(TRAIN_LABELS))
        task = make_task(3)

        task.setup(stats)

        assert isinstance(task.loss, nn.CrossEntropyLoss)
        torch.testing.assert_close(task.loss.weight, stats.class_weights)

    def test_binary_compute_loss_applies_the_pos_weight(self, make_task):
        task = make_task(2)
        task.setup(LabelsStatsComputer().compute(_samples([0] * 8 + [1] * 2)))
        logits = torch.tensor([[0.3], [-1.2], [2.0]])
        targets = torch.tensor([1, 0, 1])

        loss = task.compute_loss(logits=logits, batch={"label": targets})

        expected = nn.functional.binary_cross_entropy_with_logits(
            logits.squeeze(-1), targets.float(), pos_weight=torch.tensor(4.0)
        )
        torch.testing.assert_close(loss, expected)
