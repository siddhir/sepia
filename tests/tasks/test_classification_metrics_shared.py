"""Shared behavioral tests for the two tile/WSI classification tasks.

Both ``TileClassificationTask.compute_metrics`` and
``WSIClassificationTask.compute_metrics`` implement the same binary-case
AUROC contract: return ``nan`` when the split is single-class (``roc_auc_score``
raises otherwise) rather than an ordinary numeric AUROC. This module drives
both implementations with identical fixtures to make sure they stay in sync.
"""

import math

import numpy as np
import pytest
import torch
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    roc_auc_score,
)

from sepia.datasets.statistics import LabelStats
from sepia.tasks.tile_classification import TileClassificationTask
from sepia.tasks.wsi_classification import WSIClassificationTask


def _make_tile_task(nb_classes: int) -> TileClassificationTask:
    task = TileClassificationTask(
        head_config={
            "in_features": 8,
            "hidden_features": 8,
            "nb_classes": nb_classes,
            "dropout": 0.0,
        },
        device="cpu",
    )
    task.setup(
        LabelStats(
            nb_classes=nb_classes,
            class_counts=torch.ones(nb_classes),
            class_weights=torch.ones(nb_classes),
        )
    )
    return task


def _make_wsi_task(nb_classes: int) -> WSIClassificationTask:
    task = WSIClassificationTask(
        max_tiles=10,
        head_config={
            "in_features": 8,
            "hidden_features": 8,
            "nb_classes": nb_classes,
            "dropout": 0.0,
        },
        device="cpu",
    )
    task.setup(
        LabelStats(
            nb_classes=nb_classes,
            class_counts=torch.ones(nb_classes),
            class_weights=torch.ones(nb_classes),
        )
    )
    return task


TASK_FACTORIES = {
    "tile": _make_tile_task,
    "wsi": _make_wsi_task,
}


def _outputs(y_true, probs, y_pred):
    return {
        "targets": torch.tensor(y_true, dtype=torch.float32),
        "probs": torch.tensor(probs, dtype=torch.float32),
        "preds": torch.tensor(y_pred, dtype=torch.float32),
    }


@pytest.mark.parametrize("task_name", ["tile", "wsi"])
class TestBinaryComputeMetricsSharedBehavior:
    def test_single_class_split_returns_nan_auroc(self, task_name):
        # A single-class binary split: roc_auc_score would raise on this
        # directly, so both tasks must guard it and report nan instead of
        # letting the exception bubble up.
        task = TASK_FACTORIES[task_name](nb_classes=2)
        y_true = [0, 0, 0, 0]
        probs = [0.1, 0.4, 0.6, 0.3]
        y_pred = [0, 0, 1, 0]

        metrics = task.compute_metrics(_outputs(y_true, probs, y_pred))

        assert math.isnan(metrics["auroc"])

    def test_normal_binary_case_matches_sklearn_reference(self, task_name):
        task = TASK_FACTORIES[task_name](nb_classes=2)
        y_true = [0, 1, 0, 1, 1, 0, 1, 0]
        probs = [0.1, 0.8, 0.3, 0.6, 0.9, 0.2, 0.4, 0.55]
        y_pred = [0, 1, 0, 1, 1, 0, 0, 1]

        metrics = task.compute_metrics(_outputs(y_true, probs, y_pred))

        y_true_arr = np.array(y_true)
        probs_arr = np.array(probs)
        y_pred_arr = np.array(y_pred)

        assert metrics["auroc"] == pytest.approx(
            roc_auc_score(y_true_arr, probs_arr)
        )
        assert metrics["accuracy"] == pytest.approx(
            accuracy_score(y_true_arr, y_pred_arr)
        )
        assert metrics["balanced_accuracy"] == pytest.approx(
            balanced_accuracy_score(y_true_arr, y_pred_arr)
        )
        assert metrics["f1"] == pytest.approx(f1_score(y_true_arr, y_pred_arr))
