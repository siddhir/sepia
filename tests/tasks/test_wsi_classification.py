import torch

from sepia.datasets.statistics import LabelStats
from sepia.tasks.wsi_classification import WSIClassificationTask


def _make_task(nb_classes: int) -> WSIClassificationTask:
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


class TestSharedMetricKeys:
    """A metric key means the same in the tile and the WSI task: binary
    `f1` is the positive class's F1 in both, never macro F1.
    """

    def test_binary_f1_is_the_positive_class_f1(self):
        task = _make_task(nb_classes=2)

        metrics = task.compute_metrics({
            "preds": torch.tensor([1, 0, 0, 0]),
            "probs": torch.tensor([0.9, 0.4, 0.2, 0.1]),
            "targets": torch.tensor([1, 1, 0, 0]),
        })

        # Positive class: tp 1, fp 0, fn 1 -> 2/3. Negative: tp 2, fp 1 -> 0.8.
        assert abs(metrics["f1"] - 2 / 3) < 1e-9
        assert abs(metrics["f1_macro"] - (2 / 3 + 0.8) / 2) < 1e-9

    def test_kappa_spaces_the_weights_over_every_class(self):
        from sklearn.metrics import cohen_kappa_score

        y_true, y_pred = [0, 2, 3, 3, 2, 0], [0, 3, 3, 2, 2, 2]
        task = _make_task(nb_classes=4)
        preds = torch.tensor(y_pred)

        metrics = task.compute_metrics({
            "preds": preds,
            "probs": torch.nn.functional.one_hot(preds, 4).float(),
            "targets": torch.tensor(y_true),
        })

        assert metrics["kappa"] == cohen_kappa_score(
            y_true, y_pred, weights="quadratic", labels=[0, 1, 2, 3]
        )
