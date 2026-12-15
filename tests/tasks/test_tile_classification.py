import torch

from sepia.datasets.statistics import LabelStats
from sepia.tasks.tile_classification import TileClassificationTask


def _make_task(nb_classes: int) -> TileClassificationTask:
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


class TestProbsToPreds:
    def test_binary_threshold(self):
        task = _make_task(nb_classes=2)
        probs = torch.tensor([0.2, 0.7, 0.5, 0.51])
        preds = task.probs_to_preds(probs)
        assert torch.equal(preds, torch.tensor([0.0, 1.0, 0.0, 1.0]))

    def test_multiclass_argmax(self):
        task = _make_task(nb_classes=3)
        probs = torch.tensor([[0.7, 0.2, 0.1], [0.1, 0.1, 0.8]])
        preds = task.probs_to_preds(probs)
        assert torch.equal(preds, torch.tensor([0, 2]))

    def test_postprocess_uses_probs_to_preds(self):
        task = _make_task(nb_classes=2)
        logits = torch.tensor([[-2.0], [2.0]])
        batch = {"label": torch.tensor([0.0, 1.0])}
        outputs = task.postprocess(logits=logits, batch=batch)
        assert torch.equal(
            outputs["preds"], task.probs_to_preds(outputs["probs"])
        )


# HER2 0/1+/2+/3+ with 1+ absent from both targets and predictions: without
# `labels=` scikit-learn infers {0, 2, 3} and spaces the quadratic weights
# over three steps instead of four.
Y_TRUE_NO_1 = [0, 2, 3, 3, 2, 0]
Y_PRED_NO_1 = [0, 3, 3, 2, 2, 2]


def _kappa_with_all_labels() -> float:
    from sklearn.metrics import cohen_kappa_score

    return cohen_kappa_score(
        Y_TRUE_NO_1, Y_PRED_NO_1, weights="quadratic", labels=[0, 1, 2, 3]
    )


class TestMulticlassMetricsWithAnAbsentClass:
    def _metrics(self):
        task = _make_task(nb_classes=4)
        preds = torch.tensor(Y_PRED_NO_1)
        return task.compute_metrics({
            "preds": preds,
            "probs": torch.nn.functional.one_hot(preds, 4).float(),
            "targets": torch.tensor(Y_TRUE_NO_1),
        })

    def test_kappa_spaces_the_weights_over_every_class(self):
        from sklearn.metrics import cohen_kappa_score

        inferred = cohen_kappa_score(
            Y_TRUE_NO_1, Y_PRED_NO_1, weights="quadratic"
        )
        assert _kappa_with_all_labels() != inferred

        assert self._metrics()["kappa"] == _kappa_with_all_labels()

    def test_auroc_is_undefined_rather_than_raising(self):
        import math

        assert math.isnan(self._metrics()["auroc"])
