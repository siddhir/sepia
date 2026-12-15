import numpy as np
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    cohen_kappa_score,
    f1_score,
    roc_auc_score,
)

from sepia.heads.mlp import MLPHead
from sepia.tasks.mixins import ClassificationHeadMixin, TileFeatureTaskMixin


class TileClassificationTask(TileFeatureTaskMixin, ClassificationHeadMixin):
    """Classify pre-extracted tile vectors with an MLP head.

    The data and classification mixins supply inputs, loss and label
    processing; this task explicitly owns its metric set.
    """

    head_class = MLPHead

    def __init__(self, head_config: dict, device: str = "cpu"):
        super().__init__()

        self.loss = None
        self.class_weights = None
        self.nb_classes = None

        self.label_to_idx = None
        self.idx_to_label = None

        self.device = device
        self.head_config = head_config

    def compute_metrics(self, outputs: dict) -> dict:
        """Score CPU outputs: accuracy, balanced accuracy, F1 and AUROC.

        Binary F1 scores the positive class. Multiclass F1 is macro-averaged;
        multiclass AUROC uses macro one-vs-one and requires every class.
        Multiclass outputs also report quadratic-weighted kappa.
        """
        y_pred = outputs["preds"].numpy()
        probs = outputs["probs"].numpy()
        y_true = outputs["targets"].numpy()

        metrics = {}

        metrics["accuracy"] = accuracy_score(y_true, y_pred)
        metrics["balanced_accuracy"] = balanced_accuracy_score(y_true, y_pred)

        if self.nb_classes == 2:
            if len(np.unique(y_true)) > 1:
                metrics["auroc"] = roc_auc_score(y_true, probs)

            else:
                metrics["auroc"] = float("nan")

            metrics["f1"] = f1_score(y_true, y_pred)

        else:
            assert self.nb_classes is not None, "call setup() before scoring"
            labels = list(range(self.nb_classes))
            # One-vs-one AUROC needs every class in the targets; with one
            # absent it is undefined (and scikit-learn raises), like the
            # binary single-class case.
            if len(np.unique(y_true)) == self.nb_classes:
                metrics["auroc"] = roc_auc_score(
                    y_true,
                    probs,
                    multi_class="ovo",
                    average="macro",
                    labels=labels,
                )
            else:
                metrics["auroc"] = float("nan")
            metrics["f1"] = f1_score(y_true, y_pred, average="macro")
            # Quadratic kappa should be primary only for ordinal targets
            # (HER2 0/1+/2+/3+), not nominal ones (MIHIC tissue types).
            # Explicit labels preserve absent classes in the weight spacing.
            metrics["kappa"] = cohen_kappa_score(
                y_true, y_pred, weights="quadratic", labels=labels
            )

        return metrics
