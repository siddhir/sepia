import numpy as np
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    cohen_kappa_score,
    f1_score,
    roc_auc_score,
)

from sepia.heads.attention_based_mil import ABMILHead
from sepia.tasks.mixins import ClassificationHeadMixin, MILBagTaskMixin


class WSIClassificationTask(MILBagTaskMixin, ClassificationHeadMixin):
    """Classify pre-extracted slide bags with an ABMIL head.

    The data and classification mixins supply inputs, loss and label
    processing; this task explicitly owns its metric set.
    """

    head_class = ABMILHead

    def __init__(self, max_tiles: int, head_config: dict, device: str = "cpu"):
        super().__init__()

        self.loss = None
        self.class_weights = None
        self.nb_classes = None

        self.label_to_idx = None
        self.idx_to_label = None

        self.device = device
        self.max_tiles = max_tiles
        self.head_config = head_config

    def compute_metrics(self, outputs: dict) -> dict:
        """Score CPU outputs with accuracy, balanced accuracy and F1 variants.

        `f1` is positive-class F1 for binary tasks, macro F1 otherwise.
        Binary tasks add AUROC (NaN for single-class targets); multiclass
        tasks add weighted F1 and quadratic-weighted kappa.
        """
        y_pred = outputs["preds"].numpy()
        probs = outputs["probs"].numpy()
        y_true = outputs["targets"].numpy()

        metrics = {}

        # Balanced accuracy averages recall; macro F1 also includes precision.
        metrics["accuracy"] = accuracy_score(y_true, y_pred)
        metrics["balanced_accuracy"] = balanced_accuracy_score(y_true, y_pred)
        metrics["f1_macro"] = f1_score(y_true, y_pred, average="macro")
        # `f1` means what it means in TileClassificationTask: the positive
        # class's F1 on a binary task, macro F1 otherwise.
        metrics["f1"] = (
            f1_score(y_true, y_pred)
            if self.nb_classes == 2
            else metrics["f1_macro"]
        )

        if self.nb_classes == 2:
            if len(np.unique(y_true)) > 1:
                metrics["auroc"] = roc_auc_score(y_true, probs)

            else:
                metrics["auroc"] = float("nan")

        else:
            assert self.nb_classes is not None, "call setup() before scoring"
            metrics["f1_weighted"] = f1_score(
                y_true, y_pred, average="weighted"
            )
            # `labels=` so a class absent from both targets and predictions
            # keeps its place in the quadratic weight spacing.
            metrics["kappa"] = cohen_kappa_score(
                y_true,
                y_pred,
                weights="quadratic",
                labels=list(range(self.nb_classes)),
            )

        return metrics
