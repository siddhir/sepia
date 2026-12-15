"""Scalar regression on pre-extracted tile features, with optional binned kappa."""

from collections.abc import Sequence

import numpy as np
from sklearn.metrics import cohen_kappa_score

from sepia.heads.mlp import MLPHead
from sepia.tasks.mixins import (
    RegressionHeadMixin,
    TileFeatureTaskMixin,
    regression_metrics,
)

# Quadratic weighted kappa bins, matching the LysTo challenge's published
# binning: 0, 1-5, 6-10, 11-20, 21-50, 51+. These are *lymphocyte-count*
# bins and only make sense for a count-valued target -- a dataset whose
# target lives on a different scale (e.g. a 0-100 IHC percentage) must
# either pass its own edges or disable the metric with
# `qwk_bin_edges=None`, rather than silently inheriting these.
QWK_BIN_EDGES = (0, 1, 6, 11, 21, 51)


def _digitize_counts(
    values: np.ndarray, bin_edges: Sequence[float] = QWK_BIN_EDGES
) -> np.ndarray:
    """Quantize counts after nearest-integer rounding (`np.rint`, half-to-even).

    Rounding avoids asymmetric bins for continuous predictions around an
    integer edge (e.g. 5.9 and 6.1 both map with count 6). Values below
    the first edge, including negatives, remain in bin 0.
    """
    return np.digitize(np.rint(values), list(bin_edges[1:]), right=False)


class TileRegressionTask(TileFeatureTaskMixin, RegressionHeadMixin):
    """Regress one scalar per tile with an MLP and optional quadratic kappa.

    Mixins supply feature inputs and activated MSE loss; this task owns
    its metric set. `qwk_bin_edges` defaults to LysTo lymphocyte-count
    bins. Supply appropriate edges for other scales or None to omit QWK
    (e.g. for a 0–100 IHC percentage without a defensible binning).
    """

    head_class = MLPHead

    def __init__(
        self,
        head_config: dict,
        device: str = "cpu",
        qwk_bin_edges: Sequence[float] | None = QWK_BIN_EDGES,
        output_activation: str | None = None,
    ):
        super().__init__()

        self.loss = None
        self.device = device
        self.head_config = head_config
        self.qwk_bin_edges = qwk_bin_edges
        self.output_activation = output_activation

    def compute_metrics(self, outputs: dict) -> dict:
        """Return MAE, RMSE, R², Spearman and, when bin edges are set, QWK.

        `outputs` contains CPU tensor `preds` and `targets`; QWK operates on
        their quantized bins.
        """
        metrics = regression_metrics(outputs)

        if self.qwk_bin_edges is not None:
            y_pred = outputs["preds"].numpy()
            y_true = outputs["targets"].numpy()
            y_true_bins = _digitize_counts(y_true, self.qwk_bin_edges)
            y_pred_bins = _digitize_counts(y_pred, self.qwk_bin_edges)
            # Every bin keeps its place in the weight spacing, occupied or not.
            metrics["qwk"] = cohen_kappa_score(
                y_true_bins,
                y_pred_bins,
                weights="quadratic",
                labels=list(range(len(self.qwk_bin_edges))),
            )

        return metrics
