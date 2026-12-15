"""Scalar regression on slide bags of pre-extracted tile features.

Uses the MIL data mixin with regression's bare `DatasetStats`, rather
than classification's `LabelStats` class-count and vocabulary contract.
"""

from sepia.heads.attention_based_mil import ABMILHead
from sepia.tasks.mixins import (
    MILBagTaskMixin,
    RegressionHeadMixin,
    regression_metrics,
)


class WSIRegressionTask(MILBagTaskMixin, RegressionHeadMixin):
    """Regress one scalar per slide with ABMIL and an optional output activation.

    `max_tiles` bounds each bag. The regression mixin overrides any
    `head_config["nb_classes"]` to 1; this task owns the metric set.
    """

    head_class = ABMILHead

    def __init__(
        self,
        max_tiles: int,
        head_config: dict,
        device: str = "cpu",
        output_activation: str | None = None,
    ):
        super().__init__()

        self.loss = None
        self.device = device
        self.max_tiles = max_tiles
        self.head_config = head_config
        self.output_activation = output_activation

    def compute_metrics(self, outputs: dict) -> dict:
        """Return MAE, RMSE, R² and Spearman from CPU `preds` and `targets`.

        No quadratic kappa: LysTo's lymphocyte-count bins do not apply to
        percentage targets, and no replacement binning is invented here.
        Spearman is this task's primary metric in `leaderboard/ranking.py`.
        """
        return regression_metrics(outputs)
