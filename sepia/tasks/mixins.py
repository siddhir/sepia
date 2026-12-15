"""Partial task implementations with disjoint data and head responsibilities.

Each mixin subclasses `BaseTask`: placing `BaseTask` before a mixin is
rejected by Python's C3 method resolution, rather than shadowing its hooks.
`TileFeatureTaskMixin` and `MILBagTaskMixin` have disjoint methods from the
head mixins; classification/regression tasks combine one of each. Dense tasks
use `ImageInputTaskMixin` without a head mixin: both define
`get_final_transform`.

All mixins remain abstract and leave `compute_metrics` to concrete tasks.
Regression tasks explicitly call the shared `regression_metrics` function.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import spearmanr
from sklearn.metrics import mean_absolute_error, r2_score

from sepia.datasets.benchmark import DatasetStats, StatsComputer
from sepia.datasets.statistics import LabelsStatsComputer, LabelStats
from sepia.tasks.base import BaseTask
from sepia.transforms.base import Compose, TaskTransform, Transform
from sepia.transforms.label import LabelEncoderTransform
from sepia.transforms.structural import Permute, Scale, SlideStructuralTransform
from sepia.utils import filter_config_parameters


class TileFeatureTaskMixin(BaseTask):
    """Supply one pre-extracted feature vector per sample.

    Owns only `apply_model_transform` and `get_model_inputs`.
    """

    @property
    def apply_model_transform(self) -> bool:
        # Image normalization must not be applied to encoded features.
        return False

    def get_model_inputs(self, batch: dict) -> dict:
        """Return head features of shape (B, D) from the batch."""
        return {"features": batch["features"]}


class MILBagTaskMixin(BaseTask):
    """Supply fixed-size slide bags and their padding masks.

    `SlideStructuralTransform` samples/pads each slide to `max_tiles`.
    Owns only model-transform suppression, structural preprocessing and
    model inputs; it leaves head, loss and metrics to other components.
    """

    max_tiles: int

    @property
    def apply_model_transform(self) -> bool:
        # Image normalization must not be applied to encoded features.
        return False

    def get_initial_transform(self) -> Transform | None:
        """Sample/pad each slide to a fixed bag with the configured tile limit."""
        return SlideStructuralTransform(
            max_tiles=self.max_tiles,
            strategy="random",
            pad_value=0.0,
            seed=42,
        )

    def get_model_inputs(self, batch: dict) -> dict:
        """Return (B, T, D) features and (B, T) masks: 1 valid, 0 padding.

        Prefer the batch mask; otherwise infer padding from all-zero features.
        """
        features = batch["features"]

        masks = batch.get("mask")
        if masks is None:
            masks = (features.abs().sum(dim=-1) > 0).long()

        return {"features": features, "masks": masks}


class ImageInputTaskMixin(BaseTask):
    """Supply raw pixels, retaining `BaseTask`'s model normalization.

    Owns only `get_model_inputs` and `get_final_transform`.
    """

    def get_model_inputs(self, batch: dict) -> dict:
        """Return raw images as the backbone's `x` argument."""
        return {"x": batch["image"]}

    def get_final_transform(self) -> TaskTransform | None:
        """Scale images to float and permute HWC to CHW.

        The transform is image-only: `Scale` would cast a mask to int64 and
        `Permute` leaves masks untouched, so float targets must bypass it.
        Point-detection heatmaps and ground-truth points take that bypass.
        """
        return TaskTransform(transform=Compose([Scale(), Permute()]))


class ClassificationHeadMixin(BaseTask):
    """Share label encoding, loss and postprocessing for feature classifiers.

    Concrete tasks choose `head_class` (MLP or ABMIL) and own their metric
    set; this mixin deliberately leaves `compute_metrics` abstract.
    """

    head_class: type[nn.Module]

    device: str
    head_config: dict
    loss: nn.Module | None
    class_weights: torch.Tensor | None
    nb_classes: int | None
    label_to_idx: dict | None
    idx_to_label: list | None

    @property
    def stats_computer(self) -> StatsComputer:
        """Collect label vocabulary, class counts and class weights."""
        return LabelsStatsComputer()

    def setup(self, stats: DatasetStats):
        """Initialize label encoding and loss from `LabelStats`.

        Binary tasks use BCE with pos_weight = weight[1]/weight[0] when
        weights exist; multiclass tasks use weighted cross-entropy.
        """
        if not isinstance(stats, LabelStats):
            raise TypeError(
                f"{type(self).__name__} requires LabelStats, "
                f"got {type(stats).__name__}"
            )

        self.class_weights = stats.class_weights
        self.nb_classes = stats.nb_classes

        self.label_to_idx = stats.label_to_idx
        self.idx_to_label = stats.idx_to_label

        assert self.nb_classes is not None
        if self.nb_classes == 2:
            if self.class_weights is not None:
                pos_weight = self.class_weights[1] / self.class_weights[0]
                self.loss = nn.BCEWithLogitsLoss(pos_weight=pos_weight).to(
                    self.device
                )

            else:
                self.loss = nn.BCEWithLogitsLoss()

        elif self.nb_classes > 2:
            weight = self.class_weights
            self.loss = nn.CrossEntropyLoss(weight=weight).to(self.device)

        else:
            raise ValueError(f"nb_classes must be >= 2, got {self.nb_classes}.")

        super().setup(stats)

    def get_final_transform(self) -> TaskTransform | None:
        """Encode labels after setup, leaving (D,) tile or (T, D) MIL features intact."""
        if not self.is_setup:
            raise RuntimeError(
                "Task must be setup with dataset statistics "
                "before accessing transforms. "
                "Call task.setup(stats) first."
            )

        label_processor: Transform | None = None
        if self.label_to_idx is not None:
            label_processor = LabelEncoderTransform(self.label_to_idx)

        return TaskTransform(
            label_processor=label_processor,
        )

    def build_head(self) -> nn.Module:
        """Build the configured head after setup, checking the dataset class count.

        Binary classification uses one logit; multiclass uses `nb_classes`.
        """
        if self.nb_classes is None:
            raise RuntimeError("nb_classes not set. Call setup() first.")

        cfg = dict(self.head_config)
        if "nb_classes" in cfg and cfg["nb_classes"] != self.nb_classes:
            raise RuntimeError(
                f"Number of classes {self.nb_classes} "
                f"does not match expected value {cfg['nb_classes']}."
            )

        cfg["nb_classes"] = 1 if self.nb_classes == 2 else self.nb_classes

        cfg = filter_config_parameters(config=cfg, class_type=self.head_class)
        return self.head_class(**cfg)

    def compute_loss(self, logits: torch.Tensor, batch: dict) -> torch.Tensor:
        """Apply the configured loss to logits and batch labels, after setup.

        Binary (B, 1) logits are squeezed to (B,) and labels cast to float.
        """
        if self.loss is None:
            raise RuntimeError(
                "Task.setup() must be called before compute_loss."
            )

        targets = batch["label"]
        if self.nb_classes == 2:
            logits = logits.squeeze(-1)
            targets = targets.float()

        return self.loss(logits, targets)

    def postprocess(self, logits: torch.Tensor, batch: dict) -> dict:
        """Return probabilities, predictions and batch labels as targets.

        Binary probabilities are (B,) via sigmoid; multiclass probabilities
        are (B, nb_classes) via softmax.
        """
        if self.nb_classes == 2:
            probs = torch.sigmoid(logits).squeeze(1)
        else:
            probs = logits.softmax(dim=1)

        preds = self.probs_to_preds(probs)

        return {"probs": probs, "preds": preds, "targets": batch["label"]}

    def probs_to_preds(self, probs: torch.Tensor) -> torch.Tensor:
        """Threshold binary (B,) probabilities strictly above 0.5, else use argmax.

        Multiclass probabilities have shape (B, nb_classes).
        """
        if self.nb_classes == 2:
            return (probs > 0.5).float()
        return probs.argmax(dim=1)


class RegressionHeadMixin(BaseTask):
    """Share scalar MSE regression and optional output activation.

    The concrete task chooses MLP or ABMIL; either emits one raw scalar.
    ABMIL's softmax normalizes attention over tiles, not the prediction.
    `_activate` alone constrains the output range. Concrete tasks own
    `compute_metrics` and explicitly call `regression_metrics`.
    """

    head_class: type[nn.Module]

    device: str
    head_config: dict
    loss: nn.Module | None
    output_activation: str | None

    def setup(self, stats: DatasetStats):
        """Initialize MSE loss; regression needs no class weights or label encoding.

        The inherited statistics computer supplies a bare `DatasetStats`.
        """
        self.loss = nn.MSELoss().to(self.device)
        super().setup(stats)

    def get_final_transform(self) -> TaskTransform | None:
        """Leave numeric targets and pre-extracted (D,) or (T, D) features intact."""
        return TaskTransform()

    def build_head(self) -> nn.Module:
        """Build the configured head, forcing one raw scalar output."""
        cfg = dict(self.head_config)
        cfg["nb_classes"] = 1  # single raw scalar output, no activation.

        cfg = filter_config_parameters(config=cfg, class_type=self.head_class)
        return self.head_class(**cfg)

    def _activate(self, logits: torch.Tensor) -> torch.Tensor:
        """Apply the same output-range mapping during training and evaluation.

        Evaluation-only clamping would change MAE and tie negative values,
        affecting Spearman ranks. Softplus gives a smooth nonnegative output
        without an upper bound; ReLU also enforces nonnegativity. None keeps
        the raw scalar, including negatives.

        The percentage/count configs choose softplus for targets bounded
        below by zero and unbounded in practice above: it is smooth
        everywhere and, unlike a scaled sigmoid, does not saturate near
        the top of the range.
        """
        if self.output_activation is None:
            return logits
        if self.output_activation == "softplus":
            return F.softplus(logits)
        if self.output_activation == "relu":
            return F.relu(logits)
        raise ValueError(
            f"Unknown output_activation {self.output_activation!r}; "
            "expected 'softplus', 'relu' or None."
        )

    def compute_loss(self, logits: torch.Tensor, batch: dict) -> torch.Tensor:
        """Return MSE between activated (B, 1) logits and scalar batch labels."""
        if self.loss is None:
            raise RuntimeError(
                "Task.setup() must be called before compute_loss."
            )

        preds = self._activate(logits).squeeze(-1)
        targets = batch["label"].float()
        return self.loss(preds, targets)

    def postprocess(self, logits: torch.Tensor, batch: dict) -> dict:
        """Return activated predictions and batch targets, each (B,).

        The activation matches training; with None, predictions stay raw.
        Any metric quantization is separate from this output mapping.
        """
        preds = self._activate(logits).squeeze(-1)
        return {"preds": preds, "targets": batch["label"]}


def regression_metrics(outputs: dict) -> dict:
    """Return MAE, RMSE, R² and Spearman correlation from CPU tensor outputs.

    `outputs` contains scalar `preds` and `targets`. Kept as a function so
    each concrete task explicitly chooses its reported metric set.
    """
    y_pred = outputs["preds"].numpy()
    y_true = outputs["targets"].numpy()

    mae = mean_absolute_error(y_true, y_pred)
    rmse = float(((y_true - y_pred) ** 2).mean() ** 0.5)
    r2 = r2_score(y_true, y_pred)
    spearman = spearmanr(y_true, y_pred).correlation

    return {
        "mae": mae,
        "rmse": rmse,
        "r2": r2,
        "spearman": spearman,
    }
