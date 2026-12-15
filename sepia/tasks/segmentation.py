import torch
import torch.nn as nn
import torch.nn.functional as F

from sepia.datasets.statistics import DatasetStats
from sepia.heads.unet_decoder import UNetDecoderHead
from sepia.tasks.loss import CombinedLoss, DiceLoss
from sepia.tasks.mixins import ImageInputTaskMixin
from sepia.transforms.augmentation import default_dense_augmentation
from sepia.transforms.base import Compose, TaskTransform, Transform
from sepia.transforms.structural import BinaryMask, RequireMinSize
from sepia.utils import filter_config_parameters


class SegmentationTask(ImageInputTaskMixin):
    """Online semantic segmentation with a UNet decoder over backbone features.

    head_config supplies encoder_channels, decoder_channels and nb_classes.
    Two classes use one foreground logit with BCE + Dice; more use CE + Dice
    with channel 0 as background. loss_weights are normalized by their sum.
    loss_pos_weight affects binary BCE only; multi-class class_weights must
    span nb_classes and weight both CE and Dice. dice_ignore_empty is binary
    only and excludes empty images from Dice, not BCE or optimizer stepping.

    Interpolate decoder logits bilinearly to the target mask for loss and
    scoring, uniformly across backbones. target_size is a minimum input size,
    not a resize request. Augmentation moves image and mask together.
    """

    #: Runner requires these roles so image and semantic mask augment together.
    AUGMENTED_TARGET_KEYS: dict[str, str | bool | tuple[str, ...]] = {
        "MASK_KEY": "mask",
        "MASK_SEMANTIC": True,
    }

    def __init__(
        self,
        head_config: dict,
        target_size: tuple[int, int] = (224, 224),
        loss_weights: tuple[float, float] = (
            0.5,
            0.5,
        ),  # (BCE/CE weight, Dice weight)
        loss_pos_weight: float | None = None,
        class_weights: list[float] | None = None,
        dice_ignore_empty: bool = False,
        use_augmentations: bool = True,
        device: str = "cpu",
    ):
        super().__init__()
        self.use_augmentations = use_augmentations
        self.device = device

        self.head_config = head_config
        self.target_size = target_size

        self.nb_classes: int = head_config["nb_classes"]

        if self.nb_classes < 2:
            raise ValueError(f"nb_classes must be >= 2, got {self.nb_classes}.")

        if dice_ignore_empty and self.nb_classes > 2:
            raise ValueError(
                "dice_ignore_empty=True is only supported for binary "
                f"segmentation (nb_classes == 2); got nb_classes="
                f"{self.nb_classes}. The all-empty-batch skip has no "
                "well-defined meaning across more than one foreground "
                "class."
            )

        if self.nb_classes == 2:
            pos_weight = (
                torch.tensor([loss_pos_weight], dtype=torch.float32)
                if loss_pos_weight is not None
                else None
            )
            self.loss = CombinedLoss(
                losses=[
                    nn.BCEWithLogitsLoss(pos_weight=pos_weight),
                    DiceLoss(smooth=1.0, ignore_empty=dice_ignore_empty),
                ],
                weights=list(loss_weights),
            ).to(device)

        else:
            if class_weights is not None:
                if len(class_weights) != self.nb_classes:
                    raise ValueError(
                        f"class_weights has {len(class_weights)} entries, "
                        f"expected nb_classes={self.nb_classes}."
                    )
                weight = torch.tensor(class_weights, dtype=torch.float32)
            else:
                weight = None
            self.loss = CombinedLoss(
                losses=[
                    nn.CrossEntropyLoss(weight=weight),
                    DiceLoss(smooth=1.0, class_weights=weight),
                ],
                weights=list(loss_weights),
            ).to(device)

    def setup(self, stats: DatasetStats):
        """Accept dataset statistics; class weights come from configuration, not stats."""
        super().setup(stats)

    def get_initial_transform(self) -> Transform | None:
        """Reject undersized tiles without padding/resizing; binarize masks for two classes."""
        transforms: list[Transform] = [
            RequireMinSize(target_size=self.target_size)
        ]
        if self.nb_classes == 2:
            transforms.append(BinaryMask())
        return Compose(transforms)

    def get_augmentations_transform(self) -> TaskTransform | None:
        """Return shared dense D4/image-photometry augmentation, or None if disabled.

        The dataset moves image and mask together on the raw tile before the model
        transform; photometry affects only the image.
        """
        if not self.use_augmentations:
            return None
        return TaskTransform(augmentation=default_dense_augmentation())

    def build_head(self) -> nn.Module:
        """Return UNetDecoderHead; binary segmentation uses one output channel."""
        cfg = dict(self.head_config)

        if self.nb_classes == 2:
            cfg["nb_classes"] = 1

        cfg = filter_config_parameters(config=cfg, class_type=UNetDecoderHead)
        return UNetDecoderHead(**cfg)

    @staticmethod
    def _interpolate_to_target(
        logits: torch.Tensor,
        target: torch.Tensor,
    ) -> torch.Tensor:
        """Map (B, C, H', W') logits to a (B, H, W) target's spatial size.

        Use bilinear align_corners=False uniformly across backbones; return logits
        unchanged when sizes already agree.
        """
        target_hw = target.shape[-2:]
        if logits.shape[-2:] != target_hw:
            logits = F.interpolate(
                logits,
                size=target_hw,
                mode="bilinear",
                align_corners=False,
            )
        return logits

    def compute_loss(self, logits: torch.Tensor, batch: dict) -> torch.Tensor:
        """Return scalar BCE/CE + Dice loss after resizing logits to batch['mask'].

        Binary logits (B, 1, H, W) become (B, H, W) with float targets;
        multi-class logits retain channels and use integer target indices.
        """
        targets = batch["mask"]
        logits = self._interpolate_to_target(logits, targets)

        if self.nb_classes == 2:
            logits = logits.squeeze(1)
            targets = targets.float()

        return self.loss(logits, targets)

    def postprocess(self, logits: torch.Tensor, batch: dict) -> dict:
        """Return int64 tp/fp/fn (B, C) counts, one row per sample_id.

        Resize logits to mask resolution. Binary C=1 uses sigmoid > 0.5 and also
        returns pred_pos/pixel_total (B, 1); multi-class C=nb_classes uses the
        largest class logit. Preserve the sample axis for paired comparisons while
        storing O(N*C) counts rather than full pixel maps.
        """
        logits = self._interpolate_to_target(logits, batch["mask"])
        targets = batch["mask"].long()  # (B, H, W)
        nb_samples = targets.shape[0]

        if self.nb_classes == 2:
            probs = torch.sigmoid(logits.squeeze(1))
            preds = probs > 0.5  # (B, H, W) bool
            targets_bool = targets.bool()

            # Keep one row per sample; reduce pixels only.
            tp = (preds & targets_bool).flatten(1).sum(1, keepdim=True)
            fp = (preds & ~targets_bool).flatten(1).sum(1, keepdim=True)
            fn = (~preds & targets_bool).flatten(1).sum(1, keepdim=True)

            pred_pos = preds.flatten(1).sum(1, keepdim=True)
            # Match the per-sample pred_pos rows so their summed ratio stays correct.
            pixel_total = torch.full(
                (nb_samples, 1),
                preds[0].numel() if nb_samples else 0,
                dtype=torch.int64,
                device=preds.device,
            )
        else:
            preds = logits.softmax(dim=1).argmax(dim=1)  # (B, H, W)
            n = self.nb_classes

            preds_oh = F.one_hot(preds, n).bool()  # (B, H, W, n)
            targets_oh = F.one_hot(targets, n).bool()  # (B, H, W, n)

            # (B, H, W, n) -> (B, H*W, n), summed over pixels -> (B, n).
            tp = (preds_oh & targets_oh).reshape(nb_samples, -1, n).sum(1)
            fp = (preds_oh & ~targets_oh).reshape(nb_samples, -1, n).sum(1)
            fn = (~preds_oh & targets_oh).reshape(nb_samples, -1, n).sum(1)

            pred_pos = None
            pixel_total = None

        out = {"tp": tp, "fp": fp, "fn": fn}
        if pred_pos is not None:
            out["pred_pos"] = pred_pos
            out["pixel_total"] = pixel_total
        return out

    def compute_metrics(self, outputs: dict) -> dict:
        """Sum (N, C) counts before computing Dice/IoU with epsilon 1e-8.

        Binary output is dice/iou and optional pred_fg_rate. Multi-class macro
        Dice/IoU exclude background and classes absent from both GT and predictions;
        empty foreground support yields 0. dice_weighted uses GT pixel support.
        """
        tp = outputs["tp"].sum(0).float()
        fp = outputs["fp"].sum(0).float()
        fn = outputs["fn"].sum(0).float()

        dice_per_class = 2 * tp / (2 * tp + fp + fn + 1e-8)
        iou_per_class = tp / (tp + fp + fn + 1e-8)

        if self.nb_classes == 2:
            metrics = {
                "dice": dice_per_class[0].item(),
                "iou": iou_per_class[0].item(),
            }
            if "pred_pos" in outputs and "pixel_total" in outputs:
                pred_pos = outputs["pred_pos"].sum(0).float()
                pixel_total = outputs["pixel_total"].sum(0).float()
                metrics["pred_fg_rate"] = (pred_pos / pixel_total.clamp(min=1))[
                    0
                ].item()
            return metrics

        # Exclude background and unsupported classes from foreground macro metrics.
        tp, fp, fn = tp[1:], fp[1:], fn[1:]
        dice_per_class, iou_per_class = dice_per_class[1:], iou_per_class[1:]
        support = tp + fn  # true positive + false negative = actual class count
        total = support.sum().clamp(min=1e-8)
        has_support = (tp + fp + fn) > 0
        dice_macro = (
            dice_per_class[has_support].mean().item()
            if has_support.any()
            else 0.0
        )
        iou_macro = (
            iou_per_class[has_support].mean().item()
            if has_support.any()
            else 0.0
        )
        return {
            "dice": dice_macro,
            "iou": iou_macro,
            "dice_weighted": (dice_per_class * support / total).sum().item(),
        }
