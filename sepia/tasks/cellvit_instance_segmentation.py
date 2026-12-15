"""CellViT NP/HV/NC branches with HV-guided watershed and shared instance metrics.

ImageInputTaskMixin supplies image handling. Unlike SegmentationTask, loss
and decoding consume a branch dictionary and targets derived from aligned
instance/class maps. Initial size checks and dense augmentation remain in
step with the other dense tasks; PQ matching is shared with
instance_segmentation so both head variants use the same scoring rules.
"""

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from loguru import logger
from scipy import ndimage as ndi
from skimage.segmentation import watershed

from sepia.datasets.statistics import DatasetStats
from sepia.heads.cellvit import CellViTHead
from sepia.tasks.instance_segmentation import (
    _BINARY_CLASS_NAMES,
    _gt_instance_classes,
    _relabel_by_class,
    compute_panoptic_quality_metrics,
    ignore_label_map,
    ignored_nuclei,
    score_one_class,
    upsample_label_map_nearest,
)
from sepia.tasks.loss import CombinedLoss, DiceLoss, HVLoss
from sepia.tasks.mixins import ImageInputTaskMixin
from sepia.tasks.segmentation import SegmentationTask
from sepia.transforms.augmentation import default_dense_augmentation
from sepia.transforms.base import Compose, TaskTransform, Transform
from sepia.transforms.structural import RequireMinSize
from sepia.utils import filter_config_parameters

# NC/class_map: 0=background, foreground from 1; metric column = NC value - 1.
_NC_BACKGROUND = 0


def derive_hv_maps(instance_map: np.ndarray) -> np.ndarray:
    """Return float32 (2, H, W) H/V offsets from a 0-background instance label map.

    Normalize each instance's x and y offsets from its centroid independently
    by the largest absolute offset on that axis, giving [-1, 1]. Background
    and degenerate axes are zero; channel 0 is horizontal, 1 vertical.
    """
    h, w = instance_map.shape
    hv_map = np.zeros((2, h, w), dtype=np.float32)

    for instance_id in np.unique(instance_map):
        if instance_id == 0:
            continue

        ys, xs = np.nonzero(instance_map == instance_id)
        centroid_y = ys.mean()
        centroid_x = xs.mean()

        dy = ys - centroid_y
        dx = xs - centroid_x

        max_dy = np.abs(dy).max()
        max_dx = np.abs(dx).max()

        normalized_dy = dy / max_dy if max_dy > 0 else np.zeros_like(dy)
        normalized_dx = dx / max_dx if max_dx > 0 else np.zeros_like(dx)

        hv_map[0, ys, xs] = normalized_dx
        hv_map[1, ys, xs] = normalized_dy

    return hv_map


def _sanitize_class_map(
    class_map: torch.Tensor, nc_classes: int
) -> torch.Tensor:
    """Replace out-of-range (B, H, W) classes by background 0 and log their values/count.

    Valid indices are [0, nc_classes). Zero is a safe CE/one_hot placeholder,
    not a training label for invalid pixels: loss/scoring inspect the raw map
    to construct ignore regions before its invalid information is lost.
    """
    valid = (class_map >= 0) & (class_map < nc_classes)
    n_clamped = int((~valid).sum())
    if n_clamped:
        values = sorted({int(v) for v in class_map[~valid].unique()})
        pixel_label = "pixel" if n_clamped == 1 else "pixels"
        logger.debug(
            f"Clamped {n_clamped} {pixel_label} with out-of-range class "
            f"values {values} (valid: 0..{nc_classes - 1}) to background."
        )
    return torch.where(valid, class_map, torch.zeros_like(class_map))


# Masked losses must match DiceLoss/HVLoss when all pixels are kept.


def _masked_dice(
    dice: DiceLoss,
    logits: torch.Tensor,
    targets: torch.Tensor,
    keep: torch.Tensor,
) -> torch.Tensor:
    """Apply DiceLoss with keep==0 pixels removed from intersection and union.

    keep is (B, H, W) float {0, 1}; targets must be valid class indices even
    where masked. Preserve binary ignore_empty, multi-class weighting and
    background exclusion; all-empty binary batches return a connected zero.
    """
    if logits.dim() == 3:
        probs = torch.sigmoid(logits) * keep
        targets = targets.float() * keep
        if dice.ignore_empty:
            has_fg = targets.sum(dim=(1, 2)) > 0
            if not has_fg.any():
                return (probs * 0.0).sum()
            probs = probs[has_fg]
            targets = targets[has_fg]
        intersection = (probs * targets).sum(dim=(1, 2))
        union = probs.sum(dim=(1, 2)) + targets.sum(dim=(1, 2))
        score = (2.0 * intersection + dice.smooth) / (union + dice.smooth)
        return 1.0 - score.mean()

    num_classes = logits.shape[1]
    probs = F.softmax(logits, dim=1) * keep[:, None]
    one_hot = F.one_hot(targets.long(), num_classes=num_classes)
    one_hot = one_hot.permute(0, 3, 1, 2).float() * keep[:, None]
    intersection = (probs * one_hot).sum(dim=(2, 3))
    union = probs.sum(dim=(2, 3)) + one_hot.sum(dim=(2, 3))
    score = (2.0 * intersection + dice.smooth) / (union + dice.smooth)
    if not dice.exclude_background and dice.class_weights is None:
        return 1.0 - score.mean()
    per_class = score.mean(dim=0)
    weight = dice.class_weights
    if dice.exclude_background:
        per_class = per_class[1:]
        if weight is not None:
            weight = weight[1:]
    if weight is None:
        return 1.0 - per_class.mean()
    weight = weight.to(device=per_class.device, dtype=per_class.dtype)
    return 1.0 - (per_class * weight).sum() / weight.sum()


def _masked_hv_loss(
    hv_loss: HVLoss,
    pred_hv: torch.Tensor,
    target_hv: torch.Tensor,
    fg_mask: torch.Tensor,
    keep: torch.Tensor,
) -> torch.Tensor:
    """Apply HVLoss with denominators counting kept pixels and gradient mask fg*keep.

    keep must contain at least one pixel; the caller handles the empty case.
    Sobel still reads ignored values across kept-pixel borders. Keep four/two
    channel selection and lambda_grad identical to the unmasked loss.
    """
    k = keep[:, None]
    n_kept = keep.sum()
    mse = ((pred_hv - target_hv) ** 2 * k).sum() / (n_kept * pred_hv.shape[1])
    m = (fg_mask * keep)[:, None]
    pred_grad = hv_loss._sobel_gradients(pred_hv) * m
    target_grad = hv_loss._sobel_gradients(target_hv) * m
    if hv_loss.cross_terms_only:
        # Same channel selection as `HVLoss.forward`: grad_x(H), grad_y(V).
        c = pred_hv.shape[1]
        cross_idx = torch.tensor([0, 2 * c - 1], device=pred_grad.device)
        pred_grad = pred_grad.index_select(1, cross_idx)
        target_grad = target_grad.index_select(1, cross_idx)
    grad = ((pred_grad - target_grad) ** 2).sum() / (
        n_kept * pred_grad.shape[1]
    )
    return mse + hv_loss.lambda_grad * grad


def _interpolate_to_size(
    logits: torch.Tensor, size: tuple[int, int]
) -> torch.Tensor:
    """Resize BCHW logits bilinearly with align_corners=False; equal sizes pass through."""
    if tuple(logits.shape[-2:]) == tuple(size):
        return logits
    return F.interpolate(
        logits, size=tuple(size), mode="bilinear", align_corners=False
    )


def _remove_small_components(mask: np.ndarray, min_size: int) -> np.ndarray:
    """Return a bool mask retaining 4-connected components with size >=min_size.

    Use explicit ndi.label/counts to preserve strict-smaller removal semantics
    rather than a version-dependent skimage remove_small_objects/max_size API.
    """
    labeled, n_components = ndi.label(mask)
    if n_components == 0:
        return mask.astype(bool)
    sizes = np.bincount(labeled.ravel())
    keep = sizes >= min_size
    keep[0] = False  # background is never an object
    return keep[labeled]


def _minmax(a: np.ndarray) -> np.ndarray:
    return cv2.normalize(a, None, 0, 1, cv2.NORM_MINMAX, dtype=cv2.CV_32F)


def _hv_guided_instances(
    fg_mask: np.ndarray,
    hv: np.ndarray,
    nc_pred: np.ndarray,
    nb_classes: int = 2,
    min_object_size: int = 10,
    marker_opening_size: int = 3,
) -> tuple[np.ndarray, dict[int, int]]:
    """Return (instance_map, classes) with HoVer-Net's watershed.

    Follows `__proc_np_hv` of HoVer-Net (Graham et al., 2019) with CellViT's
    20x Sobel kernel (Hörst et al., 2024). Each instance takes its majority NC
    class (NC value - 1; lower class on ties, 0 without a foreground vote).
    """
    if min_object_size > 0:
        fg_mask = _remove_small_components(fg_mask, min_size=min_object_size)
    if not fg_mask.any():
        return np.zeros(fg_mask.shape, dtype=np.int64), {}

    blb = fg_mask.astype(np.float32)
    sobel_h = cv2.Sobel(_minmax(hv[0]), cv2.CV_64F, 1, 0, ksize=11)
    sobel_v = cv2.Sobel(_minmax(hv[1]), cv2.CV_64F, 0, 1, ksize=11)
    edge = np.maximum(1 - _minmax(sobel_h), 1 - _minmax(sobel_v)) - (1 - blb)
    edge = np.clip(edge, 0, None)
    dist = -cv2.GaussianBlur((1.0 - edge) * blb, (3, 3), 0)

    marker = ndi.binary_fill_holes(fg_mask & (edge < 0.4)).astype(np.uint8)
    if marker_opening_size > 0:
        kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (marker_opening_size, marker_opening_size)
        )
        marker = cv2.morphologyEx(marker, cv2.MORPH_OPEN, kernel)
    marker = marker.astype(bool)
    if min_object_size > 0:
        marker = _remove_small_components(marker, min_size=min_object_size)
    markers, _ = ndi.label(marker)
    instance_map = watershed(dist, markers=markers, mask=fg_mask)

    n_labels = int(instance_map.max()) + 1
    labels_flat = instance_map.ravel()
    nc_flat = nc_pred.ravel()

    # (nb_classes, n_labels) -- per-instance NC pixel count for each class.
    class_counts = np.stack([
        np.bincount(
            labels_flat[nc_flat == _NC_BACKGROUND + 1 + cls],
            minlength=n_labels,
        )
        for cls in range(nb_classes)
    ])
    total_counts = class_counts.sum(axis=0)

    classes: dict[int, int] = {}
    for instance_id in np.unique(instance_map):
        if instance_id == 0:
            continue
        classes[int(instance_id)] = (
            int(class_counts[:, instance_id].argmax())
            if total_counts[instance_id] > 0
            else 0
        )

    return instance_map, classes


class CellViTInstanceSegmentationTask(ImageInputTaskMixin):
    """Online NP/HV/NC instance segmentation with shared PQ or centroid-F1 scoring.

    head_config supplies encoder_channels, decoder_channels and nc_classes>=2,
    including background 0. class_names names the nc_classes-1 foreground
    columns; only the binary pair defaults to (negative, positive).

    Branch weights default to np:2, hv:1, nc:2 and are not normalized together.
    NP combines BCE/Dice equally; NC combines CE/Dice equally with the same
    full-alphabet class_weights. np_dice_ignore_empty affects NP Dice only.
    HV uses HVLoss with configurable gradient weight/two-term selection;
    nc_dice_exclude_background changes only NC Dice. See loss.py for reductions.

    Watershed sizes are pixel constants in its processing frame. Optional
    read-frame processing maps predictions back to GT before scoring.

    target_size is a minimum input size; instance/class maps follow image
    augmentation.
    """

    #: Runner requires both maps to follow image augmentation before loss/scoring.
    AUGMENTED_TARGET_KEYS: dict[str, str | bool | tuple[str, ...]] = {
        "EXTRA_SEMANTIC_KEYS": ("instance_map", "class_map"),
    }

    def __init__(
        self,
        head_config: dict,
        target_size: tuple[int, int] = (224, 224),
        loss_weights: dict[str, float] | None = None,
        hv_lambda_grad: float = 2.0,
        min_object_size: int = 10,
        marker_opening_size: int = 3,
        fg_threshold: float = 0.5,
        class_weights: list[float] | None = None,
        np_dice_ignore_empty: bool = False,
        hv_cross_terms_only: bool = False,
        nc_dice_exclude_background: bool = False,
        use_augmentations: bool = True,
        device: str = "cpu",
        class_names: tuple[str, ...] | list[str] | None = None,
    ):
        super().__init__()
        self.head_config = head_config
        self.target_size = target_size
        self.use_augmentations = use_augmentations
        self.device = device
        self.min_object_size = min_object_size
        self.marker_opening_size = marker_opening_size
        self.fg_threshold = fg_threshold

        self.nc_classes: int = head_config["nc_classes"]
        if self.nc_classes < 2:
            raise ValueError(f"nc_classes must be >= 2, got {self.nc_classes}.")

        #: Foreground classes: the NC alphabet minus background.
        self.nb_classes: int = self.nc_classes - 1
        if class_names is None:
            if self.nb_classes != len(_BINARY_CLASS_NAMES):
                raise ValueError(
                    f"nc_classes={self.nc_classes} implies "
                    f"{self.nb_classes} foreground classes, which has no "
                    "default naming -- pass class_names explicitly."
                )
            class_names = _BINARY_CLASS_NAMES
        if len(class_names) != self.nb_classes:
            raise ValueError(
                f"class_names has {len(class_names)} entries, expected "
                f"nc_classes - 1 = {self.nb_classes}: {class_names}."
            )
        self.class_names: tuple[str, ...] = tuple(class_names)

        self.loss_weights = loss_weights or {"np": 2.0, "hv": 1.0, "nc": 2.0}

        if class_weights is not None:
            if len(class_weights) != self.nc_classes:
                raise ValueError(
                    f"class_weights has {len(class_weights)} entries, "
                    f"expected nc_classes={self.nc_classes}."
                )
            nc_weight = torch.tensor(class_weights, dtype=torch.float32)
        else:
            nc_weight = None

        self.np_loss = CombinedLoss(
            losses=[
                nn.BCEWithLogitsLoss(),
                DiceLoss(smooth=1.0, ignore_empty=np_dice_ignore_empty),
            ],
            weights=[0.5, 0.5],
        ).to(device)
        self.hv_loss = HVLoss(
            lambda_grad=hv_lambda_grad, cross_terms_only=hv_cross_terms_only
        ).to(device)
        self.nc_loss = CombinedLoss(
            losses=[
                nn.CrossEntropyLoss(weight=nc_weight),
                DiceLoss(
                    smooth=1.0,
                    class_weights=nc_weight,
                    exclude_background=nc_dice_exclude_background,
                ),
            ],
            weights=[0.5, 0.5],
        ).to(device)

        # Runner sets model seed/epoch on this shared object before each training epoch.
        self._augmentation_transform = default_dense_augmentation()

    def setup(self, stats: DatasetStats):
        """Accept DatasetStats without deriving class weights or labels from it."""
        super().setup(stats)

    def get_initial_transform(self) -> Transform | None:
        """Reject undersized inputs without resizing or adding black/background padding."""
        return Compose([RequireMinSize(target_size=self.target_size)])

    def get_augmentations_transform(self) -> TaskTransform | None:
        """Return the shared seeded augmentation object in a TaskTransform, or None."""
        if not self.use_augmentations:
            return None
        return TaskTransform(augmentation=self._augmentation_transform)

    # ImageInputTaskMixin supplies final image scaling and CHW permutation.

    def build_head(self) -> nn.Module:
        """Return CellViTHead using recognized head_config parameters."""
        cfg = filter_config_parameters(
            config=dict(self.head_config), class_type=CellViTHead
        )
        return CellViTHead(**cfg)

    def _aligned_ground_truth(
        self, batch: dict
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return aligned (B, H, W) instance_map and sanitized class_map.

        The dataset applies one D4 draw to image and both EXTRA_SEMANTIC_KEYS;
        do not replay RNG decisions here. Loss/scoring still read the raw class
        map separately to find ignored pixels/nuclei.
        """
        return (
            batch["instance_map"],
            _sanitize_class_map(batch["class_map"], self.nc_classes),
        )

    def compute_loss(self, logits: dict, batch: dict) -> torch.Tensor:
        """Return weighted NP + HV + NC losses after bilinear resizing to GT size.

        logits contains np (B,1,H',W'), hv (B,2,H',W'), nc (B,nc,H',W'). Batch
        instance/class maps are (B,H,W); derive NP foreground and per-instance HV
        targets from them. Invalid class pixels/nuclei use masked branch losses;
        other batches take the original unmasked modules.
        """
        instance_map_gt, class_map_gt = self._aligned_ground_truth(batch)

        np_logits = SegmentationTask._interpolate_to_target(
            logits["np"], instance_map_gt
        )
        hv_pred = SegmentationTask._interpolate_to_target(
            logits["hv"], instance_map_gt
        )
        nc_logits = SegmentationTask._interpolate_to_target(
            logits["nc"], instance_map_gt
        )

        np_target = (instance_map_gt > 0).float()

        hv_target_np = np.stack([
            derive_hv_maps(im) for im in instance_map_gt.detach().cpu().numpy()
        ])
        hv_target = torch.from_numpy(hv_target_np).to(
            device=hv_pred.device, dtype=hv_pred.dtype
        )

        ignore = self._loss_ignore_mask(batch)
        if ignore is None:
            np_loss = self.np_loss(np_logits.squeeze(1), np_target)
            hv_loss = self.hv_loss(hv_pred, hv_target, fg_mask=np_target)
            nc_loss = self.nc_loss(nc_logits, class_map_gt.long())
        else:
            np_loss, hv_loss, nc_loss = self._masked_branch_losses(
                np_logits.squeeze(1),
                np_target,
                hv_pred,
                hv_target,
                nc_logits,
                class_map_gt.long(),
                keep=(~ignore).to(
                    device=np_logits.device, dtype=np_logits.dtype
                ),
            )

        return (
            self.loss_weights["np"] * np_loss
            + self.loss_weights["hv"] * hv_loss
            + self.loss_weights["nc"] * nc_loss
        )

    def _loss_ignore_mask(self, batch: dict) -> torch.Tensor | None:
        """Return (B, H, W) bool ignored pixels, or None when all class values are valid.

        Ignore every out-of-range pixel and whole nuclei lacking a valid foreground
        class (ignored_nuclei). Read raw class maps; log ignored nucleus counts.
        """
        class_map = batch["class_map"]
        if not bool(((class_map < 0) | (class_map >= self.nc_classes)).any()):
            return None
        instance_maps = batch["instance_map"].detach().cpu().numpy()
        class_maps = class_map.detach().cpu().numpy()
        masks, n_ignored = [], 0
        for inst, cls in zip(instance_maps, class_maps, strict=True):
            ids, invalid = ignored_nuclei(inst, cls, self.nb_classes)
            n_ignored += ids.size
            masks.append(invalid | np.isin(inst, ids))
        if n_ignored:
            logger.debug(
                f"Ignoring {n_ignored} nucleus/nuclei with an out-of-range "
                "class in the loss."
            )
        return torch.from_numpy(np.stack(masks)).to(class_map.device)

    def _masked_branch_losses(
        self,
        np_logits: torch.Tensor,
        np_target: torch.Tensor,
        hv_pred: torch.Tensor,
        hv_target: torch.Tensor,
        nc_logits: torch.Tensor,
        nc_target: torch.Tensor,
        keep: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return NP/HV/NC losses excluding keep==0 pixels with existing term/class weights.

        BCE/HV normalize by kept pixels/channels; CE uses its weighted ignore_index
        reduction; Dice masks intersection/union and retains its class averaging.
        If no pixels remain, return zeros connected to every branch. This alone
        does not request an optimizer-step skip.
        """
        if not bool(keep.any()):
            zero = (np_logits * 0.0).sum() + (hv_pred * 0.0).sum()
            return zero, zero, zero + (nc_logits * 0.0).sum()
        n_kept = keep.sum()

        bce = F.binary_cross_entropy_with_logits(
            np_logits, np_target, reduction="none"
        )
        np_w = self.np_loss.weights
        np_loss = np_w[0] * (bce * keep).sum() / n_kept + np_w[
            1
        ] * _masked_dice(self.np_loss.losses[1], np_logits, np_target, keep)

        hv_loss = _masked_hv_loss(
            self.hv_loss, hv_pred, hv_target, np_target, keep
        )

        nc_w = self.nc_loss.weights
        ce = F.cross_entropy(
            nc_logits,
            torch.where(keep > 0, nc_target, torch.full_like(nc_target, -100)),
            weight=self.nc_loss.losses[0].weight,
            ignore_index=-100,
        )
        nc_loss = nc_w[0] * ce + nc_w[1] * _masked_dice(
            self.nc_loss.losses[1], nc_logits, nc_target, keep
        )
        return np_loss, hv_loss, nc_loss

    @staticmethod
    def _postprocess_frame(
        batch: dict, gt_hw: tuple[int, int]
    ) -> tuple[int, int]:
        """Return watershed (H, W): GT size unless postprocess_at_read_size[0] is true.

        That flag requires batch image and selects its post-model-transform size,
        including patch-grid resizing. Pixel cleanup constants then act in the read
        frame; unflagged datasets retain the GT frame even when sizes differ.
        """
        flag = batch.get("postprocess_at_read_size")
        if flag is None or not bool(flag[0]):
            return gt_hw
        if "image" not in batch:
            raise ValueError(
                "postprocess_at_read_size needs the batch's `image` to know "
                "the read frame."
            )
        return tuple(batch["image"].shape[-2:])

    def postprocess(self, logits: dict, batch: dict) -> dict:
        """Return float64 tp/fp/fn/sum_iou, each (B, C).

        C=nc_classes-1, column i names class_map value i+1 via class_names; rows
        stay aligned with sample_id. Batch instance/class maps are (B,H,W).

        Decode NP/HV/NC in _postprocess_frame. To score in GT coordinates,
        nearest-resize the finished categorical label map, never raw predictions.
        Raw out-of-range GT nuclei become ignore regions under score_one_class.
        """
        instance_map_gt, class_map_gt = self._aligned_ground_truth(batch)

        gt_hw = tuple(instance_map_gt.shape[-2:])
        frame_hw = self._postprocess_frame(batch, gt_hw)
        if frame_hw == gt_hw:
            np_logits = SegmentationTask._interpolate_to_target(
                logits["np"], instance_map_gt
            )
            hv_pred = SegmentationTask._interpolate_to_target(
                logits["hv"], instance_map_gt
            )
            nc_logits = SegmentationTask._interpolate_to_target(
                logits["nc"], instance_map_gt
            )
            pred_scale = None
        else:
            np_logits, hv_pred, nc_logits = (
                _interpolate_to_size(logits[key], frame_hw)
                for key in ("np", "hv", "nc")
            )
            pred_scale = (gt_hw[0] / frame_hw[0], gt_hw[1] / frame_hw[1])

        fg_mask = torch.sigmoid(np_logits.squeeze(1)) > self.fg_threshold
        nc_pred = nc_logits.argmax(dim=1)

        n_cls = self.nb_classes
        nb_samples = fg_mask.shape[0]
        tp = torch.zeros(nb_samples, n_cls, dtype=torch.float64)
        fp = torch.zeros(nb_samples, n_cls, dtype=torch.float64)
        fn = torch.zeros(nb_samples, n_cls, dtype=torch.float64)
        sum_iou = torch.zeros(nb_samples, n_cls, dtype=torch.float64)
        raw_class_map = batch["class_map"]
        n_ignored = 0

        for b in range(nb_samples):
            pred_map, pred_classes = _hv_guided_instances(
                fg_mask[b].detach().cpu().numpy(),
                hv_pred[b].detach().cpu().numpy(),
                nc_pred[b].detach().cpu().numpy(),
                nb_classes=n_cls,
                min_object_size=self.min_object_size,
                marker_opening_size=self.marker_opening_size,
            )
            if pred_scale is not None:
                # Masks are compared in the ground-truth frame: upsample
                # the finished label map, never the raw maps.
                pred_map = upsample_label_map_nearest(pred_map, gt_hw)
            gt_map = instance_map_gt[b].detach().cpu().numpy()
            gt_classes = _gt_instance_classes(
                gt_map,
                class_map_gt[b].detach().cpu().numpy(),
                nb_classes=n_cls,
            )
            ignored_ids, _ = ignored_nuclei(
                gt_map, raw_class_map[b].detach().cpu().numpy(), n_cls
            )
            n_ignored += ignored_ids.size
            ignore_map = ignore_label_map(gt_map, ignored_ids)

            # Column i corresponds to class_map value i+1, named by class_names[i].
            for cls in range(n_cls):
                pred_label_map, n_pred = _relabel_by_class(
                    pred_map, pred_classes, cls
                )
                gt_label_map, n_gt = _relabel_by_class(gt_map, gt_classes, cls)

                b_tp, b_fp, b_fn, b_iou = score_one_class(
                    pred_label_map,
                    n_pred,
                    gt_label_map,
                    n_gt,
                    ignore_map=ignore_map,
                )
                sum_iou[b, cls] = b_iou

                tp[b, cls] = b_tp
                fp[b, cls] = b_fp
                fn[b, cls] = b_fn

        if n_ignored:
            logger.debug(
                f"Ignoring {n_ignored} ground-truth nucleus/nuclei with an "
                "out-of-range class at scoring."
            )

        return {"tp": tp, "fp": fp, "fn": fn, "sum_iou": sum_iou}

    def compute_metrics(self, outputs: dict) -> dict:
        """Aggregate shared PQ metrics.

        Pass class_names in foreground-column order so metric keys match the dataset.
        """
        return compute_panoptic_quality_metrics(
            outputs, class_names=self.class_names
        )
