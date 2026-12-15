"""Point detection by per-class Gaussian heatmap regression and peak matching.

UNetDecoderHead emits one channel per real class, without background/boundary
channels. Heatmaps and original sub-pixel points use separate sample keys:
Scale would truncate a heatmap in the mask slot to int64. DenseAugmentation
moves image, heatmap and points together before the model transform.
D4 quarter turns and flips permute pixels without interpolation, so they are
exact for both images and heatmaps.

Score against stored points, never peaks recovered from target heatmaps:
NMS could merge nearby annotations and discard their sub-pixel positions.
Matching uses the required physical radius hit_radius_um / mpp in pixels.
"""

from collections.abc import Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from loguru import logger

from sepia.datasets.benchmark import DatasetStats
from sepia.heads.unet_decoder import UNetDecoderHead
from sepia.tasks.instance_segmentation import (
    compute_point_detection_metrics,
    greedy_match_indices,
)
from sepia.tasks.mixins import ImageInputTaskMixin
from sepia.transforms.augmentation import default_dense_augmentation
from sepia.transforms.base import Compose, TaskTransform, Transform
from sepia.transforms.structural import RequireMinSize
from sepia.utils import filter_config_parameters, move_to_device

#: Padding for fixed-width GT points/classes; slice by n_points before scoring.
PAD_VALUE = -1


def gaussian_heatmap(
    points_xy: np.ndarray,
    points_class: np.ndarray,
    shape: tuple[int, int],
    nb_classes: int,
    sigma: float,
) -> np.ndarray:
    """Render float32 (nb_classes, H, W) Gaussian heatmaps from pixel (x, y) points.

    points_xy is (N, 2), points_class is (N,) with zero-based IDs; out-of-range
    classes are skipped. Positive sigma is in pixels. Combine peaks by maximum
    (CenterNet convention), not sum, to keep values in [0, 1]. A Gaussian is
    1 at its continuous centre; a fractional centre need not hit 1 on the grid.
    Render only a clipped square of radius ceil(3*sigma) around floor(x, y).
    Points remain authoritative, so sigma can change without preprocessing.
    """
    if sigma <= 0:
        raise ValueError(f"sigma must be > 0, got {sigma}.")

    height, width = shape
    heatmap = np.zeros((nb_classes, height, width), dtype=np.float32)

    points_xy = np.asarray(points_xy, dtype=np.float32).reshape(-1, 2)
    points_class = np.asarray(points_class, dtype=np.int64).reshape(-1)

    # Truncate at ceil(3*sigma) for O(N*radius^2), not O(N*H*W), rendering.
    radius = int(np.ceil(3.0 * sigma))
    two_sigma_sq = 2.0 * sigma * sigma

    for (px, py), cls in zip(points_xy, points_class, strict=True):
        if not (0 <= cls < nb_classes):
            continue

        x0 = max(0, int(np.floor(px)) - radius)
        x1 = min(width, int(np.floor(px)) + radius + 1)
        y0 = max(0, int(np.floor(py)) - radius)
        y1 = min(height, int(np.floor(py)) + radius + 1)
        if x0 >= x1 or y0 >= y1:
            continue

        ys = np.arange(y0, y1, dtype=np.float32)[:, None]
        xs = np.arange(x0, x1, dtype=np.float32)[None, :]
        patch = np.exp(-(((xs - px) ** 2 + (ys - py) ** 2) / two_sigma_sq))

        window = heatmap[cls, y0:y1, x0:x1]
        np.maximum(window, patch, out=window)

    return heatmap


def pad_points(
    points_xy: np.ndarray,
    points_class: np.ndarray,
    max_points: int,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Return fixed-width xy/class arrays and the retained point count for collation.

    Input shapes are (N, 2) pixel (x, y) and (N,) zero-based classes. Output
    shapes are (max_points, 2) float32 and (max_points,) int64, padded with -1.
    Keep the first min(N, max_points) points; excess annotations are dropped.
    Slice by the returned count before scoring.
    """
    points_xy = np.asarray(points_xy, dtype=np.float32).reshape(-1, 2)
    points_class = np.asarray(points_class, dtype=np.int64).reshape(-1)

    n_points = min(len(points_xy), max_points)

    padded_xy = np.full((max_points, 2), PAD_VALUE, dtype=np.float32)
    padded_class = np.full((max_points,), PAD_VALUE, dtype=np.int64)
    if n_points:
        padded_xy[:n_points] = points_xy[:n_points]
        padded_class[:n_points] = points_class[:n_points]

    return padded_xy, padded_class, n_points


def penalty_reduced_focal_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    alpha: float = 2.0,
    beta: float = 4.0,
    eps: float = 1e-4,
) -> torch.Tensor:
    """Return CenterNet penalty-reduced focal loss for (B, C, H, W) heatmaps.

    Clamp pred to [eps, 1-eps]. Only target==1 pixels are positive; fractional
    Gaussian centres may have none. Positive loss is -(1-p)^alpha*log(p);
    negative loss is -(1-t)^beta*p^alpha*log(1-p). Sum both and divide by
    max(number of positive pixels, 1). Inputs use [0, 1].
    """
    pred = pred.clamp(min=eps, max=1.0 - eps)
    pos = target.eq(1.0).float()
    neg = 1.0 - pos

    pos_loss = -((1.0 - pred) ** alpha) * torch.log(pred) * pos
    neg_loss = (
        -((1.0 - target) ** beta) * (pred**alpha) * torch.log(1.0 - pred) * neg
    )
    # Normalize by exact unit-valued peak count, with a floor for empty batches.
    return (pos_loss.sum() + neg_loss.sum()) / pos.sum().clamp(min=1.0)


def peak_nms(
    heatmap: torch.Tensor,
    nms_kernel_size: int,
    conf_threshold: float | torch.Tensor,
) -> torch.Tensor:
    """Return a (B, C, H, W) bool mask of local maxima strictly above the threshold.

    A tensor threshold broadcasts against heatmap, e.g. (1, C, 1, 1) per class.

    Use an odd square max-pool window centred on each pixel. Among candidate
    peaks in each window, retain only the smallest raster index to resolve
    plateaus, including equal pixels around half-pixel Gaussian centres.
    """
    if nms_kernel_size % 2 != 1:
        raise ValueError(f"nms_kernel_size must be odd, got {nms_kernel_size}.")

    pooled = F.max_pool2d(
        heatmap,
        kernel_size=nms_kernel_size,
        stride=1,
        padding=nms_kernel_size // 2,
    )
    # The window includes its centre, so heatmap>=pooled tests equality.
    peaks = (heatmap >= pooled) & (heatmap > conf_threshold)

    # Min-pool raster indices via -max_pool(-x); non-candidates use a high sentinel.
    height, width = heatmap.shape[-2:]
    index = torch.arange(
        height * width, device=heatmap.device, dtype=heatmap.dtype
    ).reshape(1, 1, height, width)
    sentinel = float(height * width)
    masked_index = torch.where(peaks, index, torch.full_like(index, sentinel))
    min_index = -F.max_pool2d(
        -masked_index,
        kernel_size=nms_kernel_size,
        stride=1,
        padding=nms_kernel_size // 2,
    )
    return peaks & (index == min_index)


class PointDetectionTask(ImageInputTaskMixin):
    """Online N-class heatmap regression with validation-calibrated point detection.

    head_config supplies encoder_channels, decoder_channels and nb_classes>=1;
    there is one channel per real class. class_names suffix metrics in channel
    order and default to class0..classN-1. target_size is a minimum (H, W), not
    a resize. hit_radius_um and mpp must be positive; their ratio is the matching
    radius in GT pixels. NMS uses an odd window and a strict confidence cutoff.

    MSE is the default loss; optional focal loss needs exact unit target pixels
    and can be incompatible with smooth upsampling from coarse patch grids.
    Ignored class indices must be >=nb_classes. They render no heatmap;
    MSE masks their radius neighbourhood and scoring suppresses only unmatched
    predictions near them. The focal branch does not apply this MSE mask.

    Calibration selects each class independently from calibration_grid on val.
    calibration_tolerance is a nonnegative absolute F1 margin; tied members use
    _select_threshold. Before calibration all classes use conf_threshold.
    """

    #: Runner requires these roles so image, heatmap and points augment together.
    AUGMENTED_TARGET_KEYS: dict[str, str] = {
        "HEATMAP_KEY": "heatmap",
        "POINTS_KEY": "points_xy",
    }

    def __init__(
        self,
        hit_radius_um: float,
        mpp: float,
        head_config: dict,
        nms_kernel_size: int = 3,
        conf_threshold: float = 0.5,
        device: str = "cpu",
        target_size: tuple[int, int] = (256, 256),
        class_names: tuple[str, ...] | list[str] | None = None,
        loss_type: str = "mse",
        calibration_grid: Sequence[float] | None = None,
        calibration_tolerance: float = 0.01,
        ignore_class_indices: Sequence[int] | None = None,
        use_augmentations: bool = True,
    ):
        super().__init__()

        if hit_radius_um <= 0:
            raise ValueError(f"hit_radius_um must be > 0, got {hit_radius_um}.")
        if mpp <= 0:
            raise ValueError(f"mpp must be > 0, got {mpp}.")
        if nms_kernel_size % 2 != 1:
            raise ValueError(
                f"nms_kernel_size must be odd, got {nms_kernel_size}."
            )

        self.hit_radius_um = hit_radius_um
        self.mpp = mpp
        self.head_config = head_config
        self.nms_kernel_size = nms_kernel_size
        self.conf_threshold = conf_threshold
        self.use_augmentations = use_augmentations
        self.conf_threshold_per_class: list[float] | None = None
        self.calibration_grid = tuple(
            calibration_grid
            if calibration_grid is not None
            else np.round(np.arange(0.05, 0.95, 0.05), 2).tolist()
        )
        if calibration_tolerance < 0:
            raise ValueError(
                "calibration_tolerance must be >= 0, got "
                f"{calibration_tolerance}."
            )
        self.calibration_tolerance = float(calibration_tolerance)
        self.device = device
        self.target_size = tuple(target_size)

        self.nb_classes: int = head_config["nb_classes"]
        if self.nb_classes < 1:
            raise ValueError(f"nb_classes must be >= 1, got {self.nb_classes}.")

        if class_names is None:
            class_names = tuple(f"class{i}" for i in range(self.nb_classes))
        if len(class_names) != self.nb_classes:
            raise ValueError(
                f"class_names has {len(class_names)} entries, expected "
                f"nb_classes={self.nb_classes}: {class_names}."
            )
        self.class_names = tuple(class_names)

        if loss_type not in ("focal", "mse"):
            raise ValueError(
                f"loss_type must be 'focal' or 'mse', got {loss_type!r}."
            )
        self.loss_type = loss_type
        self.loss = nn.MSELoss()

        # Extra unscored classes identify real cells with uncertain types, not background.
        self.ignore_class_indices = tuple(
            int(i) for i in (ignore_class_indices or ())
        )
        if any(i < self.nb_classes for i in self.ignore_class_indices):
            raise ValueError(
                f"ignore_class_indices must all be >= nb_classes="
                f"{self.nb_classes} (they are unscored extra classes), got "
                f"{self.ignore_class_indices}."
            )

    # Use bare DatasetStats: continuous heatmaps need no encoded label alphabet.

    @property
    def hit_radius_px(self) -> float:
        """Return hit_radius_um / mpp at access time; changing either changes matching."""
        return self.hit_radius_um / self.mpp

    def setup(self, stats: DatasetStats):
        """Accept bare DatasetStats; heatmap targets need no label encoding/class weights."""
        super().setup(stats)

    def get_initial_transform(self) -> Transform | None:
        """Check minimum image size; heatmap and points bypass the image/mask pipeline."""
        return Compose([RequireMinSize(target_size=self.target_size)])

    def get_augmentations_transform(self) -> TaskTransform | None:
        """Return shared dense augmentation, or None if disabled.

        The dataset applies one D4 draw to image, CHW heatmap and xy points;
        photometry touches only the image, before the model transform.
        """
        if not self.use_augmentations:
            return None
        return TaskTransform(augmentation=default_dense_augmentation())

    # ImageInputTaskMixin scales/permutes images; heatmaps stay outside the mask slot.

    def build_head(self) -> nn.Module:
        """Return UNetDecoderHead with one channel per real class, even for one class."""
        cfg = dict(self.head_config)
        cfg["nb_classes"] = self.nb_classes
        cfg = filter_config_parameters(config=cfg, class_type=UNetDecoderHead)
        return UNetDecoderHead(**cfg)

    @staticmethod
    def _interpolate_to_target(
        logits: torch.Tensor,
        target_hw: tuple[int, int],
    ) -> torch.Tensor:
        """Resize BCHW logits bilinearly to target_hw with align_corners=False.

        Return unchanged when sizes agree; all backbones use this same interpolation.
        """
        if tuple(logits.shape[-2:]) != tuple(target_hw):
            logits = F.interpolate(
                logits,
                size=target_hw,
                mode="bilinear",
                align_corners=False,
            )
        return logits

    def compute_loss(self, logits: torch.Tensor, batch: dict) -> torch.Tensor:
        """Return scalar loss after resizing logits to BCHW heatmap targets and sigmoid.

        Default MSE averages all pixels/channels, or only retained pixels near no
        ignored cell, with denominator max(kept pixels * channels, 1). Focal uses
        penalty_reduced_focal_loss directly and does not apply _ignore_loss_mask.
        Its exact target==1 positives may be absent at fractional centres or poorly
        represented by a coarse head grid; changing losses requires revalidation.
        """
        target = batch["heatmap"].float()
        logits = self._interpolate_to_target(logits, target.shape[-2:])
        probs = torch.sigmoid(logits)
        if self.loss_type == "focal":
            return penalty_reduced_focal_loss(probs, target)
        keep = self._ignore_loss_mask(batch, target)
        if keep is None:
            return self.loss(probs, target)
        squared = (probs - target) ** 2 * keep
        return squared.sum() / (keep.sum() * target.shape[1]).clamp(min=1)

    def _ignore_loss_mask(
        self, batch: dict, target: torch.Tensor
    ) -> torch.Tensor | None:
        """Return (B, 1, H, W) weights excluding pixels within hit_radius_px of ignored cells.

        Build from augmented batch points so the mask follows the heatmap. Return
        None when no ignored points are present, preserving the plain MSE path.
        Configs may set sigma=radius/3; this ignore region is a circular disk,
        whereas gaussian_heatmap truncates to a square window.
        """
        if not self.ignore_class_indices or "points_xy" not in batch:
            return None
        points_xy = batch["points_xy"]
        points_class = batch["points_class"]
        n_points = batch["n_points"]
        ignored_ids = torch.as_tensor(
            self.ignore_class_indices, device=points_class.device
        )
        height, width = target.shape[-2:]
        keep: torch.Tensor | None = None
        for b in range(target.shape[0]):
            n_b = int(n_points[b])
            ignored = torch.isin(points_class[b, :n_b], ignored_ids)
            if not bool(ignored.any()):
                continue
            if keep is None:
                keep = torch.ones(
                    target.shape[0], 1, height, width, device=target.device
                )
                ys = torch.arange(height, device=target.device).view(-1, 1)
                xs = torch.arange(width, device=target.device).view(1, -1)
            radius_sq = float(self.hit_radius_px) ** 2
            for x, y in points_xy[b, :n_b][ignored].tolist():
                near = (xs - x) ** 2 + (ys - y) ** 2 <= radius_sq
                keep[b, 0][near] = 0.0
        return keep

    def _score_class(
        self,
        pred_pts: np.ndarray,
        gt_pts: np.ndarray,
        gt_xy_b: np.ndarray,
        gt_cls_b: np.ndarray,
    ) -> tuple[int, int, int, float]:
        """Return (tp, fp, fn, sum_distance), matching scored cells before ignored ones.

        Only unmatched predictions within the inclusive hit radius of an ignored
        cell are dropped; suppressing them first could steal a nearby scored match.
        """
        pred_pts = pred_pts.astype(np.float64)
        matched, _, sum_distance = greedy_match_indices(
            pred_pts, gt_pts, self.hit_radius_px
        )
        unmatched = np.array(
            [i for i in range(len(pred_pts)) if i not in matched], dtype=int
        )
        false_positives = self._drop_predictions_on_ignored(
            pred_pts[unmatched].reshape(-1, 2), gt_xy_b, gt_cls_b
        )
        tp = len(matched)
        return tp, len(false_positives), len(gt_pts) - tp, sum_distance

    def _decode_batch(
        self, probs: torch.Tensor, thresholds: list[float]
    ) -> list[list[tuple[np.ndarray, np.ndarray]]]:
        """Raster-ordered (y, x) peaks and their probability values of every
        map of (B, C, H, W) probs, class c at thresholds[c], indexed [b][c].

        One NMS and one transfer per batch: the pooling is per map, and the
        threshold is compared in probs' dtype, as a Python float would be.
        For t>=t0, peaks(t) is peaks(t0) restricted to values>t: thresholding removes
        a local peak and its equal-valued neighbours together, preserving tie-breaks.
        Calibration can therefore decode once at the lowest grid threshold.
        """
        n_b, n_c = probs.shape[:2]
        thr = torch.tensor(thresholds, dtype=probs.dtype, device=probs.device)
        mask = peak_nms(probs, self.nms_kernel_size, thr.view(1, -1, 1, 1))
        bs, cs, ys, xs = torch.nonzero(mask, as_tuple=True)
        points = torch.stack([ys, xs], dim=1).float().cpu().numpy()
        values = probs[bs, cs, ys, xs].cpu().numpy()
        # nonzero is row-major: maps in (b, c) order, each raster-ordered.
        bounds = np.searchsorted(
            (bs * n_c + cs).cpu().numpy(), np.arange(n_b * n_c + 1)
        )
        return [
            [
                (
                    points[bounds[i] : bounds[i + 1]],
                    values[bounds[i] : bounds[i + 1]],
                )
                for i in range(b * n_c, (b + 1) * n_c)
            ]
            for b in range(n_b)
        ]

    def _threshold_for(self, cls: int) -> float:
        """Confidence threshold for this class, calibrated or configured."""
        if self.conf_threshold_per_class is None:
            return self.conf_threshold
        return self.conf_threshold_per_class[cls]

    @torch.no_grad()
    def _select_threshold(self, f1_by_threshold: np.ndarray) -> float:
        """Select a grid member from one class's validation F1 curve (len(grid),).

        Tie all indices scoring >= best - calibration_tolerance. Choose the tied
        member nearest their mean index; equal distances favour the lower index.
        An index-space centroid handles uneven/disjoint plateaus without choosing
        an untied point. Tolerance 0 retains only exact maxima.
        """
        best = float(np.max(f1_by_threshold))
        tied = np.flatnonzero(
            f1_by_threshold >= best - self.calibration_tolerance
        )
        centroid = float(np.mean(tied))
        best_idx = min(tied, key=lambda i: (abs(i - centroid), i))
        return float(self.calibration_grid[best_idx])

    def calibrate(self, model, loader, device: str | None = None) -> dict:
        """Fit independent class thresholds using the selected model and validation loader.

        Accumulate each grid threshold's whole-split F1, then use _select_threshold
        for plateau selection. Test data is never consulted. device defaults to the
        task's; restore training mode if it was active. Store per-class thresholds
        and return {class_name: threshold} for logging.
        """
        device = device or self.device
        grid = self.calibration_grid
        lowest = min(grid)
        n_cls = self.nb_classes

        # counts[t, c] over the whole val split.
        tp = np.zeros((len(grid), n_cls), dtype=np.float64)
        fp = np.zeros((len(grid), n_cls), dtype=np.float64)
        fn = np.zeros((len(grid), n_cls), dtype=np.float64)

        was_training = model.training
        model.eval()
        for batch in loader:
            batch = move_to_device(batch=batch, device=device)
            logits = model(batch)
            target_hw = batch["heatmap"].shape[-2:]
            probs = torch.sigmoid(
                self._interpolate_to_target(logits, target_hw)
            ).detach()

            points_xy = batch["points_xy"].detach().cpu().numpy()
            points_class = batch["points_class"].detach().cpu().numpy()
            n_points = batch["n_points"].detach().cpu().numpy()
            # Decode once at the lowest threshold; filter values for the rest of the grid.
            decoded = self._decode_batch(probs, [lowest] * n_cls)

            for b in range(probs.shape[0]):
                n_b = int(n_points[b])
                gt_xy_b = points_xy[b, :n_b]
                gt_cls_b = points_class[b, :n_b]
                for cls in range(n_cls):
                    sel = gt_cls_b == cls
                    gt_pts = gt_xy_b[sel][:, ::-1].astype(np.float64)
                    peaks, peak_values = decoded[b][cls]
                    for ti, thr in enumerate(grid):
                        b_tp, b_fp, b_fn, _ = self._score_class(
                            peaks[peak_values > thr],
                            gt_pts,
                            gt_xy_b,
                            gt_cls_b,
                        )
                        tp[ti, cls] += b_tp
                        fp[ti, cls] += b_fp
                        fn[ti, cls] += b_fn
        if was_training:
            model.train()

        denom = 2 * tp + fp + fn
        f1 = np.divide(2 * tp, denom, out=np.zeros_like(tp), where=denom > 0)

        chosen = [self._select_threshold(f1[:, cls]) for cls in range(n_cls)]
        self.conf_threshold_per_class = chosen

        report = dict(zip(self.class_names, chosen, strict=False))
        logger.info(
            f"Calibrated conf_threshold on val: {report} "
            f"(val F1 {dict(zip(self.class_names, f1.max(axis=0).round(4), strict=False))})"
        )
        return report

    def _drop_predictions_on_ignored(
        self,
        pred_pts: np.ndarray,
        gt_xy_b: np.ndarray,
        gt_cls_b: np.ndarray,
    ) -> np.ndarray:
        """Remove unmatched predicted (P, 2) yx points near ignored GT xy points.

        gt_cls_b is parallel to (N, 2) gt_xy_b. Discard distances <=hit_radius_px;
        return unchanged when no ignored class is configured/present. _score_class
        calls this only after scored-cell matching, so ignored cells cannot steal hits.
        """
        if not self.ignore_class_indices or pred_pts.size == 0:
            return pred_pts

        ignored = np.isin(gt_cls_b, np.asarray(self.ignore_class_indices))
        if not ignored.any():
            return pred_pts

        # GT is stored (x, y); flip to (y, x) to match the peaks.
        ignore_pts = gt_xy_b[ignored][:, ::-1].astype(np.float64)
        distances = np.linalg.norm(
            pred_pts[:, None, :].astype(np.float64) - ignore_pts[None, :, :],
            axis=2,
        )
        keep = ~(distances <= self.hit_radius_px).any(axis=1)
        return pred_pts[keep]

    def postprocess(self, logits: torch.Tensor, batch: dict) -> dict:
        """Return float64 tp/fp/fn/sum_distance (B, C), one row per sample_id.

        Resize (B, C, H', W') logits to batch heatmap (B, C, H, W), sigmoid, then
        NMS with calibrated/configured class thresholds. Match same-class original
        GT points greedily within hit_radius_px; ignored cells suppress unmatched
        predictions only. GT keys are points_xy (B, P, 2), points_class (B, P),
        n_points (B,); remove -1 padding and convert xy to yx before matching.
        """
        target_hw = batch["heatmap"].shape[-2:]
        logits = self._interpolate_to_target(logits, target_hw)
        probs = torch.sigmoid(logits).detach()

        points_xy = batch["points_xy"].detach().cpu().numpy()
        points_class = batch["points_class"].detach().cpu().numpy()
        n_points = batch["n_points"].detach().cpu().numpy()

        n_cls = self.nb_classes
        nb_samples = probs.shape[0]
        tp = torch.zeros(nb_samples, n_cls, dtype=torch.float64)
        fp = torch.zeros(nb_samples, n_cls, dtype=torch.float64)
        fn = torch.zeros(nb_samples, n_cls, dtype=torch.float64)
        sum_distance = torch.zeros(nb_samples, n_cls, dtype=torch.float64)
        decoded = self._decode_batch(
            probs, [self._threshold_for(cls) for cls in range(n_cls)]
        )

        for b in range(nb_samples):
            n_b = int(n_points[b])
            gt_xy_b = points_xy[b, :n_b]
            gt_cls_b = points_class[b, :n_b]

            for cls in range(n_cls):
                pred_pts = decoded[b][cls][0]

                sel = gt_cls_b == cls
                # Convert stored xy annotations to the peaks' yx order.
                gt_pts = gt_xy_b[sel][:, ::-1].astype(np.float64)

                b_tp, b_fp, b_fn, b_sum_distance = self._score_class(
                    pred_pts, gt_pts, gt_xy_b, gt_cls_b
                )

                tp[b, cls] = b_tp
                fp[b, cls] = b_fp
                fn[b, cls] = b_fn
                sum_distance[b, cls] = b_sum_distance

        return {"tp": tp, "fp": fp, "fn": fn, "sum_distance": sum_distance}

    def compute_metrics(self, outputs: dict) -> dict:
        """Aggregate (N, C) tp/fp/fn/sum_distance through shared point-detection metrics.

        Return precision_<class>, recall_<class>, f1_<class>, mean_distance_<class>
        and supported-class mf1 using class_names in channel order.
        """
        return compute_point_detection_metrics(
            outputs, class_names=self.class_names
        )
