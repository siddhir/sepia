"""Four-class semantic-to-instance watershed and shared PQ/point matching.

InstanceSegmentationTask inherits SegmentationTask's head/loss/transforms.
Its classes are background, boundary, negative core and positive core;
evaluation derives instances and reports PQ. The centroid matching and
detection metrics here serve PointDetectionTask.
"""

import numpy as np
import torch
from scipy import ndimage as ndi
from skimage.segmentation import watershed

from sepia.tasks.segmentation import SegmentationTask

IOU_MATCH_THRESHOLD = 0.5

# Semantic classes produced by the 4-class head (see SegmentationTask).
_CORE_NEGATIVE = 2
_CORE_POSITIVE = 3
_CORE_CLASSES = (_CORE_NEGATIVE, _CORE_POSITIVE)

# Metric column indices: 0 = negative-class instances, 1 = positive-class instances.
_NEGATIVE, _POSITIVE = 0, 1


def _derive_predicted_instances(
    pred_class_map: np.ndarray,
) -> tuple[np.ndarray, dict[int, int]]:
    """Watershed (H, W) classes 0/1/2/3 into (instance_map, classes).

    Connected core components (2/3) seed the distance-transform watershed over
    all nonzero pixels. Instance IDs are positive; background is 0. classes
    maps IDs to 0=negative, 1=positive by core-pixel majority, with ties negative.
    """
    core_mask = np.isin(pred_class_map, _CORE_CLASSES)
    fg_mask = pred_class_map != 0

    if not fg_mask.any():
        return np.zeros_like(pred_class_map), {}

    seeds, _ = ndi.label(core_mask)
    distance = ndi.distance_transform_edt(fg_mask)
    instance_map = watershed(-distance, markers=seeds, mask=fg_mask)

    # Grouped counts avoid an O(H*W) scan per instance on noisy predictions.
    n_labels = int(instance_map.max()) + 1
    labels_flat = instance_map.ravel()
    core_flat = core_mask.ravel()
    positive_flat = (pred_class_map == _CORE_POSITIVE).ravel()

    core_counts = np.bincount(labels_flat[core_flat], minlength=n_labels)
    positive_counts = np.bincount(
        labels_flat[core_flat & positive_flat], minlength=n_labels
    )

    classes: dict[int, int] = {}
    for instance_id in np.unique(instance_map):
        if instance_id == 0:
            continue
        total = core_counts[instance_id]
        classes[int(instance_id)] = (
            _POSITIVE
            if total > 0 and positive_counts[instance_id] / total > 0.5
            else _NEGATIVE
        )

    return instance_map, classes


def _gt_instance_classes(
    instance_map: np.ndarray,
    class_map: np.ndarray,
    nb_classes: int = 2,
) -> dict[int, int]:
    """Map instance IDs to 0-based foreground majority classes from (H, W) maps.

    instance_map uses 0 for background; class_map values 1..nb_classes vote
    for columns 0..nb_classes-1. Background/out-of-range values do not vote;
    no votes drops an instance, and ties favour the lower class. Out-of-range
    nuclei may still be ignore regions: see ignored_nuclei. For nb_classes=2,
    this reduces to positive_fraction > 0.5 (ties are negative).
    """
    n_labels = int(instance_map.max()) + 1
    labels_flat = instance_map.ravel()
    class_flat = class_map.ravel()

    # (nb_classes, n_labels) -- per-instance pixel count for each class.
    class_counts = np.stack([
        np.bincount(labels_flat[class_flat == cls + 1], minlength=n_labels)
        for cls in range(nb_classes)
    ])
    total_counts = class_counts.sum(axis=0)

    classes: dict[int, int] = {}
    for instance_id in np.unique(instance_map):
        if instance_id == 0:
            continue
        if total_counts[instance_id] == 0:
            continue
        classes[int(instance_id)] = int(class_counts[:, instance_id].argmax())
    return classes


def ignored_nuclei(
    instance_map: np.ndarray,
    class_map: np.ndarray,
    nb_classes: int = 2,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (sorted ignored IDs, invalid-pixel mask) from raw (H, W) class data.

    Invalid means outside 0..nb_classes. Ignore a nucleus containing invalid
    pixels only if it has no valid foreground-labelled pixel; mixed nuclei
    retain their majority class and only their invalid pixels are excluded.
    Use the raw map before sanitization. Unlabelled all-zero nuclei are not
    selected by this out-of-range test.
    """
    invalid = (class_map < 0) | (class_map > nb_classes)
    if not invalid.any():
        return np.zeros(0, dtype=np.int64), invalid
    in_nucleus = instance_map > 0
    candidates = np.unique(instance_map[invalid & in_nucleus])
    if candidates.size == 0:
        return np.zeros(0, dtype=np.int64), invalid
    classed = np.unique(instance_map[~invalid & (class_map > 0) & in_nucleus])
    ignored_ids = candidates[~np.isin(candidates, classed)].astype(np.int64)
    return ignored_ids, invalid


def ignore_label_map(
    instance_map: np.ndarray, ignored_ids: np.ndarray
) -> tuple[np.ndarray, int] | None:
    """Return ignored nuclei as (compact 1..m label map, m), or None if none exist."""
    if ignored_ids.size == 0:
        return None
    lookup = np.zeros(int(instance_map.max()) + 1, dtype=np.int64)
    lookup[ignored_ids] = np.arange(1, ignored_ids.size + 1)
    return lookup[instance_map], int(ignored_ids.size)


def _relabel_by_class(
    instance_map: np.ndarray, classes: dict[int, int], normalized_class: int
) -> tuple[np.ndarray, int]:
    """Return (same-shape compact label map, count) for one normalized class.

    IDs 1..n preserve classes dictionary order; 0 is background/other class.
    A lookup table avoids an O(H*W) scan for every instance.
    """
    selected_ids = [
        instance_id
        for instance_id, cls in classes.items()
        if cls == normalized_class
    ]
    if not selected_ids:
        return np.zeros_like(instance_map), 0

    lookup = np.zeros(int(instance_map.max()) + 1, dtype=np.int64)
    for compact_id, original_id in enumerate(selected_ids, start=1):
        lookup[original_id] = compact_id
    return lookup[instance_map], len(selected_ids)


def _match_by_iou(
    pred_map: np.ndarray,
    n_pred: int,
    gt_map: np.ndarray,
    n_gt: int,
    iou_threshold: float = IOU_MATCH_THRESHOLD,
) -> tuple[int, int, int, float]:
    """Return (tp, fp, fn, summed IoU) from compact 0-background, 1..n maps.

    Match one-to-one in descending IoU order, strictly above iou_threshold,
    as in HoVer-Net get_fast_pq. At 0.5, qualifying pairs cannot share an
    instance, so ordering cannot change the match. The dataset must supply
    same-shape maps; this precondition is not checked here.
    """
    matched_pred, _, sum_iou = _match_by_iou_indices(
        pred_map, n_pred, gt_map, n_gt, iou_threshold
    )
    tp = len(matched_pred)
    return tp, n_pred - tp, n_gt - tp, sum_iou


def _assign_candidates(
    candidates: list[tuple[float, int, int]],
) -> tuple[set[int], set[int], float]:
    """Match in input order, accumulating scores sequentially from 0.0."""
    matched_pred: set[int] = set()
    matched_gt: set[int] = set()
    total = 0.0
    for score, i, j in candidates:
        if i in matched_pred or j in matched_gt:
            continue
        matched_pred.add(i)
        matched_gt.add(j)
        total += score
    return matched_pred, matched_gt, total


def _match_by_iou_indices(
    pred_map: np.ndarray,
    n_pred: int,
    gt_map: np.ndarray,
    n_gt: int,
    iou_threshold: float = IOU_MATCH_THRESHOLD,
) -> tuple[set[int], set[int], float]:
    """Return matched 0-based prediction/GT indices and summed IoU.

    Use the same strict threshold and greedy order as _match_by_iou. Vectorized
    intersection counts avoid a Python loop over every candidate pair.
    """
    if n_pred == 0 or n_gt == 0:
        return set(), set(), 0.0

    pred_area = np.bincount(pred_map.ravel(), minlength=n_pred + 1)[1:].astype(
        np.float64
    )
    gt_area = np.bincount(gt_map.ravel(), minlength=n_gt + 1)[1:].astype(
        np.float64
    )

    # Every pairwise intersection count, in one pass: encode (pred_id, gt_id)
    # into a single integer and bincount it, then drop the background row/col.
    combined = pred_map.astype(np.int64) * (n_gt + 1) + gt_map.astype(np.int64)
    counts = np.bincount(combined.ravel(), minlength=(n_pred + 1) * (n_gt + 1))
    intersection = counts.reshape(n_pred + 1, n_gt + 1)[1:, 1:].astype(
        np.float64
    )

    union = pred_area[:, None] + gt_area[None, :] - intersection
    iou = np.divide(
        intersection, union, out=np.zeros_like(intersection), where=union > 0
    )

    pred_idx, gt_idx = np.where(iou > iou_threshold)
    scores = iou[pred_idx, gt_idx]
    order = np.argsort(-scores)
    candidates = list(
        zip(
            scores[order].tolist(),
            pred_idx[order].tolist(),
            gt_idx[order].tolist(),
            strict=True,
        )
    )

    return _assign_candidates(candidates)


def greedy_match_centroids(
    pred_centroids: np.ndarray,
    gt_centroids: np.ndarray,
    distance_threshold: float,
) -> tuple[int, int, int, float]:
    """Return (tp, fp, fn, summed distance) for two (N, 2) coordinate sets.

    Use the same axis order and pixel frame in both sets. Match closest-first,
    one-to-one, at distance <= distance_threshold. Direct coordinates preserve
    sub-pixel positions and distinct annotations sharing a pixel.
    """
    n_pred = len(pred_centroids)
    n_gt = len(gt_centroids)
    matched_pred, _, sum_distance = greedy_match_indices(
        pred_centroids, gt_centroids, distance_threshold
    )
    tp = len(matched_pred)
    return tp, n_pred - tp, n_gt - tp, sum_distance


def greedy_match_indices(
    pred_centroids: np.ndarray,
    gt_centroids: np.ndarray,
    distance_threshold: float,
) -> tuple[set[int], set[int], float]:
    """Return matched prediction/GT index sets and summed Euclidean distance.

    Closest-first one-to-one matches include distances equal to the threshold;
    indices let callers handle unmatched predictions in ignore regions.
    """
    n_pred = len(pred_centroids)
    n_gt = len(gt_centroids)
    if n_pred == 0 or n_gt == 0:
        return set(), set(), 0.0

    diff = pred_centroids[:, None, :] - gt_centroids[None, :, :]
    distances = np.sqrt((diff**2).sum(axis=-1))

    pred_idx, gt_idx = np.where(distances <= distance_threshold)
    scores = distances[pred_idx, gt_idx]
    order = np.argsort(scores)  # ascending: closest pair first
    candidates = list(
        zip(
            scores[order].tolist(),
            pred_idx[order].tolist(),
            gt_idx[order].tolist(),
            strict=True,
        )
    )

    return _assign_candidates(candidates)


def upsample_label_map_nearest(
    label_map: np.ndarray, size: tuple[int, int]
) -> np.ndarray:
    """Resize categorical labels to (H, W) using the input label under each pixel centre.

    Never interpolate instance IDs.
    """
    h, w = label_map.shape
    out_h, out_w = size
    rows = np.minimum(((np.arange(out_h) + 0.5) * h / out_h).astype(int), h - 1)
    cols = np.minimum(((np.arange(out_w) + 0.5) * w / out_w).astype(int), w - 1)
    return label_map[rows[:, None], cols[None, :]]


def score_one_class(
    pred_label_map: np.ndarray,
    n_pred: int,
    gt_label_map: np.ndarray,
    n_gt: int,
    *,
    ignore_map: tuple[np.ndarray, int] | None = None,
) -> tuple[int, int, int, float]:
    """Return (tp, fp, fn, sum_iou) for one class of one tile.

    Inputs are compact 0-background, 1..n label maps in the same frame; the
    dataset supplies same-shape maps, which is not checked here.

    Match scored nuclei first. Ignored pixels are void and removed before
    IoU matching (Kirillov et al. 2019, COCO pq_compute); discard an
    unmatched prediction only when more than half its ORIGINAL area covers
    ignored pixels. ignore_map is (label_map, count) in the GT frame.
    """
    if ignore_map is None:
        return _match_by_iou(pred_label_map, n_pred, gt_label_map, n_gt)

    # Remove void pixels before IoU; retain original area for the ignore test.
    ignored = ignore_map[0] > 0
    pred_valid = np.where(ignored, 0, pred_label_map)
    matched, _, stat = _match_by_iou_indices(
        pred_valid, n_pred, gt_label_map, n_gt
    )
    n_fp = n_pred - len(matched)
    if n_fp:
        # Judged on the prediction's original area, void included.
        on_ignored = np.bincount(pred_label_map[ignored], minlength=n_pred + 1)[
            1:
        ]
        area = np.bincount(pred_label_map.ravel(), minlength=n_pred + 1)[1:]
        unmatched = np.ones(n_pred, dtype=bool)
        unmatched[list(matched)] = False
        n_fp -= int((unmatched & (on_ignored > 0.5 * area)).sum())

    tp = len(matched)
    return tp, n_fp, n_gt - tp, stat


class InstanceSegmentationTask(SegmentationTask):
    """Use inherited four-class CE + Dice training and instance-level evaluation.

    Only scoring differs from SegmentationTask: watershed instances are matched
    by IoU.
    """

    #: Scoring also runs during training, so move instance/class maps with the mask.
    AUGMENTED_TARGET_KEYS: dict[str, str | bool | tuple[str, ...]] = {
        **SegmentationTask.AUGMENTED_TARGET_KEYS,
        "EXTRA_SEMANTIC_KEYS": ("instance_map", "class_map"),
    }

    def postprocess(self, logits: torch.Tensor, batch: dict) -> dict:
        """Match (B, 4, H', W') predictions to aligned instance_map/class_map (B, H, W).

        Interpolate logits to GT size before watershed. Return float64
        tp/fp/fn/sum_iou, each (B, 2), columns negative/positive and one row
        per sample_id.
        Out-of-range GT nuclei are ignored at scoring; inherited training uses
        the dataset's semantic mask and does not apply this ignore mask.
        """
        instance_map_gt = batch["instance_map"]
        class_map_gt = batch["class_map"]

        logits = self._interpolate_to_target(logits, instance_map_gt)
        pred_class_map = logits.argmax(dim=1)  # (B, H, W)

        nb_samples = pred_class_map.shape[0]
        tp = torch.zeros(nb_samples, 2, dtype=torch.float64)
        fp = torch.zeros(nb_samples, 2, dtype=torch.float64)
        fn = torch.zeros(nb_samples, 2, dtype=torch.float64)
        sum_iou = torch.zeros(nb_samples, 2, dtype=torch.float64)

        for b in range(nb_samples):
            pred_map, pred_classes = _derive_predicted_instances(
                pred_class_map[b].detach().cpu().numpy()
            )
            gt_map = instance_map_gt[b].detach().cpu().numpy()
            class_map_b = class_map_gt[b].detach().cpu().numpy()
            gt_classes = _gt_instance_classes(gt_map, class_map_b)
            ignore_map = ignore_label_map(
                gt_map, ignored_nuclei(gt_map, class_map_b)[0]
            )

            for cls, col in ((_NEGATIVE, 0), (_POSITIVE, 1)):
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
                sum_iou[b, col] = b_iou

                tp[b, col] = b_tp
                fp[b, col] = b_fp
                fn[b, col] = b_fn

        return {"tp": tp, "fp": fp, "fn": fn, "sum_iou": sum_iou}

    def compute_metrics(self, outputs: dict) -> dict:
        """Aggregate (N, 2) counts as PQ; see compute_panoptic_quality_metrics."""
        return compute_panoptic_quality_metrics(outputs)


#: Default metric suffixes preserve binary negative/positive column naming.
_BINARY_CLASS_NAMES = ("negative", "positive")


def compute_panoptic_quality_metrics(
    outputs: dict,
    class_names: tuple[str, ...] = _BINARY_CLASS_NAMES,
) -> dict:
    """Return per-class PQ/DQ/SQ and supported-class mean mpq from (N, C) counts.

    Sum tp/fp/fn/sum_iou over rows; C must equal len(class_names), whose entries
    suffix metric keys in column order (default negative, positive).
    DQ = TP/(TP+0.5*FP+0.5*FN+1e-8); SQ = sum_iou/max(TP,1e-8); PQ = DQ*SQ.
    mpq excludes classes absent from both GT and predictions, or is 0 if none.
    Serialized key order is all pq, mpq, all dq, all sq.
    """
    tp = outputs["tp"].sum(0)
    fp = outputs["fp"].sum(0)
    fn = outputs["fn"].sum(0)
    sum_iou = outputs["sum_iou"].sum(0)

    if tp.shape[0] != len(class_names):
        raise ValueError(
            f"Accumulated counts have {tp.shape[0]} class columns but "
            f"{len(class_names)} class_names were given: {class_names}."
        )

    dq = tp / (tp + 0.5 * fp + 0.5 * fn + 1e-8)
    sq = sum_iou / tp.clamp(min=1e-8)
    pq = dq * sq

    has_support = (tp + fp + fn) > 0
    mpq = pq[has_support].mean().item() if has_support.any() else 0.0

    # Keep serialized metric order: all pq, mpq, all dq, all sq.
    metrics: dict = {}
    for i, name in enumerate(class_names):
        metrics[f"pq_{name}"] = pq[i].item()
    metrics["mpq"] = mpq
    for i, name in enumerate(class_names):
        metrics[f"dq_{name}"] = dq[i].item()
    for i, name in enumerate(class_names):
        metrics[f"sq_{name}"] = sq[i].item()
    return metrics


def compute_point_detection_metrics(
    outputs: dict,
    class_names: tuple[str, ...] = _BINARY_CLASS_NAMES,
) -> dict:
    """Return per-class precision/recall/F1/mean_distance and supported-class mf1.

    Sum (N, C) tp/fp/fn/sum_distance over rows; C must equal len(class_names),
    which suffix the keys in column order (default negative, positive).
    Precision/recall/F1 use epsilon 1e-8; mean distance divides by max(TP,1e-8)
    and does not affect F1. mf1 excludes classes absent from GT and predictions,
    or is 0 if none. Point-only annotations have no SQ/PQ shape term.
    """
    tp = outputs["tp"].sum(0)
    fp = outputs["fp"].sum(0)
    fn = outputs["fn"].sum(0)
    sum_distance = outputs["sum_distance"].sum(0)

    if tp.shape[0] != len(class_names):
        raise ValueError(
            f"Accumulated counts have {tp.shape[0]} class columns but "
            f"{len(class_names)} class_names were given: {class_names}."
        )

    precision = tp / (tp + fp + 1e-8)
    recall = tp / (tp + fn + 1e-8)
    f1 = 2 * precision * recall / (precision + recall + 1e-8)
    mean_distance = sum_distance / tp.clamp(min=1e-8)

    has_support = (tp + fp + fn) > 0
    mf1 = f1[has_support].mean().item() if has_support.any() else 0.0

    metrics: dict = {}
    for i, name in enumerate(class_names):
        metrics[f"precision_{name}"] = precision[i].item()
    for i, name in enumerate(class_names):
        metrics[f"recall_{name}"] = recall[i].item()
    for i, name in enumerate(class_names):
        metrics[f"f1_{name}"] = f1[i].item()
    metrics["mf1"] = mf1
    for i, name in enumerate(class_names):
        metrics[f"mean_distance_{name}"] = mean_distance[i].item()
    return metrics
