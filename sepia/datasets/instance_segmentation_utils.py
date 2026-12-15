"""
The dense training target of `InstanceSegmentationTask`.

`derive_training_mask` turns an (instance_map, class_map) pair, the ground
truth of `LynsecDataset` and `DeepliifDataset`, into the
semantic target the `UNetDecoderHead` is trained on. With `nb_classes`
foreground classes (background excluded)::

    0                 BACKGROUND
    1                 BOUNDARY
    2                 core of foreground class 1
    ...
    nb_classes + 1    core of foreground class `nb_classes`

`nb_classes=2`, the default, is the marker-negative/marker-positive layout
of those three cohorts; `CORE_NEGATIVE` and `CORE_POSITIVE` are its two
core values, which `sepia/tasks/instance_segmentation.py` also hardcodes
(2 and 3).
"""

import numpy as np
from skimage.morphology import erosion

BACKGROUND = 0
BOUNDARY = 1

#: Core value of foreground class 1. Core values run contiguously upward
#: from here, so foreground class `c` maps to `CORE_OFFSET + c - 1`.
CORE_OFFSET = 2

#: The two core values of the default binary layout.
CORE_NEGATIVE = CORE_OFFSET  # foreground class 1
CORE_POSITIVE = CORE_OFFSET + 1  # foreground class 2

_EROSION_FOOTPRINT = np.ones((3, 3), dtype=bool)


def core_value(class_id: int) -> int:
    """
    Target value of foreground class `class_id`, 1-based as in `class_map`
    (0 is background): `CORE_OFFSET + class_id - 1`.
    """
    return CORE_OFFSET + class_id - 1


def derive_training_mask(
    instance_map: np.ndarray, class_map: np.ndarray, nb_classes: int = 2
) -> np.ndarray:
    """
    The dense training target of one tile, (H, W) uint8 in [0, nb_classes + 1].

    `instance_map` is (H, W) int, 0 for background, else an instance id;
    `class_map` is (H, W) uint8, 0 for background, else a foreground class
    in [1, nb_classes]. Raises ValueError when `nb_classes` < 1.

    Each instance's footprint is eroded by one pixel with a full 3x3
    square: the eroded core takes `core_value` of the instance's class and
    the removed ring is BOUNDARY. An instance that erodes to nothing (a
    one-pixel fragment at a tile edge) keeps its centroid pixel as core, so
    it is not dropped from the target.

    An instance's class is the one holding a strict absolute majority of
    its labelled (non-background) pixels, class 1 when none does; at most
    one class can. Out-of-range `class_map` values (lynsec_256_20X has
    them, see `_sanitize_class_map` in
    `sepia.tasks.cellvit_instance_segmentation`) stay in the denominator, so
    they can dilute a majority but never create one.
    """
    if nb_classes < 1:
        raise ValueError(f"nb_classes must be >= 1, got {nb_classes}.")

    mask = np.full(instance_map.shape, BACKGROUND, dtype=np.uint8)

    for instance_id in np.unique(instance_map):
        if instance_id == 0:
            continue

        footprint = instance_map == instance_id
        core = erosion(footprint, footprint=_EROSION_FOOTPRINT)

        if not core.any():
            ys, xs = np.nonzero(footprint)
            cy, cx = int(round(ys.mean())), int(round(xs.mean()))
            core = np.zeros_like(footprint)
            core[cy, cx] = True

        boundary = footprint & ~core

        mask[boundary] = BOUNDARY
        mask[core] = core_value(
            _majority_class(class_map[footprint], nb_classes)
        )

    return mask


def _majority_class(pixel_classes: np.ndarray, nb_classes: int) -> int:
    """
    The foreground class holding a strict majority of one instance's
    labelled `pixel_classes` (its `class_map` values, background 0
    dropped), else class 1, also when none is labelled.
    """
    labelled = pixel_classes[pixel_classes != 0]
    total = labelled.size
    if total == 0:
        return 1

    # `labelled` may hold out-of-range values: bincount sizes itself to the
    # largest value present (uint8: at most 256 bins) and only the valid
    # classes are read, so the rest stay in the denominator.
    counts = np.bincount(labelled)
    for class_id in range(2, nb_classes + 1):
        if class_id < counts.size and counts[class_id] / total > 0.5:
            return class_id
    return 1
