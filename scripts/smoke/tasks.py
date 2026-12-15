"""Check task wiring on synthetic data with the weightless `tiny_backbone`.

Build each task and model through `BuildContext` using a dataset's merged
config, then set up stats, build the head, run forward/backward and score
postprocessed outputs. Require a finite scalar loss and finite head
gradients; report non-finite metrics as notes.

`InstanceSegmentationTask` has no selecting dataset, so its spec borrows a
dense config and replaces the task/head blocks. Its result notes this.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch

from leaderboard.models.backbone import dense_encoder
from scripts.smoke.models import build_model_config
from scripts.smoke.result import FAILED, OK, SmokeResult
from sepia.datasets.benchmark import DatasetStats
from sepia.datasets.statistics import LabelsStatsComputer, LabelStats
from sepia.tasks.point_detection import gaussian_heatmap, pad_points
from sepia.utils import BuildContext

# Weightless fixture shared with the end-to-end setup smoke test.
TASK_MODEL = "tiny_backbone"

# TinyBackbone's H, H/2, H/4 skip levels and interpolated logits allow small
# inputs to exercise the dense path.
DENSE_SIDE = 64

# Heads accept any bag width; max_tiles sizes a dataset transform bypassed here.
MIL_TILES = 8


@dataclass(frozen=True)
class TaskSpec:
    """Task class and optional config substitutions for an unselected task.

    `module` identifies the task module in reports. `synthesize_from`
    selects a dataset config whose task/head blocks receive `overrides`
    and `head_overrides`.
    """

    module: str
    class_name: str
    synthesize_from: str | None = None
    overrides: dict = field(default_factory=dict)
    head_overrides: dict = field(default_factory=dict)


TASK_SPECS: tuple[TaskSpec, ...] = (
    TaskSpec(
        "cellvit_instance_segmentation", "CellViTInstanceSegmentationTask"
    ),
    TaskSpec(
        "instance_segmentation",
        "InstanceSegmentationTask",
        # No dataset selects this task; borrow the dense wiring and replace
        # the task/head blocks for its four-class scheme.
        synthesize_from="lynsec_256_20X",
        overrides={
            "source": "sepia.tasks.instance_segmentation",
            "type": "InstanceSegmentationTask",
            "target_size": [DENSE_SIDE, DENSE_SIDE],
            "use_augmentations": False,
        },
        head_overrides={"nb_classes": 4},
    ),
    TaskSpec("point_detection", "PointDetectionTask"),
    TaskSpec("segmentation", "SegmentationTask"),
    TaskSpec("survival", "SurvivalTask"),
    TaskSpec("tile_classification", "TileClassificationTask"),
    TaskSpec("tile_regression", "TileRegressionTask"),
    TaskSpec("wsi_classification", "WSIClassificationTask"),
    TaskSpec("wsi_regression", "WSIRegressionTask"),
)


def dataset_for_task(config: dict, class_name: str) -> str | None:
    """Return the first registered, configured dataset selecting `class_name`."""
    from leaderboard.datasets import DATASETS

    for dataset_key in DATASETS:
        # Registered external-only datasets may lack a master-config block.
        if dataset_key not in config:
            continue
        merged = build_model_config(
            config, TASK_MODEL, dataset_key, device="cpu"
        )
        if merged.get("task", {}).get("type") == class_name:
            return dataset_key
    return None


def _stats_for(task, nb_classes: int | None) -> DatasetStats:
    """Return label stats for categorical tasks, otherwise bare dataset stats.

    `ClassificationHeadMixin.setup` requires `LabelStats`; continuous
    targets must not receive class-count validation.
    """
    if not isinstance(task.stats_computer, LabelsStatsComputer):
        return DatasetStats()
    count = nb_classes or 2
    return LabelStats(
        nb_classes=count,
        class_counts=torch.ones(count),
        class_weights=torch.ones(count),
    )


def _label_batch(nb_classes: int) -> tuple[int, torch.Tensor]:
    """Return `(batch_size, labels)` with each class present twice.

    Multiclass one-vs-one AUROC requires every class in the target batch.
    """
    batch_size = 2 * nb_classes
    labels = torch.arange(batch_size, dtype=torch.int64) % nb_classes
    return batch_size, labels


def _dense_image(batch_size: int) -> torch.Tensor:
    """Return deterministic float32 images shaped `(B, 3, H, W)`.

    H and W equal `DENSE_SIDE`; values are in [0, 1], matching the final
    Scale/Permute transform output.
    """
    generator = torch.Generator().manual_seed(0)
    return torch.rand(
        batch_size, 3, DENSE_SIDE, DENSE_SIDE, generator=generator
    )


def _instance_targets(
    batch_size: int, nb_values: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return int64 `(instance_map, class_map)` tensors shaped `(B, H, W)`.

    Each sample has two square instances; classes stay below `nb_values`.
    """
    instance_map = torch.zeros(
        batch_size, DENSE_SIDE, DENSE_SIDE, dtype=torch.int64
    )
    class_map = torch.zeros_like(instance_map)
    for index in range(batch_size):
        instance_map[index, 8:16, 8:16] = 1
        instance_map[index, 32:40, 32:40] = 2
        class_map[index, 8:16, 8:16] = 1
        class_map[index, 32:40, 32:40] = min(2, nb_values - 1)
    return instance_map, class_map


def _semantic_instance_mask(batch_size: int) -> torch.Tensor:
    """Return the int64 `(B, H, W)` semantic mask for instance segmentation.

    Include all four watershed classes: background, boundary,
    core-negative and core-positive (0 through 3).
    """
    mask = torch.zeros(batch_size, DENSE_SIDE, DENSE_SIDE, dtype=torch.int64)
    mask[:, 7:17, 7:17] = 1
    mask[:, 9:15, 9:15] = 2
    mask[:, 31:41, 31:41] = 1
    mask[:, 33:39, 33:39] = 3
    return mask


def _point_targets(batch_size: int, nb_classes: int) -> dict:
    """Return heatmap, points_xy, points_class and n_points batch entries.

    Use the task's own heatmap and point-padding helpers.
    """
    points_xy = np.array([[16.0, 16.0], [40.0, 40.0]], dtype=np.float32)
    points_class = np.array([0, nb_classes - 1], dtype=np.int64)
    heatmap = gaussian_heatmap(
        points_xy=points_xy,
        points_class=points_class,
        shape=(DENSE_SIDE, DENSE_SIDE),
        nb_classes=nb_classes,
        sigma=3.0,
    )
    padded_xy, padded_class, n_points = pad_points(
        points_xy, points_class, max_points=8
    )
    return {
        "heatmap": torch.from_numpy(heatmap)
        .unsqueeze(0)
        .repeat(batch_size, 1, 1, 1),
        "points_xy": torch.from_numpy(padded_xy)
        .unsqueeze(0)
        .repeat(batch_size, 1, 1),
        "points_class": torch.from_numpy(padded_class)
        .unsqueeze(0)
        .repeat(batch_size, 1),
        "n_points": torch.full((batch_size,), n_points, dtype=torch.int64),
    }


def synthetic_batch(class_name: str, head: dict) -> dict:
    """Return a dataset-shaped batch for `model(batch)`, sized by `head`.

    Unknown task classes raise `KeyError` so the sweep reports missing
    coverage instead of silently passing an empty batch.
    """
    in_features = int(head["in_features"])

    if class_name == "TileClassificationTask":
        batch_size, labels = _label_batch(int(head["nb_classes"]))
        return {
            "features": torch.randn(batch_size, in_features),
            "label": labels,
        }
    if class_name == "TileRegressionTask":
        batch_size = 8
        return {
            "features": torch.randn(batch_size, in_features),
            "label": torch.linspace(0.0, 40.0, batch_size),
        }
    if class_name == "WSIClassificationTask":
        batch_size, labels = _label_batch(int(head["nb_classes"]))
        return {
            "features": torch.randn(batch_size, MIL_TILES, in_features),
            "mask": torch.ones(batch_size, MIL_TILES, dtype=torch.int64),
            "label": labels,
        }
    if class_name == "WSIRegressionTask":
        batch_size = 8
        return {
            "features": torch.randn(batch_size, MIL_TILES, in_features),
            "mask": torch.ones(batch_size, MIL_TILES, dtype=torch.int64),
            "label": torch.linspace(0.0, 90.0, batch_size),
        }
    if class_name == "SurvivalTask":
        batch_size = 8
        return {
            "features": torch.randn(batch_size, MIL_TILES, in_features),
            "mask": torch.ones(batch_size, MIL_TILES, dtype=torch.int64),
            "label": torch.linspace(1.0, 60.0, batch_size),
            # Cox loss needs an event; the c-index needs comparable pairs.
            "event": torch.tensor(
                [1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0], dtype=torch.float32
            ),
        }
    if class_name == "SegmentationTask":
        batch_size = 2
        nb_classes = int(head["nb_classes"])
        mask = torch.zeros(
            batch_size, DENSE_SIDE, DENSE_SIDE, dtype=torch.int64
        )
        mask[:, 8:32, 8:32] = nb_classes - 1
        return {"image": _dense_image(batch_size), "mask": mask}
    if class_name == "InstanceSegmentationTask":
        batch_size = 2
        instance_map, class_map = _instance_targets(
            batch_size, int(head["nb_classes"])
        )
        return {
            "image": _dense_image(batch_size),
            # Inherited segmentation loss consumes the semantic mask;
            # instance/class maps are separate scoring targets.
            "mask": _semantic_instance_mask(batch_size),
            "instance_map": instance_map,
            "class_map": class_map,
        }
    if class_name == "CellViTInstanceSegmentationTask":
        batch_size = 2
        instance_map, class_map = _instance_targets(
            batch_size, int(head["nc_classes"])
        )
        return {
            "image": _dense_image(batch_size),
            "instance_map": instance_map,
            "class_map": class_map,
        }
    if class_name == "PointDetectionTask":
        batch_size = 2
        batch = {"image": _dense_image(batch_size)}
        batch.update(_point_targets(batch_size, int(head["nb_classes"])))
        return batch
    raise KeyError(
        f"{class_name} has no synthetic batch in "
        "`scripts/smoke/tasks.py:synthetic_batch`; add one so the task is "
        "actually covered"
    )


def _detach(logits):
    """Detach logits, including CellViT's dict of np/hv/nc branches.

    Metrics convert postprocessed tensors to NumPy, which requires them
    to be detached from the gradient graph.
    """
    if isinstance(logits, dict):
        return {key: value.detach() for key, value in logits.items()}
    return logits.detach()


def _head_nb_classes(head: dict) -> int | None:
    """Return `nb_classes`, CellViT's `nc_classes`, or None from `head`."""
    for key in ("nb_classes", "nc_classes"):
        if key in head:
            return int(head[key])
    return None


def check_task(
    spec: TaskSpec,
    config: dict,
    dense_dataset: str,
    device: str = "cpu",
) -> SmokeResult:
    """Return one task row after building, forward/backward and scoring.

    Use a selecting dataset's merged config, or the substitutions in
    `spec` when none selects the task. Disclose synthesized configs in
    the row's notes. Build/setup failures may raise for `sweep` to record.
    """
    notes: list[str] = []
    dataset_key = dataset_for_task(config, spec.class_name)
    if dataset_key is None:
        if spec.synthesize_from is None:
            return SmokeResult(
                name=spec.class_name,
                kind="task",
                status=FAILED,
                detail=(
                    "no dataset in the master config selects this task and "
                    "no synthesized config is declared for it"
                ),
            )
        dataset_key = spec.synthesize_from or dense_dataset
        config_model = build_model_config(
            config, TASK_MODEL, dataset_key, device=device
        )
        config_model["task"] = {**spec.overrides, "device": device}
        config_model["head"] = {**config_model["head"], **spec.head_overrides}
        notes.append(
            f"no dataset selects this task; config synthesized from "
            f"{dataset_key}"
        )
    else:
        config_model = build_model_config(
            config, TASK_MODEL, dataset_key, device=device
        )

    head = config_model["head"]
    ctx = BuildContext(config_model)
    task = ctx.build("task", head_config=head)

    backbone = None
    if config_model.get("model", {}).get("type") == "OnlineModel":
        backbone, _ = dense_encoder(TASK_MODEL, config_model)
    model = ctx.build("model", task=task, backbone=backbone)

    task.setup(_stats_for(task, _head_nb_classes(head)))
    model.reset_head()
    model.train()

    batch = synthetic_batch(spec.class_name, head)
    logits = model(batch)

    problems: list[str] = []
    loss = task.compute_loss(logits, batch)
    if loss.ndim != 0:
        problems.append(f"compute_loss returned shape {tuple(loss.shape)}")
    if not torch.isfinite(loss):
        problems.append(f"loss is not finite ({loss.item()})")

    loss.backward()
    head_module = model.head
    grads = [
        param.grad
        for param in head_module.parameters()
        if param.requires_grad and param.grad is not None
    ]
    if not grads:
        problems.append(
            "backward reached no head parameter: the head cannot learn"
        )
    elif not all(torch.isfinite(grad).all() for grad in grads):
        problems.append("head gradients contain NaN or Inf")

    outputs = task.postprocess(_detach(logits), batch)
    metrics = task.compute_metrics(outputs)
    if not metrics:
        problems.append("compute_metrics returned nothing")
    non_finite = sorted(
        name
        for name, value in metrics.items()
        if isinstance(value, (int, float)) and not np.isfinite(value)
    )
    if non_finite:
        # Single-class targets or tied random predictions can yield NaN;
        # keep these visible without failing the wiring check.
        notes.append(f"non-finite metrics: {', '.join(non_finite)}")

    if problems:
        return SmokeResult(
            name=spec.class_name,
            kind="task",
            status=FAILED,
            detail="; ".join(problems)[:600],
            notes=notes,
        )
    return SmokeResult(
        name=spec.class_name,
        kind="task",
        status=OK,
        detail=(
            f"{dataset_key}, loss={loss.item():.4f}, "
            f"{len(metrics)} metrics ({', '.join(sorted(metrics)[:4])})"
        ),
        notes=notes,
    )
