from collections import Counter
from typing import Any

import torch
from pydantic import BaseModel, Field, field_validator


class DatasetStats(BaseModel):
    """Statistics of a split's samples; subclasses add the fields."""

    class Config:
        """Pydantic settings."""

        arbitrary_types_allowed = True  # For the torch.Tensor fields.


class LabelStats(DatasetStats):
    """
    Class counts, class weights and label encoding of a split.

    `model_post_init` checks `class_counts`, `class_weights` and, when
    given, `label_values` against `nb_classes`; the encoding is checked
    only when `label_to_idx` is supplied (then `idx_to_label` must be set
    and both must have `nb_classes` entries).
    """

    nb_classes: int = Field(..., description="Number of classes")
    class_counts: torch.Tensor = Field(
        ..., description="Count of samples per class"
    )
    class_weights: torch.Tensor = Field(
        ..., description="Class weights for balanced loss"
    )

    # Label encoding, None for numeric labels.
    label_to_idx: dict[Any, int] | None = Field(
        default=None,
        description="Mapping from label to index (for string labels)",
    )
    idx_to_label: list[Any] | None = Field(
        default=None, description="List of labels indexed by their integer code"
    )
    # The sorted distinct label values as the samples carry them, string or
    # numeric: for numeric labels the only record of which values the counts
    # are for. The runner's `_check_fold_label_alphabets` compares it across
    # folds.
    label_values: list[Any] | None = Field(
        default=None, description="Sorted distinct label values"
    )

    @field_validator("nb_classes")
    @classmethod
    def validate_nb_classes(cls, v):
        """At least one class."""
        if v < 1:
            raise ValueError(f"nb_classes must be >= 1, got {v}")
        return v

    @field_validator("class_counts", "class_weights")
    @classmethod
    def validate_tensors(cls, v, info):
        """A 1-D `torch.Tensor`."""
        if not isinstance(v, torch.Tensor):
            raise ValueError(f"{info.field_name} must be a torch.Tensor.")
        if v.dim() != 1:
            raise ValueError(f"{info.field_name} must be 1-dimensional")
        return v

    def model_post_init(self, __context):
        """
        Check counts, weights and, when given, `label_values` against
        `nb_classes`; the encoding only when `label_to_idx` is supplied.
        """
        if len(self.class_counts) != self.nb_classes:
            raise ValueError(
                f"class_counts length ({len(self.class_counts)}) "
                f"doesn't match nb_classes ({self.nb_classes})"
            )
        if len(self.class_weights) != self.nb_classes:
            raise ValueError(
                f"class_weights length ({len(self.class_weights)}) "
                f"doesn't match nb_classes ({self.nb_classes})"
            )

        if (
            self.label_values is not None
            and len(self.label_values) != self.nb_classes
        ):
            raise ValueError(
                f"label_values has {len(self.label_values)} entries "
                f"but nb_classes is {self.nb_classes}"
            )

        if self.label_to_idx is not None:
            if self.idx_to_label is None:
                raise ValueError(
                    "idx_to_label must be set if label_to_idx is set."
                )
            if len(self.label_to_idx) != self.nb_classes:
                raise ValueError(
                    f"label_to_idx has {len(self.label_to_idx)} entries "
                    f"but nb_classes is {self.nb_classes}"
                )
            if len(self.idx_to_label) != self.nb_classes:
                raise ValueError(
                    f"idx_to_label has {len(self.idx_to_label)} entries "
                    f"but nb_classes is {self.nb_classes}"
                )


class StatsComputer:
    """
    Computes a split's statistics from its samples' metadata; the base
    returns an empty `DatasetStats`.
    """

    def compute(self, samples: list[dict]) -> DatasetStats:
        """The statistics of `samples` (metadata dicts)."""
        return DatasetStats()


class LabelsStatsComputer(StatsComputer):
    """Label statistics, and an encoding for string labels."""

    def compute(self, samples: list[dict]) -> LabelStats:
        """
        `LabelStats` of `samples`, each with a `"label"`.

        Labels are strings or numbers as the first sample's is: strings are
        encoded in sorted order, numbers are counted as they are. The
        classes are the label values present, sorted; `class_weights` are
        the inverse frequencies `total / (nb_classes * count)`. Raises
        ValueError on an empty list.
        """
        if not samples:
            raise ValueError("Cannot compute stats on empty sample list.")

        labels = [sample["label"] for sample in samples]
        label_values = sorted(set(labels))

        label_to_idx: dict | None = None
        idx_to_label: list | None = None

        if isinstance(labels[0], str):
            unique_labels = sorted(set(labels))
            label_to_idx = {
                label: idx for idx, label in enumerate(unique_labels)
            }
            idx_to_label = unique_labels

            labels = [label_to_idx[label] for label in labels]

        label_counts = Counter(labels)
        sorted_label_indices = sorted(label_counts.keys())
        nb_classes = len(sorted_label_indices)

        class_counts = torch.tensor(
            [label_counts[label] for label in sorted_label_indices],
            dtype=torch.float32,
        )

        total = class_counts.sum()
        class_weights = total / (nb_classes * class_counts)

        return LabelStats(
            nb_classes=nb_classes,
            class_counts=class_counts,
            class_weights=class_weights,
            label_to_idx=label_to_idx,
            idx_to_label=idx_to_label,
            label_values=label_values,
        )
