from abc import ABC, abstractmethod

import torch
import torch.nn as nn

from sepia.datasets.benchmark import DatasetStats, StatsComputer
from sepia.transforms.base import TaskTransform, Transform


class BaseTask(ABC):
    """Task contract for data transforms, head construction, loss and metrics."""

    def __init__(self):
        self._head: nn.Module | None = None
        self.is_setup = False

    @property
    def stats_computer(self) -> StatsComputer:
        """Return the default statistics computer (no task-specific statistics)."""
        return StatsComputer()

    def setup(self, stats: DatasetStats):
        """Mark dataset statistics as available before transforms and head creation.

        The runner calls this after computing statistics; overrides extract
        their required fields and call `super().setup(stats)`.
        """
        self.is_setup = True

    @property
    def apply_model_transform(self) -> bool:
        """Whether to apply the model's image transform (True for raw pixels).

        Feature-backed tasks override with False; the runner then calls
        `dataset.suppress_model_transform()` to avoid normalizing features.
        """
        return True

    def get_initial_transform(self) -> Transform | None:
        """Return structural preprocessing, such as padding or tile selection."""
        return None

    def get_augmentations_transform(self) -> TaskTransform | None:
        """Return training-only augmentations, if any."""
        return None

    def get_final_transform(self) -> TaskTransform | None:
        """Return final input/label processing, if any."""
        return None

    def get_head(self) -> nn.Module:
        """Return the cached head, building it lazily after `setup()`."""
        if not self.is_setup:
            raise RuntimeError(
                "Task must be setup with dataset statistics before building head. "
                "Call task.setup(stats) first."
            )

        if self._head is None:
            self._head = self.build_head()

        return self._head

    def reset_head(self) -> None:
        """Drop the cached head; the next build uses the current random state."""
        self._head = None

    @abstractmethod
    def build_head(self) -> nn.Module:
        """Construct the trainable head for this task."""
        raise NotImplementedError

    def get_model_inputs(self, batch: dict) -> dict:
        """Return forward kwargs: head inputs offline, backbone inputs online.

        Offline inputs usually contain features and metadata; online inputs
        usually contain `{"x": image}`.
        """
        return batch

    def get_extra_head_inputs(self, batch: dict) -> dict:
        """Return online head kwargs for metadata not passed to the backbone."""
        return {}

    @abstractmethod
    def compute_loss(self, logits: torch.Tensor, batch: dict) -> torch.Tensor:
        """Return the training loss from model/head logits and batch targets."""
        raise NotImplementedError()

    def skip_optimizer_step(self, batch: dict) -> bool:
        """Whether this batch has no training signal (False by default).

        Tasks with undefined loss may return a graph-connected constant from
        `compute_loss` and skip the optimizer update: zero gradients alone
        still allow AdamW momentum and weight decay to move parameters.
        The scheduler and step counter advance, preserving the step budget
        and learning-rate schedule.
        """
        return False

    def probs_to_preds(self, probs: torch.Tensor) -> torch.Tensor:
        """Convert probabilities to class predictions independently of `postprocess`.

        This also supports probabilities produced outside this task.
        """
        raise NotImplementedError(
            f"{type(self).__name__} does not implement probs_to_preds; "
            "it cannot turn probabilities into predictions."
        )

    @abstractmethod
    def postprocess(self, logits: torch.Tensor, batch: dict) -> dict:
        """Return task outputs from model logits and batch targets."""
        raise NotImplementedError()

    @abstractmethod
    def compute_metrics(self, outputs: dict) -> dict:
        """Return this task's metric set from postprocessed outputs."""
        raise NotImplementedError()
