import torch
import torch.nn as nn

from sepia.tasks.base import BaseTask


class BaseModel(nn.Module):
    """
    A task's model: it holds `task` and builds the task's head on first
    access, so the head's initial weights come from the RNG state of that
    moment. Subclasses implement `forward(batch)`.
    """

    def __init__(self, task: BaseTask):
        super().__init__()

        self.task = task
        self._head: nn.Module | None = None

    @property
    def head(self) -> nn.Module:
        """The task's head (`task.get_head()`), built on first access."""
        if self._head is None:
            self._head = self.task.get_head()
        return self._head

    def reset_head(self) -> None:
        """
        Drop the head here and in the task (`BaseTask.get_head` caches its
        own, and would hand the stale head back), so the next access builds
        a fresh one under the current RNG state.
        """
        self._head = None
        self.task.reset_head()

    def reset_adapter(self) -> None:
        """
        Re-initialise any trainable adapter under the current RNG state.

        No-op here: only `OnlineModel` carries one. Called by the Runner
        right after seeding, before the head is (re)built.
        """

    def forward(self, batch: dict) -> torch.Tensor:
        """The model's output for `batch`; the subclasses implement it."""
        raise NotImplementedError
