import torch

from sepia.model.base import BaseModel


class OfflineModel(BaseModel):
    """
    A trainable head on stored features, without a backbone: `forward` hands
    `task.get_model_inputs(batch)` to the head as keyword arguments.
    """

    def forward(self, batch: dict) -> torch.Tensor:
        inputs = self.task.get_model_inputs(batch)
        return self.head(**inputs)
