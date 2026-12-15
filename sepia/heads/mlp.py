"""MLP probe for pre-extracted foundation-model features."""

import torch
import torch.nn as nn


class MLPHead(nn.Module):
    """Map feature vectors to logits with ReLU/dropout hidden layers."""

    def __init__(
        self,
        in_features: int,
        hidden_dims: list[int],
        nb_classes: int,
        dropout: float = 0.5,
    ):
        super().__init__()

        layers = []
        dims = [in_features] + hidden_dims + [nb_classes]

        for i in range(len(dims) - 1):
            layers.append(nn.Linear(dims[i], dims[i + 1]))
            # No activation after last layer.
            if i < len(dims) - 2:
                layers.extend([nn.ReLU(), nn.Dropout(dropout)])

        self.mlp = nn.Sequential(*layers)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """Return (B, nb_classes) logits from (B, in_features) features.

        Spatial inputs are rejected; callers must pool them before this head.
        """
        # Spatial features must be pooled by the caller before this head.
        if features.dim() != 2:
            raise ValueError(
                f"Input features must have 2 dimensions, got {features.dim()}."
            )

        logits = self.mlp(features)
        return logits
