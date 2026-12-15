"""Attention-based MIL pooling (Ilse, Tomczak & Welling, 2018)."""

import torch
import torch.nn as nn
import torch.nn.functional as F


class ABMILHead(nn.Module):
    """Pool a bag of tile features into slide-level logits."""

    def __init__(
        self,
        in_features: int,
        hidden_features: int = 256,
        nb_classes: int = 2,
        dropout: float = 0.0,
    ):
        super().__init__()

        self.in_features = in_features
        self.hidden_features = hidden_features
        self.nb_classes = nb_classes

        self.attention = nn.Sequential(
            nn.Linear(in_features, hidden_features),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_features, 1),
        )

        self.classifier = nn.Linear(in_features, nb_classes)

    def _mask_attention_scores(
        self, raw_scores: torch.Tensor, masks: torch.Tensor | None
    ) -> torch.Tensor:
        """Mask padding in scores of shape (B, T, 1) before tile-axis softmax.

        `masks` is (B, T): 1 is valid, 0 is padding. Padding scores become
        -inf. An all-masked bag instead gets graph-connected zero scores
        (`raw_scores * 0.0`), giving uniform 1/T attention without NaNs.
        The zero-score fallback uses the same graph-connected-zero
        convention as `DiceLoss.ignore_empty` and `cox_ph_loss`.
        """
        if masks is None:
            return raw_scores

        pad_mask = masks.unsqueeze(-1) == 0  # (batch_size, nb_patches, 1)
        empty_bag = pad_mask.all(dim=1, keepdim=True)  # (batch_size, 1, 1)
        masked_scores = raw_scores.masked_fill(pad_mask, float("-inf"))
        return torch.where(
            empty_bag.expand_as(raw_scores), raw_scores * 0.0, masked_scores
        )

    def forward(
        self, features: torch.Tensor, masks: None | torch.Tensor = None
    ) -> torch.Tensor:
        """Return (B, nb_classes) logits from (B, T, in_features) features.

        Optional (B, T) masks mark valid tiles with 1 and padding with 0;
        all-masked bags use the uniform fallback in `_mask_attention_scores`.
        """
        batch_size, nb_patches, _ = features.shape

        attention_scores = self.attention(features)

        attention_scores = self._mask_attention_scores(attention_scores, masks)

        attention_weights = F.softmax(attention_scores, dim=1)

        # Pool tiles, retaining shape (batch_size, in_features).
        aggregated_features = torch.sum(attention_weights * features, dim=1)

        logits = self.classifier(aggregated_features)
        return logits
