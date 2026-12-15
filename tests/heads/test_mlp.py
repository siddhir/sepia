import pytest
import torch

from sepia.heads.mlp import MLPHead


@pytest.mark.parametrize(
    "hidden_dims",
    [
        ([]),
        ([32]),
        ([64, 16]),
    ],
)
def test_mlp_head(hidden_dims: list[int]):
    """
    Test MLP Probing Head.
    """
    batch_size = 4
    feature_dim = 8

    # Create head.
    head = MLPHead(
        in_features=feature_dim,
        hidden_dims=hidden_dims,
        nb_classes=3,
    )

    # Fake features from tiles: (B, D).
    features = torch.randn(batch_size, feature_dim)

    # Forward pass through FM + head
    with torch.no_grad():
        logits = head(features)  # (B, 3)

    assert logits.shape == (batch_size, 3), (
        f"Expected (4, 3), got {logits.shape}"
    )
