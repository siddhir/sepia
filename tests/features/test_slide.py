"""
Tests for sepia.features.slide.extract_slide_features.
"""

import pytest
import torch
import torch.nn as nn

from sepia.features.slide import extract_slide_features


class FakeFeatureExtractor(nn.Module):
    """
    Fake model that returns 2D features (B, D) from patches (B, C, H, W).

    Simulates a foundation model with internal spatial pooling.
    """

    def __init__(self, in_channels: int = 3, feature_dim: int = 8):
        super().__init__()
        self.feature_dim = feature_dim
        self.conv = nn.Conv2d(
            in_channels, feature_dim, kernel_size=3, padding=1
        )
        self.pool = nn.AdaptiveAvgPool2d(1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # (B, C, H, W) -> (B, D)
        x = self.conv(x)
        x = self.pool(x)
        return x.view(x.size(0), -1)


class BadModel3DOutput(nn.Module):
    """
    Model that returns 3D features instead of 2D.

    Used to test error handling.
    """

    def __init__(self, feature_dim: int = 8):
        super().__init__()
        self.feature_dim = feature_dim
        self.conv = nn.Conv2d(3, feature_dim, kernel_size=3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Returns (B, D, H, W) instead of (B, D).
        return self.conv(x)


@pytest.fixture
def fake_model() -> FakeFeatureExtractor:
    """
    Create a fake feature extractor model.
    """
    return FakeFeatureExtractor(in_channels=3, feature_dim=8)


def test_output_shape_no_mask(fake_model: FakeFeatureExtractor):
    """
    Test output shape without mask.
    """
    batch_size = 2
    nb_patches = 5
    C, H, W = 3, 32, 32

    slides = torch.randn(batch_size, nb_patches, C, H, W)

    features = extract_slide_features(
        model=fake_model,
        slides=slides,
        masks=None,
        is_training=False,
    )

    assert features.shape == (batch_size, nb_patches, fake_model.feature_dim)


def test_single_slide_single_patch(fake_model: FakeFeatureExtractor):
    """
    Test edge case with single slide and single patch.
    """
    slides = torch.randn(1, 1, 3, 32, 32)

    features = extract_slide_features(
        model=fake_model,
        slides=slides,
        is_training=False,
    )

    assert features.shape == (1, 1, fake_model.feature_dim)


def test_all_patches_masked(fake_model: FakeFeatureExtractor):
    """
    Test edge case where all patches are masked.
    """
    batch_size = 2
    nb_patches = 4

    slides = torch.randn(batch_size, nb_patches, 3, 32, 32)
    masks = torch.zeros(batch_size, nb_patches)  # All masked.

    features = extract_slide_features(
        model=fake_model,
        slides=slides,
        masks=masks,
        is_training=False,
    )

    # All features should be zeros.
    assert features.shape == (batch_size, nb_patches, fake_model.feature_dim)
    assert torch.all(features == 0)


def test_partial_mask_per_slide(fake_model: FakeFeatureExtractor):
    """
    Test different mask patterns per slide.
    """
    slides = torch.randn(3, 5, 3, 32, 32)
    masks = torch.tensor(
        [
            [1, 1, 1, 0, 0],  # 3 valid.
            [1, 0, 1, 0, 1],  # 3 valid, non-contiguous.
            [0, 0, 0, 0, 1],  # 1 valid.
        ],
        dtype=torch.float32,
    )

    features = extract_slide_features(
        model=fake_model,
        slides=slides,
        masks=masks,
        is_training=False,
    )

    # Check masked positions.
    assert torch.all(features[0, 3:] == 0)
    assert torch.all(features[1, [1, 3]] == 0)
    assert torch.all(features[2, :4] == 0)

    # Check valid positions are non-zero.
    assert not torch.all(features[0, :3] == 0)
    assert not torch.all(features[1, [0, 2, 4]] == 0)
    assert not torch.all(features[2, 4] == 0)


def test_eval_mode_deterministic(fake_model: FakeFeatureExtractor):
    """
    Test that eval mode produces deterministic outputs.
    """
    slides = torch.randn(2, 4, 3, 32, 32)

    features1 = extract_slide_features(
        model=fake_model,
        slides=slides,
        is_training=False,
    )
    features2 = extract_slide_features(
        model=fake_model,
        slides=slides,
        is_training=False,
    )

    assert torch.allclose(features1, features2)


def test_model_set_to_eval_mode(fake_model: FakeFeatureExtractor):
    """
    Test that model is set to eval mode when is_training=False.
    """
    fake_model.train()  # Start in train mode.
    slides = torch.randn(1, 2, 3, 32, 32)

    extract_slide_features(
        model=fake_model,
        slides=slides,
        is_training=False,
    )

    assert not fake_model.training


def test_model_set_to_train_mode(fake_model: FakeFeatureExtractor):
    """
    Test that model is set to train mode when is_training=True.
    """
    fake_model.eval()  # Start in eval mode.
    slides = torch.randn(1, 2, 3, 32, 32)

    extract_slide_features(
        model=fake_model,
        slides=slides,
        is_training=True,
    )

    assert fake_model.training


def test_model_must_return_2d_features():
    """
    Test that model returning non-2D features raises error.
    """
    bad_model = BadModel3DOutput(feature_dim=8)
    slides = torch.randn(2, 3, 3, 32, 32)

    with pytest.raises(ValueError, match="Model should return 2D features"):
        extract_slide_features(
            model=bad_model,
            slides=slides,
            is_training=False,
        )


def test_no_gradients_in_eval_mode(fake_model: FakeFeatureExtractor):
    """
    Test that no gradients are computed in eval mode.
    """
    slides = torch.randn(2, 3, 3, 32, 32, requires_grad=True)

    features = extract_slide_features(
        model=fake_model,
        slides=slides,
        is_training=False,
    )

    # Features should not require grad (computed with torch.no_grad).
    assert not features.requires_grad


def test_gradients_in_train_mode(fake_model: FakeFeatureExtractor):
    """
    Test that gradients flow in train mode.
    """
    slides = torch.randn(2, 3, 3, 32, 32, requires_grad=True)

    features = extract_slide_features(
        model=fake_model,
        slides=slides,
        is_training=True,
    )

    # Features should require grad.
    assert features.requires_grad

    # Backward should work.
    loss = features.sum()
    loss.backward()

    assert slides.grad is not None
