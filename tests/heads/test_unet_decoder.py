import torch

from sepia.heads.unet_decoder import UNetDecoderHead


def test_unet_decoder_head():
    """
    Test UNet Decoder Head.
    """
    batch_size = 2

    # Create decoder head.
    decoder = UNetDecoderHead(
        encoder_channels=[8, 16, 32],
        decoder_channels=[8, 16],
        nb_classes=3,  # 3 segmentation classes.
    )

    # Create fake features.
    features = {
        "level_0": torch.randn(batch_size, 8, 32, 32),
        "level_1": torch.randn(batch_size, 16, 16, 16),
        "level_2": torch.randn(batch_size, 32, 8, 8),
    }

    # Forward pass.
    with torch.no_grad():
        segmentation = decoder(features)

    assert segmentation.shape == (batch_size, 3, 32, 32)
