"""UNet decoder for dense predictions from multi-scale encoder features."""

import torch
import torch.nn as nn
import torch.nn.functional as F


class UpBlock(nn.Module):
    """Upsample lower-resolution features and fuse an encoder skip."""

    def __init__(
        self,
        in_channels: int,
        skip_channels: int,
        out_channels: int,
    ):
        super().__init__()

        self.upsample = nn.ConvTranspose2d(
            in_channels,
            in_channels // 2,
            kernel_size=2,
            stride=2,
        )

        concat_channels = (in_channels // 2) + skip_channels

        self.conv_block = nn.Sequential(
            nn.Conv2d(concat_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(
        self,
        x: torch.Tensor,
        skip: torch.Tensor,
    ) -> torch.Tensor:
        """Return (B, C_out, H_skip, W_skip) features at the skip's resolution.

        `x` is (B, C_in, H, W); `skip` is (B, C_skip, H_skip, W_skip).
        A skip dimension can be 2*H (even grid) or 2*H-1 (odd grid), so
        output dimensions need not be exactly twice the input's.
        """
        x = self.upsample(x)

        # Odd grids can overshoot the skip by one (25 -> 13 -> 26).
        # Resize instead of cropping away the last feature row/column;
        # matching sizes pass through unchanged.
        if x.shape[-2:] != skip.shape[-2:]:
            x = F.interpolate(
                x, size=skip.shape[-2:], mode="bilinear", align_corners=False
            )

        x = torch.cat([skip, x], dim=1)
        x = self.conv_block(x)
        return x


class UNetDecoderHead(nn.Module):
    """Decode a feature pyramid to logits at the finest encoder resolution.

    `encoder_channels` and `decoder_channels` run finest to coarsest;
    the decoder list has one fewer level. Target-mask alignment is
    handled outside the head, with no final upsampling here.
    """

    def __init__(
        self,
        encoder_channels: list[int],
        decoder_channels: list[int],
        nb_classes: int,
    ):
        super().__init__()

        if len(decoder_channels) != len(encoder_channels) - 1:
            raise ValueError(
                f"decoder_channels must have {len(encoder_channels) - 1} elements, "
                f"got {len(decoder_channels)}."
            )

        self.encoder_channels = encoder_channels
        self.decoder_channels = decoder_channels
        self.nb_classes = nb_classes

        # Build upsampling blocks from coarsest to finest.
        self.up_blocks = nn.ModuleList()
        in_channels = encoder_channels[-1]

        for i in range(len(encoder_channels) - 1):
            skip_channels = encoder_channels[-(i + 2)]
            out_channels = decoder_channels[-(i + 1)]

            self.up_blocks.append(
                UpBlock(
                    in_channels=in_channels,
                    skip_channels=skip_channels,
                    out_channels=out_channels,
                )
            )
            in_channels = out_channels

        self.final_conv = nn.Conv2d(
            decoder_channels[0], nb_classes, kernel_size=1
        )

    def forward(self, features: dict[str, torch.Tensor]) -> torch.Tensor:
        """Return (B, nb_classes, H_0, W_0) logits at `level_0` resolution.

        `features` has `len(encoder_channels)` keys, `level_0` (finest)
        through `level_N` (bottleneck), each with shape (B, C_i, H_i, W_i).
        Consecutive levels approximately halve spatial size; odd grids
        are aligned to their skip by `UpBlock`.
        """
        nb_levels = len(self.encoder_channels)
        feature_list = [features[f"level_{i}"] for i in range(nb_levels)]

        x = feature_list[-1]
        for i, up_block in enumerate(self.up_blocks):
            skip = feature_list[-(i + 2)]
            x = up_block(x, skip)

        x = self.final_conv(x)
        return x
