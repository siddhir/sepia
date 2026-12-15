"""CellViT-style instance head with independent NP, HV and NC decoders.

Each branch has its own upsampling stack and skips; only the frozen
backbone encoder is shared via `sepia.model.online.OnlineModel`.
"""

import torch
import torch.nn as nn

from sepia.heads.unet_decoder import UNetDecoderHead


class CellViTHead(nn.Module):
    """Decode nuclear probability, horizontal/vertical offsets and cell class.

    Encoder and decoder channels run finest to coarsest, as in
    `UNetDecoderHead`. `nc_classes` includes background (e.g. LyNSeC:
    background/negative/positive).
    """

    def __init__(
        self,
        encoder_channels: list[int],
        decoder_channels: list[int],
        nc_classes: int,
    ):
        super().__init__()

        self.np_branch = UNetDecoderHead(
            encoder_channels=encoder_channels,
            decoder_channels=decoder_channels,
            nb_classes=1,
        )
        self.hv_branch = UNetDecoderHead(
            encoder_channels=encoder_channels,
            decoder_channels=decoder_channels,
            nb_classes=2,
        )
        self.nc_branch = UNetDecoderHead(
            encoder_channels=encoder_channels,
            decoder_channels=decoder_channels,
            nb_classes=nc_classes,
        )

    def forward(
        self, features: dict[str, torch.Tensor]
    ) -> dict[str, torch.Tensor]:
        """Return NP (B, 1, H, W), HV (B, 2, H, W), NC (B, nc_classes, H, W).

        `features` uses `level_0` (finest) through `level_N` (coarsest),
        as in `UNetDecoderHead`; H and W match `level_0`.
        """
        return {
            "np": self.np_branch(features),
            "hv": self.hv_branch(features),
            "nc": self.nc_branch(features),
        }
