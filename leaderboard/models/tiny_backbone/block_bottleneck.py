import torch
import torch.nn as nn


class BlockBottleneck(nn.Module):
    """
    Pre-activation residual block: (InstanceNorm, ReLU, 3x3 conv) twice, plus
    a 1x1-conv shortcut when the channel count changes.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
    ):
        super().__init__()

        self.act = nn.ReLU()

        # InstanceNorm2d's second positional argument is `eps`, so these set
        # eps to the channel count. Kept: changing it moves the synthetic
        # fixture's features.
        self.norm1 = nn.InstanceNorm2d(in_channels, in_channels)
        self.norm2 = nn.InstanceNorm2d(out_channels, out_channels)

        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, padding=1)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, padding=1)

        self.shortcut = (
            nn.Conv2d(in_channels, out_channels, 1)
            if in_channels != out_channels
            else nn.Identity()
        )

    def forward(
        self,
        x: torch.Tensor,
    ) -> torch.Tensor:
        residual = x

        x = self.norm1(x)
        x = self.act(x)
        x = self.conv1(x)

        x = self.norm2(x)
        x = self.act(x)
        x = self.conv2(x)

        return self.shortcut(residual) + x
