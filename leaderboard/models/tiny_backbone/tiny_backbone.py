import torch
import torch.nn as nn

from leaderboard.models.tiny_backbone.block_bottleneck import BlockBottleneck


class TinyBackbone(nn.Module):
    """
    Small convolutional encoder, the synthetic test fixture (no Hub weights).

    An input block, then `nb_layers - 1` stages of 2x max-pool and a block,
    all at `hidden_channels`. With `return_skips` the forward returns every
    stage's map as `{"level_0": ..., "level_<i>": ...}`, finest first, for
    UNet skip connections; otherwise the last map, globally average-pooled,
    (B, hidden_channels).
    """

    def __init__(
        self,
        in_channels: int,
        hidden_channels: int,
        nb_layers: int,
        return_skips: bool = False,
    ):
        super().__init__()
        self.return_skips = return_skips

        self.input_block = BlockBottleneck(
            in_channels=in_channels, out_channels=hidden_channels
        )

        self.downsample_blocks = nn.ModuleList([
            nn.Sequential(
                nn.MaxPool2d(kernel_size=2, stride=2),
                BlockBottleneck(
                    in_channels=hidden_channels, out_channels=hidden_channels
                ),
            )
            for _ in range(nb_layers - 1)
        ])

        self.global_pool = nn.AdaptiveAvgPool2d(output_size=(1, 1))

    def forward(
        self,
        x: torch.Tensor,
    ) -> torch.Tensor | dict[str, torch.Tensor]:
        skips = {}

        x = self.input_block(x)
        skips["level_0"] = x

        for i, block in enumerate(self.downsample_blocks):
            x = block(x)
            skips[f"level_{i + 1}"] = x

        if self.return_skips:
            return skips

        return self.global_pool(x).squeeze(-1).squeeze(-1)
