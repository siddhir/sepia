"""Adapt plain ViT hidden states to multi-scale spatial features."""

import torch
import torch.nn as nn


class ViTAdapter(nn.Module):
    """DPT-style spatial pyramid (Ranftl et al., 2021).

    Following "Vision Transformers for Dense Prediction", selected ViT
    layers are projected with 1x1 convolutions and spatially resampled.
    `layer_indices`, `out_channels` and `spatial_scales` have equal length
    and run finest to coarsest. Typical four-level layer indices are
    [2, 5, 8, 11] for ViT-B, [5, 11, 17, 23] for ViT-L,
    [7, 15, 23, 31] for ViT-H and [9, 19, 29, 39] for ViT-g.

    Scales are relative to the native patch grid and must be powers of
    two (including reciprocal powers). For UNet's factor-two pyramid,
    use e.g. [4.0, 2.0, 1.0, 0.5]. Odd downsampled dimensions round up.
    """

    def __init__(
        self,
        embed_dim: int,
        layer_indices: list[int],
        out_channels: list[int],
        spatial_scales: list[float],
    ):
        super().__init__()

        if not (len(layer_indices) == len(out_channels) == len(spatial_scales)):
            raise ValueError(
                f"layer_indices, out_channels, and spatial_scales must have "
                f"the same length, got {len(layer_indices)}, "
                f"{len(out_channels)}, and {len(spatial_scales)}."
            )

        self.layer_indices = layer_indices
        self.spatial_scales = spatial_scales

        self.projections = nn.ModuleList()
        self.resamplers = nn.ModuleList()

        for c_out, scale in zip(out_channels, spatial_scales, strict=True):
            self.projections.append(nn.Conv2d(embed_dim, c_out, kernel_size=1))
            self.resamplers.append(_build_resampler(c_out, scale))

    def reset_parameters(self) -> None:
        """Redraw learnable parameters from the current torch RNG.

        The loader's first initialization is ambient. `Runner` calls this
        under `_seed_everything(seed)` before the initial snapshot and for
        every (fold, seed), ensuring reproducible, seed-specific weights.
        """
        for module in self.modules():
            reset = getattr(module, "reset_parameters", None)
            if module is not self and callable(reset):
                reset()

    def forward(
        self,
        all_hidden_states: list[torch.Tensor],
        grid_size: tuple[int, int],
    ) -> dict[str, torch.Tensor]:
        """Return `level_i` feature maps of shape (B, out_channels[i], H_i, W_i).

        Hidden states are (B, N, D); `grid_size` is (H, W) in patches.
        Each selected layer must contain at least H*W tokens. The last H*W
        are spatial tokens, allowing any leading CLS/register tokens.
        Spatial sizes follow each resampler's scale and convolution rounding.
        """
        H, W = grid_size
        features = {}

        for level, (layer_idx, proj, resampler) in enumerate(
            zip(
                self.layer_indices,
                self.projections,
                self.resamplers,
                strict=True,
            )
        ):
            tokens = all_hidden_states[layer_idx]  # (B, N_total, D)
            N_total = tokens.shape[1]

            if N_total < H * W:
                raise ValueError(
                    f"Expected at least {H * W} tokens for grid_size={grid_size}, "
                    f"got {N_total} at layer {layer_idx}."
                )

            # Strip any prefix tokens (CLS, registers) by keeping the last H*W.
            tokens = tokens[:, -H * W :, :]

            # Tokens (B, H*W, D) -> spatial grid (B, D, H, W).
            x = (
                tokens.permute(0, 2, 1)
                .contiguous()
                .reshape(-1, tokens.shape[-1], H, W)
            )

            x = proj(x)
            x = resampler(x)

            features[f"level_{level}"] = x

        return features


def _build_resampler(channels: int, scale: float) -> nn.Module:
    """Resample spatially while preserving channels; scale must be a power of two.

    Use transposed convolutions above 1, identity at 1, and stride-two
    convolutions below 1 (reciprocal powers of two).
    """
    if scale == 1.0:
        return nn.Identity()

    if scale > 1.0:
        factor = int(round(scale))
        if factor & (factor - 1) != 0 or factor != scale:
            raise ValueError(
                f"Upsampling scale must be a positive power of 2, got {scale}."
            )
        layers = []
        current = 1
        while current < factor:
            layers.append(
                nn.ConvTranspose2d(channels, channels, kernel_size=2, stride=2)
            )
            current *= 2
        return nn.Sequential(*layers)

    factor = int(round(1.0 / scale))
    if factor & (factor - 1) != 0 or abs(1.0 / factor - scale) > 1e-6:
        raise ValueError(
            f"Downsampling scale must be 1 over a positive power of 2, got {scale}."
        )
    layers = []
    current = 1
    while current < factor:
        layers.append(
            nn.Conv2d(channels, channels, kernel_size=3, stride=2, padding=1)
        )
        current *= 2
    return nn.Sequential(*layers)
