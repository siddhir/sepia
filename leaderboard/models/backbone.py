"""What the benchmark needs from a model, and the two encoders built on it.

Each model's `leaderboard/models/<key>/model.py` has a `build()` that
returns a `Backbone`: `TimmViT` or `HFViT` around the loaded network, or
the model's own subclass when it is exceptional (Mettle, OMNI, CONCH v1.5,
GenBio-PathFM, RudolfV-2). The benchmark reaches a backbone through one of
two encoders:

- `tile_encoder(key, config_model)`: a `TileEncoder`, one vector per tile
  (`Backbone.embedding` under the config's `extract_mode`), for the cached
  tile and slide features and the robustness evaluation;
- `dense_encoder(key, config_model)`: a `DenseEncoder`, the multi-scale maps
  of a trainable `ViTAdapter` on the raw outputs of the blocks the head
  config names, for the online dense tasks.

Both return `(module, device)`, the module in eval mode on
`config_model["extract"]["device"]`. Precision is the encoders' alone:
float16 autocast when the device is "cuda", float32 elsewhere, and float32
on the way out (`autocast_dtype`, which the feature-cache fingerprint
reads too). The model files are device-free.

The test fixture: `tiny_backbone` is a seeded convolutional network built
from its own config, whose dense forward returns three maps directly, with
no block tokens and no adapter. It is outside the `Backbone` contract. It
stays in `leaderboard.models.MODELS` (so the benchmark, the smoke checks and
the fake master list it like any model), but its `build(config_model,
dense=...)` takes the config and returns `(module, device)` itself, so both
helpers branch on its key before anything else and never call it without
its config. `make setup` skips it: it has no Hub repository.
"""

from __future__ import annotations

import torch
from torch import Tensor, nn

from sepia.heads.vit_adapter import ViTAdapter


def autocast_dtype(device: str | None) -> str | None:
    """The forward pass's autocast dtype on `device`: "float16" on "cuda",
    None (float32, no autocast) anywhere else.

    The one precision rule: both encoders apply it, and the feature-cache
    fingerprint hashes it, since a cache extracted on the CPU holds other
    vectors than one extracted on a GPU.
    """
    return "float16" if device == "cuda" else None


def _run(device: str, fn, *args):
    """`fn(*args)`, under `autocast_dtype(device)`'s autocast when it has
    one.
    """
    dtype = autocast_dtype(device)
    if dtype is None:
        return fn(*args)
    with torch.autocast(device_type="cuda", dtype=getattr(torch, dtype)):
        return fn(*args)


def _pool(tokens: Tensor, mode: str, num_prefix_tokens: int) -> Tensor:
    """Token 0 ("cls"), or token 0 beside the mean of the patch tokens, the
    tokens after `num_prefix_tokens` ("concat"): the CLS and any register
    tokens are left out of the mean.
    """
    cls = tokens[:, 0]
    if mode == "concat":
        patches = tokens[:, num_prefix_tokens:].mean(1)
        return torch.cat([cls, patches], dim=-1)
    return cls


class Backbone(nn.Module):
    """What the benchmark needs from a model. Each model file implements it.

    Attributes
    ----------
    patch_size: int
        The grid the dense path divides the input by.
    dense_dim: int
        The width of what `block_tokens` returns: the `ViTAdapter`'s
        `embed_dim`.
    num_prefix_tokens: int
        The tokens in front of the patches (CLS, registers, OMNI's teacher
        tokens) that `block_tokens` drops.
    modes: tuple[str, ...]
        The `extract_mode`s `embedding` supports.
    """

    patch_size: int
    dense_dim: int
    num_prefix_tokens: int
    modes: tuple[str, ...] = ("cls", "concat")

    def embedding(self, x: Tensor, mode: str) -> Tensor:
        """The tile vector the tile heads consume, `(B, D_mode)`."""
        raise NotImplementedError

    def block_tokens(self, x: Tensor, indices: list[int]) -> list[Tensor]:
        """Per block `i` of `indices`, its output patch tokens,
        `(B, P, dense_dim)`.

        Block `i` is the `i`-th block of the network (the timm convention
        the client configs carry), its output as the block returned it:
        never passed through the final norm, prefix tokens dropped.
        """
        raise NotImplementedError


class TimmViT(Backbone):
    """A timm `VisionTransformer`.

    `embedding` pools `forward_features` (final-normed tokens);
    `block_tokens` is `forward_intermediates`, whose block outputs are
    raw (`norm=False`) with the prefix tokens dropped. `patch_size`,
    `dense_dim` and `num_prefix_tokens` are read from the model.
    """

    def __init__(self, model: nn.Module):
        super().__init__()
        self.model = model
        self.patch_size = int(model.patch_embed.patch_size[0])
        self.dense_dim = int(model.embed_dim)
        self.num_prefix_tokens = int(model.num_prefix_tokens)

    def embedding(self, x: Tensor, mode: str) -> Tensor:
        return _pool(
            self.model.forward_features(x), mode, self.num_prefix_tokens
        )

    def block_tokens(self, x: Tensor, indices: list[int]) -> list[Tensor]:
        return self.model.forward_intermediates(
            x,
            output_fmt="NLC",
            indices=indices,
            return_prefix_tokens=False,
            intermediates_only=True,
        )


class HFViT(Backbone):
    """A transformers vision model called as `model(pixel_values=x)`.

    `embedding` pools `last_hidden_state`. `block_tokens` reads
    `output_hidden_states`, whose entry 0 is the patch embedding and entry
    `k` block `k - 1`'s output, so block `i` is `hidden_states[i + 1]`.
    The prefix is CLS plus `config.num_register_tokens` registers (CLS
    alone when the config has no such field).

    `interpolate_pos_encoding=True` passes that flag to every forward: an HF
    `ViTModel` (phikon) refuses any input but its pretrained size without
    it; DINOv2-style models interpolate on their own, and Hibou's remote
    code rejects the keyword, so it is set only where the forward takes it.
    """

    def __init__(
        self, model: nn.Module, interpolate_pos_encoding: bool = False
    ):
        super().__init__()
        self.model = model
        self.patch_size = int(model.config.patch_size)
        self.dense_dim = int(model.config.hidden_size)
        self.num_prefix_tokens = 1 + int(
            getattr(model.config, "num_register_tokens", 0)
        )
        self.interpolate_pos_encoding = interpolate_pos_encoding

    def _forward(self, x: Tensor, **kwargs):
        if self.interpolate_pos_encoding:
            kwargs["interpolate_pos_encoding"] = True
        return self.model(pixel_values=x, **kwargs)

    def embedding(self, x: Tensor, mode: str) -> Tensor:
        return _pool(
            self._forward(x).last_hidden_state, mode, self.num_prefix_tokens
        )

    def block_tokens(self, x: Tensor, indices: list[int]) -> list[Tensor]:
        hidden_states = self._forward(
            x, output_hidden_states=True
        ).hidden_states
        return [
            hidden_states[i + 1][:, self.num_prefix_tokens :] for i in indices
        ]


class TileEncoder(nn.Module):
    """`forward(x)`: `backbone.embedding(x, mode)` in float32, under float16
    autocast when `device` is "cuda" (`autocast_dtype`).

    Refuses a `mode` the backbone does not list in its `modes`.
    """

    def __init__(self, backbone: Backbone, mode: str, device: str):
        super().__init__()
        if mode not in backbone.modes:
            raise ValueError(
                f"extract_mode {mode!r} is not one of this model's modes "
                f"{backbone.modes}."
            )
        self.model = backbone
        self.mode = mode
        self.device = device

    def forward(self, x: Tensor) -> Tensor:
        return _run(self.device, self.model.embedding, x, self.mode).float()


class DenseEncoder(nn.Module):
    """`forward(x)`: the `ViTAdapter`'s multi-scale maps of the backbone's
    block outputs, `{"level_<i>": (B, C_i, H_i, W_i)}`.

    The adapter is built here at `backbone.dense_dim`, from the head
    config's `encoder_channels` (its levels and channels, scales 4, 2, 1,
    1/2, ...) and `layer_indices` (the blocks it reads). The backbone runs
    under `torch.no_grad()` and autocast as `TileEncoder`; its block tokens
    reach the adapter in float32, outside both, so the adapter builds its
    graph and trains. `no_grad`, not `inference_mode`: `OnlineModel`
    feeds these tensors to the trainable adapter, which must save them for
    backward, and an inference-mode tensor cannot be saved. `OnlineModel`
    freezes `model` (the backbone) and trains `adapter`.
    """

    def __init__(self, backbone: Backbone, head_config: dict, device: str):
        super().__init__()
        n_levels = len(head_config["encoder_channels"])
        self.model = backbone
        self.adapter = ViTAdapter(
            embed_dim=backbone.dense_dim,
            layer_indices=list(range(n_levels)),
            spatial_scales=[4 / (2**i) for i in range(n_levels)],
            out_channels=head_config["encoder_channels"],
        )
        self.device = device
        self.layer_indices = list(head_config["layer_indices"])

    def forward(self, x: Tensor) -> dict[str, Tensor]:
        h_in, w_in = x.shape[-2:]
        patch = self.model.patch_size
        with torch.no_grad():
            tokens = _run(
                self.device, self.model.block_tokens, x, self.layer_indices
            )
        return self.adapter(
            [t.float() for t in tokens],
            grid_size=(h_in // patch, w_in // patch),
        )


def _tiny_backbone(config_model: dict, dense: bool) -> tuple[nn.Module, str]:
    """The fixture's own build (module docstring)."""
    from leaderboard.models.tiny_backbone import model as tiny_backbone

    return tiny_backbone.build(config_model, dense=dense)


def tile_encoder(key: str, config_model: dict) -> tuple[nn.Module, str]:
    """`MODELS[key]`'s `TileEncoder` under the config's `extract_mode`
    (default "cls"), in eval mode on `config_model["extract"]["device"]`,
    and that device.
    """
    if key == "tiny_backbone":
        return _tiny_backbone(config_model, dense=False)
    from leaderboard.models import MODELS

    extract = config_model["extract"]
    device = extract["device"]
    encoder = TileEncoder(
        MODELS[key](), extract.get("extract_mode", "cls"), device
    )
    return encoder.eval().to(device), device


def dense_encoder(key: str, config_model: dict) -> tuple[nn.Module, str]:
    """`MODELS[key]`'s `DenseEncoder` for the config's `head`, in eval mode
    on `config_model["extract"]["device"]`, and that device.
    """
    if key == "tiny_backbone":
        return _tiny_backbone(config_model, dense=True)
    from leaderboard.models import MODELS

    device = config_model["extract"]["device"]
    encoder = DenseEncoder(MODELS[key](), config_model["head"], device)
    return encoder.eval().to(device), device
