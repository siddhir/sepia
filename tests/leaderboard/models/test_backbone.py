"""
The shared layer, `leaderboard/models/backbone.py`, without network or
real weights: `TimmViT` and `HFViT` (pooling, prefix tokens, block
selection), `TileEncoder` and `DenseEncoder` (precision, the frozen
backbone beside a trainable adapter) and the two helpers.

The fake models duck-type only what each class touches. The raw-block tests
build tiny, randomly initialised REAL timm and transformers ViTs, because
what they pin is those libraries' own behaviour -- that
`forward_intermediates` and `hidden_states` return block outputs before the
final norm -- and a fake would only restate that assumption.

Three failure modes are pinned: an encoder forward run under
`torch.inference_mode()`, whose outputs can never enter a later
autograd-tracked op, so the adapter would never build a graph (`OnlineModel`
does not wrap the whole backbone call in `torch.no_grad()`,
`tests/model/test_online.py`); reading transformers' `hidden_states[i]`,
one block early; and a "concat" mean that takes in the register tokens.
"""

from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from leaderboard.models import backbone as backbone_module
from leaderboard.models.backbone import (
    Backbone,
    DenseEncoder,
    HFViT,
    TileEncoder,
    TimmViT,
    autocast_dtype,
    dense_encoder,
    tile_encoder,
)

EMBED_DIM = 8
GRID = (2, 2)
N_TOKENS = GRID[0] * GRID[1]
LAYER_INDICES = [0, 1, 2, 3]
PATCH_SIZE = 2
IMG_SIZE = GRID[0] * PATCH_SIZE  # square input
N_REG = 2  # register tokens on the tiny real ViTs below
DEPTH = len(LAYER_INDICES)

#: Four levels at the native grid's channels, as a client config's `head`.
HEAD = {
    "in_features": EMBED_DIM,
    "layer_indices": LAYER_INDICES,
    "encoder_channels": [4, 4, 4, 4],
}


def _pooled(x: torch.Tensor) -> torch.Tensor:
    """One value per image, repeated to `(B, EMBED_DIM)`, whatever the
    channel count.
    """
    return x.mean(dim=(1, 2, 3)).unsqueeze(1).expand(-1, EMBED_DIM)


def _freeze(module: nn.Module) -> None:
    """Mirrors what `OnlineModel.__init__` does to the true encoder."""
    for p in module.parameters():
        p.requires_grad = False


def _sum_over_levels(features: dict[str, torch.Tensor]) -> torch.Tensor:
    return sum(f.mean() for f in features.values())


class _FakeTimmModel(nn.Module):
    """Duck-types the pieces of a timm ViT that `TimmViT` reads."""

    def __init__(self, n_reg: int = 0):
        super().__init__()
        self.linear = nn.Linear(EMBED_DIM, EMBED_DIM)
        self.patch_embed = SimpleNamespace(patch_size=(PATCH_SIZE,))
        self.embed_dim = EMBED_DIM
        self.num_prefix_tokens = 1 + n_reg

    def forward_intermediates(
        self, x, output_fmt, indices, return_prefix_tokens, intermediates_only
    ):
        hidden = self.linear(_pooled(x)).unsqueeze(1).expand(-1, N_TOKENS, -1)
        return [hidden for _ in indices]


class _FakeHFModel(nn.Module):
    """A transformers model for `HFViT`: `.config` and a
    `pixel_values=`-taking call returning `.hidden_states` (the embedding
    first, then one entry per block, entry k scaled by k + 1 so a test can
    tell them apart) and a `last_hidden_state` of CLS, `n_reg` registers
    and the patches, each group set to values that show which tokens a
    mean took in -- CLS 0, registers 100, patch k equal to k.
    """

    def __init__(self, n_reg: int | None = None):
        super().__init__()
        config = {"patch_size": PATCH_SIZE, "hidden_size": EMBED_DIM}
        if n_reg is not None:
            config["num_register_tokens"] = n_reg
        self.config = SimpleNamespace(**config)
        self.n_reg = n_reg or 0
        self.linear = nn.Linear(EMBED_DIM, EMBED_DIM)

    def forward(self, pixel_values, output_hidden_states=False):
        b = pixel_values.shape[0]
        n = 1 + self.n_reg + N_TOKENS
        hidden = self.linear(_pooled(pixel_values)).unsqueeze(1)
        hidden = hidden.expand(-1, n, -1)
        cls = torch.zeros(b, 1, EMBED_DIM)
        registers = torch.full((b, self.n_reg, EMBED_DIM), 100.0)
        patches = torch.arange(N_TOKENS, dtype=torch.float32)
        patches = patches.view(1, N_TOKENS, 1).expand(b, -1, EMBED_DIM)
        return SimpleNamespace(
            last_hidden_state=torch.cat([cls, registers, patches], dim=1),
            hidden_states=tuple(hidden * (k + 1) for k in range(DEPTH + 1)),
        )


def _pixels(batch: int = 2) -> torch.Tensor:
    return torch.randn(batch, 3, IMG_SIZE, IMG_SIZE)


# ------------------------------------------------------------------------------
# Pooling and prefix tokens.
# ------------------------------------------------------------------------------


class TestHFViTConcatSkipsRegisters:
    """`concat` averages the PATCH tokens only. Averaging
    `last_hidden_state[:, 1:]` would, on Hibou (4 registers) and RudolfV-2
    (8), fold the register tokens into the mean.
    """

    @pytest.mark.parametrize("n_reg", [None, 4, 8])
    def test_patch_mean_leaves_out_cls_and_registers(self, n_reg):
        # `None` is a config without the field at all (phikon's ViTConfig):
        # CLS alone is skipped.
        encoder = TileEncoder(HFViT(_FakeHFModel(n_reg)), "concat", "cpu")
        out = encoder(torch.randn(2, 3, IMG_SIZE, IMG_SIZE))
        assert out.shape == (2, 2 * EMBED_DIM)
        torch.testing.assert_close(
            out[:, :EMBED_DIM], torch.zeros(2, EMBED_DIM)
        )
        patch_mean = (N_TOKENS - 1) / 2  # mean of 0 .. N_TOKENS - 1
        torch.testing.assert_close(
            out[:, EMBED_DIM:], torch.full((2, EMBED_DIM), patch_mean)
        )

    def test_cls_is_token_zero(self):
        encoder = TileEncoder(HFViT(_FakeHFModel(4)), "cls", "cpu")
        out = encoder(torch.randn(2, 3, IMG_SIZE, IMG_SIZE))
        torch.testing.assert_close(out, torch.zeros(2, EMBED_DIM))


class TestTimmViTPooling:
    def test_concat_leaves_out_cls_and_registers(self):
        vit = _tiny_timm_vit()
        x = torch.randn(2, 3, IMG_SIZE, IMG_SIZE)
        with torch.no_grad():
            tokens = vit.forward_features(x)
            cls = TileEncoder(TimmViT(vit), "cls", "cpu")(x)
            concat = TileEncoder(TimmViT(vit), "concat", "cpu")(x)

        assert vit.num_prefix_tokens == 1 + N_REG
        torch.testing.assert_close(cls, tokens[:, 0])
        torch.testing.assert_close(
            concat,
            torch.cat([tokens[:, 0], tokens[:, 1 + N_REG :].mean(1)], -1),
        )

    def test_attributes_are_read_from_the_model(self):
        backbone = TimmViT(_tiny_timm_vit())

        assert backbone.patch_size == PATCH_SIZE
        assert backbone.dense_dim == EMBED_DIM
        assert backbone.num_prefix_tokens == 1 + N_REG
        assert backbone.modes == ("cls", "concat")


class TestTileEncoderModes:
    def test_a_mode_the_backbone_does_not_list_is_refused(self):
        class _ClsOnly(TimmViT):
            modes = ("cls",)

        backbone = _ClsOnly(_tiny_timm_vit())
        TileEncoder(backbone, "cls", "cpu")
        with pytest.raises(ValueError, match="concat"):
            TileEncoder(backbone, "concat", "cpu")


# ------------------------------------------------------------------------------
# Block selection.
# ------------------------------------------------------------------------------


class TestHFViTBlockConvention:
    """`indices` are BLOCK indices (the timm convention) for every backbone.
    transformers' `hidden_states[0]` is the embedding, so block `i` is
    `hidden_states[i + 1]`.
    """

    def test_block_i_is_hidden_state_i_plus_one(self):
        model = _FakeHFModel()
        x = torch.randn(1, 3, IMG_SIZE, IMG_SIZE)
        outputs = model(pixel_values=x).hidden_states
        block_0, block_3 = HFViT(model).block_tokens(x, [0, 3])
        # Block 0's output is the SECOND entry, block 3's the fifth (last).
        torch.testing.assert_close(block_0, outputs[1][:, 1:])
        torch.testing.assert_close(block_3, outputs[4][:, 1:])
        assert not torch.allclose(block_0, outputs[0][:, 1:])

    def test_the_prefix_is_cls_and_the_registers(self):
        model = _FakeHFModel(n_reg=4)
        x = torch.randn(1, 3, IMG_SIZE, IMG_SIZE)
        (block,) = HFViT(model).block_tokens(x, [1])
        assert block.shape == (1, N_TOKENS, EMBED_DIM)


class _RecordingModel(nn.Module):
    """Records the keyword arguments its forward was called with."""

    def __init__(self):
        super().__init__()
        self.seen: dict = {}
        self.config = SimpleNamespace(patch_size=16, hidden_size=EMBED_DIM)

    def forward(self, pixel_values, **kwargs):
        self.seen = dict(kwargs)
        b = pixel_values.shape[0]
        n = (pixel_values.shape[-1] // 16) ** 2 + 1
        states = [torch.zeros(b, n, EMBED_DIM) for _ in range(DEPTH + 1)]
        return SimpleNamespace(
            hidden_states=states, last_hidden_state=states[-1]
        )


class TestInterpolatePosEncoding:
    """An HF `ViTModel` raises on any input but its pretrained size unless
    the forward is passed `interpolate_pos_encoding=True`. Should the tile
    and the dense path disagree on it, phikon would accept any tile size
    for extraction and raise "Input image size (192*192) doesn't match
    model (224*224)" on the dense path for the identical tile. `HFViT`
    passes the flag on both paths, and only when set: Hibou's remote code
    rejects it.
    """

    @pytest.mark.parametrize("path", ["embedding", "block_tokens"])
    def test_the_flag_reaches_both_paths_when_set(self, path):
        model = _RecordingModel()
        backbone = HFViT(model, interpolate_pos_encoding=True)
        x = torch.zeros(1, 3, 192, 192)
        if path == "embedding":
            backbone.embedding(x, "cls")
        else:
            backbone.block_tokens(x, [1, 2])
            assert model.seen.get("output_hidden_states") is True
        assert model.seen.get("interpolate_pos_encoding") is True

    def test_the_flag_is_absent_when_unset(self):
        model = _RecordingModel()
        HFViT(model).block_tokens(torch.zeros(1, 3, 192, 192), [1, 2])

        assert "interpolate_pos_encoding" not in model.seen
        assert model.seen.get("output_hidden_states") is True


# ------------------------------------------------------------------------------
# The raw-block rule, across implementations.
# ------------------------------------------------------------------------------


def _perturb_norm(norm: nn.Module) -> None:
    """Give a final LayerNorm a non-trivial affine, so applying it moves
    every token visibly rather than only re-standardising it.
    """
    with torch.no_grad():
        norm.weight.copy_(torch.linspace(0.5, 2.0, norm.weight.numel()))
        norm.bias.copy_(torch.linspace(-1.0, 1.0, norm.bias.numel()))


def _tiny_timm_vit() -> nn.Module:
    vision_transformer = pytest.importorskip("timm.models.vision_transformer")
    torch.manual_seed(0)
    vit = vision_transformer.VisionTransformer(
        img_size=IMG_SIZE,
        patch_size=PATCH_SIZE,
        embed_dim=EMBED_DIM,
        depth=DEPTH,
        num_heads=2,
        mlp_ratio=2.0,
        num_classes=0,
        reg_tokens=N_REG,
    )
    _perturb_norm(vit.norm)
    return vit.eval()


def _tiny_hf_vit() -> nn.Module:
    transformers = pytest.importorskip("transformers")
    torch.manual_seed(0)
    config = transformers.Dinov2WithRegistersConfig(
        hidden_size=EMBED_DIM,
        num_hidden_layers=DEPTH,
        num_attention_heads=2,
        intermediate_size=2 * EMBED_DIM,
        patch_size=PATCH_SIZE,
        image_size=IMG_SIZE,
        num_register_tokens=N_REG,
    )
    model = transformers.Dinov2WithRegistersModel(config)
    _perturb_norm(model.layernorm)
    return model.eval()


def raw_block_outputs(blocks, n_prefix: int, run) -> list[torch.Tensor]:
    """Each block's output as the block returned it, prefix dropped.

    Captured by the test's own hooks while `run()` does an ordinary forward,
    so the reference shares no code with any backbone under test.
    """
    captured: dict[int, torch.Tensor] = {}

    def _capture(k: int):
        def hook(_module, _inputs, output):
            captured[k] = output[0] if isinstance(output, tuple) else output

        return hook

    handles = [
        blk.register_forward_hook(_capture(k)) for k, blk in enumerate(blocks)
    ]
    try:
        with torch.no_grad():
            run()
    finally:
        for h in handles:
            h.remove()
    return [captured[k][:, n_prefix:] for k in range(len(blocks))]


class TestTimmAndHFBlocksAreRaw:
    """The dense protocol: level `i` is block `i`'s output as the block
    returned it, never passed through the backbone's final norm (neither
    the adapter's 1x1 convs nor the decoder's BatchNorm can undo a
    per-token LayerNorm). CONCH's trunk walk and RudolfV-2's hooks are held
    to the same reference in their own test files.
    """

    def test_timm_blocks_are_the_raw_block_outputs(self):
        vit = _tiny_timm_vit()
        x = torch.randn(2, 3, IMG_SIZE, IMG_SIZE)
        raw = raw_block_outputs(
            vit.blocks, 1 + N_REG, lambda: vit.forward_features(x)
        )
        with torch.no_grad():
            levels = TimmViT(vit).block_tokens(x, LAYER_INDICES)

        for i in range(DEPTH):
            torch.testing.assert_close(levels[i], raw[i])
            assert not torch.allclose(levels[i], vit.norm(raw[i]), atol=1e-3)

    def test_hf_blocks_are_the_raw_block_outputs(self):
        model = _tiny_hf_vit()
        x = torch.randn(2, 3, IMG_SIZE, IMG_SIZE)
        raw = raw_block_outputs(
            model.encoder.layer, 1 + N_REG, lambda: model(pixel_values=x)
        )
        with torch.no_grad():
            levels = HFViT(model).block_tokens(x, LAYER_INDICES)

        for i in range(DEPTH):
            torch.testing.assert_close(levels[i], raw[i])
            normed = model.layernorm(raw[i])
            assert not torch.allclose(levels[i], normed, atol=1e-3)


# ------------------------------------------------------------------------------
# The dense encoder: a frozen backbone beside a trainable adapter.
# ------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "make", [lambda: TimmViT(_FakeTimmModel()), lambda: HFViT(_FakeHFModel())]
)
class TestDenseEncoderGradFlow:
    def test_adapter_gets_grad_frozen_backbone_does_not(self, make):
        backbone = make()
        _freeze(backbone)
        encoder = DenseEncoder(backbone, HEAD, "cpu")

        # No outer `torch.no_grad()`: this is how `OnlineModel.forward`
        # calls a backbone that has an `adapter`.
        features = encoder(_pixels())
        _sum_over_levels(features).backward()

        assert all(p.grad is not None for p in encoder.adapter.parameters())
        assert all(p.grad is None for p in backbone.parameters())

    def test_block_tokens_are_not_inference_tensors(self, make):
        backbone = make()
        captured = []
        original = backbone.block_tokens

        def spy(x, indices):
            out = original(x, indices)
            captured.extend(out)
            return out

        backbone.block_tokens = spy
        DenseEncoder(backbone, HEAD, "cpu")(_pixels())

        assert captured
        assert all(not t.is_inference() for t in captured)


class TestDenseEncoderShape:
    def test_the_adapter_is_built_at_the_backbones_width(self):
        """Never from the head config's `in_features`, which is doubled
        under "concat" (2D) and is CONCH's pooled 768, not its trunk's 1024.
        """
        head = dict(HEAD, in_features=2 * EMBED_DIM)
        encoder = DenseEncoder(TimmViT(_FakeTimmModel()), head, "cpu")

        for projection in encoder.adapter.projections:
            assert projection.in_channels == EMBED_DIM

    def test_levels_follow_encoder_channels_at_scales_4_2_1_half(self):
        head = dict(HEAD, layer_indices=[0, 1, 2], encoder_channels=[3, 5, 7])
        encoder = DenseEncoder(TimmViT(_FakeTimmModel()), head, "cpu")

        assert encoder.layer_indices == [0, 1, 2]
        assert encoder.adapter.spatial_scales == [4.0, 2.0, 1.0]
        assert [p.out_channels for p in encoder.adapter.projections] == [
            3,
            5,
            7,
        ]
        out = encoder(_pixels())
        assert [tuple(v.shape[1:]) for v in out.values()] == [
            (3, 8, 8),
            (5, 4, 4),
            (7, 2, 2),
        ]

    def test_the_grid_is_the_input_over_the_patch_size(self):
        seen = {}

        class _Spy(nn.Module):
            def forward(self, hidden_states, grid_size):
                seen["grid"] = grid_size
                return {}

        encoder = DenseEncoder(TimmViT(_FakeTimmModel()), HEAD, "cpu")
        encoder.adapter = _Spy()
        encoder(torch.randn(1, 3, 6, 10))

        assert seen["grid"] == (3, 5)


# ------------------------------------------------------------------------------
# Precision.
# ------------------------------------------------------------------------------


class TestPrecision:
    def test_the_rule(self):
        assert autocast_dtype("cuda") == "float16"
        for device in ("cpu", "mps", "cuda:0", None):
            assert autocast_dtype(device) is None

    def test_the_output_is_float32(self):
        class _Half(TimmViT):
            def embedding(self, x, mode):
                return super().embedding(x, mode).half()

        out = TileEncoder(_Half(_tiny_timm_vit()), "cls", "cpu")(
            torch.randn(1, 3, IMG_SIZE, IMG_SIZE)
        )
        assert out.dtype == torch.float32

    @pytest.mark.parametrize("device", ["cuda", "cpu"])
    def test_both_encoders_autocast_to_float16_on_cuda_only(
        self, device, monkeypatch
    ):
        """No CUDA here: `torch.autocast` is recorded rather than run."""
        entered = []

        class _Recorder:
            def __init__(self, device_type, dtype):
                entered.append((device_type, dtype))

            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False

        monkeypatch.setattr(backbone_module.torch, "autocast", _Recorder)
        tile = TileEncoder(TimmViT(_tiny_timm_vit()), "cls", device)
        dense = DenseEncoder(TimmViT(_FakeTimmModel()), HEAD, device)
        tile(torch.randn(1, 3, IMG_SIZE, IMG_SIZE))
        dense(_pixels(batch=1))

        expected = [("cuda", torch.float16)] * 2 if device == "cuda" else []
        assert entered == expected


# ------------------------------------------------------------------------------
# The helpers.
# ------------------------------------------------------------------------------


class TestHelpers:
    @pytest.fixture
    def fake_model(self, monkeypatch):
        """`MODELS["fake"]`, a tiny timm ViT."""
        from leaderboard import models

        monkeypatch.setitem(
            models.MODELS, "fake", lambda: TimmViT(_tiny_timm_vit())
        )

    def test_tile_encoder_reads_the_mode_and_the_device(self, fake_model):
        encoder, device = tile_encoder(
            "fake", {"extract": {"device": "cpu", "extract_mode": "concat"}}
        )

        assert device == "cpu"
        assert isinstance(encoder, TileEncoder)
        assert encoder.mode == "concat"
        assert not encoder.training

    def test_the_mode_defaults_to_cls(self, fake_model):
        encoder, _ = tile_encoder("fake", {"extract": {"device": "cpu"}})

        assert encoder.mode == "cls"

    def test_dense_encoder_reads_the_head(self, fake_model):
        encoder, device = dense_encoder(
            "fake", {"extract": {"device": "cpu"}, "head": HEAD}
        )

        assert device == "cpu"
        assert isinstance(encoder, DenseEncoder)
        assert isinstance(encoder.model, Backbone)
        assert encoder.layer_indices == LAYER_INDICES
        assert not encoder.training

    def test_the_fixture_branch_comes_before_the_contract(self, monkeypatch):
        """`tiny_backbone` is built from its config and returns its own
        maps: no `Backbone`, no adapter.
        """
        from leaderboard.models.tiny_backbone.tiny_backbone import TinyBackbone

        config = {
            "backbone": {
                "source": "leaderboard.models.tiny_backbone.tiny_backbone",
                "type": "TinyBackbone",
                "in_channels": 3,
                "hidden_channels": 8,
                "nb_layers": 3,
            },
            "extract": {"device": "cpu"},
        }
        tile, _ = tile_encoder("tiny_backbone", config)
        dense, _ = dense_encoder("tiny_backbone", config)

        assert isinstance(tile, TinyBackbone)
        assert isinstance(dense, TinyBackbone)
        x = torch.randn(2, 3, 16, 16)
        with torch.no_grad():
            assert tile(x).shape == (2, 8)
            assert sorted(dense(x)) == ["level_0", "level_1", "level_2"]
