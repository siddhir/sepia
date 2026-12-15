"""
RudolfV-2 (`leaderboard/models/rudolfv2/model.py`) without network or weights.

The remote `RudolfModel.forward(pixel_values, return_dict)` takes no other
argument, so `RudolfV2.block_tokens` captures the outputs of
`model.model.blocks` with forward hooks.
"""

from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from leaderboard.models.backbone import DenseEncoder, HFViT, TileEncoder
from leaderboard.models.rudolfv2 import model as rudolfv2
from tests.leaderboard.models.test_backbone import (
    DEPTH,
    EMBED_DIM,
    IMG_SIZE,
    LAYER_INDICES,
    N_REG,
    N_TOKENS,
    PATCH_SIZE,
    _tiny_hf_vit,
    raw_block_outputs,
)

pytest.importorskip("transformers")

HEAD = {
    "in_features": EMBED_DIM,
    "layer_indices": LAYER_INDICES,
    "encoder_channels": [4, 4, 4, 4],
}


class _FakeBlock(nn.Module):
    """Returns `(tokens, grid)` like RudolfV's `EncoderBlock.forward`."""

    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(EMBED_DIM, EMBED_DIM)

    def forward(self, x, grid):
        return self.linear(x), grid


class _FakeRudolf(nn.Module):
    """A transformers-style model whose forward takes NO
    `output_hidden_states` -- the RudolfV-2 shape -- with 8 register tokens,
    its blocks at `.model.blocks` and its width as `config.embed_dim`.
    """

    N_REG = 8

    def __init__(self, depth=DEPTH):
        super().__init__()
        self.config = SimpleNamespace(
            patch_size=PATCH_SIZE,
            embed_dim=EMBED_DIM,
            num_register_tokens=self.N_REG,
        )
        self.embed = nn.Linear(3, EMBED_DIM)
        inner = nn.Module()
        inner.blocks = nn.ModuleList(_FakeBlock() for _ in range(depth))
        self.model = inner

    def forward(self, pixel_values, return_dict=None):
        pooled = pixel_values.mean(dim=(2, 3))  # (B, 3)
        x = self.embed(pooled).unsqueeze(1)
        x = x.expand(-1, 1 + self.N_REG + N_TOKENS, -1)
        grid = 2
        for block in self.model.blocks:
            x, grid = block(x, grid)
        return SimpleNamespace(last_hidden_state=x, pooler_output=x[:, 0])


def _pixels(batch: int = 2) -> torch.Tensor:
    return torch.randn(batch, 3, IMG_SIZE, IMG_SIZE)


class TestRudolfV2:
    module = rudolfv2

    def test_its_attributes_come_from_the_rudolf_config(self):
        module = self.module
        backbone = module.RudolfV2(_FakeRudolf())

        assert backbone.patch_size == PATCH_SIZE
        assert backbone.dense_dim == EMBED_DIM
        assert backbone.num_prefix_tokens == 1 + _FakeRudolf.N_REG
        assert backbone.interpolate_pos_encoding is False

    def test_prefix_tokens_are_stripped_and_levels_match(self):
        module = self.module
        hidden = module.RudolfV2(_FakeRudolf()).block_tokens(
            _pixels(), LAYER_INDICES
        )
        assert len(hidden) == len(LAYER_INDICES)
        assert all(h.shape == (2, N_TOKENS, EMBED_DIM) for h in hidden)

    def test_adapter_gets_grad_frozen_encoder_does_not(self):
        module = self.module
        model = _FakeRudolf()
        for p in model.parameters():
            p.requires_grad = False
        encoder = DenseEncoder(module.RudolfV2(model), HEAD, "cpu")
        out = encoder(_pixels())
        sum(f.mean() for f in out.values()).backward()
        assert any(p.grad is not None for p in encoder.adapter.parameters())
        assert all(p.grad is None for p in model.parameters())

    def test_hooks_are_removed_after_each_forward(self):
        module = self.module
        model = _FakeRudolf()
        module.RudolfV2(model).block_tokens(_pixels(1), LAYER_INDICES)
        assert all(not block._forward_hooks for block in model.model.blocks)

    def test_hook_output_matches_a_direct_call(self):
        module = self.module
        # What the hook captures at the last block is the model's own
        # last_hidden_state (no final norm in the fake), prefix stripped.
        model = _FakeRudolf()
        x = _pixels(1)
        with torch.no_grad():
            direct = model(pixel_values=x).last_hidden_state
        last = module.RudolfV2(model).block_tokens(x, LAYER_INDICES)[-1]
        assert torch.allclose(last, direct[:, 1 + model.N_REG :])

    def test_the_tile_embedding_is_the_cls(self):
        module = self.module
        model = _FakeRudolf()
        x = _pixels()
        with torch.no_grad():
            ref = model(pixel_values=x).last_hidden_state[:, 0]
            got = TileEncoder(module.RudolfV2(model), "cls", "cpu")(x)
        torch.testing.assert_close(got, ref)

    def test_out_of_range_layer_index_is_rejected(self):
        module = self.module
        backbone = module.RudolfV2(_FakeRudolf(depth=2))
        with pytest.raises(ValueError, match="only 2 blocks"):
            backbone.block_tokens(_pixels(1), [0, 1, 2, 3])

    def test_hooks_agree_with_hidden_states_on_one_model(self):
        module = self.module
        """The raw-block rule: on one real transformers ViT, the hooked
        blocks equal `HFViT`'s shifted `hidden_states` and the test's own
        block hooks, never the final-normed tokens.
        """
        model = _tiny_hf_vit()

        class _Shim(nn.Module):
            """The Dinov2 model behind RudolfModel's attribute names."""

            def __init__(self):
                super().__init__()
                self.inner = model
                self.model = SimpleNamespace(blocks=model.encoder.layer)
                self.config = SimpleNamespace(
                    patch_size=PATCH_SIZE,
                    embed_dim=EMBED_DIM,
                    num_register_tokens=N_REG,
                )

            def forward(self, pixel_values):
                return self.inner(pixel_values=pixel_values)

        x = _pixels()
        raw = raw_block_outputs(
            model.encoder.layer, 1 + N_REG, lambda: model(pixel_values=x)
        )
        with torch.no_grad():
            hooked = module.RudolfV2(_Shim()).block_tokens(x, LAYER_INDICES)
            hidden = HFViT(model).block_tokens(x, LAYER_INDICES)

        for i in range(DEPTH):
            torch.testing.assert_close(hooked[i], raw[i])
            torch.testing.assert_close(hidden[i], raw[i])
            normed = model.layernorm(raw[i])
            assert not torch.allclose(hooked[i], normed, atol=1e-3)

    def test_build_trusts_the_remote_code(self, fake_transformers):
        module = self.module
        seen = {}

        class FakeAutoModel:
            @staticmethod
            def from_pretrained(repo, **kwargs):
                seen.update(repo=repo, kwargs=kwargs)
                return _FakeRudolf()

        fake_transformers(AutoModel=FakeAutoModel)
        backbone = module.build()

        assert isinstance(backbone, module.RudolfV2)
        assert seen["repo"] == module.HF_REPO
        assert seen["kwargs"] == {"trust_remote_code": True}


def test_model_uses_the_expected_hugging_face_repository():
    import inspect

    assert rudolfv2.HF_REPO == "Aignostics/RudolfV-2"
    assert "class RudolfV2" in inspect.getsource(rudolfv2)
