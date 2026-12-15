"""
CONCH v1.5 (`leaderboard/models/conch_v1_5/model.py`) without the gated
TITAN download.

`_TitanStyleTrunk` is a tiny timm ViT behind the interface of TITAN's
vendored CONCH v1.5 trunk, the one `Conch.block_tokens` walks: the same
attributes, but `_pos_embed(x, w, h)` (it interpolates to the input size)
where timm's takes `x` alone. `_FakeConchTower` is the shape of
`return_conch()`'s tower: the trunk's normed tokens through an attention
pooler and a LayerNorm to one embedding per tile. CONCH's two rules: the
tile embedding pools the NORMED trunk, the dense levels are the RAW trunk
blocks.
"""

import pytest
import torch
import torch.nn as nn

from leaderboard.models.backbone import DenseEncoder, TileEncoder, TimmViT
from leaderboard.models.conch_v1_5 import model as conch
from tests.leaderboard.models.test_backbone import (
    DEPTH,
    EMBED_DIM,
    IMG_SIZE,
    LAYER_INDICES,
    _tiny_timm_vit,
    raw_block_outputs,
)

pytest.importorskip("transformers")


class _TitanStyleTrunk(nn.Module):
    """A timm ViT behind TITAN's trunk interface (module docstring). It
    shares the ViT's modules, so a backbone on either sees literally the
    same weights.
    """

    def __init__(self, vit: nn.Module):
        super().__init__()
        self.vit = vit
        self.patch_embed = vit.patch_embed
        self.patch_drop = vit.patch_drop
        self.norm_pre = vit.norm_pre
        self.blocks = vit.blocks
        self.norm = vit.norm
        self.num_prefix_tokens = vit.num_prefix_tokens

    def _pos_embed(self, x, w, h):
        return self.vit._pos_embed(x)

    def forward_features(self, x):
        # The trunk's own forward, final norm included, on its own
        # attributes -- what the pooled tile path consumes.
        _, _, w, h = x.shape
        t = self._pos_embed(self.patch_embed(x), w, h)
        t = self.norm_pre(self.patch_drop(t))
        return self.norm(self.blocks(t))


class _FakeConchTower(nn.Module):
    """The shape of TITAN's `return_conch()` tower (module docstring)."""

    def __init__(self, trunk: nn.Module):
        super().__init__()
        self.trunk = trunk
        self.query = nn.Parameter(torch.randn(1, 1, EMBED_DIM))
        self.attn_pool = nn.MultiheadAttention(
            EMBED_DIM, num_heads=2, batch_first=True
        )
        self.ln = nn.LayerNorm(EMBED_DIM)

    def forward(self, x):
        tokens = self.trunk.forward_features(x)
        query = self.query.expand(x.shape[0], -1, -1)
        pooled, _ = self.attn_pool(query, tokens, tokens)
        return self.ln(pooled[:, 0])


def _conch() -> conch.Conch:
    torch.manual_seed(0)
    backbone = conch.Conch(
        _FakeConchTower(_TitanStyleTrunk(_tiny_timm_vit())).eval()
    )
    # The real trunk is a 1024-d ViT-L; the fake one is EMBED_DIM wide.
    backbone.dense_dim = EMBED_DIM
    return backbone


HEAD = {
    "in_features": 768,
    "layer_indices": LAYER_INDICES,
    "encoder_channels": [4, 4, 4, 4],
}


class TestConch:
    def test_dense_levels_are_the_raw_trunk_blocks(self):
        backbone = _conch()
        trunk = backbone.tower.trunk
        x = torch.randn(2, 3, IMG_SIZE, IMG_SIZE)
        raw = raw_block_outputs(
            trunk.blocks,
            trunk.num_prefix_tokens,
            lambda: trunk.forward_features(x),
        )
        with torch.no_grad():
            levels = backbone.block_tokens(x, LAYER_INDICES)
            features = DenseEncoder(backbone, HEAD, "cpu")(x)
        for level, ref in zip(levels, raw, strict=True):
            torch.testing.assert_close(level, ref)
            assert not torch.allclose(level, trunk.norm(ref), atol=1e-3)
        assert sorted(features) == [f"level_{i}" for i in range(DEPTH)]

    def test_the_trunk_walk_agrees_with_timm_on_one_trunk(self):
        """What timm's `forward_intermediates` returns, block by block."""
        backbone = _conch()
        x = torch.randn(2, 3, IMG_SIZE, IMG_SIZE)
        with torch.no_grad():
            walked = backbone.block_tokens(x, LAYER_INDICES)
            timm_levels = TimmViT(backbone.tower.trunk.vit).block_tokens(
                x, LAYER_INDICES
            )
        for a, b in zip(walked, timm_levels, strict=True):
            torch.testing.assert_close(a, b)

    def test_tile_embedding_still_pools_the_normed_trunk(self):
        # The pooled tile path (trunk -> attention pooler -> LayerNorm)
        # keeps the trunk's final norm -- including after a dense encoder
        # was built from, and run on, the very same tower.
        backbone = _conch()
        tower = backbone.tower
        x = torch.randn(2, 3, IMG_SIZE, IMG_SIZE)
        norm = tower.trunk.norm
        with torch.no_grad():
            expected = tower(x)
            DenseEncoder(backbone, HEAD, "cpu")(x)
            got = TileEncoder(backbone, "cls", "cpu")(x)

        assert tower.trunk.norm is norm
        assert got.shape == (2, EMBED_DIM)
        assert got.dtype == torch.float32
        torch.testing.assert_close(got, expected)

    def test_cls_is_its_only_mode(self):
        backbone = _conch()

        assert backbone.modes == ("cls",)
        with pytest.raises(ValueError, match="concat"):
            TileEncoder(backbone, "concat", "cpu")

    def test_the_dense_width_is_the_trunks_not_the_pooled_one(self):
        """The one model whose two widths differ: 1024-d trunk tokens for
        the adapter, the 768-d pooled vector for the tile heads.
        """
        assert conch.Conch.dense_dim == 1024


class TestBuild:
    def test_the_tower_is_titans_return_conch(self, fake_transformers):
        seen = {}
        tower = _FakeConchTower(_TitanStyleTrunk(_tiny_timm_vit()))

        class _Titan:
            def return_conch(self):
                seen["return_conch"] = True
                return tower, "eval_transform"

        class FakeAutoModel:
            @staticmethod
            def from_pretrained(repo, **kwargs):
                seen.update(repo=repo, kwargs=kwargs)
                return _Titan()

        fake_transformers(AutoModel=FakeAutoModel)
        backbone = conch.build()

        assert isinstance(backbone, conch.Conch)
        assert backbone.tower is tower
        assert seen["return_conch"]
        assert seen["repo"] == conch.HF_REPO == "MahmoodLab/TITAN"
        # The current head: no revision.
        assert seen["kwargs"] == {"trust_remote_code": True}
        assert not hasattr(conch, "HF_FILES")
