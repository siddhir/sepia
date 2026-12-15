"""
GenBio-PathFM (`leaderboard/models/genbio_pathfm/model.py`) without network
or weights.

`_FakePathFM` restates the remote `GenBioPathFMModel`'s shape: the RGB tile
reshaped to three single-channel images in the batch, one shared ViT
(`backbone.blocks`) over CLS, four storage tokens and the patches, a final
norm, and the three channels concatenated along the features
(`forward_with_patches`). Its forward takes no `output_hidden_states`, so
`PathFM.block_tokens` hooks the blocks.
"""

from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from leaderboard.models.backbone import DenseEncoder, TileEncoder
from leaderboard.models.genbio_pathfm import model as pathfm
from sepia.heads.vit_adapter import ViTAdapter

pytest.importorskip("transformers")

DIM = 8
N_STORAGE = 4
PATCH = 16


class _FakePathFM(nn.Module):
    """The remote model's shape (module docstring)."""

    def __init__(self, depth: int = 4):
        super().__init__()
        torch.manual_seed(0)
        self.config = SimpleNamespace(embed_dim=DIM, n_storage_tokens=N_STORAGE)
        self.patch = nn.Conv2d(1, DIM, PATCH, stride=PATCH)
        self.prefix = nn.Parameter(torch.randn(1, 1 + N_STORAGE, DIM))
        backbone = nn.Module()
        backbone.blocks = nn.ModuleList(
            nn.Sequential(nn.LayerNorm(DIM), nn.Linear(DIM, DIM))
            for _ in range(depth)
        )
        backbone.norm = nn.LayerNorm(DIM)
        self.backbone = backbone

    def _encode(self, x):
        tokens = self.patch(x).flatten(2).transpose(1, 2)
        tokens = torch.cat(
            [self.prefix.expand(x.shape[0], -1, -1), tokens], dim=1
        )
        for blk in self.backbone.blocks:
            tokens = tokens + blk(tokens)
        tokens = self.backbone.norm(tokens)
        return {
            "x_norm_clstoken": tokens[:, 0],
            "x_norm_patchtokens": tokens[:, 1 + N_STORAGE :],
        }

    def forward_with_patches(self, pixel_values):
        b, _c, h, w = pixel_values.shape
        features = self._encode(pixel_values.view(b * 3, 1, h, w))
        cls = features["x_norm_clstoken"].view(b, 3, -1)
        cls_out = torch.cat([cls[:, 0], cls[:, 1], cls[:, 2]], dim=-1)
        patches = features["x_norm_patchtokens"]
        n, d = patches.shape[1], patches.shape[2]
        patches = patches.view(b, 3, n, d)
        patch_out = torch.cat(
            [patches[:, 0], patches[:, 1], patches[:, 2]], dim=-1
        )
        return cls_out, patch_out


def _pixels(side: int = 2 * PATCH, batch: int = 2) -> torch.Tensor:
    torch.manual_seed(3)
    return torch.randn(batch, 3, side, side)


class TestPathFM:
    def test_the_modes_come_from_forward_with_patches(self):
        model = _FakePathFM().eval()
        backbone = pathfm.PathFM(model)
        x = _pixels()
        with torch.no_grad():
            cls, patches = model.forward_with_patches(x)
            got_cls = TileEncoder(backbone, "cls", "cpu")(x)
            got_concat = TileEncoder(backbone, "concat", "cpu")(x)

        assert got_cls.shape == (2, 3 * DIM)
        assert torch.equal(got_cls, cls)
        assert torch.equal(got_concat, torch.cat([cls, patches.mean(1)], -1))

    def test_blocks_merge_the_three_channels_and_drop_the_prefix(self):
        model = _FakePathFM().eval()
        backbone = pathfm.PathFM(model)
        x = _pixels()
        b = x.shape[0]
        captured = {}
        handle = model.backbone.blocks[2].register_forward_hook(
            lambda _m, _i, out: captured.setdefault("raw", out)
        )
        try:
            with torch.no_grad():
                (level,) = backbone.block_tokens(x, [2])
        finally:
            handle.remove()

        raw = captured["raw"]  # [B*3, 1 + storage + N, D]
        n = raw.shape[1]
        merged = (
            raw.view(b, 3, n, DIM).permute(0, 2, 1, 3).reshape(b, n, 3 * DIM)
        )
        assert backbone.num_prefix_tokens == 1 + N_STORAGE
        assert level.shape == (b, 4, 3 * DIM)
        assert torch.equal(level, merged[:, 1 + N_STORAGE :])

    def test_the_hooks_are_removed_after_each_call(self):
        model = _FakePathFM()
        pathfm.PathFM(model).block_tokens(_pixels(), [0, 3])

        assert all(not blk._forward_hooks for blk in model.backbone.blocks)

    def test_its_attributes(self):
        backbone = pathfm.PathFM(_FakePathFM())

        assert backbone.patch_size == PATCH
        assert backbone.dense_dim == 3 * DIM

    def test_the_maps_equal_the_adapters_on_the_prefixed_tokens(self):
        """Dropping the prefix in `block_tokens` moves no map: the adapter
        keeps the last H*W tokens of what it is given.
        """
        model = _FakePathFM().eval()
        backbone = pathfm.PathFM(model)
        head = {
            "in_features": 3 * DIM,
            "layer_indices": [1, 3],
            "encoder_channels": [4, 4],
        }
        torch.manual_seed(5)
        encoder = DenseEncoder(backbone, head, "cpu")
        x = _pixels()
        b = x.shape[0]
        captured = {}
        handles = [
            model.backbone.blocks[i].register_forward_hook(
                lambda _m, _i, out, i=i: captured.setdefault(i, out)
            )
            for i in (1, 3)
        ]
        try:
            with torch.no_grad():
                maps = encoder(x)
        finally:
            for h in handles:
                h.remove()
        prefixed = []
        for i in (1, 3):
            raw = captured[i]
            n = raw.shape[1]
            prefixed.append(
                raw.view(b, 3, n, DIM)
                .permute(0, 2, 1, 3)
                .reshape(b, n, 3 * DIM)
                .float()
            )
        adapter: ViTAdapter = encoder.adapter
        with torch.no_grad():
            reference = adapter(prefixed, grid_size=(2, 2))

        for key in maps:
            assert torch.equal(maps[key], reference[key])


class TestBuild:
    def test_trusts_the_remote_code(self, fake_transformers):
        seen = {}

        class FakeAutoModel:
            @staticmethod
            def from_pretrained(repo, **kwargs):
                seen.update(repo=repo, kwargs=kwargs)
                return _FakePathFM()

        fake_transformers(AutoModel=FakeAutoModel)
        backbone = pathfm.build()

        assert isinstance(backbone, pathfm.PathFM)
        assert seen["repo"] == pathfm.HF_REPO == "genbio-ai/genbio-pathfm"
        assert seen["kwargs"] == {"trust_remote_code": True}
