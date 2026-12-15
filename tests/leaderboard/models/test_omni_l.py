"""
OMNI-L (`leaderboard/models/omni_l/model.py`) without network or weights.

OMNI's remote `OmniModel` cannot be imported here, so `_FakeOmni` restates
its forward from `modeling_omni.py` (9c88ac8): patch embed + 16x16 table,
teacher tokens with their own positions, blocks called as
`block(x, attn_mask)` under the teacher/patch mask, final norm, mean of the
teacher tokens. The real model was checked against `Omni`: equal at 224 px.
"""

from types import SimpleNamespace

import pytest

pytest.importorskip("timm")
pytest.importorskip("transformers")

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from timm.layers import resample_abs_pos_embed  # noqa: E402

from leaderboard.models.backbone import DenseEncoder, TileEncoder  # noqa: E402
from leaderboard.models.omni_l import model as omni_l  # noqa: E402

DIM = 16
PATCH = 14


class _FakeOmniBlock(torch.nn.Module):
    """`modeling_omni.Block`: pre-norm attention under a mask, then MLP."""

    def __init__(self):
        super().__init__()
        self.norm1 = torch.nn.LayerNorm(DIM)
        self.qkv = torch.nn.Linear(DIM, 3 * DIM)
        self.proj = torch.nn.Linear(DIM, DIM)
        self.norm2 = torch.nn.LayerNorm(DIM)
        self.fc = torch.nn.Linear(DIM, DIM)

    def forward(self, x, attn_mask):
        B, N, D = x.shape
        qkv = self.qkv(self.norm1(x)).reshape(B, N, 3, 2, D // 2)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        x = x + self.proj(a.transpose(1, 2).reshape(B, N, D))
        return x + self.fc(self.norm2(x))


class _FakeOmni(torch.nn.Module):
    """`modeling_omni.OmniModel`, its forward restated (see module doc)."""

    def __init__(self, img_size: int = 2 * PATCH, teachers: int = 3):
        super().__init__()
        torch.manual_seed(2)
        side = img_size // PATCH
        self.config = SimpleNamespace(img_size=img_size, patch_size=PATCH)
        self.patch_embed = torch.nn.Conv2d(3, DIM, PATCH, stride=PATCH)
        self.pos_embed = torch.nn.Parameter(torch.randn(1, side * side, DIM))
        self.teacher_tokens = torch.nn.Parameter(torch.randn(1, teachers, DIM))
        self.teacher_pos_embed = torch.nn.Parameter(
            torch.randn(1, teachers, DIM)
        )
        self.blocks = torch.nn.ModuleList(_FakeOmniBlock() for _ in range(3))
        self.norm = torch.nn.LayerNorm(DIM)

    def _attention_mask(self, num_teachers, num_patches, device):
        M, L = num_teachers, num_teachers + num_patches
        allowed = torch.zeros(L, L, dtype=torch.bool, device=device)
        allowed[:M, :M] = torch.eye(M, dtype=torch.bool, device=device)
        allowed[:M, M:] = True
        allowed[M:, M:] = True
        mask = torch.full((L, L), float("-inf"), device=device)
        return mask.masked_fill(allowed, 0.0)

    def forward(self, pixel_values, return_patch_tokens=False):
        B = pixel_values.shape[0]
        patches = (
            self.patch_embed(pixel_values).flatten(2).transpose(1, 2)
            + self.pos_embed
        )
        teachers = (self.teacher_tokens + self.teacher_pos_embed).expand(
            B, -1, -1
        )
        x = torch.cat([teachers, patches], dim=1)
        M = teachers.shape[1]
        attn_mask = self._attention_mask(M, patches.shape[1], x.device).to(
            x.dtype
        )
        for block in self.blocks:
            x = block(x, attn_mask)
        x = self.norm(x)
        embedding = x[:, :M].mean(dim=1)
        if not return_patch_tokens:
            return embedding
        return {"embedding": embedding, "patch_tokens": x[:, M:]}


def _pixels(side: int, batch: int = 2) -> torch.Tensor:
    torch.manual_seed(3)
    return torch.randn(batch, 3, side, side)


class TestOmni:
    @pytest.mark.parametrize("dynamic", [False, True])
    def test_native_size_is_omni_bit_for_bit(self, dynamic):
        omni = _FakeOmni().eval()
        backbone = omni_l.Omni(omni, dynamic_img_size=dynamic)
        x = _pixels(2 * PATCH)
        with torch.no_grad():
            cls = backbone.embedding(x, "cls")
            concat = backbone.embedding(x, "concat")
            ref = omni(x, return_patch_tokens=True)
        assert torch.equal(cls, ref["embedding"])
        assert torch.equal(concat[:, :DIM], ref["embedding"])
        assert torch.allclose(
            concat[:, DIM:], ref["patch_tokens"].mean(1), atol=1e-6
        )

    def test_a_fixed_size_model_raises_like_omni(self):
        omni = _FakeOmni().eval()
        backbone = omni_l.Omni(omni, dynamic_img_size=False)
        x = _pixels(3 * PATCH)
        with pytest.raises(RuntimeError):
            omni(x)
        with pytest.raises(RuntimeError):
            backbone.embedding(x, "cls")

    def test_other_sizes_are_omni_with_a_resampled_table(self):
        """At a 3x3 grid `Omni` equals OMNI itself carrying the 2x2 table
        resampled the way timm's dynamic_img_size does it.
        """
        omni = _FakeOmni().eval()
        backbone = omni_l.Omni(omni, dynamic_img_size=True)
        resampled = _FakeOmni(img_size=3 * PATCH).eval()
        resampled.load_state_dict({
            **omni.state_dict(),
            "pos_embed": resample_abs_pos_embed(
                omni.pos_embed.detach(),
                new_size=[3, 3],
                old_size=[2, 2],
                num_prefix_tokens=0,
            ),
        })
        x = _pixels(3 * PATCH)
        with torch.no_grad():
            cls = backbone.embedding(x, "cls")
            ref = resampled(x, return_patch_tokens=True)
        assert torch.allclose(cls, ref["embedding"], atol=1e-6)

    def test_blocks_are_raw_patch_tokens_in_block_order(self):
        omni = _FakeOmni().eval()
        backbone = omni_l.Omni(omni, dynamic_img_size=True)
        x = _pixels(3 * PATCH)
        with torch.no_grad():
            blocks = backbone.block_tokens(x, [0, 2])
            ref = backbone._run_blocks(x)[0]
        assert [tuple(t.shape) for t in blocks] == [(2, 9, DIM)] * 2
        # Block 2 is the last: its raw output is the tokens before the
        # final norm, teacher tokens dropped.
        assert torch.allclose(blocks[1], ref[:, 3:], atol=1e-6)
        assert not torch.allclose(blocks[1], omni.norm(ref[:, 3:]))

    @pytest.mark.parametrize("indices", [[], [3], [-1]])
    def test_indices_outside_the_blocks_raise(self, indices):
        backbone = omni_l.Omni(_FakeOmni(), dynamic_img_size=True)
        with pytest.raises(ValueError, match="indices"):
            backbone.block_tokens(_pixels(2 * PATCH), indices)

    def test_a_table_that_disagrees_with_the_config_is_refused(self):
        omni = _FakeOmni()
        omni.config.img_size = 3 * PATCH
        with pytest.raises(ValueError, match="pos_embed"):
            omni_l.Omni(omni)

    def test_its_attributes(self):
        backbone = omni_l.Omni(_FakeOmni(teachers=3))

        assert backbone.patch_size == PATCH
        assert backbone.dense_dim == DIM
        # The teacher tokens, which `block_tokens` drops.
        assert backbone.num_prefix_tokens == 3

    def test_the_encoders_drive_it(self):
        backbone = omni_l.Omni(_FakeOmni().eval(), dynamic_img_size=True)
        x = _pixels(3 * PATCH)
        with torch.no_grad():
            ref = backbone.embedding(x, "cls")
            cls = TileEncoder(backbone, "cls", "cpu")(x)
        assert torch.equal(cls, ref)
        head = {
            "in_features": DIM,
            "layer_indices": [1, 2],
            "encoder_channels": [4, 4],
        }
        dense = DenseEncoder(backbone, head, "cpu")
        levels = dense(x)
        assert [tuple(v.shape[-2:]) for v in levels.values()] == [
            (12, 12),
            (6, 6),
        ]


class TestBuild:
    def test_trusts_the_remote_code_and_resamples_the_table(
        self, fake_transformers
    ):
        seen = {}

        class FakeAutoModel:
            @staticmethod
            def from_pretrained(repo, **kwargs):
                seen.update(repo=repo, kwargs=kwargs)
                return _FakeOmni()

        fake_transformers(AutoModel=FakeAutoModel)
        backbone = omni_l.build()

        assert isinstance(backbone, omni_l.Omni)
        assert backbone.dynamic_img_size is True
        assert seen["repo"] == omni_l.HF_REPO == "sofieneb/omni-large"
        assert seen["kwargs"] == {"trust_remote_code": True}
