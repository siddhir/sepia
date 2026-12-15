"""
METTLE 1.5 (`leaderboard/models/mettle15/model.py`) without network or weights.

The same checks as `test_mettle.py`, for the released model's own file.

`Mettle15` is run on a tiny REAL timm ViT, since what it must preserve is
timm's own token layout, beside a stand-in for the remote refinement head.
`build()` is run against a fake `AutoModel` that returns a `MettleModel`
shape: the ViT at `.backbone`, the head at `.head`. The real model was
checked against this code: at 224 px it reproduces `MettleModel`'s own
outputs exactly.
"""

from types import SimpleNamespace

import pytest

pytest.importorskip("timm")
pytest.importorskip("transformers")

import torch  # noqa: E402
from timm.models.vision_transformer import VisionTransformer  # noqa: E402

from leaderboard.models.backbone import DenseEncoder, TileEncoder  # noqa: E402
from leaderboard.models.mettle15 import model as mettle  # noqa: E402

DIM = 16
PATCH = 14


def _tiny_vit(dynamic_img_size: bool = False) -> VisionTransformer:
    """vit_giant_patch14_reg4_dinov2's layout, at a size a test can run."""
    torch.manual_seed(0)
    return VisionTransformer(
        img_size=2 * PATCH,
        patch_size=PATCH,
        embed_dim=DIM,
        depth=3,
        num_heads=2,
        reg_tokens=4,
        no_embed_class=True,
        init_values=1e-5,
        num_classes=0,
        dynamic_img_size=dynamic_img_size,
    ).eval()


def _tiny_head() -> torch.nn.Module:
    torch.manual_seed(1)
    return torch.nn.Sequential(torch.nn.Linear(DIM, DIM), torch.nn.GELU())


def _pixels(side: int, batch: int = 2) -> torch.Tensor:
    torch.manual_seed(3)
    return torch.randn(batch, 3, side, side)


class TestMettle15:
    def test_cls_is_the_head_applied_to_the_cls(self):
        vit, head = _tiny_vit(), _tiny_head()
        x = _pixels(2 * PATCH)
        with torch.no_grad():
            tokens = vit.forward_features(x)
            out = mettle.Mettle15(vit, head).embedding(x, "cls")
            expected = head(tokens[:, 0])
        assert out.dtype == torch.float32
        assert torch.equal(out, expected)

    def test_the_modes_are_what_mettle_encode_returns(self):
        """Mode "cls" is `encode(x, "cls")` and "concat" is `encode(x,
        "cls_mean")`: the refined CLS, then the mean of the patches with the
        registers left out.
        """
        vit, head = _tiny_vit(), _tiny_head()
        backbone = mettle.Mettle15(vit, head).eval()
        x = _pixels(2 * PATCH)
        with torch.no_grad():
            tokens = vit.forward_features(x)
            refined = head(tokens[:, 0])
            patch_mean = tokens[:, vit.num_prefix_tokens :].mean(1)
            cls = TileEncoder(backbone, "cls", "cpu")(x)
            concat = TileEncoder(backbone, "concat", "cpu")(x)
        assert backbone.num_prefix_tokens == 5
        assert torch.equal(cls, refined)
        assert torch.allclose(concat, torch.cat([refined, patch_mean], -1))

    def test_the_dense_path_is_the_backbone_untouched_by_the_head(self):
        vit, head = _tiny_vit(), _tiny_head()
        backbone = mettle.Mettle15(vit, head)
        x = _pixels(2 * PATCH)
        with torch.no_grad():
            ours = backbone.block_tokens(x, [0, 2])
            theirs = vit.forward_intermediates(
                x,
                indices=[0, 2],
                output_fmt="NLC",
                return_prefix_tokens=False,
                intermediates_only=True,
            )
        assert backbone.patch_size == PATCH
        assert backbone.dense_dim == DIM
        for a, b in zip(ours, theirs, strict=True):
            assert torch.equal(a, b)

    def test_modules_are_registered_once(self):
        """The frozen encoder's state dict carries each tensor under one
        name.
        """
        names = list(mettle.Mettle15(_tiny_vit(), _tiny_head()).state_dict())
        assert all(n.startswith(("backbone.", "head.")) for n in names)
        assert any(n.startswith("backbone.patch_embed.") for n in names)
        assert any(n.startswith("head.") for n in names)

    def test_a_dense_encoder_trains_only_the_adapter(self):
        backbone = mettle.Mettle15(
            _tiny_vit(dynamic_img_size=True), _tiny_head()
        )
        for p in backbone.parameters():
            p.requires_grad = False
        head = {
            "in_features": DIM,
            "layer_indices": [0, 2],
            "encoder_channels": [4, 4],
        }
        encoder = DenseEncoder(backbone, head, "cpu")
        levels = encoder(_pixels(3 * PATCH))
        sum(v.mean() for v in levels.values()).backward()

        assert [tuple(v.shape[-2:]) for v in levels.values()] == [
            (12, 12),
            (6, 6),
        ]
        assert all(p.grad is not None for p in encoder.adapter.parameters())
        assert all(p.grad is None for p in backbone.parameters())


class _FakeMettleModel(torch.nn.Module):
    """What `AutoModel.from_pretrained("slideflow-labs/mettle-1.5")` returns."""

    def __init__(self, head=True, registers=4):
        super().__init__()
        self.backbone = _tiny_vit(dynamic_img_size=False)
        self.head = _tiny_head() if head else None
        self.config = SimpleNamespace(num_register_tokens=registers)


def _fake_automodel(fake_transformers, model):
    seen = {}

    class FakeAutoModel:
        @staticmethod
        def from_pretrained(repo, **kwargs):
            seen.update(repo=repo, kwargs=kwargs)
            return model

    fake_transformers(AutoModel=FakeAutoModel)
    return seen


class TestBuild:
    def test_forces_a_variable_input_size_on_the_inner_vit(
        self, fake_transformers
    ):
        seen = _fake_automodel(fake_transformers, _FakeMettleModel())
        backbone = mettle.build()
        assert isinstance(backbone, mettle.Mettle15)
        assert seen["repo"] == mettle.HF_REPO == "slideflow-labs/mettle-1.5"
        # `MettleModel.__init__` takes no `dynamic_img_size` and raises on
        # it; no revision either.
        assert seen["kwargs"] == {"trust_remote_code": True}
        with torch.no_grad():
            for side in (2 * PATCH, 3 * PATCH):
                tokens = backbone._tokens(_pixels(side))
                assert tokens.shape == (2, 5 + (side // PATCH) ** 2, DIM)

    def test_forcing_moves_the_four_attributes(self):
        vit = _tiny_vit(dynamic_img_size=False)
        with pytest.raises(AssertionError, match="doesn't match model"):
            vit.forward_features(_pixels(3 * PATCH))

        forced = mettle._force_dynamic_img_size(vit)
        with torch.no_grad():
            out = forced.forward_features(_pixels(3 * PATCH))
        assert out.shape == (2, 5 + 9, DIM)

    def test_refuses_a_checkpoint_without_its_head(self, fake_transformers):
        _fake_automodel(fake_transformers, _FakeMettleModel(head=False))
        with pytest.raises(ValueError, match="head_enabled"):
            mettle.build()

    def test_refuses_a_register_count_the_backbone_disagrees_with(
        self, fake_transformers
    ):
        _fake_automodel(fake_transformers, _FakeMettleModel(registers=8))
        with pytest.raises(ValueError, match="prefix tokens"):
            mettle.build()
