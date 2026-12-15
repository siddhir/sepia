"""
Tests for `OnlineModel`'s handling of backbones that bundle a trainable
`ViTAdapter` (`backbone.adapter`) alongside a frozen pretrained encoder
(`backbone.model`) -- the pattern of `leaderboard.models.backbone.
DenseEncoder`, which every dense-prediction task gets (segmentation,
instance segmentation, point detection, CellViT).

`OnlineModel` freezes the true encoder (`requires_grad = False`, run under
`torch.no_grad()`, kept in eval mode) but trains the adapter it finds as
a `backbone.adapter` submodule; freezing the whole backbone would leave the
adapter at its random init forever, since no autograd graph would be built
for it. A backbone with no such submodule is frozen wholesale.
"""

import torch
import torch.nn as nn

from sepia.heads.vit_adapter import ViTAdapter
from sepia.model.online import OnlineModel
from sepia.tasks.base import BaseTask

EMBED_DIM = 8
N_TOKENS = 4  # a 2x2 patch grid, flattened
GRID_SIZE = (2, 2)
LAYER_INDICES = [0, 1, 2, 3]
OUT_CHANNELS = [4, 4, 4, 4]
SPATIAL_SCALES = [1.0, 1.0, 1.0, 1.0]  # keeps resamplers as nn.Identity


class _FakeEncoder(nn.Module):
    """
    Minimal stand-in for a frozen timm/transformers ViT encoder: a real
    `nn.Linear` (so requires_grad/.grad assertions have a real parameter to
    check) producing `n_layers` fake hidden states of shape
    (B, n_tokens, embed_dim).
    """

    def __init__(self, embed_dim: int, n_tokens: int, n_layers: int):
        super().__init__()
        self.proj = nn.Linear(embed_dim, embed_dim)
        self.n_tokens = n_tokens
        self.n_layers = n_layers

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        pooled = x.mean(dim=(2, 3))  # (B, embed_dim)
        hidden = self.proj(pooled).unsqueeze(1).expand(-1, self.n_tokens, -1)
        return [hidden for _ in range(self.n_layers)]


class _FakeMultiScaleBackbone(nn.Module):
    """
    Structural stand-in for `leaderboard.models.backbone.DenseEncoder`:
    bundles a frozen `model` (the pretrained encoder) with a trainable
    `adapter` (a real `ViTAdapter`), scoping
    `torch.no_grad()` only around the encoder step and calling the adapter
    outside of it -- exactly the pattern `OnlineModel` must special-case
    rather than blanket-freezing/no_grad-ing the whole backbone.
    """

    def __init__(
        self,
        model: nn.Module,
        adapter: ViTAdapter,
        grid_size: tuple[int, int],
    ):
        super().__init__()
        self.model = model
        self.adapter = adapter
        self.grid_size = grid_size

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        with torch.no_grad():
            hidden_states = self.model(x)
        return self.adapter(hidden_states, grid_size=self.grid_size)


class _DictHead(nn.Module):
    """
    Trivial, parameter-free head that sums a reduction over every level of
    the adapter's `{"level_i": ...}` feature dict, so a backward pass sends
    gradient into every level's projection, not just `level_0`.
    """

    def __init__(self, n_levels: int):
        super().__init__()
        self.n_levels = n_levels

    def forward(self, features: dict, **_) -> torch.Tensor:
        return sum(
            features[f"level_{i}"].mean(dim=(1, 2, 3))
            for i in range(self.n_levels)
        )


class _ListHead(nn.Module):
    """Trivial head consuming a plain encoder's list-of-hidden-states output."""

    def __init__(self, embed_dim: int):
        super().__init__()
        self.linear = nn.Linear(embed_dim, 1)

    def forward(self, features: list, **_) -> torch.Tensor:
        return self.linear(features[0][:, 0, :]).squeeze(-1)


class _DummyTask(BaseTask):
    """
    Minimal concrete `BaseTask`. Only `get_model_inputs` (inherited default:
    pass the batch straight through) and `get_head` are exercised by
    `OnlineModel.forward`/`OnlineModel.head`, so the rest are unused stubs.
    """

    def __init__(self, head: nn.Module):
        super().__init__()
        self._built_head = head
        # None: this stub has no dataset stats, which BaseTask.setup
        # tolerates at runtime; the annotation does not admit it.
        self.setup(None)  # type: ignore[arg-type]

    def build_head(self) -> nn.Module:
        return self._built_head

    def compute_loss(self, logits, batch):
        return torch.nn.functional.mse_loss(logits, torch.zeros_like(logits))

    def postprocess(self, logits, batch):
        return {"logits": logits}

    def compute_metrics(self, outputs):
        return {}


def _build_adapter_model() -> tuple[OnlineModel, _FakeEncoder, ViTAdapter]:
    encoder = _FakeEncoder(EMBED_DIM, N_TOKENS, n_layers=len(LAYER_INDICES))
    adapter = ViTAdapter(
        embed_dim=EMBED_DIM,
        layer_indices=LAYER_INDICES,
        out_channels=OUT_CHANNELS,
        spatial_scales=SPATIAL_SCALES,
    )
    backbone = _FakeMultiScaleBackbone(encoder, adapter, GRID_SIZE)
    task = _DummyTask(head=_DictHead(n_levels=len(LAYER_INDICES)))
    model = OnlineModel(backbone=backbone, task=task)
    return model, encoder, adapter


def _random_batch(batch_size: int = 2) -> dict:
    return {"x": torch.randn(batch_size, EMBED_DIM, 4, 4)}


class TestOnlineModelWithAdapter:
    """Backbone bundling a `ViTAdapter` -- the dense-prediction task path."""

    def test_encoder_params_are_frozen(self):
        model, encoder, _ = _build_adapter_model()
        assert all(not p.requires_grad for p in encoder.parameters())
        assert model._encoder is encoder

    def test_train_mode_keeps_encoder_in_eval_but_trains_adapter(self):
        model, encoder, adapter = _build_adapter_model()

        model.train(True)
        assert encoder.training is False
        assert adapter.training is True
        assert model.head.training is True

        model.train(False)
        assert encoder.training is False
        assert adapter.training is False
        assert model.head.training is False

    def test_backward_trains_adapter_not_encoder(self):
        model, encoder, adapter = _build_adapter_model()
        model.train(True)

        output = model(_random_batch())
        output.sum().backward()

        adapter_grads = [p.grad for p in adapter.parameters()]
        assert all(g is not None for g in adapter_grads)
        assert any(torch.any(g != 0) for g in adapter_grads)
        assert all(p.grad is None for p in encoder.parameters())


class TestOnlineModelWithoutAdapter:
    """
    A backbone with no `adapter` submodule (e.g. a plain `TimmWrapper`, or
    `TinyUNetEncoder` in the synthetic tests) is frozen and run under
    `torch.no_grad()` wholesale.
    """

    def _build(self) -> tuple[OnlineModel, _FakeEncoder]:
        encoder = _FakeEncoder(EMBED_DIM, N_TOKENS, n_layers=1)
        task = _DummyTask(head=_ListHead(EMBED_DIM))
        model = OnlineModel(backbone=encoder, task=task)
        return model, encoder

    def test_whole_backbone_is_frozen(self):
        model, encoder = self._build()
        assert model._adapter is None
        assert model._encoder is encoder
        assert all(not p.requires_grad for p in encoder.parameters())

    def test_train_mode_keeps_backbone_in_eval(self):
        model, encoder = self._build()
        model.train(True)
        assert encoder.training is False
        assert model.head.training is True

    def test_forward_backward_does_not_touch_encoder_grad(self):
        model, encoder = self._build()
        model.train(True)

        output = model(_random_batch())
        output.sum().backward()

        assert all(p.grad is None for p in encoder.parameters())


def test_eval_cache_runs_the_encoder_once_per_eval_batch(monkeypatch):
    monkeypatch.setenv("BENCH_EVAL_CACHE_GB", "1")
    encoder = _FakeEncoder(EMBED_DIM, N_TOKENS, n_layers=1)
    calls = []
    encoder.register_forward_hook(lambda *_: calls.append(1))
    model = OnlineModel(backbone=encoder, task=_DummyTask(_ListHead(EMBED_DIM)))
    batch = _random_batch()

    model.eval()
    first, second = model(batch), model(batch)
    assert torch.equal(first, second) and len(calls) == 1
    model(_random_batch())
    assert len(calls) == 2

    model.train()
    model(batch)
    assert len(calls) == 3


def test_eval_cache_is_off_when_the_variable_is_empty(monkeypatch):
    monkeypatch.setenv("BENCH_EVAL_CACHE_GB", "")
    encoder = _FakeEncoder(EMBED_DIM, N_TOKENS, n_layers=1)
    calls = []
    encoder.register_forward_hook(lambda *_: calls.append(1))
    model = OnlineModel(backbone=encoder, task=_DummyTask(_ListHead(EMBED_DIM)))
    batch = _random_batch()

    model.eval()
    model(batch), model(batch)
    assert model._cache is None and len(calls) == 2
