import hashlib
import os

import torch
import torch.nn as nn
from loguru import logger

from sepia.model.base import BaseModel
from sepia.tasks.base import BaseTask


def _hash(obj, h) -> None:
    if isinstance(obj, torch.Tensor):
        h.update(f"{obj.dtype}{tuple(obj.shape)}".encode())
        h.update(
            obj.detach().contiguous().view(-1).view(torch.uint8).cpu().numpy()
        )
    elif isinstance(obj, dict):
        for k in sorted(obj):
            h.update(str(k).encode())
            _hash(obj[k], h)
    elif isinstance(obj, (list, tuple)):
        for o in obj:
            _hash(o, h)
    else:
        h.update(repr(obj).encode())


def _to(obj, device):
    if isinstance(obj, torch.Tensor):
        return obj.to(device)
    if isinstance(obj, dict):
        return {k: _to(v, device) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return type(obj)(_to(o, device) for o in obj)
    return obj


class _EvalCache:
    """The frozen encoder's outputs on whole eval batches, in host memory,
    keyed by a hash of the batch's inputs: the unaugmented val split, scored
    every epoch, runs the encoder once. A hit returns what the same kernels
    computed on the same batch, so results do not change. Opt-in through
    `BENCH_EVAL_CACHE_GB`, its size cap; past it, batches are recomputed.
    """

    def __init__(self, max_bytes: float):
        self.max_bytes = max_bytes
        self.used = 0
        self.store: dict[bytes, object] = {}
        self.active = False
        self.full = False
        self.device: torch.device | None = None

    def wrap(self, fn):
        def cached(*args, **kwargs):
            if not self.active:
                return fn(*args, **kwargs)
            h = hashlib.blake2b()
            _hash((args, kwargs), h)
            key = h.digest()
            if key in self.store:
                return _to(self.store[key], self.device)
            out = fn(*args, **kwargs)
            cpu = _to(out, "cpu")
            size = sum(t.nbytes for t in _tensors(cpu))
            if self.used + size <= self.max_bytes:
                self.store[key] = cpu
                self.used += size
            elif not self.full:
                self.full = True
                logger.warning("Eval cache full; later batches recompute.")
            return out

        return cached


def _tensors(obj):
    if isinstance(obj, torch.Tensor):
        yield obj
    elif isinstance(obj, dict):
        for v in obj.values():
            yield from _tensors(v)
    elif isinstance(obj, (list, tuple)):
        for o in obj:
            yield from _tensors(o)


class OnlineModel(BaseModel):
    """
    A frozen backbone and a trainable head, run on the pixels.

    A backbone with an `adapter` submodule (`leaderboard.models.backbone.
    DenseEncoder`, whose trainable `sepia.heads.vit_adapter.ViTAdapter`
    turns the encoder's block outputs into multi-scale feature maps) has
    only its encoder, `backbone.model`, frozen, kept in eval mode and run
    without gradients; the adapter trains with the head. Any other backbone
    is frozen and run that way whole.
    """

    def __init__(
        self,
        backbone: nn.Module,
        task: BaseTask,
    ):
        super().__init__(task=task)

        self.backbone = backbone
        for p in self._encoder.parameters():
            p.requires_grad = False

        # The frozen part, wrapped by the eval cache when it is on; a plain
        # function, so not registered as a submodule.
        self._frozen = None
        self._cache = None
        cap_gb = float(os.environ.get("BENCH_EVAL_CACHE_GB") or 0)
        if cap_gb > 0:
            self._cache = _EvalCache(cap_gb * 2**30)
            if self._adapter is None:
                self._frozen = self._cache.wrap(self.backbone)
            elif hasattr(self._encoder, "block_tokens"):
                # `DenseEncoder` runs its frozen part through `block_tokens`.
                encoder = self._encoder
                encoder.block_tokens = self._cache.wrap(encoder.block_tokens)

    @property
    def _adapter(self) -> nn.Module | None:
        """`backbone.adapter`, the trainable `ViTAdapter`, or None."""
        return getattr(self.backbone, "adapter", None)

    @property
    def _encoder(self) -> nn.Module:
        """The frozen part: `backbone.model` beside an adapter, else all."""
        if self._adapter is not None:
            return self.backbone.model
        return self.backbone

    def reset_adapter(self) -> None:
        """
        Re-draw the adapter's parameters under the current RNG state: its
        own `reset_parameters` when it has one, else each submodule's.
        No-op without an adapter.
        """
        adapter = self._adapter
        if adapter is None:
            return
        reset = getattr(adapter, "reset_parameters", None)
        if callable(reset):
            reset()
        else:
            for module in adapter.modules():
                module_reset = getattr(module, "reset_parameters", None)
                if module is not adapter and callable(module_reset):
                    module_reset()

    def train(self, mode: bool = True):
        """Set `mode` on the model, then put the frozen encoder back in eval."""
        # Through `nn.Module.train`, so `self.training` follows `mode` too.
        super().train(mode)
        self._encoder.eval()
        return self

    def forward(self, batch: dict) -> torch.Tensor:
        """
        The head on the backbone's features and the task's extra head inputs.

        With an adapter, `backbone(**inputs)` runs with gradients enabled:
        the encoder runs its backbone under `torch.no_grad()` itself
        (`DenseEncoder.forward`), so the block outputs come back detached
        and the adapter builds its autograd graph.
        Without one, the whole backbone call is under `torch.no_grad()`.
        """
        inputs = self.task.get_model_inputs(batch)
        extra_head_inputs = self.task.get_extra_head_inputs(batch)

        if self._cache is not None:
            self._cache.active = not self.training
            self._cache.device = next(iter(_tensors(inputs))).device
        if self._adapter is not None:
            features = self.backbone(**inputs)
        else:
            with torch.no_grad():
                features = (self._frozen or self.backbone)(**inputs)
        return self.head(features, **extra_head_inputs)
