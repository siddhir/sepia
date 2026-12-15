"""The synthetic test fixture: a small seeded convolutional encoder, no Hub
weights.

Outside the `Backbone` contract (`leaderboard/models/backbone.py`): it is
built from its own config block (`backbone:` in `tiny_backbone_client.yaml`)
and its dense forward returns three maps directly, with no block tokens and
no adapter, so `tile_encoder` and `dense_encoder` call `build` with the
config before anything else.
"""

import torch

from leaderboard.models.tiny_backbone.tiny_backbone import TinyBackbone
from sepia.utils import BuildContext

_INIT_SEED = 0


def _build_seeded(config_model: dict, **overrides) -> TinyBackbone:
    """
    Build the backbone under a forked torch RNG seeded at `_INIT_SEED`.

    Seeded, so that the synthetic quickstart is reproducible.
    """
    with torch.random.fork_rng(devices=[]):
        # CPU generator only: `torch.manual_seed` would also reseed
        # CUDA/MPS, which `fork_rng(devices=[])` does not restore.
        torch.default_generator.manual_seed(_INIT_SEED)
        return BuildContext(config_model).build("backbone", **overrides)


def build(
    config_model: dict, dense: bool = False
) -> tuple[torch.nn.Module, str]:
    """
    The fixture in eval mode on `config_model["extract"]["device"]`, and
    that device.

    Tile (`dense=False`): one `(B, hidden_channels)` vector per tile. Dense:
    built with `return_skips=True`, it returns its per-level maps,
    `{"level_0": ..., "level_<i>": ...}`.
    """
    model: TinyBackbone = (
        _build_seeded(config_model, return_skips=True)
        if dense
        else _build_seeded(config_model)
    )
    model.eval()

    device = config_model["extract"]["device"]
    model = model.to(device)

    return model, device
