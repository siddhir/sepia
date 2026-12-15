"""`tiny_backbone`'s initial weights are seeded, off torch's global RNG.

Drawn from torch's global RNG, unseeded, the synthetic fixture's weights
would give two runs of the synthetic quickstart no feature vector in
common. Both encoders (`tile_encoder`, `dense_encoder`, through their
fixture branch) build it under a forked RNG seeded at a fixed value, which
leaves the caller's global state as it was.
"""

import pytest
import torch

from leaderboard.models.backbone import dense_encoder, tile_encoder


def _config_model() -> dict:
    """The `backbone` and `extract` blocks of `tiny_backbone_client.yaml`."""
    return {
        "backbone": {
            "source": "leaderboard.models.tiny_backbone.tiny_backbone",
            "type": "TinyBackbone",
            "in_channels": 3,
            "hidden_channels": 8,
            "nb_layers": 3,
        },
        "extract": {"device": "cpu"},
    }


@pytest.mark.parametrize(
    "encoder", [tile_encoder, dense_encoder], ids=lambda fn: fn.__name__
)
class TestTinyBackboneIsSeeded:
    def test_two_builds_have_identical_parameters(self, encoder):
        first, _ = encoder("tiny_backbone", _config_model())
        torch.rand(16)  # move the global RNG between the two builds
        second, _ = encoder("tiny_backbone", _config_model())

        a, b = first.state_dict(), second.state_dict()
        assert a.keys() == b.keys()
        for name in a:
            assert torch.equal(a[name], b[name]), name

    def test_global_rng_state_is_untouched(self, encoder):
        before = torch.get_rng_state()
        encoder("tiny_backbone", _config_model())
        assert torch.equal(torch.get_rng_state(), before)
