"""The UNet decoder must survive an odd encoder grid.

`UpBlock.forward` doubles its input and concatenates it with the skip. An
odd grid does not halve evenly, so the doubled tensor overshoots by one -- a
25-wide grid pools to 13, and 13*2 = 26 -- and an unfitted `torch.cat`
would raise "Sizes of tensors must match except in dimension 1. Expected
size 25 but got size 26" at the first decoder block.

endonuke's 200px tiles over a patch-8 stride (e.g. `kaiko_vit_b8`) give a
25x25 grid, the only odd one in the current matrix. The model smoke harness
checks the backbone and the ViTAdapter's level shapes and never runs the
decoder head, so the odd grid is tested here.
"""

import pytest
import torch

from sepia.heads.unet_decoder import UpBlock


@pytest.mark.parametrize("skip_hw", [25, 24, 13, 7, 1])
def test_upblock_matches_its_skip(skip_hw):
    """Output takes the SKIP's spatial size, odd or even."""
    block = UpBlock(in_channels=16, skip_channels=8, out_channels=4)
    # The encoder pools an odd grid down: 25 -> 13, and 13*2 overshoots.
    lower = (skip_hw + 1) // 2
    x = torch.zeros(2, 16, lower, lower)
    skip = torch.zeros(2, 8, skip_hw, skip_hw)
    out = block(x, skip)
    assert out.shape[-2:] == (skip_hw, skip_hw), (
        f"decoder returned {tuple(out.shape[-2:])} for a {skip_hw}-wide skip"
    )
    assert out.shape[1] == 4
    assert torch.isfinite(out).all()


def test_non_square_grids_are_handled():
    block = UpBlock(in_channels=16, skip_channels=8, out_channels=4)
    out = block(torch.zeros(1, 16, 7, 9), torch.zeros(1, 8, 13, 17))
    assert out.shape[-2:] == (13, 17)


def test_gradients_flow_through_the_resample():
    """An odd grid must not silently detach the decoder from training."""
    block = UpBlock(in_channels=16, skip_channels=8, out_channels=4)
    x = torch.randn(1, 16, 13, 13, requires_grad=True)
    skip = torch.randn(1, 8, 25, 25)
    block(x, skip).sum().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
