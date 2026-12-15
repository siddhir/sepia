import torch

from sepia.heads.cellvit import CellViTHead


def test_cellvit_head_forward_shapes():
    batch_size = 2
    head = CellViTHead(
        encoder_channels=[8, 16, 32],
        decoder_channels=[8, 16],
        nc_classes=3,
    )

    features = {
        "level_0": torch.randn(batch_size, 8, 32, 32),
        "level_1": torch.randn(batch_size, 16, 16, 16),
        "level_2": torch.randn(batch_size, 32, 8, 8),
    }

    with torch.no_grad():
        output = head(features)

    assert set(output.keys()) == {"np", "hv", "nc"}
    assert output["np"].shape == (batch_size, 1, 32, 32)
    assert output["hv"].shape == (batch_size, 2, 32, 32)
    assert output["nc"].shape == (batch_size, 3, 32, 32)


def test_cellvit_head_gradients_flow_to_all_branches():
    head = CellViTHead(
        encoder_channels=[8, 16],
        decoder_channels=[8],
        nc_classes=2,
    )
    features = {
        "level_0": torch.randn(1, 8, 16, 16),
        "level_1": torch.randn(1, 16, 8, 8),
    }
    output = head(features)
    loss = output["np"].sum() + output["hv"].sum() + output["nc"].sum()
    loss.backward()

    for branch in (head.np_branch, head.hv_branch, head.nc_branch):
        assert any(
            p.grad is not None and p.grad.abs().sum() > 0
            for p in branch.parameters()
        )
