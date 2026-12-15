"""`train_epoch` and `eval` run on every device, MPS included.

Three things need care on `--device mps`, each handled for MPS only, so
that CUDA and CPU runs are unaffected:

- the running loss is kept in float64 on the loss's device, and MPS has no
  float64 ("Cannot convert a MPS Tensor to float64 dtype" on the first
  batch): an MPS loss is summed on the CPU;
- a non-blocking copy of the batch to MPS reads its source after the loop
  has dropped it, so the model would see wrong values, without any error:
  copies to MPS block;
- a non-blocking copy of the outputs from MPS to the CPU aborts the
  process: those copies block too.
"""

import pytest
import torch
from torch.utils.data import DataLoader

from sepia.accumulator import OutputAccumulator
from sepia.training import _float64, _to_device, train_epoch
from sepia.training import eval as evaluate

DEVICES = [
    "cpu",
    pytest.param(
        "mps",
        marks=pytest.mark.skipif(
            not torch.backends.mps.is_available(), reason="no MPS device"
        ),
    ),
    pytest.param(
        "cuda",
        marks=pytest.mark.skipif(
            not torch.cuda.is_available(), reason="no CUDA device"
        ),
    ),
]

VALUES = [0.25, 0.5, 1.0, 2.0, 4.0]


class _MeanTask:
    """Loss = the mean of the model's outputs for the batch."""

    def compute_loss(self, logits, batch):
        return logits.mean()

    def postprocess(self, logits, batch):
        return {"values": logits}

    def compute_metrics(self, outputs):
        return {}


class _Scale(torch.nn.Module):
    """One weight, initialised to 1: the output is the batch's `value`."""

    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.ones(()))

    def forward(self, batch):
        return self.weight * batch["value"]


def _loader(batch_size):
    samples = [
        {"value": torch.tensor(v), "sample_id": f"s{i}"}
        for i, v in enumerate(VALUES)
    ]
    return DataLoader(samples, batch_size=batch_size, shuffle=False)


@pytest.mark.parametrize("device", DEVICES)
def test_float64_keeps_the_value_and_is_float64(device):
    loss = torch.tensor(0.1, device=device, requires_grad=True)

    summed = _float64(loss)

    assert summed.dtype == torch.float64
    assert not summed.requires_grad
    assert float(summed) == float(loss.detach().cpu())
    # Only an MPS loss leaves its device.
    expected = "cpu" if device == "mps" else device
    assert summed.device.type == expected


@pytest.mark.parametrize("device", DEVICES)
def test_eval_reports_the_sample_mean_on_every_device(device):
    metrics = evaluate(
        dataloader=_loader(batch_size=2),
        model=_Scale().to(device),
        task=_MeanTask(),
        accumulator=OutputAccumulator(),
        device=device,
    )

    assert metrics["loss"] == pytest.approx(sum(VALUES) / len(VALUES))


@pytest.mark.parametrize("device", DEVICES)
def test_train_epoch_runs_and_reports_a_finite_loss_on_every_device(device):
    model = _Scale()
    # lr 0: the weight stays 1, so the loss is the mean of the batch means.
    optimizer = torch.optim.SGD(model.parameters(), lr=0.0)

    metrics, step, stopped = train_epoch(
        dataloader=_loader(batch_size=2),
        model=model,
        task=_MeanTask(),
        optimizer=optimizer,
        accumulator=OutputAccumulator(),
        device=device,
    )

    batch_means = [(0.25 + 0.5) / 2, (1.0 + 2.0) / 2, 4.0]
    assert metrics["loss"] == pytest.approx(sum(batch_means) / 3)
    assert (step, stopped) == (3, False)


@pytest.mark.parametrize("device", DEVICES)
def test_a_batch_keeps_its_values_once_its_source_is_dropped(device):
    for _ in range(20):
        batch = {"value": torch.full((64,), 0.375), "sample_id": ["s"] * 64}
        batch = _to_device(batch, device)  # the CPU tensor is dropped here

        assert batch["value"].device.type == device
        assert batch["sample_id"] == ["s"] * 64
        assert float(batch["value"].mean()) == pytest.approx(0.375)


@pytest.mark.parametrize("device", DEVICES)
def test_the_accumulator_stores_outputs_from_every_device(device):
    accumulator = OutputAccumulator()

    for value in (1.0, 2.0):
        outputs = {"values": torch.full((3,), value, device=device) * 1.0}
        accumulator.update(outputs=outputs)

    stored = torch.cat(accumulator.storage["values"])
    assert stored.device.type == "cpu"
    assert stored.tolist() == [1.0] * 3 + [2.0] * 3
