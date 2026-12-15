"""The val loss `eval` reports is a mean over samples, not over batches.

Averaging the per-batch mean losses would weigh a partial last batch as
much as a full one. On impress_her2_pcr (12-13 val cases at batch size 8)
the last 4-5 cases would carry half the val loss, and several entries
early-stop on that loss.
"""

import pytest
import torch
from torch.utils.data import DataLoader

from sepia.accumulator import OutputAccumulator
from sepia.training import _batch_size
from sepia.training import eval as evaluate


class _PerSampleLossTask:
    """Loss = the mean of the batch's per-sample `value`s."""

    def compute_loss(self, logits, batch):
        return logits.mean()

    def postprocess(self, logits, batch):
        return {"values": logits}

    def compute_metrics(self, outputs):
        return {}


class _PassThrough(torch.nn.Module):
    def forward(self, batch):
        return batch["value"]


def _loader(values, batch_size, with_ids=True):
    samples = [
        {
            "value": torch.tensor(v),
            **({"sample_id": f"s{i}"} if with_ids else {}),
        }
        for i, v in enumerate(values)
    ]
    return DataLoader(samples, batch_size=batch_size, shuffle=False)


def _val_loss(loader):
    return evaluate(
        dataloader=loader,
        model=_PassThrough(),
        task=_PerSampleLossTask(),
        accumulator=OutputAccumulator(),
        device="cpu",
    )["loss"]


@pytest.mark.parametrize("with_ids", [True, False])
def test_a_partial_last_batch_weighs_by_its_sample_count(with_ids):
    # impress_her2_pcr's shape: 12 val cases at batch size 8, so a full
    # batch of 8 and a last one of 4.
    values = [0.2] * 8 + [1.0] * 4
    loader = _loader(values, batch_size=8, with_ids=with_ids)

    loss = _val_loss(loader)

    assert loss == pytest.approx(sum(values) / len(values))
    # Not the per-batch average.
    assert loss != pytest.approx((0.2 + 1.0) / 2)


def test_the_loss_does_not_depend_on_the_batch_size():
    values = [0.1 * i for i in range(13)]

    losses = [_val_loss(_loader(values, batch_size=b)) for b in (1, 4, 8, 13)]

    assert losses == pytest.approx([sum(values) / len(values)] * 4)


class TestBatchSize:
    def test_read_off_the_sample_ids(self):
        batch = {"sample_id": ["a", "b", "c"], "x": torch.zeros(5, 2)}

        assert _batch_size(batch) == 3

    def test_falls_back_on_the_leading_dimension_of_a_tensor(self):
        batch = {"scale": torch.tensor(2.0), "x": torch.zeros(5, 2)}

        assert _batch_size(batch) == 5

    def test_a_batch_it_cannot_count_is_refused(self):
        with pytest.raises(ValueError, match="sample_id"):
            _batch_size({"scale": torch.tensor(2.0)})
