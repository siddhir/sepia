"""The best-epoch state holds the trained tensors only.

Cloning the whole state dict, frozen encoder included, to host memory on
every improvement would cost ~4.5 GB for a gigapath run, once per
improving epoch, kept for each of the three seeds until test time. The
encoder never changes, so `EarlyStopper.update` keeps only the head and
adapter (with their norm buffers); `model.pt` is written as a full state
dict.
"""

import pytest
import torch
import torch.nn as nn

from sepia.runner import EarlyStopper, Runner


class _Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Linear(4, 4)
        for p in self.encoder.parameters():
            p.requires_grad = False
        self.head = nn.Sequential(nn.Linear(4, 2), nn.BatchNorm1d(2))


HEAD_KEYS = {
    "head.0.weight",
    "head.0.bias",
    "head.1.weight",
    "head.1.bias",
    "head.1.running_mean",
    "head.1.running_var",
    "head.1.num_batches_tracked",
}


def _runner(model):
    runner = Runner.__new__(Runner)
    runner.model = model
    return runner


def test_the_stopper_keeps_the_trainable_tensors_only():
    stopper = EarlyStopper(mode="min", patience=None)

    stopper.update(score=0.5, model=_Model(), epoch=0)

    assert set(stopper.best_state) == HEAD_KEYS


def test_a_kept_state_restores_the_head_and_leaves_the_encoder():
    model = _Model()
    stopper = EarlyStopper(mode="min", patience=None)
    stopper.update(score=0.5, model=model, epoch=0)
    kept_head = model.head[0].weight.detach().clone()
    encoder = model.encoder.weight.detach().clone()
    with torch.no_grad():
        model.head[0].weight.add_(1.0)

    _runner(model)._load_trained_state(stopper.best_state)

    assert torch.equal(model.head[0].weight, kept_head)
    assert torch.equal(model.encoder.weight, encoder)


def test_a_state_missing_a_trained_tensor_is_refused():
    model = _Model()
    state = {k: v for k, v in model.state_dict().items() if k != "head.0.bias"}

    with pytest.raises(ValueError, match="head.0.bias"):
        _runner(model)._load_trained_state(state)


def test_model_pt_is_a_full_state_dict_of_the_kept_model():
    model = _Model()
    stopper = EarlyStopper(mode="min", patience=None)
    stopper.update(score=0.5, model=model, epoch=0)
    kept = {k: v.clone() for k, v in stopper.best_state.items()}
    with torch.no_grad():
        model.head[0].weight.add_(1.0)

    full = _runner(model)._full_state(kept)

    fresh = _Model()
    fresh.load_state_dict(full, strict=True)
    assert torch.equal(fresh.head[0].weight, kept["head.0.weight"])
    assert torch.equal(fresh.encoder.weight, model.encoder.weight)
