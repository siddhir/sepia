"""The dense adapter is seeded, and re-drawn per model.

`dense_encoder` builds the `ViTAdapter` under whatever RNG state the
process happens to be in, before the `Runner` exists. Restoring that
ambient initialisation for every seed would make dense runs
irreproducible across processes and give the "independently seeded"
models one shared adapter initialisation, so their spread would
under-report the seed variance. The runner therefore re-initialises the
adapter under `_seed_everything` before the snapshot and again for every
(fold, seed).
"""

import copy
from types import SimpleNamespace

import torch
import torch.nn as nn

from sepia.heads.vit_adapter import ViTAdapter
from sepia.model.online import OnlineModel
from sepia.runner import OptimizerConfig, Runner, RunnerConfig
from sepia.tasks.base import BaseTask

EMBED_DIM = 8
OUT_CHANNELS = [4, 4]
SCALES = [2.0, 0.5]  # one transposed conv, one strided conv


class _Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = nn.Linear(EMBED_DIM, EMBED_DIM)

    def forward(self, x):
        pooled = self.proj(x.mean(dim=(2, 3))).unsqueeze(1).expand(-1, 4, -1)
        return [pooled, pooled]


class _Backbone(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = _Encoder()
        self.adapter = ViTAdapter(
            embed_dim=EMBED_DIM,
            layer_indices=[0, 1],
            out_channels=OUT_CHANNELS,
            spatial_scales=SCALES,
        )

    def forward(self, x):
        with torch.no_grad():
            hidden = self.model(x)
        return self.adapter(hidden, grid_size=(2, 2))


class _Task(BaseTask):
    def build_head(self):
        return nn.Linear(4, 1)

    def compute_loss(self, logits, batch):
        return logits.sum()

    def postprocess(self, logits, batch):
        return {}

    def compute_metrics(self, outputs):
        return {}


def _adapter_weights(model: OnlineModel) -> dict:
    return {
        k: v.detach().clone()
        for k, v in model.backbone.adapter.state_dict().items()
    }


def _same(a: dict, b: dict) -> bool:
    return all(torch.equal(a[k], b[k]) for k in a)


def _runner():
    """A `Runner` with just what `_setup_/_reset_task_model_optimizer` touch."""
    runner = Runner.__new__(Runner)
    task = _Task()
    runner.task = task
    runner.model = OnlineModel(backbone=_Backbone(), task=task)
    runner.device = "cpu"
    runner.runner_config = RunnerConfig(
        max_epochs=1, nb_steps=1, device="cpu", strict_determinism=False
    )
    runner.optimizer_config = OptimizerConfig(optimizer_class="SGD", lr=0.1)
    runner.scheduler_config = None
    runner.initial_model_state = None
    runner.dataset = SimpleNamespace(get_stats=lambda **kw: None)
    runner.logger = SimpleNamespace(log_run_metadata=lambda m: None)
    return runner


class TestAdapterResetOnTheModel:
    def test_reset_adapter_redraws_under_the_current_rng(self):
        model = OnlineModel(backbone=_Backbone(), task=_Task())
        torch.manual_seed(0)
        model.reset_adapter()
        first = _adapter_weights(model)
        torch.manual_seed(1)
        model.reset_adapter()
        second = _adapter_weights(model)
        torch.manual_seed(0)
        model.reset_adapter()
        third = _adapter_weights(model)

        assert not _same(first, second)
        assert _same(first, third)

    def test_encoder_is_untouched_and_stays_frozen(self):
        model = OnlineModel(backbone=_Backbone(), task=_Task())
        before = copy.deepcopy(model.backbone.model.state_dict())
        torch.manual_seed(5)
        model.reset_adapter()
        after = model.backbone.model.state_dict()
        assert all(torch.equal(before[k], after[k]) for k in before)
        assert not any(
            p.requires_grad for p in model.backbone.model.parameters()
        )


class TestAdapterSeedingInTheRunner:
    def test_two_processes_snapshot_the_same_adapter(self):
        # The loader built each adapter under a different ambient state;
        # `_setup_task_model_optimizer` must erase that difference.
        torch.manual_seed(11)
        runner_a = _runner()
        torch.manual_seed(22)
        runner_b = _runner()
        assert not _same(
            _adapter_weights(runner_a.model), _adapter_weights(runner_b.model)
        )

        runner_a._setup_task_model_optimizer()
        runner_b._setup_task_model_optimizer()

        assert _same(
            _adapter_weights(runner_a.model), _adapter_weights(runner_b.model)
        )

    def test_seeds_get_different_adapters_and_a_seed_is_reproducible(self):
        runner = _runner()
        runner._setup_task_model_optimizer()

        runner._reset_task_model_optimizer(seed=0)
        seed0 = _adapter_weights(runner.model)
        runner._reset_task_model_optimizer(seed=1)
        seed1 = _adapter_weights(runner.model)
        runner._reset_task_model_optimizer(seed=0)
        seed0_again = _adapter_weights(runner.model)

        assert not _same(seed0, seed1)
        assert _same(seed0, seed0_again)

    def test_adapter_parameters_are_in_the_optimizer(self):
        runner = _runner()
        runner._setup_task_model_optimizer()
        runner._reset_task_model_optimizer(seed=0)
        optimised = {
            id(p)
            for group in runner.optimizer.param_groups
            for p in group["params"]
        }
        assert all(
            id(p) in optimised
            for p in runner.model.backbone.adapter.parameters()
        )


class TestTrainingModeIsReported:
    """`OnlineModel.train()` and `.eval()` set the model's own `training`
    flag as well as its children's modes, so `model.training` reads False
    in eval mode and `calibrate`'s `was_training` check restores the mode
    the model was in.
    """

    def test_eval_and_train_set_the_flag_and_keep_the_encoder_frozen(self):
        model = OnlineModel(backbone=_Backbone(), task=_Task())

        model.eval()
        assert not model.training
        assert not model.backbone.adapter.training

        model.train()
        assert model.training
        assert model.backbone.adapter.training
        assert not model.backbone.model.training
