"""Right-censored MIL survival: unbounded ABMIL risks, Cox loss and Harrell c-index.

MILBagTaskMixin supplies offline bag inputs; this task owns its head,
transforms, objective and metrics.
"""

import numpy as np
import torch
import torch.nn as nn
from loguru import logger

from sepia.datasets.benchmark import DatasetStats
from sepia.heads.attention_based_mil import ABMILHead
from sepia.tasks.mixins import MILBagTaskMixin
from sepia.transforms.base import TaskTransform
from sepia.utils import filter_config_parameters


def cox_ph_loss(
    risk: torch.Tensor,
    time: torch.Tensor,
    event: torch.Tensor,
    eps: float = 1e-7,
) -> torch.Tensor:
    """Return mean negative Cox partial log-likelihood with batch-local Breslow ties.

    For each observed event i, subtract risk_i - log(sum(exp(risk_j))) over
    R(i) = {j: time_j >= time_i}, then average over observed events. Risk sets
    contain this batch only; tied event times share the same denominator.
    The implementation shifts by the detached maximum risk and adds eps to
    the shifted sum before logging.

    risk is (B,) or (B, 1), higher for earlier events; time is (B,) event or
    last-follow-up time; event is (B,), 1 observed and 0 right-censored.
    Lengths must agree. With no events, warn and return a graph-connected zero.
    SurvivalTask.skip_optimizer_step separately prevents momentum/weight-decay
    updates; the scheduler and budget counter still advance. Increase batch
    size if event-free batches recur.
    """
    risk = risk.reshape(-1)
    time = time.reshape(-1).to(risk.dtype)
    event = event.reshape(-1).to(risk.dtype)

    if not (risk.shape == time.shape == event.shape):
        raise ValueError(
            f"risk/time/event must share a length, got {tuple(risk.shape)}, "
            f"{tuple(time.shape)}, {tuple(event.shape)}."
        )

    nb_events = event.sum()
    if nb_events.item() == 0:
        logger.warning(
            "Cox partial likelihood is undefined for a batch with no "
            "observed event; contributing a zero loss for this batch "
            "(in training, the optimizer does not step on it). Increase "
            "the batch size if this recurs."
        )
        # Keep zero loss connected to risk for a well-defined zero gradient.
        return (risk * 0.0).sum()

    # risk_set[i, j] is True when j is still at risk at i's event time.
    risk_set = time.unsqueeze(0) >= time.unsqueeze(1)

    # log-sum-exp over each risk set, shifted for numerical stability.
    max_risk = risk.max().detach()
    exp_risk = torch.exp(risk - max_risk)
    risk_set_sum = (risk_set.to(risk.dtype) * exp_risk.unsqueeze(0)).sum(dim=1)
    log_risk_set = torch.log(risk_set_sum + eps) + max_risk

    return -((risk - log_risk_set) * event).sum() / nb_events


def concordance_index(
    time: np.ndarray,
    event: np.ndarray,
    risk: np.ndarray,
) -> float:
    """Return Harrell's c-index for flattened time/event/risk arrays of equal length.

    Higher risk means earlier failure. A pair is comparable when i has an
    observed event and time_i < time_j, regardless of j's censoring. Greater
    risk_i earns 1, tied risks 0.5; tied times are excluded. Return NaN if no
    comparable pair exists (0.5 is chance otherwise).
    """
    time = np.asarray(time, dtype=np.float64).reshape(-1)
    event = np.asarray(event, dtype=np.float64).reshape(-1)
    risk = np.asarray(risk, dtype=np.float64).reshape(-1)

    if not (time.shape == event.shape == risk.shape):
        raise ValueError(
            f"time/event/risk must share a length, got {time.shape}, "
            f"{event.shape}, {risk.shape}."
        )

    # comparable[i, j]: i failed, and j was still event-free later on.
    comparable = (event[:, None] == 1) & (time[:, None] < time[None, :])
    nb_comparable = comparable.sum()
    if nb_comparable == 0:
        return float("nan")

    concordant = comparable & (risk[:, None] > risk[None, :])
    tied = comparable & (risk[:, None] == risk[None, :])

    return float((concordant.sum() + 0.5 * tied.sum()) / nb_comparable)


class SurvivalTask(MILBagTaskMixin):
    """Offline MIL survival with one raw log-hazard-ratio per bag.

    Targets are time under batch['label'] and the event indicator under
    event_key. MILBagTaskMixin supplies bag/mask handling; the task keeps its
    own loss, metrics and unencoded continuous targets. Risks are not
    probabilities: score per seed, without averaging raw risks.
    """

    def __init__(
        self,
        max_tiles: int,
        head_config: dict,
        event_key: str = "event",
        device: str = "cpu",
    ):
        super().__init__()

        self.device = device
        self.max_tiles = max_tiles
        self.head_config = head_config
        self.event_key = event_key

    def setup(self, stats: DatasetStats):
        """Accept bare DatasetStats; survival requires no class weights or label encoding."""
        super().setup(stats)

    def get_final_transform(self) -> TaskTransform | None:
        """Leave continuous times and event indicators unencoded."""
        return TaskTransform()

    def build_head(self) -> nn.Module:
        """Return ABMILHead with one unbounded scalar output, without sigmoid/softmax.

        Force nb_classes=1; reject an explicitly different value without mutating
        head_config.
        """
        cfg = dict(self.head_config)
        if cfg.get("nb_classes", 1) != 1:
            raise RuntimeError(
                f"SurvivalTask predicts a single risk score per sample, "
                f"but head_config asks for nb_classes="
                f"{cfg['nb_classes']}."
            )
        cfg["nb_classes"] = 1

        cfg = filter_config_parameters(config=cfg, class_type=ABMILHead)
        return ABMILHead(**cfg)

    def _targets(self, batch: dict) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (time, event); require event_key as well as the label time."""
        if self.event_key not in batch:
            raise KeyError(
                f"SurvivalTask expects the event indicator under "
                f"'{self.event_key}'; batch has {sorted(batch)}. Set the "
                f"dataset's `event_column`."
            )
        return batch["label"], batch[self.event_key]

    def compute_loss(self, logits: torch.Tensor, batch: dict) -> torch.Tensor:
        """Return batch-local Cox loss from (B, 1) risks and batch label/event targets."""
        time, event = self._targets(batch)
        return cox_ph_loss(risk=logits.squeeze(-1), time=time, event=event)

    def skip_optimizer_step(self, batch: dict) -> bool:
        """Skip event-free batches: zero gradients still permit AdamW momentum/decay.

        train_epoch still advances the scheduler and step count.
        """
        _, event = self._targets(batch)
        return not bool(event.sum().item())

    def postprocess(self, logits: torch.Tensor, batch: dict) -> dict:
        """Return preds/targets/events, each (B,); raw risk rankings need no activation."""
        time, event = self._targets(batch)
        return {
            "preds": logits.squeeze(-1),
            "targets": time,
            "events": event,
        }

    def compute_metrics(self, outputs: dict) -> dict:
        """Return c_index and nb_events from accumulated preds/targets/events.

        Compute rankings over the whole split, never average per-batch c-indices.
        The index is NaN when no comparable pair exists.
        """
        risk = outputs["preds"].numpy()
        time = outputs["targets"].numpy()
        event = outputs["events"].numpy()

        return {
            "c_index": concordance_index(time=time, event=event, risk=risk),
            "nb_events": float(np.asarray(event).sum()),
        }
