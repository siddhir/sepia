"""One training epoch and one evaluation pass, the loops `Runner` drives.

`Runner` owns the epoch loop, early stopping and the accumulator's reset;
`train_epoch` and `eval` each run one pass over a loader and return the
accumulator's metrics with the pass's loss under `"loss"`.
"""

import torch
from torch.optim import Optimizer
from torch.optim.lr_scheduler import LRScheduler
from torch.utils.data import DataLoader
from tqdm import tqdm

from sepia.accumulator import SAMPLE_ID_KEY, OutputAccumulator
from sepia.model.base import BaseModel
from sepia.tasks.base import BaseTask as Task


def _to_device(batch: dict, device: str) -> dict:
    # Not sepia.utils.move_to_device: the feature-cache fingerprint hashes that file.
    # Non-blocking for CUDA only: a non-blocking copy to MPS reads its source
    # after the loop has dropped it, and the batch arrives with wrong values.
    non_blocking = torch.device(device).type == "cuda"
    return {
        k: v.to(device, non_blocking=non_blocking)
        if isinstance(v, torch.Tensor)
        else v
        for k, v in batch.items()
    }


def _batch_size(batch: dict) -> int:
    """Samples in a collated batch: the length of its `sample_id` entry
    (unless that is a single string), else the leading dimension of its
    first tensor that has one. Raises `ValueError` when it has neither.
    """
    sample_ids = batch.get(SAMPLE_ID_KEY)
    if sample_ids is not None and not isinstance(sample_ids, str):
        return len(sample_ids)
    for value in batch.values():
        if isinstance(value, torch.Tensor) and value.dim() > 0:
            return int(value.shape[0])
    raise ValueError(
        f"Cannot count the samples in a batch with keys {sorted(batch)}: "
        f"it has no {SAMPLE_ID_KEY!r} and no batched tensor."
    )


def train_step(
    batch: dict,
    model: BaseModel,
    task: Task,
    optimizer: Optimizer,
    scheduler: LRScheduler | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """One optimizer step on a batch already on the device; its logits and
    loss.
    """
    logits = model(batch)
    loss = task.compute_loss(logits=logits, batch=batch)

    optimizer.zero_grad()
    # A batch the task's loss is undefined on (a Cox batch with no
    # event) trains nothing, and a zero gradient would still move the
    # parameters through AdamW's momentum and weight decay, so the
    # optimizer does not step on it. It still counts as a step and
    # the scheduler still advances: the budget and the cosine horizon
    # stay what they are on every other run.
    skip_step = getattr(task, "skip_optimizer_step", None)
    if skip_step is None or not skip_step(batch):
        loss.backward()
        optimizer.step()
    if scheduler is not None:
        scheduler.step()
    return logits, loss


def _float64(loss: torch.Tensor) -> torch.Tensor:
    """`loss` detached, in float64 as Python's float would hold it.

    The running sum stays on the loss's device, so no step waits for it.
    MPS has no float64: there the loss is brought to the CPU first.
    """
    loss = loss.detach()
    if loss.device.type == "mps":
        loss = loss.cpu()
    return loss.double()


def train_epoch(
    dataloader: DataLoader,
    model: BaseModel,
    task: Task,
    optimizer: Optimizer,
    accumulator: OutputAccumulator,
    device: str,
    max_steps: int | None = None,
    current_step: int = 0,
    scheduler: LRScheduler | None = None,
    verbose: bool = False,
) -> tuple[dict, int, bool]:
    """Train `model` (moved to `device`, train mode) for at most one epoch.

    Every batch is one step: `current_step` counts steps across calls and
    `scheduler`, when given, advances once per batch. Before each batch,
    once `current_step` has reached `max_steps`, the pass stops.

    Returns the metrics over the batches trained, with `"loss"` the mean of
    the per-batch losses; the updated step count; and True when the budget
    stopped the pass before the loader ran out.
    """
    model.train().to(device)

    total_loss = 0
    nb_batches = 0

    if verbose:
        loader = tqdm(dataloader, desc="Batch loading", leave=False)
    else:
        loader = dataloader

    for batch in loader:
        if max_steps is not None and current_step >= max_steps:
            metrics = accumulator.compute(task=task) | {
                "loss": float(total_loss) / max(nb_batches, 1)
            }
            return metrics, current_step, True

        batch = _to_device(batch, device)
        logits, loss = train_step(batch, model, task, optimizer, scheduler)

        total_loss = total_loss + _float64(loss)
        nb_batches += 1
        current_step += 1

        if verbose:
            loader.set_postfix(step=current_step)

        # Postprocess after backward: the compute graph is already freed so
        # postprocess operations (e.g. interpolation) don't extend its lifetime.
        with torch.no_grad():
            outputs = task.postprocess(logits=logits, batch=batch)
        accumulator.update(outputs=outputs, batch=batch)

    metrics = accumulator.compute(task=task)
    metrics["loss"] = float(total_loss) / nb_batches
    return metrics, current_step, False


def eval(
    dataloader: DataLoader,
    model: BaseModel,
    task: Task,
    accumulator: OutputAccumulator,
    device: str,
    verbose: bool = False,
) -> dict:
    """Evaluate `model` in eval mode, without gradients, on `dataloader`.

    Returns the metrics over the pass, with `"loss"` the mean over samples.
    """
    model.eval()

    # The loss is the mean over samples: each batch's loss is weighted by
    # its sample count, so a partial last batch does not weigh as much as a
    # full one; several datasets early-stop on it. Exact for a loss that is
    # a plain mean over the samples (or over the pixels of equal-size
    # tiles); close for one normalised otherwise within a
    # batch, such as class-weighted cross-entropy (divided by the batch's
    # summed weights) or Dice (a ratio). The Cox partial likelihood
    # (survival) is batch-dependent by construction -- its risk set is the
    # batch -- so no batching makes it the full-split likelihood; weighting
    # by batch size is still the right way to pool the per-batch values.
    total_loss = 0.0
    nb_samples = 0

    with torch.no_grad():
        if verbose:
            loader = tqdm(dataloader, desc="Evaluating")
        else:
            loader = dataloader

        for batch in loader:
            batch = _to_device(batch, device)

            logits = model(batch)
            loss = task.compute_loss(logits=logits, batch=batch)
            outputs = task.postprocess(logits=logits, batch=batch)
            accumulator.update(outputs=outputs, batch=batch)
            size = _batch_size(batch)
            total_loss = total_loss + _float64(loss) * size
            nb_samples += size

    val_metrics = accumulator.compute(task=task)
    val_metrics["loss"] = float(total_loss) / nb_samples
    return val_metrics
