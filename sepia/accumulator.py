from collections import defaultdict

import torch
from loguru import logger

from sepia.tasks.base import BaseTask

# Key every dataset puts on every sample (`BaseDataset.__getitem__`,
# `FeaturesDataset.__getitem__`). A plain `str`, so the default collate
# makes it a `list[str]`, never a tensor: it is read off the batch, and the
# `postprocess` outputs stay tensor-only (`compute` concatenates them and
# every task's `compute_metrics` reads them).
SAMPLE_ID_KEY = "sample_id"


class OutputAccumulator:
    """Collects `task.postprocess` outputs over batches for epoch metrics.

    Tensor values are detached and moved to CPU per batch, then
    concatenated along dim 0 per key by `compute()`; other values are
    dropped. Nothing is cleared until `reset()`, which the caller calls
    between passes.

    With `retain_per_sample`, `compute()` keeps that concatenation as
    `per_sample` until `reset()`, and `update()` records each batch's
    `sample_id`s in order, so the rows can be stored and joined to tiles or
    slides across models. No extra peak memory (`compute()` builds the dict
    anyway; it only lives longer); opt-in because the epoch loop computes
    once per epoch and only a few passes are written to disk.
    """

    def __init__(self, retain_per_sample: bool = False):
        self.storage: defaultdict[str, list[torch.Tensor]] = defaultdict(list)
        self.retain_per_sample = retain_per_sample
        self.sample_ids: list[str] = []
        # Populated by `compute()` only when `retain_per_sample` is True.
        self.per_sample: dict[str, torch.Tensor] | None = None
        # One warning per accumulator, not one per batch.
        self._warned_missing_sample_id = False

    def update(self, outputs: dict, batch: dict | None = None):
        """Store the tensor values of `outputs` (a `task.postprocess` result).

        `batch`, the batch they came from, is read only when retaining, for
        its `sample_id` entry. Without `batch` or that entry no ids are
        recorded (one warning per accumulator), and the stored predictions
        fall back to a positional row index (`sepia.logging._per_sample_frame`).
        """
        for k, v in outputs.items():
            # A non-tensor output (say, decoded point lists) is skipped, so
            # it cannot break `.detach()` here or `torch.cat` in `compute`.
            if not isinstance(v, torch.Tensor):
                continue
            # Non-blocking from CUDA only: from MPS it aborts the process.
            non_blocking = v.device.type == "cuda"
            self.storage[k].append(
                v.detach().to("cpu", non_blocking=non_blocking)
            )

        if not self.retain_per_sample:
            return

        ids = (batch or {}).get(SAMPLE_ID_KEY)
        if ids is None:
            if not self._warned_missing_sample_id:
                logger.warning(
                    "Per-sample outputs are being retained but this batch "
                    f"carries no '{SAMPLE_ID_KEY}'; stored predictions will "
                    "fall back to a positional row index and cannot be "
                    "joined across models."
                )
                self._warned_missing_sample_id = True
            return
        # Collated string ids arrive as a `list[str]`, one-sample batches
        # included; tensor ids (some synthetic datasets) become strings so
        # the column type stays stable across batches.
        if isinstance(ids, torch.Tensor):
            self.sample_ids.extend(str(i) for i in ids.tolist())
        elif isinstance(ids, str):
            self.sample_ids.append(ids)
        else:
            self.sample_ids.extend(str(i) for i in ids)

    def compute(self, task: BaseTask):
        """`task.compute_metrics` over the outputs stored since `reset()`,
        concatenated along dim 0; kept as `per_sample` when retaining.
        """
        if torch.cuda.is_available():
            torch.cuda.synchronize()  # the copies `update` left in flight
        aggregated = {k: torch.cat(v) for k, v in self.storage.items()}
        if self.retain_per_sample:
            self.per_sample = aggregated
        return task.compute_metrics(aggregated)

    def reset(self):
        """Drop the stored outputs, ids and `per_sample`."""
        self.storage = defaultdict(list)
        self.sample_ids = []
        self.per_sample = None
