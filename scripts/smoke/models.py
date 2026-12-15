"""One cheap CPU check per registered backbone.

What each check establishes, and the failure it is there to catch:

1. **The config layers.** Built with `leaderboard/benchmark.py`'s own
   `_build_pipeline_config`, never a hand-rolled merge. A harness that
   layers the YAML differently passes and fails for reasons the real run
   does not, which is worse than no harness.
2. **The transform's output contract.** `model_transform` is handed a
   **uint8 HWC** array on the online/dense path and must emit **float32 in
   [0, 1]** before the per-model `Normalize` sees it. A `uint8 * 255`
   wraparound inside `_to_pil_uint8` would silently *invert* every dense
   input -- a mid-grey 200 reaching the backbone as 56 -- because 255 ==
   -1 (mod 256), and the number that comes out would still look like a
   number. So the check is not only dtype and
   range: the synthetic tile is a **left-to-right ramp**, and the resized
   output must stay monotonically *increasing*. An inversion keeps the
   dtype, keeps the range, and flips the sign of that gradient.
3. **The forward output's shape and finiteness.** 2-D `(batch, width)`,
   width exactly `head["in_features"]` -- which already accounts for
   `extract["extract_mode"]`: `"concat"` configs carry the doubled value
   (e.g. midnight 3072). The `ViTAdapter` needs the undoubled per-token
   width, which `DenseEncoder` reads off the backbone (`dense_dim`), never
   off the config.
4. **The dense half** (`dense_encoder`). Level count and per-level channel
   width against `head["encoder_channels"]`, and -- where the encoder
   bundles a `ViTAdapter` -- that a backward pass actually reaches the
   adapter's parameters. An adapter that never learns makes every dense
   number void.

Every check runs on CPU with a batch of 2 tiny tiles and no training loop.
"""

from __future__ import annotations

import gc
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

# `leaderboard.benchmark` calls `load_dotenv()` at its module top, before
# anything imports `huggingface_hub`, which freezes its
# `HF_HOME`/`HF_HUB_CACHE` constants from `os.environ` (each model's
# `build()` also loads `.env` first). Keep it first, or `.env`'s HF_HOME
# stops being honoured and weights are looked for in the OS default cache.
# `scripts/smoke_all.py` also loads `.env` before importing anything here,
# belt and braces.
import leaderboard.benchmark as benchmark
from leaderboard.models.backbone import dense_encoder, tile_encoder
from scripts.smoke.result import FAILED, OK, SmokeResult, failure
from sepia.utils import GenericBuilder

REPO_ROOT = Path(__file__).resolve().parents[2]

#: The real master config. A module-level constant pointing at the real
#: checkout, like `scripts/setup_repo.py`'s -- this module only ever READS
#: it, and every entry point takes a `--config-path` override.
MASTER_CONFIG = REPO_ROOT / "leaderboard" / "configs" / "master.yaml"

#: An offline dataset, whose pairs extract with `tile_encoder`. The dataset
#: choice does not affect what this check measures: `model_transform`,
#: `extract` and `head` are all owned by the model's client YAML, which
#: `_build_pipeline_config` merges last.
DEFAULT_TILE_DATASET = "mihic"

#: An online dataset, whose pairs train on `dense_encoder`.
DEFAULT_DENSE_DATASET = "lynsec_256_20X"

#: Synthetic tile sides fed through the transform, in pixels: every
#: distinct `tile_target_size` declared across `leaderboard/configs/datasets/`
#: (the side each model's tiles are read at), so each model is probed at the
#: sizes it will actually be handed. 224 is a structural `target_size` value
#: (a padding frame, not a read size), kept because it costs little.
#:
#: Exercising both branches of `ResizeToPatchGrid`'s policy is not enough:
#: `endonuke`'s 200px against `kaiko_vit_b8`'s patch-8 gives a 25-patch
#: grid, a tensor shape that 256 and 128 (both even grids: 32 and 16)
#: never produce.
#:
#: 256  every other dataset but two, incl. every dense cohort
#: 224  the structural `target_size` of her2_ihc_40x and lysto_256
#: 200  endonuke -- odd patch grids at patch 8 and 16
#: 128  mihic -- below every `optimal_size`, so the native branch
#:
#: `tests/scripts/test_smoke_tile_sizes.py` re-derives this from the configs,
#: so a new dataset with a new tile size fails until it is added here.
DEFAULT_TILE_SIZES = (256, 224, 200, 128)

# ------------------------------------------------------------------------------
# Config.
# ------------------------------------------------------------------------------


def load_master_config(config_path: Path | None = None) -> dict:
    """
    Load the leaderboard config exactly as `leaderboard/benchmark.py` does.

    Parameters
    ----------
    config_path: Path | None
        Master config to load. Defaults to `MASTER_CONFIG`.

    Returns
    -------
    dict
        The loaded leaderboard configuration object.
    """
    return benchmark._load_leaderboard_config(
        config_path=config_path or MASTER_CONFIG  # type: ignore[arg-type]
    )


def build_model_config(
    config: dict,
    model_key: str,
    dataset_key: str,
    device: str = "cpu",
) -> dict:
    """
    Build one (dataset, model) pipeline config, forced onto `device`.

    Reuses `leaderboard/benchmark.py:_build_pipeline_config` rather than
    re-implementing the master -> dataset -> model layering, so a config
    this harness accepts is byte-identical to the one `tile_encoder` or
    `dense_encoder` receives in a real run.

    Parameters
    ----------
    config: dict
        Loaded leaderboard config (see `load_master_config`).
    model_key: str
        Key into `MODELS`.
    dataset_key: str
        Dataset whose layers the config merges.
    device: str
        Device to force. Every client YAML anchors `cuda`; the whole point
        of this harness is to run on a login or CPU node.

    Returns
    -------
    dict
        The pipeline config, with `extract.device`, `task.device` and
        `runner.device` overridden to `device`.
    """
    config_model = benchmark._build_pipeline_config(
        dataset_key=dataset_key, model_key=model_key, config=config
    )
    for section in ("extract", "task", "runner"):
        if isinstance(config_model.get(section), dict):
            config_model[section]["device"] = device
    config_model["device"] = device
    return config_model


@dataclass(frozen=True)
class ResizeSpec:
    """
    The `ResizeToPatchGrid` stage a model's client config declares.

    Parameters
    ----------
    patch_size: int
        The backbone's declared patch stride.
    optimal_size: int
        The backbone's declared input size, and the ceiling on either side.
    allow_upsample: bool
        True for a backbone that cannot take a variable input size, so
        every tile is resized to exactly `optimal_size`.
    """

    patch_size: int
    optimal_size: int
    allow_upsample: bool

    def expected_side(self, side: int) -> int:
        """
        The side length this policy should feed the backbone.

        A deliberate independent restatement of the policy documented on
        `sepia.transforms.structural.ResizeToPatchGrid` -- NOT a call into
        `_target`. Calling the implementation would make the assertion
        tautological; restating the policy means a change to either one has
        to be a change to both.

        Parameters
        ----------
        side: int
            The native tile side, in pixels.

        Returns
        -------
        int
            Expected side after the transform.
        """
        if self.allow_upsample:
            return self.optimal_size
        return (min(side, self.optimal_size) // self.patch_size) * (
            self.patch_size
        )


def resize_spec(config_model: dict) -> ResizeSpec | None:
    """
    Find the `ResizeToPatchGrid` spec in a config's `model_transform`.

    Parameters
    ----------
    config_model: dict
        Pipeline config from `build_model_config`.

    Returns
    -------
    ResizeSpec | None
        The declared spec, or None for a model whose `model_transform`
        declares no resize at all (`tiny_backbone`).
    """
    spec = config_model.get("dataset", {}).get("model_transform")
    if not isinstance(spec, dict):
        return None
    candidates = [spec, *(spec.get("transforms") or [])]
    for candidate in candidates:
        if (
            isinstance(candidate, dict)
            and candidate.get("type") == "ResizeToPatchGrid"
        ):
            return ResizeSpec(
                patch_size=int(candidate["patch_size"]),
                optimal_size=int(candidate["optimal_size"]),
                allow_upsample=bool(candidate.get("allow_upsample", False)),
            )
    return None


def config_findings(config_model: dict) -> list[str]:
    """
    Internal inconsistencies in one model's merged config.

    Reported, never raised: a config that disagrees with itself is a
    finding about the benchmark, not a failure of the harness, and the
    forward pass below may well succeed anyway (which is exactly why these
    go unnoticed).

    Parameters
    ----------
    config_model: dict
        Pipeline config from `build_model_config`.

    Returns
    -------
    list[str]
        Human-readable findings, empty when the config agrees with itself.
    """
    findings: list[str] = []
    head = config_model.get("head", {}) or {}

    layer_indices = head.get("layer_indices")
    encoder_channels = head.get("encoder_channels")
    if layer_indices is not None and encoder_channels is not None:
        if len(layer_indices) != len(encoder_channels):
            findings.append(
                f"head.layer_indices has {len(layer_indices)} entries but "
                f"head.encoder_channels has {len(encoder_channels)}; "
                "`DenseEncoder` sizes the adapter off encoder_channels and "
                "reads the blocks of layer_indices, so these must match"
            )

    spec = resize_spec(config_model)
    if spec is not None and spec.allow_upsample:
        if spec.optimal_size % spec.patch_size:
            findings.append(
                f"allow_upsample=True with optimal_size="
                f"{spec.optimal_size} not a whole number of "
                f"{spec.patch_size}px patches"
            )
    return findings


# ------------------------------------------------------------------------------
# Synthetic input and the transform contract.
# ------------------------------------------------------------------------------


def synthetic_tile(side: int) -> np.ndarray:
    """
    A uint8 HWC tile whose intensity ramps left to right.

    The ramp is what makes the inversion detectable. A tile of constant
    grey, or of noise, passes an inverted transform's dtype and range
    checks unchanged; a monotone ramp does not -- inversion flips the sign
    of its gradient while preserving both.

    Parameters
    ----------
    side: int
        Tile side in pixels.

    Returns
    -------
    np.ndarray
        `(side, side, 3)` uint8, spanning the full [0, 255] range along the
        width axis.
    """
    ramp = np.linspace(0, 255, side, dtype=np.float64)
    tile = np.broadcast_to(ramp[None, :, None], (side, side, 3))
    return np.ascontiguousarray(tile.round().astype(np.uint8))


def transform_stages(built: object) -> list:
    """
    The individual stages of a built `model_transform`.

    Parameters
    ----------
    built: object
        The object `GenericBuilder` produced from the config -- a
        `sepia.transforms.base.Compose` for most models, a bare transform for
        `tiny_backbone`.

    Returns
    -------
    list
        Stage callables, in application order. `Compose` applies them
        positionally as `(image, mask)`, and so does this.
    """
    stages = getattr(built, "transforms", None)
    if stages is None:
        return [built]
    return list(stages)


@dataclass
class TransformProbe:
    """
    What one synthetic tile's trip through `model_transform` produced.

    Parameters
    ----------
    pre_normalize: np.ndarray
        Output of the last structural stage -- i.e. of `ResizeToPatchGrid`
        when the config declares one. This is where the float32 [0, 1]
        contract is owed, since the next stage is `Normalize`, which
        legitimately takes the values outside [0, 1].
    final: np.ndarray
        Output of the whole chain, as the backbone receives it (HWC).
    has_structural_stage: bool
        Whether any stage ran before `Normalize`. False means the config
        declares `Normalize` and nothing else, so no stage of
        `model_transform` is responsible for the uint8 -> float32 [0, 1]
        conversion and the contract cannot be owed here.
    """

    pre_normalize: np.ndarray
    final: np.ndarray
    has_structural_stage: bool


def probe_transform(built: object, tile: np.ndarray) -> TransformProbe:
    """
    Push one tile through the transform, stage by stage.

    Parameters
    ----------
    built: object
        Built `model_transform` (see `transform_stages`).
    tile: np.ndarray
        uint8 HWC tile, as the online/dense path delivers it.

    Returns
    -------
    TransformProbe
        The pre-`Normalize` and final arrays.
    """
    stages = transform_stages(built)
    normalize_at = next(
        (
            i
            for i, stage in enumerate(stages)
            if type(stage).__name__ == "Normalize"
        ),
        len(stages),
    )

    image: np.ndarray = tile
    mask = None
    pre_normalize = image
    for index, stage in enumerate(stages):
        if index == normalize_at:
            pre_normalize = image
        out = stage(image, mask)
        image, mask = out if isinstance(out, tuple) else (out, mask)
    if normalize_at == len(stages):
        pre_normalize = image
    return TransformProbe(
        pre_normalize=pre_normalize,
        final=image,
        has_structural_stage=normalize_at > 0,
    )


def check_transform_contract(
    probe: TransformProbe, tile: np.ndarray
) -> tuple[list[str], list[str]]:
    """
    Assert the uint8 -> float32 [0, 1] contract on the pre-`Normalize` array.

    Parameters
    ----------
    probe: TransformProbe
        Result of `probe_transform`.
    tile: np.ndarray
        The uint8 tile that went in.

    Returns
    -------
    tuple[list[str], list[str]]
        `(problems, notes)`. `problems` is empty on success, otherwise one
        message per violated clause -- all of them, not just the first, so
        one run tells the whole story. `notes` carries what is worth
        saying but is not this harness's to call a failure.
    """
    problems: list[str] = []
    notes: list[str] = []
    pre = probe.pre_normalize

    if not probe.has_structural_stage:
        # `Normalize` is the first and only stage (`tiny_backbone`). On the
        # OFFLINE path that is fine -- the dataset's own
        # `StructuralTransform` has already scaled to [0, 1]. On the
        # online/dense path the task owns `initial_transform` (`Pad` only)
        # and `Scale` runs afterwards in `final_transform`, so a uint8 tile
        # really does reach this `Normalize` as raw [0, 255]. Reported, not
        # failed: no stage of `model_transform` is responsible for the
        # conversion here, so there is no contract for this harness to
        # hold it to.
        notes.append(
            "model_transform is Normalize with no structural stage before "
            "it, so on the online/dense path a uint8 tile reaches it as "
            f"raw [0, 255] (measured range "
            f"[{float(pre.min()):.1f}, {float(pre.max()):.1f}], dtype "
            f"{pre.dtype})"
        )
        if not np.isfinite(probe.final).all():
            problems.append("final transform output contains NaN or Inf")
        return problems, notes

    if pre.dtype != np.float32:
        problems.append(
            f"pre-Normalize dtype is {pre.dtype}, expected float32 "
            "(a uint8 array here reaches Normalize as raw [0, 255])"
        )
    if pre.size and (pre.min() < -1e-6 or pre.max() > 1.0 + 1e-6):
        problems.append(
            f"pre-Normalize range is [{pre.min():.4f}, {pre.max():.4f}], "
            "expected [0, 1]"
        )

    # The inversion check. Column means of a left-to-right ramp must stay
    # non-decreasing; `uint8 * 255` wraparound reverses them exactly.
    if pre.ndim == 3 and pre.shape[1] > 1:
        column_means = pre.mean(axis=(0, 2))
        deltas = np.diff(column_means)
        if float(deltas.min()) < -1e-3:
            problems.append(
                "pre-Normalize column means are not monotonically "
                f"increasing (min delta {float(deltas.min()):.4f}); the "
                "input ramp was inverted or shuffled"
            )
        expected_mean = float(tile.mean()) / 255.0
        actual_mean = float(pre.mean())
        if abs(actual_mean - expected_mean) > 0.02:
            problems.append(
                f"pre-Normalize mean {actual_mean:.4f} does not match "
                f"input mean/255 {expected_mean:.4f}"
            )

    if not np.isfinite(probe.final).all():
        problems.append("final transform output contains NaN or Inf")
    if np.asarray(probe.final).dtype != np.float32:
        problems.append(
            f"final transform output dtype is {probe.final.dtype}, "
            "expected float32"
        )
    return problems, notes


def to_batch(image: np.ndarray, batch_size: int) -> torch.Tensor:
    """
    Turn one HWC transform output into a `(B, C, H, W)` float32 batch.

    The permutation is what the benchmark's `final_transform`
    (`Permute((2, 0, 1))`) does after `model_transform`; the batching is
    what the DataLoader's collate does.

    Parameters
    ----------
    image: np.ndarray
        HWC array from `model_transform`.
    batch_size: int
        Number of copies to stack.

    Returns
    -------
    torch.Tensor
        `(batch_size, C, H, W)` float32 tensor.
    """
    chw = np.ascontiguousarray(np.transpose(image, (2, 0, 1)))
    single = torch.from_numpy(chw).to(torch.float32)
    return single.unsqueeze(0).repeat(batch_size, 1, 1, 1)


def run_transform(
    transform: object,
    spec: ResizeSpec | None,
    tile_sizes: tuple[int, ...],
    batch_size: int,
) -> tuple[list[str], list[str], dict[int, torch.Tensor]]:
    """
    Push one synthetic tile per requested size through `model_transform`.

    Parameters
    ----------
    transform: object
        Built `model_transform`.
    spec: ResizeSpec | None
        The declared `ResizeToPatchGrid` spec, or None when there is none.
    tile_sizes: tuple[int, ...]
        Native tile sides to feed, in pixels.
    batch_size: int
        Batch size for the tensors returned.

    Returns
    -------
    tuple[list[str], list[str], dict[int, torch.Tensor]]
        `(problems, notes, batches)`, where `batches` maps each native tile
        side to the `(B, C, H, W)` tensor the backbone would receive.
    """
    problems: list[str] = []
    notes: list[str] = []
    batches: dict[int, torch.Tensor] = {}
    for side in tile_sizes:
        tile = synthetic_tile(side)
        probe = probe_transform(transform, tile)
        stage_problems, stage_notes = check_transform_contract(probe, tile)
        problems += [f"{side}px: {p}" for p in stage_problems]
        notes += [f"{side}px: {n}" for n in stage_notes]
        fed_h, fed_w = probe.final.shape[:2]
        if spec is not None:
            want = spec.expected_side(side)
            if (fed_h, fed_w) != (want, want):
                problems.append(
                    f"{side}px: transform fed {fed_h}x{fed_w}, but the "
                    f"optimal_size policy (patch {spec.patch_size}, "
                    f"optimal {spec.optimal_size}, allow_upsample="
                    f"{spec.allow_upsample}) says {want}x{want}"
                )
        batches[side] = to_batch(probe.final, batch_size)
    return problems, notes, batches


# ------------------------------------------------------------------------------
# The checks.
# ------------------------------------------------------------------------------


def check_model_config(
    model_key: str,
    config: dict,
    tile_dataset: str = DEFAULT_TILE_DATASET,
    dense_dataset: str = DEFAULT_DENSE_DATASET,
    tile_sizes: tuple[int, ...] = DEFAULT_TILE_SIZES,
) -> SmokeResult:
    """
    Everything about one model that can be checked without its weights.

    Config layering (a tile pair's and a dense pair's), internal
    consistency, and the whole `model_transform` contract -- which is pure
    numpy and needs no checkpoint. Seconds for every model on a login
    node, which makes it the right thing to run before submitting anything.

    Parameters
    ----------
    model_key: str
        Key into `MODELS`.
    config: dict
        Loaded leaderboard config.
    tile_dataset: str
        An offline dataset, for the tile pair's config.
    dense_dataset: str
        An online dataset, for the dense pair's config.
    tile_sizes: tuple[int, ...]
        Synthetic tile sides to push through the transform.

    Returns
    -------
    SmokeResult
        One `config` row.
    """
    tile_config = build_model_config(config, model_key, tile_dataset)
    # The dense pair's layers must merge too; what it builds is checked by
    # the `models` sweep, with weights.
    build_model_config(config, model_key, dense_dataset)
    notes = config_findings(tile_config)

    problems: list[str] = []
    spec = resize_spec(tile_config)
    transform: object = GenericBuilder().build(
        tile_config["dataset"]["model_transform"]
    )
    transform_problems, transform_notes, batches = run_transform(
        transform, spec, tile_sizes, batch_size=1
    )
    problems += transform_problems
    notes += transform_notes

    mode = tile_config["extract"].get("extract_mode", "cls")
    fed = ", ".join(
        f"{side}px->{int(batch.shape[-2])}px" for side, batch in batches.items()
    )
    detail = (
        f"mode={mode}, width={tile_config['head']['in_features']}, "
        f"patch={spec.patch_size if spec else '-'}, "
        f"optimal={spec.optimal_size if spec else '-'}, {fed}"
    )
    if problems:
        return SmokeResult(
            name=model_key,
            kind="config",
            status=FAILED,
            detail="; ".join(problems)[:600],
            notes=notes,
        )
    return SmokeResult(
        name=model_key,
        kind="config",
        status=OK,
        detail=detail,
        notes=notes,
    )


def check_model_tile(
    model_key: str,
    config: dict,
    dataset_key: str = DEFAULT_TILE_DATASET,
    tile_sizes: tuple[int, ...] = DEFAULT_TILE_SIZES,
    batch_size: int = 2,
    device: str = "cpu",
) -> SmokeResult:
    """
    Load one model's tile encoder, forward it, assert everything.

    Parameters
    ----------
    model_key: str
        Key into `MODELS`.
    config: dict
        Loaded leaderboard config.
    dataset_key: str
        An offline dataset, for the pair's config.
    tile_sizes: tuple[int, ...]
        Synthetic tile sides to push through, in pixels.
    batch_size: int
        Batch size for the forward pass.
    device: str
        Device to run on.

    Returns
    -------
    SmokeResult
        One `model` row.
    """
    config_model = build_model_config(
        config, model_key, dataset_key, device=device
    )
    notes = config_findings(config_model)

    spec = resize_spec(config_model)
    in_features = config_model["head"]["in_features"]
    transform: object = GenericBuilder().build(
        config_model["dataset"]["model_transform"]
    )

    problems, transform_notes, batches = run_transform(
        transform, spec, tile_sizes, batch_size
    )
    notes += transform_notes

    model, resolved_device = tile_encoder(model_key, config_model)
    try:
        if resolved_device != device:
            problems.append(
                f"tile_encoder returned device {resolved_device!r}, expected "
                f"{device!r}"
            )
        for side, batch in batches.items():
            with torch.no_grad():
                # `to_batch` builds a float32 CPU tensor; the model is on
                # `device`. On cpu that difference is invisible, but on
                # cuda several checkpoints are fp16, so the first
                # patch-embed conv would see a float32 CPU input against
                # half weights and raise "Input type (float) and bias
                # type (c10::Half) should be the same". Placement belongs
                # here, not in `to_batch`, which has no device to give.
                out = model(batch.to(device))

            if not isinstance(out, torch.Tensor):
                problems.append(
                    f"{side}px: forward returned {type(out).__name__}, "
                    "expected a Tensor"
                )
                continue
            if out.ndim != 2:
                problems.append(
                    f"{side}px: forward output has shape "
                    f"{tuple(out.shape)}, expected 2-D (batch, width)"
                )
            elif out.shape[0] != batch_size:
                problems.append(
                    f"{side}px: forward output batch {out.shape[0]} != "
                    f"input batch {batch_size}"
                )
            elif out.shape[1] != in_features:
                mode = config_model["extract"].get("extract_mode", "cls")
                problems.append(
                    f"{side}px: forward width {out.shape[1]} != "
                    f"head.in_features {in_features} "
                    f"(extract_mode={mode!r})"
                )
            if not torch.isfinite(out).all():
                problems.append(f"{side}px: forward output has NaN or Inf")

    finally:
        del model
        gc.collect()

    detail_parts = [f"width={in_features}"] + [
        f"{side}px->{batch.shape[-2]}px" for side, batch in batches.items()
    ]

    if problems:
        return SmokeResult(
            name=model_key,
            kind="model",
            status=FAILED,
            detail="; ".join(problems)[:600],
            notes=notes,
        )
    return SmokeResult(
        name=model_key,
        kind="model",
        status=OK,
        detail=", ".join(detail_parts),
        notes=notes,
    )


def check_model_dense(
    model_key: str,
    config: dict,
    dataset_key: str = DEFAULT_DENSE_DATASET,
    tile_sizes: tuple[int, ...] = DEFAULT_TILE_SIZES,
    batch_size: int = 2,
    device: str = "cpu",
) -> SmokeResult:
    """
    Load one model's dense encoder (`dense_encoder`) and forward it.

    Parameters
    ----------
    model_key: str
        Key into `MODELS`.
    config: dict
        Loaded leaderboard config.
    dataset_key: str
        An online dataset, for the pair's config.
    tile_sizes: tuple[int, ...]
        Synthetic tile sides, in pixels. Swept, like the tile half: at
        ONE size (224, a 28x28 grid at patch 8) an odd patch grid would
        never reach the ViTAdapter here, and `kaiko_vit_b8` x `endonuke`
        -- 200px, a 25x25 grid at patch 8 -- would pass this harness and
        fail in a GPU job.
    batch_size: int
        Batch size for the forward pass.
    device: str
        Device to run on.

    Returns
    -------
    SmokeResult
        One `model-dense` row.
    """
    config_model = build_model_config(
        config, model_key, dataset_key, device=device
    )
    head = config_model["head"]
    encoder_channels = list(head["encoder_channels"])
    transform: object = GenericBuilder().build(
        config_model["dataset"]["model_transform"]
    )
    # The contract is a property of the transform, not of the tile side, so
    # it is checked once. The dense path is where a uint8 inversion does
    # its damage, and the two halves build the transform from different
    # merged configs, so it is re-checked here rather than assumed.
    first_tile = synthetic_tile(tile_sizes[0])
    problems, notes = check_transform_contract(
        probe_transform(transform, first_tile), first_tile
    )
    model, _ = dense_encoder(model_key, config_model)
    shapes: list[str] = []
    levels: dict | None = None
    try:
        # One load, every size forwarded through it. Sizes are cheap here:
        # ResizeToPatchGrid caps each side at the backbone's optimal_size,
        # so a 256px tile reaches a backbone whose optimal_size is 224 at 224,
        # not at 256.
        for side in tile_sizes:
            tile = synthetic_tile(side)
            batch = to_batch(probe_transform(transform, tile).final, batch_size)
            # Same placement as the tile half: the batch is built on cpu.
            out = model(batch.to(device))
            if not isinstance(out, dict):
                problems.append(
                    f"{side}px: dense forward returned "
                    f"{type(out).__name__}, expected a dict of levels"
                )
                continue
            levels = out
            if len(out) != len(encoder_channels):
                problems.append(
                    f"{side}px: dense forward returned {len(out)} levels, "
                    f"but head.encoder_channels declares "
                    f"{len(encoder_channels)}"
                )
            expected_keys = [f"level_{i}" for i in range(len(encoder_channels))]
            for index, key in enumerate(expected_keys):
                if key not in out:
                    problems.append(f"{side}px: dense forward has no {key!r}")
                    continue
                tensor = out[key]
                if tensor.ndim != 4:
                    problems.append(
                        f"{side}px: {key} has shape {tuple(tensor.shape)}, "
                        "expected (B, C, H, W)"
                    )
                    continue
                if int(tensor.shape[1]) != encoder_channels[index]:
                    problems.append(
                        f"{side}px: {key} has {int(tensor.shape[1])} "
                        f"channels != head.encoder_channels[{index}]="
                        f"{encoder_channels[index]}"
                    )
                if not torch.isfinite(tensor).all():
                    problems.append(f"{side}px: {key} has NaN or Inf")
            shapes.append(
                f"{side}px["
                + " ".join(
                    f"{k}={tuple(int(s) for s in out[k].shape)}"
                    for k in expected_keys
                    if k in out
                )
                + "]"
            )

        # The adapter must be trainable. `OnlineModel` freezes only
        # `backbone.model` when an adapter is bundled, and runs the encoder's
        # forward under `no_grad` while leaving the adapter's graph intact --
        # a dense run whose adapter never receives a gradient produces
        # numbers that measure nothing. Checked once, on the last forward.
        adapter = getattr(model, "adapter", None)
        if adapter is None:
            notes.append("no ViTAdapter bundled; adapter gradient not checked")
        elif levels:
            total = sum(tensor.float().sum() for tensor in levels.values())
            total.backward()
            grads = [
                param.grad
                for param in adapter.parameters()
                if param.grad is not None
            ]
            if not grads:
                problems.append(
                    "backward reached no ViTAdapter parameter: the adapter "
                    "cannot learn"
                )
            elif not all(torch.isfinite(grad).all() for grad in grads):
                problems.append("ViTAdapter gradients contain NaN or Inf")
    except Exception as exc:  # noqa: BLE001
        # A shape mismatch at one size must be reported as a finding for
        # that size, not raised as an unattributed traceback -- this is the
        # branch an odd patch grid takes.
        problems.append(f"dense forward raised {type(exc).__name__}: {exc}")
    finally:
        del model
        gc.collect()

    if problems:
        return SmokeResult(
            name=model_key,
            kind="model-dense",
            status=FAILED,
            detail="; ".join(problems)[:600],
            notes=notes,
        )
    return SmokeResult(
        name=model_key,
        kind="model-dense",
        status=OK,
        detail=f"{len(encoder_channels)} levels, " + " ".join(shapes),
        notes=notes,
    )


def check_model(
    model_key: str,
    config: dict,
    tile_dataset: str = DEFAULT_TILE_DATASET,
    dense_dataset: str = DEFAULT_DENSE_DATASET,
    tile_sizes: tuple[int, ...] = DEFAULT_TILE_SIZES,
    dense_tile_sizes: tuple[int, ...] = DEFAULT_TILE_SIZES,
    batch_size: int = 2,
    device: str = "cpu",
    dense: bool = True,
) -> list[SmokeResult]:
    """
    Both halves of one model's check, each failing independently.

    Parameters
    ----------
    model_key: str
        Key into `MODELS`.
    config: dict
        Loaded leaderboard config.
    tile_dataset: str
        An offline dataset, for the tile pair's config.
    dense_dataset: str
        An online dataset, for the dense pair's config.
    tile_sizes: tuple[int, ...]
        Synthetic tile sides for the tile check.
    dense_tile_sizes: tuple[int, ...]
        Synthetic tile sides for the dense check. Defaults to the same
        sweep as the tile half: at one size an odd patch grid would never
        reach the ViTAdapter.
    batch_size: int
        Batch size for both forwards.
    device: str
        Device to run on.
    dense: bool
        Whether to run the dense half at all.

    Returns
    -------
    list[SmokeResult]
        The tile row, and the dense row when `dense` is True. A raised
        exception in one half becomes that half's failed row, so the other
        half still reports.
    """
    rows: list[SmokeResult] = []
    try:
        rows.append(
            check_model_tile(
                model_key,
                config,
                dataset_key=tile_dataset,
                tile_sizes=tile_sizes,
                batch_size=batch_size,
                device=device,
            )
        )
    except Exception as exc:  # noqa: BLE001 -- collected, never fatal
        rows.append(failure(model_key, "model", exc))
    if not dense:
        return rows
    try:
        rows.append(
            check_model_dense(
                model_key,
                config,
                dataset_key=dense_dataset,
                tile_sizes=dense_tile_sizes,
                batch_size=batch_size,
                device=device,
            )
        )
    except Exception as exc:  # noqa: BLE001 -- collected, never fatal
        rows.append(failure(model_key, "model-dense", exc))
    return rows
