"""The `benchmark` CLI: each (dataset, model) pair's config, data and
features, then `sepia.benchmark.run_benchmark` to train and score its heads.

A pair's config merges the master's global sections, the dataset's layers
and the model's layers (the order: `docs/running.md`, "How a pair's config
is merged"), then applies `$BENCH_DEVICE` and the dataset's
`tile_target_size`.
An offline dataset (an `extraction_mode` in its registry entry) has its
features extracted under `OUTPUT_DIR` first, by the model's tile encoder;
an online one gets the model's dense encoder at training time
(`leaderboard.models.backbone`). External test sets are scored by the primary pair's heads
on all their samples. A split manifest must be a file of this checkout
(`_check_manifests_inside_repo`) and, before generation, not a Git LFS
pointer (`_refuse_lfs_pointer_manifests`).
"""

import contextlib
import copy
import os
import resource
from pathlib import Path as LocalPath
from typing import Annotated

from dotenv import load_dotenv

# Before anything imports huggingface_hub (a model's `build()` does, and so
# can any library imported after this line): it reads HF_HOME and
# HF_HUB_CACHE from os.environ once, at import, so a later load_dotenv leaves .env's cache unseen and the weights
# are looked for under ~/.cache/huggingface. On a cluster that can be a small
# $HOME quota and, under HF_HUB_OFFLINE=1, a LocalEntryNotFoundError for
# weights `scripts.setup_repo models` already cached under .env's HF_HOME.
load_dotenv()

import typer  # noqa: E402
import yaml  # noqa: E402
from loguru import logger  # noqa: E402
from torch import nn  # noqa: E402

from leaderboard import registry  # noqa: E402
from leaderboard.datasets import DATASETS  # noqa: E402
from leaderboard.datasets.synthetic import wants_fake  # noqa: E402
from leaderboard.models import MODELS  # noqa: E402
from leaderboard.models.backbone import (  # noqa: E402
    dense_encoder,
    tile_encoder,
)
from leaderboard.models.extract_features import extract_features  # noqa: E402
from leaderboard.models.load_config import load_config  # noqa: E402
from leaderboard.models.model_objects import ModelObjects  # noqa: E402
from sepia.benchmark import (  # noqa: E402
    run_benchmark as run_benchmark_func,
)
from sepia.runner import StagedRun  # noqa: E402
from sepia.utils import (  # noqa: E402
    REPO_ROOT,
    CustomLoader,
    Path,
    deep_merge_replacing_lists,
    resolve_output_dir,
)

#: Where features/ and the run outputs go: `sepia.utils.resolve_output_dir`,
#: the rule the datasets (`!output`) follow too -- an exported OUTPUT_DIR,
#: else `.env`'s (the `load_dotenv()` above has usually exported it), else
#: `<repo>/data/out`. Under it: features/<dataset>/<model>/<extract_mode>/
#: features.h5 and results/<dataset>/<model>/<extract_mode>/
#: <experiment_name>/<timestamp>/, with no <extract_mode> level for a
#: segmentation task (docs/results_format.md). The committed results
#: (`sepia.utils.committed_results_dir`) are never written here.
OUTPUT_DIR = resolve_output_dir()


def _load_leaderboard_config(config_path: Path) -> dict:
    """The master config at `config_path`, or `{}` if missing or empty."""
    if not config_path.exists():
        return {}
    with open(config_path) as f:  # type: ignore[call-overload]
        return yaml.load(f, Loader=CustomLoader) or {}


def _enrich_config(dataset_key: str, config: dict) -> dict:
    """
    Apply dataset-specific config enrichment if declared in DATASETS entry.
    """
    enrich_fn = DATASETS[dataset_key].get("enrich_config_fn")
    if enrich_fn is not None:
        config = enrich_fn(config)  # type: ignore
    return config


def _is_master_entry(key: str, value) -> bool:
    """
    Whether a top-level master key is a dataset or model entry.

    A registered dataset or model, or any block that lists config layers
    (`configs:`), which only entries do. Everything else is a global section
    (`use_fake`, `benchmark_logger`, `config_path`, `run_kind`).
    """
    return (
        key in DATASETS
        or key in MODELS
        or (isinstance(value, dict) and "configs" in value)
    )


def _master_sections(config: dict) -> dict:
    """The master's global sections: the master without its entries."""
    return {k: v for k, v in config.items() if not _is_master_entry(k, v)}


def _refuse_entry_collisions(config: dict, cfg: dict) -> None:
    """
    Refuse a master entry named like a section of a merged config.

    A key names either an entry or a section, never both: a dataset or model
    called `task` or `runner` is refused.
    """
    entries = {k for k, v in config.items() if _is_master_entry(k, v)}
    clash = sorted(entries & set(cfg))
    if clash:
        raise ValueError(
            f"Master entries {clash} share their names with sections of the "
            "merged pipeline config. Rename the dataset or model: a key "
            "names either an entry or a section, never both."
        )


def _build_dataset_config(dataset_key: str, config: dict) -> dict:
    """
    One dataset's merged config, before any model layer.

    The master's global sections, not its entries (a run's
    `provenance.config` holds its own pair only), then the dataset's own
    block, its `configs` layers in order and its `enrich_config_fn`. The
    block is kept under `dataset_entry` (the model's under `model_entry`,
    from `_build_pipeline_config`), which is also where
    `leaderboard.ranking.is_smoke_result` finds a smoke run's config layers.
    Refuses a split manifest outside the checkout and an entry named like a
    section.
    """
    cfg = _master_sections(config)

    entry = config[dataset_key]
    cfg = deep_merge_replacing_lists(cfg, entry)

    for config_path in entry["configs"]:
        with open(config_path) as f:
            cfg = deep_merge_replacing_lists(
                cfg, yaml.load(f, Loader=CustomLoader)
            )

    cfg["dataset_entry"] = copy.deepcopy(entry)
    cfg = _enrich_config(dataset_key=dataset_key, config=cfg)
    _check_manifests_inside_repo(dataset_key, cfg)
    _refuse_entry_collisions(config, cfg)
    return cfg


#: Set to 1 to let a run read a split manifest from outside this checkout.
ALLOW_EXTERNAL_MANIFEST_ENV = "BENCH_ALLOW_EXTERNAL_MANIFEST"


def _manifest_paths(cfg: dict) -> list[tuple[str, object]]:
    """
    The split manifests a dataset config names, as `(key, value)` pairs.

    The provider's `path` and the dataset's own `splits_path` (hancock's),
    whether or not the provider ends up reading it.
    """
    candidates = []
    for block, key in (
        ("splits_provider", "path"),
        ("folds_provider", "path"),
        ("dataset", "splits_path"),
    ):
        section = cfg.get(block)
        if isinstance(section, dict) and section.get(key):
            candidates.append((f"{block}.{key}", section[key]))
    return candidates


#: The first bytes of a Git LFS pointer file, the string
#: `scripts/setup/env.py:verify_lfs_manifests` tests for too.
LFS_POINTER_PREFIX = "version https://git-lfs.github.com/spec/"


def _refuse_lfs_pointer_manifests(dataset_key: str, cfg: dict) -> None:
    """
    Refuse a split manifest that is still a Git LFS pointer.

    Every `*.json` is LFS-tracked, so a clone made without git-lfs holds
    small pointer files where the manifests should be, and the pipeline
    would fail deep inside with `JSONDecodeError: Expecting value: line 1
    column 1 (char 0)`, which names neither LFS nor the file. `setup_repo
    env` checks every manifest when it is run; this checks the ones a run is
    about to read. A missing or unreadable file is left to its reader.
    """
    for key, value in _manifest_paths(cfg):
        try:
            with open(str(value), encoding="utf-8", errors="replace") as f:
                head = f.read(len(LFS_POINTER_PREFIX))
        except OSError:
            continue
        if head == LFS_POINTER_PREFIX:
            raise RuntimeError(
                f"{dataset_key}: {key} = {value} is a Git LFS pointer, not "
                "the split manifest it stands for: this clone was made "
                "without git-lfs. Install it (https://git-lfs.com; `brew "
                "install git-lfs` on macOS), then run `git lfs install "
                "--local && git lfs pull` in the checkout (`make install` "
                "does both)."
            )


def _check_manifests_inside_repo(dataset_key: str, cfg: dict) -> None:
    """
    Refuse a split manifest that is not a file of this checkout.

    A manifest named by an absolute path into another clone is read at
    whatever commit that clone is at, which only `split_manifest_sha256` in
    the run record could reveal. Client configs use a repo-relative `!path`
    (tests/leaderboard/test_client_config_paths.py); this keeps a hand-made
    or stale config from bringing the problem back silently. Set
    BENCH_ALLOW_EXTERNAL_MANIFEST=1 to read one deliberately. Checks every
    path `_manifest_paths` lists.
    """
    if os.environ.get(ALLOW_EXTERNAL_MANIFEST_ENV) == "1":
        return
    repo_root = REPO_ROOT.resolve()
    for key, value in _manifest_paths(cfg):
        resolved = Path(str(value)).resolve()
        if not resolved.is_relative_to(repo_root):
            raise ValueError(
                f"{dataset_key}: {key} = {value} is outside this checkout "
                f"({repo_root}). Split manifests are committed files; name "
                "them with a repo-relative `!path` in the client config, or "
                f"set {ALLOW_EXTERNAL_MANIFEST_ENV}=1 to read this one anyway."
            )


def _build_pipeline_config(
    dataset_key: str,
    model_key: str,
    config: dict,
) -> dict:
    """
    One (dataset, model) pair's merged config.

    `_build_dataset_config`'s, then the model's own block and its `configs`
    layers, then `$BENCH_DEVICE` (`_apply_device_override`) and the dataset's
    `tile_target_size` (`_apply_tile_target_size`). Stamps `model_entry` and
    `dataset_key`.
    """
    cfg = _build_dataset_config(dataset_key=dataset_key, config=config)

    entry = config[model_key]
    cfg = deep_merge_replacing_lists(cfg, entry)

    for config_path in entry["configs"]:
        with open(config_path) as f:
            cfg = deep_merge_replacing_lists(
                cfg, yaml.load(f, Loader=CustomLoader)
            )
    cfg["model_entry"] = copy.deepcopy(entry)

    # Which cohort this config is for: no other key names it. The
    # feature-cache fingerprint hashes it.
    cfg["dataset_key"] = dataset_key

    _refuse_entry_collisions(config, cfg)
    return _apply_tile_target_size(_apply_device_override(cfg))


#: Set to cpu, mps or cuda to run every pair on that device instead of the
#: one its model config names; `--device` sets it for the run. Unset, nothing
#: changes.
DEVICE_ENV = "BENCH_DEVICE"
DEVICES = ("cpu", "mps", "cuda")


def _device_override() -> str | None:
    """`$BENCH_DEVICE`, checked, or None when it is unset or empty."""
    device = os.environ.get(DEVICE_ENV, "").strip()
    if not device:
        return None
    if device not in DEVICES:
        raise ValueError(
            f"{DEVICE_ENV}={device!r}: expected one of {', '.join(DEVICES)}."
        )
    return device


def _apply_device_override(cfg: dict) -> dict:
    """
    Put a merged pipeline config on `$BENCH_DEVICE`'s device, when it is set.

    Model client configs name a device once (`device: &device "cuda"`),
    alias it into `extract`, `task` and `runner`, and pin memory. This
    sets those three (and a top-level `device`) after every layer
    is merged, so it wins over all of them, and turns pinned memory off on
    cpu and mps, where it does not apply. It updates `model.device` only
    when that field exists in the merged model config, since some model
    constructors do not accept a device. `setup_repo configs --device`
    rewrites the tracked client configs of every model with a Hub
    repository instead, which leaves out `tiny_backbone`.

    Nothing records the override: the run's config holds the device it ran
    on as if the YAML had said so, and the extraction fingerprint sees it
    only through `extract.device == "cuda"` choosing float16 autocast, so a
    cache extracted on the CPU holds other vectors, override or not.
    """
    device = _device_override()
    if device is None:
        return cfg
    if "device" in cfg:
        cfg["device"] = device
    for section in ("extract", "task", "runner"):
        cfg.setdefault(section, {})["device"] = device
    if "device" in cfg.get("model", {}):
        cfg["model"]["device"] = device
    if device != "cuda":
        for section in ("extract", "dataloader"):
            cfg.setdefault(section, {})["pin_memory"] = False
    return cfg


def _apply_tile_target_size(cfg: dict) -> dict:
    """
    Read every model at the dataset's `tile_target_size`, when it sets one.

    Model configs are merged after dataset configs, so otherwise each
    backbone's `optimal_size` (a property of the encoder, not of the tissue)
    decides the read size, and one column compares encoders and resolutions
    at once: on a 1024 px cohort, 252 px for a patch-14/256 encoder, 224 px
    for a patch-14/224 one, 512 px for CONCH.

    Sets `optimal_size` in every `ResizeToPatchGrid` of
    `dataset.model_transform`, in place, and returns `cfg`; a no-op when the
    key is unset. `patch_size` is left alone, so each model still floors to
    a whole number of patches: a patch-14 encoder reads 504 rather than 512,
    1.6% in scale against the 2x this prevents. Every reference config in
    `leaderboard/configs/datasets/` sets the key, so the per-model
    `optimal_size` values never bind in the live matrix.
    """
    target = cfg.get("tile_target_size")
    if target is None:
        return cfg

    # A model with no `ResizeToPatchGrid` (`tiny_backbone`, whose transform
    # is a bare `Normalize`) takes the tile as it comes. Not refused: a ViT
    # handed a side that is not a multiple of its patch asserts loudly.
    transform = cfg.get("dataset", {}).get("model_transform") or {}
    for entry in transform.get("transforms") or []:
        if isinstance(entry, dict) and entry.get("type") == "ResizeToPatchGrid":
            entry["optimal_size"] = int(target)

    return cfg


def _get_external_test_keys(dataset_key: str, config: dict) -> list[str]:
    """
    Return the external_test_dataset key(s) declared for *dataset_key*.

    Accepts either a single dataset key (str) or a list of keys in the
    dataset's config, normalizing both to a list. Returns [] when none is
    declared.
    """
    dataset_cfg = _build_dataset_config(dataset_key=dataset_key, config=config)
    declared = dataset_cfg.get("external_test_dataset")
    if declared is None:
        keys = []
    elif isinstance(declared, str):
        keys = [declared]
    else:
        keys = list(declared)
    selected = config.get("external_test_selection")
    if selected is None:
        return keys
    return [key for key in keys if key in selected]


def _force_all_samples_test_provider(cfg: dict) -> dict:
    """
    Make all of a dataset's samples its test split, in place.

    `sepia.benchmark.build_dataset` reads `splits_provider` before
    `folds_provider`, so this wins over the dataset's own split. Evaluation
    (`_build_external_test_config`) and extraction
    (`_build_extraction_config`) both apply it to an external test set, so
    the two stages agree on which samples exist.
    """
    cfg["splits_provider"] = {
        "source": "sepia.splits.provider",
        "type": "AllSamplesTestProvider",
    }
    return cfg


def _features_root(config: dict) -> Path:
    """Synthetic runs cache apart, or a real run would refuse their cache."""
    return OUTPUT_DIR / ("features_fake" if wants_fake(config) else "features")


def _results_root(config: dict) -> Path:
    """Synthetic runs write apart, so no fake result sits beside a real one."""
    return OUTPUT_DIR / ("results_fake" if wants_fake(config) else "results")


def _build_extraction_config(
    dataset_key: str,
    model_key: str,
    config: dict,
    force_all_samples_test: bool = False,
) -> dict:
    """
    The config that extracts `dataset_key`'s features for `model_key`:
    `_build_pipeline_config`'s, with `model_key` stamped for the feature-cache
    fingerprint (`leaderboard.models.extract_features.pipeline_fingerprint`),
    which hashes the key rather than reading it off the cache path.

    `force_all_samples_test` forces `AllSamplesTestProvider`. Set it when
    `dataset_key` is extracted as another dataset's external test set:
    evaluation always reads all of its samples, its own split may cover
    fewer, and a sample missing from the cache then fails evaluation with
    `KeyError: Sample ... not found in .../features.h5`.
    """
    config_model = _build_pipeline_config(
        dataset_key=dataset_key, model_key=model_key, config=config
    )
    config_model["model_key"] = model_key
    if force_all_samples_test:
        config_model = _force_all_samples_test_provider(config_model)
    return config_model


def _build_external_test_config(
    ext_test_key: str, config: dict, config_model: dict
) -> dict:
    """
    One external test set's config: its own dataset config, on all of its
    samples, completed from the primary pair's `config_model`.

    `_build_dataset_config` merges only `ext_test_key`'s own layers, never
    the model's, so three sections come from `config_model` when it has
    them. `dataset.model_transform`: every `_1_reference.yaml` leaves it
    `null`, and unset the images are never resized or normalised for the
    model, which silently corrupts metrics or crashes (a 256 px tile into a
    patch-14 ViT). `storage`, the HDF5 settings that read cached features.
    `extract`, whose `extract_mode` the caller reads off this config.
    """
    ext_config = _build_dataset_config(dataset_key=ext_test_key, config=config)
    ext_config = _force_all_samples_test_provider(ext_config)

    if "model_transform" in config_model.get("dataset", {}):
        # A deep copy: `_apply_tile_target_size` below rewrites the
        # `ResizeToPatchGrid` entries in place, and the primary's transform
        # must keep the primary's pin.
        ext_config["dataset"]["model_transform"] = copy.deepcopy(
            config_model["dataset"]["model_transform"]
        )
        # The external set's own `tile_target_size` decides its read size,
        # not the primary's pin the transform arrives with; a set
        # that declares none keeps the primary's.
        ext_config = _apply_tile_target_size(ext_config)

    # `build_dataset` needs the model's HDF5 settings to read the external
    # set's cached features (`FeaturesDataset`), unless the set names its own.
    if "storage" in config_model and "storage" not in ext_config:
        ext_config["storage"] = config_model["storage"]

    # The caller reads `extract_mode` off this config to find the external
    # set's features, which `_build_extraction_config` wrote under the
    # model's mode; without `extract` it would read "cls" and miss the file
    # of every model that extracts "concat".
    if "extract" in config_model:
        ext_config["extract"] = config_model["extract"]

    return ext_config


def _extract_features(
    dataset_key: str,
    model_key: str,
    config: dict,
    force_all_samples_test: bool = False,
):
    """
    Extract `dataset_key`'s features for `model_key` under OUTPUT_DIR, then
    those of its external test sets; nothing for an online dataset (no
    `extraction_mode`). `force_all_samples_test`: see
    `_build_extraction_config`.
    """
    if "extraction_mode" not in DATASETS[dataset_key]:
        logger.info(
            f"Skipping feature extraction for dataset: {dataset_key} "
            "(online model)."
        )
        return
    config_model = _build_extraction_config(
        dataset_key=dataset_key,
        model_key=model_key,
        config=config,
        force_all_samples_test=force_all_samples_test,
    )

    if DATASETS[dataset_key].get("tile_cache"):
        # Read from the shared tile embedding cache: fill what it lacks.
        from leaderboard.datasets.her2_scanner.tile_cache import (
            CACHE_NAME,
            embed_slides,
            model_config_path,
        )

        data_dir = config_model["dataset"]["data_dir"]
        embed_slides(
            sorted(Path(data_dir).glob("*.parquet")),
            _features_root(config) / CACHE_NAME / model_key,
            model_key,
            model_config_path(model_key),
            batch_size=config_model.get("extract", {}).get("batch_size", 256),
            num_workers=config_model.get("extract", {}).get("num_workers", 16),
            config_model=config_model,
        )
        return

    logger.info(
        f"Extracting features from dataset: {dataset_key} "
        f"and model: {model_key} (offline model)."
    )
    extract_mode = config_model.get("extract", {}).get("extract_mode", "cls")
    features_dir = (
        _features_root(config) / dataset_key / model_key / extract_mode
    )
    features_dir.mkdir(exist_ok=True, parents=True)
    features_path = features_dir / "features.h5"

    dataloader, storage = load_config(
        features_path=features_path,
        config_model=config_model,
    )
    model, device = tile_encoder(model_key, config_model)

    extract_features(
        features_path=features_path,
        config_dataset=DATASETS[dataset_key],
        config_model=config_model,
        objects=ModelObjects(
            model=model,
            device=device,
            dataloader=dataloader,
            storage=storage,
        ),
    )

    logger.info(
        f"Finished extracting features from dataset: {dataset_key} "
        f"and model: {model_key}."
    )

    for ext_test_key in _get_external_test_keys(
        dataset_key=dataset_key, config=config
    ):
        if ext_test_key not in DATASETS:
            continue
        logger.info(
            f"Extracting features for external test dataset: {ext_test_key} "
            f"(declared by {dataset_key})."
        )
        _extract_features(
            dataset_key=ext_test_key,
            model_key=model_key,
            config=config,
            force_all_samples_test=True,
        )


def _run_benchmark(
    dataset_key: str,
    model_key: str,
    config: dict,
):
    """
    Train and score `model_key`'s heads on `dataset_key` and its external
    test sets, through `sepia.benchmark.run_benchmark`: an online dataset gets
    the dense encoder (`dense_encoder`), an offline one the features
    `_extract_features` cached.
    """
    is_online = "extraction_mode" not in DATASETS[dataset_key]
    logger.info(
        f"Running benchmark for dataset: {dataset_key} and model: {model_key}."
    )
    config_model = _build_pipeline_config(
        dataset_key=dataset_key, model_key=model_key, config=config
    )
    output_dir = _results_root(config) / dataset_key / model_key
    if "segmentation" not in config_model["task"]["type"].lower():
        extract_mode = config_model["extract"].get("extract_mode", "cls")
        output_dir = output_dir / extract_mode
    output_dir.mkdir(exist_ok=True, parents=True)

    features_path: Path | None = None
    backbone: nn.Module | None = None

    if is_online:
        backbone, _ = dense_encoder(model_key, config_model)
    # Offline: the features are expected on disk.
    else:
        features_dir = (
            _features_root(config) / dataset_key / model_key / extract_mode
        )
        features_dir.mkdir(exist_ok=True, parents=True)
        features_path = features_dir / "features.h5"

    external_test_configs: dict[str, dict] = {}
    external_test_features_paths: dict[str, Path] = {}

    # The run provenance records exactly which optional external sets were
    # generated and scored. Keep the master declaration in its own field only
    # through the dataset entry's source config.
    ext_test_keys = _get_external_test_keys(dataset_key, config)
    config_model["evaluated_external_test_datasets"] = list(ext_test_keys)
    config_model["external_test_dataset"] = list(ext_test_keys)
    config_model["declared_external_test_datasets"] = _get_external_test_keys(
        dataset_key,
        {**config, "external_test_selection": None},
    )
    for ext_test_key in ext_test_keys:
        if ext_test_key not in DATASETS:
            continue
        logger.info(
            f"External test dataset declared for {dataset_key}: {ext_test_key}."
        )
        ext_config = _build_external_test_config(
            ext_test_key=ext_test_key, config=config, config_model=config_model
        )
        external_test_configs[ext_test_key] = ext_config

        if "extraction_mode" in DATASETS[ext_test_key]:
            ext_extract_mode = ext_config.get("extract", {}).get(
                "extract_mode", "cls"
            )
            external_test_features_paths[ext_test_key] = (
                _features_root(config)
                / ext_test_key
                / model_key
                / ext_extract_mode
                / "features.h5"
            )

    run_benchmark_func(
        config=config_model,
        output_dir=output_dir,  # type: ignore[arg-type]
        features_path=features_path,
        backbone=backbone,
        external_test_configs=external_test_configs or None,
        external_test_features_paths=external_test_features_paths or None,
    )

    logger.info(
        f"Finished running benchmark for dataset: {dataset_key} "
        f"and model: {model_key}."
    )


def _default_dataset_keys() -> list[str]:
    """
    The datasets `benchmark` runs without `--dataset`: the benchmarked ones.

    Not every DATASETS key: the external-only sets (deepliif_bc_256_20X,
    her2match) are scored through their primary, never trained on their own.
    """
    return [key for key in DATASETS if key in registry.DATASETS]


def benchmark(
    dataset: Annotated[
        str | None,
        typer.Option("--dataset", help="Dataset key (default: all)"),
    ] = None,
    model: Annotated[
        str | None,
        typer.Option("--model", help="Model key (default: all)"),
    ] = None,
    external_test: Annotated[
        list[str] | None,
        typer.Option(
            "--external-test",
            help=(
                "Score only these declared external test datasets. Repeat the "
                "option to select multiple sets; by default all are used."
            ),
        ),
    ] = None,
    config_path: Annotated[
        LocalPath,
        typer.Option(
            "--config_path",
            help="Runtime configuration path",
        ),
    ] = LocalPath(__file__).parent / "configs" / "master.yaml",  # noqa
    stage: Annotated[
        str | None,
        typer.Option(
            "--stage",
            help=(
                "Run one stage of a k-fold pair split over several jobs: "
                "search or train (with --stage-fold) or score. See "
                "sepia.runner.StagedRun."
            ),
        ),
    ] = None,
    stage_fold: Annotated[
        int | None,
        typer.Option("--stage-fold", help="The fold a search/train stage runs"),
    ] = None,
    stage_dir: Annotated[
        str | None,
        typer.Option(
            "--stage-dir",
            help="Where the stages of one split run hand over their state",
        ),
    ] = None,
    device: Annotated[
        str | None,
        typer.Option(
            "--device",
            envvar=DEVICE_ENV,
            help=(
                "Run on this device (cpu, mps or cuda) instead of the one "
                "each model config names, with pinned memory off on cpu "
                f"and mps. Default: ${DEVICE_ENV}, else the configs'."
            ),
        ),
    ] = None,
):
    """
    Full pipeline: generate data, extract features, run benchmark.
    """
    if device is not None:
        if device not in DEVICES:
            raise typer.BadParameter(
                f"--device {device!r}: expected one of {', '.join(DEVICES)}."
            )
        # The one channel to every merged config (`_apply_device_override`),
        # and to anything this run starts.
        os.environ[DEVICE_ENV] = device
    logger.info(
        f"Running benchmark for dataset: {dataset}, "
        f"model: {model}, config_path: {config_path}, "
        f"device: {_device_override() or 'from the model configs'}."
    )

    config = _load_leaderboard_config(config_path=config_path)  # type: ignore[arg-type]
    # Which master produced the run, and its kind: the master's own
    # `run_kind` (the ablation masters say "ablation"), else "benchmark".
    # Set on the master: every pipeline config starts from its global
    # sections, so both reach the run's provenance.
    config["config_path"] = str(config_path)
    config["external_test_selection"] = external_test
    config.setdefault("run_kind", "benchmark")
    if stage is not None or stage_fold is not None or stage_dir is not None:
        if not (dataset and model):
            raise typer.BadParameter(
                "--stage runs one pair: give --dataset and --model."
            )
        # A global section, so it reaches the run's config and provenance
        # like `run_kind` does; StagedRun validates it.
        config["staged_run"] = {
            "stage": stage,
            "fold": stage_fold,
            "stage_dir": stage_dir,
        }
        StagedRun.from_config(config["staged_run"])
    dataset_keys = [dataset] if dataset else _default_dataset_keys()
    model_keys = [model] if model else list(MODELS.keys())

    if external_test is not None:
        declared_config = {**config, "external_test_selection": None}
        available = {
            key
            for dk in dataset_keys
            for key in _get_external_test_keys(dk, declared_config)
        }
        unknown = set(external_test) - available
        if unknown:
            raise typer.BadParameter(
                "--external-test values must be declared by the selected "
                f"primary dataset(s); unknown: {', '.join(sorted(unknown))}"
            )

    logger.info("1. ----------------Generating datasets----------------")

    # External test sets included. Each dataset's split manifests are
    # checked first: nothing below has read them yet.
    generated: set[str] = set()
    for dk in dataset_keys:
        config_dataset = _build_dataset_config(dataset_key=dk, config=config)
        _refuse_lfs_pointer_manifests(dk, config_dataset)
        DATASETS[dk]["generate_fn"](config=config_dataset)  # type: ignore
        generated.add(dk)

        for ext_test_key in _get_external_test_keys(
            dataset_key=dk, config=config
        ):
            if ext_test_key not in DATASETS or ext_test_key in generated:
                continue
            logger.info(f"Generating external test dataset: {ext_test_key}.")
            ext_config = _build_dataset_config(
                dataset_key=ext_test_key, config=config
            )
            _refuse_lfs_pointer_manifests(ext_test_key, ext_config)
            DATASETS[ext_test_key]["generate_fn"](config=ext_config)  # type: ignore
            generated.add(ext_test_key)

    logger.info("2. ----------------Extracting features----------------")

    for mk in model_keys:
        for dk in dataset_keys:
            _extract_features(
                dataset_key=dk,
                model_key=mk,
                config=config,
            )

    logger.info("3. ----------------Running benchmark----------------")

    for mk in model_keys:
        for dk in dataset_keys:
            _run_benchmark(
                dataset_key=dk,
                model_key=mk,
                config=config,
            )

    logger.info("Benchmark finished.")


if __name__ == "__main__":
    # DataLoader workers share tensors through file descriptors; at the
    # common 1024 soft limit a worker fails and training hangs.
    _, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    with contextlib.suppress(ValueError):  # macOS: an unlimited hard limit
        resource.setrlimit(resource.RLIMIT_NOFILE, (hard, hard))
    typer.run(benchmark)
