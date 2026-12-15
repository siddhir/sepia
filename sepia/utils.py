"""
Config plumbing shared by the package: the YAML loader and its `!path` and
`!output` tags, OUTPUT_DIR resolution and the two results trees
(`run_outputs_dir`, `committed_results_dir`), the config-to-object builders,
the config merge, and small run helpers.

The whole file is hashed into the feature-cache fingerprint
(`extraction_code_digest` in `leaderboard/models/extract_features.py`), for
`filter_config_parameters`, `GenericBuilder` and `BuildContext`, which turn
the configs into the transforms and the dataset: a token change anywhere in
it refuses the caches extracted before it; comments and docstrings do not.
"""

import hashlib
import importlib
import inspect
import os
from collections.abc import Iterable
from pathlib import Path  # Re-exported: the package imports `Path` from here.
from typing import Any, Generic, TypeVar

import torch
import yaml
from loguru import logger

T = TypeVar("T")


def path_constructor(loader: yaml.BaseLoader, node: yaml.ScalarNode) -> Path:
    """
    YAML `!path`: the value resolved against the directory of the YAML file
    being loaded, so a config's paths do not depend on the working directory.

    `loader.name` is taken as that file's path, which holds when the loader
    reads an open file.
    """
    value = loader.construct_scalar(node)
    base_dir = Path(loader.name).parent
    return (base_dir / value).resolve()


#: The checkout this `sepia` package was imported from. `scripts/setup_repo.py`
#: anchors `.env` and `data/in/` the same way, from its own file.
REPO_ROOT = Path(__file__).resolve().parents[1]


def anchor_output_dir(
    value: str | os.PathLike[str], repo_root: Path = REPO_ROOT
) -> Path:
    """An OUTPUT_DIR value as a path: `~` expanded, and a relative one taken
    relative to `repo_root`, never the working directory, so a relative
    OUTPUT_DIR names one tree whatever directory a command starts from.
    """
    # `Path / absolute` is the absolute path, so only a relative one moves.
    return Path(repo_root) / Path(value).expanduser()


def resolve_output_dir(repo_root: Path = REPO_ROOT) -> Path:
    """Return OUTPUT_DIR, the root of the datasets, features/ and run outputs.

    The one rule, for every reader: OUTPUT_DIR exported in the process
    environment, else the one in `repo_root/.env`, else
    `<repo_root>/data/out`; a value goes through `anchor_output_dir`. The
    readers are `!output` (the dataset configs' `data_dir`), `make setup`'s
    downloads, `leaderboard/benchmark.py` (`features/` and `results/`, the
    run outputs), `docs/leaderboard/build_data.py --include-live-results` and
    the setup smoke test, so the three trees always sit side by side under
    one root:

        <OUTPUT_DIR>/datasets/<name>/
        <OUTPUT_DIR>/features/<dataset>/<model>/<extract_mode>/features.h5
        <OUTPUT_DIR>/results/<dataset>/<model>/[<extract_mode>/]<experiment_name>/<timestamp>/

    An exported value comes first because `leaderboard/benchmark.py`'s
    `load_dotenv()` exports `.env`'s without overriding the shell's; an
    empty value counts as unset.

    The committed results never follow OUTPUT_DIR: they stay in
    `committed_results_dir()`, inside the checkout.
    """
    exported = os.environ.get("OUTPUT_DIR")
    if exported:
        return anchor_output_dir(exported, repo_root)
    from dotenv import dotenv_values

    env_path = Path(repo_root) / ".env"
    values = dotenv_values(env_path) if env_path.exists() else {}
    configured = values.get("OUTPUT_DIR")
    if not configured:
        return Path(repo_root) / "data" / "out"
    return anchor_output_dir(configured, repo_root)


def run_outputs_dir(repo_root: Path = REPO_ROOT) -> Path:
    """`<OUTPUT_DIR>/results`: where `leaderboard/benchmark.py` writes every
    run, one new directory each,
    `<dataset>/<model>/[<extract_mode>/]<experiment_name>/<timestamp>/`
    (`docs/results_format.md`, "Run output"). Regenerated, never committed:
    `data/out/.gitignore` ignores these directories when OUTPUT_DIR is the
    default `data/out`.
    """
    return resolve_output_dir(repo_root) / "results"


def committed_results_dir(repo_root: Path = REPO_ROOT) -> Path:
    """`<repo_root>/data/out/results`: the maintainers' committed results,
    one `<dataset>/<model>/final_results.json` per pair with its training
    curves, and the bootstrap reports under `statistics/`
    (`docs/results_format.md`, "Committed result").

    Tracked by git and read by `make page` and `make bootstrap`. Fixed
    inside the checkout whatever OUTPUT_DIR says: they are small, and every
    clone builds the same page from them. When OUTPUT_DIR is the default,
    the run outputs share this tree, in subdirectories of each pair's
    directory that git ignores (`data/out/.gitignore`); the readers tell
    them apart by depth (`leaderboard.ranking.select_final_results` skips
    the committed `<dataset>/<model>/final_results.json`).
    """
    return Path(repo_root) / "data" / "out" / "results"


def output_constructor(loader: yaml.BaseLoader, node: yaml.ScalarNode) -> Path:
    """
    YAML `!output`: the value resolved against `resolve_output_dir()`, where
    `make setup` put the datasets; an absolute value is a `ConstructorError`.

    Client configs name their `data_dir` this way: the
    tracked value is the same on every machine, and the merged config, the
    run record and the provenance carry the resolved absolute path, as with
    `!path`.
    """
    value = loader.construct_scalar(node)
    if Path(value).is_absolute():
        raise yaml.constructor.ConstructorError(
            None,
            None,
            f"!output takes a path relative to OUTPUT_DIR, got {value!r}",
            node.start_mark,
        )
    # The module global, read at call time (tests repoint it).
    return resolve_output_dir(REPO_ROOT) / value


class CustomLoader(yaml.SafeLoader):
    """
    `yaml.SafeLoader` with the `!path` and `!output` tags.

    .. code-block:: yaml

        storage:
          path: !path ../../data/out/features.h5
        dataset:
          data_dir: !output datasets/mihic
    """


CustomLoader.add_constructor("!path", path_constructor)
CustomLoader.add_constructor("!output", output_constructor)


def usable_cpu_count() -> int:
    """Cores this process may actually run on, not the machine's total.

    A job scheduler or container can confine a process to a few cores by
    CPU affinity, so `os.cpu_count()` reports the whole machine (e.g. 64)
    while the process may only have 8. Falls back to `os.cpu_count()` where
    affinity isn't exposed (macOS).
    """
    try:
        # Linux only; the except is the macOS path. mypy on macOS sees no
        # such attribute, and on Linux the ignore is unused, hence both codes.
        return max(1, len(os.sched_getaffinity(0)))  # type: ignore[attr-defined,unused-ignore]
    except AttributeError:
        return max(1, os.cpu_count() or 1)


def clamp_num_workers(requested: int, label: str = "dataloader") -> int:
    """Cap DataLoader workers at the cores actually available; never raises
    the count, and logs a change at INFO.

    The model client configs ask for 16 workers, which oversubscribes an
    8-core allocation, and a dataset config cannot lower it because
    `_build_pipeline_config` (`leaderboard/benchmark.py`) merges the model
    config last, so a per-dataset value is silently overridden. Clamping
    here holds for every config combination.
    """
    usable = usable_cpu_count()
    if requested <= usable:
        return requested
    logger.info(
        f"{label}: num_workers {requested} -> {usable} "
        f"(only {usable} core(s) available to this process)"
    )
    return usable


def move_to_device(batch: dict, device: str) -> dict:
    """A new dict: every tensor of `batch` moved to `device`, other values
    as they are.
    """
    return {
        k: v.to(device) if isinstance(v, torch.Tensor) else v
        for k, v in batch.items()
    }


def sample_digest(sample_ids: Iterable[str] | None) -> dict | None:
    """
    `{"n": <count>, "sha256": <hex digest of the newline-joined sorted ids>}`,
    the ids taken as `str`; None when `sample_ids` is None.

    Order-free, so a split or a cache that holds the same samples in another
    order digests the same. Shared by the feature-cache fingerprint
    (`leaderboard.models.extract_features.pipeline_fingerprint`) and the
    run's split identity (`sepia.logging.capture_split_identity`), so the two
    digests of one sample set are comparable.
    """
    if sample_ids is None:
        return None
    ids = sorted(str(sample_id) for sample_id in sample_ids)
    return {
        "n": len(ids),
        "sha256": hashlib.sha256("\n".join(ids).encode()).hexdigest(),
    }


def filter_config_parameters(
    config: dict, class_type: type, warn_unknown: str | None = None
) -> dict:
    """
    The entries of `config` that `class_type.__init__` declares, as a new
    dict; all of them when it takes `**kwargs`.

    `warn_unknown` labels a WARNING naming every dropped key. Pass it where
    `config` came from YAML, where a dropped key is a typo or a stale key:
    `BuildContext.build` does, with the config section's name. Leave it None
    where dropping is the mechanism: `BuildContext.build`'s code-supplied
    `overrides`, and each task's `build_head`, which hands its whole
    `head_config` to a head that declares only part of it (`in_features` and
    `nb_classes` are the head's; `layer_indices` and `encoder_channels` are
    read by `leaderboard.models.backbone.DenseEncoder` for the
    `ViTAdapter`).
    """
    cfg = config.copy()

    sig = inspect.signature(class_type.__init__)  # type: ignore
    accepted = set(sig.parameters) - {"self"}
    has_var_kw = any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
    )

    if not has_var_kw:
        cfg = {k: v for k, v in cfg.items() if k in accepted}

    # Without the warning a dropped key leaves no trace, and a mistyped
    # ablation flag gives a confident null result instead of an error.
    if warn_unknown is not None:
        dropped = sorted(set(config) - set(cfg))
        if dropped:
            logger.warning(
                f"config '{warn_unknown}': {class_type.__name__} does not "
                f"declare {dropped} -- silently ignored. Remove the key(s), "
                "or check the spelling if you meant them to take effect."
            )

    return cfg


class GenericBuilder(Generic[T]):
    """
    Builds objects from config dicts: `type` names the class, `source` the
    module to import it from, and every other key is a constructor argument.

    Without `source` the class is looked up in `custom_sources`, in order.
    Nested values are built first, each by a fresh `GenericBuilder()` that
    has no sources, so a nested config needs its own `source`. No key is
    filtered: an argument the constructor does not declare raises
    `TypeError` (the filtering is `BuildContext.build`'s, top level only).
    """

    def __init__(self, custom_sources: list | None = None):
        self.sources = []
        if custom_sources:
            self.sources.extend(custom_sources)

    def get_class(self, class_type: str, source: str | None = None) -> type[T]:
        """
        The class `class_type`, imported from the module `source` when given,
        else from the first of `self.sources` that has it; `ValueError` when
        none does.
        """
        if source:
            module = importlib.import_module(source)
            return getattr(module, class_type)

        for src in self.sources:
            if hasattr(src, class_type):
                return getattr(src, class_type)

        raise ValueError(
            f"Class '{class_type}' not found. "
            f"Available sources: {[s.__name__ for s in self.sources]}."
        )

    def build(self, config: Any) -> T:
        """
        The instance `config` describes, without mutating `config`.

        A list is built element by element. Anything that is not a dict with
        a `type` key, a plain dict included, is returned as it is, its values
        unbuilt.
        """
        if isinstance(config, list):
            return [GenericBuilder().build(v) for v in config]  # type: ignore

        if not isinstance(config, dict) or "type" not in config:
            return config  # type: ignore

        config = config.copy()
        class_type = config.pop("type")
        source = config.pop("source", None)

        for k, v in config.items():
            value = GenericBuilder().build(v)  # type: ignore
            config[k] = value

        cls = self.get_class(class_type, source)
        return cls(**config)


class BuildContext:
    """
    Builds the top-level keys of a merged config, each once, in the order
    the caller asks for them.

    `build(key, **overrides)` injects instances built earlier (the dataset
    into its split provider, the task into the model). An override reaches
    the constructor only if the class declares it, so one call site serves
    the classes that take it and those that do not, and an injected
    instance is never rebuilt from its config. A key is built at most once:
    later calls return the cached instance and ignore their overrides, so
    the caller builds a key after everything it takes.

    >>> ctx = BuildContext(config)
    >>> dataset = ctx.build("dataset")
    >>> # JsonSplitProvider(path, key_path): the dataset override is dropped
    >>> # DatasetSplitProvider(dataset): the dataset override is passed
    >>> provider = ctx.build("splits_provider", dataset=dataset)
    """

    def __init__(self, config: dict):
        self.config = config
        self._cache: dict[str, Any] = {}

    def build(self, key: str, **overrides) -> Any:
        """
        Build `config[key]`, or return the instance built for it before.

        The YAML entries the class does not declare are dropped with a
        warning naming `key`; undeclared `overrides` are dropped silently.
        Overrides win over YAML entries, then every value, overrides
        included, goes through `GenericBuilder.build`.
        """
        if key in self._cache:
            return self._cache[key]

        cfg = self.config[key].copy()
        class_type = cfg.pop("type")
        source = cfg.pop("source", None)
        cls: Any = GenericBuilder().get_class(class_type, source)

        # A dropped YAML key is a typo or a stale key, so it warns; dropping
        # an undeclared override is the injection mechanism, so it does not.
        cfg = filter_config_parameters(
            config=cfg, class_type=cls, warn_unknown=key
        )
        overrides = filter_config_parameters(config=overrides, class_type=cls)

        cfg.update(overrides)

        for k, v in cfg.items():
            cfg[k] = GenericBuilder().build(v)

        instance = cls(**cfg)
        self._cache[key] = instance
        return instance

    def get(self, key: str) -> Any:
        """The instance `build(key)` returned; `KeyError` before that."""
        return self._cache[key]


def deep_merge_replacing_lists(base: dict, override: dict) -> dict:
    """
    `override` merged into `base`: dicts merge recursively, everything else,
    lists included, is replaced. Neither input is mutated; values that are
    not merged are shared with the inputs, not copied.

    Replacement is what `configs:` lists, transform pipelines and
    `layer_indices` want, and `leaderboard/configs/build_master_fake.py`
    relies on it (it appends a layer to a `configs` list so the layer
    wins). The cost is invisible at the call site: in the stack
    `master.yaml` -> `_1_reference` -> `_2_client` -> `_3_override`, a layer
    that adds one entry to a `model_transform.transforms` list restates the
    whole list, and a slightly wrong restatement is still a valid config.
    `filter_config_parameters(..., warn_unknown=...)` catches a mis-restated
    key; nothing catches a mis-restated list.
    """
    result = base.copy()
    for key, value in override.items():
        if (
            key in result
            and isinstance(result[key], dict)
            and isinstance(value, dict)
        ):
            result[key] = deep_merge_replacing_lists(result[key], value)
        else:
            result[key] = value
    return result
