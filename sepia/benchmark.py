"""Model-agnostic pipeline orchestration: builds and runs the offline/online
benchmark from a config dict via `BuildContext`, with no model-loading or
HuggingFace-specific logic (that belongs to `leaderboard.benchmark`).
"""

from torch import nn

from sepia.datasets.benchmark import CrossDatasetBenchmarkDataset
from sepia.logging import (
    BenchmarkLogger,
    capture_features_file,
    capture_split_identity,
)
from sepia.model.base import BaseModel
from sepia.runner import DataloaderConfig, OptimizerConfig, Runner, StagedRun
from sepia.splits.provider import FoldProvider, SplitProvider
from sepia.tasks.base import BaseTask
from sepia.utils import BuildContext, Path


def build_dataset(
    context: BuildContext,
    features_path: Path | None = None,
    load_features: bool = True,
):
    """Build `context.config`'s dataset objects into `context`.

    In order: `dataset`; `storage` when `features_path` is given and the
    config has it; `dataset_features` over the two when `load_features` and
    the config has it (it needs `storage`, so `features_path`); then
    `dataset_benchmark` over the features dataset or else the raw one, from
    `splits_provider`'s splits, `folds_provider`'s folds and fixed splits,
    or neither. The providers are offered the raw `dataset`, never the
    features dataset. `load_features=False` keeps the benchmark on the raw
    dataset while still building `storage`. Returns None: read the objects
    back with `context.get`.
    """
    dataset = context.build("dataset")
    config = context.config

    if features_path and "storage" in config:
        # A storage that serves another cache's rows reads them by sample.
        context.build(
            "storage",
            path=features_path,
            dataset=dataset,
            config_model=config,
        )

    if load_features and "dataset_features" in config:
        benchmark_input = context.build(
            "dataset_features", dataset=dataset, storage=context.get("storage")
        )

    else:
        benchmark_input = dataset

    if "splits_provider" in config:
        splits_provider: SplitProvider = context.build(
            "splits_provider",
            dataset=dataset,
        )
        # JsonSplitProvider ignores dataset (filtered by BuildContext);
        # DatasetSplitProvider receives it.
        splits = splits_provider.get_splits()
        context.build(
            "dataset_benchmark", dataset=benchmark_input, splits=splits
        )

    elif "folds_provider" in config:
        folds_provider: FoldProvider = context.build(
            "folds_provider",
            dataset=dataset,
        )
        folds = folds_provider.get_folds()
        fixed_splits = folds_provider.get_fixed_splits()
        context.build(
            "dataset_benchmark",
            dataset=benchmark_input,
            folds=folds,
            splits=fixed_splits,
        )

    else:
        context.build("dataset_benchmark", dataset=benchmark_input)


def run_benchmark(
    config: dict,
    output_dir: Path,
    features_path: Path | None = None,
    backbone: nn.Module | None = None,
    external_test_configs: dict[str, dict] | None = None,
    external_test_features_paths: dict[str, Path] | None = None,
):
    """Build the benchmark pipeline from a fully merged config and run it.

    Offline when the config has `dataset_features`: the head trains on the
    features stored at `features_path`, extracted beforehand by the caller,
    and `backbone` must be None. Online otherwise: `backbone`, instantiated
    by the caller, is injected into the config's `model` (`OnlineModel`)
    and runs on the raw tiles, and `features_path` must be None. Either
    mismatch raises `ValueError`. Loading weights is the caller's job
    (`leaderboard/benchmark.py`).

    Objects are built through `BuildContext`: once per key, with the
    runtime objects passed only to the constructors that declare them.
    Results go to the config's `benchmark_logger` under `output_dir`.

    `external_test_configs` maps a short name to a dataset-only config
    (the keys `build_dataset` reads; any other key is ignored). The head
    trained on the primary dataset is scored, in the same run, on each
    one's `test` split as `test_<name>`: all its samples when it uses
    `AllSamplesTestProvider`, as intended. `external_test_features_paths`
    gives each one's features file, required when its config has
    `dataset_features`. The external configs are recorded in provenance.
    """
    is_offline = "dataset_features" in config
    if is_offline and features_path is None:
        raise ValueError(
            "features_path must be provided for the offline pipeline "
            "(config contains 'dataset_features')."
        )
    if is_offline and backbone is not None:
        raise ValueError(
            "backbone must be None for the offline pipeline "
            "(config contains 'dataset_features')."
        )

    if not is_offline and features_path is not None:
        raise ValueError(
            "features_path must be None for the online pipeline "
            "(config does not contain 'dataset_features'). "
            "Pre-extracted features are not used when the backbone runs online."
        )
    if not is_offline and backbone is None:
        raise ValueError(
            "backbone must be provided for the online pipeline "
            "(config does not contain 'dataset_features'). "
        )

    config = config.copy()
    ctx = BuildContext(config)

    dataloader_config: DataloaderConfig = ctx.build("dataloader")
    optimizer_config: OptimizerConfig = ctx.build("optimizer")
    scheduler_config = ctx.build("scheduler") if "scheduler" in config else None
    runner_config = ctx.build("runner")

    build_dataset(context=ctx, features_path=features_path)
    # How each features file this run reads was extracted, read back off its
    # own stamp. Online runs read none.
    features_files: dict = {}
    if features_path is not None and "storage" in config:
        features_files["primary"] = capture_features_file(
            ctx.get("storage"), features_path
        )

    dataset_benchmark = ctx.get("dataset_benchmark")
    if external_test_configs:
        features_paths = external_test_features_paths or {}
        test_datasets = {}
        for key, ext_config in external_test_configs.items():
            ext_ctx = BuildContext(ext_config)
            build_dataset(
                context=ext_ctx, features_path=features_paths.get(key)
            )
            test_datasets[key] = ext_ctx.get("dataset_benchmark")
            if features_paths.get(key) is not None and "storage" in ext_config:
                features_files.setdefault("external", {})[key] = (
                    capture_features_file(
                        ext_ctx.get("storage"), features_paths[key]
                    )
                )
        dataset_benchmark = CrossDatasetBenchmarkDataset(
            train_val_dataset=dataset_benchmark,
            test_datasets=test_datasets,
        )

    task: BaseTask = ctx.build("task", head_config=config["head"])
    model: BaseModel = ctx.build("model", task=task, backbone=backbone)
    # The external test sets' resolved configs ride in provenance next to
    # the primary's, so the read resolution and split provider each
    # external number was produced under can be read back from the
    # result. Copied, not mutated: `config` is `ctx`'s own dict.
    provenance_config = (
        {**config, "external_test_configs": external_test_configs}
        if external_test_configs
        else config
    )
    benchmark_logger: BenchmarkLogger = ctx.build(
        "benchmark_logger", output_dir=output_dir, config=provenance_config
    )
    # What the run read, which only the built datasets know: the sample ids
    # of every split it trains, selects and scores on, and the features
    # files' fingerprints.
    benchmark_logger.add_provenance(
        split_identity=capture_split_identity(
            dataset_benchmark, external_test_configs
        ),
        features_files=features_files or None,
    )

    hp_search_config = (
        ctx.build("hp_search") if config.get("hp_search") is not None else None
    )

    runner = Runner(
        dataset=dataset_benchmark,
        task=task,
        model=model,
        logger=benchmark_logger,
        dataloader_config=dataloader_config,
        optimizer_config=optimizer_config,
        scheduler_config=scheduler_config,
        runner_config=runner_config,
        hp_search_config=hp_search_config,
        # One stage of a k-fold run split over several jobs, when the
        # master names one (`leaderboard/benchmark.py --stage`).
        staged=StagedRun.from_config(config.get("staged_run")),
    )

    runner.run()
