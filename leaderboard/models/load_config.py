from torch.utils.data import DataLoader, Dataset

from sepia.benchmark import build_dataset
from sepia.datasets.benchmark import BenchmarkBaseDataset
from sepia.storage.hdf5 import FeaturesStorage
from sepia.utils import BuildContext, Path, clamp_num_workers


def load_config(
    features_path: Path,
    config_model: dict,
) -> tuple[DataLoader, FeaturesStorage]:
    """
    Build the extraction inputs from `config_model`: an unshuffled
    DataLoader over the benchmark's active dataset (iterated in image mode;
    slide mode reads only its `.dataset`) and the features storage at
    `features_path`, whose parent directory is created.
    """
    features_path.parent.mkdir(parents=True, exist_ok=True)
    ctx = BuildContext(config_model)

    build_dataset(context=ctx, features_path=features_path, load_features=False)

    storage: FeaturesStorage = ctx.get("storage")

    dataset_benchmark: BenchmarkBaseDataset = ctx.get("dataset_benchmark")
    dataset = dataset_benchmark.active_dataset
    assert isinstance(dataset, Dataset)

    config_extract = config_model["extract"]
    # Same clamp as the training loader: every model client config asks for
    # 16 workers, which oversubscribes a process allowed fewer cores.
    num_workers = clamp_num_workers(
        config_extract["num_workers"], label="extraction dataloader"
    )
    dataloader = DataLoader(
        dataset,
        batch_size=config_extract["batch_size"],
        shuffle=False,
        num_workers=num_workers,
        pin_memory=config_extract.get("pin_memory", True),
        persistent_workers=num_workers > 0,
    )
    return dataloader, storage
