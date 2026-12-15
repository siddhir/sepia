"""Where the CSV cohorts (HER2-IHC-40x, MIHIC) keep metadata.csv.

The benchmark's enricher puts it beside `dataset.data_dir`; a direct
generator call without `dataset.metadata_path` uses the repository fallback.
"""

from sepia.utils import Path

# Three parents from here; the cohort generators reach the same root with four.
_REPO_ROOT = Path(__file__).parent.parent.parent


def default_metadata_path(
    dataset_key: str,
    data_dir: Path | str | None = None,
    metadata_name: str = "metadata.csv",
) -> Path:
    """Resolve beside a truthy data_dir, else under data/out/datasets/<key>/."""
    if data_dir:
        return Path(data_dir) / metadata_name
    return (
        _REPO_ROOT / "data" / "out" / "datasets" / dataset_key / metadata_name
    )


def enrich_metadata_path(config: dict, dataset_key: str) -> dict:
    """Supply dataset.metadata_path before generation and dataset construction.

    A truthy metadata_path returns config itself. Otherwise the result is a
    copy of config and of its dataset mapping, the input untouched, with
    metadata_name popped from the copy and the path from default_metadata_path.
    """
    if not config.get("dataset", {}).get("metadata_path"):
        config = config.copy()
        dataset_cfg = dict(config.get("dataset", {}))
        # Dataset constructors accept metadata_path, not metadata_name.
        metadata_name = dataset_cfg.pop("metadata_name", "metadata.csv")
        dataset_cfg["metadata_path"] = str(
            default_metadata_path(
                dataset_key, dataset_cfg.get("data_dir"), metadata_name
            )
        )
        config["dataset"] = dataset_cfg
    return config
