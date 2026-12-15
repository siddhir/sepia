import json
from abc import ABC, abstractmethod
from typing import Any

from sepia.datasets.protocols import SplittableDataset
from sepia.splits import Split
from sepia.utils import Path


class SplitProvider(ABC):
    """Provide named train/validation/test assignments to the runner."""

    @abstractmethod
    def get_splits(self) -> dict[str, Split]:
        """Return a mapping from partition name to sample IDs."""
        raise NotImplementedError


class FoldProvider(ABC):
    """Provide per-fold assignments and optional splits shared across folds."""

    @abstractmethod
    def get_folds(self) -> list[dict[str, Split]]:
        """Return one mapping of partition names to sample IDs per fold."""
        raise NotImplementedError

    def get_fixed_splits(self) -> dict[str, Split] | None:
        """Return shared fixed splits, such as a held-out test set; default None."""
        return None


class DatasetSplitProvider(SplitProvider):
    """Delegate split assignments to the supplied `SplittableDataset`."""

    def __init__(self, dataset: SplittableDataset):
        self.dataset = dataset

    def get_splits(self) -> dict[str, Split]:
        """Return the dataset's mapping of partition names to sample IDs."""
        return self.dataset.get_splits()


class JsonProviderBase:
    """Read a JSON manifest and follow `key_path` to the requested value.

    For example, `["splits"]` selects a split mapping and
    `["k_folds", "folds"]` selects a fold list.
    """

    def __init__(self, path: Path, key_path: list[str]) -> None:
        self.path = path
        self.key_path = key_path

    def load(self) -> Any:
        """Return the value at `key_path`, raising KeyError for a missing key."""
        with open(self.path) as f:  # type: ignore[call-overload]
            manifest = json.load(f)

        result = manifest
        for key in self.key_path:
            if not isinstance(result, dict) or key not in result:
                available = (
                    list(result.keys()) if isinstance(result, dict) else "N/A"
                )
                raise KeyError(f"Key '{key}' not found. Available: {available}")
            result = result[key]
        return result


class JsonSplitProvider(JsonProviderBase, SplitProvider):
    """Read a split mapping from JSON; `key_path` defaults to `["splits"]`."""

    def __init__(self, path: Path, key_path: list[str] | None = None) -> None:
        super().__init__(path, key_path if key_path is not None else ["splits"])

    def get_splits(self) -> dict[str, Split]:
        """Return the manifest's mapping of partition names to sample IDs."""
        return self.load()


class AllSamplesTestProvider(SplitProvider):
    """Expose every dataset sample as an external test set, without train/val splits.

    `BuildContext` injects the dataset; its `list_samples()` entries supply
    the sample IDs.
    """

    def __init__(self, dataset) -> None:
        self._dataset = dataset

    def get_splits(self) -> dict[str, Split]:
        samples = self._dataset.list_samples()
        return {"test": [s["sample_id"] for s in samples]}


class JsonFoldProvider(JsonProviderBase, FoldProvider):
    """Read a fold list from JSON; `key_path` defaults to `["k_folds", "folds"]`."""

    def __init__(self, path: Path, key_path: list[str] | None = None) -> None:
        super().__init__(
            path, key_path if key_path is not None else ["k_folds", "folds"]
        )

    def get_folds(self) -> list[dict[str, Split]]:
        """Return the manifest's list of split dictionaries, one per fold."""
        return self.load()

    def get_fixed_splits(self) -> dict[str, Split] | None:
        """Return the manifest's top-level `fixed_splits`, or None when absent."""
        with open(self.path) as f:  # type: ignore[call-overload]
            manifest = json.load(f)
        return manifest.get("fixed_splits")
