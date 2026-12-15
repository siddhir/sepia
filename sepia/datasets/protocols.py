"""
The structural protocols of the dataset layer.

`BenchmarkDataset` (`ViewableDataset` plus `TransformableDataset`) is what
the benchmark datasets of `sepia.datasets.benchmark` accept, `DatasetView` is
what they serve, and `SlideDataset` is what slide-mode feature extraction
needs. They are `runtime_checkable`, so an `isinstance` check tests that
the methods exist, not their signatures.
"""

from collections.abc import Callable
from typing import Protocol, runtime_checkable

from torch.utils.data.dataset import Dataset

from sepia.splits import Split
from sepia.transforms.base import TaskTransform, Transform


@runtime_checkable
class DatasetView(Protocol):
    """A subset of a parent dataset, by parent index."""

    @property
    def indices(self) -> list[int]:
        """Indices in the parent dataset, in view order."""
        ...

    @property
    def sample_ids(self) -> list[str]:
        """Sample ids of this view, in view order."""
        ...

    def get_samples_info(self) -> list[dict]:
        """Metadata of this view's samples, in view order."""
        ...

    def __len__(self) -> int:
        """Number of samples in this view."""
        ...

    def __getitem__(self, idx: int) -> dict:
        """The sample at view position `idx`."""
        ...


@runtime_checkable
class ViewableDataset(Protocol):
    """A dataset that indexes its samples by id and serves views of them."""

    def get_samples_info(self) -> list[dict]:
        """Every sample's metadata, in index order."""
        ...

    def get_index_from_id(self, sample_id: str) -> int:
        """Index of `sample_id`."""
        ...

    def get_id_from_index(self, idx: int) -> str:
        """`sample_id` of index `idx`."""
        ...

    def view(
        self,
        indices: list[int] | None = None,
        sample_ids: list[str] | None = None,
        validate: bool = True,
    ) -> DatasetView:
        """A view over `indices` or `sample_ids` (every sample by default)."""
        ...

    def __len__(self) -> int:
        """Number of samples."""
        ...

    def __getitem__(self, idx: int) -> dict:
        """The sample at index `idx`."""
        ...


@runtime_checkable
class TransformableDataset(Protocol):
    """
    A dataset whose transforms the runner installs (see `BaseDataset`).
    """

    def get_augmentations_transform(self) -> "TaskTransform | None":
        """The augmentation for the current split, or None."""
        ...

    def get_final_transform(self) -> "TaskTransform | None":
        """The task's final transform, or None."""
        ...

    def set_initial_transform(self, initial_transform: "Transform | None"):
        """Install the task's structural transform (padding, tile selection)."""
        ...

    def suppress_model_transform(self):
        """
        Drop the model transform; the runner calls it when the task reads
        stored features (`Task.apply_model_transform` is False).
        """
        ...

    def set_augmentations_transform(
        self, augmentations_transform: "TaskTransform | None"
    ):
        """Install the train split's augmentation, or None for the others."""
        ...

    def set_final_transform(self, final_transform: "TaskTransform | None"):
        """Install the deterministic image transform and label encoding."""
        ...


@runtime_checkable
class BenchmarkDataset(ViewableDataset, TransformableDataset, Protocol):
    """
    `ViewableDataset` and `TransformableDataset`: what the runner needs of
    a dataset.
    """

    pass


@runtime_checkable
class SlideDataset(Protocol):
    """
    A dataset of slides that serves one slide's tiles as a `Dataset`.

    Slide-mode feature extraction iterates the slides one at a time and
    batches each slide's tiles through a `DataLoader` over
    `get_tile_dataset` (`sepia.features.extract.extract_slide_tile_features`,
    `sepia.datasets.slide_tile.TileDataset`).
    """

    def __len__(self) -> int:
        """Number of slides."""
        ...

    def get_id_from_index(self, idx: int) -> str:
        """`sample_id` of slide `idx`."""
        ...

    def get_tile_dataset(
        self,
        idx: int,
        transform=None,
    ) -> Dataset:
        """
        The tiles of slide `idx`: each item a dict whose `"image"` is one
        decoded tile, passed through `transform` when one is given.
        """
        ...

    def get_inference_transform(self) -> Callable:
        """The per-tile transform of extraction, image array to model input."""
        ...


@runtime_checkable
class SplittableDataset(Protocol):
    """A dataset that carries its own split assignment."""

    def get_splits(self) -> dict[str, Split]:
        """Split name (`"train"`, `"val"`, `"test"`) -> its sample ids."""
        ...
