from torch.utils.data import Dataset

from sepia.datasets.base import BaseDataset
from sepia.datasets.protocols import DatasetView
from sepia.storage.base import FeaturesStorage
from sepia.transforms.base import TaskTransform, Transform


class FeaturesDataset(Dataset):
    """
    A `BaseDataset` whose samples carry stored features instead of pixels.

    Metadata, ids and the transform setters delegate to the wrapped
    dataset. `__getitem__` reads the sample's features from `storage` and
    applies the wrapped dataset's data transform and final transform; it
    never applies the augmentation.
    """

    def __init__(self, dataset: BaseDataset, storage: FeaturesStorage):
        super().__init__()
        self.dataset = dataset
        self.storage = storage

    # TransformableDataset (`sepia.datasets.protocols`), delegated to the
    # wrapped dataset.

    def get_augmentations_transform(self) -> TaskTransform | None:
        """The wrapped dataset's augmentation (never applied here)."""
        return self.dataset.get_augmentations_transform()

    def get_final_transform(self) -> TaskTransform | None:
        """The wrapped dataset's final transform."""
        return self.dataset.get_final_transform()

    def set_initial_transform(self, initial_transform: Transform | None):
        """Install the task's structural transform on the wrapped dataset."""
        self.dataset.set_initial_transform(initial_transform)

    def suppress_model_transform(self):
        """Drop the wrapped dataset's model transform."""
        self.dataset.suppress_model_transform()

    def set_augmentations_transform(
        self, augmentations_transform: TaskTransform | None
    ):
        """Install the augmentation on the wrapped dataset."""
        self.dataset.set_augmentations_transform(augmentations_transform)

    def set_final_transform(self, final_transform: TaskTransform | None):
        """Install the deterministic image transform and label encoding."""
        self.dataset.set_final_transform(final_transform)

    # ViewableDataset (`sepia.datasets.protocols`).

    def __len__(self) -> int:
        """Number of samples."""
        return len(self.dataset)

    def __getitem__(self, idx: int) -> dict:
        """
        Sample `idx` as `BaseDataset.__getitem__` builds it, with
        `storage.load_features` in place of `load_data` and no augmentation.
        """
        info = self.dataset.get_samples_info()[idx]

        sample_id = info["sample_id"]
        features_data = self.storage.load_features(sample_id=sample_id)

        sample = {
            "sample_id": sample_id,
            "sample_index": idx,
            **features_data,
            **{k: v for k, v in info.items() if k != "sample_id"},
        }

        sample = self.dataset.apply_data_transform(sample=sample)
        if self.get_final_transform() is not None:
            sample = self.dataset.apply_final_transform(
                sample=sample, transform=self.get_final_transform()
            )

        return sample

    def get_samples_info(self) -> list[dict]:
        """Every sample's metadata, in the wrapped dataset's order."""
        return self.dataset.get_samples_info()

    def get_index_from_id(self, sample_id: str) -> int:
        """Index of `sample_id`; KeyError if absent."""
        return self.dataset.get_index_from_id(sample_id)

    def get_id_from_index(self, idx: int) -> str:
        """`sample_id` of index `idx`; IndexError out of range."""
        return self.dataset.get_id_from_index(idx)

    def view(
        self,
        indices: list[int] | None = None,
        sample_ids: list[str] | None = None,
        validate: bool = True,
    ) -> DatasetView:
        """A `FeaturesDatasetView` of the samples `BaseDataset.view` selects."""
        base_view = self.dataset.view(
            indices=indices, sample_ids=sample_ids, validate=validate
        )
        return FeaturesDatasetView(
            parent=self,
            indices=base_view.indices,
            sample_ids=base_view.sample_ids,
        )


class FeaturesDatasetView(Dataset):
    """
    A subset of a `FeaturesDataset` by parent index; an item is the
    parent's sample with `view_index`, its position in the view, added.
    """

    def __init__(
        self, parent: FeaturesDataset, indices: list[int], sample_ids: list[str]
    ):
        super().__init__()

        self.parent = parent
        self._indices = indices
        self._sample_ids = sample_ids

        self._local_to_parent = {i: idx for i, idx in enumerate(indices)}
        self._id_to_local = {sid: i for i, sid in enumerate(sample_ids)}

    @property
    def indices(self) -> list[int]:
        """Indices in the parent dataset, in view order."""
        return self._indices

    @property
    def sample_ids(self) -> list[str]:
        """Sample ids of this view, in view order."""
        return self._sample_ids

    def get_samples_info(self) -> list[dict]:
        """Metadata of this view's samples, in view order."""
        samples_info = self.parent.get_samples_info()
        return [samples_info[idx] for idx in self.indices]

    def __len__(self) -> int:
        """Number of samples in this view."""
        return len(self.indices)

    def __getitem__(self, idx: int) -> dict:
        """The parent's sample at view position `idx`, with `view_index`."""
        if idx < 0 or idx >= len(self.indices):
            raise IndexError(
                f"Index {idx} out of range for view of size {len(self)}."
            )

        parent_idx = self._local_to_parent[idx]
        sample = self.parent[parent_idx]
        sample["view_index"] = idx
        return sample
