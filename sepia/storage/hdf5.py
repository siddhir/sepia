import os

os.environ["HDF5_USE_FILE_LOCKING"] = "FALSE"

from datetime import datetime
from typing import Any

import h5py
import numpy as np

import sepia
from sepia.storage.base import FeaturesStorage
from sepia.utils import Path


class HDF5FeaturesStorage(FeaturesStorage):
    """Store feature arrays at `features/<sample_id>` in an HDF5 file.

    Arrays may be `(D,)` or `(N, D)`. Dataset attributes hold sample metadata;
    file attributes hold global metadata. IDs containing `/` create nested
    groups and are listed as full relative dataset paths.
    """

    def __init__(
        self,
        path: Path | str,
        mode: str = "a",  # 'a' = append/create, 'r' = read-only
        compression: str = "gzip",
        compression_opts: int = 4,
    ):
        self.path = Path(path)
        self.mode = mode
        self.compression = compression
        self.compression_opts = compression_opts
        self._reader: h5py.File | None = None
        self._reader_pid: int | None = None

        if not self.path.exists() and mode == "a":
            self._initialize_file()

    def _open_reader(self) -> "h5py.File":
        """Reuse a read-only SWMR handle, reopening it after a fork or close."""
        current_pid = os.getpid()

        if (
            self._reader is None
            or not self._reader.id.valid
            or self._reader_pid != current_pid
        ):
            if self._reader is not None:
                try:
                    self._reader.close()
                except Exception:
                    pass

            self._reader = h5py.File(
                self.path,
                "r",
                libver="latest",
                swmr=True,
            )
            self._reader_pid = current_pid

        return self._reader

    def close(self):
        """Close the persistent reader if open."""
        if self._reader is not None and self._reader.id.valid:
            self._reader.close()
        self._reader = None
        self._reader_pid = None

    def __del__(self):
        self.close()

    def __getstate__(self) -> dict:
        # Spawn workers cannot pickle or share an open h5py handle.
        # Preserve the storage settings; reopen the reader on first use.
        state = self.__dict__.copy()
        state["_reader"] = None
        state["_reader_pid"] = None
        return state

    def _initialize_file(self):
        with h5py.File(self.path, "w") as f:
            f.create_group("features")
            f.attrs["created_at"] = datetime.now().isoformat()
            f.attrs["format_version"] = sepia.__version__

    def save_batch(
        self,
        sample_ids: list[str],
        features_list: list[np.ndarray],
    ):
        """Replace one dataset per sample ID with its feature array.

        Reject unequal counts and non-finite arrays before writing anything.
        Close the persistent reader before opening the file for writing.
        """
        if len(sample_ids) != len(features_list):
            raise ValueError(
                f"sample_ids length ({len(sample_ids)}) must match "
                f"features list ({len(features_list)})."
            )
        _raise_on_non_finite(sample_ids, features_list)

        self.close()  # release reader before opening for write
        with h5py.File(self.path, "a") as f:
            for i, sample_id in enumerate(sample_ids):
                dataset_path = f"features/{sample_id}"

                if dataset_path in f:
                    del f[dataset_path]

                f.create_dataset(
                    dataset_path,
                    data=features_list[i],
                    compression=self.compression,
                    compression_opts=self.compression_opts,
                )

    def load_batch(self, sample_ids: list[str]) -> dict[str, np.ndarray]:
        """Return requested arrays by ID; raise KeyError for a missing sample."""
        features_dict = {}
        f = self._open_reader()
        for sample_id in sample_ids:
            dataset_path = f"features/{sample_id}"
            if dataset_path in f:
                features_dict[sample_id] = f[dataset_path][:]
            else:
                raise KeyError(f"Sample {sample_id} not found in {self.path}.")
        return features_dict

    def list_samples(self) -> list[str]:
        """Return dataset paths relative to `features`, including nested sample IDs."""
        f = self._open_reader()
        if "features" not in f:
            return []
        return _dataset_paths(f["features"])

    def exists(self, sample_id: str) -> bool:
        """Return whether `features/<sample_id>` exists in the file."""
        f = self._open_reader()
        return f"features/{sample_id}" in f

    def load_features(self, sample_id: str) -> dict[str, Any]:
        """Return `features` and dataset-attribute `metadata`, or raise KeyError."""
        f = self._open_reader()
        dataset_path = f"features/{sample_id}"
        if dataset_path not in f:
            raise KeyError(f"Sample {sample_id} not found in {self.path}.")
        dataset = f[dataset_path]
        return {"features": dataset[:], "metadata": dict(dataset.attrs)}

    def get_metadata(self) -> dict:
        """Return global metadata from the file attributes."""
        return dict(self._open_reader().attrs)

    def set_metadata(self, metadata: dict):
        """Update global file attributes after closing the persistent reader."""
        self.close()  # release reader before opening for write
        with h5py.File(self.path, "a") as f:
            for key, value in metadata.items():
                f.attrs[key] = value

    def clear(self):
        """Recreate the file with an empty features group and fresh attributes.

        Deleting individual HDF5 datasets would not reclaim their disk space.
        """
        self.close()  # release reader before truncating
        self._initialize_file()

    def get_statistics(self) -> dict:
        """Return `nb_samples`, first-array `feature_shape`, `file_size_mb` and `path`.

        Size is measured in MiB; an empty store has shape `()`.
        """
        f = self._open_reader()
        sample_ids = self.list_samples()
        nb_samples = len(sample_ids)

        if nb_samples > 0:
            feature_shape = f[f"features/{sample_ids[0]}"].shape
        else:
            feature_shape = ()

        file_size = self.path.stat().st_size / (1024**2)

        return {
            "nb_samples": nb_samples,
            "feature_shape": feature_shape,
            "file_size_mb": file_size,
            "path": str(self.path),
        }


def _raise_on_non_finite(
    sample_ids: list[str], features_list: list[np.ndarray]
) -> None:
    """Reject NaN or infinite floating/complex arrays before they enter the cache.

    Extraction uses CUDA float16 autocast (`autocast_dtype` in
    leaderboard/models/backbone.py). An overflow would otherwise affect
    every training run that reuses these features.
    """
    bad = [
        str(sample_id)
        for sample_id, features in zip(sample_ids, features_list, strict=True)
        if np.asarray(features).dtype.kind in "fc"
        and not np.isfinite(features).all()
    ]
    if bad:
        shown = ", ".join(bad[:20]) + (" ..." if len(bad) > 20 else "")
        raise ValueError(
            f"Refusing to cache non-finite features for {len(bad)} "
            f"sample(s): {shown}. Under float16 autocast this usually means "
            "an activation overflowed."
        )


def _dataset_paths(group) -> list[str]:
    """Return all dataset paths relative to `group`.

    Sample IDs containing `/` are nested HDF5 paths, not top-level keys.
    This includes `mihic` and `her2_ihc_40x`.
    """
    paths: list[str] = []
    group.visititems(
        lambda name, obj: (
            paths.append(name) if isinstance(obj, h5py.Dataset) else None
        )
    )
    return paths
