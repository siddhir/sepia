from abc import ABC, abstractmethod
from typing import Any

import numpy as np
from loguru import logger


class FeaturesStorage(ABC):
    """Store feature arrays by sample ID, with backend-specific metadata.

    Implement batch reads/writes, sample listing and existence checks.
    Single-sample operations and basic validation have default implementations.
    """

    @abstractmethod
    def save_batch(
        self,
        sample_ids: list[str],
        features_list: list[np.ndarray],
    ):
        """Save one feature array per sample ID, typically `(n_tiles_i, feature_dim)`."""
        raise NotImplementedError

    @abstractmethod
    def load_batch(self, sample_ids: list[str]) -> dict[str, np.ndarray]:
        """Return a mapping from the requested sample IDs to their feature arrays."""
        raise NotImplementedError

    @abstractmethod
    def list_samples(self) -> list[str]:
        """Return the available sample IDs."""
        raise NotImplementedError

    @abstractmethod
    def exists(self, sample_id: str) -> bool:
        """Return whether features exist for this sample."""
        raise NotImplementedError

    def load_features(self, sample_id: str) -> dict[str, Any]:
        """Return `features` from `load_batch` and an empty `metadata` dict."""
        batch = self.load_batch([sample_id])
        return {"features": batch[sample_id], "metadata": {}}

    def get_metadata(self) -> dict:
        """Return global metadata; the default is an empty dict."""
        return {}

    def set_metadata(self, metadata: dict):
        """Store global metadata when supported; the default does nothing."""
        return

    def clear(self):
        """Remove all samples and global metadata before overwrite extraction.

        Raise when the backend cannot be emptied; stale sample IDs must not
        survive a re-extraction.
        """
        raise NotImplementedError(
            f"{type(self).__name__} does not support clear()."
        )

    def validate(self) -> bool:
        """Try loading the first listed sample; an empty store is valid.

        Return False and log the error if listing or loading fails.
        """
        try:
            samples = self.list_samples()
            if samples:
                self.load_batch([samples[0]])
            return True

        except Exception as e:
            logger.error(f"Validation failed: {e}")
            return False

    def get_statistics(self) -> dict:
        """Return the number of stored samples as `nb_samples`."""
        samples = self.list_samples()
        return {"nb_samples": len(samples)}
