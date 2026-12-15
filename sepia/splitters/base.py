from abc import ABC, abstractmethod


class BaseSplitter(ABC):
    """Interface for sample-ID split generation and serialized parameters."""

    @abstractmethod
    def split(self, samples_info: list[dict]) -> dict:
        """Return splitter-specific assignments for sample dictionaries.

        Each sample needs sample_id; patient-aware splits also need patient_id.
        See FixedSplitter.split and KFoldSplitter.split for output schemas.
        """
        raise NotImplementedError()

    @abstractmethod
    def get_params(self) -> dict:
        """Return parameter names and values for serialization."""
        raise NotImplementedError()

    def _validate_samples_info(
        self, samples_info: list[dict], require_patient_id: bool = False
    ):
        """Require nonempty dictionaries with unique sample_id values.

        Patient-aware splitting also requires patient_id on every sample.
        """
        if not samples_info:
            raise ValueError("samples_info cannot be empty.")

        if not all(isinstance(s, dict) for s in samples_info):
            raise ValueError("All items in samples_info must be dictionaries.")

        if not all("sample_id" in s for s in samples_info):
            raise ValueError("All samples must have 'sample_id' field.")

        if require_patient_id and not all(
            "patient_id" in s for s in samples_info
        ):
            raise ValueError(
                "All samples must have 'patient_id' when patient_aware=True."
            )

        sample_ids = [s["sample_id"] for s in samples_info]
        if len(sample_ids) != len(set(sample_ids)):
            duplicates = [
                sid for sid in set(sample_ids) if sample_ids.count(sid) > 1
            ]
            raise ValueError(f"Duplicate sample_ids found: {duplicates[:5]}...")
