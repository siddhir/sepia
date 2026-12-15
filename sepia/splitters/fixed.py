from collections import defaultdict

from sklearn.model_selection import train_test_split

from sepia.splitters.base import BaseSplitter
from sepia.splitters.utils import (
    are_labels_valid_for_stratification,
    get_patient_labels,
)


class FixedSplitter(BaseSplitter):
    """Create disjoint train/val/test splits, optionally grouped by patient.

    val_size/test_size are fractions of the full population (patients when
    patient_aware, samples otherwise); both must be positive and sum below 1.
    Stratification requires string/integer labels and uses patient majority
    labels when grouping. The same seed and sample order reproduce the splits.
    """

    def __init__(
        self,
        val_size: float = 0.2,
        test_size: float = 0.2,
        patient_aware: bool = True,
        stratify: bool = True,
        seed: int = 42,
    ):
        if val_size + test_size >= 1.0:
            raise ValueError(
                f"val_size ({val_size}) + test_size ({test_size}) must be < 1.0."
            )
        if val_size <= 0 or test_size <= 0:
            raise ValueError("val_size and test_size must be > 0.")

        self.val_size = val_size
        self.test_size = test_size
        self.patient_aware = patient_aware
        self.stratify = stratify
        self.seed = seed

    def split(self, samples_info: list[dict]) -> dict:
        """Return {'splits': ...} with train/val/test sample-ID lists.

        Patient-aware output also has train_patients/val_patients/test_patients.
        Validate sample IDs and stratification labels before splitting, and reject
        sample overlap between any two output splits.
        """
        self._validate_samples_info(
            samples_info, require_patient_id=self.patient_aware
        )
        if self.stratify and not are_labels_valid_for_stratification(
            samples_info
        ):
            raise ValueError(
                "stratify=True but labels are not suitable for stratification."
            )

        if self.patient_aware:
            splits = self._create_patient_aware_splits(samples_info)
        else:
            splits = self._create_sample_level_splits(samples_info)

        self._validate_splits(splits)

        return {"splits": splits}

    def _create_patient_aware_splits(
        self, samples_info: list[dict]
    ) -> dict[str, list[str]]:
        """Split whole patients, stratifying on majority labels when requested."""
        patient_to_samples = defaultdict(list)
        for info in samples_info:
            patient_to_samples[info["patient_id"]].append(info)

        patients = list(patient_to_samples.keys())

        patient_labels = None
        if self.stratify:
            patient_labels = get_patient_labels(patient_to_samples)

        train_val_patients, test_patients = train_test_split(
            patients,
            test_size=self.test_size,
            random_state=self.seed,
            stratify=patient_labels if self.stratify else None,
        )

        val_size_adjusted = self.val_size / (1 - self.test_size)

        if self.stratify:
            remaining_labels = [
                patient_labels[patients.index(p)]  # type: ignore
                for p in train_val_patients
            ]
        else:
            remaining_labels = None

        train_patients, val_patients = train_test_split(
            train_val_patients,
            test_size=val_size_adjusted,
            random_state=self.seed,
            stratify=remaining_labels,
        )

        splits = {
            "train": [
                s["sample_id"]
                for p in train_patients
                for s in patient_to_samples[p]
            ],
            "val": [
                s["sample_id"]
                for p in val_patients
                for s in patient_to_samples[p]
            ],
            "test": [
                s["sample_id"]
                for p in test_patients
                for s in patient_to_samples[p]
            ],
            "train_patients": train_patients,
            "val_patients": val_patients,
            "test_patients": test_patients,
        }

        return splits

    def _create_sample_level_splits(
        self, samples_info: list[dict]
    ) -> dict[str, list[str]]:
        """Split sample IDs, stratifying on sample labels when requested."""
        sample_ids = [s["sample_id"] for s in samples_info]
        labels = (
            [s.get("label") for s in samples_info] if self.stratify else None
        )

        train_val_ids, test_ids = train_test_split(
            sample_ids,
            test_size=self.test_size,
            random_state=self.seed,
            stratify=labels if self.stratify else None,
        )

        val_size_adjusted = self.val_size / (1 - self.test_size)

        if self.stratify:
            remaining_labels = [
                labels[sample_ids.index(sid)]  # type: ignore
                for sid in train_val_ids
            ]
        else:
            remaining_labels = None

        train_ids, val_ids = train_test_split(
            train_val_ids,
            test_size=val_size_adjusted,
            random_state=self.seed,
            stratify=remaining_labels,
        )

        return {"train": train_ids, "val": val_ids, "test": test_ids}

    def _validate_splits(self, splits: dict[str, list[str]]):
        """Reject sample-ID overlap between train, val and test."""
        train_set = set(splits["train"])
        val_set = set(splits["val"])
        test_set = set(splits["test"])

        train_val_overlap = train_set & val_set
        train_test_overlap = train_set & test_set
        val_test_overlap = val_set & test_set

        if train_val_overlap:
            raise ValueError(
                f"Overlap between train and val: {list(train_val_overlap)[:5]}..."
            )
        if train_test_overlap:
            raise ValueError(
                f"Overlap between train and test: {list(train_test_overlap)[:5]}..."
            )
        if val_test_overlap:
            raise ValueError(
                f"Overlap between val and test: {list(val_test_overlap)[:5]}..."
            )

    def get_params(self) -> dict:
        """Return constructor parameters for serialization."""
        return {
            "val_size": self.val_size,
            "test_size": self.test_size,
            "patient_aware": self.patient_aware,
            "stratify": self.stratify,
            "seed": self.seed,
        }
