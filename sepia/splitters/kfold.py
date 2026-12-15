from collections import defaultdict

from sklearn.model_selection import KFold, StratifiedKFold, train_test_split

from sepia.splitters.base import BaseSplitter
from sepia.splitters.utils import (
    are_labels_valid_for_stratification,
    get_patient_labels,
)


class KFoldSplitter(BaseSplitter):
    """Create repeated CV partitions with optional patient grouping and fixed test set.

    Stratification requires string/integer labels and uses patient majority
    labels when grouping. A fixed test set is separated once before all repeats.
    Repeat r uses seed + r; input order must be stable for reproducibility.
    nb_folds must be at least 2 and repeats at least 1.
    """

    def __init__(
        self,
        nb_folds: int = 5,
        patient_aware: bool = True,
        stratify: bool = True,
        test_size: float | None = None,
        seed: int = 42,
        repeats: int = 1,
    ):
        if nb_folds < 2:
            raise ValueError(f"n_folds must be >= 2, got {nb_folds}.")
        if repeats < 1:
            raise ValueError(f"repeats must be >= 1, got {repeats}.")

        self.nb_folds = nb_folds
        self.patient_aware = patient_aware
        self.stratify = stratify
        self.test_size = test_size
        self.seed = seed
        self.repeats = repeats

    def split(self, samples_info: list[dict]) -> dict:
        """Return k_folds metadata/folds and fixed_splits containing the CV pool.

        Each fold has train/val sample IDs, a flat fold_idx across all repeats,
        and repeat_idx; patient-aware folds also have train_patients/val_patients.
        k_folds records nb_folds, patient_aware, stratify and seed.
        fixed_splits.train is the sorted CV pool; test is present when held out.
        Validate IDs/labels, disjoint train/val and equal sample coverage per fold.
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

        test_sample_ids = None
        remaining_info = samples_info

        if self.test_size is not None:
            remaining_info, test_info = self._split_test_set(samples_info)
            test_sample_ids = [s["sample_id"] for s in test_info]

        folds: list[dict] = []
        for repeat_idx in range(self.repeats):
            repeat_seed = self.seed + repeat_idx
            if self.patient_aware:
                repeat_folds = self._create_patient_aware_folds(
                    remaining_info, seed=repeat_seed
                )
            else:
                repeat_folds = self._create_sample_level_folds(
                    remaining_info, seed=repeat_seed
                )
            for fold in repeat_folds:
                fold["repeat_idx"] = repeat_idx
            folds.extend(repeat_folds)

        for flat_idx, fold in enumerate(folds):
            fold["fold_idx"] = flat_idx

        self._validate_folds(folds)

        train_sample_ids = self._collect_all_train_samples(folds)

        result = {
            "k_folds": {
                "nb_folds": self.nb_folds,
                "patient_aware": self.patient_aware,
                "stratify": self.stratify,
                "seed": self.seed,
                "folds": folds,
            },
            "fixed_splits": {
                "train": train_sample_ids,
            },
        }

        if test_sample_ids:
            result["fixed_splits"]["test"] = test_sample_ids  # type: ignore

        return result

    def _collect_all_train_samples(self, folds: list[dict]) -> list[str]:
        """Return the sorted union of all train/val sample IDs, the complete CV pool."""
        all_samples = set()
        for fold in folds:
            all_samples.update(fold["train"])
            all_samples.update(fold["val"])

        return sorted(all_samples)

    def _split_test_set(
        self, samples_info: list[dict]
    ) -> tuple[list[dict], list[dict]]:
        """Return (train_val_info, test_info), preserving patient groups when requested."""
        if self.patient_aware:
            patient_to_samples = defaultdict(list)
            for info in samples_info:
                patient_to_samples[info["patient_id"]].append(info)

            patients = list(patient_to_samples.keys())

            train_patients, test_patients = train_test_split(
                patients,
                test_size=self.test_size,
                random_state=self.seed,
                stratify=get_patient_labels(patient_to_samples)
                if self.stratify
                else None,
            )

            train_info = [
                s for p in train_patients for s in patient_to_samples[p]
            ]
            test_info = [
                s for p in test_patients for s in patient_to_samples[p]
            ]

        else:
            labels = (
                [s.get("label") for s in samples_info]
                if self.stratify
                else None
            )
            train_info, test_info = train_test_split(
                samples_info,
                test_size=self.test_size,
                random_state=self.seed,
                stratify=labels,
            )

        return train_info, test_info

    def _create_patient_aware_folds(
        self, samples_info: list[dict], seed: int
    ) -> list[dict]:
        """Partition whole patients with this repeat seed and optional majority labels."""
        patient_to_samples = defaultdict(list)
        for info in samples_info:
            patient_to_samples[info["patient_id"]].append(info)

        patients = list(patient_to_samples.keys())

        if self.stratify:
            patient_labels = get_patient_labels(patient_to_samples)
            kfold = StratifiedKFold(
                n_splits=self.nb_folds, shuffle=True, random_state=seed
            )
            splits = kfold.split(patients, patient_labels)
        else:
            kfold = KFold(
                n_splits=self.nb_folds, shuffle=True, random_state=seed
            )
            splits = kfold.split(patients)

        folds = []
        for fold_idx, (train_patient_indices, val_patient_indices) in enumerate(
            splits
        ):
            train_patients = [patients[i] for i in train_patient_indices]
            val_patients = [patients[i] for i in val_patient_indices]

            train_sample_ids = [
                s["sample_id"]
                for p in train_patients
                for s in patient_to_samples[p]
            ]
            val_sample_ids = [
                s["sample_id"]
                for p in val_patients
                for s in patient_to_samples[p]
            ]

            folds.append({
                "fold_idx": fold_idx,
                "train": train_sample_ids,
                "val": val_sample_ids,
                "train_patients": train_patients,
                "val_patients": val_patients,
            })

        return folds

    def _create_sample_level_folds(
        self, samples_info: list[dict], seed: int
    ) -> list[dict]:
        """Partition sample IDs with this repeat seed and optional label stratification."""
        sample_ids = [s["sample_id"] for s in samples_info]

        if self.stratify:
            labels = [s.get("label") for s in samples_info]
            kfold = StratifiedKFold(
                n_splits=self.nb_folds, shuffle=True, random_state=seed
            )
            splits = kfold.split(sample_ids, labels)
        else:
            kfold = KFold(
                n_splits=self.nb_folds, shuffle=True, random_state=seed
            )
            splits = kfold.split(sample_ids)

        folds = []
        for fold_idx, (train_indices, val_indices) in enumerate(splits):
            train_sample_ids = [sample_ids[i] for i in train_indices]
            val_sample_ids = [sample_ids[i] for i in val_indices]

            folds.append({
                "fold_idx": fold_idx,
                "train": train_sample_ids,
                "val": val_sample_ids,
            })

        return folds

    def _validate_folds(self, folds: list[dict]):
        """Reject train/val overlap and differing sample-ID sets across folds."""
        for fold in folds:
            train_set = set(fold["train"])
            val_set = set(fold["val"])
            overlap = train_set & val_set

            if overlap:
                raise ValueError(
                    f"Overlap detected in fold {fold['fold_idx']}: "
                    f"{list(overlap)[:5]}..."
                )

        # Compare sets: this checks coverage, not duplicate multiplicity.
        all_sample_ids: set[str] = set()
        for fold in folds:
            fold_samples = set(fold["train"]) | set(fold["val"])
            if not all_sample_ids:
                all_sample_ids = fold_samples
            elif all_sample_ids != fold_samples:
                raise ValueError(
                    f"Fold {fold['fold_idx']} has different sample set than other folds."
                )

    def get_params(self) -> dict:
        """Return constructor parameters, including repeats, for serialization."""
        return {
            "nb_folds": self.nb_folds,
            "patient_aware": self.patient_aware,
            "stratify": self.stratify,
            "test_size": self.test_size,
            "seed": self.seed,
            "repeats": self.repeats,
        }
