from operator import itemgetter

from sepia.splitters.base import BaseSplitter
from sepia.splitters.kfold import KFoldSplitter


class NestedKFoldSplitter(BaseSplitter):
    """Partition once into nb_folds parts, rotating test and validation parts.

    KFoldSplitter supplies optional patient grouping and stratification. Each
    part is test in one outer fold; the other parts each serve as validation
    once, leaving the rest for training. At least three parts are required.
    Test data never participates in inner model selection.
    """

    def __init__(
        self,
        nb_folds: int = 5,
        patient_aware: bool = True,
        stratify: bool = True,
        seed: int = 42,
    ):
        if nb_folds < 3:
            raise ValueError(
                f"nb_folds must be >= 3 for nested folds (a train, a val and "
                f"a test part), got {nb_folds}."
            )
        self.nb_folds = nb_folds
        self.patient_aware = patient_aware
        self.stratify = stratify
        self.seed = seed

    def split(self, samples_info: list[dict]) -> dict:
        """Return nb_folds * (nb_folds - 1) assignments under k_folds.folds.

        Assignments have train/val/test sample-ID lists, flat fold_idx, outer_fold
        and inner_fold, in outer-fold order. k_folds records scheme='nested',
        nb_folds/nb_outer_folds, nb_inner_folds=nb_folds-1 and grouping/seed options.
        fixed_splits.train contains the whole sorted cohort; there is no shared
        test split. Each sample belongs to exactly one outer test part.
        """
        # Sorted, so the partition does not depend on the order the caller
        # listed the samples in (a set's order varies with PYTHONHASHSEED).
        ordered = sorted(samples_info, key=itemgetter("sample_id"))
        partition = KFoldSplitter(
            nb_folds=self.nb_folds,
            patient_aware=self.patient_aware,
            stratify=self.stratify,
            seed=self.seed,
        ).split(ordered)
        parts = [fold["val"] for fold in partition["k_folds"]["folds"]]

        folds: list[dict] = []
        for outer, test in enumerate(parts):
            others = [j for j in range(len(parts)) if j != outer]
            for inner, val_part in enumerate(others):
                folds.append({
                    "fold_idx": len(folds),
                    "outer_fold": outer,
                    "inner_fold": inner,
                    "train": [
                        sample_id
                        for j in others
                        if j != val_part
                        for sample_id in parts[j]
                    ],
                    "val": list(parts[val_part]),
                    "test": list(test),
                })

        return {
            "k_folds": {
                "scheme": "nested",
                "nb_folds": self.nb_folds,
                "nb_outer_folds": self.nb_folds,
                "nb_inner_folds": self.nb_folds - 1,
                "patient_aware": self.patient_aware,
                "stratify": self.stratify,
                "seed": self.seed,
                "folds": folds,
            },
            "fixed_splits": {"train": sorted(s["sample_id"] for s in ordered)},
        }

    def get_params(self) -> dict:
        """Return constructor parameters for serialization."""
        return {
            "nb_folds": self.nb_folds,
            "patient_aware": self.patient_aware,
            "stratify": self.stratify,
            "seed": self.seed,
        }
