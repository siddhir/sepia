import random
from typing import Protocol

from sepia.splits import Split


class SplitTransform(Protocol):
    """Transform an existing list of sample IDs."""

    def apply(self, split: Split) -> Split:
        """Return the transformed sample IDs."""
        ...


class SubsampleSplit:
    """Select up to `max_samples` IDs without replacement using the required seed.

    Return sorted IDs; a local RNG leaves global random state unchanged.
    """

    def __init__(self, max_samples: int, seed: int):
        self.max_samples = max_samples
        self.seed = seed

    def apply(self, split: Split) -> Split:
        """Return a sorted subsample, capped by the available sample count."""
        rng = random.Random(self.seed)
        return sorted(rng.sample(split, min(self.max_samples, len(split))))


class SplitTransformMap:
    """Apply transforms by partition name, leaving other partitions unchanged."""

    def __init__(
        self,
        transforms: dict[str, SplitTransform],
    ):
        self.transforms = transforms

    def apply_to(self, splits: dict[str, Split]) -> dict[str, Split]:
        """Return transformed partitions, retaining unconfigured partitions as supplied."""
        return {
            name: self.transforms[name].apply(split)
            if name in self.transforms
            else split
            for name, split in splits.items()
        }


class SubsampleSplitUniform(SplitTransformMap):
    """Subsample each configured partition to its cap, using the same supplied seed."""

    def __init__(self, max_samples: dict[str, int], seed: int):
        super().__init__(
            transforms={
                name: SubsampleSplit(max_samples=nb_elems, seed=seed)
                for name, nb_elems in max_samples.items()
            }
        )
