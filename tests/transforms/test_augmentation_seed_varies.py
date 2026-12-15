"""Different model seeds produce different geometric augmentations."""

import numpy as np

from sepia.transforms.augmentation import DenseAugmentation


def _draws_for(seed: int, epoch: int = 0, n: int = 5) -> list[bytes]:
    aug = DenseAugmentation(seed=seed, epoch=epoch, color_jitter_p=0, blur_p=0)
    coords = np.arange(16 * 16, dtype=np.int32).reshape(16, 16)
    img = np.zeros((16, 16, 3), dtype=np.uint8)
    return [
        aug({"image": img, "mask": coords}, i, map_keys=("mask",))[
            "mask"
        ].tobytes()
        for i in range(n)
    ]


def test_different_seeds_give_different_augmentations():
    assert _draws_for(0) != _draws_for(1), (
        "two seeded models drew identical augmentations; the per-model seed "
        "is not reaching the augmentation RNG"
    )
