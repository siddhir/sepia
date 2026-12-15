"""A bag larger than `max_tiles` must be subsampled the same way wherever
and whenever it is loaded.

Drawing from one `default_rng` shared by every call (or the global numpy
RNG without a seed) would make which tiles a slide keeps depend on how many
bags that worker had drawn before it: iteration order, worker count and
prefetching would all change it. Every MIL preprocessing script caps
slides at 1,000 tiles, `max_tiles`, so only a larger bag is subsampled.
"""

import numpy as np

from sepia.transforms.structural import SlideStructuralTransform


def _bag(n_tiles: int, seed: int) -> np.ndarray:
    return (
        np.random.default_rng(seed).normal(size=(n_tiles, 8)).astype(np.float32)
    )


def test_a_bag_keeps_the_same_tiles_whatever_was_drawn_before():
    bag_a, bag_b = _bag(12, seed=1), _bag(15, seed=2)
    first = SlideStructuralTransform(max_tiles=5, seed=0)
    second = SlideStructuralTransform(max_tiles=5, seed=0)

    kept_first, _ = first(bag_a)
    second(bag_b)
    second(bag_b)
    kept_second, _ = second(bag_a)

    np.testing.assert_array_equal(kept_first, kept_second)


def test_without_a_seed_the_draw_is_still_reproducible():
    bag = _bag(12, seed=3)

    kept_once, _ = SlideStructuralTransform(max_tiles=5)(bag)
    np.random.seed(123)
    kept_again, _ = SlideStructuralTransform(max_tiles=5)(bag)

    np.testing.assert_array_equal(kept_once, kept_again)


def test_the_kept_tiles_are_distinct_tiles_of_the_bag():
    bag = _bag(12, seed=4)

    kept, mask = SlideStructuralTransform(max_tiles=5, seed=0)(bag)

    assert kept.shape == (5, 8) and mask.sum() == 5
    rows = {tuple(row) for row in bag}
    assert all(tuple(row) in rows for row in kept)
    assert len({tuple(row) for row in kept}) == 5
