"""Candidate order and floating-point accumulation are metric contracts."""

import pytest

from sepia.tasks.instance_segmentation import _assign_candidates


@pytest.mark.parametrize(
    ("candidates", "expected"),
    [
        ([], (set(), set(), 0.0)),
        ([(1.0, 0, 1), (1.0, 0, 0), (1.0, 1, 1)], ({0}, {1}, 1.0)),
        ([(1.0, 1, 1), (1.0, 0, 0), (1.0, 0, 1)], ({0, 1}, {0, 1}, 2.0)),
    ],
)
def test_candidate_order_controls_competing_assignments(candidates, expected):
    assert _assign_candidates(candidates) == expected


def test_scores_use_sequential_float_addition_in_candidate_order():
    candidates = [(1e16, 0, 0), (1.0, 1, 1), (1.0, 2, 2)]
    forward = _assign_candidates(candidates)
    reverse = _assign_candidates(candidates[::-1])
    assert forward[:2] == reverse[:2] == ({0, 1, 2}, {0, 1, 2})
    assert forward[2].hex() == (1e16).hex()
    assert reverse[2].hex() == (1e16 + 2.0).hex()
