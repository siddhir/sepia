"""The fake-data generators are seeded: two runs write the same bytes.

A generator drawing its pixels from numpy's global RNG, unseeded, would
give two runs of the synthetic quickstart no image in common and
different metrics. Every generator draws from its own seeded
`numpy.random.default_rng` and leaves the global state alone.
"""

import numpy as np
import pytest

from leaderboard.datasets.adel.generate_adel import (
    step_generate_fake_data as adel_fake,
)
from leaderboard.datasets.cish.generate_cish import (
    step_generate_fake_data as cish_fake,
)
from leaderboard.datasets.ftu_256_mpp1_hpa.generate_ftu_256_mpp1_hpa import (
    _step_generate_fake_data as ftu_fake,
)
from leaderboard.datasets.her2_ihc_40x.generate_her2_ihc_40x import (
    step1_generate_fake_data as her2_ihc_40x_fake,
)
from leaderboard.datasets.her2match.generate_her2match import (
    step_generate_fake_data as her2match_fake,
)
from leaderboard.datasets.impress_her2.generate_impress_her2 import (
    step_generate_fake_data as impress_her2_fake,
)
from leaderboard.datasets.mihic.generate_mihic import step1_generate_fake_data

# The other generators that drew from the global RNG, at counts small
# enough to run in about a second each.
OTHER_GENERATORS = {
    "adel": lambda d: adel_fake(d, nb_slides=2, tiles_per_slide=2),
    "cish": lambda d: cish_fake(d, nb_patients=2, tiles_per_patient=2),
    "ftu_256_mpp1_hpa": lambda d: ftu_fake(
        d, nb_patients=2, tiles_per_patient=2
    ),
    "her2_ihc_40x": lambda d: her2_ihc_40x_fake(d, nb_samples=2),
    "her2match": lambda d: her2match_fake(d, nb_slides=2, tiles_per_slide=2),
    "impress_her2_pcr": lambda d: impress_her2_fake(
        d, nb_slides=2, tiles_per_slide=2
    ),
}


def _contents(root):
    """Every file under `root`, keyed by its relative path, with its bytes."""
    return {
        str(path.relative_to(root)): path.read_bytes()
        for path in sorted(root.rglob("*"))
        if path.is_file()
    }


def _numpy_state():
    """The global numpy RNG state, in a form `==` can compare."""
    _, keys, pos, has_gauss, cached = np.random.get_state()
    return keys.tolist(), pos, has_gauss, cached


class TestMihicFakeDataIsSeeded:
    def test_two_runs_write_byte_identical_pngs(self, tmp_path):
        step1_generate_fake_data(tmp_path / "a")
        np.random.random(16)  # move the global RNG between the two runs
        step1_generate_fake_data(tmp_path / "b")

        first = _contents(tmp_path / "a")
        second = _contents(tmp_path / "b")
        assert sum(name.endswith(".png") for name in first) == 50
        assert first.keys() == second.keys()
        for name in first:
            assert first[name] == second[name], name

    def test_global_numpy_rng_is_untouched(self, tmp_path):
        before = _numpy_state()
        step1_generate_fake_data(tmp_path, nb_samples=7)
        assert _numpy_state() == before


@pytest.mark.parametrize("name", sorted(OTHER_GENERATORS))
def test_other_fake_generators_are_seeded(name, tmp_path):
    generate = OTHER_GENERATORS[name]
    before = _numpy_state()
    generate(tmp_path / "a")
    assert _numpy_state() == before, "drew from numpy's global RNG"
    generate(tmp_path / "b")

    first = _contents(tmp_path / "a")
    second = _contents(tmp_path / "b")
    assert first
    assert first.keys() == second.keys()
    for path in first:
        assert first[path] == second[path], path
