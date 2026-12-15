"""A generator runs on synthetic data only when a config says so.

With `config.get("use_fake", True)`, only the top-level key in master.yaml
would keep a standalone or ablation config off synthetic data, and a config
that forgot it would generate fake tiles into the real cohort's path
without a word. `wants_fake`, which the generators reach through
`synthetic_mode` and the benchmark calls to pick its output directories,
defaults to the real data.
"""

import pytest

from leaderboard.datasets.synthetic import wants_fake


@pytest.mark.parametrize(
    "config,expected",
    [
        ({}, False),
        ({"use_fake": False}, False),
        ({"use_fake": True}, True),
        ({"use_fake": None}, False),
    ],
)
def test_synthetic_data_needs_an_explicit_yes(config, expected):
    assert wants_fake(config) is expected


def test_a_non_boolean_value_is_refused():
    # "false" is truthy; a YAML typo must not switch a run to fake data.
    with pytest.raises(TypeError, match="use_fake"):
        wants_fake({"use_fake": "false"})
