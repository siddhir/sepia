"""Every benchmarked entry searches the same learning rates, and none
searches weight decay.

An entry that did not search would rank models by how well each backbone
happens to work at its configured default lr -- an arbitrary advantage
that has nothing to do with representation quality.

Two properties are pinned here, both measured rather than assumed.

**The lr ladder.** Across the 19 HP selections on record for baseline
models over 8 datasets, `lr=1e-03` won 12 times and `lr=1e-04` won 7;
`1e-01`, `1e-02` and `1e-05` were all on offer and never won.
The live region is therefore closed on both sides, and the half-decade
ladder spanning it plus one step out each way is what this grid is.
`3e-04` matters because it is the dense/online family's own default, so
that default is itself one of the values tried; `3e-05` brackets the
WSI-bag family's `5e-05` default, which a `1e-04` floor would exclude;
`3e-03` sits one step ABOVE the modal winner so a peak can be told from a
boundary.

**Weight decay is fixed, not searched.** From the 183 per-trial val
scores in the same logs: at each run's *best* lr, the spread across the
three weight-decay values had a median of 0.00% of the score, was exactly
zero in 8 of 14 runs, and never exceeded 0.73%. Weight decay only moves
the metric at learning rates where the model is already diverging. So it
is pinned per entry to that entry's own `optimizer.weight_decay`, so the
search changes no entry's regularisation. A single global value would
silently add weight decay to the entries that run 0.0.
"""

import pathlib

import pytest

from leaderboard.registry import DATASETS

#: The one lr ladder every entry searches. Half-decade (sqrt(10)) spacing.
UNIFORM_LR_GRID = [0.003, 0.001, 0.0003, 0.0001, 0.00003]

CONFIG_DIR = (
    pathlib.Path(__file__).resolve().parents[2]
    / "leaderboard"
    / "configs"
    / "datasets"
)

#: Only entries that actually run get an opinion here -- `DATASETS` is
#: what the benchmark builds its job matrix from, so an
#: entry absent from it never executes and its grid is moot.
BENCHMARKED = sorted(DATASETS)


#: Entries whose grid deliberately departs from the ladder, with the reason.
#: adel's override replaces the ladder with 1e-3 .. 1e-6 (keeping
#: 1e-3 and 1e-4, adding three lower rungs) after 12 of 35 models overfit at
#: every lr the uniform ladder offers (val loss diverging from its best
#: epoch); the grid is reported as an exception.
LR_GRID_EXCEPTIONS = {
    "adel": [0.001, 0.0001, 0.00001, 0.000003, 0.000001],
}


def _merged(entry: str) -> dict:
    """The entry's config exactly as `leaderboard/benchmark.py` merges it.

    Goes through `_build_dataset_config` on the real master.yaml, so every
    layer counts -- including the `_3_*` override files a one-level
    reference+client overlay would silently skip, and through which adel's
    non-uniform grid would otherwise pass this test.
    """
    from leaderboard.benchmark import (
        _build_dataset_config,
        _load_leaderboard_config,
    )

    master = _load_leaderboard_config(CONFIG_DIR.parent / "master.yaml")
    return _build_dataset_config(dataset_key=entry, config=master)


@pytest.mark.parametrize("entry", BENCHMARKED)
def test_entry_uses_the_uniform_lr_grid(entry):
    expected = LR_GRID_EXCEPTIONS.get(entry, UNIFORM_LR_GRID)
    assert _merged(entry)["hp_search"]["lr_values"] == expected


@pytest.mark.parametrize("entry", BENCHMARKED)
def test_weight_decay_is_fixed_to_the_entrys_own_value(entry):
    merged = _merged(entry)
    searched = merged["hp_search"]["weight_decay_values"]

    assert len(searched) == 1, (
        f"{entry} searches {len(searched)} weight-decay values; at the best "
        "lr the measured effect of weight decay is a median 0.00% of the "
        "score, so those trials buy nothing and multiply the grid"
    )
    assert searched[0] == merged["optimizer"]["weight_decay"], (
        f"{entry} pins weight decay to {searched[0]} but its optimizer uses "
        f"{merged['optimizer']['weight_decay']}; the fixed value must be the "
        "entry's own, or making the grid uniform silently changes its "
        "regularisation"
    )
