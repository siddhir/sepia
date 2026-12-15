"""An external test set must be READ in the mode it was WRITTEN in.

`_build_external_test_config` builds a dataset-only config and then
inherits selected sections from the model's pipeline config. `extract` was
not among them, so `leaderboard/benchmark.py` -- which reads `extract_mode`
off that config to build the external test set's features path -- fell back
to "cls", while `_build_extraction_config` wrote the file using the model's
own `extract_mode`.

For the many models that use the "cls" default the two agreed by accident.
For the four that set "concat" they did not: `midnight x adel` wrote
`features/her2match/midnight/concat/features.h5`, then died opening
`features/her2match/midnight/cls/features.h5` with FileNotFoundError.

Loud, but only because nothing had created the wrong directory. The test
pins the agreement itself rather than the crash.
"""

import pytest

from leaderboard.benchmark import _build_external_test_config


@pytest.fixture
def config_model():
    return {
        "dataset": {"model_transform": {"source": "x", "type": "Y"}},
        "storage": {"kind": "hdf5"},
        "extract": {"extract_mode": "concat", "batch_size": 8},
    }


def _ext_config(monkeypatch, config_model, ext_yaml=None):
    """Build an external test config with the dataset layer stubbed out."""
    import leaderboard.benchmark as bm

    monkeypatch.setattr(
        bm,
        "_build_dataset_config",
        lambda dataset_key, config: {"dataset": {"model_transform": None}}
        | (ext_yaml or {}),
    )
    return _build_external_test_config(
        ext_test_key="her2match", config={}, config_model=config_model
    )


def test_extract_block_is_inherited(monkeypatch, config_model):
    ext = _ext_config(monkeypatch, config_model)
    assert ext.get("extract", {}).get("extract_mode") == "concat", (
        "the external test config must carry the model's extract_mode, or "
        "the features path is built for a directory extraction never wrote"
    )


def test_absent_extract_block_is_not_invented(monkeypatch):
    """A model with no `extract` section must not gain an empty one --
    the "cls" default then applies on both sides, as before.
    """
    ext = _ext_config(monkeypatch, {"dataset": {}})
    assert "extract" not in ext
