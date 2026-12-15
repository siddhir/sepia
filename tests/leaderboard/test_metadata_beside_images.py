"""Metadata must be read from beside the images it describes.

A `_default_metadata_path()` that hardcoded `<repo_root>/data/out/datasets/
<name>/metadata.csv` and ignored `data_dir` would break any setup where
`data_dir` is shared storage and the checkout is per-user: a run would read
its images from one tree and their metadata from another, and a stale copy
under the checkout would describe a different dataset than the one being
loaded -- for MIHIC, an error such as "duplicate sample_id(s) in
MIHICDataset" against a shared metadata.csv whose ids are in fact unique.
Both mihic and her2_ihc_40x resolve the path from `data_dir`.
"""

import copy
from pathlib import Path

import pytest

from leaderboard.datasets.her2_ihc_40x.generate_her2_ihc_40x import (
    _default_metadata_path as her2_path,
)
from leaderboard.datasets.her2_ihc_40x.generate_her2_ihc_40x import (
    enrich_her2_ihc_40x_config,
)
from leaderboard.datasets.mihic.generate_mihic import (
    _default_metadata_path as mihic_path,
)
from leaderboard.datasets.mihic.generate_mihic import (
    enrich_mihic_config,
)

RESOLVERS = [
    pytest.param(mihic_path, "mihic", id="mihic"),
    pytest.param(her2_path, "her2_ihc_40x", id="her2_ihc_40x"),
]
ENRICHERS = [
    pytest.param(enrich_mihic_config, id="mihic"),
    pytest.param(enrich_her2_ihc_40x_config, id="her2_ihc_40x"),
]
NAMED_ENRICHERS = [
    pytest.param(enrich_mihic_config, "mihic", id="mihic"),
    pytest.param(enrich_her2_ihc_40x_config, "her2_ihc_40x", id="her2_ihc_40x"),
]
REPO_ROOT = Path(__file__).resolve().parents[2]


def repo_fallback(name: str) -> Path:
    return REPO_ROOT / "data" / "out" / "datasets" / name / "metadata.csv"


@pytest.mark.parametrize(("resolve", "name"), RESOLVERS)
def test_metadata_sits_beside_the_images(resolve, name, tmp_path):
    shared = tmp_path / "shared" / "datasets" / name
    assert resolve(shared) == shared / "metadata.csv"


@pytest.mark.parametrize(("resolve", "name"), RESOLVERS)
def test_metadata_name_is_honoured(resolve, name, tmp_path):
    assert resolve(tmp_path, "other.csv") == tmp_path / "other.csv"


@pytest.mark.parametrize(("resolve", "name"), RESOLVERS)
def test_repo_default_only_without_a_data_dir(resolve, name):
    """The in-repo fallback is the local/synthetic case, not the cluster."""
    for fallback in (resolve(), resolve(None), resolve("")):
        assert fallback.resolve() == repo_fallback(name)


@pytest.mark.parametrize("enrich", ENRICHERS)
def test_enrich_derives_the_path_from_data_dir(enrich, tmp_path):
    out = enrich({"dataset": {"data_dir": str(tmp_path / "shared")}})
    assert out["dataset"]["metadata_path"] == str(
        tmp_path / "shared" / "metadata.csv"
    ), "metadata must follow data_dir, not the checkout"


@pytest.mark.parametrize("enrich", ENRICHERS)
def test_explicit_metadata_path_returns_the_input_itself(enrich, tmp_path):
    config = {
        "dataset": {
            "data_dir": str(tmp_path),
            "metadata_path": str(tmp_path / "explicit.csv"),
            "metadata_name": "m.csv",
        }
    }
    before = copy.deepcopy(config)
    assert enrich(config) is config
    assert config == before


@pytest.mark.parametrize("enrich", ENRICHERS)
def test_enrich_copies_instead_of_mutating(enrich, tmp_path):
    config = {
        "use_fake": False,
        "dataset": {"data_dir": str(tmp_path), "metadata_name": "m.csv"},
    }
    before = copy.deepcopy(config)
    out = enrich(config)
    assert out is not config
    assert out["dataset"] is not config["dataset"]
    assert config == before
    assert out == {
        "use_fake": False,
        "dataset": {
            "data_dir": str(tmp_path),
            "metadata_path": str(tmp_path / "m.csv"),
        },
    }


@pytest.mark.parametrize("empty", ["", None])
@pytest.mark.parametrize("enrich", ENRICHERS)
def test_empty_metadata_path_counts_as_absent(enrich, empty, tmp_path):
    out = enrich({
        "dataset": {"data_dir": str(tmp_path), "metadata_path": empty}
    })
    assert out["dataset"]["metadata_path"] == str(tmp_path / "metadata.csv")


@pytest.mark.parametrize(
    "config",
    [
        {},
        {"dataset": {}},
        {"dataset": {"data_dir": ""}},
        {"dataset": {"data_dir": None}},
    ],
    ids=["no-dataset", "no-data-dir", "empty-data-dir", "none-data-dir"],
)
@pytest.mark.parametrize(("enrich", "name"), NAMED_ENRICHERS)
def test_enrich_without_a_data_dir_uses_the_repo_fallback(enrich, name, config):
    path = Path(enrich(config)["dataset"]["metadata_path"])
    assert path.resolve() == repo_fallback(name)
