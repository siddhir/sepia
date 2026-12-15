"""A run's merged config holds what that pair ran with.

A merged config starts from the master's global sections and keeps the
pair's own two entries under `dataset_entry` and `model_entry`, so
`provenance.config` in a result does not carry every other dataset and
model entry. A dataset or model named like a config section (`task`,
`runner`, ...) would be merged into that section without a word, so a
clashing name is refused.
"""

import pytest

import leaderboard.benchmark as lb
from leaderboard.datasets import DATASETS
from leaderboard.models import MODELS
from sepia.utils import REPO_ROOT

CONFIGS = REPO_ROOT / "leaderboard" / "configs"


@pytest.fixture(scope="module")
def master():
    return lb._load_leaderboard_config(CONFIGS / "master.yaml")


class TestOnlyThePairsOwnConfig:
    def test_no_other_entry_reaches_the_merged_config(self, master):
        cfg = lb._build_pipeline_config("cish", "h0_mini", master)

        assert not [k for k in cfg if k in DATASETS or k in MODELS]
        assert cfg["dataset_entry"] == master["cish"]
        assert cfg["model_entry"] == master["h0_mini"]

    def test_the_global_sections_still_arrive(self, master):
        master = {**master, "config_path": "m.yaml", "run_kind": "benchmark"}

        cfg = lb._build_pipeline_config("cish", "h0_mini", master)

        assert cfg["use_fake"] is False
        assert cfg["benchmark_logger"]["wandb_project"] == "sepia"
        assert cfg["config_path"] == "m.yaml"
        assert cfg["run_kind"] == "benchmark"

    def test_the_dataset_only_config_keeps_its_own_entry(self, master):
        cfg = lb._build_dataset_config("her2match", master)

        assert cfg["dataset_entry"] == master["her2match"]
        assert "model_entry" not in cfg
        assert not [k for k in cfg if k in DATASETS or k in MODELS]


class TestAClashingNameIsRefused:
    @pytest.mark.parametrize("section", ["runner", "task", "dataset"])
    def test_an_entry_named_like_a_section(self, master, section):
        clashing = {**master, section: {"configs": []}}

        with pytest.raises(ValueError, match=section):
            lb._build_pipeline_config("cish", "h0_mini", clashing)

    def test_a_registered_model_named_like_a_section(self, master, monkeypatch):
        # A registered key is an entry even without a `configs` list.
        monkeypatch.setitem(MODELS, "optimizer", {})
        clashing = {**master, "optimizer": {"lr": 1.0}}

        with pytest.raises(ValueError, match="optimizer"):
            lb._build_dataset_config("cish", clashing)
