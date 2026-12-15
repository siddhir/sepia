"""`--device` / `BENCH_DEVICE` moves a run off CUDA without editing a config.

Every model client config names "cuda" and pins memory, so a laptop run
meant editing a tracked file first. The override is applied
to each merged pipeline config, after every layer. It must change nothing
when unset -- every official job ran without it -- and add nothing to the
extraction fingerprint beyond the device itself, which already reached it
through the float16-on-CUDA autocast term.
"""

import copy

import pytest
import typer

import leaderboard.benchmark as lb
from leaderboard.models.extract_features import pipeline_fingerprint
from sepia.utils import REPO_ROOT

CONFIGS = REPO_ROOT / "leaderboard" / "configs"


@pytest.fixture(scope="module")
def master():
    return lb._load_leaderboard_config(CONFIGS / "master.yaml")


@pytest.fixture(autouse=True)
def _unset(monkeypatch):
    """Also undoes the `os.environ` write `benchmark(device=...)` makes."""
    monkeypatch.delenv(lb.DEVICE_ENV, raising=False)


def _baseline(master, dataset="mihic", model="tiny_backbone"):
    return lb._build_pipeline_config(dataset, model, master)


class TestUnset:
    def test_the_config_is_returned_as_it_came(self, master):
        cfg = _baseline(master)
        before = copy.deepcopy(cfg)

        assert lb._apply_device_override(cfg) is cfg
        assert cfg == before

    def test_an_empty_value_is_unset(self, master, monkeypatch):
        monkeypatch.setenv(lb.DEVICE_ENV, "")

        assert lb._device_override() is None
        assert _baseline(master)["extract"]["device"] == "cuda"


class TestSet:
    @pytest.mark.parametrize("device", ["cpu", "mps"])
    def test_every_section_moves_and_memory_is_unpinned(
        self, master, monkeypatch, device
    ):
        monkeypatch.setenv(lb.DEVICE_ENV, device)

        cfg = _baseline(master)

        assert cfg["device"] == device
        for section in ("extract", "task", "runner"):
            assert cfg[section]["device"] == device, section
        if "device" in cfg.get("model", {}):
            assert cfg["model"]["device"] == device
        assert cfg["extract"]["pin_memory"] is False
        assert cfg["dataloader"]["pin_memory"] is False

    def test_cuda_keeps_pinned_memory(self, master, monkeypatch):
        monkeypatch.setenv(lb.DEVICE_ENV, "cuda")

        cfg = _baseline(master)

        assert cfg["extract"]["device"] == "cuda"
        assert cfg["dataloader"]["pin_memory"] is True

    def test_model_device_is_updated_only_when_declared(
        self, master, monkeypatch
    ):
        monkeypatch.setenv(lb.DEVICE_ENV, "cuda")

        cfg = {"model": {"device": "cpu"}, "extract": {"device": "cpu"}}
        lb._apply_device_override(cfg)

        assert cfg["model"]["device"] == "cuda"
        assert cfg["extract"]["device"] == "cuda"

    def test_offline_model_does_not_gain_a_device_field(
        self, master, monkeypatch
    ):
        monkeypatch.setenv(lb.DEVICE_ENV, "cpu")

        cfg = _baseline(master, dataset="adel", model="h0_mini")
        assert "device" not in cfg["model"]

        lb._apply_device_override(cfg)

        assert "device" not in cfg["model"]
        assert cfg["extract"]["device"] == "cpu"

    def test_an_unknown_device_is_refused(self, master, monkeypatch):
        monkeypatch.setenv(lb.DEVICE_ENV, "gpu")

        with pytest.raises(ValueError, match="cpu, mps, cuda"):
            _baseline(master)


class TestTheFingerprint:
    def test_unset_leaves_it_as_it_was(self, master):
        cfg = _baseline(master)
        bare = copy.deepcopy(cfg)

        assert pipeline_fingerprint(lb._apply_device_override(cfg), ["a"]) == (
            pipeline_fingerprint(bare, ["a"])
        )

    def test_the_override_adds_no_term_of_its_own(self, master, monkeypatch):
        """The cache an overridden run writes is the cache a config saying
        "cpu" writes: nothing records that the device came from outside.
        """
        edited = _baseline(master)
        for section in ("extract", "model", "task", "runner"):
            edited[section]["device"] = "cpu"
        monkeypatch.setenv(lb.DEVICE_ENV, "cpu")

        overridden = _baseline(master)

        assert pipeline_fingerprint(overridden, ["a"]) == (
            pipeline_fingerprint(edited, ["a"])
        )
        assert lb.DEVICE_ENV not in pipeline_fingerprint(overridden, ["a"])[1]


class TestTheCommandLine:
    def _run(self, monkeypatch, **kwargs) -> dict:
        seen: dict = {}

        def run(dataset_key, model_key, config):
            seen.update(
                lb._build_pipeline_config(dataset_key, model_key, config)
            )

        monkeypatch.setitem(
            lb.DATASETS["mihic"], "generate_fn", lambda config: None
        )
        monkeypatch.setattr(lb, "_extract_features", lambda **kwargs: None)
        monkeypatch.setattr(lb, "_run_benchmark", run)
        lb.benchmark(
            dataset="mihic",
            model="tiny_backbone",
            config_path=CONFIGS / "master.yaml",
            **kwargs,
        )
        return seen

    def test_device_reaches_the_pipeline_config(self, monkeypatch):
        cfg = self._run(monkeypatch, device="cpu")

        assert cfg["extract"]["device"] == "cpu"
        assert cfg["runner"]["device"] == "cpu"

    def test_without_it_the_config_decides(self, monkeypatch):
        cfg = self._run(monkeypatch)

        assert cfg["extract"]["device"] == "cuda"

    def test_an_unknown_device_is_a_usage_error(self, monkeypatch):
        with pytest.raises(typer.BadParameter, match="cpu, mps, cuda"):
            self._run(monkeypatch, device="tpu")
