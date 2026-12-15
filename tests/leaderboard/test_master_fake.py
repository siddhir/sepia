"""`master_fake.yaml` runs synthetic data, and stays what its builder writes.

A first run (clone, `make install`, one dataset on synthetic data on a
laptop) needs `use_fake`, each `data_dir` moved to its `_fake` directory,
the CPU and unpinned memory, with no edit of a tracked file.
`master_fake.yaml` does all four and is generated (`python -m
leaderboard.configs.build_master_fake`), so these tests hold the committed
files to the builder and the builder to what a synthetic run needs.
"""

import json

import pytest

import leaderboard.benchmark as lb
from leaderboard import registry
from leaderboard.configs import build_master_fake
from leaderboard.datasets import DATASETS
from leaderboard.models import MODELS
from sepia.utils import REPO_ROOT, Path, resolve_output_dir

CONFIGS = REPO_ROOT / "leaderboard" / "configs"


@pytest.fixture(scope="module")
def master():
    return lb._load_leaderboard_config(CONFIGS / "master.yaml")


@pytest.fixture(scope="module")
def fake():
    return lb._load_leaderboard_config(CONFIGS / "master_fake.yaml")


@pytest.fixture(autouse=True)
def _no_device_override(monkeypatch):
    monkeypatch.delenv(lb.DEVICE_ENV, raising=False)


class TestTheCommittedFilesAreGenerated:
    def test_every_file_matches_the_builder(self):
        stale = [
            path.relative_to(REPO_ROOT).as_posix()
            for path, text in build_master_fake.render().items()
            if not path.exists() or path.read_text() != text
        ]
        assert not stale, (
            f"{stale} differ from what the builder writes: run "
            "`python -m leaderboard.configs.build_master_fake` and commit "
            "the result."
        )

    @pytest.mark.parametrize(
        "dataset", sorted(build_master_fake.FAKE_MANIFESTS)
    )
    def test_every_split_is_filled_and_disjoint(self, dataset):
        """Train, val and test alike: an empty split would pass the sync
        test and stop the run, and an id in two splits would leak.
        """
        spec = build_master_fake.FAKE_MANIFESTS[dataset]
        manifest = json.loads((REPO_ROOT / spec.repo_path).read_text())
        folds = (
            manifest["k_folds"]["folds"]
            if "k_folds" in manifest
            else [manifest["splits"]]
        )
        for fold in folds:
            splits = {k: fold[k] for k in ("train", "val", "test") if k in fold}
            assert {"train", "val"} <= set(splits), sorted(fold)
            assert all(splits.values()), {k: len(v) for k, v in splits.items()}
            ids = [i for split in splits.values() for i in split]
            assert len(ids) == len(set(ids))


class TestEveryDatasetIsSynthetic:
    @pytest.mark.parametrize(
        "dataset", sorted(k for k in DATASETS if k in registry.DATASETS)
    )
    def test_fake_and_apart_from_the_real_download(self, master, fake, dataset):
        """A fake run reuses whatever its `data_dir` holds, so one pointed
        at a real download would score the real data, under `use_fake:
        true` (leaderboard/datasets/synthetic.py).
        """
        real = lb._build_dataset_config(dataset, master)
        cfg = lb._build_dataset_config(dataset, fake)

        assert cfg["use_fake"] is True
        data_dir = Path(cfg["dataset"]["data_dir"])
        assert data_dir.name.endswith("_fake")
        assert data_dir == Path(f"{real['dataset']['data_dir']}_fake")
        assert data_dir.is_relative_to(resolve_output_dir())

    @pytest.mark.parametrize("dataset", sorted(registry.DATASETS))
    def test_its_runs_are_kept_off_the_board(self, fake, dataset):
        """`leaderboard.ranking` excludes a run whose recorded config says
        `use_fake: true`, whatever its layers.
        """
        from leaderboard.ranking import result_exclusion_reason

        cfg = lb._build_dataset_config(dataset, fake)
        payload = {"provenance": {"config": cfg}}

        assert result_exclusion_reason(payload) == (
            "use_fake: true (synthetic data)"
        )

    def test_an_offline_external_test_set_keeps_every_sample(self, fake):
        """Its features are extracted for the whole cohort and scored with
        `AllSamplesTestProvider`, so a subsample would leave evaluation
        asking for samples never extracted.
        """
        from leaderboard.configs.build_master_fake import (
            offline_external_test_sets,
        )

        skipped = offline_external_test_sets(fake)
        assert skipped
        for key in skipped:
            layers = [Path(layer).name for layer in fake[key]["configs"]]
            assert "_dataset.yaml" not in layers, key
            assert f"{key}_fake.yaml" in layers, key

    def test_the_fake_manifests_replace_the_real_ones(self, fake):
        for key, spec in build_master_fake.FAKE_MANIFESTS.items():
            cfg = lb._build_dataset_config(key, fake)
            assert Path(cfg[spec.block][spec.key]) == (
                REPO_ROOT / spec.repo_path
            ), key

    @pytest.mark.parametrize(
        "dataset", sorted(k for k in DATASETS if k in registry.DATASETS)
    )
    def test_every_manifest_it_reads_is_a_fake_one(self, fake, dataset):
        """A manifest of real sample ids stops a synthetic run at the
        split, so every dataset of the board reads a fake one.
        """
        cfg = lb._build_dataset_config(dataset, fake)
        for key, value in lb._manifest_paths(cfg):
            assert Path(str(value)).is_relative_to(
                REPO_ROOT / build_master_fake.FAKE_INPUTS
            ), (
                f"{dataset}: {key} = {value} lists real ids; add the "
                "dataset to build_master_fake.FAKE_MANIFESTS"
            )


class TestEveryModelRunsOnTheCpu:
    @pytest.mark.parametrize("model", sorted(MODELS))
    def test_on_the_cpu_unpinned_and_offline(self, fake, model):
        cfg = lb._build_pipeline_config("mihic", model, fake)

        for section in ("extract", "task", "runner"):
            assert cfg[section]["device"] == "cpu", (model, section)
        assert cfg["extract"]["pin_memory"] is False
        assert cfg["dataloader"]["pin_memory"] is False
        assert cfg["benchmark_logger"]["use_wandb"] is False

    @pytest.mark.parametrize(
        "dataset", ["cish", "hancock", "deepliif_bc_256_20X"]
    )
    def test_without_worker_processes(self, fake, dataset):
        """Torch refuses a `multiprocessing_context` without workers, and
        hancock's, deepliif_bc_256_20X's and others' configs set one.
        """
        cfg = lb._build_pipeline_config(dataset, "tiny_backbone", fake)

        assert cfg["extract"]["num_workers"] == 0
        assert cfg["dataloader"]["num_workers"] == 0
        assert cfg["dataloader"]["multiprocessing_context"] is None

    def test_the_device_override_still_wins(self, fake, monkeypatch):
        monkeypatch.setenv(lb.DEVICE_ENV, "mps")

        cfg = lb._build_pipeline_config("mihic", "tiny_backbone", fake)

        for section in ("extract", "task", "runner"):
            assert cfg[section]["device"] == "mps"

    def test_the_real_masters_are_untouched(self, master):
        """The fake layers reach no real run: master.yaml's configs still
        say cuda, as every benchmark job expects.
        """
        cfg = lb._build_pipeline_config("mihic", "tiny_backbone", master)

        assert cfg["use_fake"] is False
        assert cfg["extract"]["device"] == "cuda"
        assert not any(
            "fake" in Path(layer).name
            for entry in ("dataset_entry", "model_entry")
            for layer in cfg[entry]["configs"]
        )
