from pathlib import Path

import pytest
import yaml

from scripts.setup.configs import (
    ConfigPatchError,
    patch_master_use_fake,
    patch_model_device,
    patch_model_pin_memory,
    verify_dataset_config,
)


class TestVerifyDatasetConfig:
    """`make setup` checks the dataset configs instead of rewriting them.

    Writing this machine's absolute data and manifest paths into every
    client config would leave the tree dirty, and a submit script refuses a
    dirty tree.
    """

    @staticmethod
    def _repo(tmp_path):
        configs = tmp_path / "leaderboard" / "configs" / "datasets"
        configs.mkdir(parents=True)
        manifest = tmp_path / "data" / "in" / "x" / "splits.json"
        manifest.parent.mkdir(parents=True)
        manifest.write_text("{}")
        return configs, manifest

    def test_accepts_the_portable_shape(self, tmp_path):
        configs, manifest = self._repo(tmp_path)
        config = configs / "x_2_client.yaml"
        config.write_text(
            "dataset:\n"
            "  # data_dir: !output datasets/x_fake\n"
            "  data_dir: !output datasets/x\n"
            "splits_provider:\n"
            "  path: !path ../../../data/in/x/splits.json\n"
        )
        assert (
            verify_dataset_config(
                config, output_subdir="datasets/x", manifest_path=manifest
            )
            == []
        )

    def test_refuses_a_literal_data_dir(self, tmp_path):
        configs, manifest = self._repo(tmp_path)
        config = configs / "x_2_client.yaml"
        config.write_text(
            "dataset:\n"
            "  data_dir: /lustre/fsn1/someone/datasets/x\n"
            "splits_provider:\n"
            "  path: !path ../../../data/in/x/splits.json\n"
        )
        (problem,) = verify_dataset_config(
            config, output_subdir="datasets/x", manifest_path=manifest
        )
        assert "!output datasets/x" in problem

    def test_refuses_another_download(self, tmp_path):
        configs, _ = self._repo(tmp_path)
        config = configs / "x_2_client.yaml"
        config.write_text("dataset:\n  data_dir: !output datasets/y\n")
        (problem,) = verify_dataset_config(
            config, output_subdir="datasets/x", manifest_path=None
        )
        assert "datasets/y" in problem

    def test_refuses_an_absolute_manifest(self, tmp_path):
        configs, manifest = self._repo(tmp_path)
        config = configs / "x_2_client.yaml"
        config.write_text(
            "dataset:\n"
            "  data_dir: !output datasets/x\n"
            "  splits_path: /lustre/other/clone/data/in/x/splits.json\n"
        )
        (problem,) = verify_dataset_config(
            config, output_subdir="datasets/x", manifest_path=manifest
        )
        assert "dataset.splits_path" in problem and "!path" in problem

    def test_refuses_the_wrong_committed_manifest(self, tmp_path):
        configs, manifest = self._repo(tmp_path)
        other = manifest.with_name("splits_old.json")
        other.write_text("{}")
        config = configs / "x_2_client.yaml"
        config.write_text(
            "dataset:\n"
            "  data_dir: !output datasets/x\n"
            "folds_provider:\n"
            "  path: !path ../../../data/in/x/splits_old.json\n"
        )
        (problem,) = verify_dataset_config(
            config, output_subdir="datasets/x", manifest_path=manifest
        )
        assert "splits_old.json" in problem

    def test_refuses_a_manifest_the_spec_does_not_have(self, tmp_path):
        configs, _ = self._repo(tmp_path)
        config = configs / "x_2_client.yaml"
        config.write_text(
            "dataset:\n"
            "  data_dir: !output datasets/x\n"
            "splits_provider:\n"
            "  path: !path ../../../data/in/x/splits.json\n"
        )
        (problem,) = verify_dataset_config(
            config, output_subdir="datasets/x", manifest_path=None
        )
        assert "DatasetSpec has none" in problem


class TestPatchMasterUseFake:
    def test_flips_use_fake_to_false(self, tmp_path):
        config_path = tmp_path / "master.yaml"
        config_path.write_text("use_fake: true\n\nmihic:\n  configs: []\n")

        patch_master_use_fake(config_path, use_fake=False)

        assert config_path.read_text().startswith("use_fake: false\n")

    def test_is_idempotent(self, tmp_path):
        config_path = tmp_path / "master.yaml"
        config_path.write_text("use_fake: false\n\nmihic:\n  configs: []\n")

        patch_master_use_fake(config_path, use_fake=False)

        assert config_path.read_text().startswith("use_fake: false\n")

    def test_leaves_an_already_correct_file_unwritten(self, tmp_path):
        """The committed master.yaml already says `use_fake: false`."""
        config_path = tmp_path / "master.yaml"
        config_path.write_text("use_fake: false\n")
        config_path.chmod(0o444)  # a write would raise

        patch_master_use_fake(config_path, use_fake=False)


class TestPatchModelDevice:
    def test_replaces_only_the_anchor_definition_line(self, tmp_path):
        config_path = tmp_path / "tiny_backbone_client.yaml"
        config_path.write_text(
            'device: &device "cuda"  # Modify device here.\n'
            "\n"
            "extract:\n"
            "  device: *device\n"
            "  batch_size: 32\n"
            "\n"
            "task:\n"
            "  device: *device\n"
            "\n"
            "runner:\n"
            "  device: *device\n"
        )

        patch_model_device(config_path, "cpu")

        text = config_path.read_text()
        assert text.startswith('device: &device "cpu"  # Modify device here.\n')
        # Alias lines are untouched -- when parsed by PyYAML at
        # benchmark-run time, *device resolves fresh from the (now
        # patched) anchor, so all three still correctly follow it.
        assert text.count("device: *device") == 3

    def test_raises_when_device_line_not_found(self, tmp_path):
        config_path = tmp_path / "no_device.yaml"
        config_path.write_text("something_else: 1\n")

        with pytest.raises(ConfigPatchError):
            patch_model_device(config_path, "cpu")


class TestPatchModelPinMemory:
    def test_replaces_pin_memory_true_with_false(self, tmp_path):
        config_path = tmp_path / "model.yaml"
        config_path.write_text(
            "dataloader:\n  pin_memory: true\n  num_workers: 16\n"
        )

        patch_model_pin_memory(config_path, pin_memory=False)

        text = config_path.read_text()
        assert "  pin_memory: false\n" in text
        assert "  num_workers: 16" in text

    def test_raises_when_pin_memory_line_not_found(self, tmp_path):
        config_path = tmp_path / "no_pin_memory.yaml"
        config_path.write_text("dataloader:\n  num_workers: 16\n")

        with pytest.raises(ConfigPatchError):
            patch_model_pin_memory(config_path, pin_memory=False)


class TestAgainstRealRepoConfig:
    """Regression test for the anchor/alias-corruption bug found while
    planning this script: a naive ruamel.yaml load-mutate-dump on this
    exact file detached `device: &device "cuda"` from its three `*device`
    aliases, silently leaving them on the stale value. This patches a copy
    of the real file and asserts PyYAML resolves all four consistently.
    """

    def test_patched_tiny_backbone_config_parses_consistently(self, tmp_path):
        real_path = (
            Path(__file__).resolve().parents[2]
            / "leaderboard"
            / "configs"
            / "models"
            / "tiny_backbone_client.yaml"
        )
        config_path = tmp_path / "tiny_backbone_client.yaml"
        config_path.write_text(real_path.read_text())

        patch_model_device(config_path, "cpu")
        patch_model_pin_memory(config_path, pin_memory=False)

        data = yaml.safe_load(config_path.read_text())
        assert data["device"] == "cpu"
        assert data["extract"]["device"] == "cpu"
        assert data["task"]["device"] == "cpu"
        assert data["runner"]["device"] == "cpu"
        assert data["dataloader"]["pin_memory"] is False
