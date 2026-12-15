"""
Unit tests for leaderboard/benchmark.py's external-test-dataset config wiring.

`_build_dataset_config` alone never merges the model's client YAML, so an
external test dataset's `dataset.model_transform` would stay the unset
`null` placeholder every `_1_reference.yaml` declares ("to be overridden
in model client config"). `deepliif_bc_256_20X`'s native 256x256 images fed
straight into `uni2h` (patch size 14, expects the model's resize
transform) crash with `AssertionError: Input height (256) should be
divisible by patch size (14)`. `_build_external_test_config` therefore
copies `model_transform` from the primary config for online models, as it
copies `storage` for offline/feature-based ones.
"""

from pathlib import Path

from leaderboard.benchmark import (
    _build_external_test_config,
    _build_extraction_config,
    _get_external_test_keys,
)

_CONFIG = {
    "deepliif_bc_256_20X": {
        "configs": [
            "leaderboard/configs/datasets/deepliif_bc_256_20X_1_reference.yaml",
            "leaderboard/configs/datasets/deepliif_bc_256_20X_2_client.yaml",
        ]
    },
}

_EXTRACTION_CONFIG = {
    "adel": {
        "configs": [
            "leaderboard/configs/datasets/adel_1_reference.yaml",
            "leaderboard/configs/datasets/adel_2_client.yaml",
        ]
    },
    "tiny_backbone": {
        "configs": ["leaderboard/configs/models/tiny_backbone_client.yaml"]
    },
}


class TestBuildExternalTestConfig:
    def test_inherits_model_transform_from_primary_config(self):
        config_model = {
            "dataset": {
                "model_transform": {
                    "source": "sepia.transforms.structural",
                    "type": "Resize",
                    "target_size": [224, 224],
                }
            }
        }

        ext_config = _build_external_test_config(
            ext_test_key="deepliif_bc_256_20X",
            config=_CONFIG,
            config_model=config_model,
        )

        assert ext_config["dataset"]["model_transform"] == {
            "source": "sepia.transforms.structural",
            "type": "Resize",
            "target_size": [224, 224],
        }

    def test_external_set_reads_at_its_own_tile_target_size(self):
        """The primary's transform arrives already retargeted to the
        primary's pin; the external set's own `tile_target_size` must win,
        or its declared size would never be applied.
        """
        config_model = {
            "dataset": {
                "model_transform": {
                    "source": "sepia.transforms.base",
                    "type": "Compose",
                    "transforms": [
                        {
                            "source": "sepia.transforms.structural",
                            "type": "ResizeToPatchGrid",
                            "patch_size": 14,
                            "optimal_size": 512,  # the primary's pin
                        }
                    ],
                }
            }
        }

        ext_config = _build_external_test_config(
            ext_test_key="deepliif_bc_256_20X",
            config=_CONFIG,
            config_model=config_model,
        )

        resize = ext_config["dataset"]["model_transform"]["transforms"][0]
        assert resize["optimal_size"] == ext_config["tile_target_size"]
        assert resize["patch_size"] == 14
        # And the primary's own transform was not rewritten in place.
        primary = config_model["dataset"]["model_transform"]["transforms"][0]
        assert primary["optimal_size"] == 512

    def test_deepliif_bc_is_read_at_the_deepliif_scale(self):
        ext_config = _build_external_test_config(
            ext_test_key="deepliif_bc_256_20X",
            config=_CONFIG,
            config_model={"dataset": {}},
        )
        assert ext_config["tile_target_size"] == 256

    def test_inherits_storage_from_primary_config(self):
        config_model = {
            "storage": {
                "source": "sepia.storage.hdf5",
                "type": "HDF5FeaturesStorage",
                "path": "dummy",
            }
        }

        ext_config = _build_external_test_config(
            ext_test_key="deepliif_bc_256_20X",
            config=_CONFIG,
            config_model=config_model,
        )

        assert ext_config["storage"] == config_model["storage"]

    def test_leaves_model_transform_unset_when_primary_has_none(self):
        # e.g. offline/feature-based pipelines with no `dataset.model_transform`
        # key at all -- must not raise a KeyError.
        ext_config = _build_external_test_config(
            ext_test_key="deepliif_bc_256_20X", config=_CONFIG, config_model={}
        )

        # deepliif_bc_256_20X_1_reference.yaml's own unset placeholder is left untouched.
        assert ext_config["dataset"]["model_transform"] is None

    def test_overrides_splits_provider_to_all_samples_test(self):
        ext_config = _build_external_test_config(
            ext_test_key="deepliif_bc_256_20X", config=_CONFIG, config_model={}
        )

        assert ext_config["splits_provider"] == {
            "source": "sepia.splits.provider",
            "type": "AllSamplesTestProvider",
        }


def test_external_test_selector_is_explicit_and_keeps_declaration_order():
    from leaderboard.benchmark import _load_leaderboard_config

    master = _load_leaderboard_config(Path("leaderboard/configs/master.yaml"))
    assert _get_external_test_keys("adel", master) == [
        "her2match",
        "her2_scanner_gt450",
        "her2_scanner_at2",
    ]
    master["external_test_selection"] = ["her2match"]
    assert _get_external_test_keys("adel", master) == ["her2match"]


class TestBuildExtractionConfig:
    """
    `_extract_features`'s recursive call extracts an external test
    dataset's own features. A bare `_build_pipeline_config` would use that
    dataset's own default folds_provider/splits_provider, while evaluation
    (`_build_external_test_config`) always forces `AllSamplesTestProvider`,
    pulling every sample in metadata.csv. Any external-test-dataset sample
    present in metadata.csv but absent from that dataset's own
    `data/in/<name>/splits.json` would then be evaluated but never
    extracted, crashing with
    `KeyError: Sample ... not found in .../features.h5` for every model
    that trains on adel (or any dataset declaring an external_test_dataset).
    `_build_extraction_config`'s `force_all_samples_test` makes extraction
    use the same population evaluation will use.
    """

    def test_default_does_not_force_all_samples_test_provider(self):
        config_model = _build_extraction_config(
            dataset_key="adel",
            model_key="tiny_backbone",
            config=_EXTRACTION_CONFIG,
        )

        # adel's own CV setup (folds_provider/KFoldBenchmarkDataset)
        # is left untouched when not extracting as an external test dataset.
        assert "splits_provider" not in config_model
        assert config_model["folds_provider"]["type"] == "JsonFoldProvider"

    def test_force_all_samples_test_overrides_splits_provider(self):
        config_model = _build_extraction_config(
            dataset_key="adel",
            model_key="tiny_backbone",
            config=_EXTRACTION_CONFIG,
            force_all_samples_test=True,
        )

        assert config_model["splits_provider"] == {
            "source": "sepia.splits.provider",
            "type": "AllSamplesTestProvider",
        }

    def test_force_all_samples_test_keeps_model_fields_needed_for_extraction(
        self,
    ):
        # Unlike _build_external_test_config's dataset-only output,
        # extraction needs the full model-merged pipeline config (the
        # model's backbone block, extract batch size, ...).
        config_model = _build_extraction_config(
            dataset_key="adel",
            model_key="tiny_backbone",
            config=_EXTRACTION_CONFIG,
            force_all_samples_test=True,
        )

        assert config_model["backbone"]["type"] == "TinyBackbone"
        assert config_model["extract"]["batch_size"] == 32


class TestDefaultDatasets:
    """`benchmark` without `--dataset` runs the registered datasets, not every
    dataset entry: iterating those would run the external-only sets
    (deepliif_bc_256_20X, her2match) as primaries.
    """

    def test_default_is_the_dataset_registry(self):
        from leaderboard.benchmark import _default_dataset_keys
        from leaderboard.registry import DATASETS

        keys = _default_dataset_keys()

        assert sorted(keys) == sorted(DATASETS)
        assert "deepliif_bc_256_20X" not in keys and "her2match" not in keys

    def test_every_default_key_has_a_master_block(self):
        from pathlib import Path

        from leaderboard.benchmark import (
            _default_dataset_keys,
            _load_leaderboard_config,
        )

        master = _load_leaderboard_config(
            Path(__file__).resolve().parents[2]
            / "leaderboard"
            / "configs"
            / "master.yaml"
        )

        assert all(key in master for key in _default_dataset_keys())
