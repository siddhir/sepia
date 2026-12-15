"""Provenance records what data a run read.

Hashing only the provider's `path` would miss most of it: the
metadata-backed cohorts have no such file, hancock and hancock_survival
keep their manifest under `dataset.splits_path`, and the external sets
are read by their own configs. So the record covers the dataset
metadata, `dataset.splits_path`, the ids each split actually drew, every
external block, and the `pipeline_fingerprint` stamped in each features
file.
"""

import hashlib
import json

import numpy as np
import pandas as pd
import pytest

import sepia.benchmark as sepia_benchmark
from sepia.benchmark import build_dataset
from sepia.datasets.base import BaseDataset
from sepia.datasets.benchmark import (
    CrossDatasetBenchmarkDataset,
    KFoldBenchmarkDataset,
    SplitBenchmarkDataset,
)
from sepia.logging import (
    _capture_dataset_metadata,
    _capture_split_manifest,
    capture_features_file,
    capture_split_identity,
)
from sepia.storage.hdf5 import HDF5FeaturesStorage
from sepia.utils import BuildContext, sample_digest

_SPLITS = ("train", "val", "test")


def _digest(ids) -> dict:
    ids = sorted(ids)
    return {
        "n": len(ids),
        "sha256": hashlib.sha256("\n".join(ids).encode()).hexdigest(),
    }


def _her2_cohort(directory, n: int) -> dict[str, list[str]]:
    """A metadata.csv as `generate_her2_ihc_40x` writes it; returns the split ids."""
    directory.mkdir(parents=True, exist_ok=True)
    rows = [
        {
            "id": f"t{i}",
            "class": "1+" if i % 2 else "0",
            "split": _SPLITS[i % 3],
            "image_path": f"t{i}.png",
        }
        for i in range(n)
    ]
    pd.DataFrame(rows).to_csv(directory / "metadata.csv", index=False)
    return {s: [r["id"] for r in rows if r["split"] == s] for s in _SPLITS}


def _her2_config(directory, provider: str = "DatasetSplitProvider") -> dict:
    return {
        "dataset": {
            "source": "sepia.datasets.her2_ihc_40x",
            "type": "HER2IHC40xDataset",
            "data_dir": str(directory),
            "metadata_path": str(directory / "metadata.csv"),
        },
        "splits_provider": {
            "source": "sepia.splits.provider",
            "type": provider,
            "dataset": {},
        },
        "dataset_benchmark": {
            "source": "sepia.datasets.benchmark",
            "type": "SplitBenchmarkDataset",
            "dataset": {},
            "splits": {},
        },
    }


class _Tiles(BaseDataset):
    def list_samples(self) -> list[dict]:
        return [{"sample_id": f"s{i}"} for i in range(10)]

    def load_data(self, idx: int) -> dict:
        return {"image": np.zeros((2, 2, 3), np.uint8)}


# ==============================================================================
# The files a split comes from
# ==============================================================================


class TestSplitsPathIsTheManifest:
    def test_dataset_splits_path_is_hashed(self, tmp_path):
        """The hancock cohorts: a `DatasetSplitProvider` over a
        dataset that reads `dataset.splits_path`.
        """
        manifest = tmp_path / "splits.json"
        manifest.write_text(json.dumps({"splits": {"train": ["001"]}}))

        out = _capture_split_manifest({
            "dataset": {"splits_path": str(manifest)},
            "splits_provider": {"type": "DatasetSplitProvider"},
        })

        assert out["split_manifest_path"] == str(manifest)
        assert (
            out["split_manifest_sha256"]
            == hashlib.sha256(manifest.read_bytes()).hexdigest()
        )

    def test_an_all_samples_provider_reads_no_manifest(self, tmp_path):
        manifest = tmp_path / "splits.json"
        manifest.write_text("{}")

        out = _capture_split_manifest({
            "dataset": {"splits_path": str(manifest)},
            "splits_provider": {"type": "AllSamplesTestProvider"},
        })

        assert out["split_manifest_path"] is None


class TestDatasetMetadataIsHashed:
    def test_metadata_path(self, tmp_path):
        _her2_cohort(tmp_path, 6)
        metadata = tmp_path / "metadata.csv"

        out = _capture_dataset_metadata(_her2_config(tmp_path))

        assert out["dataset_metadata_path"] == str(metadata)
        assert (
            out["dataset_metadata_sha256"]
            == hashlib.sha256(metadata.read_bytes()).hexdigest()
        )

    def test_data_dir_and_metadata_name(self, tmp_path):
        (tmp_path / "meta.csv").write_text("patient_id\n001\n")

        out = _capture_dataset_metadata({
            "dataset": {"data_dir": str(tmp_path), "metadata_name": "meta.csv"}
        })

        assert out["dataset_metadata_path"] == str(tmp_path / "meta.csv")
        assert out["dataset_metadata_sha256"] is not None

    def test_none_rather_than_an_error(self, tmp_path):
        assert _capture_dataset_metadata(None)["dataset_metadata_path"] is None
        missing = _capture_dataset_metadata({
            "dataset": {"metadata_path": str(tmp_path / "nope.csv")}
        })
        assert missing["dataset_metadata_sha256"] is None


# ==============================================================================
# The ids the run actually drew
# ==============================================================================


class TestSplitIdentity:
    def test_metadata_backed_cohort(self, tmp_path):
        """her2_ihc_40x, mihic, lysto_256: the split column of
        metadata.csv, through `DatasetSplitProvider`.
        """
        expected = _her2_cohort(tmp_path, 9)
        ctx = BuildContext(_her2_config(tmp_path))
        build_dataset(context=ctx)

        identity = capture_split_identity(ctx.get("dataset_benchmark"))

        assert identity["folds"] == [
            {"fold": None, **{s: _digest(expected[s]) for s in _SPLITS}}
        ]
        assert identity["external"] == {}

    def test_splits_path_cohort_records_the_restricted_ids(self, tmp_path):
        """hancock: the manifest lists five train/val patients, the endpoint
        excludes two, and the digest is of what the run kept.
        """
        rows = [
            ("001", 0.0),
            ("002", 1.0),
            ("003", float("nan")),
            ("004", 1.0),
            ("005", float("nan")),
            ("006", 0.0),
        ]
        pd.DataFrame([
            {"patient_id": p, "image_dir": p, "recurrence_3y_label": y}
            for p, y in rows
        ]).to_csv(tmp_path / "metadata.csv", index=False)
        manifest = tmp_path / "splits.json"
        manifest.write_text(
            json.dumps({
                "splits": {
                    "train": ["001", "002", "003"],
                    "val": ["004", "005"],
                    "test": ["006"],
                }
            })
        )
        config = {
            "dataset": {
                "source": "sepia.datasets.hancock",
                "type": "HancockDataset",
                "data_dir": str(tmp_path),
                "label_column": "recurrence_3y_label",
                "splits_path": str(manifest),
            },
            "splits_provider": _her2_config(tmp_path)["splits_provider"],
            "dataset_benchmark": _her2_config(tmp_path)["dataset_benchmark"],
        }
        ctx = BuildContext(config)
        build_dataset(context=ctx)

        identity = capture_split_identity(ctx.get("dataset_benchmark"))

        assert identity["folds"][0]["train"] == _digest(["001", "002"])
        assert identity["folds"][0]["val"] == _digest(["004"])
        assert identity["folds"][0]["test"] == _digest(["006"])
        assert _capture_split_manifest(config)["split_manifest_path"] == str(
            manifest
        )

    def test_every_kfold_fold(self):
        folds = [
            {"fold_idx": 0, "train": ["s0", "s1", "s2"], "val": ["s3"]},
            {"fold_idx": 1, "train": ["s0", "s3", "s2"], "val": ["s1"]},
        ]
        test = ["s6", "s7", "s8", "s9"]
        dataset = KFoldBenchmarkDataset(
            dataset=_Tiles(), folds=folds, splits={"test": test}
        )

        identity = capture_split_identity(dataset)

        assert identity["folds"] == [
            {
                "fold": i,
                "train": _digest(fold["train"]),
                "val": _digest(fold["val"]),
                # The fixed test set, the same for every fold.
                "test": _digest(test),
            }
            for i, fold in enumerate(folds)
        ]

    def test_nested_folds_record_their_own_test_set(self):
        folds = [
            {
                "fold_idx": 0,
                "outer_fold": 0,
                "train": ["s2", "s3"],
                "val": ["s4"],
                "test": ["s0", "s1"],
            },
            {
                "fold_idx": 1,
                "outer_fold": 1,
                "train": ["s0", "s1"],
                "val": ["s4"],
                "test": ["s2", "s3"],
            },
        ]
        dataset = KFoldBenchmarkDataset(dataset=_Tiles(), folds=folds)

        identity = capture_split_identity(dataset)

        assert [f["test"] for f in identity["folds"]] == [
            _digest(["s0", "s1"]),
            _digest(["s2", "s3"]),
        ]

    def test_external_block(self, tmp_path):
        primary = SplitBenchmarkDataset(
            dataset=_Tiles(),
            splits={"train": ["s0", "s1"], "val": ["s2"], "test": ["s3"]},
        )
        ext_ids = _her2_cohort(tmp_path, 5)
        ext_config = _her2_config(tmp_path, provider="AllSamplesTestProvider")
        ext_ctx = BuildContext(ext_config)
        build_dataset(context=ext_ctx)
        dataset = CrossDatasetBenchmarkDataset(
            train_val_dataset=primary,
            test_datasets={"ext": ext_ctx.get("dataset_benchmark")},
        )

        identity = capture_split_identity(dataset, {"ext": ext_config})

        block = identity["external"]["ext"]
        assert block["test"] == _digest(sum(ext_ids.values(), []))
        assert block["dataset_metadata_path"] == str(tmp_path / "metadata.csv")
        assert block["dataset_metadata_sha256"] is not None
        assert block["split_manifest_path"] is None
        # The primary's own test split is scored as `internal_test`.
        assert identity["folds"][0]["test"] == _digest(["s3"])

    def test_a_failure_is_recorded_not_raised(self):
        class _Broken:
            available_splits = ["train"]
            outer_folds = None
            is_kfold = False

            def get_split(self, split, fold=None):
                raise KeyError("boom")

        assert "error" in capture_split_identity(_Broken())

    def test_the_digest_is_the_fingerprints(self):
        """One sample set digests the same in the split identity and in the
        feature-cache fingerprint's `samples` term.
        """
        from leaderboard.models.extract_features import pipeline_fingerprint

        canonical = pipeline_fingerprint({}, sample_ids=["b", "a"])[1]

        assert json.loads(canonical)["samples"] == sample_digest(["a", "b"])


# ==============================================================================
# The features files
# ==============================================================================


class TestFeaturesFile:
    def test_records_the_stamped_fingerprint(self, tmp_path):
        from leaderboard.models.extract_features import (
            CacheStamp,
            pipeline_fingerprint,
        )

        path = tmp_path / "features.h5"
        storage = HDF5FeaturesStorage(path)
        CacheStamp(storage, {"dataset_key": "her2_ihc_40x"}, ["a"]).write()

        record = capture_features_file(storage, path)

        assert record["path"] == str(path)
        assert (
            record["pipeline_fingerprint"]
            == pipeline_fingerprint({"dataset_key": "her2_ihc_40x"}, ["a"])[0]
        )
        assert "torch" in record["extraction_library_versions"]
        assert record["created_at"] is not None

    def test_an_unstamped_file_records_none(self, tmp_path):
        path = tmp_path / "features.h5"

        record = capture_features_file(HDF5FeaturesStorage(path), path)

        assert record["pipeline_fingerprint"] is None


class TestRunBenchmarkRecordsWhatItRead:
    """End to end through `sepia.benchmark.run_benchmark`, with the Runner
    stubbed out: the logger it hands the Runner carries the features
    fingerprints of the primary and external files and the split identity.
    """

    @pytest.fixture
    def run(self, tmp_path, monkeypatch):
        from leaderboard.models.extract_features import CacheStamp

        storage_blocks = {
            "storage": {
                "source": "sepia.storage.hdf5",
                "type": "HDF5FeaturesStorage",
            },
            "dataset_features": {
                "source": "sepia.datasets.features",
                "type": "FeaturesDataset",
                "dataset": {},
                "storage": {},
            },
        }
        splits, paths = {}, {}
        for key in ("her2_ihc_40x", "ext"):
            splits[key] = _her2_cohort(tmp_path / key, 6)
            paths[key] = tmp_path / f"{key}.h5"
            ids = sum(splits[key].values(), [])
            storage = HDF5FeaturesStorage(paths[key])
            storage.save_batch(ids, [np.zeros(4, np.float32) for _ in ids])
            CacheStamp(storage, {"dataset_key": key}, ids).write()
            storage.close()

        config = {
            **_her2_config(tmp_path / "her2_ihc_40x"),
            **storage_blocks,
            "dataloader": {
                "source": "sepia.runner",
                "type": "DataloaderConfig",
                "batch_size": 2,
            },
            "optimizer": {
                "source": "sepia.runner",
                "type": "OptimizerConfig",
                "optimizer_class": "AdamW",
                "lr": 1e-3,
            },
            "runner": {
                "source": "sepia.runner",
                "type": "RunnerConfig",
                "max_epochs": 1,
                "nb_steps": 1,
            },
            "head": {"in_features": 4, "nb_classes": 2},
            "task": {
                "source": "sepia.tasks.tile_classification",
                "type": "TileClassificationTask",
                "device": "cpu",
                "head_config": {},
            },
            "model": {
                "source": "sepia.model.offline",
                "type": "OfflineModel",
                "task": {},
            },
            "benchmark_logger": {
                "source": "sepia.logging",
                "type": "BenchmarkLogger",
                "experiment_name": "run",
            },
        }
        ext_config = {
            **_her2_config(tmp_path / "ext", provider="AllSamplesTestProvider"),
            **storage_blocks,
        }

        seen: dict = {}

        class _Runner:
            def __init__(self, **kwargs):
                seen.update(kwargs)

            def run(self):
                pass

        monkeypatch.setattr(sepia_benchmark, "Runner", _Runner)
        sepia_benchmark.run_benchmark(
            config=config,
            output_dir=tmp_path / "out",
            features_path=paths["her2_ihc_40x"],
            external_test_configs={"ext": ext_config},
            external_test_features_paths={"ext": paths["ext"]},
        )
        return seen["logger"]._provenance, splits

    def test_features_fingerprints(self, run):
        from leaderboard.models.extract_features import pipeline_fingerprint

        provenance, splits = run
        files = provenance["features_files"]
        for key, record in (
            ("her2_ihc_40x", files["primary"]),
            ("ext", files["external"]["ext"]),
        ):
            ids = sum(splits[key].values(), [])
            assert (
                record["pipeline_fingerprint"]
                == pipeline_fingerprint({"dataset_key": key}, ids)[0]
            )

    def test_split_identity(self, run):
        provenance, splits = run
        identity = provenance["split_identity"]

        assert identity["folds"][0]["train"] == _digest(
            splits["her2_ihc_40x"]["train"]
        )
        assert identity["external"]["ext"]["test"] == _digest(
            sum(splits["ext"].values(), [])
        )
        assert provenance["dataset_metadata_sha256"] is not None
