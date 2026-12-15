"""The offline feature cache is keyed by `{dataset}/{model}/{extract_mode}`
only. `CacheStamp.check` stamps a new cache with a hash of the resolved
pipeline and refuses to resume a populated cache whose stamp is missing or
different -- the "feature-cache resume trap" that silently reused
pre-`tile_target_size` vectors.
"""

import json
import shutil
from pathlib import Path

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader, Dataset

from leaderboard.models.backbone import autocast_dtype
from leaderboard.models.extract_features import (
    ALLOW_STALE_FEATURES_ENV,
    CacheStamp,
    extract_features,
    pipeline_fingerprint,
)
from leaderboard.models.model_objects import ModelObjects
from sepia.storage.hdf5 import HDF5FeaturesStorage


def _check(storage, path, config, sample_ids=None, tile_counts=None) -> str:
    """`CacheStamp.check` for one config, as extraction calls it."""
    return CacheStamp(storage, config, sample_ids, tile_counts).check(path)


def _config(optimal_size: int = 256, extract_mode: str = "cls") -> dict:
    return {
        "dataset": {
            "model_transform": {
                "type": "Compose",
                "transforms": [
                    {
                        "type": "ResizeToPatchGrid",
                        "patch_size": 14,
                        "optimal_size": optimal_size,
                    },
                    {"type": "Normalize", "mean": [0.5] * 3, "std": [0.5] * 3},
                ],
            }
        },
        "extract": {"extract_mode": extract_mode},
        "tile_target_size": optimal_size,
    }


class TestPipelineFingerprint:
    def test_changes_with_resolution_and_extract_mode(self):
        base, _ = pipeline_fingerprint(_config())
        assert base != pipeline_fingerprint(_config(optimal_size=512))[0]
        assert base != pipeline_fingerprint(_config(extract_mode="concat"))[0]

    def test_stable_under_key_order(self):
        a = _config()
        b = {k: a[k] for k in reversed(list(a))}
        assert pipeline_fingerprint(a)[0] == pipeline_fingerprint(b)[0]


class TestCheckCacheFingerprint:
    def test_empty_cache_is_stamped_and_accepted(self, tmp_path):
        path = tmp_path / "features.h5"
        storage = HDF5FeaturesStorage(path)
        _check(storage, path, _config())
        stored = storage.get_metadata()[CacheStamp.FINGERPRINT]
        assert stored == pipeline_fingerprint(_config())[0]

    def test_same_pipeline_resumes(self, tmp_path):
        path = tmp_path / "features.h5"
        storage = HDF5FeaturesStorage(path)
        _check(storage, path, _config())
        storage.save_batch(["s0"], [np.zeros((8,), dtype=np.float32)])
        _check(storage, path, _config())  # no raise

    def test_different_pipeline_is_refused(self, tmp_path, monkeypatch):
        monkeypatch.delenv(ALLOW_STALE_FEATURES_ENV, raising=False)
        path = tmp_path / "features.h5"
        storage = HDF5FeaturesStorage(path)
        _check(storage, path, _config(optimal_size=224))
        storage.save_batch(["s0"], [np.zeros((8,), dtype=np.float32)])
        with pytest.raises(RuntimeError, match="different pipeline"):
            _check(storage, path, _config(optimal_size=512))

    def test_unstamped_populated_cache_is_refused(self, tmp_path, monkeypatch):
        """A populated cache without a stamp cannot be tied to any
        pipeline, so it must not be resumed.
        """
        monkeypatch.delenv(ALLOW_STALE_FEATURES_ENV, raising=False)
        path = tmp_path / "features.h5"
        storage = HDF5FeaturesStorage(path)
        storage.save_batch(["s0"], [np.zeros((8,), dtype=np.float32)])
        with pytest.raises(RuntimeError, match="MISSING"):
            _check(storage, path, _config())

    def test_env_override_downgrades_to_warning(self, tmp_path, monkeypatch):
        monkeypatch.setenv(ALLOW_STALE_FEATURES_ENV, "1")
        path = tmp_path / "features.h5"
        storage = HDF5FeaturesStorage(path)
        storage.save_batch(["s0"], [np.zeros((8,), dtype=np.float32)])
        _check(storage, path, _config())  # no raise


class TestFingerprintCoversTheModelAndTheData:
    """The model is its registry key, hashed as a term of its own (the code
    digest covers its file); the data are the extracted ids and tile
    counts: her2match was re-tiled from 15,216 to 12,943 tiles without a
    path change.
    """

    def test_changes_with_the_model_key(self):
        a, b = _config(), _config()
        a["model_key"] = "uni"
        b["model_key"] = "uni2h"

        assert json.loads(pipeline_fingerprint(a)[1])["model_key"] == "uni"
        assert pipeline_fingerprint(a)[0] != pipeline_fingerprint(b)[0]

    def test_changes_with_the_extracted_samples(self):
        before = pipeline_fingerprint(_config(), sample_ids=["s1", "s2"])[0]
        after = pipeline_fingerprint(_config(), sample_ids=["s1", "s3"])[0]

        assert before != after
        assert (
            before
            == pipeline_fingerprint(_config(), sample_ids=["s2", "s1"])[0]
        )

    def test_a_cache_of_other_samples_is_refused(self, tmp_path, monkeypatch):
        monkeypatch.delenv(ALLOW_STALE_FEATURES_ENV, raising=False)
        path = tmp_path / "features.h5"
        storage = HDF5FeaturesStorage(path)
        _check(storage, path, _config(), sample_ids=["s1"])
        storage.save_batch(["s1"], [np.zeros(4, np.float32)])

        with pytest.raises(RuntimeError):
            _check(storage, path, _config(), sample_ids=["s1", "s2"])

    def test_the_extraction_config_records_the_model_key(self):
        """Stamped by `_build_extraction_config`, not inferred from the cache
        path; the run's own config (`_build_pipeline_config`) carries no
        model term.
        """
        from leaderboard.benchmark import (
            _build_extraction_config,
            _build_pipeline_config,
            _load_leaderboard_config,
        )
        from tests.leaderboard.test_hp_search_uniform import CONFIG_DIR

        master = _load_leaderboard_config(CONFIG_DIR.parent / "master.yaml")
        extraction = _build_extraction_config(
            dataset_key="her2_ihc_40x", model_key="h0_mini", config=master
        )
        pipeline = _build_pipeline_config("her2_ihc_40x", "h0_mini", master)

        assert extraction["model_key"] == "h0_mini"
        assert json.loads(pipeline_fingerprint(extraction)[1])["model_key"] == (
            "h0_mini"
        )
        for key in ("model_key", "model_identity", "revision"):
            assert key not in pipeline
        assert (
            extraction["dataset_key"]
            == pipeline["dataset_key"]
            == "her2_ihc_40x"
        )


class TestFingerprintIdentifiesTheDataset:
    """Ids and tile counts survive a re-download at a new pin, and an
    image-mode cohort has no other content term: without the dataset's
    identity, a cache would resume onto vectors of the old pixels as
    "matched".
    """

    def _config(self, data_dir: Path, **dataset) -> dict:
        config = _config()
        config["dataset"].update({"data_dir": data_dir, **dataset})
        return config

    def _record(self, data_dir: Path, revision: str) -> None:
        from leaderboard.models.extract_features import DATASET_REVISION_FILE

        data_dir.mkdir(parents=True, exist_ok=True)
        (data_dir / DATASET_REVISION_FILE).write_text(f"{revision}\n")

    def test_the_file_is_the_one_the_downloads_write(self):
        from leaderboard.models.extract_features import DATASET_REVISION_FILE
        from scripts.hub_revisions import REVISION_FILE

        assert DATASET_REVISION_FILE == REVISION_FILE

    def test_changes_with_the_recorded_hub_revision(self, tmp_path):
        self._record(tmp_path / "a", "a" * 40)
        self._record(tmp_path / "b", "b" * 40)
        ids = ["s1", "s2"]

        a = pipeline_fingerprint(self._config(tmp_path / "a"), ids)
        b = pipeline_fingerprint(self._config(tmp_path / "b"), ids)

        assert a[0] != b[0]
        assert json.loads(a[1])["dataset_identity"] == {
            "hub_revision": "a" * 40
        }

    def test_the_same_copy_on_two_machines_matches(self, tmp_path):
        self._record(tmp_path / "lustre", "a" * 40)
        self._record(tmp_path / "laptop", "a" * 40)

        here = pipeline_fingerprint(self._config(tmp_path / "lustre"))
        there = pipeline_fingerprint(self._config(tmp_path / "laptop"))

        assert here == there
        assert str(tmp_path) not in here[1]

    def test_an_off_hub_cohort_is_identified_by_its_metadata(self, tmp_path):
        metadata = tmp_path / "metadata.csv"
        metadata.write_text("id,split\nx,train\ny,test\n")
        config = self._config(tmp_path, metadata_path=str(metadata))
        before = pipeline_fingerprint(config)

        metadata.write_text("id,split\ny,test\nx,train\n")
        reordered = pipeline_fingerprint(config)
        metadata.write_text("id,split\nx,train\ny,val\n")
        changed = pipeline_fingerprint(config)

        assert before == reordered
        assert before[0] != changed[0]
        assert (
            json.loads(before[1])["dataset_identity"]["metadata_csv"]["rows"]
            == 2
        )

    def test_metadata_defaults_to_the_data_dir(self, tmp_path):
        (tmp_path / "metadata.csv").write_text("id\nx\n")

        identity = json.loads(pipeline_fingerprint(self._config(tmp_path))[1])[
            "dataset_identity"
        ]

        assert identity["metadata_csv"]["rows"] == 1

    def test_the_recorded_revision_wins(self, tmp_path):
        (tmp_path / "metadata.csv").write_text("id\nx\n")
        self._record(tmp_path, "c" * 40)

        identity = json.loads(pipeline_fingerprint(self._config(tmp_path))[1])[
            "dataset_identity"
        ]

        assert identity == {"hub_revision": "c" * 40}

    def test_a_directory_with_neither_file_is_warned_about(self, tmp_path):
        """The identity is null then, and the fingerprint carried that
        without a word. Warned, not refused, each time the fingerprint is
        computed (a few times per extraction: no state is kept to say it
        once).
        """
        from loguru import logger

        data_dir = tmp_path / "cohort"
        data_dir.mkdir()
        messages: list[str] = []
        sink = logger.add(lambda m: messages.append(str(m)), level="WARNING")
        try:
            pipeline_fingerprint(_config())
            assert messages == []
            first = pipeline_fingerprint(self._config(data_dir))
            pipeline_fingerprint(self._config(data_dir))
        finally:
            logger.remove(sink)

        assert json.loads(first[1])["dataset_identity"] is None
        assert len(messages) == 2
        assert str(data_dir) in messages[0]
        assert "make verify-datasets" in messages[0]

    def test_a_re_download_at_a_new_pin_is_refused(self, tmp_path, monkeypatch):
        monkeypatch.delenv(ALLOW_STALE_FEATURES_ENV, raising=False)
        data_dir = tmp_path / "cohort"
        self._record(data_dir, "a" * 40)
        path = tmp_path / "features.h5"
        storage = HDF5FeaturesStorage(path)
        config = self._config(data_dir)
        _check(storage, path, config, sample_ids=["s1"])
        storage.save_batch(["s1"], [np.zeros(4, np.float32)])

        self._record(data_dir, "b" * 40)

        with pytest.raises(RuntimeError, match="different pipeline"):
            _check(storage, path, config, sample_ids=["s1"])

    def test_the_run_records_the_identity(self, tmp_path):
        from sepia.logging import capture_features_file

        self._record(tmp_path / "cohort", "d" * 40)
        path = tmp_path / "features.h5"
        storage = HDF5FeaturesStorage(path)
        CacheStamp(storage, self._config(tmp_path / "cohort"), ["s1"]).write()

        assert json.loads(
            storage.get_metadata()[CacheStamp.DATASET_IDENTITY]
        ) == {"hub_revision": "d" * 40}
        assert capture_features_file(storage, path)["dataset_identity"] == {
            "hub_revision": "d" * 40
        }


class TestFingerprintCoversTheWholePipeline:
    """The dataset-side transforms, the dataset key and class and the
    autocast dtype are inside the fingerprint; outside it, a change to any
    of them would resume onto the old vectors.
    """

    def _with_dataset(self, **dataset) -> dict:
        config = _config()
        config["dataset"].update({
            "source": "sepia.datasets.her2_ihc_40x",
            "type": "HER2IHC40xDataset",
            "initial_transform": {
                "type": "StructuralTransform",
                "target_size": [224, 224],
            },
            "final_transform": {"type": "TaskTransform"},
            **dataset,
        })
        config["dataset_key"] = "her2_ihc_40x"
        config["extract"]["device"] = "cuda"
        return config

    def test_changes_with_the_initial_transform(self):
        a = self._with_dataset()
        b = self._with_dataset(
            initial_transform={
                "type": "StructuralTransform",
                "target_size": [512, 512],
            }
        )

        assert pipeline_fingerprint(a)[0] != pipeline_fingerprint(b)[0]

    def test_changes_with_the_final_transform(self):
        a = self._with_dataset()
        b = self._with_dataset(final_transform={"type": "Other"})

        assert pipeline_fingerprint(a)[0] != pipeline_fingerprint(b)[0]

    def test_ignores_the_label_map(self):
        # The label processor never touches the image the encoder sees.
        def with_labels(label_to_idx):
            return self._with_dataset(
                final_transform={
                    "type": "TaskTransform",
                    "transform": {"type": "Permute"},
                    "label_processor": {
                        "type": "LabelEncoderTransform",
                        "label_to_idx": label_to_idx,
                    },
                }
            )

        a = with_labels({"0": 0, "1+": 1})
        b = with_labels({"0": 0, "1+": 1, "2+": 2})

        assert pipeline_fingerprint(a)[0] == pipeline_fingerprint(b)[0]

    def test_changes_with_the_dataset_key_and_class(self):
        base = pipeline_fingerprint(self._with_dataset())[0]
        other_key = self._with_dataset()
        other_key["dataset_key"] = "mihic"
        other_class = self._with_dataset(type="MIHICDataset")

        assert base != pipeline_fingerprint(other_key)[0]
        assert base != pipeline_fingerprint(other_class)[0]

    def test_changes_with_the_autocast_dtype(self):
        """The encoders autocast to float16 on `device == "cuda"` only, so
        a CPU extraction holds float32 vectors.
        """
        gpu = self._with_dataset()
        cpu = self._with_dataset()
        cpu["extract"]["device"] = "cpu"

        assert autocast_dtype("cuda") == "float16"
        assert json.loads(pipeline_fingerprint(gpu)[1])["autocast_dtype"] == (
            "float16"
        )
        assert (
            json.loads(pipeline_fingerprint(cpu)[1])["autocast_dtype"] is None
        )
        assert pipeline_fingerprint(gpu)[0] != pipeline_fingerprint(cpu)[0]

    def test_only_the_encoders_autocast(self):
        """The fingerprint hashes `autocast_dtype(device)`, the rule the two
        encoders apply. A model file that autocast on its own would move
        the vectors without moving that term, so the model files stay
        device-free: `backbone.py` is the one place that autocasts.
        """
        models = Path(__file__).resolve().parents[3] / "leaderboard" / "models"
        autocasting = sorted(
            path.relative_to(models).as_posix()
            for path in models.glob("**/*.py")
            if "torch.autocast(" in path.read_text()
        )

        assert autocasting == ["backbone.py"]


class TestLibraryVersionsSitBesideTheFingerprint:
    def test_stamped_as_their_own_attribute(self, tmp_path):
        from importlib import metadata

        path = tmp_path / "features.h5"
        storage = HDF5FeaturesStorage(path)
        _check(storage, path, _config())

        versions = json.loads(storage.get_metadata()[CacheStamp.VERSIONS])
        assert versions["torch"] == metadata.version("torch")
        assert "torch" not in pipeline_fingerprint(_config())[1]


# ==============================================================================
# resume_mode: skip and overwrite
# ==============================================================================


class _Tiles(Dataset):
    def __init__(self, sample_ids):
        self.sample_ids = list(sample_ids)

    def __len__(self):
        return len(self.sample_ids)

    def __getitem__(self, idx):
        return {
            "sample_id": self.sample_ids[idx],
            "image": torch.full((3, 2, 2), float(idx)),
        }


class _Encoder(torch.nn.Module):
    """Mean pixel times `scale`; raises on batch `crash_on` (1-based)."""

    def __init__(self, scale: float = 1.0, crash_on: int | None = None):
        super().__init__()
        self.scale = scale
        self.crash_on = crash_on
        self.calls = 0

    def forward(self, x):
        self.calls += 1
        if self.crash_on is not None and self.calls >= self.crash_on:
            raise RuntimeError("simulated crash")
        return x.mean(dim=(1, 2, 3), keepdim=False)[:, None] * self.scale


def _extract(path, sample_ids, resume_mode, encoder, optimal_size=256):
    config = _config(optimal_size=optimal_size)
    config["extract"].update({"resume_mode": resume_mode, "batch_size": 2})
    storage = HDF5FeaturesStorage(path)
    extract_features(
        features_path=path,
        config_dataset={"extraction_mode": "image", "image_key": "image"},
        config_model=config,
        objects=ModelObjects(
            model=encoder,
            device="cpu",
            dataloader=DataLoader(_Tiles(sample_ids), batch_size=2),
            storage=storage,
        ),
    )
    return storage


class TestSkipChecksTheFingerprint:
    def test_skip_refuses_a_cache_of_another_pipeline(
        self, tmp_path, monkeypatch
    ):
        """`skip` checks the fingerprint too; returning before any check
        would train on whatever the file holds.
        """
        monkeypatch.delenv(ALLOW_STALE_FEATURES_ENV, raising=False)
        path = tmp_path / "features.h5"
        _extract(path, ["a", "b"], "resume", _Encoder(), optimal_size=224)

        with pytest.raises(RuntimeError, match="different pipeline"):
            _extract(path, ["a", "b"], "skip", _Encoder(), optimal_size=512)

    def test_skip_keeps_a_matching_cache_untouched(self, tmp_path):
        path = tmp_path / "features.h5"
        _extract(path, ["a", "b"], "resume", _Encoder(scale=1.0))

        encoder = _Encoder(scale=2.0)
        storage = _extract(path, ["a", "b"], "skip", encoder)

        assert encoder.calls == 0
        assert sorted(storage.list_samples()) == ["a", "b"]

    def test_skip_extracts_into_an_empty_cache(self, tmp_path):
        path = tmp_path / "features.h5"

        storage = _extract(path, ["a", "b", "c"], "skip", _Encoder())

        assert sorted(storage.list_samples()) == ["a", "b", "c"]
        assert (
            storage.get_metadata()[CacheStamp.FINGERPRINT]
            == pipeline_fingerprint(_config(), ["a", "b", "c"])[0]
        )


class TestOverwriteStampsOnlyWhenDone:
    def test_a_crash_then_resume_is_refused(self, tmp_path, monkeypatch):
        """Overwrite stamps the new fingerprint only after extracting:
        stamped before, a crash halfway would leave a file claiming the new
        pipeline over the old vectors, and `resume` would reuse them
        silently.
        """
        monkeypatch.delenv(ALLOW_STALE_FEATURES_ENV, raising=False)
        path = tmp_path / "features.h5"
        ids = ["a", "b", "c", "d"]
        _extract(path, ids, "resume", _Encoder(), optimal_size=224)

        with pytest.raises(RuntimeError, match="simulated crash"):
            _extract(
                path, ids, "overwrite", _Encoder(crash_on=2), optimal_size=512
            )

        storage = HDF5FeaturesStorage(path)
        # The first batch landed, the old vectors are gone, and no stamp
        # claims the file is complete.
        assert sorted(storage.list_samples()) == ["a", "b"]
        assert CacheStamp.FINGERPRINT not in storage.get_metadata()
        with pytest.raises(RuntimeError, match="MISSING"):
            _extract(path, ids, "resume", _Encoder(), optimal_size=512)

    def test_a_completed_overwrite_is_stamped_and_resumable(self, tmp_path):
        path = tmp_path / "features.h5"
        _extract(path, ["a", "b"], "resume", _Encoder(), optimal_size=224)

        storage = _extract(
            path, ["a", "b"], "overwrite", _Encoder(), optimal_size=512
        )

        assert (
            storage.get_metadata()[CacheStamp.FINGERPRINT]
            == pipeline_fingerprint(_config(optimal_size=512), ["a", "b"])[0]
        )
        _extract(path, ["a", "b"], "resume", _Encoder(), optimal_size=512)

    def test_ids_the_new_run_does_not_produce_are_removed(self, tmp_path):
        path = tmp_path / "features.h5"
        _extract(path, ["a", "b", "old"], "resume", _Encoder())

        storage = _extract(path, ["a", "b"], "overwrite", _Encoder())

        assert sorted(storage.list_samples()) == ["a", "b"]


# ==============================================================================
# Slide mode: tile counts in the fingerprint
# ==============================================================================


class _Slides(Dataset):
    """A slide-mode dataset: `tiles[slide_id]` tiles of 2x2 pixels each."""

    def __init__(self, tiles: dict[str, int]):
        self.tiles = dict(tiles)
        self.sample_ids = list(tiles)
        self.tile_dataset_calls = 0

    def __len__(self):
        return len(self.sample_ids)

    def __getitem__(self, idx):
        raise NotImplementedError

    def get_id_from_index(self, idx):
        return self.sample_ids[idx]

    def get_tile_count(self, idx):
        return self.tiles[self.sample_ids[idx]]

    def get_tile_dataset(self, idx, transform=None):
        self.tile_dataset_calls += 1
        n = self.tiles[self.sample_ids[idx]]
        return [{"image": torch.full((3, 2, 2), float(i))} for i in range(n)]

    def get_inference_transform(self):
        return None


class _SlidesWithoutFooter(_Slides):
    """A slide dataset with no cheap count: the tiles are counted."""

    def __getattribute__(self, name):
        if name == "get_tile_count":
            raise AttributeError(name)
        return super().__getattribute__(name)


def _extract_slides(path, tiles, resume_mode="resume", encoder=None):
    config = _config()
    config["extract"].update({"resume_mode": resume_mode, "batch_size": 4})
    dataset = _Slides(tiles)
    storage = HDF5FeaturesStorage(path)
    extract_features(
        features_path=path,
        config_dataset={"extraction_mode": "slide", "image_key": "image"},
        config_model=config,
        objects=ModelObjects(
            model=encoder or _Encoder(),
            device="cpu",
            dataloader=DataLoader(dataset, batch_size=1),
            storage=storage,
        ),
    )
    return storage


class TestSlideModeHashesTheTileCounts:
    """The sample term hashes tile counts as well as slide ids: with slide
    ids only, a cohort re-tiled over the same slides (her2match's 15,216-
    and 12,943-tile tilings) would resume onto the old vectors.
    """

    def test_a_re_tiling_changes_the_fingerprint(self):
        ids = ["s1", "s2"]
        before = pipeline_fingerprint(_config(), ids, {"s1": 10, "s2": 5})[0]
        after = pipeline_fingerprint(_config(), ids, {"s1": 9, "s2": 5})[0]
        reordered = pipeline_fingerprint(_config(), ids, {"s2": 5, "s1": 10})

        assert before != after
        assert before == reordered[0]
        assert json.loads(reordered[1])["tile_counts"]["tiles"] == 15
        # Image mode carries no counts.
        assert (
            json.loads(pipeline_fingerprint(_config(), ids)[1])["tile_counts"]
            is None
        )

    def test_a_re_tiled_cohort_is_refused(self, tmp_path, monkeypatch):
        monkeypatch.delenv(ALLOW_STALE_FEATURES_ENV, raising=False)
        path = tmp_path / "features.h5"
        storage = _extract_slides(path, {"s1": 3, "s2": 2})
        assert storage.load_batch(["s1"])["s1"].shape == (3, 1)

        with pytest.raises(RuntimeError, match="different pipeline"):
            _extract_slides(path, {"s1": 2, "s2": 2})
        # The same tiling resumes.
        _extract_slides(path, {"s1": 3, "s2": 2})

    def test_counts_come_from_the_footer_when_the_dataset_has_one(self):
        from leaderboard.models.extract_features import slide_tile_counts

        with_footer = _Slides({"s1": 3, "s2": 1})
        without = _SlidesWithoutFooter({"s1": 3, "s2": 1})

        assert slide_tile_counts(with_footer) == {"s1": 3, "s2": 1}
        assert with_footer.tile_dataset_calls == 0
        assert slide_tile_counts(without) == {"s1": 3, "s2": 1}
        assert without.tile_dataset_calls == 2

    def test_a_dataset_view_delegates_the_count(self):
        from sepia.datasets.base import BaseDatasetView

        parent = _Slides({"s1": 3, "s2": 1, "s3": 7})
        view = BaseDatasetView(parent, indices=[2, 0], sample_ids=["s3", "s1"])

        assert [view.get_tile_count(i) for i in range(2)] == [7, 3]


# ==============================================================================
# The extraction code digest
# ==============================================================================


def _hashed_copy(tmp_path, monkeypatch) -> Path:
    """A copy of every file a model's `extraction_code_digest` can hash
    (every model's folder, the shared files and `MODELS`), which the digest
    then reads instead of the checkout.
    """
    from leaderboard.models import MODELS
    from leaderboard.models import extract_features as module

    root = tmp_path / "repo"
    names = {"leaderboard/models/__init__.py"}
    for key in MODELS:
        names |= set(module._extraction_code_paths(key))
    for name in names:
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(module._REPO_ROOT / name, root / name)
    monkeypatch.setattr(module, "_REPO_ROOT", root)
    return root


def _edit(root: Path, path: str, old: str, new: str) -> None:
    text = (root / path).read_text()
    assert text.count(old) == 1, (path, old)
    (root / path).write_text(text.replace(old, new))


def _digest_after_editing(
    tmp_path, monkeypatch, path, old, new, key=None
) -> str:
    """`extraction_code_digest(key)` over `_hashed_copy`, with the one `old`
    in `path` replaced by `new`.
    """
    from leaderboard.models import extract_features as module

    _edit(_hashed_copy(tmp_path, monkeypatch), path, old, new)
    return module.extraction_code_digest(key)


#: A builder token and a comment-only edit, in hoptimus0's model file.
_BUILDER = ("leaderboard/models/hoptimus0/model.py", "init_values=1e-5")


class TestExtractionCodeDigest:
    """The code that turns a tile into a stored vector is hashed whole, file
    by file, per model: the shared extraction code (`EXTRACTION_CODE_FILES`)
    and the model's own folder. No hand-kept list of units, no version to
    bump, no accepted-digest table.
    """

    def test_the_digest_is_in_the_fingerprint(self):
        from leaderboard.models.extract_features import extraction_code_digest

        config = _config()
        config["model_key"] = "uni"
        source = json.loads(pipeline_fingerprint(config)[1])

        assert source["extraction_code_digest"] == extraction_code_digest("uni")
        assert extraction_code_digest("uni") != extraction_code_digest("uni2h")

    def test_a_one_token_change_in_a_builder_moves_its_digest(
        self, tmp_path, monkeypatch
    ):
        from leaderboard.models.extract_features import extraction_code_digest

        base = extraction_code_digest("hoptimus0")
        edited = _digest_after_editing(
            tmp_path,
            monkeypatch,
            _BUILDER[0],
            _BUILDER[1],
            "init_values=1e-6",
            key="hoptimus0",
        )

        assert edited != base

    def test_a_comment_only_edit_does_not(self, tmp_path, monkeypatch):
        from leaderboard.models.extract_features import extraction_code_digest

        base = extraction_code_digest("hoptimus0")
        edited = _digest_after_editing(
            tmp_path,
            monkeypatch,
            _BUILDER[0],
            '"""The backbone, on the CPU, with its Hub weights."""',
            '"""The backbone, reworded."""\n    # A new comment.',
            key="hoptimus0",
        )

        assert edited == base

    def test_another_models_folder_moves_no_other_digest(
        self, tmp_path, monkeypatch
    ):
        from leaderboard.models import MODELS
        from leaderboard.models import extract_features as module

        before = {k: module.extraction_code_digest(k) for k in MODELS}
        _edit(
            _hashed_copy(tmp_path, monkeypatch),
            _BUILDER[0],
            _BUILDER[1],
            "init_values=1e-6",
        )
        after = {k: module.extraction_code_digest(k) for k in MODELS}

        assert [k for k in MODELS if before[k] != after[k]] == ["hoptimus0"]

    def test_a_new_model_moves_no_existing_digest(self, tmp_path, monkeypatch):
        """The five edits of a new model: its folder and the `MODELS` lines
        touch no file another model's digest reads.
        """
        from leaderboard.models import MODELS
        from leaderboard.models import extract_features as module

        before = {k: module.extraction_code_digest(k) for k in MODELS}
        root = _hashed_copy(tmp_path, monkeypatch)
        (root / "leaderboard/models/new_model_in_a_test").mkdir(parents=True)
        (root / "leaderboard/models/new_model_in_a_test/model.py").write_text(
            'HF_REPO = "foo-org/foo-vit-l"\n'
        )
        init = root / "leaderboard/models/__init__.py"
        init.write_text(
            init.read_text()
            + "from .new_model_in_a_test import model as new_model_in_a_test\n"
        )

        assert {k: module.extraction_code_digest(k) for k in MODELS} == before
        assert "leaderboard/models/new_model_in_a_test/model.py" in (
            module._extraction_code_paths("new_model_in_a_test")
        )

    def test_a_shared_file_moves_every_digest(self, tmp_path, monkeypatch):
        from leaderboard.models import MODELS
        from leaderboard.models import extract_features as module

        before = {k: module.extraction_code_digest(k) for k in MODELS}
        _edit(
            _hashed_copy(tmp_path, monkeypatch),
            "leaderboard/models/backbone.py",
            'return "float16" if device == "cuda" else None',
            'return "bfloat16" if device == "cuda" else None',
        )
        after = {k: module.extraction_code_digest(k) for k in MODELS}

        assert all(before[k] != after[k] for k in MODELS)

    def test_it_covers_the_set_and_is_path_ordered(self):
        from leaderboard.models import extract_features as module

        paths = module._extraction_code_paths("tiny_backbone")

        assert paths == sorted(paths)
        for path in (
            "leaderboard/models/backbone.py",
            "leaderboard/models/extract_features.py",
            "leaderboard/models/tiny_backbone/model.py",
            "leaderboard/models/tiny_backbone/tiny_backbone.py",
            "sepia/features/extract.py",
            "sepia/transforms/structural.py",
            "sepia/datasets/base.py",
            "sepia/datasets/slide_tile.py",
            "sepia/utils.py",
        ):
            assert path in paths, path
        assert "leaderboard/models/__init__.py" not in paths
        assert not [p for p in paths if p.startswith("leaderboard/models/uni")]
        assert not [p for p in paths if p.startswith("sepia/heads/")]

    def test_comments_and_docstrings_do_not_count_but_code_does(self):
        from leaderboard.models.extract_features import _normalised_source

        base = 'def f(x):\n    """Doc."""\n    return x[:, 1:]\n'
        commented = (
            "# header\n\ndef f(x):\n"
            '    """Another doc,\n    two lines."""\n'
            "    # why\n    return x[:, 1:]  # trailing\n"
        )
        changed = 'def f(x):\n    """Doc."""\n    return x[:, 5:]\n'

        assert _normalised_source(base) == _normalised_source(commented)
        assert _normalised_source(base) != _normalised_source(changed)

    def test_f_strings_hash_as_their_source(self):
        """Python 3.12 tokenizes an f-string into parts; the hash must not
        depend on the interpreter CI happens to run.
        """
        from leaderboard.models.extract_features import _normalised_source

        source = 'y = f"a{x!r:>3}{{b}}" + f"{f\'{z}\'}"\n'
        assert _normalised_source(source) == source.strip()

    @pytest.mark.parametrize(
        "path, old, new",
        [
            (
                "sepia/datasets/base.py",
                "sample_index=0",
                "sample_index=1",
            ),
            (
                "sepia/datasets/base.py",
                "image, _ = self.model_transform(image, None)",
                "image = image",
            ),
            (
                "sepia/datasets/base.py",
                "sample = self.apply_data_transform(sample=sample)",
                "pass",
            ),
            ("sepia/utils.py", "return cls(**config)", "return cls()"),
        ],
    )
    def test_the_transform_assembly_is_hashed(
        self, tmp_path, monkeypatch, path, old, new
    ):
        """How a tile's transforms are composed (`get_inference_transform`,
        the image-mode `__getitem__` chain) and the builders that turn the
        configs into objects.
        """
        from leaderboard.models.extract_features import extraction_code_digest

        base = extraction_code_digest()

        assert _digest_after_editing(tmp_path, monkeypatch, path, old, new) != (
            base
        )


_IMAGE_READERS = (
    "sepia/datasets/mihic.py",
    "sepia/datasets/her2_ihc_40x.py",
    "sepia/datasets/lysto.py",
)
_SLIDE_READERS = (
    "sepia/datasets/adel.py",
    "sepia/datasets/her2match.py",
    "sepia/datasets/msk_lung_pdl1.py",
    "sepia/datasets/impress_her2.py",
    "sepia/datasets/hancock.py",
    "sepia/datasets/dlbcl_morph.py",
)


class TestTheReadersDecodeIsHashed:
    """An image-mode cohort decodes its pixels in the reader's `load_data`
    and a slide-mode one picks its tile bytes in `get_tile_dataset`. Those
    methods are inside the hashed code; outside it, flipping every mihic
    tile would move no digest and the old caches would resume as "matched".
    """

    @pytest.mark.parametrize(
        "path, old, new",
        [
            # The decode of each image-mode reader.
            *(
                (
                    path,
                    'Image.open(image_path).convert("RGB")',
                    'Image.open(image_path).convert("RGB")'
                    ".transpose(Image.FLIP_LEFT_RIGHT)",
                )
                for path in _IMAGE_READERS
            ),
            # The parquet column each slide-mode reader's tiles come from.
            *(
                (
                    path,
                    'tile_bytes = [row["bytes"] for row in table["image"]',
                    'tile_bytes = [row["bytes"] for row in table["mask"]',
                )
                for path in _SLIDE_READERS
            ),
            # The view hands the slide loop the parent's slide.
            (
                "sepia/datasets/base.py",
                "return self.parent.get_tile_dataset(parent_idx, transform)",
                "return self.parent.get_tile_dataset(idx, transform)",
            ),
        ],
    )
    def test_a_pixel_edit_moves_the_digest(
        self, tmp_path, monkeypatch, path, old, new
    ):
        from leaderboard.models.extract_features import extraction_code_digest

        base = extraction_code_digest()
        edited = _digest_after_editing(tmp_path, monkeypatch, path, old, new)

        assert edited != base, (path, new)

    def test_a_split_edit_moves_it_too(self, tmp_path, monkeypatch):
        """The price of a rule with no manual list: a split or label edit in
        a reader refuses the old caches as well.
        """
        from leaderboard.models.extract_features import extraction_code_digest

        base = extraction_code_digest()
        edited = _digest_after_editing(
            tmp_path,
            monkeypatch,
            "sepia/datasets/mihic.py",
            'splits: dict = {"train": [], "val": [], "test": []}',
            'splits: dict = {"train": [], "test": []}',
        )

        assert edited != base

    def test_every_offline_cohorts_reader_is_hashed(self):
        """Offline readers are covered by the shared extraction digest;
        the HER2 reader is covered by its dedicated tile-cache digest.
        """
        import yaml

        from leaderboard.datasets import DATASETS
        from leaderboard.models.extract_features import _extraction_code_paths
        from sepia.utils import REPO_ROOT, CustomLoader

        offline = [k for k, e in DATASETS.items() if "extraction_mode" in e]
        assert len(offline) >= 10
        hashed = _extraction_code_paths()
        for key in offline:
            config = (
                REPO_ROOT
                / "leaderboard"
                / "configs"
                / "datasets"
                / f"{key}_1_reference.yaml"
            )
            with open(config) as f:
                dataset = yaml.load(f, Loader=CustomLoader)["dataset"]
            module_path = dataset["source"].replace(".", "/")
            package_init = REPO_ROOT / module_path / "__init__.py"
            path = (
                f"{module_path}/__init__.py"
                if package_init.is_file()
                else f"{module_path}.py"
            )
            if key.startswith("her2_scanner_"):
                # The HER2 package is stamped in its own tile-cache digest;
                # including it in the shared digest would invalidate every
                # existing model's unrelated feature cache.
                assert path not in hashed, (key, path)
            else:
                assert path in _IMAGE_READERS + _SLIDE_READERS, (key, path)
                assert path in hashed, (key, path)


# ==============================================================================
# Session stamps
# ==============================================================================


def _sessions(storage) -> list[dict]:
    return json.loads(storage.get_metadata()[CacheStamp.SESSIONS])


class TestSessionStamps:
    """Each writing session leaves a stamp, so a cache started on one GPU
    and resumed on another does not read the same as a clean one.
    """

    def test_a_crash_and_resume_leave_two_stamps(self, tmp_path, monkeypatch):
        from leaderboard.models import extract_features as module

        path = tmp_path / "features.h5"
        ids = ["a", "b", "c", "d"]
        monkeypatch.delenv(ALLOW_STALE_FEATURES_ENV, raising=False)
        monkeypatch.setenv("BENCH_GIT_COMMIT", "1" * 40)
        monkeypatch.setattr(module, "_gpu_name", lambda device: "A100")
        with pytest.raises(RuntimeError, match="simulated crash"):
            _extract(path, ids, "resume", _Encoder(crash_on=2))

        monkeypatch.setenv("BENCH_GIT_COMMIT", "2" * 40)
        monkeypatch.setattr(module, "_gpu_name", lambda device: "V100")
        storage = _extract(path, ids, "resume", _Encoder())

        first, second = _sessions(storage)
        assert first["git_commit"] == "1" * 40
        assert first["git_commit_source"] == "env"
        assert first["gpu"] == "A100"
        assert first["fingerprint_status"] == "new"
        # Died halfway: started, never finished.
        assert first["finished_at"] is None
        assert first["samples_written"] is None
        assert second["gpu"] == "V100"
        assert second["git_commit"] == "2" * 40
        assert second["fingerprint_status"] == "matched"
        assert second["samples_before"] == 2
        assert second["samples_written"] == 2
        assert second["finished_at"] is not None
        # The machine's hostname is not recorded.
        assert "host" not in first
        assert "host" not in second
        assert second["allow_stale_features"] is False
        assert (
            second["pipeline_fingerprint"]
            == storage.get_metadata()[CacheStamp.FINGERPRINT]
        )

    def test_120_sessions_keep_the_newest_50_and_count_the_rest(
        self, tmp_path, monkeypatch
    ):
        # One JSON-list attribute grows by a stamp per writing session, and a
        # compact HDF5 attribute holds at most 64 KiB under HDF5 1.x: about
        # the 100th session's write would fail. The locked h5py bundles HDF5
        # 2.0, which takes larger ones, so the cap is enforced here.
        from leaderboard.models import extract_features as module
        from sepia.logging import capture_features_file

        class _CompactAttrs(HDF5FeaturesStorage):
            def set_metadata(self, metadata):
                for key, value in metadata.items():
                    if len(str(value).encode()) > 64 * 1024:
                        raise OSError(f"attribute {key} over 64 KiB")
                super().set_metadata(metadata)

        monkeypatch.setenv("BENCH_GIT_COMMIT", "1" * 40)
        # A stamp of ~700 bytes, so 120 of them pass 64 KiB (~490 with a
        # cluster's GPU name; the hostname is not recorded).
        monkeypatch.setattr(module, "_gpu_name", lambda device: "g" * 200)
        path = tmp_path / "features.h5"
        _extract(path, ["a", "b"], "resume", _Encoder())
        storage = _CompactAttrs(path)
        stamp = CacheStamp(storage, _config(), ["a", "b"])
        for i in range(1, 120):
            # Session 1 reused the cache against its fingerprint.
            status = "stale_allowed" if i == 1 else "matched"
            monkeypatch.setenv(ALLOW_STALE_FEATURES_ENV, "1" if i == 1 else "")
            index = stamp.write_session("cpu", "resume", status)
            stamp.finish_session(index, samples_written=i)

        sessions = _sessions(storage)
        assert len(sessions) == module.MAX_EXTRACTION_SESSIONS == 50
        # The newest 50, each completed by its own close, not a neighbour's.
        assert [s["samples_written"] for s in sessions] == list(range(70, 120))
        dropped = json.loads(
            storage.get_metadata()[CacheStamp.SESSIONS_DROPPED]
        )
        assert dropped["count"] == 70
        assert dropped["stale_allowed"] == 1
        # The stale reuse scrolled out of the list, and still counts.
        record = capture_features_file(storage, path)
        assert record["extraction_sessions_dropped"]["count"] == 70
        assert record["fingerprint_matched"] is False
        assert record["allow_stale_features"] is True
        assert len(record["extraction_sessions"]) == 50

    def test_a_resume_with_nothing_to_do_writes_nothing(self, tmp_path):
        """Every training job resumes the finished cache; that must stay a
        read, or concurrent jobs would write to a file others are reading.
        """
        path = tmp_path / "features.h5"
        _extract(path, ["a", "b"], "resume", _Encoder())
        mtime = path.stat().st_mtime_ns

        storage = _extract(path, ["a", "b"], "resume", _Encoder())

        assert len(_sessions(storage)) == 1
        assert path.stat().st_mtime_ns == mtime

    def test_an_overwrite_starts_a_new_list(self, tmp_path):
        path = tmp_path / "features.h5"
        _extract(path, ["a", "b"], "resume", _Encoder(), optimal_size=224)

        storage = _extract(
            path, ["a", "b"], "overwrite", _Encoder(), optimal_size=512
        )

        (session,) = _sessions(storage)
        assert session["fingerprint_status"] == "overwrite"
        assert session["samples_written"] == 2
        assert (
            session["pipeline_fingerprint"]
            == storage.get_metadata()[CacheStamp.FINGERPRINT]
        )

    def test_a_stale_reuse_is_stamped_and_reported(self, tmp_path, monkeypatch):
        from sepia.logging import capture_features_file

        path = tmp_path / "features.h5"
        monkeypatch.delenv(ALLOW_STALE_FEATURES_ENV, raising=False)
        _extract(path, ["a", "b"], "resume", _Encoder(), optimal_size=224)
        clean = capture_features_file(HDF5FeaturesStorage(path), path)
        assert clean["fingerprint_matched"] is True
        assert clean["allow_stale_features"] is False
        assert len(clean["extraction_sessions"]) == 1

        monkeypatch.setenv(ALLOW_STALE_FEATURES_ENV, "1")
        storage = _extract(
            path, ["a", "b"], "skip", _Encoder(), optimal_size=512
        )

        stale = _sessions(storage)[-1]
        assert stale["fingerprint_status"] == "stale_allowed"
        assert stale["allow_stale_features"] is True
        assert stale["samples_written"] == 0
        record = capture_features_file(storage, path)
        assert record["fingerprint_matched"] is False
        assert record["allow_stale_features"] is True
        assert record["extraction_sessions"] == _sessions(storage)

    def test_an_unstamped_file_records_none(self, tmp_path):
        from sepia.logging import capture_features_file

        path = tmp_path / "features.h5"
        record = capture_features_file(HDF5FeaturesStorage(path), path)

        assert record["extraction_sessions"] is None
        assert record["fingerprint_matched"] is None
        assert record["allow_stale_features"] is None

    def test_a_sessions_host_stays_out_of_the_record(self):
        """A session stamp that carries a `host` (caches stamped before the
        hostname stopped being recorded): the record leaves it out, keeps
        everything else, and the file is only read.
        """
        import copy

        from sepia.logging import capture_features_file

        legacy = {
            "started_at": "2026-10-20T08:00:00+00:00",
            "finished_at": "2026-10-20T08:05:00+00:00",
            "resume_mode": "resume",
            "git_commit": "1" * 40,
            "git_commit_source": "env",
            "host": "legacy-node-example",
            "device": "cuda",
            "gpu": "NVIDIA A100",
            "pipeline_fingerprint": "unchanged",
            "fingerprint_status": "matched",
            "allow_stale_features": False,
            "samples_before": 0,
            "samples_written": 4,
        }

        class _LegacyStorage:
            def __init__(self):
                self.metadata = {
                    CacheStamp.FINGERPRINT: "unchanged",
                    CacheStamp.SESSIONS: json.dumps([legacy]),
                }
                self.writes = 0

            def get_metadata(self):
                return self.metadata

            def set_metadata(self, metadata):
                self.writes += 1

        storage = _LegacyStorage()
        before = copy.deepcopy(storage.metadata)

        record = capture_features_file(storage, "features.h5")

        (session,) = record["extraction_sessions"]
        assert "host" not in session
        assert session == {k: v for k, v in legacy.items() if k != "host"}
        assert record["pipeline_fingerprint"] == "unchanged"
        assert record["fingerprint_matched"] is True
        assert record["allow_stale_features"] is False
        # Read-only: the stored stamps keep their `host`.
        assert storage.metadata == before
        assert storage.writes == 0

    def test_the_gpu_name_is_read_on_cuda_only(self, monkeypatch):
        from leaderboard.models.extract_features import _gpu_name

        monkeypatch.setattr(
            torch.cuda, "get_device_name", lambda device=None: "NVIDIA A100"
        )

        assert _gpu_name("cpu") is None
        assert _gpu_name("cuda") == "NVIDIA A100"
