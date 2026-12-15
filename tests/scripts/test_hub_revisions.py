"""Every Hub mirror is downloaded at a pinned commit.

Covers the pin table, executable downloads, the verification of an
unrecorded download that `make setup` and
`scripts.setup_repo verify-datasets` run against a mocked Hub, the
per-split image counts of the cohorts off the Hub, and the
Zenodo md5 pins. Nothing touches the network.
"""

import dataclasses
import hashlib
import importlib
import io
import re
from types import SimpleNamespace

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from scripts import hub_revisions as hr
from scripts.setup.datasets import (
    DATASET_SPECS,
    REVISION_FILE,
    DatasetSpec,
    download_dataset,
    registry_cohorts,
    revision_mismatch,
    verify_datasets,
)
from sepia.utils import Path

_HUB_SPECS = [s for s in DATASET_SPECS if s.repo_id]


# ---------------------------------------------------------------------------
# The pin table and the specs
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("spec", _HUB_SPECS, ids=lambda s: s.name)
def test_spec_passes_its_repo_and_pin(spec):
    assert spec.revision == hr.HUB_DATASET_REVISIONS[spec.repo_id]
    args = spec.module_args
    assert args[args.index("--repo-id") + 1] == spec.repo_id
    assert args[args.index("--revision") + 1] == spec.revision


def test_an_unpinned_repo_needs_an_explicit_revision():
    with pytest.raises(RuntimeError, match="no pinned revision"):
        hr.pinned_revision("someone/else")
    assert hr.pinned_revision("someone/else", "a" * 40) == "a" * 40


def test_each_squashed_commit_maps_to_a_current_pin():
    pins = set(hr.HUB_DATASET_REVISIONS.values())
    replaced_by = list(hr.SQUASHED_REVISIONS.values())
    assert len(set(replaced_by)) == len(replaced_by)
    for old, new in hr.SQUASHED_REVISIONS.items():
        assert re.fullmatch("[0-9a-f]{40}", old)
        assert new in pins and old not in pins


def test_same_revision_accepts_the_commit_a_squash_replaced():
    old, new = next(iter(hr.SQUASHED_REVISIONS.items()))
    assert hr.same_revision(new, new)
    assert hr.same_revision(old, new)
    assert not hr.same_revision(new, old)
    assert not hr.same_revision("b" * 40, new)
    assert not hr.same_revision(None, new)


def test_a_record_from_before_the_squash_resumes_and_is_kept(tmp_path):
    old, new = next(iter(hr.SQUASHED_REVISIONS.items()))
    hr.record_revision(tmp_path, old)
    hr.check_recorded_revision(tmp_path, "wearewaiv/x", new)
    hr.record_revision(tmp_path, new)
    assert hr.recorded_revision(tmp_path) == old
    with pytest.raises(RuntimeError, match="not the pinned"):
        hr.check_recorded_revision(tmp_path, "wearewaiv/x", "c" * 40)
    hr.record_revision(tmp_path, "c" * 40)
    assert hr.recorded_revision(tmp_path) == "c" * 40


def test_fetch_flat_flattens_at_the_pin_and_resumes(tmp_path, monkeypatch):
    pytest.importorskip("huggingface_hub")
    fetched = []

    def fake_download(repo_id, filename, repo_type, revision, local_dir):
        fetched.append((filename, revision))
        dest = Path(local_dir) / filename
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(filename.encode())

    monkeypatch.setattr("huggingface_hub.hf_hub_download", fake_download)
    nested = hr.fetch_flat("r/x", "data/a.parquet", _PIN, tmp_path)
    root = hr.fetch_flat("r/x", "clinical.csv", _PIN, tmp_path)
    assert nested == tmp_path / "a.parquet"
    assert nested.read_bytes() == b"data/a.parquet"
    assert root == tmp_path / "clinical.csv"
    assert not (tmp_path / "data" / "a.parquet").exists()
    hr.fetch_flat("r/x", "data/a.parquet", _PIN, tmp_path)
    assert fetched == [("data/a.parquet", _PIN), ("clinical.csv", _PIN)]


# ---------------------------------------------------------------------------
# A toy Hub
# ---------------------------------------------------------------------------


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class FakeHub:
    """`HfApi` over an in-memory {path: bytes} repo at one commit."""

    def __init__(self, files: dict[str, bytes], commit: str, lfs=True):
        self.files, self.commit, self.lfs = files, commit, lfs
        self.calls: list[tuple[str, str | None]] = []

    def dataset_info(self, repo_id, revision=None):
        self.calls.append(("dataset_info", revision))
        return SimpleNamespace(
            sha=self.commit if revision == self.commit else "f" * 40
        )

    def list_repo_files(self, repo_id, repo_type=None, revision=None):
        self.calls.append(("list_repo_files", revision))
        return list(self.files)

    def list_repo_tree(self, repo_id, repo_type=None, revision=None, **_):
        self.calls.append(("list_repo_tree", revision))
        assert revision == self.commit
        yield SimpleNamespace(path="data")  # a folder: no blob_id
        for path, data in self.files.items():
            blob = hashlib.sha1(
                f"blob {len(data)}\0".encode() + data
            ).hexdigest()
            lfs = {"sha256": _sha256(data), "size": len(data)}
            yield SimpleNamespace(
                path=path, blob_id=blob, lfs=lfs if self.lfs else None
            )


_PIN = hr.HUB_DATASET_REVISIONS["wearewaiv/deepliif_bc_256_20X"]
#: The commit `_PIN` replaced when the Hub history was squashed.
_SQUASHED = next(o for o, n in hr.SQUASHED_REVISIONS.items() if n == _PIN)
_BC = next(s for s in DATASET_SPECS if s.name == "deepliif_bc_256_20X")
_FILES = {
    "data/a.parquet": b"tiles of a",
    "data/b.parquet": b"tiles of b",
    "README.md": b"card",
}


def _populate(root: Path, files: dict[str, bytes], record: str | None = None):
    d = root / _BC.output_dir
    d.mkdir(parents=True)
    for name, data in files.items():
        (d / name).write_bytes(data)
    (d / "metadata.csv").write_text("derived locally, not on the Hub\n")
    if record:
        (d / REVISION_FILE).write_text(record + "\n")
    return d


# ---------------------------------------------------------------------------
# compare_flat_download
# ---------------------------------------------------------------------------


class TestCompareFlatDownload:
    def _expected(self, lfs=True):
        return hr.hub_file_digests(FakeHub(_FILES, _PIN, lfs), "r", _PIN)

    def test_selects_parquets_only(self):
        assert set(self._expected()) == {"data/a.parquet", "data/b.parquet"}

    @pytest.mark.parametrize("lfs", [True, False], ids=["lfs", "git-blob"])
    def test_identical_files_match(self, tmp_path, lfs):
        d = _populate(
            tmp_path, {"a.parquet": b"tiles of a", "b.parquet": b"tiles of b"}
        )
        assert hr.compare_flat_download(d, self._expected(lfs)) == []

    def test_reports_changed_missing_and_extra_files(self, tmp_path):
        d = _populate(
            tmp_path, {"a.parquet": b"older tiles", "c.parquet": b"x"}
        )
        problems = hr.compare_flat_download(d, self._expected())
        assert problems == [
            "a.parquet: sha256 differs from data/a.parquet",
            "missing b.parquet (data/b.parquet)",
            "c.parquet is not on the Hub at this revision",
        ]

    def test_allow_missing_is_for_a_resume(self, tmp_path):
        d = _populate(tmp_path, {"a.parquet": b"tiles of a"})
        assert (
            hr.compare_flat_download(d, self._expected(), allow_missing=True)
            == []
        )


# ---------------------------------------------------------------------------
# Setup: an existing download is checked against the pin
# ---------------------------------------------------------------------------


_MATCHING = {"a.parquet": b"tiles of a", "b.parquet": b"tiles of b"}


class TestSetupVerifiesUnrecordedDownloads:
    def test_unrecorded_matching_download_is_recorded_and_kept(self, tmp_path):
        d = _populate(tmp_path, _MATCHING)
        hub = FakeHub(_FILES, _PIN)
        result = download_dataset(
            _BC, tmp_path, tmp_path, run_fn=None, hub_api=hub
        )
        assert result.status == "skipped_existing"
        assert (d / REVISION_FILE).read_text().strip() == _PIN

    def test_unrecorded_differing_download_fails_and_names_the_file(
        self, tmp_path
    ):
        d = _populate(tmp_path, {**_MATCHING, "b.parquet": b"older tiles"})
        result = download_dataset(
            _BC, tmp_path, tmp_path, run_fn=None, hub_api=FakeHub(_FILES, _PIN)
        )
        assert result.status == "failed"
        assert "b.parquet" in result.detail and _PIN in result.detail
        assert not (d / REVISION_FILE).exists()

    def test_a_record_at_another_revision_fails_without_hashing(self, tmp_path):
        _populate(tmp_path, _MATCHING, record="b" * 40)
        hub = FakeHub(_FILES, _PIN)
        result = download_dataset(
            _BC, tmp_path, tmp_path, run_fn=None, hub_api=hub
        )
        assert result.status == "failed"
        assert "b" * 40 in result.detail
        assert hub.calls == []

    def test_a_record_at_the_pin_is_trusted_unless_rehashing(self, tmp_path):
        _populate(tmp_path, {"a.parquet": b"edited since"}, record=_PIN)
        hub = FakeHub(_FILES, _PIN)
        assert revision_mismatch(_BC, tmp_path, hub_api=hub) is None
        assert hub.calls == []
        assert "a.parquet" in revision_mismatch(
            _BC, tmp_path, hub_api=hub, rehash=True
        )

    def test_a_record_from_before_the_squash_is_kept(self, tmp_path):
        d = _populate(tmp_path, _MATCHING, record=_SQUASHED)
        hub = FakeHub(_FILES, _PIN)
        assert revision_mismatch(_BC, tmp_path, hub_api=hub) is None
        assert hub.calls == []
        assert (
            revision_mismatch(_BC, tmp_path, hub_api=hub, rehash=True) is None
        )
        assert (d / REVISION_FILE).read_text().strip() == _SQUASHED

    def test_an_unreachable_hub_fails_instead_of_raising(self, tmp_path):
        _populate(tmp_path, _MATCHING)

        class Offline:
            def list_repo_tree(self, *args, **kwargs):
                raise OSError("no network")

        detail = revision_mismatch(_BC, tmp_path, hub_api=Offline())
        assert "could not be verified" in detail and "no network" in detail


_MIHIC = next(s for s in DATASET_SPECS if s.name == "mihic")
#: mihic's layout at a size a test can write.
_TOY_MIHIC = dataclasses.replace(
    _MIHIC,
    split_counts=(("train/*/*.png", 2), ("test/*/*.png", 1)),
)


def _images(root: Path, counts: dict[str, int]) -> None:
    for folder, n in counts.items():
        d = root / "datasets" / "mihic" / folder
        d.mkdir(parents=True, exist_ok=True)
        for i in range(n):
            (d / f"{i}.png").write_bytes(b"png")


class TestVerifyDatasets:
    def test_statuses(self, tmp_path):
        _populate(tmp_path, _MATCHING)
        _images(tmp_path, {"train/Tumor": 2, "test/Stroma": 1})
        specs = [_BC, _TOY_MIHIC] + [
            s for s in DATASET_SPECS if s.name == "cish"
        ]
        results = {
            r.name: r
            for r in verify_datasets(
                tmp_path, specs=specs, hub_api=FakeHub(_FILES, _PIN)
            )
        }
        assert results["deepliif_bc_256_20X"].status == "verified"
        assert results["deepliif_bc_256_20X"].detail == f"hashed, {_PIN}"
        assert results["mihic"].status == "counted"
        assert results["mihic"].detail == (
            "counts only, not hashed: train 2, test 1"
        )
        assert results["cish"].status == "not_downloaded"
        # Recorded now, so a second pass reads the record and hashes nothing.
        again = verify_datasets(
            tmp_path, only=["deepliif_bc_256_20X"], hub_api=object()
        )
        assert again[0].detail == f"recorded at {_PIN}"

    def test_an_off_hub_cohort_with_missing_images_fails(self, tmp_path):
        """Its Zenodo md5 is checked at download only, and the zip is then
        deleted: `not_pinned`, exit 0, was all a partial copy got.
        """
        _images(tmp_path, {"train/Tumor": 2})

        (result,) = verify_datasets(tmp_path, specs=[_TOY_MIHIC])

        assert result.status == "failed"
        assert "test/*/*.png: 0, expected 1" in result.detail

    def test_an_off_hub_cohort_without_counts_is_unverified(self, tmp_path):
        _images(tmp_path, {"train/Tumor": 1})
        spec = dataclasses.replace(_MIHIC, split_counts=())

        (result,) = verify_datasets(tmp_path, specs=[spec])

        assert result.status == "unverified"

    def test_rehash_catches_a_purged_copy_recorded_at_the_pin(self, tmp_path):
        """A copy purged after its first check passed on its record alone,
        and HANCOCK then dropped the missing ids silently.
        """
        _populate(tmp_path, {"a.parquet": b"tiles of a"}, record=_PIN)
        hub = FakeHub(_FILES, _PIN)

        (trusted,) = verify_datasets(tmp_path, specs=[_BC], hub_api=hub)
        (rehashed,) = verify_datasets(
            tmp_path, specs=[_BC], hub_api=hub, rehash=True
        )

        assert trusted.status == "verified"
        assert rehashed.status == "failed"
        assert "missing b.parquet" in rehashed.detail

    def test_a_copy_recorded_before_the_squash_is_verified(self, tmp_path):
        _populate(tmp_path, _MATCHING, record=_SQUASHED)
        (result,) = verify_datasets(
            tmp_path, specs=[_BC], hub_api=FakeHub(_FILES, _PIN)
        )
        assert result.status == "verified"
        assert result.detail == f"recorded at {_PIN}"

    def test_cohorts_are_the_registered_datasets_and_their_externals(self):
        from leaderboard.registry import DATASETS

        entry = next(iter(DATASETS))

        def spec(name):
            return DatasetSpec(
                name, [], f"datasets/{name}", None, config_names=(name,)
            )

        mine, ext, orphan = spec(entry), spec("ext"), spec("orphan")

        cohorts = registry_cohorts(
            specs=[mine, ext, orphan],
            master_config={entry: {"external_test_dataset": ["ext"]}},
        )

        assert cohorts == {entry, "ext"}

    def test_cli_exits_non_zero_when_a_cohort_is_missing(
        self, tmp_path, monkeypatch
    ):
        """A wrong OUTPUT_DIR read as twenty `not_downloaded` rows and
        exited 0 (reproduced end to end).
        """
        from typer.testing import CliRunner

        from scripts import setup_repo

        monkeypatch.setattr(
            setup_repo, "resolve_output_dir", lambda _: tmp_path
        )
        result = CliRunner().invoke(setup_repo.app, ["verify-datasets"])

        assert result.exit_code == 1
        assert "Not downloaded under" in result.output
        assert "mihic" in result.output.split("Not downloaded under")[1]

    def test_cli_exits_zero_when_every_selected_cohort_checks_out(
        self, tmp_path, monkeypatch
    ):
        from typer.testing import CliRunner

        from scripts import setup_repo

        _populate(tmp_path, _MATCHING)
        monkeypatch.setattr(
            setup_repo, "resolve_output_dir", lambda _: tmp_path
        )
        monkeypatch.setattr(
            "scripts.setup.datasets._hub_api", lambda: FakeHub(_FILES, _PIN)
        )
        result = CliRunner().invoke(
            setup_repo.app,
            ["verify-datasets", "--datasets", "deepliif_bc_256_20X"],
        )
        assert result.exit_code == 0, result.output

    def test_cli_exits_non_zero_off_the_pin(self, tmp_path, monkeypatch):
        from typer.testing import CliRunner

        from scripts import setup_repo

        _populate(tmp_path, {"a.parquet": b"older tiles"})
        monkeypatch.setattr(
            setup_repo, "resolve_output_dir", lambda _: tmp_path
        )
        monkeypatch.setattr(
            "scripts.setup.datasets._hub_api", lambda: FakeHub(_FILES, _PIN)
        )
        result = CliRunner().invoke(
            setup_repo.app,
            ["verify-datasets", "--datasets", "deepliif_bc_256_20X"],
        )
        assert result.exit_code == 1
        assert "Off the pin: deepliif_bc_256_20X" in result.output


# ---------------------------------------------------------------------------
# A download script: deepliif_bc_256_20X's, end to end on the toy Hub
# ---------------------------------------------------------------------------


def _tile_parquet(source_id: str) -> bytes:
    buffer = io.BytesIO()
    pq.write_table(
        pa.table({
            "sample_id": [f"{source_id}_0"],
            "source_id": [source_id],
            "usage": ["train"],
        }),
        buffer,
    )
    return buffer.getvalue()


class TestDeepliifBcPinnedDownload:
    @pytest.fixture
    def hub(self, monkeypatch):
        pytest.importorskip("cv2")
        from scripts.download import deepliif as preprocess

        files = {"data/a.parquet": _tile_parquet("a"), "README.md": b"card"}
        hub = FakeHub(files, _PIN)
        fetched = []

        def fake_download(repo_id, filename, repo_type, revision, local_dir):
            fetched.append(revision)
            dest = Path(local_dir) / filename
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(files[filename])

        monkeypatch.setattr(preprocess, "HfApi", lambda: hub)
        monkeypatch.setattr("huggingface_hub.hf_hub_download", fake_download)
        return preprocess, files, fetched

    def test_fetches_and_records_the_pin(self, tmp_path, hub):
        preprocess, _, fetched = hub
        preprocess.download(
            output_dir=str(tmp_path), repo_id="wearewaiv/deepliif_bc_256_20X"
        )
        assert fetched == [_PIN]
        assert (tmp_path / REVISION_FILE).read_text().strip() == _PIN

    def test_refuses_to_resume_unrecorded_files_off_the_pin(
        self, tmp_path, hub
    ):
        preprocess, _, fetched = hub
        (tmp_path / "a.parquet").write_bytes(b"an older push")
        with pytest.raises(RuntimeError, match="another revision"):
            preprocess.download(
                output_dir=str(tmp_path),
                repo_id="wearewaiv/deepliif_bc_256_20X",
            )
        assert fetched == []

    def test_resumes_unrecorded_files_at_the_pin(self, tmp_path, hub):
        preprocess, files, fetched = hub
        (tmp_path / "a.parquet").write_bytes(files["data/a.parquet"])
        preprocess.download(
            output_dir=str(tmp_path), repo_id="wearewaiv/deepliif_bc_256_20X"
        )
        assert fetched == []
        assert (tmp_path / REVISION_FILE).read_text().strip() == _PIN

    def test_refuses_a_branch_name(self, tmp_path, hub):
        preprocess, _, _ = hub
        with pytest.raises(RuntimeError, match="full commit sha"):
            preprocess.download(
                output_dir=str(tmp_path),
                repo_id="wearewaiv/deepliif_bc_256_20X",
                revision="main",
            )


# ---------------------------------------------------------------------------
# LysTo keeps JPEGs, not parquets: verified against the shards' bytes
# ---------------------------------------------------------------------------


class TestLystoVerification:
    @pytest.fixture
    def lysto(self, tmp_path, monkeypatch):
        pytest.importorskip("cv2")
        pytest.importorskip("h5py")
        from scripts.download import lysto as preprocess_lysto

        shard = tmp_path / "hub" / "colon_1.parquet"
        shard.parent.mkdir()
        pq.write_table(
            pa.table({
                "id": ["t0", "t1"],
                "image": [
                    {"bytes": b"jpeg0", "path": None},
                    {"bytes": b"jpeg1", "path": None},
                ],
                "count": [3, 0],
                "organ": ["colon_1", "colon_1"],
                "split": ["train", "val"],
            }),
            shard,
        )
        pin = hr.HUB_DATASET_REVISIONS["wearewaiv/lysto_256"]

        def fake_download(repo_id, filename, repo_type, revision):
            assert revision == pin
            return str(shard)

        monkeypatch.setattr(preprocess_lysto, "hf_hub_download", fake_download)
        hub = FakeHub({"data/colon_1.parquet": shard.read_bytes()}, pin)
        monkeypatch.setattr(preprocess_lysto, "HfApi", lambda: hub)
        out = tmp_path / "datasets" / "lysto_256"
        return preprocess_lysto, out, hub, pin

    def test_download_then_verify(self, tmp_path, lysto):
        preprocess_lysto, out, hub, pin = lysto
        preprocess_lysto.download(
            output_dir=str(out), repo_id="wearewaiv/lysto_256"
        )
        assert (out / "t0.jpg").read_bytes() == b"jpeg0"
        assert preprocess_lysto.compare_extracted(out, hub, "r", pin) == []

    def test_a_changed_jpeg_or_label_is_reported(self, tmp_path, lysto):
        preprocess_lysto, out, hub, pin = lysto
        preprocess_lysto.download(
            output_dir=str(out), repo_id="wearewaiv/lysto_256"
        )
        (out / "t1.jpg").write_bytes(b"other")
        (out / "t9.jpg").write_bytes(b"stray")
        meta = pd.read_csv(out / "metadata.csv")
        meta.loc[0, "count"] = 4
        meta.to_csv(out / "metadata.csv", index=False)
        assert preprocess_lysto.compare_extracted(out, hub, "r", pin) == [
            "t1.jpg differs from its shard",
            "t9.jpg is not on the Hub at this revision",
            "metadata.csv differs from the shards",
        ]

    def test_setup_records_a_matching_unrecorded_unpack(self, tmp_path, lysto):
        preprocess_lysto, out, hub, pin = lysto
        preprocess_lysto.download(
            output_dir=str(out), repo_id="wearewaiv/lysto_256"
        )
        (out / REVISION_FILE).unlink()
        spec = next(s for s in DATASET_SPECS if s.name == "lysto_256")
        assert revision_mismatch(spec, tmp_path, hub_api=hub) is None
        assert (out / REVISION_FILE).read_text().strip() == pin

    def test_resume_refuses_an_unrecorded_jpeg_off_the_pin(
        self, tmp_path, lysto
    ):
        preprocess_lysto, out, _, _ = lysto
        out.mkdir(parents=True)
        (out / "t0.jpg").write_bytes(b"older")
        with pytest.raises(RuntimeError, match="differs from"):
            preprocess_lysto.download(
                output_dir=str(out), repo_id="wearewaiv/lysto_256"
            )


# ---------------------------------------------------------------------------
# Zenodo: the record id pins the release, the md5 checks the archive
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "module",
    [
        "scripts.download.mihic",
        "scripts.download.her2_ihc_40x",
    ],
)
def test_zenodo_archive_md5_is_checked(module, tmp_path):
    pytest.importorskip("requests")
    mod = importlib.import_module(module)
    assert re.fullmatch(r"[0-9a-f]{32}", mod.ZENODO_MD5)
    archive = tmp_path / "a.zip"
    archive.write_bytes(b"zip bytes")
    mod._check_md5(archive, hashlib.md5(b"zip bytes").hexdigest())
    with pytest.raises(RuntimeError, match="Zenodo publishes"):
        mod._check_md5(archive, mod.ZENODO_MD5)
