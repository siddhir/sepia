import shutil
import subprocess
import time
from pathlib import Path

import pytest

from scripts.setup.datasets import (
    DATASET_SPECS,
    DatasetSpec,
    _stream_and_log,
    download_all,
    download_dataset,
    is_downloaded,
)


def _fail_if_called(*args, **kwargs):
    raise AssertionError("run_fn should not have been called")


class TestIsDownloaded:
    def test_false_when_output_dir_missing(self, tmp_path):
        spec = DatasetSpec("x", [], "missing_dir", None)
        assert is_downloaded(spec, tmp_path) is False

    def test_false_when_output_dir_empty(self, tmp_path):
        (tmp_path / "empty_dir").mkdir()
        spec = DatasetSpec("x", [], "empty_dir", None)
        assert is_downloaded(spec, tmp_path) is False

    def test_true_when_output_dir_has_a_file(self, tmp_path):
        populated = tmp_path / "populated"
        populated.mkdir()
        (populated / "a.parquet").write_text("data")
        spec = DatasetSpec("x", [], "populated", None)
        assert is_downloaded(spec, tmp_path) is True


class TestDownloadDataset:
    def test_skips_when_already_downloaded(self, tmp_path):
        repo_root = tmp_path / "repo"
        output_dir_root = tmp_path / "output"
        populated = output_dir_root / "datasets/mihic"
        populated.mkdir(parents=True)
        (populated / "a.parquet").write_text("data")
        spec = DatasetSpec(
            "mihic",
            ["-m", "scripts.download.mihic"],
            "datasets/mihic",
            None,
        )

        result = download_dataset(
            spec, repo_root, output_dir_root, run_fn=_fail_if_called
        )

        assert result.status == "skipped_existing"

    def test_fails_on_a_partial_unpinned_download(self, tmp_path):
        populated = tmp_path / "datasets/mihic"
        populated.mkdir(parents=True)
        (populated / "a.png").write_text("data")
        spec = DatasetSpec(
            "mihic",
            ["-m", "scripts.download.mihic"],
            "datasets/mihic",
            None,
            split_counts=(("*.png", 2),),
        )

        result = download_dataset(
            spec, tmp_path, tmp_path, run_fn=_fail_if_called
        )

        assert result.status == "failed"

    def test_runs_the_download_command(self, tmp_path):
        repo_root = tmp_path / "repo"
        output_dir_root = tmp_path / "output"
        spec = DatasetSpec(
            "mihic",
            ["-m", "scripts.download.mihic"],
            "datasets/mihic",
            None,
        )
        recorded_calls = []

        def fake_run(cmd, **kwargs):
            recorded_calls.append(cmd)
            return subprocess.CompletedProcess(
                cmd, returncode=0, stdout="", stderr=""
            )

        result = download_dataset(
            spec,
            repo_root,
            output_dir_root,
            run_fn=fake_run,
        )

        assert result.status == "downloaded"
        assert recorded_calls == [
            [
                "uv",
                "run",
                "--no-sync",
                "python",
                "-m",
                "scripts.download.mihic",
                "--output-dir",
                str(output_dir_root / "datasets/mihic"),
            ]
        ]

    def test_reports_failure_on_nonzero_returncode(self, tmp_path):
        spec = DatasetSpec(
            "mihic",
            ["-m", "scripts.download.mihic"],
            "datasets/mihic",
            None,
        )

        def fake_run(cmd, **kwargs):
            return subprocess.CompletedProcess(
                cmd, returncode=1, stdout="", stderr="network error"
            )

        result = download_dataset(
            spec, tmp_path / "repo", tmp_path / "output", run_fn=fake_run
        )

        assert result.status == "failed"
        assert "network error" in result.detail

    def test_failure_detail_falls_back_to_log_path_without_stderr(
        self, tmp_path
    ):
        spec = DatasetSpec(
            "mihic",
            ["-m", "scripts.download.mihic"],
            "datasets/mihic",
            None,
        )

        def fake_run(cmd, **kwargs):
            return subprocess.CompletedProcess(
                cmd, returncode=1, stdout=None, stderr=None
            )

        output_dir_root = tmp_path / "output"
        result = download_dataset(
            spec, tmp_path / "repo", output_dir_root, run_fn=fake_run
        )

        assert result.status == "failed"
        assert str(output_dir_root / "logs" / "mihic.log") in result.detail

    def test_passes_log_path_and_dataset_name_to_run_fn(self, tmp_path):
        spec = DatasetSpec(
            "mihic",
            ["-m", "scripts.download.mihic"],
            "datasets/mihic",
            None,
        )
        recorded = {}

        def fake_run(cmd, **kwargs):
            recorded.update(kwargs)
            return subprocess.CompletedProcess(
                cmd, returncode=0, stdout="", stderr=""
            )

        output_dir_root = tmp_path / "output"
        download_dataset(
            spec, tmp_path / "repo", output_dir_root, run_fn=fake_run
        )

        assert recorded["log_path"] == output_dir_root / "logs" / "mihic.log"
        assert recorded["dataset_name"] == "mihic"
        assert callable(recorded["progress_fn"])

    def test_downloads_under_output_dir_root_not_repo_root(self, tmp_path):
        repo_root = tmp_path / "repo"
        output_dir_root = tmp_path / "somewhere-else" / "network-mount"
        spec = DatasetSpec(
            "mihic",
            ["-m", "scripts.download.mihic"],
            "datasets/mihic",
            None,
        )
        recorded_calls = []

        def fake_run(cmd, **kwargs):
            recorded_calls.append(cmd)
            return subprocess.CompletedProcess(
                cmd, returncode=0, stdout="", stderr=""
            )

        download_dataset(spec, repo_root, output_dir_root, run_fn=fake_run)

        assert str(output_dir_root / "datasets/mihic") in recorded_calls[0]


class TestStreamAndLog:
    def test_tees_output_to_log_file_and_progress_fn(self, tmp_path):
        log_path = tmp_path / "logs" / "ds1.log"
        messages = []

        result = _stream_and_log(
            ["python3", "-c", "print('hello'); print('world')"],
            cwd=tmp_path,
            log_path=log_path,
            progress_fn=messages.append,
            dataset_name="ds1",
        )

        assert result.returncode == 0
        assert log_path.read_text() == "hello\nworld\n"
        assert "ds1: hello" in messages
        assert "ds1: world" in messages

    def test_returns_nonzero_on_failing_command(self, tmp_path):
        result = _stream_and_log(
            ["python3", "-c", "import sys; sys.exit(3)"],
            cwd=tmp_path,
            log_path=tmp_path / "logs" / "ds1.log",
            progress_fn=lambda msg: None,
            dataset_name="ds1",
        )

        assert result.returncode == 3

    def test_creates_log_parent_directory(self, tmp_path):
        log_path = tmp_path / "nested" / "logs" / "ds1.log"

        _stream_and_log(
            ["python3", "-c", "print('x')"],
            cwd=tmp_path,
            log_path=log_path,
            progress_fn=lambda msg: None,
            dataset_name="ds1",
        )

        assert log_path.exists()

    def test_caps_blas_thread_env_vars_for_child(self, tmp_path):
        log_path = tmp_path / "logs" / "ds1.log"

        _stream_and_log(
            [
                "python3",
                "-c",
                "import os; print(os.environ.get('OPENBLAS_NUM_THREADS'))",
            ],
            cwd=tmp_path,
            log_path=log_path,
            progress_fn=lambda msg: None,
            dataset_name="ds1",
        )

        assert log_path.read_text().strip() == "4"

    def test_respects_already_set_thread_env_var(self, tmp_path, monkeypatch):
        monkeypatch.setenv("OPENBLAS_NUM_THREADS", "16")
        log_path = tmp_path / "logs" / "ds1.log"

        _stream_and_log(
            [
                "python3",
                "-c",
                "import os; print(os.environ.get('OPENBLAS_NUM_THREADS'))",
            ],
            cwd=tmp_path,
            log_path=log_path,
            progress_fn=lambda msg: None,
            dataset_name="ds1",
        )

        assert log_path.read_text().strip() == "16"


# These two run `download_dataset` for real, and its command line starts with
# `uv run --no-sync python ...` resolved off the test process's PATH. `make
# test` is itself a `uv run`, so uv is always there in CI and in a normal dev
# shell; a bare `python -m pytest` from a shell that never exported uv's
# install directory (the standalone installer's ~/.local/bin) would otherwise
# fail both on a FileNotFoundError that says nothing about the code under
# test. Skip in that case instead -- but never silently swap in a mock, since
# running unmocked is the whole point of the class.
_UV = shutil.which("uv")


@pytest.mark.skipif(
    _UV is None, reason="`uv` not on PATH; `download_dataset` shells out to it"
)
class TestDownloadDatasetDefaultRunFn:
    def test_default_run_fn_is_stream_and_log_not_bare_subprocess_run(
        self, tmp_path
    ):
        # download_dataset's default run_fn must accept the log_path/
        # progress_fn/dataset_name kwargs it's called with -- a bare
        # subprocess.run (which doesn't) would blow up as soon as an
        # actual download is attempted. Runs for real, with no mocks, so
        # a mismatched default anywhere in the chain can't slip through.
        repo_root = Path(__file__).resolve().parents[2]
        output_dir_root = tmp_path / "output"
        spec = DatasetSpec("smoke", ["-c", "print('hello')"], "smoke", None)

        result = download_dataset(spec, repo_root, output_dir_root)

        assert result.status == "downloaded"
        log_path = output_dir_root / "logs" / "smoke.log"
        assert "hello" in log_path.read_text()

    def test_download_all_default_run_fn_matches_download_dataset(
        self, tmp_path
    ):
        repo_root = Path(__file__).resolve().parents[2]
        output_dir_root = tmp_path / "output"
        spec = DatasetSpec("smoke", ["-c", "print('hello')"], "smoke", None)

        results = download_all(
            repo_root, output_dir_root, specs=[spec], max_workers=1
        )

        assert results[0].status == "downloaded"
        assert (output_dir_root / "logs" / "smoke.log").exists()


class TestDownloadAll:
    def test_filters_by_only(self, tmp_path):
        def fake_run(cmd, **kwargs):
            return subprocess.CompletedProcess(
                cmd, returncode=0, stdout="", stderr=""
            )

        results = download_all(
            tmp_path / "repo",
            tmp_path / "output",
            only=["mihic", "her2_ihc_40x"],
            run_fn=fake_run,
        )

        assert {r.name for r in results} == {"mihic", "her2_ihc_40x"}

    def test_defaults_to_all_specs_when_only_is_none(self, tmp_path):
        def fake_run(cmd, **kwargs):
            return subprocess.CompletedProcess(
                cmd, returncode=0, stdout="", stderr=""
            )

        results = download_all(
            tmp_path / "repo",
            tmp_path / "output",
            run_fn=fake_run,
        )

        assert len(results) == len(DATASET_SPECS)

    def test_runs_downloads_concurrently(self, tmp_path):
        specs = [
            DatasetSpec(
                f"d{i}", ["-m", f"scripts.d{i}.download"], f"d{i}", None
            )
            for i in range(4)
        ]

        def slow_fake_run(cmd, **kwargs):
            time.sleep(0.2)
            return subprocess.CompletedProcess(
                cmd, returncode=0, stdout="", stderr=""
            )

        start = time.monotonic()
        results = download_all(
            tmp_path / "repo",
            tmp_path / "output",
            specs=specs,
            run_fn=slow_fake_run,
            max_workers=4,
        )
        elapsed = time.monotonic() - start

        assert len(results) == 4
        # Sequential would take >= 0.8s; concurrent should be close to 0.2s.
        assert elapsed < 0.6


class TestOneCohortsFailureDoesNotAbortTheRest:
    def test_an_exception_becomes_a_failed_result(self, tmp_path):
        """The failing cohort sits at index 1, so a bare `future.result()`
        would raise before the later cohorts' results were collected.
        """
        specs = [
            DatasetSpec("first", ["-m", "a"], "first", None),
            DatasetSpec("failing", ["-m", "b"], "failing", None),
            DatasetSpec("third", ["-m", "c"], "third", None),
        ]

        # The second cohort's download raises, rather than exiting non-zero.
        def fake_run(cmd, **kwargs):
            if "b" in cmd:
                raise RuntimeError("something unforeseen")
            return subprocess.CompletedProcess(cmd, returncode=0)

        results = download_all(
            tmp_path / "repo",
            tmp_path / "output",
            specs=specs,
            run_fn=fake_run,
            max_workers=2,
        )

        by_name = {r.name: r.status for r in results}
        assert by_name["failing"] == "failed"
        assert by_name["first"] == "downloaded"
        assert by_name["third"] == "downloaded", (
            "a later cohort's result was lost to an earlier one's exception"
        )

    def test_the_failure_detail_carries_the_exception(self, tmp_path):
        specs = [DatasetSpec("failing", ["-m", "b"], "failing", None)]

        def exploding_run(cmd, **kwargs):
            raise RuntimeError("something unforeseen")

        results = download_all(
            tmp_path / "repo",
            tmp_path / "output",
            specs=specs,
            run_fn=exploding_run,
        )

        assert "RuntimeError" in results[0].detail
        assert "something unforeseen" in results[0].detail
