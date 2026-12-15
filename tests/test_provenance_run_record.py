"""Provenance records how, where and when a run was made.

The record holds the master config a run came from, whether it was a
benchmark or an ablation run, and the diff of a dirty tree. Git runs in
the repository root, not the process cwd, and the record says whether the
commit came from `BENCH_GIT_COMMIT` or from git. The versions of the
image, storage and attention packages (scikit-image, xformers, h5py,
pyarrow, Pillow) and the run's start and end times are recorded too.
"""

import json
import os
import re
import subprocess
from datetime import datetime
from importlib import metadata
from pathlib import Path

import pytest

import sepia.logging as sepia_logging
from sepia.logging import (
    GIT_DIFF_FILENAME,
    BenchmarkLogger,
    _capture_git_state,
)

FAKE_SHA = "0123456789abcdef0123456789abcdef01234567"
REPO_ROOT = Path(sepia_logging.__file__).resolve().parents[1]


def _provenance(tmp_path, config=None, **kwargs) -> dict:
    logger = BenchmarkLogger(
        experiment_name="run", output_dir=tmp_path, config=config, **kwargs
    )
    logger.log_final_results({"dice": 0.5})
    written = next(tmp_path.rglob("final_results.json")).read_text()
    return json.loads(written)["provenance"]


def _fake_git(
    porcelain: str,
    calls: list | None = None,
    toplevel: Path = REPO_ROOT,
    diff: str = "diff --git a/x.py b/x.py\n",
):
    """A `subprocess.run` that answers the git calls the probe makes."""

    def run(args, **kwargs):
        if calls is not None:
            calls.append((list(args), kwargs))
        if args[:3] == ["git", "rev-parse", "--show-toplevel"]:
            out = f"{toplevel}\n"
        elif args[:2] == ["git", "rev-parse"]:
            out = FAKE_SHA + "\n"
        elif args[:2] == ["git", "status"]:
            out = porcelain
        elif args[-1] == "--stat":
            out = " x.py | 1 +\n 1 file changed, 1 insertion(+)\n"
        else:
            out = diff
        return subprocess.CompletedProcess(args, 0, stdout=out, stderr="")

    return run


class TestGitProbe:
    def test_git_runs_in_the_repo_root_not_the_cwd(self, tmp_path, monkeypatch):
        monkeypatch.delenv("BENCH_GIT_COMMIT", raising=False)
        calls: list = []
        monkeypatch.setattr(
            sepia_logging.subprocess, "run", _fake_git("", calls)
        )
        monkeypatch.chdir(tmp_path)

        _capture_git_state()

        assert calls and all(kw["cwd"] == REPO_ROOT for _, kw in calls)

    def test_a_run_from_outside_the_checkout_still_finds_the_commit(
        self, tmp_path, monkeypatch
    ):
        """The real git, from a directory that is no repository at all."""
        monkeypatch.delenv("BENCH_GIT_COMMIT", raising=False)
        monkeypatch.chdir(tmp_path)

        result = _capture_git_state()["git_commit"]

        assert result is not None and re.fullmatch(
            r"[0-9a-f]{40}(-dirty)?", result
        )

    def test_the_environment_value_says_where_it_came_from(self, monkeypatch):
        monkeypatch.setenv("BENCH_GIT_COMMIT", f"{FAKE_SHA}-dirty")

        state = _capture_git_state()

        assert state["git_commit"] == f"{FAKE_SHA}-dirty"
        assert state["git_commit_source"] == "env"

    def test_a_git_value_says_so(self, monkeypatch):
        monkeypatch.delenv("BENCH_GIT_COMMIT", raising=False)
        monkeypatch.setattr(sepia_logging.subprocess, "run", _fake_git(""))

        state = _capture_git_state()

        assert state == {
            "git_commit": FAKE_SHA,
            "git_commit_source": "git",
            "git_dirty": False,
            "git_tree": FAKE_SHA,
        }

    def test_an_enclosing_repository_is_not_this_checkout(
        self, tmp_path, monkeypatch
    ):
        # Code copied into another repository's tree: git would answer with
        # that repository's commit and edits.
        monkeypatch.delenv("BENCH_GIT_COMMIT", raising=False)
        monkeypatch.setattr(
            sepia_logging.subprocess,
            "run",
            _fake_git(" M x.py\n", toplevel=tmp_path),
        )

        state = _capture_git_state()

        assert state["git_commit"] is None
        assert state["git_dirty"] is None

    def test_results_and_docs_do_not_dirty_the_tree(
        self, tmp_path, monkeypatch
    ):
        """The robustness scripts write their metrics into data/out/results/,
        and a page preview rewrites docs/: neither is code a run reads.
        """
        monkeypatch.delenv("BENCH_GIT_COMMIT", raising=False)
        repo = tmp_path.resolve()
        git = [
            "git",
            "-C",
            str(repo),
            "-c",
            "user.name=t",
            "-c",
            "user.email=t@t",
        ]
        subprocess.run(["git", "init", "-q", str(repo)], check=True)
        (repo / "x.py").write_text("")
        subprocess.run([*git, "add", "x.py"], check=True)
        subprocess.run(
            [*git, "-c", "commit.gpgsign=false", "commit", "-qm", "x"],
            check=True,
        )
        monkeypatch.setattr(sepia_logging, "_REPO_ROOT", repo)

        for path in ("data/out/results/d/m/metrics.json", "docs/index.html"):
            (repo / path).parent.mkdir(parents=True, exist_ok=True)
            (repo / path).write_text("{}")
        assert _capture_git_state()["git_dirty"] is False

        (repo / "y.py").write_text("")
        assert _capture_git_state()["git_dirty"] is True


class TestFrozenCodeSubmission:
    """A cluster task runs a frozen copy of the tracked tree
    made at submit time, and its record says which copy, whether the tree
    was dirty, and (for a dirty submit) what the diff was.
    """

    @pytest.fixture
    def env_commit(self, monkeypatch):
        for var in (
            "BENCH_GIT_DIRTY",
            "BENCH_GIT_TREE",
            "BENCH_CODE_DIR",
            "BENCH_CODE_TREE",
        ):
            monkeypatch.delenv(var, raising=False)
        monkeypatch.setenv("BENCH_GIT_COMMIT", FAKE_SHA)
        return monkeypatch

    def test_a_clean_submit_records_dirty_false_and_the_tree(self, env_commit):
        env_commit.setenv("BENCH_GIT_DIRTY", "0")
        env_commit.setenv("BENCH_GIT_TREE", "f" * 40)

        state = _capture_git_state()

        assert state["git_dirty"] is False
        assert state["git_tree"] == "f" * 40

    def test_without_the_flag_dirtiness_is_read_off_the_suffix(
        self, env_commit
    ):
        assert _capture_git_state()["git_dirty"] is None
        env_commit.setenv("BENCH_GIT_COMMIT", f"{FAKE_SHA}-dirty")
        assert _capture_git_state()["git_dirty"] is True

    def test_the_record_names_the_source_dir(self, tmp_path, env_commit):
        provenance = _provenance(tmp_path / "out")

        assert provenance["source_dir"] == str(REPO_ROOT)
        assert provenance["frozen_code_dir"] is None
        assert provenance["git_dirty"] is None

    def test_a_dirty_submit_copies_its_saved_diff(self, tmp_path, env_commit):
        code = tmp_path / "src" / "20261002_120000-0123456789ab"
        code.mkdir(parents=True)
        (code / GIT_DIFF_FILENAME).write_text("diff --git a/x.py b/x.py\n")
        env_commit.setattr(sepia_logging, "_REPO_ROOT", code)
        env_commit.setenv("BENCH_CODE_DIR", str(code))
        env_commit.setenv("BENCH_GIT_COMMIT", f"{FAKE_SHA}-dirty")
        env_commit.setenv("BENCH_GIT_DIRTY", "1")

        provenance = _provenance(tmp_path / "out")

        assert provenance["git_dirty"] is True
        assert provenance["frozen_code_dir"] == str(code)
        assert provenance["git_diff"] == GIT_DIFF_FILENAME
        copied = next((tmp_path / "out").rglob(GIT_DIFF_FILENAME))
        assert copied.read_text() == "diff --git a/x.py b/x.py\n"

    def test_a_dirty_submit_copies_its_saved_lfs_files(
        self, tmp_path, env_commit
    ):
        # The diff of an edited LFS split manifest is only
        # its pointer, so the submit saves the file beside the diff.
        code = tmp_path / "src" / "20261002_120000-0123456789ab"
        saved = code / "git_diff_lfs" / "data" / "in" / "x" / "splits.json"
        saved.parent.mkdir(parents=True)
        saved.write_text('{"train": [2]}\n')
        (code / GIT_DIFF_FILENAME).write_text("diff --git a/x.py b/x.py\n")
        env_commit.setattr(sepia_logging, "_REPO_ROOT", code)
        env_commit.setenv("BENCH_CODE_DIR", str(code))
        env_commit.setenv("BENCH_GIT_COMMIT", f"{FAKE_SHA}-dirty")
        env_commit.setenv("BENCH_GIT_DIRTY", "1")

        # Read-only, as in a frozen copy; the run directory's copy is not.
        for path in (saved, *saved.parents[:4]):
            path.chmod(path.stat().st_mode & ~0o222)
        try:
            _provenance(tmp_path / "out")
        finally:
            for path in (saved, *saved.parents[:4]):
                path.chmod(path.stat().st_mode | 0o200)

        run_dir = next((tmp_path / "out").rglob(GIT_DIFF_FILENAME)).parent
        copied = run_dir / "git_diff_lfs" / "data" / "in" / "x" / "splits.json"
        assert copied.read_text() == '{"train": [2]}\n'
        assert os.access(copied.parent, os.W_OK)

    def test_the_code_tree_comes_from_the_submit(self, tmp_path, env_commit):
        env_commit.setenv("BENCH_CODE_TREE", "c" * 64)

        assert _provenance(tmp_path)["git_code_tree"] == "c" * 64

    def test_a_submit_without_a_code_tree_records_none(
        self, tmp_path, env_commit
    ):
        assert _provenance(tmp_path)["git_code_tree"] is None

    @pytest.mark.parametrize(("flag", "recorded"), [("1", True), ("0", False)])
    def test_an_unpushed_submit_is_recorded(
        self, tmp_path, env_commit, flag, recorded
    ):
        """Result selection reads `git_unpushed`."""
        env_commit.setenv("BENCH_UNPUSHED", flag)

        assert _provenance(tmp_path)["git_unpushed"] is recorded

    def test_a_run_not_submitted_through_the_freeze_records_no_push_state(
        self, tmp_path, env_commit
    ):
        assert _provenance(tmp_path)["git_unpushed"] is None

    def test_code_from_outside_the_frozen_copy_refuses_to_run(
        self, tmp_path, env_commit
    ):
        # The live checkout's sepia imported under the frozen copy's commit is
        # the misattribution the copy exists to prevent.
        env_commit.setenv("BENCH_CODE_DIR", str(tmp_path / "elsewhere"))

        with pytest.raises(RuntimeError, match="BENCH_CODE_DIR"):
            BenchmarkLogger(experiment_name="run", output_dir=tmp_path / "out")


class TestCodeTreeOfALocalRun:
    """`git_tree` moves with every results-push commit to
    data/out/results/; git_code_tree, the tree less data/out/results/ and
    site/, does not.
    """

    def test_a_local_run_hashes_its_own_tree(self, tmp_path, monkeypatch):
        from sepia.code_identity import code_tree_sha256

        monkeypatch.delenv("BENCH_GIT_COMMIT", raising=False)

        provenance = _provenance(tmp_path)

        assert provenance["git_code_tree"] == code_tree_sha256(str(REPO_ROOT))

    def test_no_git_no_code_tree(self, tmp_path, monkeypatch):
        monkeypatch.delenv("BENCH_GIT_COMMIT", raising=False)

        def no_git(*args, **kwargs):
            raise FileNotFoundError(2, "No such file or directory: 'git'")

        monkeypatch.setattr(sepia_logging.subprocess, "run", no_git)

        assert _provenance(tmp_path)["git_code_tree"] is None


class TestPythonEnv:
    """Tasks run the live venv, which a `uv sync` mid-array
    changes; the submit-time digest travels in BENCH_PYTHON_ENV_SHA256.
    """

    @pytest.fixture(autouse=True)
    def _clean(self, monkeypatch):
        for var in (
            "BENCH_PYTHON_ENV_SHA256",
            "BENCH_ALLOW_ENV_DRIFT",
            "BENCH_CODE_DIR",
        ):
            monkeypatch.delenv(var, raising=False)

    def test_a_local_run_records_its_env_unchecked(self, tmp_path):
        from sepia.code_identity import python_env_sha256

        provenance = _provenance(tmp_path)

        assert provenance["python_env_sha256"] == python_env_sha256()
        assert provenance["python_env_sha256_at_submit"] is None
        assert provenance["allow_env_drift"] is False
        # Kept beside it: the packages that matter most, by name.
        assert "numpy" in provenance["package_versions"]

    def test_the_env_it_was_submitted_with_runs(self, tmp_path, monkeypatch):
        from sepia.code_identity import python_env_sha256

        monkeypatch.setenv("BENCH_PYTHON_ENV_SHA256", python_env_sha256())

        provenance = _provenance(tmp_path)

        assert (
            provenance["python_env_sha256_at_submit"]
            == provenance["python_env_sha256"]
        )

    def test_a_changed_env_refuses_to_run(self, tmp_path, monkeypatch):
        monkeypatch.setenv("BENCH_PYTHON_ENV_SHA256", "0" * 64)
        code = tmp_path / "code"
        code.mkdir()
        (code / "BENCH_PYTHON_ENV").write_text("gone-package==1.0\n")
        monkeypatch.setattr(sepia_logging, "_REPO_ROOT", code)
        monkeypatch.setenv("BENCH_CODE_DIR", str(code))

        with pytest.raises(RuntimeError, match="changed since submit") as e:
            BenchmarkLogger(experiment_name="run", output_dir=tmp_path / "out")
        assert "gone-package==1.0" in str(e.value)

    def test_a_changed_env_runs_and_says_so_when_allowed(
        self, tmp_path, monkeypatch
    ):
        monkeypatch.setenv("BENCH_PYTHON_ENV_SHA256", "0" * 64)
        monkeypatch.setenv("BENCH_ALLOW_ENV_DRIFT", "1")

        provenance = _provenance(tmp_path)

        assert provenance["python_env_sha256_at_submit"] == "0" * 64
        assert provenance["python_env_sha256"] != "0" * 64
        assert provenance["allow_env_drift"] is True


class TestGitDiff:
    def test_a_dirty_tree_writes_its_diff(self, tmp_path, monkeypatch):
        monkeypatch.delenv("BENCH_GIT_COMMIT", raising=False)
        monkeypatch.setattr(
            sepia_logging.subprocess, "run", _fake_git(" M x.py\n?? new.py\n")
        )

        provenance = _provenance(tmp_path)

        assert provenance["git_commit"] == f"{FAKE_SHA}-dirty"
        assert provenance["git_diff"] == GIT_DIFF_FILENAME
        patch = next(tmp_path.rglob(GIT_DIFF_FILENAME)).read_text()
        # Untracked files are named, since `git diff HEAD` leaves them out.
        assert "# ?? new.py" in patch
        assert "diff --git a/x.py b/x.py" in patch

    def test_an_oversized_diff_is_summarised(self, tmp_path, monkeypatch):
        monkeypatch.delenv("BENCH_GIT_COMMIT", raising=False)
        monkeypatch.setattr(sepia_logging, "_GIT_DIFF_MAX_BYTES", 100)
        monkeypatch.setattr(
            sepia_logging.subprocess,
            "run",
            _fake_git(" M x.py\n", diff="+" * 1_000),
        )

        _provenance(tmp_path)

        patch = next(tmp_path.rglob(GIT_DIFF_FILENAME)).read_text()
        assert "omitted: 1,000 bytes" in patch
        assert "#  1 file changed, 1 insertion(+)" in patch
        assert "+" * 1_000 not in patch

    def test_a_clean_tree_writes_none(self, tmp_path, monkeypatch):
        monkeypatch.delenv("BENCH_GIT_COMMIT", raising=False)
        monkeypatch.setattr(sepia_logging.subprocess, "run", _fake_git(""))

        provenance = _provenance(tmp_path)

        assert provenance["git_diff"] is None
        assert not list(tmp_path.rglob(GIT_DIFF_FILENAME))

    def test_a_failing_diff_never_fails_the_run(self, tmp_path, monkeypatch):
        """Compute nodes can lose git between the probe and the diff, or
        have none at all; the run carries on.
        """
        monkeypatch.delenv("BENCH_GIT_COMMIT", raising=False)
        dirty = _fake_git(" M x.py\n")

        def run(args, **kwargs):
            if args[:2] == ["git", "diff"]:
                raise FileNotFoundError(2, "No such file or directory: 'git'")
            return dirty(args, **kwargs)

        monkeypatch.setattr(sepia_logging.subprocess, "run", run)

        provenance = _provenance(tmp_path)

        assert provenance["git_commit"] == f"{FAKE_SHA}-dirty"
        assert provenance["git_diff"] is None

    def test_no_git_at_all(self, tmp_path, monkeypatch):
        monkeypatch.delenv("BENCH_GIT_COMMIT", raising=False)

        def no_git(*args, **kwargs):
            raise FileNotFoundError(2, "No such file or directory: 'git'")

        monkeypatch.setattr(sepia_logging.subprocess, "run", no_git)

        provenance = _provenance(tmp_path)

        assert provenance["git_commit"] is None
        assert provenance["git_commit_source"] is None
        assert provenance["git_diff"] is None


class TestRunRecord:
    def test_config_path_and_run_kind(self, tmp_path):
        provenance = _provenance(
            tmp_path,
            config={
                "config_path": "leaderboard/configs/master_ablation_l3.yaml",
                "run_kind": "ablation",
            },
        )

        assert provenance["config_path"] == (
            "leaderboard/configs/master_ablation_l3.yaml"
        )
        assert provenance["run_kind"] == "ablation"

    def test_run_kind_defaults_to_benchmark(self, tmp_path):
        provenance = _provenance(tmp_path, config={})

        assert provenance["run_kind"] == "benchmark"
        assert provenance["config_path"] is None

    def test_start_end_and_duration_in_utc(self, tmp_path):
        timing = _provenance(tmp_path)["timing"]

        started = datetime.fromisoformat(timing["started_at"])
        finished = datetime.fromisoformat(timing["finished_at"])
        assert started.utcoffset().total_seconds() == 0
        assert finished >= started
        assert timing["duration_seconds"] >= 0

    def test_xformers_is_recorded_only_when_installed(self, tmp_path):
        versions = _provenance(tmp_path)["package_versions"]

        try:
            expected = metadata.version("xformers")
        except metadata.PackageNotFoundError:
            assert "xformers" not in versions
        else:
            assert versions["xformers"] == expected


class TestTheLeaderboardStampsTheRun:
    """`leaderboard.benchmark.benchmark` puts `--config_path` and
    `run_kind` on the master, which every pipeline config starts from.
    """

    CONFIGS = REPO_ROOT / "leaderboard" / "configs"

    def _pipeline_config(
        self, monkeypatch, config_path: Path, dataset: str, model: str
    ) -> dict:
        import leaderboard.benchmark as lb

        seen: dict = {}

        def run(dataset_key, model_key, config):
            seen.update(
                lb._build_pipeline_config(dataset_key, model_key, config)
            )

        monkeypatch.setitem(
            lb.DATASETS[dataset], "generate_fn", lambda config: None
        )
        monkeypatch.setattr(lb, "_extract_features", lambda **kwargs: None)
        monkeypatch.setattr(lb, "_run_benchmark", run)
        lb.benchmark(dataset=dataset, model=model, config_path=config_path)
        return seen

    def test_benchmark_master(self, monkeypatch):
        path = self.CONFIGS / "master.yaml"

        config = self._pipeline_config(
            monkeypatch, path, "her2_ihc_40x", "squall"
        )

        assert config["config_path"] == str(path)
        assert config["run_kind"] == "benchmark"

    def test_a_master_that_declares_its_kind_keeps_it(self, monkeypatch):
        """A master's own `run_kind` wins over the "benchmark" default.
        master.yaml, patched to declare "ablation", stands in for an
        ablation master.
        """
        import leaderboard.benchmark as lb

        path = self.CONFIGS / "master.yaml"
        load = lb._load_leaderboard_config
        monkeypatch.setattr(
            lb,
            "_load_leaderboard_config",
            lambda config_path: {**load(config_path), "run_kind": "ablation"},
        )

        config = self._pipeline_config(
            monkeypatch, path, "her2_ihc_40x", "squall"
        )

        assert config["config_path"] == str(path)
        assert config["run_kind"] == "ablation"
