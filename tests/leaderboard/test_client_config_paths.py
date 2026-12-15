"""Every client config runs from a clean checkout on any machine.

A `*_2_client.yaml` that named its data directory or split manifest by an
absolute path would raise FileNotFoundError from a clean checkout, or
silently read whatever commit another clone was at. Rewriting the tracked
configs at setup time would leave the tree dirty, and a benchmark submit
refuses a dirty tree.

The scheme: `data_dir: !output datasets/<download>` resolves against
OUTPUT_DIR (`sepia.utils.resolve_output_dir`, where `make setup` downloads and
the benchmark writes its features and run outputs), and the manifest
is a repo-relative `!path` to the committed file. These tests hold every
client config to it, check the two tags resolve as intended, and check the
runtime guard that refuses a manifest from outside the checkout.
"""

import pickle

import pytest
import yaml

from leaderboard import benchmark
from scripts.setup.configs import (
    client_config_path_nodes,
    verify_dataset_config,
)
from scripts.setup.datasets import DATASET_SPECS
from sepia.utils import (
    REPO_ROOT,
    CustomLoader,
    Path,
    committed_results_dir,
    resolve_output_dir,
    run_outputs_dir,
)

CONFIG_DIR = REPO_ROOT / "leaderboard" / "configs" / "datasets"
CLIENT_CONFIGS = sorted(CONFIG_DIR.glob("*_2_client.yaml"))


def _spec_for(config_name: str):
    """The DatasetSpec whose download feeds `config_name`, and its manifest."""
    for spec in DATASET_SPECS:
        if config_name in spec.config_names:
            manifest = dict(spec.manifest_path_by_config).get(
                config_name, spec.manifest_path
            )
            return spec, manifest
    return None, None


@pytest.mark.parametrize("config_path", CLIENT_CONFIGS, ids=lambda p: p.name)
class TestClientConfigPaths:
    def test_every_manifest_is_a_repo_relative_path_to_a_committed_file(
        self, config_path
    ):
        _, manifests = client_config_path_nodes(config_path)
        for key, node in manifests.items():
            assert node.tag == "!path", (
                f"{key} is {node.value!r}, not a `!path`: an absolute path "
                "reads another clone's manifest, at whatever commit it is at"
            )
            resolved = (config_path.parent / node.value).resolve()
            assert resolved.is_relative_to(REPO_ROOT.resolve()), resolved
            assert resolved.is_file(), f"{key} names a missing {resolved}"

    def test_data_dir_is_where_setup_downloads(self, config_path):
        config_name = config_path.name.removesuffix("_2_client.yaml")
        spec, manifest = _spec_for(config_name)
        data_dir, _ = client_config_path_nodes(config_path)
        assert data_dir is not None
        assert data_dir.tag == "!output", (
            f"data_dir is {data_dir.value!r}: a literal path is one "
            "machine's, and `make setup` would have to rewrite it"
        )
        assert data_dir.value == spec.output_dir
        assert (
            verify_dataset_config(
                config_path,
                output_subdir=spec.output_dir,
                manifest_path=REPO_ROOT / manifest if manifest else None,
            )
            == []
        )


@pytest.fixture
def no_exported_output_dir(monkeypatch):
    """No OUTPUT_DIR in the process environment, so `.env` decides:
    `leaderboard.benchmark`'s `load_dotenv()` exports the checkout's at
    import, which would otherwise win over a test repo's `.env`.
    """
    monkeypatch.delenv("OUTPUT_DIR", raising=False)


@pytest.mark.usefixtures("no_exported_output_dir")
class TestOutputTag:
    def _load(self, tmp_path, text):
        config = tmp_path / "c.yaml"
        config.write_text(text)
        with open(config) as f:
            return yaml.load(f, Loader=CustomLoader)

    def test_resolves_against_the_env_output_dir(self, tmp_path, monkeypatch):
        repo = tmp_path / "repo"
        repo.mkdir()
        (repo / ".env").write_text("OUTPUT_DIR=/scratch/sepia\n")
        monkeypatch.setattr("sepia.utils.REPO_ROOT", repo)
        cfg = self._load(tmp_path, "dataset:\n  data_dir: !output datasets/x\n")
        assert cfg["dataset"]["data_dir"] == Path("/scratch/sepia/datasets/x")

    def test_falls_back_to_the_checkout_data_out(self, tmp_path, monkeypatch):
        repo = tmp_path / "repo"
        repo.mkdir()
        monkeypatch.setattr("sepia.utils.REPO_ROOT", repo)
        cfg = self._load(tmp_path, "data_dir: !output datasets/x\n")
        assert cfg["data_dir"] == repo / "data" / "out" / "datasets" / "x"

    def test_an_exported_output_dir_moves_the_datasets_too(
        self, tmp_path, monkeypatch
    ):
        """The exported value wins for the datasets, the features and the
        run outputs alike: if the datasets followed `.env` while the others
        followed an exported OUTPUT_DIR,
        `OUTPUT_DIR=/elsewhere python leaderboard/benchmark.py` would split
        the three trees.
        """
        repo = tmp_path / "repo"
        repo.mkdir()
        (repo / ".env").write_text("OUTPUT_DIR=/scratch/sepia\n")
        monkeypatch.setattr("sepia.utils.REPO_ROOT", repo)
        monkeypatch.setenv("OUTPUT_DIR", "/elsewhere")
        cfg = self._load(tmp_path, "data_dir: !output datasets/x\n")
        assert cfg["data_dir"] == Path("/elsewhere/datasets/x")

    def test_matches_setup_resolution(self, tmp_path, monkeypatch):
        """Setup downloads to `resolve_output_dir(repo) / spec.output_dir`;
        the tag must land on the same directory, for every spec.
        """
        repo = tmp_path / "repo"
        repo.mkdir()
        (repo / ".env").write_text("OUTPUT_DIR=/scratch/sepia\n")
        monkeypatch.setattr("sepia.utils.REPO_ROOT", repo)
        for spec in DATASET_SPECS:
            cfg = self._load(tmp_path, f"d: !output {spec.output_dir}\n")
            assert cfg["d"] == resolve_output_dir(repo) / spec.output_dir

    def test_a_relative_output_dir_is_the_checkouts(
        self, tmp_path, monkeypatch
    ):
        """Resolved against the working directory, the same `.env` would
        name another tree from every directory.
        """
        repo = tmp_path / "repo"
        elsewhere = tmp_path / "elsewhere"
        repo.mkdir()
        elsewhere.mkdir()
        (repo / ".env").write_text("OUTPUT_DIR=scratch/sepia\n")
        monkeypatch.chdir(elsewhere)

        assert resolve_output_dir(repo) == repo / "scratch" / "sepia"
        assert resolve_output_dir(repo).is_absolute()

    def test_a_tilde_is_expanded(self, tmp_path, monkeypatch):
        repo = tmp_path / "repo"
        repo.mkdir()
        (repo / ".env").write_text("OUTPUT_DIR=~/sepia-out\n")
        monkeypatch.setenv("HOME", str(tmp_path / "home"))

        assert resolve_output_dir(repo) == tmp_path / "home" / "sepia-out"

    def test_refuses_an_absolute_path(self, tmp_path):
        with pytest.raises(yaml.constructor.ConstructorError, match="relative"):
            self._load(tmp_path, "data_dir: !output /lustre/x\n")

    def test_resolved_value_is_a_plain_path(self, tmp_path):
        """What lands in the merged config, the run record (`default=str`)
        and a pickled config is the resolved path, never the tag.
        """
        cfg = self._load(tmp_path, "data_dir: !output datasets/x\n")
        assert type(cfg["data_dir"]) is type(Path("/"))
        assert cfg["data_dir"].is_absolute()
        assert pickle.loads(pickle.dumps(cfg)) == cfg


class TestBenchmarkOutputDir:
    """`!output` anchors a relative OUTPUT_DIR to the checkout. The
    benchmark takes its root from `resolve_output_dir` too: resolving it
    against the working directory instead would, with
    `OUTPUT_DIR=data/rel` and a command started elsewhere, put the
    datasets and the features in two trees.
    """

    def test_the_benchmark_has_no_reader_of_its_own(self):
        assert benchmark.OUTPUT_DIR == resolve_output_dir()
        assert not hasattr(benchmark, "_output_dir")


class TestOneOutputDirRule:
    """OUTPUT_DIR has one reader (`resolve_output_dir`) for the datasets,
    the features and the run outputs, so they cannot disagree; the
    committed results never follow it.
    """

    @pytest.fixture
    def repo(self, tmp_path):
        repo = tmp_path / "repo"
        repo.mkdir()
        (repo / ".env").write_text("OUTPUT_DIR=/scratch/sepia\n")
        return repo

    def test_unset_everything_is_under_data_out(self, tmp_path, monkeypatch):
        monkeypatch.delenv("OUTPUT_DIR", raising=False)
        out = tmp_path / "data" / "out"

        assert resolve_output_dir(tmp_path) == out
        assert run_outputs_dir(tmp_path) == out / "results"
        assert committed_results_dir(tmp_path) == out / "results"

    def test_env_file_moves_datasets_features_and_run_outputs(
        self, repo, monkeypatch
    ):
        monkeypatch.delenv("OUTPUT_DIR", raising=False)

        assert resolve_output_dir(repo) == Path("/scratch/sepia")
        assert run_outputs_dir(repo) == Path("/scratch/sepia/results")

    def test_an_exported_value_wins_over_the_env_file(self, repo, monkeypatch):
        monkeypatch.setenv("OUTPUT_DIR", "/elsewhere")

        assert resolve_output_dir(repo) == Path("/elsewhere")
        assert run_outputs_dir(repo) == Path("/elsewhere/results")

    def test_an_empty_export_counts_as_unset(self, repo, monkeypatch):
        """What `load_dotenv()` exports from an `OUTPUT_DIR=` line."""
        monkeypatch.setenv("OUTPUT_DIR", "")

        assert resolve_output_dir(repo) == Path("/scratch/sepia")

    def test_the_committed_results_stay_in_the_checkout(
        self, repo, monkeypatch
    ):
        monkeypatch.setenv("OUTPUT_DIR", "/elsewhere")

        assert committed_results_dir(repo) == repo / "data" / "out" / "results"


class TestManifestGuard:
    def test_refuses_a_manifest_outside_the_checkout(self, monkeypatch):
        monkeypatch.delenv(benchmark.ALLOW_EXTERNAL_MANIFEST_ENV, raising=False)
        cfg = {"splits_provider": {"path": "/lustre/other/clone/splits.json"}}
        with pytest.raises(ValueError, match="outside this checkout"):
            benchmark._check_manifests_inside_repo("endonuke", cfg)

    def test_checks_hancocks_splits_path_too(self, monkeypatch):
        monkeypatch.delenv(benchmark.ALLOW_EXTERNAL_MANIFEST_ENV, raising=False)
        cfg = {"dataset": {"splits_path": Path("/elsewhere/splits.json")}}
        with pytest.raises(ValueError, match="dataset.splits_path"):
            benchmark._check_manifests_inside_repo("hancock", cfg)

    def test_the_override_lets_it_through(self, monkeypatch):
        monkeypatch.setenv(benchmark.ALLOW_EXTERNAL_MANIFEST_ENV, "1")
        cfg = {"folds_provider": {"path": "/elsewhere/splits.json"}}
        benchmark._check_manifests_inside_repo("adel", cfg)

    def test_a_committed_manifest_passes(self, monkeypatch):
        monkeypatch.delenv(benchmark.ALLOW_EXTERNAL_MANIFEST_ENV, raising=False)
        cfg = {
            "folds_provider": {
                "path": REPO_ROOT / "data/in/adel/splits_nested.json"
            }
        }
        benchmark._check_manifests_inside_repo("adel", cfg)

    def test_runs_when_a_dataset_config_is_built(self, tmp_path, monkeypatch):
        monkeypatch.delenv(benchmark.ALLOW_EXTERNAL_MANIFEST_ENV, raising=False)
        client = tmp_path / "x_2_client.yaml"
        client.write_text(
            "splits_provider:\n  path: /stale/clone/splits.json\n"
        )
        config = {"x": {"configs": [client]}}
        monkeypatch.setitem(benchmark.DATASETS, "x", {})
        with pytest.raises(ValueError, match="outside this checkout"):
            benchmark._build_dataset_config("x", config)

    def test_every_master_entry_builds(self, monkeypatch):
        monkeypatch.delenv(benchmark.ALLOW_EXTERNAL_MANIFEST_ENV, raising=False)
        config = benchmark._load_leaderboard_config(
            REPO_ROOT / "leaderboard" / "configs" / "master.yaml"
        )
        built = [
            key
            for key in benchmark.DATASETS
            if key in config
            and benchmark._build_dataset_config(key, config) is not None
        ]
        assert len(built) >= 21
