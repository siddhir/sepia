import os
import subprocess
import sys

import yaml
from huggingface_hub.utils import GatedRepoError, RepositoryNotFoundError

from leaderboard import registry
from leaderboard.models import MODELS
from scripts.setup.models import (
    ModelSpec,
    check_all_models,
    check_model_access,
    model_specs,
)
from sepia.utils import REPO_ROOT

# Model entries in leaderboard.models.MODELS (every model the code can
# load) that are deliberately absent from the model registry,
# leaderboard.registry.MODELS, and so are never benchmarked (the pairs are
# built from the registry, so a missing entry is a silent, not a loud,
# failure). The same entries have no Hub repository, no facts entry and no
# setup download.
_NOT_BENCHMARKED = {
    "tiny_backbone",  # the synthetic test backbone, not a benchmark model
    # entry -- see leaderboard/models/tiny_backbone/model.py.
}


class FakeApi:
    def __init__(self, outcome):
        self._outcome = outcome

    def model_info(self, repo_id, token):
        if isinstance(self._outcome, Exception):
            raise self._outcome
        return self._outcome


def _fake_snapshot_download(repo_id, token):
    return f"/fake/cache/{repo_id}"


class TestCheckModelAccess:
    def test_accessible_when_model_info_succeeds(self, monkeypatch):
        monkeypatch.setenv("HF_TOKEN", "hf_x")
        spec = ModelSpec("uni2h", "MahmoodLab/UNI2-h")

        result = check_model_access(
            spec,
            api=FakeApi(outcome={"id": "MahmoodLab/UNI2-h"}),
            snapshot_download_fn=_fake_snapshot_download,
        )

        assert result.status == "accessible"

    def test_weights_download_failed_when_snapshot_download_raises(
        self, monkeypatch
    ):
        monkeypatch.setenv("HF_TOKEN", "hf_x")
        spec = ModelSpec("uni2h", "MahmoodLab/UNI2-h")

        def _raising_snapshot_download(repo_id, token):
            raise OSError("disk full")

        result = check_model_access(
            spec,
            api=FakeApi(outcome={"id": "MahmoodLab/UNI2-h"}),
            snapshot_download_fn=_raising_snapshot_download,
        )

        assert result.status == "weights_download_failed"
        assert "disk full" in result.detail

    def test_no_token_when_env_var_missing(self, monkeypatch):
        monkeypatch.delenv("HF_TOKEN", raising=False)
        spec = ModelSpec("uni2h", "MahmoodLab/UNI2-h")

        result = check_model_access(spec, api=FakeApi(outcome={}))

        assert result.status == "no_token"
        assert "HF_TOKEN" in result.detail

    def test_the_download_is_given_hf_token(self, monkeypatch):
        monkeypatch.setenv("HF_TOKEN", "hf_x")
        spec = next(s for s in model_specs() if s.name == "hoptimus1")
        seen = {}

        def _download(repo_id, token):
            seen["token"] = token
            return f"/fake/cache/{repo_id}"

        result = check_model_access(
            spec, api=FakeApi(outcome={}), snapshot_download_fn=_download
        )

        assert result.status == "accessible"
        assert seen["token"] == "hf_x"

    def test_gated_denied_reports_request_url(self, monkeypatch):
        monkeypatch.setenv("HF_TOKEN", "hf_x")
        spec = ModelSpec("hibou_l", "histai/hibou-l")

        result = check_model_access(
            spec, api=FakeApi(outcome=GatedRepoError("nope"))
        )

        assert result.status == "gated_denied"
        assert "https://huggingface.co/histai/hibou-l" in result.detail

    def test_not_found_reported_distinctly(self, monkeypatch):
        monkeypatch.setenv("HF_TOKEN", "hf_x")
        spec = ModelSpec("x", "owkin/does-not-exist")

        result = check_model_access(
            spec, api=FakeApi(outcome=RepositoryNotFoundError("nope"))
        )

        assert result.status == "not_found"


class TestTheDownloadIsTheCurrentHead:
    """Nothing is pinned: the access check and the download name no
    revision, so the Hub serves its current head, and a model with
    `HF_FILES` has those files fetched rather than the whole repository.
    """

    def _calls(self, monkeypatch, spec):
        monkeypatch.setenv("HF_TOKEN", "hf_x")
        calls: list[dict] = []

        class _Api:
            def model_info(self, repo_id, **kwargs):
                calls.append({"kind": "info", "repo": repo_id, **kwargs})

        def snapshot(repo_id, **kwargs):
            calls.append({"kind": "snapshot", "repo": repo_id, **kwargs})
            return "/cache"

        def file(repo_id, **kwargs):
            calls.append({"kind": "file", "repo": repo_id, **kwargs})
            return "/cache/file"

        result = check_model_access(spec, _Api(), snapshot, file)
        assert result.status == "accessible"
        return calls

    def test_a_repository_is_downloaded_whole_at_its_head(self, monkeypatch):
        calls = self._calls(monkeypatch, ModelSpec("uni", "MahmoodLab/UNI"))

        assert [c["kind"] for c in calls] == ["info", "snapshot"]
        assert all("revision" not in c for c in calls)

    def test_hf_files_are_downloaded_one_by_one(self, monkeypatch):
        (gpfm,) = [s for s in model_specs() if s.name == "gpfm"]
        assert gpfm.files == ("GPFM.pth",)

        calls = self._calls(monkeypatch, gpfm)

        assert [c["kind"] for c in calls] == ["info", "file"]
        assert calls[1]["filename"] == "GPFM.pth"
        assert all("revision" not in c for c in calls)


class TestCheckAllModels:
    def test_filters_by_only(self, monkeypatch):
        monkeypatch.setenv("HF_TOKEN", "hf_x")

        results = check_all_models(
            only=["uni2h", "hibou_l"],
            api=FakeApi(outcome={}),
            snapshot_download_fn=_fake_snapshot_download,
        )

        assert {r.name for r in results} == {"uni2h", "hibou_l"}

    def test_defaults_to_all_specs_when_only_is_none(self, monkeypatch):
        monkeypatch.setenv("HF_TOKEN", "hf_x")

        results = check_all_models(
            api=FakeApi(outcome={}),
            snapshot_download_fn=_fake_snapshot_download,
            hf_hub_download_fn=lambda repo_id, **kwargs: "/cache/file",
        )

        assert len(results) == len(model_specs())


class TestModelSpecsAreTheModelFiles:
    def test_one_spec_per_model_in_models_order(self):
        specs = model_specs()

        assert [s.name for s in specs] == [
            k for k in MODELS if k not in _NOT_BENCHMARKED
        ]
        for spec in specs:
            module = sys.modules[MODELS[spec.name].__module__]
            assert spec.repo_id == module.HF_REPO

    def test_listing_the_models_builds_and_imports_nothing_heavy(self):
        """`make setup` reads `HF_REPO` without building a model: the model
        files import timm and transformers inside `build()` only.
        """
        code = (
            "import sys\n"
            "from leaderboard.models import MODELS\n"
            "from scripts.setup.models import model_specs\n"
            "assert len(model_specs()) == len(MODELS) - 1\n"
            "heavy = {'timm', 'transformers'} & set(sys.modules)\n"
            "assert not heavy, heavy\n"
        )
        result = subprocess.run(
            [sys.executable, "-c", code],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            env={**os.environ, "PYTHONPATH": str(REPO_ROOT)},
        )

        assert result.returncode == 0, result.stderr


class TestModelRegistryCoverage:
    """Regression test for a silent failure: a model entry in
    leaderboard.models.MODELS but missing from the model registry,
    leaderboard.registry.MODELS, is never benchmarked -- no error, no
    warning, just an absent row on the leaderboard.
    """

    def test_the_model_registry_is_every_model_entry_less_the_fixture(self):
        assert set(registry.MODELS) == set(MODELS) - _NOT_BENCHMARKED
        assert len(registry.MODELS) == len(MODELS) - len(_NOT_BENCHMARKED)
        assert "tiny_backbone" not in registry.MODELS

    def test_every_model_is_declared_in_its_five_places(self):
        """`docs/adding_a_model.md`'s five edits: the model file's
        `HF_REPO`, the `MODELS` entry, the client config, the master block
        (read into the model registry), and the facts entry with its access value.
        """
        facts = yaml.safe_load(
            (
                REPO_ROOT
                / "docs"
                / "leaderboard"
                / "content"
                / "model_facts.yaml"
            ).read_text()
        )["models"]
        configs = REPO_ROOT / "leaderboard" / "configs" / "models"
        problems = []
        for key, build in MODELS.items():
            if key in _NOT_BENCHMARKED:
                continue
            module = sys.modules[build.__module__]
            if not isinstance(getattr(module, "HF_REPO", None), str):
                problems.append(f"{key}: no HF_REPO in its model.py")
            if not (configs / f"{key}_client.yaml").is_file():
                problems.append(f"{key}: no {key}_client.yaml")
            if key not in registry.MODELS:
                problems.append(
                    f"{key}: no master.yaml block, so not registered"
                )
            access = (facts.get(key) or {}).get("access")
            if access not in ("public", "gated", "internal"):
                problems.append(f"{key}: model_facts.yaml access {access!r}")

        assert not problems, problems
