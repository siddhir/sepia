"""Provenance records for the retained HER2 scanner robustness benchmark."""

from pathlib import Path

from scripts.hub_revisions import HER2_TILES_REPO_ID, recorded_revision
from sepia.logging import (
    PROTOCOL_VERSION,
    _capture_code_dir,
    _capture_code_tree,
    _capture_git_state,
    _capture_python_env,
    _env_flag,
)


def her2_provenance(dataset_dir: str, model_name: str) -> dict:
    """Capture code, environment, protocol and HER2 tile-set revision."""
    git_state = _capture_git_state()
    return {
        **git_state,
        "git_code_tree": _capture_code_tree(git_state),
        "git_unpushed": _env_flag("BENCH_UNPUSHED"),
        **_capture_code_dir(),
        **_capture_python_env(),
        "protocol_version": PROTOCOL_VERSION,
        "model_name": model_name,
        "dataset_repo_id": HER2_TILES_REPO_ID,
        "dataset_revision": recorded_revision(Path(dataset_dir)),
    }
