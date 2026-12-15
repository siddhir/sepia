"""The benchmark-model skill's page command keeps the official result filters."""

from __future__ import annotations

import json
import re
import shlex
from pathlib import Path

import pytest

from docs.leaderboard import build_data as site_build
from sepia.logging import PROTOCOL_VERSION

REPO_ROOT = Path(__file__).resolve().parents[2]
SKILL = REPO_ROOT / ".claude" / "skills" / "benchmark-model" / "SKILL.md"


def _commands() -> list[str]:
    """The skill's shell lines, continuation lines joined."""
    blocks = re.findall(r"```bash\n(.*?)```", SKILL.read_text(), re.DOTALL)
    return [
        " ".join(line.split())
        for block in blocks
        for line in block.replace("\\\n", " ").splitlines()
        if line.strip()
    ]


def _command(marker: str, fill: dict[str, str] | None = None) -> list[str]:
    """The one command containing `marker`, its placeholders filled."""
    found = [c for c in _commands() if marker in c]
    assert len(found) == 1, (marker, found)
    line = found[0]
    for placeholder, value in (fill or {}).items():
        line = line.replace(placeholder, value)
    return shlex.split(line)


def _after(argv: list[str], word: str) -> list[str]:
    return argv[argv.index(word) + 1 :]


def _options(argv: list[str]) -> dict[str, str]:
    return {
        a: b
        for a, b in zip(argv, argv[1:], strict=False)
        if a.startswith("--") and not b.startswith("--")
    }


# ---------------------------------------------------------------- page

#: A local run: current protocol, a clean known commit, no frozen copy.
LOCAL = {
    "protocol_version": PROTOCOL_VERSION,
    "git_commit": "c" * 40,
    "git_dirty": False,
}


def _write(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload))


def _page_flags() -> list[str]:
    (line,) = [c for c in _commands() if c.startswith("make page")]
    match = re.fullmatch(r'make page PAGE_FLAGS="([^"]*)"', line)
    assert match, line
    return match.group(1).split()


class _StoppedError(Exception):
    pass


def test_the_preview_shows_a_local_run_and_filters_committed_results(
    tmp_path, monkeypatch
):
    flags = _page_flags()
    assert "--allow-unattributed" not in flags
    live = tmp_path / "out" / "results"
    _write(
        live
        / "mihic"
        / "uni2h"
        / "run"
        / "20990101_000000"
        / "final_results.json",
        {"test_accuracy": 0.123, "provenance": LOCAL},
    )
    committed = tmp_path / "repo" / "data" / "out" / "results"
    for model, value, provenance in (
        ("uni2h", 0.7, {**LOCAL, "frozen_code_dir": "/shared/src/1-abc"}),
        ("virchow2", 0.6, LOCAL),  # unattributed: the official build drops it
    ):
        _write(
            committed / "her2_ihc_40x" / model / "final_results.json",
            {
                "metrics": {"test_accuracy": value, "provenance": provenance},
                "run_timestamp": "20260101_000000",
                "source": "published",
            },
        )
    monkeypatch.setenv("OUTPUT_DIR", str(tmp_path / "out"))
    real_build = site_build.build_leaderboard_data
    real_scan = site_build.scan_committed_results
    seen: dict = {}

    def spy(_root, run_outputs, **kwargs):
        seen.update(run_outputs=run_outputs, **kwargs)
        raise _StoppedError

    monkeypatch.setattr(site_build, "build_leaderboard_data", spy)
    with pytest.raises(_StoppedError):
        site_build.main(flags)

    assert seen["run_outputs"] == live
    assert seen["allow_unattributed"] is False
    assert seen["allow_unattributed_live"] is True
    # Without the live flag the local run is dropped as unattributed.
    assert site_build.scan_run_outputs(live, allow_old_protocol=True) == {}

    monkeypatch.setattr(
        site_build,
        "scan_committed_results",
        lambda _dir, *a, **k: real_scan(committed, *a, **k),
    )
    data = real_build(REPO_ROOT, seen.pop("run_outputs"), **seen)
    pairs = {(r["model"], r["dataset"]) for r in data["results"]}

    assert ("uni2h", "mihic") in pairs  # the local run
    assert ("uni2h", "her2_ihc_40x") in pairs  # attributed, committed
    assert ("virchow2", "her2_ihc_40x") not in pairs  # unattributed, committed


def test_the_live_flag_needs_the_live_tree():
    with pytest.raises(SystemExit):
        site_build.main(["--allow-unattributed-live"])
