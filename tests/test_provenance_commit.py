"""A result must be attributable to the code that produced it.

A cluster submit script resolves HEAD on the login node, where git exists,
and exports `BENCH_GIT_COMMIT`; the runtime prefers it and still falls back to
asking git directly for a local run.
"""

import re

from sepia.logging import _capture_git_state


class TestCaptureGitCommit:
    def test_blank_environment_falls_back_to_git(self, monkeypatch):
        """An exported-but-empty variable must not mask a working git."""
        monkeypatch.setenv("BENCH_GIT_COMMIT", "   ")

        result = _capture_git_state()["git_commit"]

        # A 40-hex sha, with `-dirty` when the checkout has local edits.
        assert result is not None and re.fullmatch(
            r"[0-9a-f]{40}(-dirty)?", result
        )
