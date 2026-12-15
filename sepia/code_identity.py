"""What code and which Python environment a run used, as two digests.

Standard library only, on purpose: a cluster submit script can run this
file as a script with `python -I` on the login node at submit time, and
`sepia/logging.py` imports it at run start. Both ends must compute the same
value, and importing `sepia.logging` (numpy, pandas, wandb) at submit would
cost seconds.

- `code_tree_sha256`: a hash of the tracked tree less `CODE_TREE_EXCLUDED`
  (`data/out/results/`, `site/`, the committed robustness metrics and
  `docs/`). `git_tree` changes with every commit of pushed results, which
  only touches `data/out/results/`, so two runs on identical code would
  record different trees.
- `python_env_sha256`: a hash of the distributions installed in the
  interpreter's own site-packages. Tasks run the live venv, and a `uv
  sync` mid-array would change it under every later task.

Usage (prints the digest):
    python -I sepia/code_identity.py code-tree <repo>
    python -I sepia/code_identity.py python-env [<file for the name==version list>]
"""

from __future__ import annotations

# Standard library only (module docstring): a cluster task can also
# run this file with `python -I` from `/` at its start, to refuse a
# venv changed since submit.
import hashlib
import re
import subprocess
import sys
import sysconfig
from importlib import metadata
from pathlib import Path

#: Path prefixes left out of `code_tree_sha256` and `git_dirty`: what is
#: committed between runs without changing any code, and that no run
#: reads. The committed results and the published page (the results
#: push, the page build);
#: the robustness retrieval metrics, which the robustness push commits;
#: and docs/, which only tests read. The rest of
#: data/out/ stays: a run with no `data_dir` reads the tracked
#: data/out/datasets/<name>/metadata.csv (generate_mihic.py, generate_her2_ihc_40x.py).
CODE_TREE_EXCLUDED = (
    "data/out/results/",
    "site/",
    "docs/",
)


def code_tree_sha256(repo: str, rev: str = "HEAD", timeout: float = 60) -> str:
    """sha256 over the `git ls-tree -r --full-tree -z <rev>` entries of
    `repo` (mode, type, blob sha and path, NUL-terminated) whose path is
    not under `CODE_TREE_EXCLUDED`. Raises when git fails.

    Recorded as `git_code_tree` (of HEAD, so read with `git_dirty`) and
    preferred by `leaderboard.ranking` to tell runs on identical code: the
    entry bytes and `CODE_TREE_EXCLUDED` decide which runs compare equal.
    """
    out = subprocess.run(
        ["git", "-C", str(repo), "ls-tree", "-r", "--full-tree", "-z", rev],
        capture_output=True,
        check=True,
        timeout=timeout,
    ).stdout
    excluded = tuple(prefix.encode() for prefix in CODE_TREE_EXCLUDED)
    digest = hashlib.sha256()
    for entry in out.split(b"\0"):
        if entry and not entry.split(b"\t", 1)[1].startswith(excluded):
            digest.update(entry + b"\0")
    return digest.hexdigest()


def python_env_lines() -> list[str]:
    """Sorted `name==version` of every distribution in this interpreter's
    site-packages, plus `python==<version>`.

    Only the purelib/platlib directories are searched, not sys.path: a task
    puts the frozen copy on PYTHONPATH and the editable install's `.pth`
    adds the live checkout, neither of which is the environment. Names are
    normalised (PEP 503); a name installed at two versions appears twice,
    at one version once.
    """
    paths = sorted({
        sysconfig.get_paths()[key] for key in ("purelib", "platlib")
    })
    lines = {f"python=={sys.version.split()[0]}"}
    for dist in metadata.distributions(path=paths):
        name = re.sub(r"[-_.]+", "-", dist.metadata["Name"] or "").lower()
        if name:
            lines.add(f"{name}=={dist.version}")
    return sorted(lines)


def python_env_sha256(lines: list[str] | None = None) -> str:
    """sha256 of `python_env_lines()` (or of `lines`), one per line.

    Compared with the submit-time value (`BENCH_PYTHON_ENV_SHA256`) at task
    start by a cluster task script and at run start by `sepia.logging`.
    """
    if lines is None:
        lines = python_env_lines()
    return hashlib.sha256("".join(f"{x}\n" for x in lines).encode()).hexdigest()


def main(argv: list[str]) -> int:
    if len(argv) == 2 and argv[0] == "code-tree":
        print(code_tree_sha256(argv[1]))
        return 0
    if argv[:1] == ["python-env"] and len(argv) <= 2:
        lines = python_env_lines()
        if len(argv) == 2:
            Path(argv[1]).write_text("".join(f"{x}\n" for x in lines))
        print(python_env_sha256(lines))
        return 0
    # The module docstring is the usage text: keep its two Usage lines in
    # step with the commands above.
    print(__doc__, file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
