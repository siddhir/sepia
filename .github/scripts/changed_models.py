"""The model keys a change registers or edits, with their access.

For `.github/workflows/new-model.yml`, which runs each key on synthetic
data. Prints one `<key> <access>` line per model, the model's `access` in
`docs/leaderboard/content/model_facts.yaml` (`public`, `gated`,
`internal`, or `unknown` when the key has none).

    python .github/scripts/changed_models.py --base <sha>   # the diff to HEAD
    python .github/scripts/changed_models.py --keys phikon uni

A key is changed when `git diff <base>...HEAD` touches its package
(`leaderboard/models/<key>/`) or its client config
(`leaderboard/configs/models/<key>_client.yaml`). Shared model code
(`leaderboard/models/backbone.py`, the extraction) maps to no key.
Standard library only, so it runs before the install: the facts file is
read line by line, not as YAML.
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
MODELS_DIR = "leaderboard/models"
MODEL_FACTS = "docs/leaderboard/content/model_facts.yaml"
CLIENT_CONFIG = re.compile(r"^leaderboard/configs/models/(\w+)_client\.yaml$")
PACKAGE_FILE = re.compile(rf"^{MODELS_DIR}/(\w+)/")
#: A model's entry under `models:` (two spaces) and its `access` (four).
FACTS_MODEL = re.compile(r"^  (\w+):\s*$")
FACTS_ACCESS = re.compile(r"^    access:\s*(\w+)\s*(?:#.*)?$")


def access_by_key(source: str) -> dict[str, str]:
    """Each entry's `access` in the text of `model_facts.yaml`."""
    by_key: dict[str, str] = {}
    key = None
    for line in source.splitlines():
        entry = FACTS_MODEL.match(line)
        if entry:
            key = entry.group(1)
            continue
        access = FACTS_ACCESS.match(line)
        if access and key is not None:
            by_key[key] = access.group(1)
    return by_key


def changed_keys(paths: list[str]) -> set[str]:
    """The keys whose package or client config changed."""
    keys = set()
    for path in paths:
        for pattern in (PACKAGE_FILE, CLIENT_CONFIG):
            match = pattern.match(path)
            if match:
                keys.add(match.group(1))
    return keys


def known_keys(root: Path) -> set[str]:
    """The registered models: a `model.py` under `leaderboard/models/<key>/`."""
    return {p.parent.name for p in (root / MODELS_DIR).glob("*/model.py")}


def _git(*args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(REPO_ROOT), *args],
        check=True,
        capture_output=True,
        text=True,
    ).stdout


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--base", help="Commit to diff HEAD against.")
    group.add_argument("--keys", nargs="+", help="These keys instead.")
    args = parser.parse_args(argv)

    if args.keys:
        keys = set(args.keys)
    else:
        paths = _git("diff", "--name-only", f"{args.base}...HEAD").split()
        keys = changed_keys(paths)
    unknown = sorted(keys - known_keys(REPO_ROOT))
    if args.keys and unknown:
        parser.error(f"not registered models: {unknown}")
    access = access_by_key((REPO_ROOT / MODEL_FACTS).read_text())
    for key in sorted(keys & known_keys(REPO_ROOT)):
        print(key, access.get(key, "unknown"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
