"""Environment checks for setup_repo.py: tool availability, `.env`, device."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import torch
from dotenv import dotenv_values

# The one OUTPUT_DIR rule, shared with the !output YAML constructor and the
# benchmark.
from sepia.utils import resolve_output_dir  # noqa: F401 -- re-exported


def check_uv_installed() -> bool:
    """Return True if the `uv` binary is on PATH."""
    return shutil.which("uv") is not None


def check_git_lfs_installed() -> bool:
    """Return True if the `git-lfs` binary is on PATH."""
    return shutil.which("git-lfs") is not None


def pull_git_lfs(repo_root: Path, run_fn=subprocess.run) -> tuple[bool, str]:
    """Install the local LFS filter and pull content; return (success, stderr)."""
    # Pull may silently do nothing without a filter; --local avoids global config.
    install = run_fn(
        ["git", "lfs", "install", "--local"],
        cwd=repo_root,
        capture_output=True,
        text=True,
    )
    if install.returncode != 0:
        return False, install.stderr

    result = run_fn(
        ["git", "lfs", "pull"],
        cwd=repo_root,
        capture_output=True,
        text=True,
    )
    return result.returncode == 0, result.stderr


#: Detect pointer stubs before a manifest reader attempts JSON parsing.
_LFS_POINTER_PREFIX = "version https://git-lfs.github.com/spec/"


def verify_lfs_manifests(repo_root: Path) -> tuple[bool, list[str]]:
    """Return (ok, problems) for unreadable, pointer or invalid-JSON split manifests.

    A successful LFS pull alone does not prove the working tree was smudged.
    """
    problems: list[str] = []
    manifests = sorted((repo_root / "data" / "in").glob("**/splits*.json"))
    for path in manifests:
        relative = path.relative_to(repo_root)
        try:
            head = path.read_text(errors="replace")[:64]
        except OSError as exc:
            problems.append(f"{relative}: unreadable ({exc})")
            continue
        if head.startswith(_LFS_POINTER_PREFIX):
            problems.append(
                f"{relative}: still a git-lfs pointer, not its content"
            )
            continue
        try:
            json.loads(path.read_text())
        except json.JSONDecodeError as exc:
            problems.append(f"{relative}: not valid JSON ({exc})")
    return not problems, problems


def ensure_env_file(repo_root: Path, prompt_fn=input) -> str | None:
    """Create .env if needed and prompt for a missing or placeholder HF_TOKEN.

    Return the token, or None when the user declines.
    """
    env_path = repo_root / ".env"
    example_path = repo_root / ".env.example"
    if not env_path.exists():
        env_path.write_text(example_path.read_text())

    values = dotenv_values(env_path)
    token = values.get("HF_TOKEN")
    if token and token != "<YOUR_TOKEN>":
        return token

    answer = prompt_fn(
        "No HF_TOKEN found in .env. Generate a read token at "
        "https://huggingface.co/settings/tokens and paste it here "
        "(leave blank to skip): "
    ).strip()
    if not answer:
        return None

    lines = [
        line
        for line in env_path.read_text().splitlines()
        if not line.startswith("HF_TOKEN=")
    ]
    lines.append(f"HF_TOKEN={answer}")
    env_path.write_text("\n".join(lines) + "\n")
    return answer


def ensure_output_dir(repo_root: Path) -> Path:
    """Set a missing OUTPUT_DIR in .env to this checkout's data/out, and
    return the OUTPUT_DIR in effect (`resolve_output_dir`, where an
    exported value still comes first).
    """
    env_path = repo_root / ".env"
    values = dotenv_values(env_path) if env_path.exists() else {}
    if values.get("OUTPUT_DIR"):
        return resolve_output_dir(repo_root)

    output_dir = repo_root / "data" / "out"
    existing_lines = (
        env_path.read_text().splitlines() if env_path.exists() else []
    )
    lines = [
        line for line in existing_lines if not line.startswith("OUTPUT_DIR=")
    ]
    lines.append(f"OUTPUT_DIR={output_dir}")
    env_path.write_text("\n".join(lines) + "\n")
    return resolve_output_dir(repo_root)


def ensure_hf_home(repo_root: Path) -> Path:
    """Default HF_HOME in .env to <OUTPUT_DIR>/hf_home, preserving an existing value.

    Model caches otherwise use the home directory, which may have a small quota.
    """
    env_path = repo_root / ".env"
    values = dotenv_values(env_path) if env_path.exists() else {}
    existing = values.get("HF_HOME")
    if existing:
        return Path(existing)

    hf_home = resolve_output_dir(repo_root) / "hf_home"
    existing_lines = (
        env_path.read_text().splitlines() if env_path.exists() else []
    )
    lines = [line for line in existing_lines if not line.startswith("HF_HOME=")]
    lines.append(f"HF_HOME={hf_home}")
    env_path.write_text("\n".join(lines) + "\n")
    return hf_home


def detect_device() -> str:
    """Return "cuda", "mps", or "cpu", in that preference order."""
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"
