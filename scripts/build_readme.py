#!/usr/bin/env python3
"""Generate the README's tables and version badges from their sources.

The README states each fact once, in the place that produces it: the
dataset table is the one under "Summary" in `docs/datasets.md`, the task
and training tables are the ones under "Benchmark setup" and "Training" in
`docs/tasks.md`, the model table is the Models page's
(`docs/hooks.py:models_table`, from `docs/leaderboard/content/model_facts.yaml`
and the board's `models.json`), and the version and Python badges come from
`sepia/__init__.py` and the `requires-python` of `pyproject.toml`. Relative
links in the copied tables point at the documentation site (the `site_url`
of `mkdocs.yml`), like the README's own links to the guides.

Each generated block sits between `<!-- generated:<name> -->` and
`<!-- /generated:<name> -->` markers in README.md; the prose around them is
written by hand. `--write` replaces the blocks, `--check` (the default)
exits 1 when a committed block differs from the generated one.
"""

from __future__ import annotations

import argparse
import posixpath
import re
import sys
from pathlib import Path
from urllib.parse import quote

ROOT = Path(__file__).resolve().parents[1]
README = ROOT / "README.md"
DOCS = ROOT / "docs"
MKDOCS = ROOT / "mkdocs.yml"

#: The tables the README copies: block name -> (page under docs/, heading).
DOC_TABLES = {
    "datasets": ("datasets.md", "## Summary"),
    "tasks": ("tasks.md", "## Benchmark setup"),
    "training": ("tasks.md", "### Training"),
}

#: Where the version badge points: the package's releases.
RELEASES = "https://github.com/wearewaiv/sepia/releases"

_LINK = re.compile(r"\]\(([^)\s]+)\)")
_NOT_RELATIVE = re.compile(r"^(?:[a-z][a-z0-9+.-]*:|/)", re.IGNORECASE)


def doc_table(page: str, heading: str) -> str:
    """Return the first Markdown table of `heading`'s section in `page`.

    Raises `ValueError` when the page has no such heading, or when the
    section ends (at the next heading) before a table starts.
    """
    lines = (DOCS / page).read_text(encoding="utf-8").splitlines()
    if heading not in lines:
        raise ValueError(f"docs/{page} has no '{heading}' heading")
    table: list[str] = []
    for line in lines[lines.index(heading) + 1 :]:
        if line.startswith("|"):
            table.append(line)
        elif table:
            break
        elif line.startswith("#"):
            break
    if not table:
        raise ValueError(f"docs/{page} has no table under '{heading}'")
    return "\n".join(table)


def site_url() -> str:
    """The documentation site's root URL: `site_url` in mkdocs.yml."""
    config = MKDOCS.read_text(encoding="utf-8")
    match = re.search(r"^site_url:\s*(\S+)\s*$", config, re.MULTILINE)
    if not match:
        raise ValueError("mkdocs.yml has no site_url")
    return match.group(1).rstrip("/") + "/"


def page_url(path: str) -> str:
    """The site URL of `path`, a file under docs/.

    MkDocs serves a page at its directory URL (`tasks.md` at `tasks/`,
    `index.md` at the root) and any other file at its own path.
    """
    if path.endswith(".md"):
        stem = path.removesuffix(".md")
        if stem == "index" or stem.endswith("/index"):
            path = stem.removesuffix("index")
        else:
            path = stem + "/"
    return site_url() + path


def to_site(text: str, page: str) -> str:
    """Point the relative links of `docs/<page>` at the documentation site.

    A link that leaves docs/ (`../LICENSE`) is kept relative to the
    repository root, where the README is.
    """

    def rewrite(match: re.Match[str]) -> str:
        target = match.group(1)
        if _NOT_RELATIVE.match(target):
            return match.group(0)
        path, hash_, anchor = target.partition("#")
        resolved = posixpath.normpath(
            posixpath.join(posixpath.dirname(page), path or page)
        )
        if resolved.startswith("../"):
            new = resolved.removeprefix("../")
        else:
            new = page_url(resolved)
        return f"]({new}{hash_}{anchor})"

    return _LINK.sub(rewrite, text)


def models_block() -> str:
    """The Models page's table, with the stain and access chips as text."""
    from docs.hooks import models_table

    return models_table(DOCS, chip=lambda kind, text, title="": text)


def _badge(label: str, message: str, color: str, logo: str = "") -> str:
    """Return a shields.io static badge URL; '-' and '_' are escaped."""

    def part(text: str) -> str:
        return quote(text.replace("-", "--").replace("_", "__"))

    url = f"https://img.shields.io/badge/{part(label)}-{part(message)}-{color}"
    return f"{url}?logo={logo}&logoColor=white" if logo else url


def versions_block() -> str:
    """The version badge and the badge of the supported Python versions."""
    init = (ROOT / "sepia" / "__init__.py").read_text(encoding="utf-8")
    version = re.search(r'__version__ = "([^"]+)"', init)
    pyproject = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    spec = re.search(r'requires-python = ">=3\.(\d+),\s*<3\.(\d+)"', pyproject)
    if not version or not spec:
        raise ValueError(
            "no __version__ in sepia/__init__.py or no "
            "'>=3.x,<3.y' requires-python in pyproject.toml"
        )
    low, high = (int(g) for g in spec.groups())
    pythons = " | ".join(f"3.{minor}" for minor in range(low, high))
    return "\n".join([
        f'  <a href="{RELEASES}"><img alt="Version" '
        f'src="{_badge("version", version.group(1), "835330")}"></a>',
        '  <a href="pyproject.toml"><img alt="Python" '
        f'src="{_badge("python", pythons, "3776AB", "python")}"></a>',
    ])


def generate() -> dict[str, str]:
    blocks = {
        name: to_site(doc_table(page, heading), page)
        for name, (page, heading) in DOC_TABLES.items()
    }
    blocks["models"] = models_block()
    blocks["versions"] = versions_block()
    return blocks


def _pattern(name: str) -> re.Pattern[str]:
    return re.compile(
        rf"(<!-- generated:{name} -->\n)(.*?)(<!-- /generated:{name} -->)",
        re.DOTALL,
    )


def apply(text: str, blocks: dict[str, str]) -> str:
    for name, body in blocks.items():
        pattern = _pattern(name)
        if not pattern.search(text):
            raise ValueError(f"README.md has no generated:{name} block")

        def fill(m: re.Match[str], b: str = body) -> str:
            return f"{m.group(1)}{b}\n{m.group(3)}"

        text = pattern.sub(fill, text)
    return text


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--check",
        action="store_true",
        help="exit 1 when a committed block is stale, writing nothing (default)",
    )
    mode.add_argument(
        "--write", action="store_true", help="replace the blocks in place"
    )
    parser.add_argument(
        "--readme",
        type=Path,
        default=README,
        help="the README to check or write (default: the repository's)",
    )
    args = parser.parse_args(argv)
    readme: Path = args.readme
    text = readme.read_text(encoding="utf-8")
    result = apply(text, generate())
    if args.write:
        readme.write_text(result, encoding="utf-8")
        print(f"{readme.name}: generated blocks written")
        return 0
    if result != text:
        print(
            f"{readme.name}: a generated block is stale; "
            "run scripts/build_readme.py --write",
            file=sys.stderr,
        )
        return 1
    print(f"{readme.name}: generated blocks current")
    return 0


if __name__ == "__main__":
    sys.exit(main())
