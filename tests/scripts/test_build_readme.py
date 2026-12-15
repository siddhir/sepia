"""The README's generated blocks are the documentation's and the package's.

`scripts/build_readme.py` copies the dataset table of `docs/datasets.md`,
the task and training tables of `docs/tasks.md` and the Models page's table
(`docs/hooks.py:models_table`) into the README, with relative links
pointed at the documentation site, and renders the version and Python
badges from `sepia/__init__.py` and `pyproject.toml`. These checks fail
when a block stops covering a registered entry, when a link of the README
names a page the site does not serve, or when the committed README falls
behind its sources.
"""

import pathlib
import re
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

import build_readme  # noqa: E402

from leaderboard.registry import DATASETS, MODELS  # noqa: E402
from sepia import __version__  # noqa: E402

README = (ROOT / "README.md").read_text(encoding="utf-8")
DOCS = ROOT / "docs"
#: Pages docs/hooks.py generates at build time: the Models page and the
#: Contributing page (from the root CONTRIBUTING.md).
GENERATED_PAGES = {"models", "contributing"}
BLOCKS = build_readme.generate()


def _committed(name: str) -> str:
    match = re.search(
        rf"<!-- generated:{name} -->\n(.*?)\n<!-- /generated:{name} -->",
        README,
        re.DOTALL,
    )
    assert match, f"README.md has no generated:{name} block"
    return match.group(1)


def test_readme_is_current():
    assert build_readme.main(["--check"]) == 0, (
        "README.md is stale: run `uv run python scripts/build_readme.py --write`"
    )


@pytest.mark.parametrize("name", ["datasets", "tasks"])
def test_dataset_tables_name_every_registered_entry(name):
    for key in DATASETS:
        assert re.search(rf"^\| \[?`{key}`", BLOCKS[name], re.MULTILINE), (
            f"{key} is missing from the {name} table"
        )


def test_models_table_names_every_registered_model_in_plain_text():
    table = BLOCKS["models"]
    for key in MODELS:
        assert f"| `{key}`" in table, key
    assert "<span" not in table, "the README shows the chips as text"


def test_site_links_name_pages_the_site_serves():
    site = build_readme.site_url()
    links = re.findall(
        rf"(?:\]\(|href=\"){re.escape(site)}([^)\"#\s]*)", README
    )
    assert links
    for path in set(links):
        page = path.rstrip("/") or "index"
        sources = [DOCS / f"{page}.md", DOCS / page / "index.md", DOCS / path]
        served = page in GENERATED_PAGES or any(f.is_file() for f in sources)
        assert served, (
            f"README.md links {site}{path}, which docs/ does not hold"
        )


def test_readme_links_no_markdown_file_of_the_docs():
    assert not re.search(r"(?:\]\(|href=\")(?:docs/)?[\w/-]+\.md\b", README)


def test_to_site_points_relative_links_at_the_site():
    site = build_readme.site_url()
    text = "[a](datasets.md#x) [b](#y) [c](../LICENSE) [d](https://e.org/f)"
    assert build_readme.to_site(text, "tasks.md") == (
        f"[a]({site}datasets/#x) [b]({site}tasks/#y) [c](LICENSE) "
        "[d](https://e.org/f)"
    )
    assert build_readme.page_url("index.md") == site


def test_doc_table_rejects_a_missing_heading():
    with pytest.raises(ValueError, match="no '## Nowhere' heading"):
        build_readme.doc_table("tasks.md", "## Nowhere")


def test_versions_block_states_the_package_version():
    assert f"version-{__version__}-" in BLOCKS["versions"]


def _stale_copy(tmp_path: pathlib.Path) -> pathlib.Path:
    stale = tmp_path / "README.md"
    stale.write_text(
        README.replace(_committed("datasets"), "stale table", 1),
        encoding="utf-8",
    )
    return stale


def test_check_reports_a_stale_readme_without_rewriting_it(tmp_path, capsys):
    stale = _stale_copy(tmp_path)
    before = stale.read_text(encoding="utf-8")
    assert build_readme.main(["--check", "--readme", str(stale)]) == 1
    assert stale.read_text(encoding="utf-8") == before
    assert "stale" in capsys.readouterr().err


def test_write_restores_a_stale_readme(tmp_path):
    stale = _stale_copy(tmp_path)
    assert build_readme.main(["--write", "--readme", str(stale)]) == 0
    assert stale.read_text(encoding="utf-8") == README
    assert build_readme.main(["--check", "--readme", str(stale)]) == 0


def test_check_and_write_are_mutually_exclusive():
    with pytest.raises(SystemExit) as exc:
        build_readme.main(["--check", "--write"])
    assert exc.value.code == 2
