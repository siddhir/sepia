"""MkDocs hooks, registered under `hooks:` in mkdocs.yml.

- Leaderboard: `leaderboard.md` embeds the board (`docs/leaderboard/index.html`,
  built by `make page`) in a shadow root, so its styles and the theme's stay
  apart. Each board section becomes a sidebar entry linking to its hash.
- Links: a relative link that leaves docs/ (e.g. `../LICENSE`) is rewritten
  to the file on GitHub. A missing target logs a warning, so
  `mkdocs build --strict` fails.
- Contributing: the root `CONTRIBUTING.md` is served as `contributing.md`.
- Models: `models.md` is generated from
  `docs/leaderboard/content/model_facts.yaml` and
  `docs/leaderboard/data/models.json`; the README shows the same table
  (`models_table`, written there by scripts/build_readme.py).
"""

from __future__ import annotations

import json
import logging
import posixpath
import re
from pathlib import Path

import yaml

# MkDocs is imported in the hooks that use it, so that
# scripts/build_readme.py can import `models_table` without it.

#: Site page -> repository file it is copied from.
GENERATED = {"contributing.md": "CONTRIBUTING.md"}
MODELS_PAGE = "models.md"

_LINK = re.compile(r"\]\(([^)\s]+)\)")
_NOT_RELATIVE = re.compile(r"^(?:[a-z][a-z0-9+.-]*:|#|/)", re.IGNORECASE)
_FENCE = re.compile(r"^\s*(?:```|~~~)")

#: Under `mkdocs` so that strict mode counts its warnings.
log = logging.getLogger("mkdocs.hooks.docs")

#: The board file (relative to docs/), the page showing it, and the
#: placeholder block it replaces.
BOARD = "leaderboard/index.html"
BOARD_PAGE = "leaderboard.md"
_BOARD_BLOCK = re.compile(r'<div class="sepia-board">.*?</div>', re.DOTALL)
#: Sidebar entries: elements with `data-nav`. The hash is the id without
#: its `tab-` prefix.
_NAV = re.compile(
    r'<(?:section|h[1-6])\b[^>]*\bid="(?:tab-)?([\w-]+)"[^>]*\bdata-nav="([^"]+)"'
)
#: `../` references in the board, to be re-rooted for the embedding page.
_UP = re.compile(r'(?<=["(])\.\./')


def _root(config) -> Path:
    return Path(config.config_file_path).parent


def _board(config) -> str:
    return (Path(config.docs_dir) / BOARD).read_text(encoding="utf-8")


def _board_nav(board: str) -> list[tuple[str, str]]:
    """The board's sidebar entries as (hash, name) pairs."""
    return _NAV.findall(board)


def _board_embed(board: str, page_url: str) -> str | None:
    """Return the board as HTML to embed in the page at `page_url`.

    Styles and markup go in a shadow root, followed by the payload and
    script. Relative paths are rewritten for the page's depth, and
    `data-docs` holds the path to the site root for the script.
    """
    head, marker, scripts = board.partition('<script id="payload"')
    style = re.search(r"<style>.*?</style>", head, re.DOTALL)
    if not marker or not style:
        return None
    up = "../" * page_url.count("/")
    shadow = _UP.sub(up, style.group(0) + head[style.end() :])
    return (
        f'<div class="sepia-board" id="sepia-board" data-docs="{up}">'
        f'<template shadowrootmode="open">{shadow}</template></div>'
        f"{marker}{scripts}"
    )


def _cell(value) -> str:
    """Format a Markdown table cell: one line, pipes escaped, empty as a dash."""
    if value is None or value == "":
        return "\u2014"
    return " ".join(str(value).split()).replace("|", "\\|")


#: The board's chip classes, styled in docs/assets/css/sepia.css.
_STAIN_CHIP = {"H&E": "st-he", "IHC": "st-ihc", "H&E+IHC": "st-both"}


def _chip(kind: str, text: str, title: str = "") -> str:
    title_attr = f' title="{title}"' if title else ""
    return f'<span class="chip chip-{kind}"{title_attr}>{text}</span>'


def models_table(docs_dir, chip=_chip) -> str:
    """Return the Models table in Markdown: one row per model, sorted by id.

    `chip(kind, text, title)` renders the stain and access cells: the
    board's chips on the site, plain text in the README.
    """
    docs = Path(docs_dir)
    facts = yaml.safe_load(
        (docs / "leaderboard" / "content" / "model_facts.yaml").read_text(
            encoding="utf-8"
        )
    )["models"]
    # Written by scripts/count_flops.py; a model not yet counted is blank.
    flops_path = docs / "leaderboard" / "content" / "model_flops.yaml"
    flops = (
        yaml.safe_load(flops_path.read_text(encoding="utf-8"))["models"]
        if flops_path.exists()
        else {}
    )
    board = {
        m["id"]: m
        for m in json.loads(
            (docs / "leaderboard" / "data" / "models.json").read_text(
                encoding="utf-8"
            )
        )
    }
    rows = [
        "| Model | Organisation | Architecture | Method | Details | "
        "Params (M) | GFLOPs/tile | Pretraining stain | Pretraining corpus | "
        "Access | Links |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for m in sorted(set(facts) | set(board)):
        f, b = facts.get(m, {}), board.get(m, {})
        stain = f.get("stain") or "unknown"
        stain_cell = chip(
            _STAIN_CHIP.get(stain, "st-unk"),
            "?" if stain == "unknown" else stain,
            f"pretraining stain domain: {stain}",
        )
        access = b.get("accessTier")
        links = [
            f"[paper]({f['paper']})" if f.get("paper") else "",
            f"[card]({f['model_card']})" if f.get("model_card") else "",
        ]
        name = f"`{m}`"
        if f.get("display_name") and f["display_name"] != m:
            name += f" {_cell(f['display_name'])}"
        rows.append(
            "| "
            + " | ".join([
                name,
                _cell(f.get("organisation")),
                _cell(f.get("architecture")),
                _cell(f.get("method")),
                _cell(f.get("architecture_details")),
                _cell(f.get("params_m")),
                _cell((flops.get(m) or {}).get("gflops")),
                stain_cell,
                _cell(f.get("pretraining_corpus")),
                chip(f"access-{access}", access) if access else "\u2014",
                " \u00b7 ".join(x for x in links if x) or "\u2014",
            ])
            + " |"
        )
    return "\n".join(rows)


def _models_page(config) -> str:
    """Build the Models page: a short introduction and `models_table`."""
    head = (
        "# Models\n\n"
        "All foundation models supported in sepia.\n\n"
        "Access says how the weights are distributed: "
        + _chip("access-public", "public")
        + " weights download without an account, "
        + _chip("access-gated", "gated")
        + " ones after the provider's access request on Hugging Face, and "
        + _chip("access-internal", "internal")
        + " ones are not distributed. The pretraining stain domain is the "
        "one stating in the model's paper or card. More information is available on [histoboard](https://wearewaiv.github.io/histoboard/models). "
        "GFLOPs/tile is the forward compute "
        "of one 256 px tile as the benchmark feeds it (snapped to the "
        "model's patch grid; register tokens and extra passes included), "
        "counted by `scripts/count_flops.py`.\n\n"
    )
    return head + models_table(config.docs_dir) + "\n"


def on_files(files, config):
    from mkdocs.structure.files import File

    for page, source in GENERATED.items():
        content = (_root(config) / source).read_text(encoding="utf-8")
        files.append(File.generated(config, page, content=content))
    files.append(
        File.generated(config, MODELS_PAGE, content=_models_page(config))
    )
    return files


def on_page_content(html, page, config, files):
    """Use the board's sections as the Leaderboard page's table of contents,
    so they show in the sidebar and are valid link anchors.
    """
    from mkdocs.structure.toc import AnchorLink, TableOfContents

    if page.file.src_uri != BOARD_PAGE:
        return html
    entries = _board_nav(_board(config))
    if not entries:
        log.warning(
            f"'{BOARD}' has no data-nav entries to list in the navigation."
        )
        return html
    top = AnchorLink(page.title, "", 1)
    top.children = [AnchorLink(name, h, 2) for h, name in entries]
    page.toc = TableOfContents([top])
    page.present_anchor_ids = (page.present_anchor_ids or set()) | {
        h for h, _ in entries
    }
    return html


def on_post_page(output, page, config):
    """Replace the Leaderboard page's `sepia-board` block with the board.

    Runs after search indexing, so the payload is not indexed.
    """
    if page.file.src_uri != BOARD_PAGE:
        return output
    embed = _board_embed(_board(config), page.url)
    if embed is None:
        log.warning(f"'{BOARD}' has no <style> or payload to embed.")
        return output
    output, n = _BOARD_BLOCK.subn(lambda _: embed, output, count=1)
    if n != 1:
        log.warning(
            f"'{page.file.src_uri}' has no sepia-board block for the leaderboard."
        )
    return output


def on_page_markdown(markdown, page, config, files):
    """Rewrite relative links that leave docs/ to GitHub URLs (code fences
    are skipped).
    """
    root = _root(config).resolve()
    docs = Path(config.docs_dir).resolve().relative_to(root).as_posix()
    src_uri = page.file.src_uri
    # The repository path the page's relative links are written against.
    source_dir = posixpath.dirname(GENERATED.get(src_uri, f"{docs}/{src_uri}"))
    page_dir = posixpath.dirname(src_uri) or "."
    blob = (
        config.repo_url.rstrip("/")
        + "/"
        + config.edit_uri.removesuffix(f"{docs}/")
    )
    served = {repo: site for site, repo in GENERATED.items()}

    def rewrite(match: re.Match) -> str:
        target = match.group(1)
        if _NOT_RELATIVE.match(target):
            return match.group(0)
        path, hash_, anchor = target.partition("#")
        resolved = posixpath.normpath(posixpath.join(source_dir, path))
        if resolved in served:
            new = posixpath.relpath(served[resolved], page_dir)
        elif resolved.startswith(docs + "/"):
            new = posixpath.relpath(resolved[len(docs) + 1 :], page_dir)
        else:
            if not (root / resolved).exists():
                log.warning(
                    f"Doc file '{src_uri}' contains a link '{target}', but "
                    f"'{resolved}' is not in the repository."
                )
            new = blob + resolved
        return f"]({new}{hash_}{anchor})"

    lines: list[str] = []
    fenced = False
    for line in markdown.splitlines(keepends=True):
        if _FENCE.match(line):
            fenced = not fenced
        lines.append(line if fenced else _LINK.sub(rewrite, line))
    return "".join(lines)
