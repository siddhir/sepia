"""The Models page (`docs/hooks.py:_models_page`): every model on it has a
pre-training method, in the column before Details, and the forward FLOPs
per tile sit beside the parameter count.
"""

import re
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

pytest.importorskip("mkdocs")

from docs import hooks  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[3]


def _table() -> tuple[list[str], list[list[str]]]:
    page = hooks._models_page(SimpleNamespace(docs_dir=str(REPO_ROOT / "docs")))
    lines = [line for line in page.splitlines() if line.startswith("| ")]
    cells = [
        [c.strip() for c in re.split(r"(?<!\\)\|", line.strip()[1:-1])]
        for line in lines
    ]
    return cells[0], cells[1:]


def test_every_model_on_the_page_has_a_method():
    header, rows = _table()
    assert header.index("Method") == header.index("Details") - 1
    column = header.index("Method")
    assert rows
    missing = [row[0] for row in rows if row[column] in ("", "—")]
    assert not missing, f"no method on the Models page: {missing}"


def test_flops_column_follows_params_and_names_only_registered_models():
    from leaderboard.models import MODELS

    header, rows = _table()
    assert header.index("GFLOPs/tile") == header.index("Params (M)") + 1
    counted = yaml.safe_load(
        (
            REPO_ROOT / "docs" / "leaderboard" / "content" / "model_flops.yaml"
        ).read_text()
    )["models"]
    stale = set(counted) - set(MODELS)
    assert not stale, f"model_flops.yaml counts unregistered models: {stale}"
    column = header.index("GFLOPs/tile")
    shown = {row[0].split()[0].strip("`"): row[column] for row in rows}
    for key, entry in counted.items():
        assert shown[key] == str(entry["gflops"]), key
