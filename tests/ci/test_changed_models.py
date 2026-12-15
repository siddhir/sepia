"""`.github/scripts/changed_models.py`: which models new-model.yml runs."""

import importlib.util
import sys

import pytest

from sepia.utils import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location(
    "changed_models", REPO_ROOT / ".github" / "scripts" / "changed_models.py"
)
assert _spec is not None and _spec.loader is not None
cm = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cm)

FACTS = """\
# Model facts.

models:
  alpha:
    display_name: Alpha
    access: public
    organisation: a
  beta:
    display_name: Beta
    access: gated  # a comment
    sources:
    - https://example.org
  gamma:
    display_name: Gamma
"""


def test_access_is_read_from_the_facts_text():
    assert cm.access_by_key(FACTS) == {"alpha": "public", "beta": "gated"}


def test_a_key_changes_with_its_package_or_config():
    paths = [
        "leaderboard/models/gamma/model.py",
        "leaderboard/configs/models/delta_client.yaml",
        "leaderboard/models/backbone.py",
        "leaderboard/configs/master.yaml",
    ]

    assert cm.changed_keys(paths) == {"gamma", "delta"}


def test_the_registered_models_and_their_access():
    from docs.leaderboard.metadata import MODEL_FACTS, model_access
    from leaderboard.models import MODELS

    assert cm.known_keys(REPO_ROOT) == set(MODELS)
    assert cm.access_by_key(MODEL_FACTS.read_text()) == model_access()


def test_named_keys_print_with_their_access(capsys):
    assert cm.main(["--keys", "squall", "uni"]) == 0
    assert capsys.readouterr().out.splitlines() == [
        "squall internal",
        "uni gated",
    ]


def test_an_unknown_key_is_refused():
    with pytest.raises(SystemExit):
        cm.main(["--keys", "not_a_model"])


def test_it_runs_on_the_standard_library_alone():
    """The workflow runs it before the install: no YAML parser, no repo
    package.
    """
    import ast

    tree = ast.parse(
        (REPO_ROOT / ".github" / "scripts" / "changed_models.py").read_text()
    )
    imported = {
        alias.name.split(".")[0]
        for node in ast.walk(tree)
        if isinstance(node, ast.Import)
        for alias in node.names
    } | {
        node.module.split(".")[0]
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom) and node.module
    }

    assert imported <= set(sys.stdlib_module_names) | {"__future__"}
