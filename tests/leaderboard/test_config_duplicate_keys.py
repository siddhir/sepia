"""No config may define the same top-level key twice.

PyYAML keeps the last occurrence and discards the first without warning,
so a duplicate silently deletes settings. A second `runner:` in a client
config would drop `n_models_per_split`, and a second `task:` would drop a
setting such as `use_augmentations: false` -- visible only as a changed
score several runs later.
"""

import pathlib

import pytest
import yaml

CONFIG_DIR = (
    pathlib.Path(__file__).resolve().parents[2] / "leaderboard" / "configs"
)
CONFIGS = sorted(CONFIG_DIR.rglob("*.yaml"))


def _duplicate_keys_at_any_depth(path: pathlib.Path) -> list[tuple[int, list]]:
    """Return (line, duplicated keys) for every mapping in the document."""
    found: list[tuple[int, list]] = []

    class _DupLoader(yaml.SafeLoader):
        pass

    def _construct_mapping(loader, node, deep=False):
        seen = [loader.construct_object(k, deep=True) for k, _ in node.value]
        dupes = sorted({k for k in seen if seen.count(k) > 1})
        if dupes:
            found.append((node.start_mark.line + 1, dupes))
        return yaml.SafeLoader.construct_mapping(loader, node, deep=deep)

    _DupLoader.add_constructor(
        yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, _construct_mapping
    )
    # `!path` and `!output` are resolved by sepia.utils at load time; here
    # they only need to not abort the parse.

    def _construct_path(loader: yaml.Loader, node: yaml.ScalarNode) -> str:
        return str(loader.construct_scalar(node))

    _DupLoader.add_constructor("!path", _construct_path)
    _DupLoader.add_constructor("!output", _construct_path)

    yaml.load(path.read_text(), Loader=_DupLoader)
    return found


@pytest.mark.parametrize("path", CONFIGS, ids=lambda p: p.name)
def test_no_duplicate_key_at_any_nesting_level(path):
    found = _duplicate_keys_at_any_depth(path)
    assert not found, (
        f"{path.name} defines a key twice inside a nested mapping: "
        + "; ".join(f"line {line}: {dupes}" for line, dupes in found)
        + " -- PyYAML keeps only the last, silently discarding the earlier "
        "settings"
    )
