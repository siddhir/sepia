"""Patch config lines without breaking YAML anchors; verify portable dataset paths.

Each replacement requires exactly one match. Dataset configs are checked,
never patched; their paths resolve against OUTPUT_DIR at load time.
"""

from __future__ import annotations

import re
from pathlib import Path

import yaml


class ConfigPatchError(RuntimeError):
    """Raised when a target line pattern doesn't match exactly once."""


def _replace_single_line(
    text: str, pattern: str, new_line: str, *, file_label: str
) -> str:
    matches = re.findall(pattern, text, flags=re.MULTILINE)
    if len(matches) != 1:
        raise ConfigPatchError(
            f"Expected exactly one match for {pattern!r} in {file_label}, "
            f"found {len(matches)}."
        )
    return re.sub(
        pattern, lambda _: new_line, text, count=1, flags=re.MULTILINE
    )


#: Manifest paths occur in provider blocks or dataset.splits_path.
MANIFEST_LOCATIONS = (
    ("splits_provider", "path"),
    ("folds_provider", "path"),
    ("dataset", "splits_path"),
)


def _mapping_value(node: yaml.Node | None, key: str) -> yaml.Node | None:
    if not isinstance(node, yaml.MappingNode):
        return None
    for key_node, value_node in node.value:
        if getattr(key_node, "value", None) == key:
            return value_node
    return None


def client_config_path_nodes(
    config_path: Path,
) -> tuple[yaml.Node | None, dict[str, yaml.Node]]:
    """Return data_dir and manifest nodes before YAML constructors resolve their tags."""
    root = yaml.compose(config_path.read_text(), Loader=yaml.SafeLoader)
    data_dir = _mapping_value(_mapping_value(root, "dataset"), "data_dir")
    manifests = {}
    for block, key in MANIFEST_LOCATIONS:
        node = _mapping_value(_mapping_value(root, block), key)
        if node is not None:
            manifests[f"{block}.{key}"] = node
    return data_dir, manifests


def verify_dataset_config(
    config_path: Path,
    *,
    output_subdir: str,
    manifest_path: Path | None,
) -> list[str]:
    """Return problems with a client's download directory or committed manifest.

    Require `!output <output_subdir>` and, when present, one repo-relative
    `!path` resolving to `manifest_path`. Literal absolute paths are invalid.
    """
    problems = []
    label = config_path.name
    data_dir, manifests = client_config_path_nodes(config_path)
    if data_dir is None:
        problems.append(f"{label}: no dataset.data_dir")
    elif data_dir.tag != "!output" or data_dir.value != output_subdir:
        problems.append(
            f"{label}: dataset.data_dir must be `!output {output_subdir}`, "
            f"found {data_dir.tag} {data_dir.value!r}"
        )

    if manifest_path is None:
        if manifests:
            problems.append(
                f"{label}: names a manifest ({', '.join(manifests)}) but its "
                "DatasetSpec has none"
            )
        return problems
    if len(manifests) != 1:
        problems.append(
            f"{label}: expected exactly one manifest, found "
            f"{sorted(manifests) or 'none'}"
        )
        return problems
    ((key, node),) = manifests.items()
    if node.tag != "!path":
        problems.append(
            f"{label}: {key} must be a repo-relative `!path`, found "
            f"{node.tag} {node.value!r}"
        )
        return problems
    resolved = (config_path.parent / node.value).resolve()
    if resolved != manifest_path.resolve():
        problems.append(
            f"{label}: {key} resolves to {resolved}, not {manifest_path}"
        )
    elif not resolved.is_file():
        problems.append(f"{label}: {key} names a missing file {resolved}")
    return problems


def patch_master_use_fake(master_config_path: Path, use_fake: bool) -> None:
    """Set master.yaml's use_fake flag; do not write an unchanged file."""
    original = master_config_path.read_text()
    text = _replace_single_line(
        original,
        r"^use_fake:.*$",
        f"use_fake: {str(use_fake).lower()}",
        file_label=str(master_config_path),
    )
    if text != original:
        master_config_path.write_text(text)


def patch_model_device(config_path: Path, device: str) -> None:
    """Change only the device anchor definition, preserving every alias line."""
    text = config_path.read_text()
    text = _replace_single_line(
        text,
        r'^device: &device "[^"]*"  # Modify device here\.$',
        f'device: &device "{device}"  # Modify device here.',
        file_label=str(config_path),
    )
    config_path.write_text(text)


def patch_model_pin_memory(config_path: Path, pin_memory: bool) -> None:
    """Set the `  pin_memory: true|false` line under `dataloader:`."""
    text = config_path.read_text()
    text = _replace_single_line(
        text,
        r"^  pin_memory: (?:true|false)$",
        f"  pin_memory: {str(pin_memory).lower()}",
        file_label=str(config_path),
    )
    config_path.write_text(text)
