"""docs/datasets.md's at-a-glance table, cell by cell, against its sources.

The table restates facts kept elsewhere. Each check below ties one column
to the file it is copied from, so that a change to the source fails here
instead of leaving the table behind:

- organ and markers: `docs/leaderboard/content/dataset_facts.yaml`
  (`specimen`, `stain_and_markers`); every organ and marker a cell names
  appears there, abbreviations through `ORGAN_ALIASES`;
- final tile size: the reference config's `tile_target_size`;
- final mpp: the reference config's `mpp` or `task.mpp`, else a pixel size
  its comments state; the few configs that state none are listed in
  `MPP_FROM_ENTRY` and checked against the dataset's entry on the page;
- counts: the split manifests under `data/in/`, where one exists;
- point detection: the scored classes the row names, one per entry of
  the config's `task.class_names`;
- the Hugging Face line of each entry names the facts file's `hf_repo`.

The scanner column is copied from the paper's cohort table and has no
source in this repository to check against.
"""

import json
import pathlib
import re

import pytest
import yaml

ROOT = pathlib.Path(__file__).resolve().parents[2]
PAGE = (ROOT / "docs" / "datasets.md").read_text(encoding="utf-8")
FACTS = yaml.safe_load(
    (
        ROOT / "docs" / "leaderboard" / "content" / "dataset_facts.yaml"
    ).read_text(encoding="utf-8")
)["datasets"]
CONFIGS = ROOT / "leaderboard" / "configs" / "datasets"
MANIFESTS = ROOT / "data" / "in"

COLUMNS = [
    "dataset",
    "task",
    "predicts",
    "primary metric",
    "cohort",
    "organ",
    "markers",
    "scanner",
    "final mpp (µm/px)",
    "final tile size (px)",
]

#: Organ words the table uses for what the facts file writes as a tumour
#: type or an adjective.
ORGAN_ALIASES = {
    "head and neck": ("head and neck", "hnscc"),
    "lung": ("lung", "nsclc"),
    "breast": ("breast", "tnbc"),
    "stomach": ("gastric",),
    "larynx": ("laryngeal",),
    "pharynx": ("pharyngeal",),
    "gi tract": ("gastrointestinal",),
}

#: Rows whose reference config states no pixel size at the read size (or,
#: for impress_her2_pcr, states only the 0.5 µm/px tiling target): their
#: final mpp is checked against the dataset's entry on the page.
MPP_FROM_ENTRY = {
    "adel": "the config states no pixel size",
    "cish": "the config states no pixel size",
    "her2match": "the config states no pixel size",
    "lysto_256": "the config states no pixel size",
    "impress_her2_pcr": "the config states the 0.5 µm/px target, not the "
    "~0.487 µm/px the tiles have",
}

#: The manifest each cohort count is read from, and the unit of the count
#: in the cohort cell. A `splits` manifest counts its train, val and test
#: lists; a nested one its `fixed_splits.train` (every sample once).
COUNTS = {
    "adel": ("adel/splits_nested.json", "WSIs"),
    "her2match": ("her2match/splits.json", "WSIs"),
    "hancock": ("hancock/splits.json", "patients"),
    "impress_her2_pcr": ("impress_her2/splits_pcr_nested.json", "WSIs"),
    "msk_lung_pdl1": ("msk_lung_pdl1/splits_nested.json", "WSIs"),
    "dlbcl_bcl2": ("dlbcl_morph_tma/splits_nested_bcl2.json", "patients"),
    "cish": ("cish/splits.json", "tiles"),
    "ftu_256_mpp1_hpa": ("ftu_256_mpp1_hpa/splits.json", "tiles"),
    "precise_256_20X": ("precise_256_20X/splits.json", "tiles"),
    "lynsec_256_20X": ("lynsec_256_20X/splits.json", "tiles"),
    "deepliif_256_20X": ("deepliif_256_20X/splits.json", "tiles"),
    "deepliif_bc_256_20X": ("deepliif_bc_256_20X/splits.json", "tiles"),
    "endonuke": ("endonuke/splits.json", "tiles"),
    "pan_tumor_tlymph": ("pan_tumor_tlymph/splits.json", "tiles"),
    "patherea": ("patherea/splits.json", "tiles"),
    "rumc_nuclei": ("rumc_nuclei/splits.json", "tiles"),
    "rumc_pdl1": ("rumc_pdl1/splits.json", "tiles"),
}


def _table() -> dict[str, dict[str, str]]:
    """The first table of the at-a-glance section, by dataset key."""
    section = PAGE.split("\n## Summary\n", 1)[1]
    section = section.split("\n## ", 1)[0]
    lines = []
    for line in section.splitlines():
        if line.startswith("|"):
            lines.append(line)
        elif lines:
            break
    header = [cell.strip() for cell in lines[0].strip("|").split("|")]
    assert header == COLUMNS, header
    rows = {}
    for line in lines[2:]:
        cells = [cell.strip() for cell in line.strip("|").split("|")]
        assert len(cells) == len(COLUMNS), line
        row = dict(zip(COLUMNS, cells, strict=True))
        rows[row["dataset"].strip("`")] = row
    return rows


TABLE = _table()


def _config(key: str) -> tuple[dict, str]:
    path = CONFIGS / f"{key}_1_reference.yaml"
    text = path.read_text(encoding="utf-8")
    return yaml.safe_load(text), text


def _entry(key: str) -> str:
    """The dataset's paragraph and bullet lines, up to its next heading."""
    start = PAGE.index(f'<a id="{key}"></a>')
    end = PAGE.find("\n#", start)
    return PAGE[start : end if end > 0 else None]


def _marker_pattern(term: str) -> str:
    # "Ki-67" matches "Ki67" and "Ki-67"; "PD-L1" matches "PD-L1".
    letters = term.lower().replace("-", "")
    body = "-?".join(re.escape(char) for char in letters)
    return rf"(?<![a-z0-9]){body}(?![a-z0-9])"


def test_table_rows_are_the_facts_files_datasets():
    assert set(TABLE) == set(FACTS)


@pytest.mark.parametrize("key", sorted(FACTS))
def test_organs_are_the_facts_files(key):
    specimen = str(FACTS[key]["specimen"]).lower().replace("-", " ")
    for term in TABLE[key]["organ"].lower().split(", "):
        names = ORGAN_ALIASES.get(term, (term,))
        assert any(
            re.search(rf"(?<![a-z]){re.escape(name)}(?![a-z])", specimen)
            for name in names
        ), f"{key}: organ {term!r} is not in the facts file's specimen"


@pytest.mark.parametrize("key", sorted(FACTS))
def test_markers_are_the_facts_files(key):
    facts = f"{FACTS[key]['specimen']} {FACTS[key]['stain_and_markers']}"
    cell = TABLE[key]["markers"]
    unreported = re.fullmatch(r"(?:n\.r\.|Unknown) \((.+)\)", cell)
    if unreported:
        # The stain is known, the marker is not.
        assert "not stated" in facts, key
        assert unreported.group(1).lower() in facts.lower(), key
        return
    counted = re.fullmatch(r"(\d+) markers", cell)
    if counted:
        assert re.search(
            rf"\b{counted.group(1)} IHC (?:protein markers|stains)\b", facts
        ), f"{key}: the facts file does not count {cell}"
        return
    for term in cell.split(", "):
        assert re.search(_marker_pattern(term), facts.lower()), (
            f"{key}: marker {term!r} is not in the facts file"
        )


@pytest.mark.parametrize("key", sorted(FACTS))
def test_tile_size_is_the_configs(key):
    config, _ = _config(key)
    cell = TABLE[key]["final tile size (px)"]
    assert int(cell) == config["tile_target_size"], key


def _mpp_cell(key: str) -> str:
    cell = TABLE[key]["final mpp (µm/px)"]
    match = re.fullmatch(r"≈?(\d+\.\d+)(?: (?:nom|est)\.)?", cell)
    assert match, f"{key}: unreadable mpp cell {cell!r}"
    return match.group(1)


def _stated_mpps(config: dict, text: str) -> tuple[list[float], list[float]]:
    """(structured, from comments): the pixel sizes a config gives."""
    structured = [
        value
        for value in (config.get("mpp"), (config.get("task") or {}).get("mpp"))
        if value is not None
    ]
    comments = "\n".join(
        line for line in text.splitlines() if line.lstrip().startswith("#")
    )
    stated = re.findall(
        r"(\d+\.\d+)\s*(?:um/px|µm/px|mpp)", comments, flags=re.IGNORECASE
    ) + re.findall(r"\bmpp\s*=?\s*(\d+\.\d+)", comments, flags=re.IGNORECASE)
    return [float(v) for v in structured], [float(v) for v in stated]


def _rounds_to(value: float, shown: str) -> bool:
    decimals = len(shown.split(".")[1])
    return f"{value:.{decimals}f}" == shown


@pytest.mark.parametrize("key", sorted(FACTS))
def test_mpp_is_the_configs(key):
    shown = _mpp_cell(key)
    structured, stated = _stated_mpps(*_config(key))
    if structured:
        assert all(_rounds_to(value, shown) for value in structured), (
            f"{key}: the table's {shown} is not the config's mpp {structured}"
        )
    elif any(_rounds_to(value, shown) for value in stated):
        assert key not in MPP_FROM_ENTRY, f"{key} need not be in MPP_FROM_ENTRY"
    else:
        assert key in MPP_FROM_ENTRY, (
            f"{key}: the config states no pixel size of {shown} µm/px"
        )
        assert re.search(
            rf"(?<![\d.]){re.escape(shown)}\s?µm/px", _entry(key)
        ), f"{key}: the entry does not state {shown} µm/px"


@pytest.mark.parametrize("key", sorted(COUNTS))
def test_counts_are_the_manifests(key):
    path, unit = COUNTS[key]
    manifest = json.loads((MANIFESTS / path).read_text(encoding="utf-8"))
    if "splits" in manifest:
        count = sum(
            len(manifest["splits"].get(name, []))
            for name in ("train", "val", "test")
        )
    else:
        count = len(manifest["fixed_splits"]["train"])
    cell = TABLE[key]["cohort"].replace(",", "")
    shown = re.search(rf"(\d+) {unit}\b", cell)
    assert shown, f"{key}: the cohort cell gives no count of {unit}"
    assert int(shown.group(1)) == count, (
        f"{key}: the table counts {shown.group(1)} {unit}, the manifest {count}"
    )


@pytest.mark.parametrize(
    "key",
    sorted(k for k, v in FACTS.items() if v["task_type"] == "Point detection"),
)
def test_point_detection_rows_name_the_scored_classes(key):
    config, _ = _config(key)
    named = TABLE[key]["predicts"].split(": ", 1)[1]
    named = re.sub(r" \([^)]*\)$", "", named).split(", ")
    assert len(named) == len(config["task"]["class_names"]), key


@pytest.mark.parametrize(
    "key", sorted(k for k, v in FACTS.items() if v.get("hf_repo"))
)
def test_entries_name_their_hugging_face_mirror(key):
    repo = FACTS[key]["hf_repo"]
    assert re.fullmatch(r"[\w.-]+/[\w.-]+", repo), (key, repo)
    line = re.search(
        r"^- \*\*Hugging Face:\*\* (.+)$", _entry(key), re.MULTILINE
    )
    assert line, f"{key}: no Hugging Face line"
    assert f"`{repo}`" in line.group(1) or f"/{repo})" in line.group(1), key
