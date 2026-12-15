r"""Generate `master_fake.yaml` and its `fake/` layers from `master.yaml`.

The master for synthetic data, so that a clone runs one dataset on a laptop
with no download, no account and no edit of a tracked file:

    uv run python leaderboard/benchmark.py \
        --config_path leaderboard/configs/master_fake.yaml \
        --dataset mihic --model tiny_backbone

`master_fake.yaml` is `master.yaml` with `use_fake: true` and more layers,
each appended after the ones it overrides so it wins the
deep_merge_replacing_lists:

- `fake/_dataset.yaml` after each dataset's layers (hand-written): short
  training on small splits, so an online cohort takes minutes on a CPU; not
  on the offline external test sets (`offline_external_test_sets`);
- `fake/<dataset>_fake.yaml` after every dataset's layers, generated here:
  its `data_dir` moved to `<download>_fake` -- a fake run reuses whatever a
  data directory already holds, so pointed at a real download it would
  score the real data -- and its split manifest moved to the one under
  `data/in/fake/` that lists the fake generator's ids (`FAKE_MANIFESTS`);
- `fake/_model.yaml` after every model's (hand-written):
  the CPU, without pinned memory or W&B, so it runs on any machine.
  `--device mps` or `--device cuda` (`BENCH_DEVICE`) moves it.

Run from the repo root after editing `master.yaml`, a client config's
`data_dir`, `FAKE_MANIFESTS` or this file, and commit what it writes:

    python -m leaderboard.configs.build_master_fake

Module form, not by path: run by path, `leaderboard/configs` is
`sys.path[0]`, and `import leaderboard` can resolve to another checkout's
editable install. `tests/leaderboard/test_master_fake.py` fails when the
committed files differ from what this writes.
"""

from __future__ import annotations

import functools
import json
import re
import tempfile
from collections.abc import Callable
from dataclasses import dataclass
from operator import itemgetter

import pyarrow.parquet as pq

from leaderboard.benchmark import (
    _build_dataset_config,
    _get_external_test_keys,
    _load_leaderboard_config,
)
from leaderboard.datasets import DATASETS
from leaderboard.models import MODELS
from sepia.splitters.nested import NestedKFoldSplitter
from sepia.utils import Path, resolve_output_dir

CONFIG_DIR = Path(__file__).parent
REPO_ROOT = CONFIG_DIR.parents[1]
FAKE_DIR = CONFIG_DIR / "fake"
DATASET_LAYER = "    - !path fake/_dataset.yaml"
MODEL_LAYER = "    - !path fake/_model.yaml"

#: Where the fake inputs live: the split manifests a fake layer points at,
#: by cohort directory, beside the real ones under data/in/<cohort>/.
FAKE_INPUTS = "data/in/fake"


@dataclass(frozen=True)
class FakeManifest:
    """The split manifest a dataset's fake layer points at.

    `block` and `key` are where the client config names its real manifest,
    `path` the fake one's under `FAKE_INPUTS`. `build` writes its text from
    what the dataset's fake generator writes, so it cannot drift from the
    generator; None for a manifest written by hand, to the ids its
    generator names in a "keep in step" comment.
    """

    block: str
    key: str
    path: str
    build: Callable[[str, dict], str] | None = None

    @property
    def repo_path(self) -> str:
        return f"{FAKE_INPUTS}/{self.path}"


def _generated_rows(dataset_key: str, columns: tuple[str, ...]) -> list[dict]:
    """`columns` of every row the dataset's fake generator writes, run into
    a scratch directory, file by file in name order.
    """
    rows: list[dict] = []
    with tempfile.TemporaryDirectory() as tmp:
        DATASETS[dataset_key]["generate_fn"](  # type: ignore[operator]
            config={"use_fake": True, "dataset": {"data_dir": tmp}}
        )
        for path in sorted(Path(tmp).rglob("*.parquet")):
            rows += pq.read_table(path, columns=list(columns)).to_pylist()
    return rows


def _check_provider(dataset_key: str, master: dict, block: str, kind: str):
    """Refuse a manifest shape the dataset's provider does not read."""
    config = _build_dataset_config(dataset_key=dataset_key, config=master)
    provider = config.get(block) or {}
    expected = {
        "splits_provider": ("JsonSplitProvider", ["splits"]),
        "folds_provider": ("JsonFoldProvider", ["k_folds", "folds"]),
    }[block]
    if (provider.get("type"), provider.get("key_path")) != expected:
        raise ValueError(
            f"{dataset_key}: a generated {kind} manifest stands in for a "
            f"{expected[0]} reading {expected[1]}, not for "
            f"{provider.get('type')} {provider.get('key_path')}."
        )


def _dump(payload: dict) -> str:
    return json.dumps(payload, indent=2) + "\n"


_GENERATED_BY = "python -m leaderboard.configs.build_master_fake"


def usage_splits(dataset_key: str, master: dict) -> str:
    """Fixed splits, `{"splits": {"train": [...], ...}}`: each row's
    `sample_id` in the split its `usage` column names.
    """
    _check_provider(dataset_key, master, "splits_provider", "fixed-split")
    splits: dict[str, list[str]] = {"train": [], "val": [], "test": []}
    for row in _generated_rows(dataset_key, ("sample_id", "usage")):
        splits[row["usage"]].append(row["sample_id"])
    return _dump({
        "splits": {name: sorted(ids) for name, ids in splits.items()},
        "metadata": {
            "split_source": "the fake generator's `usage` column",
            "generated_by": _GENERATED_BY,
        },
    })


def patient_splits(
    sample_id: Callable[[dict], str], columns: tuple[str, ...]
) -> Callable[[str, dict], str]:
    """Fixed splits for a generator that writes no `usage`: its patients in
    name order, the last fifth to test, the fifth before to val (one at
    least each), the rest to train; every tile of a patient goes with it.
    `sample_id` makes a row's id the way the dataset's reader does.
    """

    def build(dataset_key: str, master: dict) -> str:
        _check_provider(dataset_key, master, "splits_provider", "fixed-split")
        rows = _generated_rows(dataset_key, ("patient_id", *columns))
        patients = sorted({row["patient_id"] for row in rows})
        held = max(1, len(patients) // 5)
        split_of = {
            patient: "test"
            if i >= len(patients) - held
            else "val"
            if i >= len(patients) - 2 * held
            else "train"
            for i, patient in enumerate(patients)
        }
        splits: dict[str, list[str]] = {"train": [], "val": [], "test": []}
        for row in rows:
            splits[split_of[row["patient_id"]]].append(sample_id(row))
        return _dump({
            "splits": {name: sorted(ids) for name, ids in splits.items()},
            "metadata": {
                "split_source": "the fake generator's patients, by name",
                "generated_by": _GENERATED_BY,
            },
        })

    return build


def nested_folds(label: str) -> Callable[[str, dict], str]:
    """Nested folds over the generator's slides (`slide_id`), stratified by
    their `label`, as `scripts/build_nested_splits.py` builds the real ones.
    """

    def build(dataset_key: str, master: dict) -> str:
        _check_provider(dataset_key, master, "folds_provider", "nested-fold")
        slides = {
            row["slide_id"]: str(row[label])
            for row in _generated_rows(dataset_key, ("slide_id", label))
        }
        manifest = NestedKFoldSplitter(
            nb_folds=5, patient_aware=False, stratify=True, seed=42
        ).split([
            {"sample_id": slide, "label": stratum}
            for slide, stratum in sorted(slides.items())
        ])
        manifest["metadata"] = {
            "splitter": "NestedKFoldSplitter",
            "split_level": "slide",
            "stratify_col": label,
            "generated_by": _GENERATED_BY,
        }
        return _dump(manifest)

    return build


def _ftu_sample_id(row: dict) -> str:
    """`sepia.datasets.ftu`'s tile id."""
    return f"{row['filename']}_{row['tile_x']:05d}_{row['tile_y']:05d}"


#: Every dataset's fake manifest. A dataset with a manifest and no entry
#: here keeps its real one, whose ids no fake run writes, so its fake run
#: stops at the split.
FAKE_MANIFESTS: dict[str, FakeManifest] = {
    "cish": FakeManifest("splits_provider", "path", "cish/splits.json"),
    "hancock": FakeManifest("dataset", "splits_path", "hancock/splits.json"),
    "msk_lung_pdl1": FakeManifest(
        "folds_provider", "path", "msk_lung_pdl1/splits.json"
    ),
    # Nested folds over the fake generator's 30 patients, written by the
    # cohort's preparation code (not part of this repository).
    "dlbcl_bcl2": FakeManifest(
        "folds_provider", "path", "dlbcl_morph_tma/splits_nested_bcl2.json"
    ),
    **{
        key: FakeManifest(
            "splits_provider", "path", f"{key}/splits.json", usage_splits
        )
        for key in (
            "deepliif_256_20X",
            "endonuke",
            "lynsec_256_20X",
            "pan_tumor_tlymph",
            "patherea",
            "rumc_nuclei",
            "rumc_pdl1",
        )
    },
    "ftu_256_mpp1_hpa": FakeManifest(
        "splits_provider",
        "path",
        "ftu_256_mpp1_hpa/splits.json",
        patient_splits(_ftu_sample_id, ("filename", "tile_x", "tile_y")),
    ),
    "precise_256_20X": FakeManifest(
        "splits_provider",
        "path",
        "precise_256_20X/splits.json",
        patient_splits(itemgetter("sample_id"), ("sample_id",)),
    ),
    "adel": FakeManifest(
        "folds_provider",
        "path",
        "adel/splits_nested.json",
        nested_folds("her2_score"),
    ),
    "impress_her2_pcr": FakeManifest(
        "folds_provider",
        "path",
        "impress_her2/splits_pcr_nested.json",
        nested_folds("pcr"),
    ),
}

HEADER = """\
# GENERATED -- do not edit. Regenerate with:
#   python -m leaderboard.configs.build_master_fake
# (module form, not by path -- see the builder's docstring for why.)
#
# Synthetic data, on any machine, with nothing downloaded:
#   uv run python leaderboard/benchmark.py \\
#       --config_path leaderboard/configs/master_fake.yaml \\
#       --dataset mihic --model tiny_backbone
# master.yaml with `use_fake: true`, fake/_dataset.yaml after each
# dataset's layers (short training, small splits), fake/<dataset>_fake.yaml
# after that (its data under <download>_fake, apart from a real download)
# and fake/_model.yaml after each model's
# (the CPU; --device mps or --device cuda moves it). See
# docs/quickstart.md. The numbers it produces measure nothing:
# it shows the pipeline runs.

"""

LAYER_HEADER = """\
# GENERATED by leaderboard/configs/build_master_fake.py -- do not edit.
# {key} on synthetic data (master_fake.yaml): the fake generator writes
# under {data_dir}, apart from the real download.
"""


def offline_external_test_sets(config: dict) -> set[str]:
    """External test sets that are extracted to a features.h5.

    These must NOT be subsampled. External-test evaluation always forces
    `AllSamplesTestProvider` (see `_build_external_test_config`), so
    shrinking their extraction leaves evaluation asking for samples that
    were never written (`KeyError: Sample ... not found in
    .../features.h5`). Online external test sets have no features.h5 and so
    can't desynchronise this way.
    """
    return {
        key
        for dataset in DATASETS
        if dataset in config
        for key in _get_external_test_keys(dataset, config)
        if "extraction_mode" in DATASETS.get(key, {})
    }


def fake_data_dir(dataset_key: str, master: dict) -> str:
    """The `!output` value of a dataset's fake data directory.

    The real `data_dir` the dataset's layers resolve to, taken relative to
    OUTPUT_DIR (client configs name it with `!output`), plus `_fake`.
    """
    config = _build_dataset_config(dataset_key=dataset_key, config=master)
    data_dir = Path(config["dataset"]["data_dir"])
    try:
        relative = data_dir.relative_to(resolve_output_dir())
    except ValueError:
        raise ValueError(
            f"{dataset_key}: data_dir {data_dir} is not under OUTPUT_DIR; "
            "client configs name it with `!output`."
        ) from None
    return f"{relative.as_posix()}_fake"


def fake_layer(dataset_key: str, master: dict) -> str:
    """The text of `fake/<dataset_key>_fake.yaml`."""
    data_dir = fake_data_dir(dataset_key, master)
    blocks: dict[str, list[str]] = {
        "dataset": [f"  data_dir: !output {data_dir}"]
    }
    if dataset_key in FAKE_MANIFESTS:
        spec = FAKE_MANIFESTS[dataset_key]
        blocks.setdefault(spec.block, []).append(
            f"  {spec.key}: !path ../../../{spec.repo_path}"
        )
    body = "\n\n".join(
        "\n".join([f"{block}:", *lines]) for block, lines in blocks.items()
    )
    header = LAYER_HEADER.format(key=dataset_key, data_dir=data_dir)
    return f"{header}{body}\n"


def build(master_text: str, datasets: set[str], skip: set[str]) -> str:
    """`master.yaml`'s text, made fake.

    `use_fake` flipped; after the last of its `configs` layers, the dataset
    layer (not on the entries in `skip`) and `fake/<key>_fake.yaml` appended
    to each entry in `datasets`, and the model layer to each model entry.
    """
    text, count = re.subn(
        r"^use_fake: false$",
        "use_fake: true",
        HEADER + master_text,
        flags=re.MULTILINE,
    )
    if count != 1:
        raise ValueError(f"expected one `use_fake: false` line, found {count}")

    lines = text.splitlines()
    out: list[str] = []
    i = 0
    while i < len(lines):
        match = re.match(r"^([A-Za-z0-9_]+):$", lines[i])
        out.append(lines[i])
        i += 1
        if match is None:
            continue
        key = match.group(1)
        if key not in datasets and key not in MODELS:
            continue
        if key in MODELS:
            # A model block's comments come before its layers.
            while i < len(lines) and re.match(r"^  #", lines[i]):
                out.append(lines[i])
                i += 1
        if i >= len(lines) or lines[i].strip() != "configs:":
            continue
        out.append(lines[i])
        i += 1
        layers: list[str] = []
        while i < len(lines) and re.match(r"^\s+- !path ", lines[i]):
            layers.append(lines[i])
            i += 1
        out += layers
        if key not in datasets:
            out.append(MODEL_LAYER)
            continue
        if key not in skip:
            out.append(DATASET_LAYER)
        out.append(f"    - !path fake/{key}_fake.yaml")
    return "\n".join(out) + "\n"


def render() -> dict[Path, str]:
    """Every file this builder owns, by path, with its text."""
    return dict(_render())


@functools.cache
def _render() -> tuple[tuple[Path, str], ...]:
    """`render`'s files, made once a process: the generated manifests run
    the fake generators.
    """
    master_path = CONFIG_DIR / "master.yaml"
    master = _load_leaderboard_config(master_path)
    skip = offline_external_test_sets(master)
    datasets = {key for key in DATASETS if key in master}
    files = {
        CONFIG_DIR / "master_fake.yaml": build(
            master_path.read_text(), datasets, skip
        )
    }
    for key in sorted(datasets):
        files[FAKE_DIR / f"{key}_fake.yaml"] = fake_layer(key, master)
    for key, spec in sorted(FAKE_MANIFESTS.items()):
        if spec.build is not None:
            files[REPO_ROOT / spec.repo_path] = spec.build(key, master)
    return tuple(files.items())


def main() -> None:
    files = render()
    FAKE_DIR.mkdir(exist_ok=True)
    stale = sorted(set(FAKE_DIR.glob("*_fake.yaml")) - set(files))
    for path in stale:
        path.unlink()
    for path, text in files.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    generated = sum(spec.build is not None for spec in FAKE_MANIFESTS.values())
    print(
        f"wrote {len(files)} files: master_fake.yaml, the fake/ layers and "
        f"{generated} generated manifests under {FAKE_INPUTS}/"
    )
    if stale:
        print(f"removed {[p.name for p in stale]}")


if __name__ == "__main__":
    main()
