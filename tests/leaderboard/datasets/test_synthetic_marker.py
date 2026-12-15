"""Synthetic data is marked on disk, and a real run refuses it.

Synthetic tiles look like real ones to every reader, so a data directory
filled by a fake run could be consumed as real by a later run with
`use_fake: false` -- and that run's record would say `use_fake: false`. A
directory a fake run fills is marked `.sepia_synthetic`, and every generator
resolves `use_fake` through `synthetic_mode`, which refuses a marked
directory on a real run.

The marker is written by each generator's fake-data step
(`mark_synthetic`), whenever it generates -- not only into an empty
directory, so a directory holding an interrupted download's debris is not
filled with synthetic data unmarked.
"""

import ast
import re
from pathlib import Path

import pytest

from leaderboard.datasets import DATASETS
from leaderboard.datasets.synthetic import (
    SYNTHETIC_MARKER,
    mark_synthetic,
    synthetic_mode,
)

GENERATORS = sorted(
    Path(__file__).parents[3].glob("leaderboard/datasets/*/generate_*.py")
)


class TestSyntheticMode:
    def test_the_generate_step_marks_the_directory_it_fills(self, tmp_path):
        data_dir = tmp_path / "cohort"

        assert synthetic_mode({"use_fake": True}, data_dir) is True
        assert not data_dir.exists()
        mark_synthetic(data_dir)

        assert (data_dir / SYNTHETIC_MARKER).is_file()

    def test_a_real_run_refuses_a_marked_directory(self, tmp_path):
        mark_synthetic(tmp_path)

        with pytest.raises(RuntimeError, match="synthetic data"):
            synthetic_mode({"use_fake": False}, tmp_path)

    def test_a_real_run_reads_an_unmarked_directory(self, tmp_path):
        (tmp_path / "slide.parquet").write_bytes(b"")

        assert synthetic_mode({"use_fake": False}, tmp_path) is False
        assert not (tmp_path / SYNTHETIC_MARKER).exists()

    def test_a_fake_run_over_existing_data_does_not_mark_it(self, tmp_path):
        # The generators generate nothing where data already exists, so a
        # fake run over a real cohort must not lock the real runs out.
        (tmp_path / "slide.parquet").write_bytes(b"")

        assert synthetic_mode({"use_fake": True}, tmp_path) is True

        assert not (tmp_path / SYNTHETIC_MARKER).exists()
        assert synthetic_mode({"use_fake": False}, tmp_path) is False

    def test_a_second_fake_run_keeps_the_mark(self, tmp_path):
        mark_synthetic(tmp_path)
        (tmp_path / "slide.parquet").write_bytes(b"")
        synthetic_mode({"use_fake": True}, tmp_path)

        assert (tmp_path / SYNTHETIC_MARKER).is_file()


@pytest.mark.parametrize("path", GENERATORS, ids=lambda p: p.stem)
def test_every_generator_resolves_use_fake_through_the_marker(path):
    source = path.read_text()
    assert "synthetic_mode(config, data_dir)" in source
    assert not re.search(r"\bwants_fake\(", source)


def _fake_data_steps(path: Path) -> list[ast.FunctionDef]:
    return [
        node
        for node in ast.parse(path.read_text()).body
        if isinstance(node, ast.FunctionDef)
        and "generate_fake_data" in node.name
    ]


@pytest.mark.parametrize("path", GENERATORS, ids=lambda p: p.stem)
def test_every_fake_data_step_marks_before_it_writes(path):
    """Statically, for every generator: running each one is ~1 min, most
    of it adel's 50 slides. The behaviour is checked on the fast ones
    below.
    """
    steps = _fake_data_steps(path)
    if not steps:
        # rumc_nuclei generates through rumc_pdl1's step.
        assert re.search(
            r"from leaderboard\.datasets\.\w+\.generate_\w+ import \(?"
            r"[^)]*_step_generate_fake_data",
            path.read_text(),
        ), path
        return
    for step in steps:
        body = step.body
        if isinstance(body[0], ast.Expr) and isinstance(
            body[0].value, ast.Constant
        ):
            body = body[1:]  # the docstring
        assert ast.unparse(body[0]) == "mark_synthetic(data_dir)", (
            f"{path.name}:{step.name} writes before it marks"
        )


#: One entry per generator that runs in well under a second.
_FAST = [
    "deepliif_256_20X",
    "deepliif_bc_256_20X",
    "endonuke",
    "ftu_256_mpp1_hpa",
    "lynsec_256_20X",
    "lysto_256",
    "mihic",
    "pan_tumor_tlymph",
    "patherea",
    "precise_256_20X",
    "rumc_nuclei",
    "rumc_pdl1",
]


def _generate(dataset_key: str, data_dir: Path, use_fake: bool) -> None:
    entry = DATASETS[dataset_key]
    config = {"use_fake": use_fake, "dataset": {"data_dir": str(data_dir)}}
    enrich = entry.get("enrich_config_fn")
    if enrich is not None:
        config = enrich(config)  # type: ignore[operator]
    entry["generate_fn"](config=config)  # type: ignore[operator]


@pytest.mark.parametrize("dataset_key", _FAST)
def test_a_fake_run_over_download_debris_marks_what_it_writes(
    tmp_path, dataset_key
):
    """An interrupted download leaves `.cache/` and `_hf_revision.txt`
    behind: the directory is not empty, but its data files are missing,
    so a fake run generates into it. Reproduced on adel with 50 parquets
    and no marker.
    """
    data_dir = tmp_path / dataset_key
    (data_dir / ".cache" / "huggingface" / "download").mkdir(parents=True)
    (data_dir / "_hf_revision.txt").write_text("a" * 40 + "\n")

    _generate(dataset_key, data_dir, use_fake=True)

    written = [
        p
        for p in data_dir.rglob("*")
        if p.is_file()
        and ".cache" not in p.parts
        and p.name not in ("_hf_revision.txt", SYNTHETIC_MARKER)
    ]
    assert written
    assert (data_dir / SYNTHETIC_MARKER).is_file()
    with pytest.raises(RuntimeError, match="use_fake: false"):
        _generate(dataset_key, data_dir, use_fake=False)


def test_a_fake_run_over_a_real_download_leaves_it_unmarked(tmp_path):
    (tmp_path / "_hf_revision.txt").write_text("a" * 40 + "\n")
    (tmp_path / "case_0.parquet").write_bytes(b"real tiles")

    _generate("deepliif_bc_256_20X", tmp_path, use_fake=True)

    assert sorted(p.name for p in tmp_path.iterdir()) == [
        "_hf_revision.txt",
        "case_0.parquet",
    ]
    _generate("deepliif_bc_256_20X", tmp_path, use_fake=False)
