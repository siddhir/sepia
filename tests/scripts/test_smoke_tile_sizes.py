"""The model smoke harness must probe every tile size the data actually has.

A size the harness does not probe can hide a failure: `endonuke` is 200px,
which against `kaiko_vit_b8`'s patch-8 stride is a 25-patch grid, while 256
and 128 both give even grids (32 and 16). A tensor-shape mismatch on that
pair would then surface only in a GPU job.

This test re-derives the set from `leaderboard/configs/datasets/`, so adding
a dataset with a new tile size fails here until the harness is told about it.
It reads `tile_target_size`, the side every model's tiles are actually read
at (`leaderboard/benchmark.py`, `_apply_tile_target_size`), not the
structural transforms' `target_size`, which only pads and so is not a read
size at all.
"""

import re
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from scripts.smoke.models import DEFAULT_TILE_SIZES  # noqa: E402

# `tile_target_size: N` as the dataset reference configs declare it.
TILE_TARGET_SIZE = re.compile(r"^tile_target_size:\s*(\d+)\b")


def _declared_tile_sides() -> set[int]:
    sides: set[int] = set()
    config_dir = REPO_ROOT / "leaderboard" / "configs" / "datasets"
    for path in config_dir.glob("*.yaml"):
        for line in path.read_text().splitlines():
            stripped = line.strip()
            if stripped.startswith("#"):
                continue
            m = TILE_TARGET_SIZE.match(stripped)
            if m:
                sides.add(int(m.group(1)))
    return sides


def test_harness_probes_every_declared_tile_size():
    missing = sorted(_declared_tile_sides() - set(DEFAULT_TILE_SIZES))
    assert not missing, (
        f"datasets declare tile sides {missing} that the model smoke harness "
        f"never probes (it uses {sorted(DEFAULT_TILE_SIZES, reverse=True)}). "
        "A model can pass the harness and still fail on that cohort -- add "
        "the size to DEFAULT_TILE_SIZES."
    )


def test_dense_sweep_reports_every_size(tmp_path):
    """A swept run must report per-size shapes, not one collapsed line."""
    from scripts.smoke import models as smoke_models

    config = smoke_models.load_master_config()
    row = smoke_models.check_model_dense(
        "tiny_backbone", config, tile_sizes=(64, 96), batch_size=1
    )
    assert row.status == smoke_models.OK, row.detail
    assert "64px[" in row.detail and "96px[" in row.detail, (
        f"both probed sizes must appear in the detail, got {row.detail!r}"
    )
