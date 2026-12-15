"""Every model must read a cohort at the same physical resolution.

`optimal_size` is a property of the encoder, not of the tissue, and model
configs merge after dataset configs -- so without a `tile_target_size` on
every cohort, the mpp a dataset is read at would depend on which backbone
is running: up to 2.29x across the models on a 256px cohort, 4.06x on
mihic, because CONCH clamps to 512 while most models clamp to 224. Those
columns would compare encoders and resolutions at once.

The invariant is: one read size per dataset, floored to each model's own
patch grid. The residual spread is the patch size alone (<=1.042x, the worst
being endonuke's 200px against a 16px patch).
"""

from pathlib import Path

import pytest
import yaml

from leaderboard.benchmark import (
    _build_pipeline_config,
    _load_leaderboard_config,
)
from leaderboard.models import MODELS
from sepia.utils import CustomLoader

REPO = Path(__file__).resolve().parents[2]
MASTER = REPO / "leaderboard" / "configs" / "master.yaml"
DATASET_CONFIGS = REPO / "leaderboard" / "configs" / "datasets"
MODEL_CONFIGS = REPO / "leaderboard" / "configs" / "models"

#: Loosest spread tolerated. A patch-16 model on endonuke's 200px floors to
#: 192 against a patch-8 model's 200 -- 1.0417x. Anything beyond this means a
#: cohort has gone back to per-backbone sizing.
MAX_SPREAD = 1.05

_master = _load_leaderboard_config(config_path=MASTER)
_live = [
    k
    for k in _master
    if isinstance(_master.get(k), dict)
    and "configs" in _master[k]
    and (DATASET_CONFIGS / f"{k}_1_reference.yaml").exists()
]
_models = [m for m in sorted(MODELS) if m in _master and m != "tiny_backbone"]


def _target(side: int, patch: int) -> int:
    return (side // patch) * patch


@pytest.mark.parametrize("dataset_key", sorted(_live))
def test_every_live_dataset_pins_a_read_size(dataset_key):
    """A cohort without `tile_target_size` is read at the encoder's size."""
    with open(DATASET_CONFIGS / f"{dataset_key}_1_reference.yaml") as f:
        cfg = yaml.load(f, Loader=CustomLoader)
    assert isinstance(cfg.get("tile_target_size"), int), (
        f"{dataset_key} declares no tile_target_size, so each backbone's own "
        "optimal_size decides the resolution it is read at."
    )


@pytest.mark.parametrize("dataset_key", sorted(_live))
def test_resolution_spread_within_patch_grid(dataset_key):
    """All models land within one patch step of each other."""
    sizes = {}
    for model_key in _models:
        cfg = _build_pipeline_config(
            dataset_key=dataset_key, model_key=model_key, config=_master
        )
        target = cfg["tile_target_size"]
        entries = cfg["dataset"]["model_transform"]["transforms"]
        grid = [
            e
            for e in entries
            if isinstance(e, dict) and e.get("type") == "ResizeToPatchGrid"
        ]
        assert grid, f"{model_key} declares no ResizeToPatchGrid"
        for e in grid:
            assert e["optimal_size"] == target, (
                f"{model_key} on {dataset_key}: optimal_size {e['optimal_size']} "
                f"!= the cohort's tile_target_size {target}"
            )
        sizes[model_key] = _target(target, grid[0]["patch_size"])

    spread = max(sizes.values()) / min(sizes.values())
    assert spread <= MAX_SPREAD, (
        f"{dataset_key}: input sizes span {spread:.3f}x "
        f"({min(sizes.values())}-{max(sizes.values())}px) across models"
    )


def test_no_model_forces_a_fixed_input_size():
    """`allow_upsample` reintroduces a per-encoder resolution.

    The models it would apply to were probed and accept any patch-grid
    multiple: conch_v1_5 natively, the others
    via `dynamic_img_size` (a row kwarg, a custom builder or a facade).
    """
    offenders = []
    for path in sorted(MODEL_CONFIGS.glob("*_client.yaml")):
        with open(path) as f:
            cfg = yaml.load(f, Loader=CustomLoader) or {}
        transform = cfg.get("dataset", {}).get("model_transform") or {}
        for e in transform.get("transforms") or []:
            if isinstance(e, dict) and e.get("allow_upsample"):
                offenders.append(path.name)
    assert not offenders, f"allow_upsample set in: {offenders}"
