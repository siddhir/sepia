"""A dataset's `tile_target_size` must beat the model's own `optimal_size`.

Model configs are merged after dataset configs, so an encoder's
`optimal_size` decides the physical resolution a cohort is read at unless
something overrides it afterwards. Without it, the two HER2 tile cohorts
would report a different micrometres-per-pixel per backbone -- 252px, 224px
or 512px off the same 1024px tile -- so their leaderboard would compare
encoders and resolutions at once.

These tests pin the override itself; tests/leaderboard/test_constant_mpp.py
holds every dataset config and model to it. The failure they guard against
is silent: a merge-order change, or a model config that stops declaring
`ResizeToPatchGrid`, would put the resolution back under the encoder's
control and nothing would look wrong.
"""

from leaderboard.benchmark import _apply_tile_target_size


def _resize_entry(size, patch_size=14):
    return {
        "dataset": {
            "model_transform": {
                "type": "Compose",
                "transforms": [
                    {
                        "source": "sepia.transforms.structural",
                        "type": "ResizeToPatchGrid",
                        "patch_size": patch_size,
                        "optimal_size": size,
                    },
                    {"type": "Normalize", "mean": [0.5], "std": [0.5]},
                ],
            }
        }
    }


def test_overrides_the_models_optimal_size():
    """A backbone's 256 gives way to the dataset's 512."""
    cfg = _resize_entry(256)
    cfg["tile_target_size"] = 512

    out = _apply_tile_target_size(cfg)

    entry = out["dataset"]["model_transform"]["transforms"][0]
    assert entry["optimal_size"] == 512
    # patch_size is the encoder's and must survive: it is what floors 512 to
    # 504 for a patch-14 model.
    assert entry["patch_size"] == 14


def test_leaves_other_transforms_alone():
    """Only ResizeToPatchGrid is retargeted; Normalize keeps its stats."""
    cfg = _resize_entry(224)
    cfg["tile_target_size"] = 256

    out = _apply_tile_target_size(cfg)

    assert out["dataset"]["model_transform"]["transforms"][1] == {
        "type": "Normalize",
        "mean": [0.5],
        "std": [0.5],
    }


def test_noop_without_the_key():
    """Every other dataset is untouched."""
    cfg = _resize_entry(224)

    out = _apply_tile_target_size(cfg)

    assert (
        out["dataset"]["model_transform"]["transforms"][0]["optimal_size"]
        == 224
    )


def test_noop_for_a_model_without_a_patch_grid():
    """`tiny_backbone` is a bare Normalize -- size-agnostic, nothing to retarget."""
    cfg = {
        "tile_target_size": 512,
        "dataset": {
            "model_transform": {
                "type": "Normalize",
                "mean": [0.5],
                "std": [0.5],
            }
        },
    }

    assert _apply_tile_target_size(cfg) == cfg


def test_noop_when_model_transform_missing():
    """A dataset-only config carries no model transform yet."""
    cfg = {"tile_target_size": 512, "dataset": {}}

    assert _apply_tile_target_size(cfg) == cfg
