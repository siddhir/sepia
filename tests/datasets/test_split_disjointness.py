"""Splits must be checked for leakage before a run uses them.

Every split in the benchmark arrives from a precomputed manifest --
`hancock.py` reads one from JSON, the rest come from generated
`splits.json` files. A manifest leaking one id from train into val would
train on that sample and score on it, inflating the model's number with no
error, no warning, and nothing in the results to tell it apart from a
genuinely good run. These tests check the rule and every shipped manifest.
"""

import pytest

from sepia.datasets.benchmark import assert_splits_disjoint


def test_clean_splits_pass():
    assert_splits_disjoint({
        "train": ["a", "b", "c"],
        "val": ["d", "e"],
        "test": ["f"],
    })


def test_train_val_overlap_is_refused():
    with pytest.raises(ValueError, match="share 1 sample id"):
        assert_splits_disjoint({"train": ["a", "b"], "val": ["b", "c"]})


def test_duplicate_within_a_split_is_refused():
    """Not leakage, but it silently double-weights that sample."""
    with pytest.raises(ValueError, match="repeats 1 sample id"):
        assert_splits_disjoint({"train": ["a", "a", "b"], "val": ["c"]})


def test_empty_and_missing_splits_are_ignored():
    """An absent test split is normal; an empty one is caught elsewhere."""
    assert_splits_disjoint({"train": ["a"], "val": ["b"], "test": []})
    assert_splits_disjoint({"train": ["a"]})


def test_non_list_values_are_ignored():
    """Fold dicts carry `fold_idx` alongside the id lists."""
    assert_splits_disjoint({
        "fold_idx": 2,
        "train": ["a", "b"],
        "val": ["c"],
    })


def test_shipped_manifests_are_clean():
    """The real manifests, end to end: a bad generator is caught before a
    sweep consumes its output.
    """
    import json
    from pathlib import Path

    root = Path(__file__).resolve().parents[2] / "data" / "in"
    if not root.is_dir():
        pytest.skip("data/in not present in this checkout")

    checked = 0
    for path in sorted(root.glob("*/splits.json")):
        manifest = json.loads(path.read_text())
        if not isinstance(manifest, dict):
            continue
        for key, value in manifest.items():
            if isinstance(value, dict):
                assert_splits_disjoint(
                    value, context=f"{path.parent.name}/{key}"
                )
                checked += 1
            elif (
                isinstance(value, list) and value and isinstance(value[0], dict)
            ):
                for fold in value:
                    if isinstance(fold, dict):
                        assert_splits_disjoint(
                            fold,
                            context=f"{path.parent.name}/{key}"
                            f"[{fold.get('fold_idx', '?')}]",
                        )
                        checked += 1
        assert_splits_disjoint(manifest, context=path.parent.name)
        checked += 1
    assert checked, "no split manifests were actually checked"


def test_deepliif_20x_val_shares_no_source_region_with_train():
    """Sample-id disjointness is not enough for DeepLIIF.

    Upstream's Training and Validation folders separate stain
    augmentations of the same tissue, not tissue: every one of the 20
    regions in its validation folder also appears in training, so the ids
    are disjoint while the material is not. The learning-rate search and
    the best-epoch restore both select on val, so on the upstream folders
    both would select on seen regions. `carve_val_by_region` draws the
    boundary at region granularity; this pins the shipped manifest to that.
    """
    import json
    import re
    from pathlib import Path

    # A sample_id is `{source_id}_{tile_x:05d}_{tile_y:05d}` and a source_id
    # looks like `Lung_24000_18000_0_2_1.10_0.90`: organ, the region's two
    # slide coordinates, then DeepLIIF's crop indices and optional
    # stain-scale factors, which vary within a region. The first three
    # fields are the region; an id that does not parse is its own region.
    region_re = re.compile(r"^([A-Za-z0-9-]+)_(\d+)_(\d+)")

    def _region_of(sample_id: str) -> str:
        match = region_re.match(sample_id)
        return "_".join(match.groups()) if match else sample_id

    path = (
        Path(__file__).resolve().parents[2]
        / "data"
        / "in"
        / "deepliif_256_20X"
        / "splits.json"
    )
    if not path.is_file():
        pytest.skip("data/in/deepliif_256_20X not present in this checkout")

    splits = json.loads(path.read_text())["splits"]
    regions = {
        name: {_region_of(sid) for sid in ids} for name, ids in splits.items()
    }

    assert not regions["train"] & regions["val"]
    assert not regions["train"] & regions["test"]
    assert not regions["val"] & regions["test"]
    # Guards the carve against collapsing onto one region per organ, where
    # there would be nothing left to select on.
    assert len(regions["val"]) >= 4


def test_lynsec_20x_holds_no_frame_beside_a_training_frame():
    """Sample-id disjointness is not enough for LyNSeC either.

    Its 379 files are numbered in acquisition order, so adjacent ids are
    adjacent fields of the same slide region. A frame-level split puts 93%
    of test frames immediately beside a training frame while keeping
    every id in exactly one split. The acquisition-block split plus its
    guard band takes that to zero; this pins the shipped manifest to it.

    What this does NOT check, because the data cannot support it: all four
    upstream cases still appear in all three splits. There is no case id in
    the record to group on.
    """
    import json
    from pathlib import Path

    for name, tiles_per_frame in (
        ("lynsec_256_20X", 1),
        ("lynsec_256", 4),
    ):
        path = (
            Path(__file__).resolve().parents[2]
            / "data"
            / "in"
            / name
            / "splits.json"
        )
        if not path.is_file():
            pytest.skip(f"data/in/{name} not present in this checkout")

        manifest = json.loads(path.read_text())
        splits = manifest["splits"]
        frames = {
            k: {int(sid.split("_")[0]) for sid in ids}
            for k, ids in splits.items()
        }
        train, held = frames["train"], frames["val"] | frames["test"]

        bordering = {i for i in held if (i - 1) in train or (i + 1) in train}
        assert not bordering, f"{name}: {sorted(bordering)} border train"

        # The guard band is the frames that belong to no split. It has to be
        # real -- a manifest that simply used every frame could not satisfy
        # the assertion above without the splits touching.
        used = sum(len(ids) for ids in splits.values())
        assert manifest["metadata"]["n_tiles_guard_band"] > 0
        assert (
            used + manifest["metadata"]["n_tiles_guard_band"]
            == manifest["metadata"]["n_tiles_total"]
        )
        assert used % tiles_per_frame == 0


def _check_kfold_manifest(manifest: dict, context: str) -> int:
    """Every fold on its own, and every fold against the fixed test set."""
    test_ids = (manifest.get("fixed_splits") or {}).get("test") or []
    folds = (manifest.get("k_folds") or {}).get("folds") or []
    for fold in folds:
        fold_context = f"{context}[fold {fold.get('fold_idx', '?')}]"
        assert_splits_disjoint(fold, context=fold_context)
        fold_ids = [*(fold.get("train") or []), *(fold.get("val") or [])]
        assert_splits_disjoint(
            {"fold train/val": fold_ids, "fixed test": test_ids},
            context=f"{fold_context} vs fixed test",
        )
    return len(folds)


def test_shipped_kfold_manifests_are_clean():
    """The k-fold manifests nest their folds under `k_folds.folds`, which
    `test_shipped_manifests_are_clean` never unpacks, and IMPRESS-pCR's is
    `splits_pcr.json`, which its `*/splits.json` glob never reaches.
    """
    import json
    from pathlib import Path

    root = Path(__file__).resolve().parents[2] / "data" / "in"
    if not root.is_dir():
        pytest.skip("data/in not present in this checkout")

    checked = 0
    for path in sorted(root.glob("*/splits*.json")):
        manifest = json.loads(path.read_text())
        if isinstance(manifest, dict) and "k_folds" in manifest:
            checked += _check_kfold_manifest(
                manifest, context=f"{path.parent.name}/{path.name}"
            )
    assert checked >= 15, f"only {checked} k-fold folds were checked"
