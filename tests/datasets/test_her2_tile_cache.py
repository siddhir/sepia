from types import SimpleNamespace

from leaderboard.benchmark import (
    _build_external_test_config,
    _build_extraction_config,
    _load_leaderboard_config,
)
from leaderboard.datasets.her2_scanner import tile_cache
from scripts.robustness_eval.model_loading import resolve_her2_model_config


def test_reader_source_changes_cache_fingerprint(tmp_path, monkeypatch):
    root = tmp_path
    reader = root / "sepia/datasets/her2_scanner/__init__.py"
    reader.parent.mkdir(parents=True)
    reader.write_text("class Her2ScannerDataset: pass\n")
    model_config = root / "model.yaml"
    model_config.write_text("model: fixture\n")
    slide = root / "a0000001.parquet"
    slide.write_bytes(b"fixture parquet")
    monkeypatch.setattr(tile_cache, "_REPO_ROOT", root)
    monkeypatch.setattr(
        tile_cache,
        "find_spec",
        lambda _: SimpleNamespace(origin=str(reader)),
    )
    monkeypatch.setattr(tile_cache, "embedding_code_digest", lambda _: "fixed")

    pipeline = {
        "dataset": {"model_transform": {"type": "Normalize"}},
        "extract": {"extract_mode": "cls", "device": "cpu"},
    }
    before = tile_cache.cache_fingerprint(
        "fixture", model_config, [slide], pipeline
    )
    reader.write_text("class Her2ScannerDataset: changed\n")
    after = tile_cache.cache_fingerprint(
        "fixture", model_config, [slide], pipeline
    )

    assert before["dataset_reader_sha256"] != after["dataset_reader_sha256"]


def test_effective_embedding_pipeline_is_fingerprinted(tmp_path, monkeypatch):
    root = tmp_path
    reader = root / "sepia/datasets/her2_scanner/__init__.py"
    reader.parent.mkdir(parents=True)
    reader.write_text("reader\n")
    model_config = root / "model.yaml"
    model_config.write_text("model: fixture\n")
    slide = root / "a0000001.parquet"
    slide.write_bytes(b"fixture parquet")
    monkeypatch.setattr(tile_cache, "_REPO_ROOT", root)
    monkeypatch.setattr(
        tile_cache,
        "find_spec",
        lambda _: SimpleNamespace(origin=str(reader)),
    )
    monkeypatch.setattr(tile_cache, "embedding_code_digest", lambda _: "fixed")

    base = {
        "dataset": {"model_transform": {"type": "Normalize"}},
        "extract": {"extract_mode": "cls", "device": "cpu"},
    }
    resized = {
        "dataset": {"model_transform": {"type": "Resize", "size": 224}},
        "extract": {"extract_mode": "cls", "device": "cpu"},
    }
    changed_dtype = {
        "dataset": base["dataset"],
        "extract": {"extract_mode": "cls", "device": "cuda"},
    }

    def fp(cfg):
        return tile_cache.cache_fingerprint(
            "fixture", model_config, [slide], cfg
        )

    assert fp(base)["embedding_pipeline"] != fp(resized)["embedding_pipeline"]
    assert (
        fp(base)["embedding_pipeline"]
        != fp(changed_dtype)["embedding_pipeline"]
    )


def test_own_slide_and_adel_external_use_same_resolved_pipeline(monkeypatch):
    monkeypatch.setenv("BENCH_DEVICE", "cpu")
    root = tile_cache._REPO_ROOT
    master = _load_leaderboard_config(root / "leaderboard/configs/master.yaml")
    adel = _build_extraction_config(
        "adel", "tiny_backbone", master, force_all_samples_test=False
    )
    adel_external = _build_external_test_config(
        "her2_scanner_gt450", master, adel
    )
    own_slide = resolve_her2_model_config(
        "tiny_backbone",
        str(root / "leaderboard/configs/models/tiny_backbone_client.yaml"),
    )

    assert tile_cache.embedding_pipeline_descriptor(adel_external) == (
        tile_cache.embedding_pipeline_descriptor(own_slide)
    )
