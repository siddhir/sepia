"""The TUM-HER2-TwoScans tile set's embedding cache, shared by the own-slide
robustness eval and adel's external HER2 tests.

Every tile of a slide is embedded once per model, in parquet row order, into
`<features root>/her2_scanner_tiles/<model>/<slide>.npy` (float16), beside a
`fingerprint.json` naming the model, its client config, the embedding code
and the slide files. The robustness eval scores those embeddings; the
external tests read their drawn tiles' rows through `TileCacheStorage`
instead of extracting features of their own.
"""

import hashlib
import io
import json
from importlib.util import find_spec
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from leaderboard.models.backbone import autocast_dtype
from leaderboard.models.extract_features import (
    _REPO_ROOT,
    _extraction_code_paths,
)
from sepia.storage.base import FeaturesStorage

#: The cache's directory under the features root.
CACHE_NAME = "her2_scanner_tiles"
_TILE_EMBEDDING_CODE = (
    "leaderboard/datasets/her2_scanner/tile_cache.py",
    "scripts/robustness_eval/model_loading.py",
)


class SlideTiles(Dataset):
    """One slide's tiles in parquet row order, Scale then model preprocessing."""

    def __init__(self, blobs: list[bytes], scale, model_transform):
        self.blobs, self.scale, self.model_transform = (
            blobs,
            scale,
            model_transform,
        )

    def __len__(self) -> int:
        return len(self.blobs)

    def __getitem__(self, idx: int) -> torch.Tensor:
        image = np.array(Image.open(io.BytesIO(self.blobs[idx])).convert("RGB"))
        image, _ = self.scale(image)
        image, _ = self.model_transform(image, None)
        return torch.from_numpy(image).permute(2, 0, 1).float()


def embedding_code_digest(model_name: str) -> str:
    """sha256 of the code that computes a tile embedding: the feature cache's
    extraction code less the general dataset readers, which this embedding
    path does not use, plus its tile decoding and transform loader.
    """
    digest = hashlib.sha256()
    for path in _extraction_code_paths(model_name):
        if not path.startswith("sepia/datasets/"):
            digest.update(path.encode() + b"\0")
            digest.update((_REPO_ROOT / path).read_bytes() + b"\0")
    for path in _TILE_EMBEDDING_CODE:
        digest.update(path.encode() + b"\0")
        digest.update((_REPO_ROOT / path).read_bytes() + b"\0")
    return digest.hexdigest()


def dataset_reader_digest() -> str:
    """Hash the HER2 reader implementation without changing classic caches."""
    package = FeaturesStorage.__module__.split(".", maxsplit=1)[0]
    spec = find_spec(f"{package}.datasets.her2_scanner")
    if spec is None or spec.origin is None:
        raise RuntimeError("Cannot locate the active HER2 dataset reader")
    path = Path(spec.origin).resolve()
    try:
        relative = path.relative_to(_REPO_ROOT).as_posix()
    except ValueError as e:
        raise RuntimeError(
            f"HER2 dataset reader {path} is outside this checkout"
        ) from e
    digest = hashlib.sha256()
    digest.update(relative.encode() + b"\0")
    digest.update(path.read_bytes() + b"\0")
    return digest.hexdigest()


def embedding_pipeline_descriptor(config_model: dict) -> dict:
    """The effective, device-independent settings that change tile vectors."""
    extract = config_model.get("extract") or {}
    dataset = config_model.get("dataset") or {}
    return {
        "model_transform": dataset.get("model_transform"),
        "extract_mode": extract.get("extract_mode", "cls"),
        "autocast_dtype": autocast_dtype(extract.get("device")),
    }


def model_config_path(model_name: str) -> Path:
    """The model's client config, which fixes its preprocessing."""
    return _REPO_ROOT / f"leaderboard/configs/models/{model_name}_client.yaml"


def cache_fingerprint(
    model_name: str,
    model_config: str | Path,
    paths: list[Path],
    config_model: dict | None = None,
) -> dict:
    """What fixes a cached embedding: the model, its client config and
    embedding code, and each slide file's name and size.
    """
    if config_model is None:
        from scripts.robustness_eval.model_loading import (
            resolve_her2_model_config,
        )

        config_model = resolve_her2_model_config(model_name, str(model_config))
    return {
        "model_name": model_name,
        "model_config_sha256": hashlib.sha256(
            Path(model_config).read_bytes()
        ).hexdigest(),
        "embedding_code_digest": embedding_code_digest(model_name),
        "dataset_reader_sha256": dataset_reader_digest(),
        "embedding_pipeline": embedding_pipeline_descriptor(config_model),
        "slides": {p.name: p.stat().st_size for p in paths},
    }


def check_fingerprint(embeddings_dir: Path, fingerprint: dict) -> None:
    """Record `fingerprint` in a new cache; refuse a cache made otherwise."""
    embeddings_dir.mkdir(parents=True, exist_ok=True)
    stored = embeddings_dir / "fingerprint.json"
    if not stored.exists():
        stored.write_text(json.dumps(fingerprint, indent=1))
    elif json.loads(stored.read_text()) != fingerprint:
        raise RuntimeError(
            f"{embeddings_dir} holds embeddings of another pipeline "
            f"({stored}); delete the directory to re-embed."
        )


def embed_slides(
    paths: list[Path],
    embeddings_dir: Path,
    model_name: str,
    model_config: str | Path,
    batch_size: int = 256,
    num_workers: int = 16,
    config_model: dict | None = None,
) -> None:
    """Write every slide's embeddings not yet cached; resumable."""
    # Imported here: it pulls in the model registry and the Hub.
    from scripts.robustness_eval.model_loading import (
        load_model_and_transform,
    )

    if config_model is None:
        from scripts.robustness_eval.model_loading import (
            resolve_her2_model_config,
        )

        config_model = resolve_her2_model_config(model_name, str(model_config))
    check_fingerprint(
        embeddings_dir,
        cache_fingerprint(model_name, model_config, paths, config_model),
    )
    todo = [p for p in paths if not (embeddings_dir / f"{p.stem}.npy").exists()]
    if not todo:
        return
    model, device, scale, model_transform = load_model_and_transform(
        model_name, str(model_config), config_model=config_model
    )
    model.eval()
    for path in tqdm(todo, desc=f"Embedding {model_name}"):
        blobs = [
            row["bytes"]
            for row in pq.read_table(path, columns=["image"])[
                "image"
            ].to_pylist()
        ]
        loader = DataLoader(
            SlideTiles(blobs, scale, model_transform),
            batch_size=batch_size,
            num_workers=num_workers,
        )
        with torch.no_grad():
            features = np.concatenate([
                model(batch.to(device)).float().cpu().numpy().astype(np.float16)
                for batch in loader
            ])
        tmp = embeddings_dir / f"{path.stem}.tmp.npy"
        np.save(tmp, features)
        tmp.rename(embeddings_dir / f"{path.stem}.npy")


class TileCacheStorage(FeaturesStorage):
    """
    Read-only features of a `Her2ScannerDataset` bag from the tile cache.

    `path` is the features file the benchmark would use,
    `<root>/<dataset key>/<model>/<extract mode>/features.h5`; the cache is
    `<root>/her2_scanner_tiles/<model>`, checked against the current
    fingerprint. A sample's features are the cached rows of its drawn tiles
    (`dataset.cache_rows`), as float32.
    """

    def __init__(
        self,
        path: str | Path,
        dataset: Any,
        config_model: dict | None = None,
    ):
        path = Path(path)
        self.model_name = path.parent.parent.name
        self.cache_dir = path.parents[3] / CACHE_NAME / self.model_name
        self.dataset = dataset
        paths = sorted(Path(dataset.data_dir).glob("*.parquet"))
        self.fingerprint = cache_fingerprint(
            self.model_name,
            model_config_path(self.model_name),
            paths,
            config_model,
        )
        self.check()

    def check(self) -> None:
        """Refuse a cache missing, incomplete or made by another pipeline."""
        stored = self.cache_dir / "fingerprint.json"
        if not stored.exists():
            raise FileNotFoundError(
                f"No tile embedding cache at {self.cache_dir}."
            )
        check_fingerprint(self.cache_dir, self.fingerprint)
        missing = [
            s
            for s in self.fingerprint["slides"]
            if not (self.cache_dir / f"{Path(s).stem}.npy").exists()
        ]
        if missing:
            raise FileNotFoundError(
                f"{self.cache_dir} lacks {len(missing)} slides, e.g. {missing[0]}."
            )

    def load_batch(self, sample_ids: list[str]) -> dict[str, np.ndarray]:
        out = {}
        for sample_id in sample_ids:
            image_dir, rows = self.dataset.cache_rows(
                self.dataset.get_index_from_id(sample_id)
            )
            embeddings = np.load(
                self.cache_dir / f"{image_dir}.npy", mmap_mode="r"
            )
            out[sample_id] = np.asarray(embeddings[rows], dtype=np.float32)
        return out

    def list_samples(self) -> list[str]:
        return [s["sample_id"] for s in self.dataset.get_samples_info()]

    def exists(self, sample_id: str) -> bool:
        image_dir, _ = self.dataset.cache_rows(
            self.dataset.get_index_from_id(sample_id)
        )
        return (self.cache_dir / f"{image_dir}.npy").exists()

    def save_batch(self, sample_ids, features_list):
        raise NotImplementedError("The tile cache is written by embed_slides.")

    def get_metadata(self) -> dict:
        """The cache's fingerprint, as a features file's stamps."""
        return {
            "pipeline_fingerprint": hashlib.sha256(
                json.dumps(self.fingerprint, sort_keys=True).encode()
            ).hexdigest(),
            "dataset_identity": json.dumps({"tile_cache": CACHE_NAME}),
        }
