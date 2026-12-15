from collections.abc import Callable
from typing import Any

import numpy as np
import torch
from loguru import logger
from torch.utils.data import DataLoader
from tqdm import tqdm

from sepia.datasets.protocols import SlideDataset
from sepia.features.slide import (
    extract_slide_features as extract_slide_features_func,
)
from sepia.storage.base import FeaturesStorage


def extract_image_features(
    model: torch.nn.Module,
    dataloader: DataLoader,
    device: str,
    image_name: str = "image",
) -> dict[str, Any]:
    """
    Every sample's features, `model` in eval mode and without gradients.

    Returns `{"sample_id": [...], "features": [...]}` in loader order, one
    CPU tensor per sample (a row of the model's output). Nothing is stored;
    the benchmark extracts through `make_image_extraction_fn` and
    `extract_and_store_features`.
    """
    model.eval()

    all_sample_ids = []
    all_features = []

    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Extracting features"):
            sample_ids = batch["sample_id"]
            images = batch[image_name].to(device)
            all_sample_ids.extend(sample_ids)

            features = model(images)
            all_features.extend(features.cpu())

    return {
        "sample_id": all_sample_ids,
        "features": all_features,
    }


def extract_slide_features(
    model: torch.nn.Module,
    dataloader: DataLoader,
    device: str,
    slide_name: str = "slide",
    mask_name: str = "mask",
) -> dict[str, Any]:
    """
    Every bag's tile features, `model` in eval mode and without gradients.

    `batch[slide_name]` is `(B, N, C, H, W)` and `batch[mask_name]` `(B, N)`,
    non-zero for the real tiles (`sepia.features.slide.extract_slide_features`).
    Returns `{"sample_id": [...], "features": [...]}` in loader order, one
    CPU tensor `(N_valid, D)` per bag, the padding dropped.
    """
    model.eval()

    all_sample_ids = []
    all_features = []

    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Extracting features"):
            sample_ids = batch["sample_id"]
            slides = batch[slide_name].to(device)
            masks = batch[mask_name]
            all_sample_ids.extend(sample_ids)

            features = extract_slide_features_func(
                model=model,
                slides=slides,
                masks=masks,
                is_training=False,
            )
            for f, m in zip(features, masks, strict=False):
                all_features.append(f.cpu()[m.bool()])

    return {
        "sample_id": all_sample_ids,
        "features": all_features,
    }


def make_image_extraction_fn(
    model: torch.nn.Module,
    device: str,
    image_key: str = "image",
) -> Callable:
    """
    The `extraction_fn` of `extract_and_store_features` for an image loader:
    a batch to its `sample_id` list and one numpy feature vector per sample.

    `model` is put in eval mode here, once, and runs without gradients.
    """
    model.eval()

    def extraction_fn(batch: dict) -> tuple[list[str], list[np.ndarray]]:
        sample_ids = batch["sample_id"]
        images = batch[image_key].to(device)

        with torch.no_grad():
            features = model(images).cpu().numpy()

        return sample_ids, list(features)

    return extraction_fn


def make_slide_extraction_fn(
    model: torch.nn.Module,
    device: str,
    slide_key: str = "slide",
    mask_key: str = "mask",
) -> Callable:
    """
    The `extraction_fn` of `extract_and_store_features` for a bag loader:
    a batch to its `sample_id` list and one `(N_valid, D)` numpy array per
    bag, the tiles `batch[mask_key]` marks as padding dropped.

    `model` runs in eval mode and without gradients
    (`sepia.features.slide.extract_slide_features`).
    """
    model.eval()

    def extraction_fn(batch: dict) -> tuple[list[str], list[np.ndarray]]:
        sample_ids = batch["sample_id"]
        slides = batch[slide_key].to(device)
        masks = batch[mask_key]

        with torch.no_grad():
            features = extract_slide_features_func(
                model=model,
                slides=slides,
                masks=masks,
                is_training=False,
            )

        features_masked = [
            f.cpu().numpy()[m.bool().numpy()]
            for f, m in zip(features, masks, strict=False)
        ]

        return sample_ids, features_masked

    return extraction_fn


def extract_and_store_features(
    extraction_fn: Callable[[dict], tuple[list[str], list[np.ndarray]]],
    dataloader: DataLoader,
    storage: FeaturesStorage,
    batch_save_every: int = 1,
    resume: bool = True,
) -> dict[str, Any]:
    """
    Run `extraction_fn` over `dataloader` and save what it returns to
    `storage`, every `batch_save_every` batches and once at the end.

    With `resume`, the samples `storage` already lists are taken out of
    their batch before extraction, and a batch left empty is not run.
    Returns `{"processed": [...], "skipped": [...]}`: the ids saved by this
    call and the ids found already stored.
    """
    processed_ids: list[str] = []
    skipped_ids: list[str] = []
    pending_ids: list[str] = []
    pending_features: list[np.ndarray] = []
    already_stored: set[str] = set(storage.list_samples()) if resume else set()

    def _flush():
        if pending_ids:
            storage.save_batch(
                sample_ids=pending_ids, features_list=pending_features
            )
            processed_ids.extend(pending_ids)
            pending_ids.clear()
            pending_features.clear()

    for i, batch in enumerate(tqdm(dataloader, desc="Extracting features")):
        if resume:
            batch_ids = batch["sample_id"]
            to_skip = [sid for sid in batch_ids if sid in already_stored]
            to_process = [sid for sid in batch_ids if sid not in already_stored]
            skipped_ids.extend(to_skip)

            if not to_process:
                continue

            indices = [batch_ids.index(sid) for sid in to_process]
            batch = {
                k: v[indices]
                if isinstance(v, torch.Tensor)
                else [v[j] for j in indices]
                for k, v in batch.items()
            }

        ids, features = extraction_fn(batch)
        pending_ids.extend(ids)
        pending_features.extend(features)

        if (i + 1) % batch_save_every == 0:
            _flush()

    _flush()

    logger.info(
        f"Extracted and stored features for {len(processed_ids)} samples."
    )
    if skipped_ids:
        logger.info(f"Skipped {len(skipped_ids)} already-stored samples.")

    return {"processed": processed_ids, "skipped": skipped_ids}


def extract_slide_tile_features(
    model: torch.nn.Module,
    slide_dataset: SlideDataset,
    storage: FeaturesStorage,
    device: str,
    batch_size: int,
    image_key: str = "image",
    tile_transform=None,
    resume: bool = True,
) -> dict:
    """
    Slide-mode extraction: one slide at a time, its tiles batched through a
    `DataLoader` over `slide_dataset.get_tile_dataset(idx, transform)`, so
    only one batch of a slide's tiles is decoded at a time.

    Saves one `(N_tiles, D)` array per slide id, and an empty `(0,)` float32
    array for a slide without tiles. `model` maps the `(B, C, H, W)` tensor
    at `image_key` to `(B, D)`. `tile_transform` defaults to the dataset's
    `get_inference_transform()`. With `resume`, the slides already in
    `storage` are skipped. Returns `{"processed": [...], "skipped": [...]}`
    slide ids.
    """
    if tile_transform is None:
        # The per-tile pipeline the dataset config sets: initial, model and
        # the image part of the final transform, without augmentation.
        tile_transform = slide_dataset.get_inference_transform()

    model.eval()
    processed_ids: list[str] = []
    skipped_ids: list[str] = []

    for slide_idx in tqdm(
        range(len(slide_dataset)), desc="Extracting slides' features"
    ):
        slide_id = slide_dataset.get_id_from_index(slide_idx)

        if resume and storage.exists(slide_id):
            skipped_ids.append(slide_id)
            continue

        tile_ds = slide_dataset.get_tile_dataset(
            slide_idx, transform=tile_transform
        )
        tile_loader = DataLoader(
            tile_ds,
            batch_size=batch_size,
            shuffle=False,
            num_workers=0,
        )

        tile_features: list[np.ndarray] = []
        with torch.no_grad():
            for batch in tile_loader:
                images = batch[image_key].to(device)
                feats = model(images).cpu().numpy()
                tile_features.extend(feats)

        if tile_features:
            slide_features = np.stack(tile_features, axis=0)  # (N_tiles, D)

        else:
            slide_features = np.empty((0,), dtype=np.float32)

        storage.save_batch([slide_id], [slide_features])
        processed_ids.append(slide_id)

    logger.info(
        f"Extracted and stored tile features for {len(processed_ids)} slides."
    )
    if skipped_ids:
        logger.info(f"Skipped {len(skipped_ids)} already-stored slides.")

    return {"processed": processed_ids, "skipped": skipped_ids}
