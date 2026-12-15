import random

import numpy as np
import pandas as pd
from loguru import logger
from PIL import Image

from leaderboard.datasets.synthetic import mark_synthetic, synthetic_mode
from sepia.utils import Path

TILE_SIZE = 256

# Deterministic organ/split assignment across 20 synthetic tiles: enough
# colon/breast slides to exercise the train/val split plus a few prostate
# slides for test -- keeps all three splits non-empty.
_FAKE_ORGANS = (
    ["colon_1"] * 3
    + ["colon_2"] * 3
    + ["breast_1"] * 3
    + ["breast_2"] * 3
    + ["prostate_1"] * 4
    + ["prostate_2"] * 4
)


def _step_generate_fake_data(data_dir: Path, seed: int = 42) -> None:
    """
    Generate synthetic LysTo-256 tiles for local testing (no network access).

    Writes random 256x256 JPEGs + a metadata.csv, mirroring the on-disk
    structure `download` produces for real data (flat JPEG
    directory, `id`/`count`/`organ`/`split`/`image_path` columns).
    Prostate organs -> test, colon/breast -> train/val (first slide of
    each type -> val, matching `assign_splits`'s stratify-by-type logic
    on a small scale).
    """
    mark_synthetic(data_dir)
    rng = np.random.default_rng(seed)
    count_rng = random.Random(seed)

    rows = []
    for i, organ in enumerate(_FAKE_ORGANS):
        organ_type = organ.rsplit("_", 1)[0]
        if organ_type == "prostate":
            split = "test"
        elif organ.endswith("_1"):
            split = "val"
        else:
            split = "train"

        sample_id = f"{organ}_{i:05d}"
        image_path = f"{sample_id}.jpg"
        image = rng.integers(0, 256, (TILE_SIZE, TILE_SIZE, 3), dtype=np.uint8)
        Image.fromarray(image).save(
            data_dir / image_path, format="JPEG", quality=95
        )

        rows.append({
            "id": sample_id,
            "count": count_rng.randint(0, 20),
            "organ": organ,
            "split": split,
            "image_path": image_path,
        })

    pd.DataFrame(rows).to_csv(data_dir / "metadata.csv", index=False)
    logger.info(
        f"Fake LysTo-256 data generated: {len(rows)} tiles at {data_dir}."
    )


def enrich_lysto_256_config(config: dict) -> dict:
    """Supply dataset.metadata_path beside configured data_dir when absent.

    Copy the top-level config; the existing nested dataset mapping is shared.
    """
    dataset_cfg = config.get("dataset", {})
    if not dataset_cfg.get("metadata_path") and dataset_cfg.get("data_dir"):
        config = config.copy()
        config.setdefault("dataset", {})["metadata_path"] = str(
            Path(dataset_cfg["data_dir"]) / "metadata.csv"
        )
    return config


def generate_lysto_256(config: dict | None = None) -> None:
    """Prepare LysTo-256 under config["dataset"]["data_dir"].

    Only explicit top-level use_fake: true enables synthetic JPEG/CSV writes,
    skipped when metadata.csv exists. Real mode rejects synthetic markers
    and requires metadata.csv, otherwise raising FileNotFoundError with the
    preprocessing command. It does not check image existence here.
    """
    logger.info("Generating LysTo-256 dataset.")
    config = config or {}
    data_dir = config.get("dataset", {}).get("data_dir")

    if data_dir is None:
        root = Path(__file__).parent.parent.parent.parent
        data_dir = root / "data" / "out" / "datasets" / "lysto_256"
    data_dir = Path(data_dir)

    use_fake: bool = synthetic_mode(config, data_dir)
    logger.info(f"data_dir: {data_dir}, use_fake: {use_fake}.")

    metadata_path = data_dir / "metadata.csv"

    if use_fake:
        if not metadata_path.exists():
            _step_generate_fake_data(data_dir)
    elif not metadata_path.exists():
        raise FileNotFoundError(
            f"Real LysTo-256 data not found in {data_dir}.\n"
            "Download it first with:\n"
            "  python -m scripts.download.lysto download "
            f"--output-dir {data_dir}"
        )

    logger.info("LysTo-256 dataset generation finished.")


if __name__ == "__main__":
    generate_lysto_256()
