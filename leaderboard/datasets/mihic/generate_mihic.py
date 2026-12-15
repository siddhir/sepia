import numpy as np
import pandas as pd
from loguru import logger
from PIL import Image
from tqdm import tqdm

from leaderboard.datasets.metadata_path import (
    default_metadata_path,
    enrich_metadata_path,
)
from leaderboard.datasets.synthetic import mark_synthetic, synthetic_mode
from sepia.utils import Path

MIHIC_CLASSES = [
    "Immune cells",
    "Necrosis",
    "Other",
    "Stroma",
    "Tumor",
    "alveoli",
    "background",
]


def step1_generate_fake_data(data_dir: Path, nb_samples: int = 50):
    """Create seeded 128x128 MIHIC PNGs for an explicit fake run.

    Marks the directory before writing images; leaves metadata to step 2.
    Uses a local RNG seeded at 42 without changing numpy's global state.
    """
    mark_synthetic(data_dir)
    rng = np.random.default_rng(42)

    # Split thresholds matching real dataset proportions (64% / 16% / 20%).
    train_end = int(nb_samples * 0.64)
    val_end = int(nb_samples * 0.80)

    for i in tqdm(range(nb_samples), desc="Generating synthetic MIHIC images"):
        split = "train" if i < train_end else ("val" if i < val_end else "test")
        cls = MIHIC_CLASSES[i % len(MIHIC_CLASSES)]
        patient_id = f"{(i // len(MIHIC_CLASSES)):03d}"
        stain = "H&E" if i % 2 == 0 else "IHC"
        sample_id = f"{patient_id}-{stain}-{i}"

        image_dir = data_dir / split / cls
        image_dir.mkdir(parents=True, exist_ok=True)

        img_array = rng.integers(0, 256, (128, 128, 3), dtype=np.uint8)
        class_idx = MIHIC_CLASSES.index(cls)
        base_color = int(255 * class_idx / len(MIHIC_CLASSES))
        img_array[:, :, 0] = (
            img_array[:, :, 0] * 0.5 + base_color * 0.5
        ).astype(np.uint8)
        Image.fromarray(img_array).save(image_dir / f"{sample_id}.png")

    logger.info(f"Fake images generated: {nb_samples} samples at {data_dir}.")


def _default_metadata_path(
    data_dir: Path | str | None = None,
    metadata_name: str = "metadata.csv",
) -> Path:
    """Resolve metadata beside configured images, or use the repo fallback."""
    return default_metadata_path("mihic", data_dir, metadata_name)


def enrich_mihic_config(config: dict) -> dict:
    """Supply dataset.metadata_path; see enrich_metadata_path."""
    return enrich_metadata_path(config, "mihic")


def step2_generate_metadata(
    data_dir: Path, image_paths: list[Path], metadata_path: Path
):
    """Write MIHIC CSV from {split}/{class}/{image_id}.png paths.

    Preserve published split folders and parse stain from the stem's second
    dash-separated field. IDs are relative paths without extensions: stems
    repeat across folders. Reject duplicate IDs before writing the CSV.
    """
    data_list = []
    for image_path in tqdm(image_paths, desc="Building metadata"):
        image_split, image_class = image_path.parts[-3:-1]
        stem = image_path.stem
        # Repeated stems need folder-qualified IDs to prevent split leakage.
        image_id = str(image_path.relative_to(data_dir).with_suffix(""))
        image_stain = stem.split("-")[1]
        data_list.append((
            image_id,
            image_stain,
            image_split,
            image_class,
            str(image_path.relative_to(data_dir)),
        ))

    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(
        data_list, columns=["id", "stain", "split", "class", "image_path"]
    )
    duplicated = frame["id"].duplicated()
    if duplicated.any():
        raise ValueError(
            f"{int(duplicated.sum())} duplicate sample ids in the generated "
            f"MIHIC metadata (e.g. {frame.loc[duplicated, 'id'].iloc[0]!r}). "
            "Ids must be unique -- a duplicate silently makes "
            "`get_index_from_id` ambiguous and leaks samples across splits."
        )
    frame.to_csv(metadata_path, index=False)
    logger.info(
        f"metadata.csv generated from {len(data_list)} images at {metadata_path}."
    )


def generate_mihic(config: dict | None = None):
    """Prepare MIHIC metadata, generating images only with use_fake: true.

    Paths are config["dataset"]["data_dir"] and ["metadata_path"]. Without
    them, defaults are <repo>/data/out/datasets/mihic/dataset and
    <repo>/data/out/datasets/mihic/metadata.csv. The benchmark's config
    enricher instead derives missing metadata_path beside configured images.

    Reject marked synthetic data in real mode before the metadata-exists
    short circuit. Otherwise existing metadata skips all work; existing
    images are reused without relabeling them as synthetic. Missing images
    require top-level use_fake: true or raise FileNotFoundError with download
    instructions. Missing metadata is built from {split}/{class}/{image_id}.png.
    """
    logger.info("Generating MIHIC dataset.")

    config = config or {}
    data_dir = config.get("dataset", {}).get("data_dir")
    metadata_path = config.get("dataset", {}).get("metadata_path")

    if data_dir is None:
        root = Path(__file__).parent.parent.parent.parent
        data_dir = root / "data" / "out" / "datasets" / "mihic" / "dataset"
        data_dir.mkdir(parents=True, exist_ok=True)
        logger.warning(f"Data will be downloaded in {str(data_dir)}")
    else:
        data_dir = Path(data_dir)

    if metadata_path is None:
        metadata_path = _default_metadata_path()
        logger.warning(f"Metadata will be written at {str(metadata_path)}.")
    else:
        metadata_path = Path(metadata_path)

    use_fake: bool = synthetic_mode(config, data_dir)

    logger.info(
        f"data_dir: {data_dir}, "
        f"metadata_path: {metadata_path}, use_fake: {use_fake}."
    )
    if metadata_path.exists():
        logger.info("MIHIC dataset metadata already exists, skipping.")
        return

    logger.info("Looking for images...")
    image_paths = list(data_dir.glob("*/*/*.png"))
    if use_fake:
        if not any(image_paths):
            step1_generate_fake_data(data_dir, nb_samples=50)
            # Refresh the pre-generation glob so metadata receives the new images.
            image_paths = list(data_dir.glob("*/*/*.png"))

    else:
        if not any(image_paths):
            raise FileNotFoundError(
                f"Real MIHIC data not found in {data_dir}.\n"
                "Download and extract the dataset first:\n"
                "  python -m scripts.download.mihic"
                f" --output-dir {data_dir}"
            )

    if not metadata_path.exists():
        step2_generate_metadata(
            data_dir=data_dir,
            image_paths=image_paths,
            metadata_path=metadata_path,
        )

    logger.info("MIHIC dataset generation finished.")


if __name__ == "__main__":
    generate_mihic()
